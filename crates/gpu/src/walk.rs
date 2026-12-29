//! The per-frame compositing walk on the GPU: the same steps as `Renderer::draw_comp` (layer
//! order, 3D runs, collapsed precomps, track mattes, Preserve Transparency, layer styles, motion
//! blur, bit-depth quantisation, colour conversions), with layer pixels taken from the CPU
//! renderer and its layer cache. Classic and Advanced 3D runs (environment skies included) and
//! adjustment layers run on the GPU; steps without a GPU implementation (anything a kernel
//! declines) read the canvas back, run on the CPU and upload the result.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use effectcraft_color::BlendMode;
use effectcraft_effects::Buf;
use effectcraft_project::{ItemId, Layer, LayerSource, Quality};
use effectcraft_raster::Image;
use effectcraft_render::{EvalCtx, Renderer, styles};
use effectcraft_time::Tick;

use crate::context::{Enc, GpuImage};
use crate::effects::GBuf;
use crate::ops;

fn fnv_hash(f: impl FnOnce(&mut std::collections::hash_map::DefaultHasher)) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    f(&mut h);
    h.finish()
}

/// Full output dimensions for the YUV encoder, which only accepts whole frames.
pub(crate) fn frame_size(r: &Renderer, comp_id: ItemId, t: Tick) -> Option<(u32, u32)> {
    let ctx = r.eval_ctx(comp_id, t)?;
    Some(effectcraft_render::frame_size(ctx.comp.width, ctx.comp.height, r.opts.scale))
}

/// Only shrink the destination canvas. Renderer::placement already subtracts the
/// ROI origin. Source effects, their sampling grids and layer cache keys stay intact.
/// Decline scenes that require a full canvas, destination coordinates or a 3D camera.
fn roi_size(r: &Renderer, ctx: &EvalCtx, full: (u32, u32)) -> Option<(u32, u32)> {
    let [x, y, w, h] = r.opts.roi?;
    if r.depth() != 0
        || ![x, y, w, h, r.opts.scale].into_iter().all(f64::is_finite)
        || r.opts.scale <= 0.0
        || x < 0.0
        || y < 0.0
        || x + w > f64::from(ctx.comp.width)
        || y + h > f64::from(ctx.comp.height)
        || ctx.comp.has_3d()
    {
        return None;
    }
    let (left, top, width, height) = r.roi_offset()?;
    // Independent rounding of origin and size can add a pixel at reduced scale.
    if left + f64::from(width) > f64::from(full.0) || top + f64::from(height) > f64::from(full.1) {
        return None;
    }
    for layer in r.visible_layers(ctx) {
        if !matches!(layer.source, LayerSource::Footage { .. } | LayerSource::Solid { .. } | LayerSource::Text | LayerSource::Shape)
            || layer.switches.adjustment
            || (r.opts.motion_blur && ctx.comp.enable_motion_blur && layer.switches.motion_blur)
            || layer.blend_mode != BlendMode::Normal
            || layer.preserve_transparency
            || layer.track_matte.is_some()
            || r.quality(layer) == Quality::Wireframe
            || styles::active(ctx, layer)
        {
            return None;
        }
    }
    Some((width, height))
}

/// Render a comp frame into a GPU image (the canvas in the output space, as
/// `Renderer::comp_frame_cpu` returns it). `None` when something cannot run here (the caller
/// renders on the CPU instead).
pub(crate) fn render<'g>(e: &mut Enc<'g>, r: &Renderer, comp_id: ItemId, t: Tick) -> Option<GpuImage> {
    if r.is_cancelled() {
        return None;
    }
    if r.opts.roi.is_some() && (cfg!(target_arch = "wasm32") || e.g.deferred.is_some()) {
        return None;
    }
    let ctx = r.eval_ctx(comp_id, t)?;
    let full = effectcraft_render::frame_size(ctx.comp.width, ctx.comp.height, r.opts.scale);
    let (w, h) = if r.opts.roi.is_some() { roi_size(r, &ctx, full)? } else { full };
    if r.depth() > 16 || !e.g.fits(w, h) {
        return None;
    }
    let cache_key = (r.depth() > 0 && r.profile.is_none()).then(|| {
        fnv_hash(|hasher| {
            comp_id.hash(hasher);
            t.0.hash(hasher);
            r.opts.scale.to_bits().hash(hasher);
            w.hash(hasher);
            h.hash(hasher);
            r.pipe().levels.map(f32::to_bits).hash(hasher);
            r.nested_look_key().hash(hasher);
            r.opts.draft.hash(hasher);
        })
    });
    if let Some(k) = cache_key
        && let Some(cached) = e.precomp_cache.get(&k)
    {
        return Some(cached.clone());
    }
    let mut canvas = e.zeros(w, h);
    draw_comp(e, r, &ctx, &mut canvas)?;
    let pipe = r.pipe();
    if let Some(c) = pipe.from_blend() {
        canvas = ops::convert(e, &canvas, &c);
    }
    if let Some(l) = pipe.levels {
        canvas = ops::quantize(e, &canvas, l);
    }
    let out = r.output_pipe();
    if r.depth() == 0
        && let Some(c) = out.output()
    {
        canvas = ops::convert(e, &canvas, &c);
        if let Some(l) = pipe.levels {
            canvas = ops::quantize(e, &canvas, l);
        }
    }
    if r.depth() == 0
        && let Some((lin, mode, enc)) = out.output_hdr()
    {
        on_cpu(e, &mut canvas, |img| {
            effectcraft_render::color::output_hdr(img, lin, mode, enc);
            pipe.quantize(img);
        })?;
    }
    if let Some(k) = cache_key {
        e.precomp_cache.insert(k, canvas.clone());
    }
    Some(canvas)
}

/// Run a CPU drawing step on the canvas (read back, draw, upload).
fn on_cpu(e: &mut Enc, canvas: &mut GpuImage, f: impl FnOnce(&mut Image)) -> Option<()> {
    let mut img = e.download(canvas)?;
    f(&mut img);
    *canvas = e.g.upload_image(&img)?;
    Some(())
}

fn draw_comp<'a>(e: &mut Enc, r: &Renderer<'a>, ctx: &EvalCtx<'a>, canvas: &mut GpuImage) -> Option<()> {
    let visible = r.visible_layers(ctx);
    let levels = r.pipe().levels;
    let mut i = 0;
    while i < visible.len() {
        if r.is_cancelled() {
            return None;
        }
        // A device that ran out of memory (or was lost) on an earlier layer fails every later
        // one: give the frame back to the CPU now instead of drawing the rest of the comp.
        e.g.check_health().ok()?;
        if visible[i].is_3d() {
            let mut j = i;
            while j < visible.len() && visible[j].is_3d() {
                j += 1;
            }
            draw_3d(e, r, ctx, &visible[i..j], canvas)?;
            i = j;
        } else {
            match r.collapsed(ctx, visible[i]) {
                Some(collapsed) => draw_collapsed(e, r, ctx, visible[i], &collapsed, canvas)?,
                None => draw_layer(e, r, ctx, visible[i], canvas)?,
            }
            i += 1;
        }
        // 8/16 bpc: the comp is an integer buffer after every layer.
        if let Some(l) = levels {
            *canvas = ops::quantize(e, canvas, l);
        }
    }
    Some(())
}

/// A run of consecutive 3D layers: Classic 3D on the GPU (`classic3d`), with 3D adjustment
/// layers splitting the run as on the CPU; Advanced 3D, wireframes and runs the kernel cannot
/// hold draw on the CPU.
fn draw_3d<'a>(e: &mut Enc, r: &Renderer<'a>, ctx: &EvalCtx<'a>, run: &[&'a Layer], canvas: &mut GpuImage) -> Option<()> {
    // Environment Light Background layers: the sky behind the rest of the run (drawn first, as
    // `three_d::compose::draw_run` does).
    if run.iter().any(|l| l.environment_background) {
        for l in run.iter().filter(|l| l.environment_background) {
            if let Some(sky) = r.sky_draw(ctx, l) {
                *canvas = crate::adv3d::sky(e, &sky, canvas)?;
            }
        }
        let rest: Vec<&'a Layer> = run.iter().copied().filter(|l| !l.environment_background).collect();
        return draw_3d(e, r, ctx, &rest, canvas);
    }
    if let Some(k) = run.iter().position(|l| l.switches.adjustment) {
        draw_3d(e, r, ctx, &run[..k], canvas)?;
        draw_layer(e, r, ctx, run[k], canvas)?;
        return draw_3d(e, r, ctx, &run[k + 1..], canvas);
    }
    if run.is_empty() {
        return Some(());
    }
    // Advanced 3D: rendered and composited on the GPU (`adv3d`).
    if let Some(prep) = r.prepare_adv_run(ctx, run, (canvas.width, canvas.height)) {
        match crate::adv3d::draw_run(e, &prep, canvas) {
            Some(img) => *canvas = img,
            None => on_cpu(e, canvas, |img| r.draw_3d_run(ctx, run, img))?,
        }
        return Some(());
    }
    // Advanced 3D with layers on the 2D compositing path (blend modes, track mattes, Preserve
    // Transparency).
    if let Some(split) = r.split_adv_run(ctx, run, (canvas.width, canvas.height)) {
        match draw_split(e, r, ctx, &split, canvas) {
            Some(img) => *canvas = img,
            None => on_cpu(e, canvas, |img| r.draw_3d_run(ctx, run, img))?,
        }
        return Some(());
    }
    match r.prepare_3d_run(ctx, run, (canvas.width, canvas.height)).and_then(|prep| crate::classic3d::draw_run(e, &prep, canvas)) {
        Some(img) => *canvas = img,
        None => on_cpu(e, canvas, |img| r.draw_3d_run(ctx, run, img))?,
    }
    Some(())
}

/// `three_d::adv::draw_run`'s split path on the GPU canvas: the plain layers as one scene over
/// the canvas, then each special layer (far to near) rendered alone, hidden where the main
/// scene is nearer, matted (a 3D matte through the camera, else the 2D placement), Preserve
/// Transparency and blended. `None` = render the run on the CPU.
fn draw_split(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, split: &effectcraft_render::three_d::adv::SplitRun, canvas: &GpuImage) -> Option<GpuImage> {
    let (w, h) = (canvas.width, canvas.height);
    let main_prep = split.main();
    if main_prep.out != (w, h) {
        return None;
    }
    let encode = !main_prep.linear;
    let main = crate::adv3d::resolve_run(e, &main_prep)?;
    let mut cv = match &main {
        Some(m) => crate::adv3d::finish(e, m, encode, Some(canvas)),
        None => canvas.clone(),
    };
    for i in 0..split.len() {
        let Some(iso) = crate::adv3d::resolve_run(e, &split.special(i))? else { continue };
        let iso = match &main {
            Some(m) => crate::adv3d::occluded(e, &iso, m, encode),
            None => crate::adv3d::finish(e, &iso, encode, None),
        };
        let matte3d = split.with_matte3d(i, |p| match p {
            None => Some(e.zeros(w, h)),
            Some(p) => Some(match crate::adv3d::resolve_run(e, p)? {
                Some(m) => crate::adv3d::finish(e, &m, encode, None),
                None => e.zeros(w, h),
            }),
        });
        let matte3d = match matte3d {
            Some(m) => Some(m?),
            None => None,
        };
        composite_iso_with(e, r, ctx, split.layer(i), iso, &mut cv, 1.0, matte3d, None)?;
    }
    Some(cv)
}

/// Render a collapsed precomp's isolated comp-sized buffer on the GPU, reusing
/// `Enc::collapsed_cache` when the same `(item, time, outer_matrix, scale, pipe)` is drawn
/// multiple times in one frame (e.g. a collapsed precomp drawn both visibly and as a track matte).
fn render_collapsed_iso<'a>(
    e: &mut Enc,
    r: &Renderer<'a>,
    ctx: &EvalCtx<'a>,
    layer: &'a Layer,
    collapsed: &effectcraft_render::Collapsed,
    (w, h): (u32, u32),
) -> Option<GpuImage> {
    let Some((sub, nctx)) = r.collapse_into(ctx, layer, collapsed, 1.0) else {
        return Some(e.zeros(w, h));
    };
    let ckey = (r.profile.is_none() && !collapsed.has_overrides()).then(|| {
        fnv_hash(|hasher| {
            collapsed.item.hash(hasher);
            nctx.time.0.hash(hasher);
            sub.opts.scale.to_bits().hash(hasher);
            w.hash(hasher);
            h.hash(hasher);
            if let Some(m) = sub.outer_matrix() {
                for row in m.0 {
                    for v in row {
                        v.to_bits().hash(hasher);
                    }
                }
            }
            sub.pipe().levels.map(f32::to_bits).hash(hasher);
            sub.nested_look_key().hash(hasher);
            sub.opts.draft.hash(hasher);
        })
    });
    if let Some(k) = ckey
        && let Some(cached) = e.collapsed_cache.get(&k)
    {
        return Some(cached.clone());
    }
    // Pure integer-pixel translation reuse for repeated 2D collapsed precomps whose content stays
    // strictly inside the canvas borders (e.g. chromatic aberration / RGB split copies).
    let outer = sub.outer_matrix().unwrap_or(effectcraft_geom::Mat3::IDENTITY);
    let affine_outer = outer.0[2][0].abs() <= 1e-6 && outer.0[2][1].abs() <= 1e-6 && (outer.0[2][2] - 1.0).abs() <= 1e-6;
    let shift_key = (r.profile.is_none() && !collapsed.has_overrides() && affine_outer).then(|| {
        fnv_hash(|hasher| {
            collapsed.item.hash(hasher);
            nctx.time.0.hash(hasher);
            sub.opts.scale.to_bits().hash(hasher);
            w.hash(hasher);
            h.hash(hasher);
            for v in [outer.0[0][0], outer.0[0][1], outer.0[1][0], outer.0[1][1]] {
                v.to_bits().hash(hasher);
            }
            sub.pipe().levels.map(f32::to_bits).hash(hasher);
            sub.nested_look_key().hash(hasher);
            sub.opts.draft.hash(hasher);
        })
    });
    let tx_px = outer.0[0][2] * sub.opts.scale;
    let ty_px = outer.0[1][2] * sub.opts.scale;
    if let Some(sk) = shift_key
        && let Some((base_tx, base_ty, margin, base_iso)) = e.collapsed_shift_cache.get(&sk).cloned()
    {
        let dx = tx_px - base_tx;
        let dy = ty_px - base_ty;
        let dx_i = dx.round();
        let dy_i = dy.round();
        if (dx - dx_i).abs() <= 1e-4 && (dy - dy_i).abs() <= 1e-4 && dx_i.abs().max(dy_i.abs()) <= margin - 2.0 {
            let shifted = if dx_i == 0.0 && dy_i == 0.0 { base_iso } else { e.crop(&base_iso, -(dx_i as i64), -(dy_i as i64), w, h) };
            if let Some(k) = ckey {
                e.collapsed_cache.insert(k, shifted.clone());
            }
            return Some(shifted);
        }
    }
    let mut iso = e.zeros(w, h);
    draw_comp(e, &sub, &nctx, &mut iso)?;
    if let Some(k) = ckey {
        e.collapsed_cache.insert(k, iso.clone());
    }
    if let Some(sk) = shift_key
        && !e.collapsed_shift_cache.contains_key(&sk)
        && let Some(margin) = r.collapsed_bounds_margin(ctx, layer, collapsed, (w, h))
        && margin > 2.0
    {
        e.collapsed_shift_cache.insert(sk, (tx_px, ty_px, margin, iso.clone()));
    }
    Some(iso)
}

fn draw_collapsed<'a>(
    e: &mut Enc,
    r: &Renderer<'a>,
    ctx: &EvalCtx<'a>,
    layer: &'a Layer,
    collapsed: &effectcraft_render::Collapsed,
    canvas: &mut GpuImage,
) -> Option<()> {
    let opacity = r.layer_opacity(ctx, layer);
    if opacity <= 0.0 {
        return Some(());
    }
    let has_effects = layer.switches.effects && layer.effects().is_some_and(|fx| fx.groups().any(|g| g.enabled));
    let matte = r.track_matte(ctx, layer).is_some();
    let shared_collapsed = r.profile.is_none()
        && !collapsed.has_overrides()
        && ctx.comp.layers.iter().filter(|l| l.is_active_at(ctx.time) && matches!(l.source, LayerSource::Comp { item } if item == collapsed.item)).count() > 1;
    if !has_effects && !shared_collapsed && layer.blend_mode == BlendMode::Normal && !matte && !layer.preserve_transparency {
        if let Some((sub, nctx)) = r.collapse_into(ctx, layer, collapsed, opacity) {
            draw_comp(e, &sub, &nctx, canvas)?;
        }
        return Some(());
    }
    let (w, h) = (canvas.width, canvas.height);
    let mut iso = render_collapsed_iso(e, r, ctx, layer, collapsed, (w, h))?;
    if !has_effects && layer.blend_mode == BlendMode::Normal && !matte && !layer.preserve_transparency && (opacity - 1.0).abs() <= 1e-6 && canvas.texture == e.zeros(w, h).texture {
        *canvas = iso;
        return Some(());
    }
    if has_effects {
        let pipe = r.pipe();
        if let Some(c) = pipe.from_blend() {
            iso = ops::convert(e, &iso, &c);
        }
        let mut fx = crate::effects::GpuFx::new(e, iso, [0.0; 2], r.opts.scale, pipe.levels);
        r.run_effects_on(ctx, layer, true, &mut fx);
        let (mut out, offset, _) = fx.finish()?;
        if let Some((dx, dy)) = effectcraft_effects::adjustment_crop(offset, [0.0; 2], (out.width, out.height), (w, h)) {
            out = e.crop(&out, dx, dy, w, h);
        }
        if out.width != w || out.height != h {
            return Some(());
        }
        if let Some(c) = pipe.to_blend() {
            out = ops::convert(e, &out, &c);
        }
        iso = out;
    }
    composite_iso(e, r, ctx, layer, iso, canvas, opacity)
}

fn draw_layer(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, canvas: &mut GpuImage) -> Option<()> {
    let out = draw_layer_on(e, r, ctx, layer, canvas);
    e.mem_gate();
    out
}

fn draw_layer_on(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, canvas: &mut GpuImage) -> Option<()> {
    if layer.switches.adjustment {
        if draw_adjustment(e, r, ctx, layer, canvas).is_some() {
            return Some(());
        }
        return on_cpu(e, canvas, |img| r.draw_layer_cpu(ctx, layer, img));
    }
    if r.quality(layer) == Quality::Wireframe {
        // The layer's bounds as a one-pixel outline (the CPU's pixels).
        *canvas = crate::adv3d::wireframe(e, canvas, &r.wireframe_pixels(ctx, layer, (canvas.width, canvas.height)));
        return Some(());
    }
    let opacity = r.layer_opacity(ctx, layer);
    if opacity <= 0.0 {
        return Some(());
    }
    if r.paired_effect_motion(ctx, layer) {
        let backdrop = canvas.clone();
        let mut accumulated = e.zeros(canvas.width, canvas.height);
        r.sample_paired_effect_motion(ctx, layer, |sample, at, weight| {
            let mut image = backdrop.clone();
            draw_layer(e, sample, at, layer, &mut image)?;
            accumulated = ops::warp(
                e,
                &accumulated,
                &image,
                &effectcraft_geom::Mat3::IDENTITY,
                ops::WarpOptions { sampling: effectcraft_raster::Sampling::Nearest, mode: BlendMode::Normal, opacity: 1.0, seed: 0 },
                Some(weight),
            );
            Some(())
        })?;
        *canvas = accumulated;
        return Some(());
    }
    if let Some(done) = draw_precomp(e, r, ctx, layer, canvas, opacity) {
        return done;
    }
    if let Some(done) = draw_resident_fx(e, r, ctx, layer, canvas, opacity) {
        return done;
    }
    if let Some(done) = draw_picture(e, r, ctx, layer, canvas, opacity) {
        return done;
    }
    let Some(st) = r.styled_layer(ctx, layer) else { return Some(()) };
    if st.plain {
        return composite_layer(e, r, ctx, layer, &st.body, canvas, opacity);
    }
    // Layer styles: exterior passes with their own modes and the body with the layer's mode,
    // the outside of a Stroke combined beside the body where they share a pixel; the layer's
    // opacity fades the whole stack; knockout, channel switches and motion blur sub-samples
    // (a Dissolve body averaged first, then dissolved once) as on the CPU.
    let bl = styles::blending(ctx, layer);
    let (w, h) = (canvas.width, canvas.height);
    let pl = r.styled_placement(ctx, layer, &st);
    let mut passes = Vec::with_capacity(st.passes.len());
    for ((b, m), at) in st.passes.iter().zip(pl.passes) {
        passes.push((Placed::upload(e, b, at)?, *m));
    }
    let body = Placed::upload(e, &st.body, pl.body)?;
    if r.track_matte(ctx, layer).is_some() || layer.preserve_transparency {
        let clear = e.zeros(w, h);
        let iso = average_samples(e, &clear, pl.samples, |e, i, img| warp_stack(e, img, &passes, &body, i, BlendMode::Normal));
        return composite_iso(e, r, ctx, layer, iso, canvas, opacity);
    }
    let content = if bl.knockout > 0 { Some(Placed::upload(e, &st.content, pl.content)?) } else { None };
    let knock = |e: &mut Enc, i: usize, mut img: GpuImage| {
        if let Some(c) = &content {
            let clear = e.zeros(w, h);
            let k = c.warp(e, clear, i, BlendMode::Normal);
            img = ops::knockout(e, &img, &k);
        }
        img
    };
    let tmp = if matches!(layer.blend_mode, BlendMode::Dissolve | BlendMode::DancingDissolve) {
        let below = average_samples(e, canvas, pl.samples, |e, i, img| {
            let img = knock(e, i, img);
            warp_passes(e, img, &passes, i)
        });
        let clear = e.zeros(w, h);
        let averaged = average_samples(e, &clear, pl.samples, |e, i, img| body.warp(e, img, i, BlendMode::Normal));
        ops::blend_full(e, &below, &averaged, layer.blend_mode, 1.0, body.at.seed, None)
    } else {
        average_samples(e, canvas, pl.samples, |e, i, img| {
            let img = knock(e, i, img);
            warp_stack(e, img, &passes, &body, i, layer.blend_mode)
        })
    };
    *canvas = ops::channel_mix(e, canvas, &tmp, bl.channels, opacity);
    Some(())
}

/// A plain layer with effects, its effect stack run on the GPU: the source (+ masks, from the
/// layer cache) uploads once while unchanged, the effects stay resident and the result is
/// placed directly; the CPU path instead runs each GPU-capable effect run through an
/// upload → kernels → readback, then uploads the result again to place it. `None`: not this
/// kind of layer (draw it the usual way); `Some(None)`: the GPU failed.
fn draw_resident_fx(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, canvas: &mut GpuImage, opacity: f32) -> Option<Option<()>> {
    let has_effects = layer.switches.effects && layer.effects().is_some_and(|f| !f.children.is_empty());
    let has_styles = styles::active(ctx, layer);
    if !has_effects && !has_styles {
        return None;
    }
    if has_styles && r.profile.is_some() {
        return None;
    }
    let all_gpu_effects = !has_effects || {
        let accel = r.active_accel()?;
        layer.effects().is_some_and(|fx| {
            fx.groups().filter(|g| g.enabled).all(|group| {
                let effectcraft_project::GroupKind::Effect { effect } = &group.kind else { return false };
                effectcraft_effects::find(effect)
                    .is_some_and(|spec| spec.gpu && accel.supports_effect(spec.id) && spec.id != "ec.channel.cccomposite")
            })
        })
    };
    // Static plain layer with CPU-only effects: let CPU LayerCache hold it rather than
    // downloading and re-uploading every frame. All-GPU effect stacks and styled layers stay
    // resident on the GPU and reuse `GpuContext::resident` across frames with zero PCIe traffic.
    if !has_styles && !all_gpu_effects && r.layer_is_static(ctx, layer) {
        return None;
    }
    // Keep animated effects on the device through isolation, matte / Preserve Transparency
    // and blend. Leave CPU stacks, profiling and unavailable accelerators on the old path.
    let isolated = layer.preserve_transparency || r.track_matte(ctx, layer).is_some();
    if isolated && !has_styles {
        if r.profile.is_some() || !all_gpu_effects {
            return None;
        }
        layer.effects()?.groups().find(|g| g.enabled)?;
    }
    let res_key = if e.g.deferred.is_none() && r.profile.is_none() { r.resident_gpu_key(ctx, layer, has_styles) } else { None };
    if let Some(k) = res_key
        && let Some(hit) = e.g.get_resident(k)
    {
        match hit {
            crate::context::ResidentEntry::Plain(gb) => {
                let shape = Buf { img: Image { width: gb.img.width, height: gb.img.height, data: Vec::new() }, offset: gb.offset, scale: gb.scale };
                #[cfg(test)]
                if isolated {
                    ISOLATED_DRAWS.with(|count| count.set(count.get() + 1));
                }
                return Some(composite_src(e, r, ctx, layer, &shape, gb.img, canvas, opacity));
            }
            crate::context::ResidentEntry::Styled(gst) => {
                return Some(composite_gpu_styled(e, r, ctx, layer, gst, canvas, opacity));
            }
        }
    }
    // Share the footage picture with all layers that use the same frame and colour conversion.
    // For other inputs use the cached layer buffer.
    let (src, offset, scale) = match picture(r, ctx, layer) {
        Some(p) => {
            if p.img.is_empty() {
                return Some(Some(()));
            }
            let Some(src) = e.g.upload_picture(&p.img, p.conversion) else { return Some(None) };
            (src, p.effect_offset, p.scale)
        }
        None => {
            let input = r.layer_input(ctx, layer, 0)?;
            if input.img.is_empty() {
                return Some(Some(()));
            }
            let Some(src) = e.g.upload_buf(&input) else { return Some(None) };
            (src, input.offset, input.scale)
        }
    };
    let pipe = r.pipe();
    let (mut img, offset, scale) = if has_effects {
        // `layer_input` is in effect space: run the stack there, then back to layer space.
        let mut fx = crate::effects::GpuFx::new(e, src, offset, scale, pipe.levels);
        if isolated && !has_styles {
            fx.require_resident();
        }
        let origin = r.run_layer_effects_on(ctx, layer, &mut fx);
        let Some((img, offset, scale)) = fx.finish() else {
            return if isolated && !has_styles && e.g.check_health().is_ok() { None } else { Some(None) };
        };
        (img, [offset[0] - origin[0] * scale, offset[1] - origin[1] * scale], scale)
    } else {
        let origin = ctx.effect_bounds(layer).1;
        (src, [offset[0] - origin[0] * scale, offset[1] - origin[1] * scale], scale)
    };
    if img.width == 0 || img.height == 0 {
        return Some(Some(()));
    }
    if has_styles {
        let size = ctx.source_size(layer);
        let layer_size = if size.0 == 0 { [ctx.comp.width as f64, ctx.comp.height as f64] } else { [size.0 as f64, size.1 as f64] };
        let Some(gst) = crate::styles::render(e, ctx, layer, GBuf { img, offset, scale }, layer_size) else {
            return if e.g.check_health().is_ok() { None } else { Some(None) };
        };
        if let Some(k) = res_key {
            e.g.put_resident(k, crate::context::ResidentEntry::Styled(gst.clone()));
        }
        return Some(composite_gpu_styled(e, r, ctx, layer, gst, canvas, opacity));
    }
    if let Some(c) = pipe.to_blend() {
        img = ops::convert(e, &img, &c);
    }
    if let Some(k) = res_key {
        e.g.put_resident(k, crate::context::ResidentEntry::Plain(GBuf { img: img.clone(), offset, scale }));
    }
    // The placement only reads the buffer's size, offset and scale.
    let shape = Buf { img: Image { width: img.width, height: img.height, data: Vec::new() }, offset, scale };
    #[cfg(test)]
    if isolated {
        ISOLATED_DRAWS.with(|count| count.set(count.get() + 1));
    }
    Some(composite_src(e, r, ctx, layer, &shape, img, canvas, opacity))
}

fn shape_buf(b: &GBuf) -> Buf {
    Buf { img: Image { width: b.img.width, height: b.img.height, data: Vec::new() }, offset: b.offset, scale: b.scale }
}

fn composite_gpu_styled(
    e: &mut Enc,
    r: &Renderer,
    ctx: &EvalCtx,
    layer: &Layer,
    mut gst: crate::styles::GpuStyled,
    canvas: &mut GpuImage,
    opacity: f32,
) -> Option<()> {
    let pipe = r.pipe();
    let bl = styles::blending(ctx, layer);
    if let Some(c) = pipe.to_blend() {
        gst.body.img = ops::convert(e, &gst.body.img, &c);
        for (p, _) in &mut gst.passes {
            p.img = ops::convert(e, &p.img, &c);
        }
        if bl.knockout > 0 {
            gst.content.img = ops::convert(e, &gst.content.img, &c);
        }
    }
    let content_shape = shape_buf(&gst.content);
    let pass_shapes: Vec<Buf> = gst.passes.iter().map(|(b, _)| shape_buf(b)).collect();
    let pass_refs: Vec<&Buf> = pass_shapes.iter().collect();
    let body_shape = shape_buf(&gst.body);
    let (w, h) = (canvas.width, canvas.height);
    let pl = r.styled_placement_shapes(ctx, layer, &content_shape, &pass_refs, &body_shape);
    let passes: Vec<(Placed, styles::PassBlend)> =
        gst.passes.into_iter().zip(pl.passes).map(|((b, m), at)| (Placed::gpu(b.img, at), m)).collect();
    let body = Placed::gpu(gst.body.img, pl.body);
    if r.track_matte(ctx, layer).is_some() || layer.preserve_transparency {
        let clear = e.zeros(w, h);
        let iso = average_samples(e, &clear, pl.samples, |e, i, img| warp_stack(e, img, &passes, &body, i, BlendMode::Normal));
        return composite_iso(e, r, ctx, layer, iso, canvas, opacity);
    }
    let content = (bl.knockout > 0).then(|| Placed::gpu(gst.content.img, pl.content));
    let knock = |e: &mut Enc, i: usize, mut img: GpuImage| {
        if let Some(c) = &content {
            let clear = e.zeros(w, h);
            let k = c.warp(e, clear, i, BlendMode::Normal);
            img = ops::knockout(e, &img, &k);
        }
        img
    };
    let tmp = if matches!(layer.blend_mode, BlendMode::Dissolve | BlendMode::DancingDissolve) {
        let below = average_samples(e, canvas, pl.samples, |e, i, img| {
            let img = knock(e, i, img);
            warp_passes(e, img, &passes, i)
        });
        let clear = e.zeros(w, h);
        let averaged = average_samples(e, &clear, pl.samples, |e, i, img| body.warp(e, img, i, BlendMode::Normal));
        ops::blend_full(e, &below, &averaged, layer.blend_mode, 1.0, body.at.seed, None)
    } else {
        average_samples(e, canvas, pl.samples, |e, i, img| {
            let img = knock(e, i, img);
            warp_stack(e, img, &passes, &body, i, layer.blend_mode)
        })
    };
    *canvas = ops::channel_mix(e, canvas, &tmp, bl.channels, opacity);
    Some(())
}

#[cfg(test)]
thread_local! {
    pub(crate) static ISOLATED_DRAWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Shared footage pictures ([`picture`]); tests turn it off to compare.
pub(crate) static SHARED_PICTURES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The layer's source as a shareable footage picture (`Renderer::footage_picture`), unless
/// sharing is off or per-layer timings are being recorded (those time the layer-cache path).
fn picture(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> Option<effectcraft_render::FootagePicture> {
    if !SHARED_PICTURES.load(std::sync::atomic::Ordering::Relaxed) || r.profile.is_some() {
        return None;
    }
    r.footage_picture(ctx, layer)
}

/// A plain footage layer with a shareable picture (`Renderer::footage_picture`) and no
/// conversion to the blending space. Place it using the texture shared by all layers with
/// the same input frame and working-space conversion. `None` lets other paths handle the
/// layer. `Some(None)` reports a GPU failure.
fn draw_picture(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, canvas: &mut GpuImage, opacity: f32) -> Option<Option<()>> {
    if (layer.switches.effects && layer.effects().is_some_and(|f| !f.children.is_empty())) || styles::active(ctx, layer) || r.pipe().to_blend().is_some() {
        return None;
    }
    let p = picture(r, ctx, layer)?;
    if p.img.is_empty() {
        return Some(Some(()));
    }
    let Some(src) = e.g.upload_picture(&p.img, p.conversion) else { return Some(None) };
    // The placement only reads the buffer's size, offset and scale.
    let shape = Buf { img: Image { width: p.img.width, height: p.img.height, data: Vec::new() }, offset: [0.0; 2], scale: p.scale };
    Some(composite_src(e, r, ctx, layer, &shape, src, canvas, opacity))
}

/// [`composite_layer`] of a GPU image `src` shaped like `shape`.
#[allow(clippy::too_many_arguments)]
fn composite_src(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, shape: &Buf, src: GpuImage, canvas: &mut GpuImage, opacity: f32) -> Option<()> {
    if opacity <= 0.0 {
        return Some(());
    }
    if r.track_matte(ctx, layer).is_none() && !layer.preserve_transparency {
        *canvas = place_src(e, r, ctx, layer, shape, src, canvas, layer.blend_mode, opacity, r.pipe().levels)?;
        return Some(());
    }
    let iso = place_src(e, r, ctx, layer, shape, src, &e.zeros(canvas.width, canvas.height), BlendMode::Normal, 1.0, None)?;
    composite_iso(e, r, ctx, layer, iso, canvas, opacity)
}

/// A 2D precomp layer, its nested comp rendered resident on the GPU (`walk::render` one level
/// down) instead of by the CPU compositor and uploaded every frame (`Renderer::layer_source`
/// renders nested comps on the CPU: depth > 0). Then the layer's effects (resident), its
/// placement, track matte / Preserve Transparency and blend, as for any layer. `None`: not this
/// kind of layer, or the nested comp needs the CPU path (masks, layer styles, proxies,
/// overrides, frame blending, nested motion-blur sampling; see `Renderer::precomp_source`);
/// `Some(None)`: the GPU failed.
fn draw_precomp(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, canvas: &mut GpuImage, opacity: f32) -> Option<Option<()>> {
    let has_styles = styles::active(ctx, layer);
    let has_masks = layer.masks().is_some_and(|m| !m.children.is_empty());
    if (has_styles || has_masks) && r.profile.is_some() {
        return None;
    }
    let (sub, item, lt, bs) = r.precomp_source(ctx, layer)?;
    // A nested comp the GPU can't take (nested too deep, over the texture limit, content it
    // declines) goes back to the CPU path for this layer only; only a device failure fails the
    // frame.
    let Some(mut src) = render(e, &sub, item, lt) else {
        return if e.g.check_health().is_ok() { None } else { Some(None) };
    };
    if has_masks {
        let mask_buf = r.precomp_mask_matte(ctx, layer, (src.width, src.height), bs)?;
        let Some(mask_tex) = e.g.upload_buf(&mask_buf) else { return Some(None) };
        src = ops::matte(e, &src, &mask_tex, effectcraft_project::MatteKind::Alpha);
    }
    let pipe = r.pipe();
    // `masked_source` quantises a non-solid source to the project's depth.
    if let Some(l) = pipe.levels {
        src = ops::quantize(e, &src, l);
    }
    let (mut img, offset, scale) = if layer.switches.effects && layer.effects().is_some_and(|f| !f.children.is_empty()) {
        // Effects run in effect space (0.7.0): from the layer bounds' corner.
        let o = ctx.effect_bounds(layer).1;
        let mut fx = crate::effects::GpuFx::new(e, src, [o[0] * bs, o[1] * bs], bs, pipe.levels);
        r.run_layer_effects_on(ctx, layer, &mut fx);
        let Some((img, off, sc)) = fx.finish() else { return Some(None) };
        (img, [off[0] - o[0] * sc, off[1] - o[1] * sc], sc)
    } else {
        (src, [0.0; 2], bs)
    };
    if img.width == 0 || img.height == 0 {
        return Some(Some(()));
    }
    if has_styles {
        let size = ctx.source_size(layer);
        let layer_size = if size.0 == 0 { [ctx.comp.width as f64, ctx.comp.height as f64] } else { [size.0 as f64, size.1 as f64] };
        let Some(gst) = crate::styles::render(e, ctx, layer, GBuf { img, offset, scale }, layer_size) else {
            return if e.g.check_health().is_ok() { None } else { Some(None) };
        };
        return Some(composite_gpu_styled(e, r, ctx, layer, gst, canvas, opacity));
    }
    if let Some(c) = pipe.to_blend() {
        img = ops::convert(e, &img, &c);
    }
    let shape = Buf { img: Image { width: img.width, height: img.height, data: Vec::new() }, offset, scale };
    if r.track_matte(ctx, layer).is_some() || layer.preserve_transparency {
        let Some(iso) = place_src(e, r, ctx, layer, &shape, img, &e.zeros(canvas.width, canvas.height), BlendMode::Normal, 1.0, None) else {
            return Some(None);
        };
        return Some(composite_iso(e, r, ctx, layer, iso, canvas, opacity));
    }
    Some(place_src(e, r, ctx, layer, &shape, img, canvas, layer.blend_mode, opacity, pipe.levels).map(|c| *canvas = c))
}

fn axis_aligned_covers_comp(m: &effectcraft_geom::Mat3, x0_l: f64, y0_l: f64, x1_l: f64, y1_l: f64, comp_w: f64, comp_h: f64) -> bool {
    if m.0[0][1].abs() > 1e-6 || m.0[1][0].abs() > 1e-6 || m.0[2][0].abs() > 1e-6 || m.0[2][1].abs() > 1e-6 || (m.0[2][2] - 1.0).abs() > 1e-6 {
        return false;
    }
    let x0 = m.0[0][0] * x0_l + m.0[0][2];
    let x1 = m.0[0][0] * x1_l + m.0[0][2];
    let y0 = m.0[1][1] * y0_l + m.0[1][2];
    let y1 = m.0[1][1] * y1_l + m.0[1][2];
    let (lo_x, hi_x) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    let (lo_y, hi_y) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
    lo_x <= 1e-4 && lo_y <= 1e-4 && hi_x >= comp_w - 1e-4 && hi_y >= comp_h - 1e-4
}

/// Whether an adjustment layer covers the whole canvas with uniform alpha = 1.0, allowing us to
/// skip rendering a footprint texture and copying a full-frame `image_rows` storage buffer.
fn full_canvas_adjustment_matte(r: &Renderer, ctx: &EvalCtx, layer: &Layer) -> bool {
    if r.opts.roi.is_some()
        || layer.preserve_transparency
        || r.track_matte(ctx, layer).is_some()
        || layer.masks().is_some_and(|m| !m.children.is_empty())
        || (r.opts.motion_blur && ctx.comp.enable_motion_blur && layer.switches.motion_blur)
        || layer.is_3d()
    {
        return false;
    }
    let LayerSource::Solid { item } = layer.source else {
        return false;
    };
    let Some(it) = ctx.project.item(item) else { return false };
    let effectcraft_project::ItemKind::Solid(s) = &it.kind else { return false };
    if s.width == 0 || s.height == 0 {
        return false;
    }
    let layer_m = ctx.layer_to_comp(layer).0;
    let m = match r.outer_matrix() {
        Some(outer) => outer * layer_m,
        None => layer_m,
    };
    axis_aligned_covers_comp(&m, 0.0, 0.0, f64::from(s.width), f64::from(s.height), f64::from(ctx.comp.width), f64::from(ctx.comp.height))
}

/// Same check for a cached non-Solid adjustment footprint (e.g. a full-canvas Shape layer).
fn full_canvas_foot_matte(e: &Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, foot: &Arc<Buf>) -> bool {
    if r.opts.roi.is_some()
        || layer.preserve_transparency
        || r.track_matte(ctx, layer).is_some()
        || (r.opts.motion_blur && ctx.comp.enable_motion_blur && layer.switches.motion_blur)
        || layer.is_3d()
        || foot.scale <= 0.0
        || foot.img.is_empty()
    {
        return false;
    }
    let layer_m = ctx.layer_to_comp(layer).0;
    let m = match r.outer_matrix() {
        Some(outer) => outer * layer_m,
        None => layer_m,
    };
    let x0_l = -foot.offset[0] / foot.scale;
    let y0_l = -foot.offset[1] / foot.scale;
    let x1_l = (f64::from(foot.img.width) - foot.offset[0]) / foot.scale;
    let y1_l = (f64::from(foot.img.height) - foot.offset[1]) / foot.scale;
    axis_aligned_covers_comp(&m, x0_l, y0_l, x1_l, y1_l, f64::from(ctx.comp.width), f64::from(ctx.comp.height)) && e.g.buf_is_opaque(foot)
}

/// Adjustment layer (`Renderer::draw_adjustment`): the effect stack runs on the comp below,
/// resident on the GPU (non-GPU effects read back, run on the CPU and upload), and the result
/// replaces the canvas inside the layer's footprint × track matte × opacity, or blends onto it in
/// the layer's blend mode when that isn't Normal. `None` = draw it on the CPU.
fn draw_adjustment(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, canvas: &mut GpuImage) -> Option<()> {
    let opacity = r.layer_opacity(ctx, layer);
    if opacity <= 0.0 {
        return Some(());
    }
    let (w, h) = (canvas.width, canvas.height);
    let pipe = r.pipe();
    // Effects run in the working space, not the linear blending space.
    let below = match pipe.from_blend() {
        Some(c) => ops::convert(e, canvas, &c),
        None => canvas.clone(),
    };
    let below_tex = below.texture.clone();
    let mut fx = crate::effects::GpuFx::new(e, below, [0.0; 2], r.opts.scale, pipe.levels);
    r.run_effects_on(ctx, layer, true, &mut fx);
    let (mut adjusted, offset, _) = fx.finish()?;
    // If every effect on a Normal adjustment layer was a no-op (e.g. identity Transform or
    // disabled effects), `canvas + (canvas - canvas) * matte * opacity == canvas` everywhere:
    // skip computing the footprint matte and allocating an `image_rows` buffer.
    if layer.blend_mode == BlendMode::Normal && adjusted.texture == below_tex && offset == [0.0; 2] && adjusted.width == w && adjusted.height == h {
        return Some(());
    }
    // An effect that changed the frame (Motion Tile's Output size): back onto the canvas.
    if let Some((dx, dy)) = effectcraft_effects::adjustment_crop(offset, [0.0; 2], (adjusted.width, adjusted.height), (w, h)) {
        adjusted = e.crop(&adjusted, dx, dy, w, h);
    }
    if adjusted.width != w || adjusted.height != h {
        return Some(());
    }
    if let Some(c) = pipe.to_blend() {
        adjusted = ops::convert(e, &adjusted, &c);
    }
    let matte = if full_canvas_adjustment_matte(r, ctx, layer) {
        None
    } else {
        let Some(foot) = r.adjustment_footprint(ctx, layer) else { return Some(()) };
        if full_canvas_foot_matte(e, r, ctx, layer, &foot) {
            None
        } else {
            let m = place(e, r, ctx, layer, &foot, &e.zeros(w, h), BlendMode::Normal, 1.0, None)?;
            Some(track_matte(e, r, ctx, layer, m, None)?)
        }
    };
    *canvas = match matte {
        None => {
            if layer.blend_mode == BlendMode::Normal {
                if (opacity - 1.0).abs() <= 1e-6 { adjusted } else { ops::lerp_img(e, canvas, &adjusted, opacity) }
            } else {
                ops::blend_full(e, canvas, &adjusted, layer.blend_mode, opacity, layer.id.0 as u32, None)
            }
        }
        Some(matte) => {
            if layer.blend_mode == BlendMode::Normal {
                ops::adjust_mix(e, canvas, &adjusted, &matte, opacity)
            } else {
                // The adjusted comp is a layer in that mode over the comp below (#2618).
                let iso = ops::matte(e, &adjusted, &matte, effectcraft_project::MatteKind::Alpha);
                ops::blend_full(e, canvas, &iso, layer.blend_mode, opacity, layer.id.0 as u32, None)
            }
        }
    };
    Some(())
}

fn composite_layer(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, buf: &Arc<Buf>, canvas: &mut GpuImage, opacity: f32) -> Option<()> {
    let matte = r.track_matte(ctx, layer).is_some();
    if !matte && !layer.preserve_transparency {
        // The comp is quantised after the layer (8/16 bpc) in the same pass.
        *canvas = place(e, r, ctx, layer, buf, canvas, layer.blend_mode, opacity, r.pipe().levels)?;
        return Some(());
    }
    // Render in isolation, then matte / preserve transparency, then blend.
    let iso = place(e, r, ctx, layer, buf, &e.zeros(canvas.width, canvas.height), BlendMode::Normal, 1.0, None)?;
    composite_iso(e, r, ctx, layer, iso, canvas, opacity)
}

/// Track matte / Preserve Transparency on an isolated layer render, then blend.
fn composite_iso(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, iso: GpuImage, canvas: &mut GpuImage, opacity: f32) -> Option<()> {
    composite_iso_with(e, r, ctx, layer, iso, canvas, opacity, None, r.pipe().levels)
}

/// `Renderer::composite_iso_with`: the matte from `matte_img` when given (a 3D matte drawn
/// through the camera), else the matte layer placed in 2D; the blend quantised to `levels`.
#[allow(clippy::too_many_arguments)]
fn composite_iso_with(
    e: &mut Enc,
    r: &Renderer,
    ctx: &EvalCtx,
    layer: &Layer,
    mut iso: GpuImage,
    canvas: &mut GpuImage,
    opacity: f32,
    matte_img: Option<GpuImage>,
    levels: Option<f32>,
) -> Option<()> {
    iso = track_matte(e, r, ctx, layer, iso, matte_img)?;
    if layer.preserve_transparency {
        iso = ops::preserve(e, &iso, canvas);
    }
    *canvas = ops::blend_full(e, canvas, &iso, layer.blend_mode, opacity, layer.id.0 as u32, levels);
    Some(())
}

/// `Renderer::apply_track_matte`: `img` (comp-sized) times the layer's track matte, if it has
/// one; `matte_img` as in [`composite_iso_with`].
fn track_matte(e: &mut Enc, r: &Renderer, ctx: &EvalCtx, layer: &Layer, img: GpuImage, matte_img: Option<GpuImage>) -> Option<GpuImage> {
    let Some((m, kind)) = r.track_matte(ctx, layer) else { return Some(img) };
    let empty_matte = |e: &Enc, img: GpuImage| -> Option<GpuImage> {
        match kind {
            effectcraft_project::MatteKind::AlphaInverted | effectcraft_project::MatteKind::LumaInverted => Some(img),
            effectcraft_project::MatteKind::Alpha | effectcraft_project::MatteKind::Luma => Some(e.zeros(img.width, img.height)),
        }
    };
    let mimg = match matte_img.filter(|i| (i.width, i.height) == (img.width, img.height)) {
        Some(i) => i,
        None => {
            if !m.is_active_at(ctx.time) {
                return empty_matte(e, img);
            }
            let mo = ctx.opacity(m) as f32;
            if mo <= 0.0 {
                return empty_matte(e, img);
            }
            let mut mimg = e.zeros(img.width, img.height);
            let has_fx = m.switches.effects && m.effects().is_some_and(|f| f.groups().any(|g| g.enabled));
            let gpu_collapsed = if m.masks().is_none_or(|ms| ms.children.is_empty()) && !styles::active(ctx, m) && !has_fx {
                r.collapsed(ctx, m).and_then(|collapsed| {
                    let iso = render_collapsed_iso(e, r, ctx, m, &collapsed, (img.width, img.height))?;
                    if (mo - 1.0).abs() <= 1e-6 { Some(iso) } else { Some(ops::lerp_img(e, &mimg, &iso, mo)) }
                })
            } else {
                None
            };
            let gpu_precomp = if gpu_collapsed.is_some() {
                gpu_collapsed
            } else if m.masks().is_none_or(|ms| ms.children.is_empty()) && !styles::active(ctx, m) {
                r.precomp_source(ctx, m).and_then(|(sub, item, lt, bs)| {
                    let mut src = render(e, &sub, item, lt)?;
                    let pipe = r.pipe();
                    if let Some(l) = pipe.levels {
                        src = ops::quantize(e, &src, l);
                    }
                    let (mut m_img, offset, scale) = if m.switches.effects && m.effects().is_some_and(|f| !f.children.is_empty()) {
                        let o = ctx.effect_bounds(m).1;
                        let mut fx = crate::effects::GpuFx::new(e, src, [o[0] * bs, o[1] * bs], bs, pipe.levels);
                        r.run_layer_effects_on(ctx, m, &mut fx);
                        let (im, off, sc) = fx.finish()?;
                        (im, [off[0] - o[0] * sc, off[1] - o[1] * sc], sc)
                    } else {
                        (src, [0.0; 2], bs)
                    };
                    if m_img.width == 0 || m_img.height == 0 {
                        return Some(mimg.clone());
                    }
                    if let Some(c) = pipe.to_blend() {
                        m_img = ops::convert(e, &m_img, &c);
                    }
                    let shape = Buf { img: Image { width: m_img.width, height: m_img.height, data: Vec::new() }, offset, scale };
                    place_src(e, r, ctx, m, &shape, m_img, &mimg, BlendMode::Normal, mo, None)
                })
            } else {
                None
            };
            if let Some(done) = gpu_precomp {
                mimg = done;
            } else if let Some(mb) = r.layer_buf(ctx, m) {
                if mb.img.is_empty() {
                    return empty_matte(e, img);
                }
                mimg = place(e, r, ctx, m, &mb, &mimg, BlendMode::Normal, mo, None)?;
            } else {
                return empty_matte(e, img);
            }
            mimg
        }
    };
    Some(ops::matte(e, &img, &mimg, kind))
}

/// A styled layer's buffer on the GPU (none when empty) and where it lands.
struct Placed {
    src: Option<GpuImage>,
    at: effectcraft_render::Placement,
}

impl Placed {
    fn gpu(src: GpuImage, at: effectcraft_render::Placement) -> Self {
        let src = if src.width == 0 || src.height == 0 { None } else { Some(src) };
        Self { src, at }
    }

    fn upload(e: &mut Enc, buf: &Arc<Buf>, at: effectcraft_render::Placement) -> Option<Self> {
        let src = if buf.img.is_empty() { None } else { Some(e.g.upload_buf(buf)?) };
        Some(Self { src, at })
    }

    fn warp(&self, e: &mut Enc, target: GpuImage, sample: usize, mode: BlendMode) -> GpuImage {
        let Some(src) = &self.src else {
            // An empty stencil covers nothing, so nothing below it shows through.
            return if matches!(mode, BlendMode::StencilAlpha | BlendMode::StencilLuma) { e.zeros(target.width, target.height) } else { target };
        };
        let opts = ops::WarpOptions { sampling: self.at.sampling, mode, opacity: 1.0, seed: self.at.seed };
        ops::warp_q(e, &target, src, &self.at.matrices[sample], opts, None, None)
    }
}

/// The exterior passes, bottom first, each composited in its own mode (the outside of a
/// Stroke included, for a Dissolve body drawn over them afterwards).
fn warp_passes(e: &mut Enc, mut img: GpuImage, passes: &[(Placed, styles::PassBlend)], sample: usize) -> GpuImage {
    for (pass, blend) in passes {
        img = pass.warp(e, img, sample, blend.mode);
    }
    img
}

/// One sub-sample of the stack, as the CPU's `warp_stack`: the `Own` passes in their modes,
/// then the body in `body_mode`, combined beside the outside of a Stroke where they share a
/// pixel (each share placed on transparency, then `ops::blend_beside` over the backdrop).
fn warp_stack(e: &mut Enc, mut img: GpuImage, passes: &[(Placed, styles::PassBlend)], body: &Placed, sample: usize, body_mode: BlendMode) -> GpuImage {
    let mut beside = None;
    for (pass, blend) in passes {
        match blend.coverage {
            styles::PassCoverage::Own => img = pass.warp(e, img, sample, blend.mode),
            styles::PassCoverage::BodyGap => beside = Some((pass, blend.mode)),
        }
    }
    match beside {
        Some((pass, mode)) => {
            let (w, h) = (img.width, img.height);
            let placed_body = body.warp(e, e.zeros(w, h), sample, BlendMode::Normal);
            let placed_ring = pass.warp(e, e.zeros(w, h), sample, BlendMode::Normal);
            ops::blend_beside(e, &img, &placed_body, &placed_ring, body_mode, mode, body.at.seed)
        }
        None => body.warp(e, img, sample, body_mode),
    }
}

/// The stack `draw` composites over `backdrop`, averaged over `samples` motion-blur sub-samples
/// as the CPU's `composite_styled` does.
fn average_samples(e: &mut Enc, backdrop: &GpuImage, samples: usize, draw: impl Fn(&mut Enc, usize, GpuImage) -> GpuImage) -> GpuImage {
    if samples <= 1 {
        return draw(e, 0, backdrop.clone());
    }
    let mut acc = e.zeros(backdrop.width, backdrop.height);
    let k = 1.0 / samples as f32;
    for i in 0..samples {
        let sample = draw(e, i, backdrop.clone());
        let opts = ops::WarpOptions { sampling: effectcraft_raster::Sampling::Nearest, mode: BlendMode::Normal, opacity: 1.0, seed: 0 };
        acc = ops::warp(e, &acc, &sample, &effectcraft_geom::Mat3::IDENTITY, opts, Some(k));
    }
    acc
}

/// Draw a processed layer buffer onto `target` (transform, motion blur sub-samples), quantising
/// the result to `levels` when set.
#[allow(clippy::too_many_arguments)]
fn place(
    e: &mut Enc,
    r: &Renderer,
    ctx: &EvalCtx,
    layer: &Layer,
    buf: &Arc<Buf>,
    target: &GpuImage,
    mode: BlendMode,
    opacity: f32,
    levels: Option<f32>,
) -> Option<GpuImage> {
    if buf.img.is_empty() || opacity <= 0.0 {
        return Some(target.clone());
    }
    let src = e.g.upload_buf(buf)?;
    place_src(e, r, ctx, layer, buf, src, target, mode, opacity, levels)
}

/// [`place`] of a GPU image `src` shaped like `buf`.
#[allow(clippy::too_many_arguments)]
fn place_src(
    e: &mut Enc,
    r: &Renderer,
    ctx: &EvalCtx,
    layer: &Layer,
    buf: &Buf,
    src: GpuImage,
    target: &GpuImage,
    mode: BlendMode,
    opacity: f32,
    levels: Option<f32>,
) -> Option<GpuImage> {
    let pl = r.placement(ctx, layer, buf);
    if let [m] = pl.matrices.as_slice() {
        return Some(ops::warp_q(e, target, &src, m, ops::WarpOptions { sampling: pl.sampling, mode, opacity, seed: pl.seed }, None, levels));
    }
    let mut acc = e.zeros(target.width, target.height);
    let k = 1.0 / pl.matrices.len() as f32;
    for m in &pl.matrices {
        acc = ops::warp(e, &acc, &src, m, ops::WarpOptions { sampling: pl.sampling, mode: BlendMode::Normal, opacity: 1.0, seed: 0 }, Some(k));
    }
    Some(ops::blend_full(e, target, &acc, mode, opacity, pl.seed, levels))
}
