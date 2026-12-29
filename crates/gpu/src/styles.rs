//! GPU Layer Styles (kernels in `shaders/styles.wgsl`, every entry point prefixed `sty_`):
//! exact GPU mirror of `effectcraft_render::styles::render`, keeping effects and styles
//! resident on the device without CPU readbacks or intermediate uploads.

use effectcraft_keyframe::Gradient;
use effectcraft_project::Layer;

const MAX_GRADIENT_STOPS: usize = 256;
use effectcraft_render::EvalCtx;
use effectcraft_render::styles::{self, Glow, MAX_PAD, PassBlend, PassCoverage, StrokeOutside, Styles};

use crate::context::{Enc, GpuImage, KernelImages, Params};
use crate::effects::{GBuf, gaussian_blur};
use crate::ops::mode_id;

/// Compute entry points in `styles.wgsl`.
pub(crate) const KERNELS: &[&str] = &[
    "sty_alpha",
    "sty_edt_hl",
    "sty_edt_hr",
    "sty_edt_v",
    "sty_grown_pass",
    "sty_scale_alpha",
    "sty_drop_shadow",
    "sty_outer_glow",
    "sty_bbox_rows",
    "sty_bbox_reduce",
    "sty_grad_eval",
    "sty_blend_clipped",
    "sty_color_overlay",
    "sty_satin",
    "sty_inner_glow",
    "sty_inner_shadow",
    "sty_stroke_in",
    "sty_stroke_out_body",
    "sty_stroke_out_pass",
    "sty_bevel_raw",
    "sty_bevel_shade",
    "sty_bevel_body",
    "sty_bevel_body_beside",
    "sty_bevel_ring",
];

/// Resident GPU styled layer: exterior passes (bottom first) and body, plus original content.
#[derive(Clone)]
pub(crate) struct GpuStyled {
    pub passes: Vec<(GBuf, PassBlend)>,
    pub body: GBuf,
    pub content: GBuf,
}

fn encode_gradient(gr: &Gradient) -> Vec<f32> {
    let cs = &gr.colors[..gr.colors.len().min(MAX_GRADIENT_STOPS)];
    let os = &gr.opacities[..gr.opacities.len().min(MAX_GRADIENT_STOPS)];
    let mut data = Vec::with_capacity(2 + cs.len() * 5 + os.len() * 2);
    data.push(cs.len() as f32);
    data.push(os.len() as f32);
    for &(pos, c) in cs {
        data.push(pos as f32);
        data.extend_from_slice(&c);
    }
    for &(pos, a) in os {
        data.push(pos as f32);
        data.push(a);
    }
    data
}

fn max_sdf_radius(st: &Styles, s: f64) -> u32 {
    let mut r = 0.0_f64;
    if let Some(d) = &st.drop
        && d.size * s * d.spread > 0.01
    {
        r = r.max(d.size * s * d.spread);
    }
    if let Some(d) = &st.inner_shadow
        && d.size * s * d.spread > 0.01
    {
        r = r.max(d.size * s * d.spread);
    }
    if let Some(g) = &st.outer_glow {
        if g.precise {
            r = r.max(g.size * s);
        } else if g.size * s * g.spread > 0.01 {
            r = r.max(g.size * s * g.spread);
        }
    }
    if let Some(g) = &st.inner_glow {
        if g.precise {
            r = r.max(g.size * s);
        } else if g.size * s * g.spread > 0.01 {
            r = r.max(g.size * s * g.spread);
        }
    }
    if let Some(sk) = &st.stroke {
        let (ro, ri) = sk.radii(s);
        r = r.max(f64::from(ro.max(ri)));
    }
    if let Some(bv) = &st.bevel
        && !(bv.technique == 0 && bv.style == 1)
    {
        r = r.max((bv.size * s).max(0.5));
    }
    (r.ceil() as u32).saturating_add(2)
}

fn needs_sdf(st: &Styles, s: f64) -> bool {
    st.drop.as_ref().is_some_and(|d| d.size * s * d.spread > 0.01)
        || st.inner_shadow.as_ref().is_some_and(|d| d.size * s * d.spread > 0.01)
        || st.outer_glow.as_ref().is_some_and(|g| g.precise || g.size * s * g.spread > 0.01)
        || st.inner_glow.as_ref().is_some_and(|g| g.precise || g.size * s * g.spread > 0.01)
        || st.stroke.is_some()
        || st.bevel.as_ref().is_some_and(|b| !(b.technique == 0 && b.style == 1))
}

fn compute_sdf(e: &mut Enc, content: &GpuImage, max_r: u32) -> GpuImage {
    let (w, h) = (content.width, content.height);
    let hl = e.scratch(w, h);
    e.dispatch("sty_edt_hl", &Params::default(), KernelImages { src: content, aux: None, out: &hl }, None, (h.div_ceil(64), 1));
    let hr = e.scratch(w, h);
    e.dispatch("sty_edt_hr", &Params::default(), KernelImages { src: &hl, aux: None, out: &hr }, None, (h.div_ceil(64), 1));
    let mut p = Params::default();
    p.u[0][0] = max_r.max(2);
    let sdf = e.scratch(w, h);
    e.pixels("sty_edt_v", &p, &hr, None, &sdf, None);
    sdf
}

fn alpha_plane(e: &mut Enc, content: &GpuImage, invert: bool) -> GpuImage {
    let mut p = Params::default();
    p.u[0][0] = u32::from(invert);
    let out = e.scratch(content.width, content.height);
    e.pixels("sty_alpha", &p, content, None, &out, None);
    out
}

fn soft_shape(e: &mut Enc, content: &GpuImage, sdf: Option<&GpuImage>, size: f64, spread: f64, inverse: bool) -> GpuImage {
    let hard = size * spread;
    let base = if hard > 0.01 {
        let mut p = Params::default();
        p.u[0][0] = u32::from(inverse);
        p.f[0][0] = hard as f32;
        let out = e.scratch(content.width, content.height);
        e.pixels("sty_grown_pass", &p, sdf.unwrap_or(content), None, &out, None);
        out
    } else {
        alpha_plane(e, content, inverse)
    };
    let sigma = (size - hard).max(0.0) / 2.0;
    if sigma > 0.05 { gaussian_blur(e, &base, sigma, sigma, true) } else { base }
}

fn scale_alpha(e: &mut Enc, img: &GpuImage, factor: f32) -> GpuImage {
    let mut p = Params::default();
    p.f[0][0] = factor;
    let out = e.scratch(img.width, img.height);
    e.pixels("sty_scale_alpha", &p, img, None, &out, None);
    out
}

fn glow_src(e: &mut Enc, content: &GpuImage, sdf: Option<&GpuImage>, g: &Glow, s: f64, inner: bool) -> (GpuImage, f32, f32) {
    let size = g.size * s;
    let hard = (size * g.spread) as f32;
    let soft = (size as f32 - hard).max(0.5);
    if g.precise {
        (sdf.unwrap_or(content).clone(), hard, soft)
    } else {
        (soft_shape(e, content, sdf, size, g.spread, inner), hard, soft)
    }
}

/// Render all Layer Styles on `content` directly on the GPU. Returns `None` if padding exceeds
/// texture limits or any style shader failed to build.
pub(crate) fn render(e: &mut Enc, ctx: &EvalCtx, layer: &Layer, content: GBuf, layer_size: [f64; 2]) -> Option<GpuStyled> {
    let Some(g) = styles::group(layer) else {
        return Some(GpuStyled {
            passes: vec![],
            body: GBuf { img: content.img.clone(), offset: content.offset, scale: content.scale },
            content,
        });
    };
    let st = styles::evaluate(ctx, layer, g);
    let bl = styles::blending(ctx, layer);
    let s = content.scale.max(1e-6);
    let pad = ((styles::reach(&st) * s).ceil() + 2.0).min(MAX_PAD) as u32;
    let orig_content = GBuf { img: content.img.clone(), offset: content.offset, scale: content.scale };
    let mut buf = content;
    if buf.img.width == 0 || buf.img.height == 0 {
        return Some(GpuStyled { passes: vec![], body: buf, content: orig_content });
    }
    buf.pad(e, pad)?;
    let (w, h) = (buf.img.width, buf.img.height);
    let seed = layer.id.0 as u32;
    e.take_missing();

    let sdf = if needs_sdf(&st, s) { Some(compute_sdf(e, &buf.img, max_sdf_radius(&st, s))) } else { None };
    let mut content_rows: Option<(wgpu::Buffer, u32)> = None;
    let get_rows = |e: &mut Enc, slot: &mut Option<(wgpu::Buffer, u32)>, img: &GpuImage| -> (wgpu::Buffer, u32) {
        if let Some((b, st)) = slot {
            return (b.clone(), *st);
        }
        let pair = e.image_rows(img);
        *slot = Some((pair.0.clone(), pair.1));
        pair
    };

    // Exterior passes
    let mut passes = Vec::new();
    if let Some(ds) = &st.drop {
        let shape = soft_shape(e, &buf.img, sdf.as_ref(), ds.size * s, ds.spread, false);
        let mut p = Params::default();
        p.u[0] = [u32::from(ds.knocks_out), seed, 0, 0];
        p.f[0] = [ds.color[0], ds.color[1], ds.color[2], ds.opacity];
        p.f[1] = [(ds.offset[0] * s) as f32, (ds.offset[1] * s) as f32, ds.noise, 0.0];
        let out = e.scratch(w, h);
        e.pixels("sty_drop_shadow", &p, &shape, Some(&buf.img), &out, None);
        passes.push((GBuf { img: out, offset: buf.offset, scale: buf.scale }, PassBlend { mode: ds.mode, coverage: PassCoverage::Own }));
    }
    if let Some(gl) = &st.outer_glow {
        let (src, hard, soft) = glow_src(e, &buf.img, sdf.as_ref(), gl, s, false);
        let grad_buf = gl.gradient.as_ref().map(|gr| e.data(&encode_gradient(gr)));
        let mut p = Params::default();
        p.u[0] = [u32::from(gl.precise), u32::from(grad_buf.is_some()), seed ^ 0x5a5a, 0];
        p.f[0] = [gl.color[0], gl.color[1], gl.color[2], gl.opacity];
        p.f[1] = [hard, soft, gl.range as f32, gl.noise];
        p.f[2] = [gl.jitter, 0.0, 0.0, 0.0];
        let out = e.scratch(w, h);
        e.pixels("sty_outer_glow", &p, &src, Some(&buf.img), &out, grad_buf.as_ref());
        passes.push((GBuf { img: out, offset: buf.offset, scale: buf.scale }, PassBlend { mode: gl.mode, coverage: PassCoverage::Own }));
    }

    // Body + interior styles
    let mut body = buf.img.clone();
    if !bl.interior_group && bl.fill < 1.0 {
        body = scale_alpha(e, &body, bl.fill);
    }
    if let Some(go) = &st.gradient {
        let bbox_tex = if go.align {
            let rows = e.scratch(1, h);
            e.dispatch("sty_bbox_rows", &Params::default(), KernelImages { src: &buf.img, aux: None, out: &rows }, None, (h.div_ceil(64), 1));
            let b1 = e.scratch(1, 1);
            e.dispatch("sty_bbox_reduce", &Params::default(), KernelImages { src: &rows, aux: None, out: &b1 }, None, (1, 1));
            b1
        } else {
            e.zeros(1, 1)
        };
        let (x0, y0) = buf.to_px([0.0, 0.0]);
        let (x1, y1) = buf.to_px(layer_size);
        let rad = go.angle.to_radians();
        let grad_buf = e.data(&encode_gradient(&go.gradient));
        let mut p = Params::default();
        p.u[0] = [go.style, u32::from(go.reverse), u32::from(go.align), 0];
        p.f[0] = [rad.cos() as f32, (-rad.sin()) as f32, rad as f32, go.scale as f32];
        p.f[1] = [(go.offset[0] * s) as f32, (go.offset[1] * s) as f32, go.opacity, 0.0];
        p.f[2] = [x0 as f32, y0 as f32, x1 as f32, y1 as f32];
        let eval = e.scratch(w, h);
        e.pixels("sty_grad_eval", &p, &bbox_tex, None, &eval, Some(&grad_buf));
        let (rows, stride) = get_rows(e, &mut content_rows, &buf.img);
        let mut bp = Params::default();
        bp.u[0] = [mode_id(go.mode), seed, stride, 0];
        let next = e.scratch(w, h);
        e.pixels("sty_blend_clipped", &bp, &body, Some(&eval), &next, Some(&rows));
        body = next;
    }
    if let Some(co) = &st.color {
        let mut p = Params::default();
        p.u[0] = [mode_id(co.mode), seed, 0, 0];
        p.f[0] = [co.color[0], co.color[1], co.color[2], co.opacity];
        let next = e.scratch(w, h);
        e.pixels("sty_color_overlay", &p, &body, Some(&buf.img), &next, None);
        body = next;
    }
    if let Some(sa) = &st.satin {
        let ap = alpha_plane(e, &buf.img, false);
        let sigma = sa.size * s / 2.0;
        let blurred = if sigma > 0.05 { gaussian_blur(e, &ap, sigma, sigma, true) } else { ap };
        let (rows, stride) = get_rows(e, &mut content_rows, &buf.img);
        let mut p = Params::default();
        p.u[0] = [mode_id(sa.mode), seed, stride, u32::from(sa.invert)];
        p.f[0] = [sa.color[0], sa.color[1], sa.color[2], sa.opacity];
        p.f[1] = [(sa.offset[0] * s) as f32, (sa.offset[1] * s) as f32, 0.0, 0.0];
        let next = e.scratch(w, h);
        e.pixels("sty_satin", &p, &body, Some(&blurred), &next, Some(&rows));
        body = next;
    }
    if let Some(gl) = &st.inner_glow {
        let (src, hard, soft) = glow_src(e, &buf.img, sdf.as_ref(), gl, s, true);
        let grad_buf = gl.gradient.as_ref().map(|gr| e.data(&encode_gradient(gr)));
        let mut p = Params::default();
        p.u[0] = [u32::from(gl.precise), u32::from(grad_buf.is_some()), u32::from(gl.center), seed ^ 0x3c3c];
        p.f[0] = [gl.color[0], gl.color[1], gl.color[2], gl.opacity];
        p.f[1] = [hard, soft, gl.range as f32, gl.noise];
        p.f[2] = [gl.jitter, 0.0, 0.0, 0.0];
        let eval = e.scratch(w, h);
        e.pixels("sty_inner_glow", &p, &src, None, &eval, grad_buf.as_ref());
        let (rows, stride) = get_rows(e, &mut content_rows, &buf.img);
        let mut bp = Params::default();
        bp.u[0] = [mode_id(gl.mode), seed, stride, 0];
        let next = e.scratch(w, h);
        e.pixels("sty_blend_clipped", &bp, &body, Some(&eval), &next, Some(&rows));
        body = next;
    }
    if let Some(is) = &st.inner_shadow {
        let shape = soft_shape(e, &buf.img, sdf.as_ref(), is.size * s, is.spread, true);
        let (rows, stride) = get_rows(e, &mut content_rows, &buf.img);
        let mut p = Params::default();
        p.u[0] = [mode_id(is.mode), seed, stride, seed ^ 0x1234];
        p.f[0] = [is.color[0], is.color[1], is.color[2], is.opacity];
        p.f[1] = [(is.offset[0] * s) as f32, (is.offset[1] * s) as f32, is.noise, 0.0];
        let next = e.scratch(w, h);
        e.pixels("sty_inner_shadow", &p, &body, Some(&shape), &next, Some(&rows));
        body = next;
    }
    if bl.interior_group && bl.fill < 1.0 {
        body = scale_alpha(e, &body, bl.fill);
    }

    // Stroke
    let mut ring_pass: Option<(GpuImage, effectcraft_color::BlendMode)> = None;
    if let Some(sk) = &st.stroke {
        let sd = sdf.as_ref()?;
        let (r_out, r_in) = sk.radii(s);
        if r_in > 0.0 {
            let mut p = Params::default();
            p.u[0] = [mode_id(sk.mode), seed, 0, 0];
            p.f[0] = [sk.color[0], sk.color[1], sk.color[2], sk.opacity];
            p.f[1][0] = r_in;
            let next = e.scratch(w, h);
            e.pixels("sty_stroke_in", &p, &body, Some(sd), &next, None);
            body = next;
        }
        match st.stroke_outside().map(|(_, o)| o) {
            Some(StrokeOutside::InBody) => {
                let mut p = Params::default();
                p.f[0] = [sk.color[0], sk.color[1], sk.color[2], sk.opacity];
                p.f[1][0] = r_out;
                let next = e.scratch(w, h);
                e.pixels("sty_stroke_out_body", &p, &body, Some(sd), &next, None);
                body = next;
            }
            Some(StrokeOutside::Pass) => {
                let mut p = Params::default();
                p.f[0] = [sk.color[0], sk.color[1], sk.color[2], sk.opacity];
                p.f[1][0] = r_out;
                let ring = e.scratch(w, h);
                e.pixels("sty_stroke_out_pass", &p, sd, None, &ring, None);
                ring_pass = Some((ring, sk.mode));
            }
            None => {}
        }
    }

    // Bevel and Emboss
    if let Some(bv) = &st.bevel {
        let size = (bv.size * s).max(0.5) as f32;
        let mut height = if bv.technique == 0 && bv.style == 1 {
            let ap = alpha_plane(e, &buf.img, false);
            let sigma = (size as f64 * 0.42).max(0.5);
            gaussian_blur(e, &ap, sigma, sigma, true)
        } else {
            let sd = sdf.as_ref()?;
            let mut p = Params::default();
            p.u[0][0] = bv.style;
            p.f[0][0] = size;
            let raw = e.scratch(w, h);
            e.pixels("sty_bevel_raw", &p, sd, None, &raw, None);
            let sigma = match bv.technique {
                0 => (size as f64 * 0.42).max(0.5),
                2 => 1.5,
                _ => 0.75,
            };
            gaussian_blur(e, &raw, sigma, sigma, true)
        };
        if bv.soften > 0.0 {
            let sg = bv.soften * s / 2.0;
            if sg > 0.05 {
                height = gaussian_blur(e, &height, sg, sg, true);
            }
        }
        let sign = if bv.down { -1.0 } else { 1.0 };
        let scale = match bv.technique {
            1 => (size as f64 * 0.33).max(1.0),
            2 => (size as f64 * 0.50).max(1.0),
            _ => size as f64,
        };
        let k = (scale * bv.depth) as f32 * sign;
        let (th, al) = (bv.angle.to_radians(), bv.altitude.to_radians());
        let light = [(al.cos() * th.cos()) as f32, (-al.cos() * th.sin()) as f32, al.sin() as f32];
        let mut sp = Params::default();
        sp.u[0][0] = bv.style;
        sp.f[0] = [light[0], light[1], light[2], k];
        sp.f[1] = [size, bv.hl.2, bv.sh.2, 0.0];
        let region_src = if bv.style == 1 { &buf.img } else { sdf.as_ref()? };
        let shade = e.scratch(w, h);
        e.pixels("sty_bevel_shade", &sp, &height, Some(region_src), &shade, None);

        for (use_shd, (mode, col, _)) in [(1u32, bv.sh), (0u32, bv.hl)] {
            if let Some((ring, _)) = &mut ring_pass {
                let (rrows, rstride) = e.image_rows(ring);
                let mut bp = Params::default();
                bp.u[0] = [mode_id(mode), seed, use_shd, rstride];
                bp.f[0] = [col[0], col[1], col[2], 0.0];
                let nb = e.scratch(w, h);
                e.pixels("sty_bevel_body_beside", &bp, &body, Some(&shade), &nb, Some(&rrows));
                body = nb;
                let nr = e.scratch(w, h);
                e.pixels("sty_bevel_ring", &bp, ring, Some(&shade), &nr, None);
                *ring = nr;
            } else {
                let mut bp = Params::default();
                bp.u[0] = [mode_id(mode), seed, use_shd, 0];
                bp.f[0] = [col[0], col[1], col[2], 0.0];
                let nb = e.scratch(w, h);
                e.pixels("sty_bevel_body", &bp, &body, Some(&shade), &nb, None);
                body = nb;
            }
        }
    }

    if let Some((img, mode)) = ring_pass {
        passes.push((GBuf { img, offset: buf.offset, scale: buf.scale }, PassBlend { mode, coverage: PassCoverage::BodyGap }));
    }
    if e.take_missing() {
        return None;
    }
    Some(GpuStyled {
        passes,
        body: GBuf { img: body, offset: buf.offset, scale: buf.scale },
        content: orig_content,
    })
}
