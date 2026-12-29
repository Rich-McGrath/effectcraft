// ---------------------------------------------------------------- Layer Styles (styles.rs)
//
// Operation-for-operation GPU port of effectcraft_render::styles::render:
// exact 2-pass horizontal + early-exit vertical Euclidean signed distance field,
// Drop Shadow, Outer Glow, Gradient Overlay (with GPU-side alignWithLayer bbox reduction),
// Color Overlay, Satin, Inner Glow, Inner Shadow, Stroke (inside/outside/pass), and
// Bevel & Emboss (Smooth / Chisel Hard / Chisel Soft).

fn sty_grown(sdf: f32, r: f32) -> f32 {
    return clamp(r + 0.5 - sdf, 0.0, 1.0);
}

fn sty_noisy(a: f32, noise: f32, x: u32, y: u32, seed: u32) -> f32 {
    if (noise <= 0.0) {
        return a;
    }
    return a * (1.0 - noise * hash_noise(x, y, seed));
}

fn sty_blend_style(mode: u32, seed: u32, x: u32, y: u32, dst: vec4<f32>, c: vec3<f32>, a: f32) -> vec4<f32> {
    var n = 0.5;
    if (mode == 1u) {
        n = hash_noise(x, y, seed);
    }
    return blend_pixel(mode, dst, vec4<f32>(c * a, a), n);
}

// Sample Gradient encoded in `data`:
// data[0] = nc (f32), data[1] = na (f32)
// data[2 .. 2 + 5*nc]: (pos, r, g, b, a)
// data[2 + 5*nc .. 2 + 5*nc + 2*na]: (pos, opacity)
fn sty_sample_gradient(t_in: f32) -> vec4<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let nc = u32(data[0]);
    let na = u32(data[1]);
    var col = vec4<f32>(1.0);
    if (nc > 0u) {
        let p0 = data[2u];
        if (t <= p0 || nc == 1u) {
            col = vec4<f32>(data[3u], data[4u], data[5u], data[6u]);
        } else {
            var found = false;
            for (var i = 0u; i + 1u < nc; i++) {
                let b0 = 2u + i * 5u;
                let b1 = b0 + 5u;
                let t0 = data[b0];
                let t1 = data[b1];
                if (t <= t1) {
                    let f = (t - t0) / max(t1 - t0, 1e-12);
                    let c0 = vec4<f32>(data[b0 + 1u], data[b0 + 2u], data[b0 + 3u], data[b0 + 4u]);
                    let c1 = vec4<f32>(data[b1 + 1u], data[b1 + 2u], data[b1 + 3u], data[b1 + 4u]);
                    col = c0 + (c1 - c0) * f;
                    found = true;
                    break;
                }
            }
            if (!found) {
                let bl = 2u + (nc - 1u) * 5u;
                col = vec4<f32>(data[bl + 1u], data[bl + 2u], data[bl + 3u], data[bl + 4u]);
            }
        }
    }
    var op = 1.0;
    let abase = 2u + nc * 5u;
    if (na > 0u) {
        let p0 = data[abase];
        if (t <= p0 || na == 1u) {
            op = data[abase + 1u];
        } else {
            var found = false;
            for (var i = 0u; i + 1u < na; i++) {
                let b0 = abase + i * 2u;
                let b1 = b0 + 2u;
                let t0 = data[b0];
                let t1 = data[b1];
                if (t <= t1) {
                    let f = (t - t0) / max(t1 - t0, 1e-12);
                    op = data[b0 + 1u] + (data[b1 + 1u] - data[b0 + 1u]) * f;
                    found = true;
                    break;
                }
            }
            if (!found) {
                let bl = abase + (na - 1u) * 2u;
                op = data[bl + 1u];
            }
        }
    }
    return vec4<f32>(col.xyz, col.w * op);
}

fn sty_glow_color(has_grad: bool, color: vec3<f32>, range_v: f32, jitter: f32, v_in: f32, x: u32, y: u32) -> vec4<f32> {
    let v = powz(clamp(v_in, 0.0, 1.0), 0.5 / range_v);
    if (!has_grad) {
        return vec4<f32>(color, v);
    }
    var j = 0.0;
    if (jitter > 0.0) {
        j = (hash_noise(x, y, 77u) - 0.5) * jitter;
    }
    let c = sty_sample_gradient(1.0 - v + j);
    return vec4<f32>(c.xyz, c.w * min(v * 8.0, 1.0));
}

// Extract content alpha (or 1 - alpha when u[0].x != 0) into all 4 channels for gaussian_blur.
@compute @workgroup_size(16, 16)
fn sty_alpha(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var a = textureLoad(src, p, 0).w;
    if (P.u[0].x != 0u) {
        a = 1.0 - a;
    }
    textureStore(out, p, vec4<f32>(a, a, a, a));
}

// Horizontal EDT pass 1 (left-to-right): writes (d_in_left, d_out_left, alpha, 0).
@compute @workgroup_size(64, 1)
fn sty_edt_hl(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let y = i32(gid.x);
    if (y >= dims.y) {
        return;
    }
    var d_in = 1e5;
    var d_out = 1e5;
    for (var x = 0; x < dims.x; x++) {
        let a = textureLoad(src, vec2<i32>(x, y), 0).w;
        if (a >= 0.5) {
            d_in = 0.0;
            d_out = min(d_out + 1.0, 1e5);
        } else {
            d_in = min(d_in + 1.0, 1e5);
            d_out = 0.0;
        }
        textureStore(out, vec2<i32>(x, y), vec4<f32>(d_in, d_out, a, 0.0));
    }
}

// Horizontal EDT pass 2 (right-to-left): combines left & right into exact horizontal distances.
@compute @workgroup_size(64, 1)
fn sty_edt_hr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let y = i32(gid.x);
    if (y >= dims.y) {
        return;
    }
    var d_in = 1e5;
    var d_out = 1e5;
    for (var x = dims.x - 1; x >= 0; x--) {
        let v = textureLoad(src, vec2<i32>(x, y), 0);
        let a = v.z;
        if (a >= 0.5) {
            d_in = 0.0;
            d_out = min(d_out + 1.0, 1e5);
        } else {
            d_in = min(d_in + 1.0, 1e5);
            d_out = 0.0;
        }
        textureStore(out, vec2<i32>(x, y), vec4<f32>(min(v.x, d_in), min(v.y, d_out), a, 0.0));
    }
}

// Exact vertical EDT pass + anti-aliased SDF construction (matches styles::sdf for |d| <= max_r).
// u[0].x = max_r. Output: (sdf, alpha, 0, 0).
@compute @workgroup_size(16, 16)
fn sty_edt_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let cur = textureLoad(src, p, 0);
    let a = cur.z;
    if (a > 0.0 && a < 1.0) {
        textureStore(out, p, vec4<f32>(0.5 - a, a, 0.0, 0.0));
        return;
    }
    let inside = a >= 0.5;
    let d0 = select(cur.x, cur.y, inside);
    var best = min(d0 * d0, 1e10);
    let max_r = i32(P.u[0].x);
    for (var dy = 1; dy <= max_r; dy++) {
        let dy2 = f32(dy * dy);
        if (dy2 >= best) {
            break;
        }
        if (p.y - dy >= 0) {
            let v = textureLoad(src, vec2<i32>(p.x, p.y - dy), 0);
            let dx = select(v.x, v.y, inside);
            best = min(best, dx * dx + dy2);
        }
        if (p.y + dy < dims.y) {
            let v = textureLoad(src, vec2<i32>(p.x, p.y + dy), 0);
            let dx = select(v.x, v.y, inside);
            best = min(best, dx * dx + dy2);
        }
    }
    let dist = sqrt(best);
    let sdf = select(dist - 0.5, -(dist - 0.5), inside);
    textureStore(out, p, vec4<f32>(sdf, a, 0.0, 0.0));
}

// Grown coverage from SDF: u[0].x = inverse, f[0].x = hard radius.
@compute @workgroup_size(16, 16)
fn sty_grown_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var v = textureLoad(src, p, 0).x;
    if (P.u[0].x != 0u) {
        v = -v;
    }
    let g = sty_grown(v, P.f[0].x);
    textureStore(out, p, vec4<f32>(g, g, g, g));
}

// Scale premultiplied RGBA by f[0].x (Fill Opacity).
@compute @workgroup_size(16, 16)
fn sty_scale_alpha(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    textureStore(out, p, textureLoad(src, p, 0) * P.f[0].x);
}

// Drop Shadow exterior pass: src = soft shape, aux = padded content.
// u[0] = (knocks_out, seed, 0, 0)
// f[0] = (r, g, b, opacity)
// f[1] = (off_x, off_y, noise, 0)
@compute @workgroup_size(16, 16)
fn sty_drop_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let sx = f32(p.x) + 0.5 - P.f[1].x;
    let sy = f32(p.y) + 0.5 - P.f[1].y;
    var a = sample_bilinear_clamped(src, sx, sy).x * P.f[0].w;
    if (P.u[0].x != 0u) {
        a = a * (1.0 - textureLoad(aux, p, 0).w);
    }
    a = clamp(sty_noisy(a, P.f[1].z, gid.x, gid.y, P.u[0].y), 0.0, 1.0);
    textureStore(out, p, vec4<f32>(P.f[0].xyz * a, a));
}

// Outer Glow exterior pass: src = sdf (if precise) or soft shape, aux = padded content, data = gradient.
// u[0] = (precise, has_grad, seed, 0)
// f[0] = (r, g, b, opacity)
// f[1] = (hard, soft, range, noise)
// f[2] = (jitter, 0, 0, 0)
@compute @workgroup_size(16, 16)
fn sty_outer_glow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let sv = textureLoad(src, p, 0).x;
    var v: f32;
    if (P.u[0].x != 0u) {
        v = clamp(1.0 - max(sv - P.f[1].x, 0.0) / P.f[1].y, 0.0, 1.0);
    } else {
        v = min(sv * 2.0, 1.0);
    }
    let gc = sty_glow_color(P.u[0].y != 0u, P.f[0].xyz, P.f[1].z, P.f[2].x, v, gid.x, gid.y);
    let alpha = textureLoad(aux, p, 0).w;
    let a = clamp(sty_noisy(gc.w * P.f[0].w * (1.0 - alpha), P.f[1].w, gid.x, gid.y, P.u[0].z), 0.0, 1.0);
    textureStore(out, p, vec4<f32>(gc.xyz * a, a));
}

// Per-row bounding box of content alpha > 0.5 and > 1e-6 (writes 1 x H texture).
@compute @workgroup_size(64, 1)
fn sty_bbox_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(src));
    let y = i32(gid.x);
    if (y >= dims.y) {
        return;
    }
    var hi0 = -1.0;
    var hi1 = -1.0;
    var lo0 = -1.0;
    var lo1 = -1.0;
    for (var x = 0; x < dims.x; x++) {
        let a = textureLoad(src, vec2<i32>(x, y), 0).w;
        if (a > 0.5) {
            if (hi0 < 0.0) {
                hi0 = f32(x);
            }
            hi1 = f32(x + 1);
        }
        if (a > 1e-6) {
            if (lo0 < 0.0) {
                lo0 = f32(x);
            }
            lo1 = f32(x + 1);
        }
    }
    textureStore(out, vec2<i32>(0, y), vec4<f32>(hi0, hi1, lo0, lo1));
}

// Reduce 1 x H row bounds to 1 x 1 (x0, y0, x1, y1).
@compute @workgroup_size(1, 1)
fn sty_bbox_reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u || gid.y != 0u) {
        return;
    }
    let h = i32(textureDimensions(src).y);
    var hx0 = 1e9;
    var hy0 = 1e9;
    var hx1 = -1.0;
    var hy1 = -1.0;
    var lx0 = 1e9;
    var ly0 = 1e9;
    var lx1 = -1.0;
    var ly1 = -1.0;
    for (var y = 0; y < h; y++) {
        let r = textureLoad(src, vec2<i32>(0, y), 0);
        if (r.x >= 0.0) {
            hx0 = min(hx0, r.x);
            hx1 = max(hx1, r.y);
            hy0 = min(hy0, f32(y));
            hy1 = f32(y + 1);
        }
        if (r.z >= 0.0) {
            lx0 = min(lx0, r.z);
            lx1 = max(lx1, r.w);
            ly0 = min(ly0, f32(y));
            ly1 = f32(y + 1);
        }
    }
    if (hx1 >= 0.0) {
        textureStore(out, vec2<i32>(0, 0), vec4<f32>(hx0, hy0, hx1, hy1));
    } else if (lx1 >= 0.0) {
        textureStore(out, vec2<i32>(0, 0), vec4<f32>(lx0, ly0, lx1, ly1));
    } else {
        textureStore(out, vec2<i32>(0, 0), vec4<f32>(0.0, 0.0, 1.0, 1.0));
    }
}

// Evaluate Gradient Overlay straight (r, g, b, alpha) at every pixel.
// src = 1x1 bbox texture (when align != 0), data = gradient stops.
// u[0] = (style, reverse, align, 0)
// f[0] = (ux, uy, angle_rad, scale)
// f[1] = (off_x_px, off_y_px, opacity, 0)
// f[2] = (x0, y0, x1, y1) (when align == 0)
@compute @workgroup_size(16, 16)
fn sty_grad_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var bb = P.f[2];
    if (P.u[0].z != 0u) {
        bb = textureLoad(src, vec2<i32>(0, 0), 0);
    }
    let cx = (bb.x + bb.z) * 0.5 + P.f[1].x;
    let cy = (bb.y + bb.w) * 0.5 + P.f[1].y;
    let hw = (bb.z - bb.x) * 0.5;
    let hh = (bb.w - bb.y) * 0.5;
    let ux = P.f[0].x;
    let uy = P.f[0].y;
    let sc = P.f[0].w;
    let ext = max(abs(hw * ux) + abs(hh * uy), 1e-3) * sc;
    let radius = max(max(hw, hh), 1e-3) * sc;
    let px = f32(p.x) + 0.5 - cx;
    let py = f32(p.y) + 0.5 - cy;
    let along = px * ux + py * uy;
    let across = -px * uy + py * ux;
    var t: f32;
    switch (P.u[0].x) {
        case 1u: { t = sqrt(px * px + py * py) / radius; }
        case 2u: {
            let a = atan2(-py, px) - P.f[0].z;
            let u = a / 6.283185307179586;
            t = u - floor(u);
        }
        case 3u: { t = abs(along) / ext; }
        case 4u: { t = (abs(along) + abs(across)) / ext; }
        default: { t = 0.5 + along / (2.0 * ext); }
    }
    if (P.u[0].y != 0u) {
        t = 1.0 - t;
    }
    let c = sty_sample_gradient(clamp(t, 0.0, 1.0));
    textureStore(out, p, vec4<f32>(c.xyz, c.w * P.f[1].z));
}

// Blend straight-colour/alpha `aux` clipped to content alpha in `data` rows onto `src` (body).
// u[0] = (mode, seed, row_stride_px, 0)
@compute @workgroup_size(16, 16)
fn sty_blend_clipped(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var d = textureLoad(src, p, 0);
    let k = data[(gid.y * P.u[0].z + gid.x) * 4u + 3u];
    if (k > 0.0) {
        let ca = textureLoad(aux, p, 0);
        if (ca.w > 0.0) {
            d = sty_blend_style(P.u[0].x, P.u[0].y, gid.x, gid.y, d / k, ca.xyz, ca.w) * k;
        }
    }
    textureStore(out, p, d);
}

// Color Overlay: src = body, aux = content (alpha clip).
// u[0] = (mode, seed, 0, 0), f[0] = (r, g, b, opacity)
@compute @workgroup_size(16, 16)
fn sty_color_overlay(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var d = textureLoad(src, p, 0);
    let k = textureLoad(aux, p, 0).w;
    let a = P.f[0].w;
    if (k > 0.0 && a > 0.0) {
        d = sty_blend_style(P.u[0].x, P.u[0].y, gid.x, gid.y, d / k, P.f[0].xyz, a) * k;
    }
    textureStore(out, p, d);
}

// Satin: src = body, aux = blurred alpha, data = content rows.
// u[0] = (mode, seed, row_stride_px, invert)
// f[0] = (r, g, b, opacity), f[1] = (off_x, off_y, 0, 0)
@compute @workgroup_size(16, 16)
fn sty_satin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var d = textureLoad(src, p, 0);
    let k = data[(gid.y * P.u[0].z + gid.x) * 4u + 3u];
    if (k > 0.0) {
        let fx = f32(p.x) + 0.5;
        let fy = f32(p.y) + 0.5;
        let a1 = sample_bilinear_clamped(aux, fx - P.f[1].x, fy - P.f[1].y).x;
        let a2 = sample_bilinear_clamped(aux, fx + P.f[1].x, fy + P.f[1].y).x;
        var v = min(abs(a1 - a2), 1.0);
        if (P.u[0].w != 0u) {
            v = 1.0 - v;
        }
        let a = v * P.f[0].w;
        if (a > 0.0) {
            d = sty_blend_style(P.u[0].x, P.u[0].y, gid.x, gid.y, d / k, P.f[0].xyz, a) * k;
        }
    }
    textureStore(out, p, d);
}

// Inner Glow evaluate: src = sdf (if precise) or soft shape, data = gradient. Writes straight (rgb, a).
// u[0] = (precise, has_grad, center, seed)
// f[0] = (r, g, b, opacity)
// f[1] = (hard, soft, range, noise)
// f[2] = (jitter, 0, 0, 0)
@compute @workgroup_size(16, 16)
fn sty_inner_glow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let sv = textureLoad(src, p, 0).x;
    var v: f32;
    if (P.u[0].x != 0u) {
        v = clamp(1.0 - max(-sv - P.f[1].x, 0.0) / P.f[1].y, 0.0, 1.0);
    } else {
        v = min(sv * 2.0, 1.0);
    }
    if (P.u[0].z != 0u) {
        v = 1.0 - v;
    }
    let gc = sty_glow_color(P.u[0].y != 0u, P.f[0].xyz, P.f[1].z, P.f[2].x, v, gid.x, gid.y);
    let a = sty_noisy(gc.w * P.f[0].w, P.f[1].w, gid.x, gid.y, P.u[0].w);
    textureStore(out, p, vec4<f32>(gc.xyz, a));
}

// Inner Shadow: src = body, aux = soft_shape(inverse), data = content rows.
// u[0] = (mode, seed, row_stride_px, noise_seed)
// f[0] = (r, g, b, opacity), f[1] = (off_x, off_y, noise, 0)
@compute @workgroup_size(16, 16)
fn sty_inner_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var d = textureLoad(src, p, 0);
    let k = data[(gid.y * P.u[0].z + gid.x) * 4u + 3u];
    if (k > 0.0) {
        let s = min(sample_bilinear_clamped(aux, f32(p.x) + 0.5 - P.f[1].x, f32(p.y) + 0.5 - P.f[1].y).x, 1.0) * P.f[0].w;
        let a = sty_noisy(s, P.f[1].z, gid.x, gid.y, P.u[0].w);
        if (a > 0.0) {
            d = sty_blend_style(P.u[0].x, P.u[0].y, gid.x, gid.y, d / k, P.f[0].xyz, a) * k;
        }
    }
    textureStore(out, p, d);
}

// Stroke inside part: src = body, aux = sdf_tex (sdf, alpha).
// u[0] = (mode, seed, 0, 0), f[0] = (r, g, b, opacity), f[1].x = r_in
@compute @workgroup_size(16, 16)
fn sty_stroke_in(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var d = textureLoad(src, p, 0);
    let sa = textureLoad(aux, p, 0);
    let a = sa.y;
    if (a > 0.0) {
        let ring = clamp((a - sty_grown(sa.x, -P.f[1].x)) / max(a, 1e-6), 0.0, 1.0) * P.f[0].w;
        if (ring > 0.0) {
            d = sty_blend_style(P.u[0].x, P.u[0].y, gid.x, gid.y, d / a, P.f[0].xyz, ring) * a;
        }
    }
    textureStore(out, p, d);
}

// Stroke outside in body: src = body, aux = sdf_tex.
// f[0] = (r, g, b, opacity), f[1].x = r_out
@compute @workgroup_size(16, 16)
fn sty_stroke_out_body(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var d = textureLoad(src, p, 0);
    let sa = textureLoad(aux, p, 0);
    let ring = max(sty_grown(sa.x, P.f[1].x) - sa.y, 0.0) * P.f[0].w;
    if (ring > 0.0) {
        d += vec4<f32>(P.f[0].xyz * ring, ring);
    }
    textureStore(out, p, d);
}

// Stroke outside as separate pass: src = sdf_tex.
// f[0] = (r, g, b, opacity), f[1].x = r_out
@compute @workgroup_size(16, 16)
fn sty_stroke_out_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let sa = textureLoad(src, p, 0);
    let ring = clamp(max(sty_grown(sa.x, P.f[1].x) - sa.y, 0.0) * P.f[0].w, 0.0, 1.0);
    textureStore(out, p, vec4<f32>(P.f[0].xyz * ring, ring));
}

// Bevel raw height field from SDF: src = sdf_tex. u[0].x = style, f[0].x = size.
@compute @workgroup_size(16, 16)
fn sty_bevel_raw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let v = textureLoad(src, p, 0).x;
    let sz = P.f[0].x;
    var h: f32;
    switch (P.u[0].x) {
        case 0u: { h = clamp(1.0 - max(v, 0.0) / sz, 0.0, 1.0); }
        case 2u, 4u: { h = clamp(0.5 - v / (2.0 * sz), 0.0, 1.0); }
        case 3u: { h = clamp(abs(v) / sz, 0.0, 1.0); }
        default: { h = clamp(-v / sz + 0.5 / sz, 0.0, 1.0); }
    }
    textureStore(out, p, vec4<f32>(h, h, h, h));
}

// Bevel shading: src = height, aux = sdf_tex (if style != 1) or content (if style == 1).
// u[0] = (style, 0, 0, 0)
// f[0] = (light_x, light_y, light_z, k)
// f[1] = (size, hl_op, sh_op, 0)
// Writes (hl * hl_op * region, shd * sh_op * region, 0, 0).
@compute @workgroup_size(16, 16)
fn sty_bevel_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let k = P.f[0].w;
    let gx = (tex_get_clamped(src, p.x + 1, p.y).x - tex_get_clamped(src, p.x - 1, p.y).x) * 0.5 * k;
    let gy = (tex_get_clamped(src, p.x, p.y + 1).x - tex_get_clamped(src, p.x, p.y - 1).x) * 0.5 * k;
    let n = vec3<f32>(-gx, -gy, 1.0);
    let len = sqrt(n.x * n.x + n.y * n.y + 1.0);
    let light = P.f[0].xyz;
    let flat = light.z;
    let dot_v = (n.x * light.x + n.y * light.y + n.z * light.z) / len;
    let hl = clamp((dot_v - flat) / max(1.0 - flat, 1e-4), 0.0, 1.0);
    let shd = clamp((flat - dot_v) / max(flat, 1e-4), 0.0, 1.0);
    let style = P.u[0].x;
    var region: f32;
    if (style == 1u) {
        region = textureLoad(aux, p, 0).w;
    } else {
        let sa = textureLoad(aux, p, 0);
        if (style == 0u) {
            region = max(sty_grown(sa.x, P.f[1].x) - sa.y, 0.0);
        } else {
            region = sty_grown(sa.x, P.f[1].x);
        }
    }
    textureStore(out, p, vec4<f32>(hl * P.f[1].y * region, shd * P.f[1].z * region, 0.0, 0.0));
}

// Bevel blend onto body (without ring pass): src = body, aux = shade_tex.
// u[0] = (mode, seed, use_shd, 0), f[0] = (r, g, b, 0)
@compute @workgroup_size(16, 16)
fn sty_bevel_body(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var d = textureLoad(src, p, 0);
    let sh = textureLoad(aux, p, 0);
    let a = select(sh.x, sh.y, P.u[0].z != 0u);
    if (a > 0.0) {
        d = sty_blend_style(P.u[0].x, P.u[0].y, gid.x, gid.y, d, P.f[0].xyz, a);
    }
    textureStore(out, p, d);
}

// Bevel blend onto body beside ring pass: src = body, aux = shade_tex, data = ring rows.
// u[0] = (mode, seed, use_shd, row_stride_px), f[0] = (r, g, b, 0)
@compute @workgroup_size(16, 16)
fn sty_bevel_body_beside(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var b = textureLoad(src, p, 0);
    let sh = textureLoad(aux, p, 0);
    let a = select(sh.x, sh.y, P.u[0].z != 0u);
    if (a > 0.0) {
        let k = data[(gid.y * P.u[0].w + gid.x) * 4u + 3u];
        let over_clear = sty_blend_style(P.u[0].x, P.u[0].y, gid.x, gid.y, vec4<f32>(0.0), P.f[0].xyz, a);
        let over_body = sty_blend_style(P.u[0].x, P.u[0].y, gid.x, gid.y, b, P.f[0].xyz, a);
        b = over_body - over_clear * k;
    }
    textureStore(out, p, b);
}

// Bevel blend onto ring pass: src = ring, aux = shade_tex.
// u[0] = (mode, seed, use_shd, 0), f[0] = (r, g, b, 0)
@compute @workgroup_size(16, 16)
fn sty_bevel_ring(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = out_dims();
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    var r = textureLoad(src, p, 0);
    let sh = textureLoad(aux, p, 0);
    let a = select(sh.x, sh.y, P.u[0].z != 0u);
    if (a > 0.0 && r.w > 0.0) {
        let k = r.w;
        r = sty_blend_style(P.u[0].x, P.u[0].y, gid.x, gid.y, r / k, P.f[0].xyz, a) * k;
    }
    textureStore(out, p, r);
}
