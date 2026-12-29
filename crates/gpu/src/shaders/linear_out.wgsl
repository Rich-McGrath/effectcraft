// Zero-readback host output: premultiplied working Rgba32Float → premultiplied linear Rgba16Float.

@group(0) @binding(1) var lsrc: texture_2d<f32>;
@group(0) @binding(3) var lout: texture_storage_2d<rgba16float, write>;

fn srgb_to_lin_ch(c: f32) -> f32 {
    let s = sign(c);
    let x = abs(c);
    if (x <= 0.04045) {
        return s * (x / 12.92);
    }
    return s * pow((x + 0.055) / 1.055, 2.4);
}

@compute @workgroup_size(16, 16)
fn copy_linear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(lout));
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    textureStore(lout, p, textureLoad(lsrc, p, 0));
}

@compute @workgroup_size(16, 16)
fn srgb_to_linear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(lout));
    let p = vec2<i32>(gid.xy);
    if (p.x >= dims.x || p.y >= dims.y) {
        return;
    }
    let s = textureLoad(lsrc, p, 0);
    let a = s.w;
    if (a <= 1e-6) {
        textureStore(lout, p, vec4<f32>(0.0, 0.0, 0.0, max(a, 0.0)));
        return;
    }
    let u = s.xyz / a;
    let lin = vec3<f32>(srgb_to_lin_ch(u.x), srgb_to_lin_ch(u.y), srgb_to_lin_ch(u.z)) * a;
    textureStore(lout, p, vec4<f32>(lin, a));
}
