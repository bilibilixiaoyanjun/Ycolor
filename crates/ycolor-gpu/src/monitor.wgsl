// 预览监视工具：伪色映射与示波器用的缩小回读。
//
// 这两个 pass 都只作用于预览输出：
// - false_color_map 把调色后的 8bit 画面映射成伪色，写进单独的显示纹理，
//   原纹理保持不变，直方图/示波器读到的仍是真实画面。
// - downsample 把预览纹理缩到 320 长边左右，供 CPU 侧统计波形/矢量。

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;

/// 与 CPU 的 false_color_rgb 一致：按显示亮度给出监视用颜色。
fn false_color(l_in: f32) -> vec3<f32> {
    var stops = array<vec4<f32>, 9>(
        vec4<f32>(0.00, 70.0, 0.0, 120.0),
        vec4<f32>(0.02, 0.0, 60.0, 255.0),
        vec4<f32>(0.10, 0.0, 200.0, 255.0),
        vec4<f32>(0.30, 0.0, 220.0, 120.0),
        vec4<f32>(0.50, 140.0, 230.0, 0.0),
        vec4<f32>(0.65, 255.0, 225.0, 0.0),
        vec4<f32>(0.80, 255.0, 145.0, 0.0),
        vec4<f32>(0.92, 255.0, 55.0, 0.0),
        vec4<f32>(1.00, 255.0, 0.0, 110.0),
    );
    let l = clamp(l_in, 0.0, 1.0);
    var i = 0u;
    loop {
        if (i >= 8u) {
            break;
        }
        if (l <= stops[i + 1u].x) {
            break;
        }
        i = i + 1u;
    }
    let a = stops[i];
    let b = stops[i + 1u];
    let t = clamp((l - a.x) / max(b.x - a.x, 1e-6), 0.0, 1.0);
    return vec3<f32>(
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
        a.w + (b.w - a.w) * t
    ) / 255.0;
}

@compute @workgroup_size(8, 8, 1)
fn false_color_map(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = textureDimensions(src);
    if (gid.x >= dim.x || gid.y >= dim.y) {
        return;
    }
    let g = vec2<i32>(i32(gid.x), i32(gid.y));
    let c = textureLoad(src, g, 0).rgb;
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    textureStore(dst, g, vec4<f32>(false_color(l), 1.0));
}

/// 目标纹理按比例取源纹理的最近点，用来把整帧缩到示波器采样尺寸。
@compute @workgroup_size(8, 8, 1)
fn downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = textureDimensions(dst);
    if (gid.x >= dim.x || gid.y >= dim.y) {
        return;
    }
    let src_dim = textureDimensions(src);
    var sx = u32((f32(gid.x) + 0.5) * f32(src_dim.x) / f32(dim.x));
    var sy = u32((f32(gid.y) + 0.5) * f32(src_dim.y) / f32(dim.y));
    sx = min(sx, src_dim.x - 1u);
    sy = min(sy, src_dim.y - 1u);
    let c = textureLoad(src, vec2<i32>(i32(sx), i32(sy)), 0);
    textureStore(dst, vec2<i32>(i32(gid.x), i32(gid.y)), c);
}
