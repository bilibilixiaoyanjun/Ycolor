// 逐像素调色管线，与 chroma-color/src/ops.rs 的 CPU 参考实现严格对应。
// 空间类操作（纹理/清晰度/去朦胧/锐化/降噪）需要多趟模糊，放在后续 pass。

const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

struct Params {
    temp: f32, tint: f32, exposure: f32, contrast: f32,
    highlights: f32, shadows: f32, whites: f32, blacks: f32,
    texture: f32, clarity: f32, dehaze: f32, vibrance: f32,
    saturation: f32, grain_amount: f32, grain_size: f32, grain_roughness: f32,
    vig_amount: f32, vig_mid: f32, vig_feather: f32, vig_highlight: f32,
    sh_hue: f32, sh_sat: f32, sh_lum: f32, wb_r: f32,
    mi_hue: f32, mi_sat: f32, mi_lum: f32, wb_g: f32,
    hi_hue: f32, hi_sat: f32, hi_lum: f32, wb_b: f32,
    blending: f32, balance: f32, flags: f32, width: f32,
    height: f32, gl_hue: f32, gl_sat: f32, gl_lum: f32,
    lut_size: f32, lut_kind: f32, lut_strength: f32, lut_pad: f32,
    lut_dmin: vec4<f32>, lut_dmax: vec4<f32>,
    bands: array<vec4<f32>, 8>,
    // 输入色彩空间矩阵（行向量）；FLAG_MATRIX_IN 置位时先解 sRGB 再乘它。
    mat0: vec4<f32>, mat1: vec4<f32>, mat2: vec4<f32>,
    // 细节：锐化 / 降噪，与 CPU spatial::sharpen / denoise 同一套参数。
    ds_amount: f32, ds_radius: f32, ds_detail: f32, ds_masking: f32,
    dn_luma: f32, dn_color: f32, detail_pad0: f32, detail_pad1: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> lut: array<f32>;
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var dst: texture_storage_2d<rgba32float, write>;
// 视频预览走 8bit 输出，省掉 CPU 侧的回读转换。
@group(0) @binding(4) var dst8: texture_storage_2d<rgba8unorm, write>;
// 局部蒙版：第 0 个 vec4 是头（x = 本帧生效的蒙版数），
// 之后每个蒙版占 LOCAL_VECS 个 vec4，末尾是画笔 dab。
@group(0) @binding(5) var<storage, read> locals: array<vec4<f32>>;
// 3D / 1D 胶片 LUT 的颜色表（RGB 存在 xyz，w 未用）。
@group(0) @binding(6) var<storage, read> cube: array<vec4<f32>>;

// 空间类（纹理/清晰度/去朦胧）多趟链路用的工作纹理与亮度平面。
// 7 = 工作纹理输出（线性 rgba32float），8 = 亮度平面输出（r32float）。
@group(0) @binding(7) var work_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var plane_out: texture_storage_2d<r32float, write>;
// 9 = 模糊源/亮度平面，14 = 模糊结果/暗通道平面。
@group(0) @binding(9) var plane_a: texture_2d<f32>;
@group(0) @binding(14) var plane_b: texture_2d<f32>;
// 去朦胧的大气光统计：直方图（原子计数）与解算结果（单个 f32）。
@group(0) @binding(10) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> atm: array<f32>;

/// 单趟盒式模糊的参数；每趟一个 256B 对齐的槽，走 dynamic offset。
struct BlurP {
    radius: f32, width: f32, height: f32, vertical: f32,
};
@group(0) @binding(12) var<uniform> BP: BlurP;

/// 大气光直方图的箱数（16384 箱下量化误差约 6e-5，远小于 1 个 8bit 台阶）。
const HIST_BINS: u32 = 16384u;

/// 单帧最多处理的局部蒙版数（与 Rust 侧 MAX_GPU_LOCALS 一致）。
const MAX_LOCALS: u32 = 8u;
const LOCAL_VECS: u32 = 6u;
/// 画笔 dab 在 locals 里的起始下标（跳过头部和所有蒙版槽）。
const DAB_BASE: u32 = 1u + MAX_LOCALS * LOCAL_VECS;

const LUT_N: u32 = 4096u;
const FLAG_HSL: u32 = 1u;
const FLAG_GRADING: u32 = 2u;
const FLAG_CURVE: u32 = 4u;
/// 输入是 8bit sRGB 原值（预览快路径），先解码再调色。
const FLAG_SRGB_IN: u32 = 8u;
/// 本帧需要叠加胶片 LUT。
const FLAG_LUT: u32 = 16u;
/// 输入空间不是默认 sRGB：先解 sRGB，再乘 P.mat0/1/2 换到线性工作空间。
const FLAG_MATRIX_IN: u32 = 32u;

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, LUMA);
}

fn srgb_to_linear(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb(c: f32) -> f32 {
    let v = max(c, 0.0);
    if (v <= 0.0031308) {
        return 12.92 * v;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn encoded(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(linear_to_srgb(c.x), linear_to_srgb(c.y), linear_to_srgb(c.z));
}

fn decoded(e: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(srgb_to_linear(e.x), srgb_to_linear(e.y), srgb_to_linear(e.z));
}

fn sstep(e0: f32, e1: f32, x: f32) -> f32 {
    let d = e1 - e0;
    if (abs(d) < 1e-9) {
        if (x < e0) { return 0.0; }
        return 1.0;
    }
    let t = clamp((x - e0) / d, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

/// 与 Rust 的 f32::rem_euclid 一致（b > 0）。
fn rem_e(a: f32, b: f32) -> f32 {
    return a - b * floor(a / b);
}

/// 与 CPU 一致：v < 0.5 走左支，否则走右支。
fn contrast_ch(v: f32, k: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if (c < 0.5) {
        return 0.5 * pow(2.0 * c, k);
    }
    return 1.0 - 0.5 * pow(2.0 * (1.0 - c), k);
}

fn contrast_op(e: vec3<f32>, amount: f32) -> vec3<f32> {
    if (abs(amount) < 1e-4) {
        return e;
    }
    let k = exp(0.7 * (amount / 100.0));
    return vec3<f32>(contrast_ch(e.x, k), contrast_ch(e.y, k), contrast_ch(e.z, k));
}

fn tonal_with(e: vec3<f32>, hi: f32, sh: f32, wh: f32, bl: f32) -> vec3<f32> {
    if (hi == 0.0 && sh == 0.0 && wh == 0.0 && bl == 0.0) {
        return e;
    }
    let l = clamp(luma(e), 0.0, 1.0);
    var l2 = l;
    if (hi != 0.0) {
        let w = sstep(0.45, 1.0, l);
        l2 = l2 + (hi / 100.0) * 0.22 * w;
    }
    if (sh != 0.0) {
        let w = 1.0 - sstep(0.0, 0.55, l);
        l2 = l2 + (sh / 100.0) * 0.22 * w;
    }
    if (wh != 0.0) {
        let w = sstep(0.5, 1.0, l);
        l2 = l2 + (wh / 100.0) * 0.25 * w * w;
    }
    if (bl != 0.0) {
        let w = 1.0 - sstep(0.0, 0.5, l);
        l2 = l2 + (bl / 100.0) * 0.25 * w * w;
    }
    // 逐通道加同一偏移，与 CPU 一致：按亮度比例缩放会放大暗部的彩色噪声。
    let d = clamp(l2, 0.0, 1.0) - l;
    return clamp(e + vec3<f32>(d, d, d), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonal_op(e: vec3<f32>) -> vec3<f32> {
    return tonal_with(e, P.highlights, P.shadows, P.whites, P.blacks);
}

fn rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let mx = max(c.x, max(c.y, c.z));
    let mn = min(c.x, min(c.y, c.z));
    let l = (mx + mn) * 0.5;
    let d = mx - mn;
    if (abs(d) < 1e-6) {
        return vec3<f32>(0.0, 0.0, l);
    }
    var s: f32;
    if (l > 0.5) {
        s = d / max(2.0 - mx - mn, 1e-6);
    } else {
        s = d / max(mx + mn, 1e-6);
    }
    var h: f32;
    if (mx == c.x) {
        h = rem_e((c.y - c.z) / d, 6.0);
    } else if (mx == c.y) {
        h = (c.z - c.x) / d + 2.0;
    } else {
        h = (c.x - c.y) / d + 4.0;
    }
    return vec3<f32>(h / 6.0, clamp(s, 0.0, 1.0), l);
}

fn hue_to_rgb(p: f32, q: f32, t_in: f32) -> f32 {
    let t = rem_e(t_in, 1.0);
    if (t < 1.0 / 6.0) {
        return p + (q - p) * 6.0 * t;
    } else if (t < 0.5) {
        return q;
    } else if (t < 2.0 / 3.0) {
        return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    }
    return p;
}

fn hsl_to_rgb(hsl: vec3<f32>) -> vec3<f32> {
    let h = rem_e(hsl.x, 1.0);
    let s = clamp(hsl.y, 0.0, 1.0);
    let l = clamp(hsl.z, 0.0, 1.0);
    if (abs(s) < 1e-6) {
        return vec3<f32>(l, l, l);
    }
    var q: f32;
    if (l < 0.5) {
        q = l * (1.0 + s);
    } else {
        q = l + s - l * s;
    }
    let p = 2.0 * l - q;
    return vec3<f32>(
        hue_to_rgb(p, q, h + 1.0 / 3.0),
        hue_to_rgb(p, q, h),
        hue_to_rgb(p, q, h - 1.0 / 3.0)
    );
}

fn saturation_op(e: vec3<f32>, amount: f32) -> vec3<f32> {
    if (amount == 0.0) {
        return e;
    }
    let l = luma(e);
    let f = 1.0 + amount / 100.0;
    return max(vec3<f32>(l, l, l) + (e - vec3<f32>(l, l, l)) * f, vec3<f32>(0.0));
}

fn hue_dist(a: f32, b: f32) -> f32 {
    let d = rem_e(a - b, 1.0);
    return min(d, 1.0 - d);
}

fn vibrance_op(e: vec3<f32>, amount: f32) -> vec3<f32> {
    if (amount == 0.0) {
        return e;
    }
    let hsl = rgb_to_hsl(e);
    let sw = clamp(1.0 - hsl.y, 0.0, 1.0);
    let skin = 1.0 - 0.75 * (1.0 - sstep(0.0, 0.14, hue_dist(hsl.x, 0.09)));
    let f = 1.0 + (amount / 100.0) * sw * skin;
    return saturation_op(e, (f - 1.0) * 100.0);
}

fn wrap_deg(d: f32) -> f32 {
    var x = d % 360.0;
    if (x > 180.0) { x = x - 360.0; }
    if (x <= -180.0) { x = x + 360.0; }
    return x;
}

fn hsl_centers(i: u32) -> f32 {
    var c = array<f32, 8>(0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 280.0, 320.0);
    return c[i];
}

fn hsl_adjust_op(e: vec3<f32>) -> vec3<f32> {
    var c = rgb_to_hsl(e);
    let gate = sstep(0.02, 0.18, c.y);
    if (gate <= 0.0) {
        return e;
    }
    let hdeg = c.x * 360.0;
    var dh = 0.0;
    var ds = 0.0;
    var dl = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let center = hsl_centers(i);
        let prev = hsl_centers((i + 7u) % 8u);
        let next = hsl_centers((i + 1u) % 8u);
        let span_l = wrap_deg(center - prev);
        let span_r = wrap_deg(next - center);
        let d = wrap_deg(hdeg - center);
        var w: f32;
        if (d >= 0.0) {
            w = clamp(1.0 - d / span_r, 0.0, 1.0);
        } else {
            w = clamp(1.0 + d / span_l, 0.0, 1.0);
        }
        if (w <= 0.0) {
            continue;
        }
        let b = P.bands[i];
        dh = dh + b.x / 100.0 * 0.12 * w;
        ds = ds + b.y / 100.0 * w;
        dl = dl + b.z / 100.0 * 0.5 * w;
    }
    c.x = rem_e(c.x + dh * gate, 1.0);
    c.y = clamp(c.y * (1.0 + ds * gate), 0.0, 1.0);
    // 与 CPU 一致：亮度按比例缩放，避免暗部被压成 0。
    c.z = clamp(c.z * (1.0 + dl * gate), 0.0, 1.0);
    return hsl_to_rgb(c);
}

fn apply_wheel(e: vec3<f32>, hue_deg: f32, sat: f32, lum: f32, weight: f32) -> vec3<f32> {
    var out = e;
    if (sat > 0.0) {
        let tint = hsl_to_rgb(vec3<f32>(rem_e(hue_deg / 360.0, 1.0), 1.0, 0.5));
        let tl = luma(tint);
        let dir = tint - vec3<f32>(tl, tl, tl);
        // 乘性上色：纯黑仍是纯黑，与 CPU 一致。
        let k = (sat / 100.0) * 0.9 * weight;
        let g = max(vec3<f32>(1.0) + dir * k, vec3<f32>(0.0));
        out = clamp(out * g, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (lum != 0.0) {
        let d = (lum / 100.0) * 0.2 * weight;
        out = clamp(out + vec3<f32>(d, d, d), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return out;
}

fn grading_op(e: vec3<f32>) -> vec3<f32> {
    let l = clamp(luma(e), 0.0, 1.0);
    let shift = (P.balance / 100.0) * 0.18;
    let soft = 0.18 + (P.blending / 100.0) * 0.32;
    let lo = 0.33 + shift;
    let hi = 0.66 + shift;
    let w_sh = 1.0 - sstep(lo - soft, lo + soft, l);
    let w_hi = sstep(hi - soft, hi + soft, l);
    let w_mid = clamp(1.0 - w_sh - w_hi, 0.0, 1.0);
    var out = e;
    if (w_sh > 1e-4) {
        out = apply_wheel(out, P.sh_hue, P.sh_sat, P.sh_lum, w_sh);
    }
    if (w_mid > 1e-4) {
        out = apply_wheel(out, P.mi_hue, P.mi_sat, P.mi_lum, w_mid);
    }
    if (w_hi > 1e-4) {
        out = apply_wheel(out, P.hi_hue, P.hi_sat, P.hi_lum, w_hi);
    }
    if (P.gl_sat > 0.0 || P.gl_lum != 0.0) {
        out = apply_wheel(out, P.gl_hue, P.gl_sat, P.gl_lum, 1.0);
    }
    return out;
}

fn lut_sample(ch: u32, x: f32) -> f32 {
    let v = clamp(x, 0.0, 1.0) * f32(LUT_N - 1u);
    let i0 = u32(floor(v));
    let i1 = min(i0 + 1u, LUT_N - 1u);
    let f = v - f32(i0);
    let a = lut[ch * LUT_N + i0];
    let b = lut[ch * LUT_N + i1];
    return a + (b - a) * f;
}

fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    var h = (bitcast<u32>(x) * 0x27d4eb2du) ^ (bitcast<u32>(y) * 0x165667b1u) ^ seed;
    h = h ^ (h >> 15u);
    h = h * 0x2545f491u;
    h = h ^ (h >> 13u);
    return f32(h & 0xffffu) / 32767.5 - 1.0;
}

/// 中间调颗粒最明显；与 CPU 一致，逐通道计算 m。
fn grain_m(v: f32) -> f32 {
    return clamp(1.0 - abs(v - 0.5) * 1.2, 0.0, 1.0);
}

fn grain_op(e: vec3<f32>, x: u32, y: u32) -> vec3<f32> {
    if (P.grain_amount <= 0.0) {
        return e;
    }
    let amp = (P.grain_amount / 100.0) * 0.10;
    let cell = max(1.0, 1.0 + (P.grain_size / 100.0) * 3.0);
    let rough = clamp(P.grain_roughness / 100.0, 0.0, 1.0);
    // +1e-4 与 CPU 侧保持一致，消除除法舍入差导致的分块错位。
    let cx = i32(f32(x) / cell + 1e-4);
    let cy = i32(f32(y) / cell + 1e-4);
    let n1 = hash2(cx, cy, 0x9e37u);
    let fine = hash2(i32(x), i32(y), 0x51edu);
    let n = n1 * (1.0 - rough * 0.6) + fine * rough * 0.6;
    return vec3<f32>(
        clamp(e.x + n * amp * grain_m(e.x), 0.0, 1.0),
        clamp(e.y + n * amp * grain_m(e.y), 0.0, 1.0),
        clamp(e.z + n * amp * grain_m(e.z), 0.0, 1.0)
    );
}

/// 链路前半段：解码 → 线性白平衡/曝光 → 编码域对比度/明暗 → 回线性。
/// 空间类效果（纹理/清晰度/去朦胧）在这之后、`tail_px` 之前执行。
fn head_px(gid: vec3<u32>) -> vec3<f32> {
    var px = textureLoad(src, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    // 预览快路径传的是 8bit sRGB 原值，这里先解到线性光。
    if ((u32(P.flags) & FLAG_SRGB_IN) != 0u) {
        px = decoded(px);
    }
    // 非默认输入空间（P3 等）：OCIO 的等价 3×3 色域矩阵。
    if ((u32(P.flags) & FLAG_MATRIX_IN) != 0u) {
        px = vec3<f32>(
            dot(P.mat0.xyz, px),
            dot(P.mat1.xyz, px),
            dot(P.mat2.xyz, px)
        );
    }

    // 1) 线性：白平衡增益 + 曝光
    px = px * vec3<f32>(P.wb_r, P.wb_g, P.wb_b);
    if (P.exposure != 0.0) {
        px = px * exp2(P.exposure);
    }

    var e = encoded(px);

    // 2) 对比度 + 高光/阴影/白/黑
    e = contrast_op(e, P.contrast);
    e = tonal_op(e);
    return decoded(e);
}

/// 链路中段（编码域）：鲜艳度/饱和度/曲线/HSL/分级。
/// 细节（降噪→锐化）插在 `mid_px` 之后、`fx_px` 之前，与 CPU 管线同序。
fn mid_enc(e: vec3<f32>) -> vec3<f32> {
    // 3) 鲜艳度 + 饱和度
    var x = vibrance_op(e, P.vibrance);
    x = saturation_op(x, P.saturation);

    // 4) 曲线 → HSL → 颜色分级
    if ((u32(P.flags) & FLAG_CURVE) != 0u) {
        x = vec3<f32>(lut_sample(0u, x.x), lut_sample(1u, x.y), lut_sample(2u, x.z));
    }
    if ((u32(P.flags) & FLAG_HSL) != 0u) {
        x = hsl_adjust_op(x);
    }
    if ((u32(P.flags) & FLAG_GRADING) != 0u) {
        x = grading_op(x);
    }
    return x;
}

fn mid_px(lin: vec3<f32>) -> vec3<f32> {
    return decoded(mid_enc(encoded(lin)));
}

/// 线性域末段：暗角。
fn vignette_op(out_in: vec3<f32>, gid: vec3<u32>) -> vec3<f32> {
    var out = out_in;
    if (P.vig_amount != 0.0) {
        let u = (f32(gid.x) + 0.5) / f32(u32(P.width)) * 2.0 - 1.0;
        let v = (f32(gid.y) + 0.5) / f32(u32(P.height)) * 2.0 - 1.0;
        let d = sqrt((u * u + v * v) * 0.5);
        let inner = clamp(P.vig_mid * 0.95, 0.0, 0.95);
        let feather = clamp(P.vig_feather, 0.02, 1.0);
        let t = sstep(inner, inner + feather, d);
        let amt = P.vig_amount;
        var k = 1.0 + amt * t;
        if (amt < 0.0) {
            let l = luma(out);
            let hi = sstep(0.55, 1.0, l) * clamp(P.vig_highlight, 0.0, 1.0);
            k = 1.0 + amt * t * (1.0 - hi);
        }
        out = max(out * k, vec3<f32>(0.0));
    }
    return out;
}

/// 链路末段：编码域颗粒 → 线性暗角（细节生效时执行这一半）。
fn fx_px(lin: vec3<f32>, gid: vec3<u32>) -> vec3<f32> {
    return vignette_op(decoded(grain_op(encoded(lin), gid.x, gid.y)), gid);
}

/// 链路后半段：中段调色 → 颗粒/暗角（无细节效果时一趟走完）。
fn tail_px(lin: vec3<f32>, gid: vec3<u32>) -> vec3<f32> {
    return vignette_op(decoded(grain_op(mid_enc(encoded(lin)), gid.x, gid.y)), gid);
}

/// 单个像素的完整调色链路（无空间类效果时走这一条），返回线性光结果。
fn grade_px(gid: vec3<u32>) -> vec3<f32> {
    return tail_px(head_px(gid), gid);
}

fn in_bounds(gid: vec3<u32>) -> bool {
    return gid.x < u32(P.width) && gid.y < u32(P.height);
}

fn store_work(gid: vec3<u32>, c: vec3<f32>) {
    textureStore(work_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(c, 1.0));
}

fn store_plane(gid: vec3<u32>, l: f32) {
    textureStore(plane_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(l, 0.0, 0.0, 0.0));
}

/// 与 CPU 的 `scale_px` 一致：把三通道按亮度比例缩放到目标亮度。
fn scale_px(p: vec3<f32>, new_l: f32) -> vec3<f32> {
    let old = luma(p);
    if (old < 1e-5) {
        let d = max(new_l, 0.0);
        return p + vec3<f32>(d, d, d);
    }
    let r = max(new_l / old, 0.0);
    return p * r;
}

/// 第一趟：调色的前半段写入工作纹理，同时算出亮度平面。
@compute @workgroup_size(8, 8, 1)
fn stage_head(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let lin = head_px(gid);
    store_work(gid, lin);
    store_plane(gid, luma(lin));
}

/// 单轴盒式模糊；边缘按 clamp 取样，与 CPU 的 `spatial::blur_pass` 一致。
@compute @workgroup_size(8, 8, 1)
fn blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u32(BP.width) || gid.y >= u32(BP.height)) {
        return;
    }
    let rad = i32(BP.radius);
    let norm = 1.0 / f32(rad * 2 + 1);
    let x = i32(gid.x);
    let y = i32(gid.y);
    var acc = 0.0;
    if (BP.vertical < 0.5) {
        for (var k = -rad; k <= rad; k = k + 1) {
            let xx = clamp(x + k, 0, i32(BP.width) - 1);
            acc = acc + textureLoad(plane_a, vec2<i32>(xx, y), 0).r;
        }
    } else {
        for (var k = -rad; k <= rad; k = k + 1) {
            let yy = clamp(y + k, 0, i32(BP.height) - 1);
            acc = acc + textureLoad(plane_a, vec2<i32>(x, yy), 0).r;
        }
    }
    store_plane(gid, acc * norm);
}

/// 纹理：按高频细节反差的门限增强局部对比度。
@compute @workgroup_size(8, 8, 1)
fn apply_texture(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let g = vec2<i32>(i32(gid.x), i32(gid.y));
    let p = textureLoad(src, g, 0).rgb;
    let base = textureLoad(plane_a, g, 0).r;
    let b = textureLoad(plane_b, g, 0).r;
    let d = base - b;
    let gate = sstep(0.002, 0.02, abs(d));
    let nl = base + d * (P.texture / 100.0) * gate;
    let out = scale_px(p, max(nl, 0.0));
    store_work(gid, out);
    store_plane(gid, luma(out));
}

/// 清晰度：按亮度中段的权重增强中低频对比度。
@compute @workgroup_size(8, 8, 1)
fn apply_clarity(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let g = vec2<i32>(i32(gid.x), i32(gid.y));
    let p = textureLoad(src, g, 0).rgb;
    let base = textureLoad(plane_a, g, 0).r;
    let b = textureLoad(plane_b, g, 0).r;
    let d = base - b;
    let m = sstep(0.0, 0.25, base) * (1.0 - sstep(0.75, 1.4, base));
    let nl = base + d * (P.clarity / 100.0) * 0.9 * m;
    let out = scale_px(p, max(nl, 0.0));
    store_work(gid, out);
    store_plane(gid, luma(out));
}

/// 暗通道：三通道最小值，供去朦胧估计透射率。
@compute @workgroup_size(8, 8, 1)
fn make_dark(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let p = textureLoad(src, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    store_plane(gid, min(p.x, min(p.y, p.z)));
}

@compute @workgroup_size(64, 1, 1)
fn hist_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < HIST_BINS) {
        atomicStore(&hist[gid.x], 0u);
    }
}

@compute @workgroup_size(8, 8, 1)
fn hist_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let l = clamp(textureLoad(plane_a, vec2<i32>(i32(gid.x), i32(gid.y)), 0).r, 0.0, 1.0);
    let bin = min(u32(l * f32(HIST_BINS - 1u)), HIST_BINS - 1u);
    atomicAdd(&hist[bin], 1u);
}

/// 单线程扫描直方图，取 99.5% 分位作为大气光（下限 0.35，与 CPU 一致）。
@compute @workgroup_size(1, 1, 1)
fn resolve_atm(@builtin(global_invocation_id) gid: vec3<u32>) {
    var total = 0u;
    for (var i = 0u; i < HIST_BINS; i = i + 1u) {
        total = total + atomicLoad(&hist[i]);
    }
    if (total == 0u) {
        atm[0] = 1.0;
        return;
    }
    let want = u32(f32(total) * 0.995) % total;
    var acc = 0u;
    var bin = HIST_BINS - 1u;
    for (var i = 0u; i < HIST_BINS; i = i + 1u) {
        acc = acc + atomicLoad(&hist[i]);
        if (acc > want) {
            bin = i;
            break;
        }
    }
    let a = (f32(bin) + 0.5) / f32(HIST_BINS - 1u);
    atm[0] = max(a, 0.35);
}

/// 去朦胧：正向按暗通道压透射率去雾，负向提亮雾感。
@compute @workgroup_size(8, 8, 1)
fn apply_dehaze(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let g = vec2<i32>(i32(gid.x), i32(gid.y));
    let p = textureLoad(src, g, 0).rgb;
    let dark = clamp(textureLoad(plane_b, g, 0).r, 0.0, 1.0);
    let a = vec3<f32>(atm[0], atm[0], atm[0]);
    let amt = P.dehaze / 100.0;
    var out: vec3<f32>;
    if (amt > 0.0) {
        let t = clamp(1.0 - 0.85 * amt * dark, 0.15, 1.0);
        out = max((p - a) / t + a, vec3<f32>(0.0));
    } else {
        let k = -amt;
        let lift = 0.12 * k;
        out = p + (a - p) * 0.35 * k + vec3<f32>(lift, lift, lift);
    }
    store_work(gid, out);
}

/// 最后一趟：后半段调色 + 局部蒙版 + LUT，线性输出。
@compute @workgroup_size(8, 8, 1)
fn stage_tail(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let lin = textureLoad(src, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    let out = finish_px(tail_px(lin, gid), gid);
    textureStore(dst, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out, 1.0));
}

/// 同上，预览快路径输出 8bit（shader 内做 sRGB 编码）。
@compute @workgroup_size(8, 8, 1)
fn stage_tail8(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let lin = textureLoad(src, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    let out = encoded(finish_px(tail_px(lin, gid), gid));
    textureStore(dst8, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out, 1.0));
}

/// 中段调色落盘：鲜艳度/饱和度/曲线/HSL/分级写入工作纹理，并更新亮度平面。
/// 细节（降噪 → 锐化）在这一趟之后处理，顺序与 CPU 管线一致。
@compute @workgroup_size(8, 8, 1)
fn stage_mid(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let lin = textureLoad(src, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    let out = mid_px(lin);
    store_work(gid, out);
    store_plane(gid, luma(out));
}

/// 明亮度降噪：3×3 双边滤波（与 CPU `spatial::denoise` 的亮度分支同算法）。
@compute @workgroup_size(8, 8, 1)
fn apply_denoise_luma(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let g = vec2<i32>(i32(gid.x), i32(gid.y));
    let p = textureLoad(src, g, 0).rgb;
    let c = textureLoad(plane_a, g, 0).r;
    let amt = P.dn_luma;
    let sigma = 0.01 + (amt / 100.0) * 0.18;
    let strength = min(amt / 100.0, 1.0);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    var acc = 0.0;
    var wsum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let xx = clamp(g.x + dx, 0, i32(P.width) - 1);
            let yy = clamp(g.y + dy, 0, i32(P.height) - 1);
            let v = textureLoad(plane_a, vec2<i32>(xx, yy), 0).r;
            let d = v - c;
            let wt = exp(-(d * d) * inv2s2);
            acc = acc + v * wt;
            wsum = wsum + wt;
        }
    }
    let nl = c + (acc / max(wsum, 1e-6) - c) * strength;
    let out = scale_px(p, max(nl, 0.0));
    store_work(gid, out);
    store_plane(gid, luma(out));
}

/// 色度降噪第一步：把 (b - 亮度) / (r - 亮度) 写进空闲平面，供后续模糊。
@compute @workgroup_size(8, 8, 1)
fn make_cb(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let g = vec2<i32>(i32(gid.x), i32(gid.y));
    let p = textureLoad(src, g, 0).rgb;
    let l = textureLoad(plane_a, g, 0).r;
    store_plane(gid, p.z - l);
}

@compute @workgroup_size(8, 8, 1)
fn make_cr(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let g = vec2<i32>(i32(gid.x), i32(gid.y));
    let p = textureLoad(src, g, 0).rgb;
    let l = textureLoad(plane_a, g, 0).r;
    store_plane(gid, p.x - l);
}

/// 色度降噪收尾：用模糊后的 cb/cr 替换原色度（与 CPU 一致，只动红蓝）。
@compute @workgroup_size(8, 8, 1)
fn apply_chroma(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let g = vec2<i32>(i32(gid.x), i32(gid.y));
    let p = textureLoad(src, g, 0).rgb;
    let l = luma(p);
    let strength = min(P.dn_color / 100.0, 1.0);
    let old_cb = p.z - l;
    let old_cr = p.x - l;
    let cb = textureLoad(plane_a, g, 0).r;
    let cr = textureLoad(plane_b, g, 0).r;
    let ncb = old_cb + (cb - old_cb) * strength;
    let ncr = old_cr + (cr - old_cr) * strength;
    let out = max(vec3<f32>(l + ncr, p.y, l + ncb), vec3<f32>(0.0));
    store_work(gid, out);
    store_plane(gid, luma(out));
}

/// USM 锐化（与 CPU `spatial::sharpen` 同算法：亮度域、细节增益、蒙版门限）。
@compute @workgroup_size(8, 8, 1)
fn apply_sharpen(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let g = vec2<i32>(i32(gid.x), i32(gid.y));
    let p = textureLoad(src, g, 0).rgb;
    let base = textureLoad(plane_a, g, 0).r;
    let b = textureLoad(plane_b, g, 0).r;
    let d = base - b;
    var gate = 1.0;
    if (P.ds_masking > 0.0) {
        let lo = 0.002 + (P.ds_masking / 100.0) * 0.06;
        let hi = lo + 0.02 + (P.ds_masking / 100.0) * 0.05;
        gate = sstep(lo, hi, abs(d));
    }
    let nl = base + d * (P.ds_amount / 100.0) * (0.6 + 0.8 * (P.ds_detail / 100.0)) * gate;
    let out = scale_px(p, max(nl, 0.0));
    store_work(gid, out);
    store_plane(gid, luma(out));
}

/// 细节之后的末段：颗粒 → 暗角 → 局部蒙版 → LUT，线性输出。
@compute @workgroup_size(8, 8, 1)
fn stage_tail_fx(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let lin = textureLoad(src, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    let out = finish_px(fx_px(lin, gid), gid);
    textureStore(dst, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out, 1.0));
}

/// 同上，预览快路径输出 8bit。
@compute @workgroup_size(8, 8, 1)
fn stage_tail_fx8(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!in_bounds(gid)) {
        return;
    }
    let lin = textureLoad(src, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    let out = encoded(finish_px(fx_px(lin, gid), gid));
    textureStore(dst8, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out, 1.0));
}

/// 蒙版权重，按 CPU 的 `Mask::alpha_at` 逐条复刻（线性 / 径向 / 画笔）。
fn mask_alpha(u: f32, v: f32, aspect: f32, base: u32) -> f32 {
    let kind = u32(locals[base].x);
    let p1 = locals[base + 1u];
    let p2 = locals[base + 2u];
    var a: f32;
    if (kind == 0u) {
        let dx = p1.z - p1.x;
        let dy = p1.w - p1.y;
        let len2 = dx * dx + dy * dy;
        if (len2 < 1e-9) {
            a = 1.0;
        } else {
            let t = ((u - p1.x) * dx + (v - p1.y) * dy) / len2;
            a = sstep(0.0, 1.0, t);
        }
    } else if (kind == 1u) {
        let rx = max(p1.z, 1e-4);
        let ry = max(p1.w, 1e-4);
        let th = p2.x;
        let s = sin(th);
        let c = cos(th);
        let dx = (u - p1.x) / rx;
        let dy = (v - p1.y) / ry;
        let k = max(ry / aspect, 1e-4);
        let lx = dx * c - dy * s * k;
        let ly = dx * s + dy * c * k;
        let d = sqrt(lx * lx + ly * ly);
        let f = clamp(p2.y, 0.0, 0.999);
        a = 1.0 - sstep(1.0 - f, 1.0, d);
    } else {
        let start = u32(p2.x);
        let n = u32(p2.y);
        var acc = 0.0;
        for (var i = 0u; i < n; i = i + 1u) {
            let d = locals[DAB_BASE + start + i];
            let ex = (u - d.x) * aspect;
            let ey = v - d.y;
            let dd = sqrt(ex * ex + ey * ey);
            let r = max(d.z, 1e-4);
            let cov = 1.0 - sstep(r * 0.5, r, dd);
            let flow = clamp(d.w, -1.0, 1.0);
            let cc = cov * abs(flow);
            if (flow < 0.0) {
                acc = acc * (1.0 - cc);
            } else {
                acc = max(acc, cc);
            }
        }
        a = acc;
    }
    a = clamp(a, 0.0, 1.0);
    if (locals[base].y > 0.5) {
        a = 1.0 - a;
    }
    return a;
}

/// 局部修正：与 CPU `apply_correction` 同序（线性白平衡 → 编码域曝光/对比/明暗/饱和）。
fn correction_op(lin: vec3<f32>, base: u32) -> vec3<f32> {
    let g = locals[base + 3u];
    let c = locals[base + 4u];
    let d = locals[base + 5u];
    var px = lin * vec3<f32>(g.x, g.y, g.z);
    // 全为 0 时不做编解码往返，避免引入与 CPU 不同的舍入误差。
    if (g.w == 0.0 && c.x == 0.0 && c.y == 0.0 && c.z == 0.0 && c.w == 0.0 && d.x == 0.0 && d.y == 0.0) {
        return px;
    }
    var e = encoded(px);
    if (g.w != 0.0) {
        e = e * exp2(g.w);
    }
    e = contrast_op(e, c.x);
    e = tonal_with(e, c.y, c.z, c.w, d.x);
    e = saturation_op(e, d.y);
    return decoded(e);
}

/// 按顺序叠加所有局部蒙版（与 CPU 的逐蒙版混合同序）。
fn apply_locals_px(lin: vec3<f32>, gid: vec3<u32>) -> vec3<f32> {
    let n = u32(locals[0].x);
    if (n == 0u) {
        return lin;
    }
    let w = f32(u32(P.width));
    let h = f32(max(u32(P.height), 1u));
    let u = (f32(gid.x) + 0.5) / w;
    let v = (f32(gid.y) + 0.5) / h;
    let aspect = w / h;
    var out = lin;
    for (var i = 0u; i < n; i = i + 1u) {
        let base = 1u + i * LOCAL_VECS;
        let a = mask_alpha(u, v, aspect, base);
        if (a <= 1e-4) {
            continue;
        }
        let dst_c = correction_op(out, base);
        out = out + (dst_c - out) * a;
    }
    return out;
}

/// 1D LUT 的单通道采样（与 CPU 的线性插值一致）。
fn lut1d_ch(x: f32, c: u32) -> f32 {
    let n = max(P.lut_size - 1.0, 1.0);
    let f = x * n;
    let i0 = u32(floor(f));
    let i1 = min(i0 + 1u, u32(P.lut_size) - 1u);
    let k = f - floor(f);
    let a = cube[i0];
    let b = cube[i1];
    var av: f32;
    var bv: f32;
    if (c == 0u) {
        av = a.x;
        bv = b.x;
    } else if (c == 1u) {
        av = a.y;
        bv = b.y;
    } else {
        av = a.z;
        bv = b.z;
    }
    return av + (bv - av) * k;
}

/// 胶片 LUT：与 CPU 一样在编码（sRGB）域采样，再按强度线性混合。
fn cube_lut_op(lin: vec3<f32>) -> vec3<f32> {
    if ((u32(P.flags) & FLAG_LUT) == 0u) {
        return lin;
    }
    let strength = clamp(P.lut_strength, 0.0, 1.0);
    if (strength <= 0.0) {
        return lin;
    }
    let e = encoded(lin);
    let span = max(P.lut_dmax.xyz - P.lut_dmin.xyz, vec3<f32>(1e-6));
    let t = clamp((e - P.lut_dmin.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0));
    var o: vec3<f32>;
    if (u32(P.lut_kind) == 1u) {
        o = vec3<f32>(lut1d_ch(t.x, 0u), lut1d_ch(t.y, 1u), lut1d_ch(t.z, 2u));
    } else {
        let n = u32(max(P.lut_size, 2.0));
        let f = t * f32(n - 1u);
        let i0 = vec3<u32>(floor(f));
        let i1 = min(i0 + vec3<u32>(1u), vec3<u32>(n - 1u));
        let k = f - floor(f);
        let nn = n * n;
        let c000 = cube[i0.x + i0.y * n + i0.z * nn].xyz;
        let c100 = cube[i1.x + i0.y * n + i0.z * nn].xyz;
        let c010 = cube[i0.x + i1.y * n + i0.z * nn].xyz;
        let c110 = cube[i1.x + i1.y * n + i0.z * nn].xyz;
        let c001 = cube[i0.x + i0.y * n + i1.z * nn].xyz;
        let c101 = cube[i1.x + i0.y * n + i1.z * nn].xyz;
        let c011 = cube[i0.x + i1.y * n + i1.z * nn].xyz;
        let c111 = cube[i1.x + i1.y * n + i1.z * nn].xyz;
        let c00 = mix(c000, c100, k.x);
        let c10 = mix(c010, c110, k.x);
        let c01 = mix(c001, c101, k.x);
        let c11 = mix(c011, c111, k.x);
        o = mix(mix(c00, c10, k.y), mix(c01, c11, k.y), k.z);
    }
    return decoded(e + (o - e) * strength);
}

/// 完整的逐像素链路：调色 → 局部修正 → 胶片 LUT（与 CPU 同序）。
fn finish_px(lin: vec3<f32>, gid: vec3<u32>) -> vec3<f32> {
    return cube_lut_op(apply_locals_px(lin, gid));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(P.width);
    let h = u32(P.height);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    textureStore(
        dst,
        vec2<i32>(i32(gid.x), i32(gid.y)),
        vec4<f32>(finish_px(grade_px(gid), gid), 1.0)
    );
}

/// 视频预览用：直接输出 8bit sRGB（RGBA8），省掉 CPU 侧二次转换。
@compute @workgroup_size(8, 8, 1)
fn main_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(P.width);
    let h = u32(P.height);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let c = encoded(finish_px(grade_px(gid), gid));
    textureStore(dst8, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(c, 1.0));
}
