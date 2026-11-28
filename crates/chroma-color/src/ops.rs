//! 逐像素色调与颜色运算。
//!
//! 约定：`e` 表示「编码值」（sRGB 曲线后的 [0,1] 显示值），
//! 亮度类操作在编码空间做，以贴近 Lr 的观感；白平衡与曝光在线性空间做。

use crate::color::*;
use crate::mask::smoothstep;
use crate::params::{Basic, ColorGrading, Correction, Hsl};

/// 线性曝光增益。
#[inline]
pub fn exposure(rgb: [f32; 3], ev: f32) -> [f32; 3] {
    let g = 2.0f32.powf(ev);
    [rgb[0] * g, rgb[1] * g, rgb[2] * g]
}

#[inline]
pub fn luma_e(e: [f32; 3]) -> f32 {
    luma(e)
}

/// 对比度：以 0.5 为支点的对称 gamma S 曲线，单调、两端收敛。
#[inline]
pub fn contrast(e: [f32; 3], amount: f32) -> [f32; 3] {
    if amount.abs() < 1e-4 {
        return e;
    }
    let k = (0.7 * (amount / 100.0)).exp();
    let f = |v: f32| -> f32 {
        let v = v.clamp(0.0, 1.0);
        if v < 0.5 {
            0.5 * (2.0 * v).powf(k)
        } else {
            1.0 - 0.5 * (2.0 * (1.0 - v)).powf(k)
        }
    };
    [f(e[0]), f(e[1]), f(e[2])]
}

/// 高光 / 阴影 / 白色 / 黑色。
pub fn tonal(e: [f32; 3], b: &Basic) -> [f32; 3] {
    if b.highlights == 0.0 && b.shadows == 0.0 && b.whites == 0.0 && b.blacks == 0.0 {
        return e;
    }
    let l = luma(e).clamp(0.0, 1.0);
    let mut l2 = l;
    if b.highlights != 0.0 {
        let w = smoothstep(0.45, 1.0, l);
        l2 += (b.highlights / 100.0) * 0.22 * w;
    }
    if b.shadows != 0.0 {
        let w = 1.0 - smoothstep(0.0, 0.55, l);
        l2 += (b.shadows / 100.0) * 0.22 * w;
    }
    if b.whites != 0.0 {
        let w = smoothstep(0.5, 1.0, l).powi(2);
        l2 += (b.whites / 100.0) * 0.25 * w;
    }
    if b.blacks != 0.0 {
        let w = (1.0 - smoothstep(0.0, 0.5, l)).powi(2);
        l2 += (b.blacks / 100.0) * 0.25 * w;
    }
    // 逐通道加同一偏移，而不是按亮度比例缩放：
    // 大幅提暗部时按比例缩放会把 8bit 素材的彩色噪声放大十几倍，出现彩色断层/色斑。
    let d = l2.clamp(0.0, 1.0) - l;
    [
        (e[0] + d).clamp(0.0, 1.0),
        (e[1] + d).clamp(0.0, 1.0),
        (e[2] + d).clamp(0.0, 1.0),
    ]
}

/// 饱和度（-100–100）。
#[inline]
pub fn saturation(e: [f32; 3], amount: f32) -> [f32; 3] {
    if amount == 0.0 {
        return e;
    }
    let l = luma(e);
    let f = 1.0 + amount / 100.0;
    [
        (l + (e[0] - l) * f).max(0.0),
        (l + (e[1] - l) * f).max(0.0),
        (l + (e[2] - l) * f).max(0.0),
    ]
}

/// 鲜艳度：越饱和的颜色越少受影响，并对橙色（肤色）保护。
pub fn vibrance(e: [f32; 3], amount: f32) -> [f32; 3] {
    if amount == 0.0 {
        return e;
    }
    let hsl = rgb_to_hsl(e);
    let s = hsl[1];
    // 已有饱和度越高，增益越小。
    let sat_weight = (1.0 - s).clamp(0.0, 1.0);
    // 肤色区间（约 20°–45°）衰减。
    let skin = 1.0 - 0.75 * (1.0 - smoothstep(0.0, 0.14, hue_dist(hsl[0], 0.09)));
    let f = 1.0 + (amount / 100.0) * sat_weight * skin;
    saturation(e, (f - 1.0) * 100.0)
}

/// HSL 面板：8 个色带各自调整色相 / 饱和度 / 明亮度。
pub fn hsl_adjust(e: [f32; 3], hsl: &Hsl) -> [f32; 3] {
    if hsl.is_identity() {
        return e;
    }
    let mut c = rgb_to_hsl(e);
    // 低饱和像素不做色相偏移，避免灰面染色。
    let chroma_gate = smoothstep(0.02, 0.18, c[1]);
    if chroma_gate <= 0.0 {
        return e;
    }
    let hdeg = c[0] * 360.0;
    let bands = hsl.bands();
    let mut dh = 0.0;
    let mut ds = 0.0;
    let mut dl = 0.0;
    for i in 0..8 {
        let center = Hsl::CENTERS_DEG[i];
        // 与相邻色带中心的距离决定权重：边界处两带各占一半。
        let prev = Hsl::CENTERS_DEG[(i + 7) % 8];
        let next = Hsl::CENTERS_DEG[(i + 1) % 8];
        let span_l = wrap_deg(center - prev);
        let span_r = wrap_deg(next - center);
        let d = wrap_deg(hdeg - center); // (-180,180]
        let w = if d >= 0.0 {
            (1.0 - d / span_r).clamp(0.0, 1.0)
        } else {
            (1.0 + d / span_l).clamp(0.0, 1.0)
        };
        if w <= 0.0 {
            continue;
        }
        let b = bands[i];
        dh += b.hue / 100.0 * 0.12 * w;
        ds += b.saturation / 100.0 * w;
        // 亮度按比例缩放而不是加固定量，否则暗部会被直接压到 0，出现黑块/断层。
        dl += b.luminance / 100.0 * 0.5 * w;
    }
    c[0] = (c[0] + dh * chroma_gate).rem_euclid(1.0);
    c[1] = (c[1] * (1.0 + ds * chroma_gate)).clamp(0.0, 1.0);
    c[2] = (c[2] * (1.0 + dl * chroma_gate)).clamp(0.0, 1.0);
    hsl_to_rgb(c)
}

fn wrap_deg(d: f32) -> f32 {
    let mut x = d % 360.0;
    if x > 180.0 {
        x -= 360.0;
    }
    if x <= -180.0 {
        x += 360.0;
    }
    x
}

/// 三向颜色分级。
pub fn color_grading(e: [f32; 3], g: &ColorGrading) -> [f32; 3] {
    if g.is_identity() {
        return e;
    }
    let l = luma(e).clamp(0.0, 1.0);
    // balance 移动三区的交界，blending 加宽交叠。
    let shift = (g.balance / 100.0) * 0.18;
    let soft = 0.18 + (g.blending / 100.0) * 0.32;
    let lo = 0.33 + shift;
    let hi = 0.66 + shift;
    let w_sh = 1.0 - smoothstep(lo - soft, lo + soft, l);
    let w_hi = smoothstep(hi - soft, hi + soft, l);
    let w_mid = (1.0 - w_sh - w_hi).clamp(0.0, 1.0);

    let mut out = e;
    for (wheel, w) in [
        (&g.shadows, w_sh),
        (&g.midtones, w_mid),
        (&g.highlights, w_hi),
    ] {
        if w <= 1e-4 {
            continue;
        }
        out = apply_wheel(out, wheel.hue, wheel.saturation, wheel.luminance, w);
    }
    // 全局色轮最后叠加，覆盖整幅画面。
    if !g.global.is_identity() {
        out = apply_wheel(
            out,
            g.global.hue,
            g.global.saturation,
            g.global.luminance,
            1.0,
        );
    }
    out
}

fn apply_wheel(e: [f32; 3], hue_deg: f32, sat: f32, lum: f32, weight: f32) -> [f32; 3] {
    let mut out = e;
    if sat > 0.0 {
        let tint = hsl_to_rgb([(hue_deg / 360.0).rem_euclid(1.0), 1.0, 0.5]);
        // 去掉亮度分量，保证上色不改变整体明暗。
        let tl = luma(tint);
        let dir = [tint[0] - tl, tint[1] - tl, tint[2] - tl];
        // 乘性上色：纯黑仍是纯黑，不会把暗部的 8bit 噪声直接抬成蓝斑/色块。
        let k = (sat / 100.0) * 0.9 * weight;
        let g = [
            (1.0 + dir[0] * k).max(0.0),
            (1.0 + dir[1] * k).max(0.0),
            (1.0 + dir[2] * k).max(0.0),
        ];
        out = [
            (out[0] * g[0]).clamp(0.0, 1.0),
            (out[1] * g[1]).clamp(0.0, 1.0),
            (out[2] * g[2]).clamp(0.0, 1.0),
        ];
    }
    if lum != 0.0 {
        // 同样用加法而不是按亮度比例缩放，避免暗部被放大出噪声。
        let d = (lum / 100.0) * 0.2 * weight;
        out = [
            (out[0] + d).clamp(0.0, 1.0),
            (out[1] + d).clamp(0.0, 1.0),
            (out[2] + d).clamp(0.0, 1.0),
        ];
    }
    out
}

/// 局部调整的逐像素部分（不含空间类：纹理 / 清晰度 / 去朦胧由 spatial 处理）。
pub fn apply_correction(e: [f32; 3], c: &Correction) -> [f32; 3] {
    let mut out = e;
    if c.exposure != 0.0 {
        let g = 2.0f32.powf(c.exposure);
        out = [out[0] * g, out[1] * g, out[2] * g];
    }
    if c.contrast != 0.0 {
        out = contrast(out, c.contrast);
    }
    let b = Basic {
        temp: c.temp,
        tint: c.tint,
        highlights: c.highlights,
        shadows: c.shadows,
        whites: c.whites,
        blacks: c.blacks,
        ..Basic::default()
    };
    out = tonal(out, &b);
    if c.saturation != 0.0 {
        out = saturation(out, c.saturation);
    }
    out
}

/// 局部白平衡增益（在线性光下调用）。
///
/// 局部面板的色温是 -100–100 的相对量（与 Lr 局部调整一致），0 即恒等。
pub fn correction_wb_gains(c: &Correction) -> [f32; 3] {
    if c.temp == 0.0 && c.tint == 0.0 {
        return [1.0, 1.0, 1.0];
    }
    let t = (c.temp / 100.0).clamp(-1.0, 1.0);
    let kelvin = if t >= 0.0 {
        6500.0 + 2200.0 * t
    } else {
        6500.0 + 2600.0 * t
    };
    let tint = (c.tint / 100.0).clamp(-1.0, 1.0) * 100.0;
    let g = wb_gains(kelvin, tint);
    let l = luma(g);
    [g[0] / l, g[1] / l, g[2] / l]
}
