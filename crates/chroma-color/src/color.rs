//! 色彩基础：传递函数、CIE 白点、白平衡、HSL。

pub const EPS: f32 = 1e-6;

/// Rec.709 亮度权重。
pub const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

#[inline]
pub fn luma(rgb: [f32; 3]) -> f32 {
    LUMA[0] * rgb[0] + LUMA[1] * rgb[1] + LUMA[2] * rgb[2]
}

/// sRGB 解码：8bit 编码值 → 线性光。
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB 编码：线性光 → 显示值。
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// BT.709 编码（视频素材常见）。
#[inline]
pub fn linear_to_rec709(c: f32) -> f32 {
    let c = c.max(0.0);
    if c < 0.018 {
        4.5 * c
    } else {
        1.099 * c.powf(0.45) - 0.099
    }
}

#[inline]
pub fn rec709_to_linear(c: f32) -> f32 {
    if c < 0.081 {
        c / 4.5
    } else {
        ((c + 0.099) / 1.099).powf(1.0 / 0.45)
    }
}

/// 线性 sRGB → XYZ(D65)。
pub fn rgb_to_xyz(rgb: [f32; 3]) -> [f32; 3] {
    [
        0.412_456_4 * rgb[0] + 0.357_576_1 * rgb[1] + 0.180_437_5 * rgb[2],
        0.212_672_9 * rgb[0] + 0.715_152_2 * rgb[1] + 0.072_175_0 * rgb[2],
        0.019_333_9 * rgb[0] + 0.119_192_0 * rgb[1] + 0.950_304_1 * rgb[2],
    ]
}

/// XYZ(D65) → 线性 sRGB。
pub fn xyz_to_rgb(xyz: [f32; 3]) -> [f32; 3] {
    [
        3.240_454_2 * xyz[0] - 1.537_138_5 * xyz[1] - 0.498_531_4 * xyz[2],
        -0.969_266_0 * xyz[0] + 1.876_010_8 * xyz[1] + 0.041_556_0 * xyz[2],
        0.055_643_4 * xyz[0] - 0.204_025_9 * xyz[1] + 1.057_225_2 * xyz[2],
    ]
}

/// 普朗克黑体轨迹的 CIE xy 近似（Kim et al.），适用 1667K–25000K。
pub fn planckian_xy(kelvin: f32) -> [f32; 2] {
    let t = kelvin.clamp(1667.0, 25_000.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let x = if t <= 4000.0 {
        -0.266_123_9e9 / t3 - 0.234_358_9e6 / t2 + 0.877_695_6e3 / t + 0.179_910
    } else {
        -3.025_846_9e9 / t3 + 2.107_037_9e6 / t2 + 0.222_634_7e3 / t + 0.240_390
    };
    let y = if t <= 2222.0 {
        -1.106_381_4 * x * x * x - 1.348_110_2 * x * x + 3.432_739_4 * x - 0.030_118
    } else if t <= 4000.0 {
        -0.954_947_6 * x * x * x - 1.374_185_9 * x * x + 2.419_789_6 * x - 0.010_468
    } else {
        3.081_758_0 * x * x * x - 5.873_386_7 * x * x + 3.751_129_6 * x - 0.370_014
    };
    [x, y]
}

/// 给定色温的线性 sRGB 白点（Y 归一化到 1）。
pub fn white_rgb(kelvin: f32, tint: f32) -> [f32; 3] {
    let [x, y] = planckian_xy(kelvin);
    // tint 沿普朗克轨迹法线偏移：正值偏品红（减少绿）。
    let t = (tint / 150.0).clamp(-1.0, 1.0);
    let dy = -0.06 * t;
    let yv = (y + dy).clamp(0.05, 0.95);
    let xv = (x + 0.012 * t).clamp(0.05, 0.95);
    let big_y = 1.0;
    let big_x = xv / yv * big_y;
    let big_z = (1.0 - xv - yv) / yv * big_y;
    let mut rgb = xyz_to_rgb([big_x, big_y, big_z]);
    for c in rgb.iter_mut() {
        *c = c.max(1e-4);
    }
    let l = luma(rgb);
    if l > EPS {
        for c in rgb.iter_mut() {
            *c /= l;
        }
    }
    rgb
}

/// 白平衡增益：把 6500K 视作中性参考。
///
/// 与 Lr 的语义一致：色温滑块数值越大，画面越暖。
pub fn wb_gains(kelvin: f32, tint: f32) -> [f32; 3] {
    let reference = white_rgb(6500.0, 0.0);
    // Lr 的 tint 正值是「画面加品红」，对应抵消偏绿的光源，
    // 所以这里要把 tint 取反成光源的绿偏，再除掉它才得到品红。
    let target = white_rgb(kelvin, -tint);
    let mut g = [
        reference[0] / target[0],
        reference[1] / target[1],
        reference[2] / target[2],
    ];
    // 保持亮度，避免调色温顺带改变曝光。
    let l = luma(g);
    if l > EPS {
        for c in g.iter_mut() {
            *c /= l;
        }
    }
    g
}

/// 线性 RGB → HSL（h∈[0,1)，s/l∈[0,1]）。用于 HSL 面板与颜色分级。
pub fn rgb_to_hsl(rgb: [f32; 3]) -> [f32; 3] {
    let (r, g, b) = (rgb[0], rgb[1], rgb[2]);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = (max + min) * 0.5;
    let d = max - min;
    if d.abs() < EPS {
        return [0.0, 0.0, l];
    }
    let s = if l > 0.5 {
        d / (2.0 - max - min).max(EPS)
    } else {
        d / (max + min).max(EPS)
    };
    let h = if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    [h / 6.0, s.clamp(0.0, 1.0), l]
}

pub fn hsl_to_rgb(hsl: [f32; 3]) -> [f32; 3] {
    let h = hsl[0].rem_euclid(1.0);
    let s = hsl[1].clamp(0.0, 1.0);
    let l = hsl[2].clamp(0.0, 1.0);
    if s.abs() < EPS {
        return [l, l, l];
    }
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    [
        hue_to_rgb(p, q, h + 1.0 / 3.0),
        hue_to_rgb(p, q, h),
        hue_to_rgb(p, q, h - 1.0 / 3.0),
    ]
}

fn hue_to_rgb(p: f32, q: f32, t: f32) -> f32 {
    let t = t.rem_euclid(1.0);
    if t < 1.0 / 6.0 {
        p + (q - p) * 6.0 * t
    } else if t < 0.5 {
        q
    } else if t < 2.0 / 3.0 {
        p + (q - p) * (2.0 / 3.0 - t) * 6.0
    } else {
        p
    }
}

/// 环形色相差，返回 [0, 0.5]。
#[inline]
pub fn hue_dist(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(1.0);
    d.min(1.0 - d)
}
