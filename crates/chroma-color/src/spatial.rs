//! 空间类调整：纹理、清晰度、去朦胧、锐化、降噪、颗粒、暗角。
//!
//! 全部在 CPU 上实现为参考版本；GPU 端用同一套参数、同样的模糊半径换算，
//! 以保证双端画面一致。

use crate::color::{luma, linear_to_srgb, srgb_to_linear};
use crate::image::Image;
use crate::mask::smoothstep;
use crate::params::Effects;

/// exp(-x) 的 512 项查表，x∈[0,24]。
///
/// 双边降噪每个像素要做 9 次 exp；1080p 一帧约 1800 万次，
/// 直接调 `exp()` 会成为整条管线最贵的一步。
fn exp_neg(x: f32) -> f32 {
    const N: usize = 512;
    const MAX: f32 = 24.0;
    static TABLE: std::sync::OnceLock<[f32; N]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0.0f32; N];
        for (i, v) in t.iter_mut().enumerate() {
            let x = i as f32 / (N - 1) as f32 * MAX;
            *v = (-x).exp();
        }
        t
    });
    if x <= 0.0 {
        return 1.0;
    }
    if x >= MAX {
        return 0.0;
    }
    let f = x * ((N - 1) as f32 / MAX);
    let i = f as usize;
    let d = f - i as f32;
    table[i] + (table[i + 1] - table[i]) * d
}

/// 高分位（去朦胧的大气光）。
///
/// 以前把整帧亮度排序后取 99.5%，720p 一帧光排序就要几十毫秒；
/// 改成 1024 桶直方图，O(n) 且精度足够。
fn high_percentile(values: &[f32], q: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    const BINS: usize = 1024;
    let mut max = 0.0f32;
    for &v in values {
        if v > max {
            max = v;
        }
    }
    if max <= 0.0 {
        return 0.0;
    }
    let scale = (BINS - 1) as f32 / max;
    let mut hist = vec![0u32; BINS];
    for &v in values {
        let i = (v.max(0.0) * scale) as usize;
        hist[i.min(BINS - 1)] += 1;
    }
    let target = ((values.len() as f32 * q).ceil() as usize).min(values.len());
    let mut acc = 0usize;
    for (i, &count) in hist.iter().enumerate() {
        acc += count as usize;
        if acc >= target {
            return (i as f32 + 0.5) / scale;
        }
    }
    max
}

/// 可分离盒式模糊（O(n)），多次叠加逼近高斯。
pub fn blur(src: &[f32], w: usize, h: usize, radius: f32) -> Vec<f32> {
    let r = radius.max(0.0);
    if r < 0.5 {
        return src.to_vec();
    }
    // 两块缓冲来回倒：4K 下一趟 pass 就 33MB，以前六趟各自分配，
    // 反复申请/清零/缺页比计算本身还贵。
    let mut a = vec![0.0f32; w * h];
    let mut b = vec![0.0f32; w * h];
    blur_pass_into(src, w, h, r, true, &mut b);
    blur_pass_into(&b, w, h, r, false, &mut a);
    blur_pass_into(&a, w, h, r * 0.66, true, &mut b);
    blur_pass_into(&b, w, h, r * 0.66, false, &mut a);
    blur_pass_into(&a, w, h, r * 0.44, true, &mut b);
    blur_pass_into(&b, w, h, r * 0.44, false, &mut a);
    a
}

fn blur_pass_into(
    src: &[f32],
    w: usize,
    h: usize,
    radius: f32,
    horiz: bool,
    out: &mut [f32],
) {
    if w == 0 || h == 0 {
        return;
    }
    let rad = radius.round().max(1.0) as isize;
    let norm = 1.0 / (rad * 2 + 1) as f32;
    // 各行/各列互不依赖，走全局线程池按行并行。
    // 注意不要在这里新建线程：一次调色有几十个模糊 pass，
    // 每个 pass 都 spawn 一批线程会把 360p 预览拖到 20fps 以下。
    if horiz {
        crate::pipeline::par_rows(out, w, |y, row| {
            blur_h_row(src, w, rad, norm, y, row);
        });
    } else {
        crate::pipeline::par_rows(out, w, |y, row| {
            blur_v_band(src, w, h, rad, norm, y, y + 1, row);
        });
    }
}

/// 横向盒式模糊：窗口沿 x 滑动，每个像素只做一加一减，开销与半径无关。
fn blur_h_row(src: &[f32], w: usize, rad: isize, norm: f32, y: usize, out: &mut [f32]) {
    let clamp_x = |i: isize| i.clamp(0, w as isize - 1) as usize;
    let row = y * w;
    let mut sum = 0.0f32;
    for k in -rad..=rad {
        sum += src[row + clamp_x(k)];
    }
    for (x, o) in out.iter_mut().enumerate() {
        if x > 0 {
            sum += src[row + clamp_x(x as isize + rad)];
            sum -= src[row + clamp_x(x as isize - rad - 1)];
        }
        *o = sum * norm;
    }
}

/// 纵向盒式模糊的若干行（[y0, y1)）。
///
/// 对每一列沿 y 维护窗口和：带宽内第一行按半径累加一次，之后每行只做一加一减。
fn blur_v_band(
    src: &[f32],
    w: usize,
    h: usize,
    rad: isize,
    norm: f32,
    y0: usize,
    y1: usize,
    out: &mut [f32],
) {
    let clamp_y = |i: isize| i.clamp(0, h as isize - 1) as usize;
    let mut sums = vec![0.0f32; w];
    for k in -rad..=rad {
        let yy = clamp_y(y0 as isize + k);
        let row = &src[yy * w..(yy + 1) * w];
        for (s, v) in sums.iter_mut().zip(row) {
            *s += *v;
        }
    }
    for y in y0..y1 {
        if y > y0 {
            let add = clamp_y(y as isize + rad);
            let sub = clamp_y(y as isize - rad - 1);
            for x in 0..w {
                sums[x] += src[add * w + x] - src[sub * w + x];
            }
        }
        let o = &mut out[(y - y0) * w..(y - y0 + 1) * w];
        for x in 0..w {
            o[x] = sums[x] * norm;
        }
    }
}

fn luma_plane(img: &Image) -> Vec<f32> {
    img.data.iter().map(|p| luma(*p)).collect()
}

/// 按目标亮度在保持色相的前提下缩放一个像素。
#[inline]
fn scale_px(p: [f32; 3], new_l: f32) -> [f32; 3] {
    let old = luma(p);
    if old < 1e-5 {
        let d = new_l.max(0.0);
        return [p[0] + d, p[1] + d, p[2] + d];
    }
    let r = (new_l / old).max(0.0);
    [p[0] * r, p[1] * r, p[2] * r]
}

/// 纹理 + 清晰度 + 去朦胧。在线性光下执行。
pub fn enhance(img: &mut Image, texture: f32, clarity: f32, dehaze: f32) {
    let (w, h) = (img.width, img.height);
    let short = w.min(h) as f32;

    if texture != 0.0 {
        let base = luma_plane(img);
        let r = (short * 0.0016).max(1.0);
        let b = blur(&base, w, h, r);
        let amt = texture / 100.0;
        crate::pipeline::par_rows(&mut img.data, w, |y, row| {
            for (x, px) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let d = base[i] - b[i];
                // 抑制极小的高频（噪声），只增强有结构的中频。
                let gate = smoothstep(0.002, 0.02, d.abs());
                let nl = base[i] + d * amt * gate;
                *px = scale_px(*px, nl.max(0.0));
            }
        });
    }

    if clarity != 0.0 {
        let base = luma_plane(img);
        let r = (short * 0.012).max(2.0);
        let b = blur(&base, w, h, r);
        let amt = clarity / 100.0;
        crate::pipeline::par_rows(&mut img.data, w, |y, row| {
            for (x, px) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let d = base[i] - b[i];
                // 中间调优先，避免死黑与死白被推爆。
                let m = smoothstep(0.0, 0.25, base[i]) * (1.0 - smoothstep(0.75, 1.4, base[i]));
                let nl = base[i] + d * amt * 0.9 * m;
                *px = scale_px(*px, nl.max(0.0));
            }
        });
    }

    if dehaze != 0.0 {
        let base = luma_plane(img);
        let r = (short * 0.02).max(3.0);
        let dark: Vec<f32> = img
            .data
            .iter()
            .map(|p| p[0].min(p[1]).min(p[2]))
            .collect();
        let dark = blur(&dark, w, h, r);
        // 大气光：亮部的高分位近似（直方图，避免整帧排序）。
        let a = high_percentile(&base, 0.995).max(0.35);
        let amt = dehaze / 100.0;
        crate::pipeline::par_rows(&mut img.data, w, |y, row| {
            for (x, px) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let p = *px;
                if amt > 0.0 {
                    let t = (1.0 - 0.85 * amt * dark[i].clamp(0.0, 1.0)).clamp(0.15, 1.0);
                    let j = [
                        (p[0] - a) / t + a,
                        (p[1] - a) / t + a,
                        (p[2] - a) / t + a,
                    ];
                    *px = [j[0].max(0.0), j[1].max(0.0), j[2].max(0.0)];
                } else {
                    // 负值 = 加雾：向大气光靠拢，同时抬黑位。
                    let k = -amt;
                    let lift = 0.12 * k;
                    *px = [
                        p[0] + (a - p[0]) * 0.35 * k + lift,
                        p[1] + (a - p[1]) * 0.35 * k + lift,
                        p[2] + (a - p[2]) * 0.35 * k + lift,
                    ];
                }
            }
        });
    }
}

/// USM 锐化，含细节与蒙版。
pub fn sharpen(img: &mut Image, amount: f32, radius: f32, detail: f32, masking: f32) {
    if amount <= 0.0 {
        return;
    }
    let (w, h) = (img.width, img.height);
    let base = luma_plane(img);
    let b = blur(&base, w, h, radius.max(0.5));
    let amt = amount / 100.0;
    let d_gain = 0.6 + 0.8 * (detail / 100.0);
    let gate_lo = 0.002 + (masking / 100.0) * 0.06;
    let gate_hi = gate_lo + 0.02 + (masking / 100.0) * 0.05;
    crate::pipeline::par_rows(&mut img.data, w, |y, row| {
        for (x, px) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let d = base[i] - b[i];
            let gate = if masking > 0.0 {
                smoothstep(gate_lo, gate_hi, d.abs())
            } else {
                1.0
            };
            let nl = base[i] + d * amt * d_gain * gate;
            *px = scale_px(*px, nl.max(0.0));
        }
    });
}

/// 降噪：亮度用双边滤波，颜色通道走大半径均值。
pub fn denoise(img: &mut Image, lum_amt: f32, color_amt: f32) {
    let (w, h) = (img.width, img.height);
    if lum_amt > 0.0 {
        let base = luma_plane(img);
        let sigma = 0.01 + (lum_amt / 100.0) * 0.18;
        let strength = (lum_amt / 100.0).min(1.0);
        let mut out = vec![0.0f32; base.len()];
        let inv2s2 = 1.0 / (2.0 * sigma * sigma);
        crate::pipeline::par_rows(&mut out, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let c = base[y * w + x];
                let mut acc = 0.0;
                let mut wsum = 0.0;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let xx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let yy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let v = base[yy * w + xx];
                        let d = v - c;
                        let wt = exp_neg(d * d * inv2s2);
                        acc += v * wt;
                        wsum += wt;
                    }
                }
                *o = c + (acc / wsum.max(1e-6) - c) * strength;
            }
        });
        crate::pipeline::par_rows(&mut img.data, w, |y, row| {
            for (x, px) in row.iter_mut().enumerate() {
                *px = scale_px(*px, out[y * w + x].max(0.0));
            }
        });
    }

    if color_amt > 0.0 {
        let strength = (color_amt / 100.0).min(1.0);
        let mut cb = vec![0.0f32; img.data.len()];
        let mut cr = vec![0.0f32; img.data.len()];
        crate::pipeline::par_rows(&mut cb, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let p = img.data[y * w + x];
                *o = p[2] - luma(p);
            }
        });
        crate::pipeline::par_rows(&mut cr, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let p = img.data[y * w + x];
                *o = p[0] - luma(p);
            }
        });
        let r = 1.0 + (color_amt / 100.0) * 3.0;
        let cb = blur(&cb, w, h, r);
        let cr = blur(&cr, w, h, r);
        crate::pipeline::par_rows(&mut img.data, w, |y, row| {
            for (x, px) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let l = luma(*px);
                let old_cb = px[2] - l;
                let old_cr = px[0] - l;
                let ncb = old_cb + (cb[i] - old_cb) * strength;
                let ncr = old_cr + (cr[i] - old_cr) * strength;
                let g = px[1] - l;
                *px = [
                    (l + ncr).max(0.0),
                    (l + g).max(0.0),
                    (l + ncb).max(0.0),
                ];
            }
        });
    }
}

#[inline]
fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x27d4_eb2d) ^ (y as u32).wrapping_mul(0x1656_67b1) ^ seed;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2545_f491);
    h ^= h >> 13;
    ((h & 0xffff) as f32 / 32767.5) - 1.0
}

/// 颗粒：在编码空间叠加，避免暗部被压得太脏。
pub fn grain(img: &mut Image, amount: f32, size: f32, roughness: f32) {
    if amount <= 0.0 {
        return;
    }
    let w = img.width;
    let amp = (amount / 100.0) * 0.10;
    let cell = (1.0 + (size / 100.0) * 3.0).max(1.0);
    let rough = (roughness / 100.0).clamp(0.0, 1.0);
    crate::pipeline::par_rows(&mut img.data, w, |y, row| {
        for (x, p) in row.iter_mut().enumerate() {
            // +1e-4 抵消 GPU 除法与 CPU 的舍入差，保证整数边界处两端取同一单元。
            let cx = (x as f32 / cell + 1e-4) as i32;
            let cy = (y as f32 / cell + 1e-4) as i32;
            let n = hash2(cx, cy, 0x9e37);
            // roughness 高时混入更细的噪声，颗粒更粗糙。
            let fine = hash2(x as i32, y as i32, 0x51ed);
            let n = n * (1.0 - rough * 0.6) + fine * rough * 0.6;
            for c in 0..3 {
                let e = linear_to_srgb(p[c]);
                // 中间调颗粒最明显。
                let m = 1.0 - (e - 0.5).abs() * 1.2;
                p[c] = srgb_to_linear((e + n * amp * m.clamp(0.0, 1.0)).clamp(0.0, 1.0));
            }
        }
    });
}

/// 暗角。
pub fn vignette(img: &mut Image, fx: &Effects) {
    let amt = fx.vignette_amount / 100.0;
    if amt == 0.0 {
        return;
    }
    let (w, h) = (img.width, img.height);
    let mid = fx.vignette_midpoint.clamp(0.0, 1.0);
    let feather = (fx.vignette_feather / 100.0).clamp(0.02, 1.0);
    let protect = (fx.vignette_highlights / 100.0).clamp(0.0, 1.0);
    let aw = w as f32;
    let ah = h as f32;
    crate::pipeline::par_rows(&mut img.data, w, |y, row| {
        let v = (y as f32 + 0.5) / ah * 2.0 - 1.0;
        for (x, p) in row.iter_mut().enumerate() {
            let u = (x as f32 + 0.5) / aw * 2.0 - 1.0;
            let d = ((u * u + v * v) * 0.5).sqrt(); // 0 中心 → 1 角
            let inner = (mid * 0.95).clamp(0.0, 0.95);
            let t = smoothstep(inner, inner + feather, d);
            let mut k = 1.0 + amt * t; // 负 amt 压暗
            if amt < 0.0 {
                let l = luma(*p);
                let hi = smoothstep(0.55, 1.0, l) * protect;
                k = 1.0 + amt * t * (1.0 - hi);
            }
            p[0] = (p[0] * k).max(0.0);
            p[1] = (p[1] * k).max(0.0);
            p[2] = (p[2] * k).max(0.0);
        }
    });
}
