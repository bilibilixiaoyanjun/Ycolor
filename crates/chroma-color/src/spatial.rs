//! 空间类调整：纹理、清晰度、去朦胧、锐化、降噪、颗粒、暗角。
//!
//! 全部在 CPU 上实现为参考版本；GPU 端用同一套参数、同样的模糊半径换算，
//! 以保证双端画面一致。

use crate::color::{luma, linear_to_srgb, srgb_to_linear};
use crate::image::Image;
use crate::mask::smoothstep;
use crate::params::Effects;

/// 可分离盒式模糊（O(n)），多次叠加逼近高斯。
pub fn blur(src: &[f32], w: usize, h: usize, radius: f32) -> Vec<f32> {
    let r = radius.max(0.0);
    if r < 0.5 {
        return src.to_vec();
    }
    let mut a = blur_pass(src, w, h, r, true);
    a = blur_pass(&a, w, h, r, false);
    let mut b = blur_pass(&a, w, h, r * 0.66, true);
    b = blur_pass(&b, w, h, r * 0.66, false);
    let mut c = blur_pass(&b, w, h, r * 0.44, true);
    c = blur_pass(&c, w, h, r * 0.44, false);
    c
}

fn blur_pass(src: &[f32], w: usize, h: usize, radius: f32, horiz: bool) -> Vec<f32> {
    let n = w * h;
    let mut out = vec![0.0f32; n];
    let rad = radius.round().max(1.0) as isize;
    let norm = 1.0 / (rad * 2 + 1) as f32;
    if horiz {
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let mut acc = 0.0;
                for k in -rad..=rad {
                    let xx = (x as isize + k).clamp(0, w as isize - 1) as usize;
                    acc += src[row + xx];
                }
                out[row + x] = acc * norm;
            }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for k in -rad..=rad {
                    let yy = (y as isize + k).clamp(0, h as isize - 1) as usize;
                    acc += src[yy * w + x];
                }
                out[y * w + x] = acc * norm;
            }
        }
    }
    out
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
        for i in 0..img.data.len() {
            let d = base[i] - b[i];
            // 抑制极小的高频（噪声），只增强有结构的中频。
            let gate = smoothstep(0.002, 0.02, d.abs());
            let nl = base[i] + d * amt * gate;
            img.data[i] = scale_px(img.data[i], nl.max(0.0));
        }
    }

    if clarity != 0.0 {
        let base = luma_plane(img);
        let r = (short * 0.012).max(2.0);
        let b = blur(&base, w, h, r);
        let amt = clarity / 100.0;
        for i in 0..img.data.len() {
            let d = base[i] - b[i];
            // 中间调优先，避免死黑与死白被推爆。
            let m = smoothstep(0.0, 0.25, base[i]) * (1.0 - smoothstep(0.75, 1.4, base[i]));
            let nl = base[i] + d * amt * 0.9 * m;
            img.data[i] = scale_px(img.data[i], nl.max(0.0));
        }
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
        // 大气光：亮部的高分位近似。
        let mut sorted: Vec<f32> = base.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let a = sorted[(sorted.len() as f32 * 0.995) as usize % sorted.len()].max(0.35);
        let amt = dehaze / 100.0;
        for i in 0..img.data.len() {
            let p = img.data[i];
            if amt > 0.0 {
                let t = (1.0 - 0.85 * amt * dark[i].clamp(0.0, 1.0)).clamp(0.15, 1.0);
                let j = [
                    (p[0] - a) / t + a,
                    (p[1] - a) / t + a,
                    (p[2] - a) / t + a,
                ];
                img.data[i] = [j[0].max(0.0), j[1].max(0.0), j[2].max(0.0)];
            } else {
                // 负值 = 加雾：向大气光靠拢，同时抬黑位。
                let k = -amt;
                let lift = 0.12 * k;
                img.data[i] = [
                    p[0] + (a - p[0]) * 0.35 * k + lift,
                    p[1] + (a - p[1]) * 0.35 * k + lift,
                    p[2] + (a - p[2]) * 0.35 * k + lift,
                ];
            }
        }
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
    for i in 0..img.data.len() {
        let d = base[i] - b[i];
        let gate = if masking > 0.0 {
            smoothstep(gate_lo, gate_hi, d.abs())
        } else {
            1.0
        };
        let nl = base[i] + d * amt * d_gain * gate;
        img.data[i] = scale_px(img.data[i], nl.max(0.0));
    }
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
        for y in 0..h {
            for x in 0..w {
                let c = base[y * w + x];
                let mut acc = 0.0;
                let mut wsum = 0.0;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let xx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let yy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let v = base[yy * w + xx];
                        let d = v - c;
                        let wt = (-(d * d) * inv2s2).exp();
                        acc += v * wt;
                        wsum += wt;
                    }
                }
                out[y * w + x] = c + (acc / wsum.max(1e-6) - c) * strength;
            }
        }
        for i in 0..img.data.len() {
            img.data[i] = scale_px(img.data[i], out[i].max(0.0));
        }
    }

    if color_amt > 0.0 {
        let strength = (color_amt / 100.0).min(1.0);
        let mut cb = Vec::with_capacity(img.data.len());
        let mut cr = Vec::with_capacity(img.data.len());
        for p in &img.data {
            let y = luma(*p);
            cb.push(p[2] - y);
            cr.push(p[0] - y);
        }
        let r = 1.0 + (color_amt / 100.0) * 3.0;
        let cb = blur(&cb, w, h, r);
        let cr = blur(&cr, w, h, r);
        for i in 0..img.data.len() {
            let y = luma(img.data[i]);
            let old_cb = img.data[i][2] - y;
            let old_cr = img.data[i][0] - y;
            let ncb = old_cb + (cb[i] - old_cb) * strength;
            let ncr = old_cr + (cr[i] - old_cr) * strength;
            let g = img.data[i][1] - y;
            img.data[i] = [
                (y + ncr).max(0.0),
                (y + g).max(0.0),
                (y + ncb).max(0.0),
            ];
        }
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
    let (w, h) = (img.width, img.height);
    let amp = (amount / 100.0) * 0.10;
    let cell = (1.0 + (size / 100.0) * 3.0).max(1.0);
    let rough = (roughness / 100.0).clamp(0.0, 1.0);
    for y in 0..h {
        for x in 0..w {
            // +1e-4 抵消 GPU 除法与 CPU 的舍入差，保证整数边界处两端取同一单元。
            let cx = (x as f32 / cell + 1e-4) as i32;
            let cy = (y as f32 / cell + 1e-4) as i32;
            let n = hash2(cx, cy, 0x9e37);
            // roughness 高时混入更细的噪声，颗粒更粗糙。
            let fine = hash2(x as i32, y as i32, 0x51ed);
            let n = n * (1.0 - rough * 0.6) + fine * rough * 0.6;
            let p = &mut img.data[y * w + x];
            for c in 0..3 {
                let e = linear_to_srgb(p[c]);
                // 中间调颗粒最明显。
                let m = 1.0 - (e - 0.5).abs() * 1.2;
                p[c] = srgb_to_linear((e + n * amp * m.clamp(0.0, 1.0)).clamp(0.0, 1.0));
            }
        }
    }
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
    for y in 0..h {
        let v = (y as f32 + 0.5) / ah * 2.0 - 1.0;
        for x in 0..w {
            let u = (x as f32 + 0.5) / aw * 2.0 - 1.0;
            let d = ((u * u + v * v) * 0.5).sqrt(); // 0 中心 → 1 角
            let inner = (mid * 0.95).clamp(0.0, 0.95);
            let t = smoothstep(inner, inner + feather, d);
            let mut k = 1.0 + amt * t; // 负 amt 压暗
            if amt < 0.0 {
                let l = luma(img.data[y * w + x]);
                let hi = smoothstep(0.55, 1.0, l) * protect;
                k = 1.0 + amt * t * (1.0 - hi);
            }
            let p = &mut img.data[y * w + x];
            p[0] = (p[0] * k).max(0.0);
            p[1] = (p[1] * k).max(0.0);
            p[2] = (p[2] * k).max(0.0);
        }
    }
}
