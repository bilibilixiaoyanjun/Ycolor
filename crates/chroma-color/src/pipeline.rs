//! 管线编排：严格按 Lr 的处理顺序串联各模块。
//!
//! 线性光阶段：白平衡、曝光、空间增强、锐化/降噪、暗角。
//! 编码阶段：对比度、色调、鲜艳度/饱和度、曲线、HSL、颜色分级、颗粒。
//!
//! 两个阶段之间的往返是刻意的：亮度类操作必须在感知空间做才与 Lr 观感一致，
//! 而模糊、增强必须在亮度线性空间做才不会产生光晕。

use crate::color::{linear_to_srgb, srgb_to_linear, wb_gains};
use crate::curves::CurveSet;
use crate::image::Image;
use crate::ops;
use crate::params::{Correction, GradeParams};
use crate::spatial;

#[inline]
fn encode(p: [f32; 3]) -> [f32; 3] {
    [
        linear_to_srgb(p[0]),
        linear_to_srgb(p[1]),
        linear_to_srgb(p[2]),
    ]
}

#[inline]
fn decode(e: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear(e[0]),
        srgb_to_linear(e[1]),
        srgb_to_linear(e[2]),
    ]
}

/// 就地应用整套调色参数（图片：所有局部蒙版都生效）。
pub fn apply(img: &mut Image, p: &GradeParams) {
    apply_at(img, p, None);
}

/// 就地应用调色参数；`time` 为项目时间轴上的秒数（`None` 表示图片）。
///
/// 时间节点蒙版只在自己区间内参与渲染，其余与 [`apply`] 完全一致。
pub fn apply_at(img: &mut Image, p: &GradeParams, time: Option<f64>) {
    let b = &p.basic;

    // 1) 线性光：白平衡 + 曝光
    let g = wb_gains(b.temp, b.tint);
    let ev = b.exposure;
    if g != [1.0, 1.0, 1.0] || ev != 0.0 {
        let eg = 2.0f32.powf(ev);
        for px in img.data.iter_mut() {
            *px = [
                px[0] * g[0] * eg,
                px[1] * g[1] * eg,
                px[2] * g[2] * eg,
            ];
        }
    }

    // 2) 编码空间：对比度 + 高光/阴影/白色/黑色
    if b.contrast != 0.0 || b.highlights != 0.0 || b.shadows != 0.0 || b.whites != 0.0
        || b.blacks != 0.0
    {
        for px in img.data.iter_mut() {
            let e = ops::tonal(ops::contrast(encode(*px), b.contrast), b);
            *px = decode(e);
        }
    }

    // 3) 线性光：纹理 / 清晰度 / 去朦胧
    if b.texture != 0.0 || b.clarity != 0.0 || b.dehaze != 0.0 {
        spatial::enhance(img, b.texture, b.clarity, b.dehaze);
    }

    // 4) 编码空间：鲜艳度 / 饱和度
    if b.vibrance != 0.0 || b.saturation != 0.0 {
        for px in img.data.iter_mut() {
            let e = ops::saturation(ops::vibrance(encode(*px), b.vibrance), b.saturation);
            *px = decode(e);
        }
    }

    // 5) 编码空间：曲线 → HSL → 颜色分级
    let curves = CurveSet::build(&p.curve);
    if !curves.is_identity() || !p.hsl.is_identity() || !p.grading.is_identity() {
        for px in img.data.iter_mut() {
            let mut e = encode(*px);
            if !curves.is_identity() {
                e = [
                    curves.eval(e[0], 0),
                    curves.eval(e[1], 1),
                    curves.eval(e[2], 2),
                ];
            }
            if !p.hsl.is_identity() {
                e = ops::hsl_adjust(e, &p.hsl);
            }
            if !p.grading.is_identity() {
                e = ops::color_grading(e, &p.grading);
            }
            *px = decode(e);
        }
    }

    // 6) 细节：降噪 → 锐化
    let d = &p.detail;
    if d.noise_luminance > 0.0 || d.noise_color > 0.0 {
        spatial::denoise(img, d.noise_luminance, d.noise_color);
    }
    if d.sharpen_amount > 0.0 {
        spatial::sharpen(
            img,
            d.sharpen_amount,
            d.sharpen_radius.max(0.5),
            d.sharpen_detail,
            d.sharpen_masking,
        );
    }

    // 7) 效果：颗粒 → 暗角
    let fx = &p.effects;
    if fx.grain_amount > 0.0 {
        spatial::grain(img, fx.grain_amount, fx.grain_size, fx.grain_roughness);
    }
    spatial::vignette(img, fx);

    // 8) 局部调整（时间节点蒙版按当前时刻过滤）
    if !p.local.is_empty() {
        apply_locals(img, p, time);
    }
}

fn apply_locals(img: &mut Image, p: &GradeParams, time: Option<f64>) {
    let aspect = img.width as f32 / img.height.max(1) as f32;
    for adj in &p.local {
        if adj.correction.is_identity() || !adj.active_at(time) {
            continue;
        }
        let mut tmp = img.clone();
        apply_correction_pass(&mut tmp, &adj.correction);

        for y in 0..img.height {
            let v = (y as f32 + 0.5) / img.height as f32;
            for x in 0..img.width {
                let u = (x as f32 + 0.5) / img.width as f32;
                let a = adj.mask.alpha_at(u, v, aspect);
                if a <= 1e-4 {
                    continue;
                }
                let i = y * img.width + x;
                let src = img.data[i];
                let dst = tmp.data[i];
                img.data[i] = [
                    src[0] + (dst[0] - src[0]) * a,
                    src[1] + (dst[1] - src[1]) * a,
                    src[2] + (dst[2] - src[2]) * a,
                ];
            }
        }
    }
}

fn apply_correction_pass(img: &mut Image, c: &Correction) {
    let g = ops::correction_wb_gains(c);
    if g != [1.0, 1.0, 1.0] {
        for px in img.data.iter_mut() {
            *px = [px[0] * g[0], px[1] * g[1], px[2] * g[2]];
        }
    }
    if c.texture != 0.0 || c.clarity != 0.0 || c.dehaze != 0.0 {
        spatial::enhance(img, c.texture, c.clarity, c.dehaze);
    }
    if c.exposure != 0.0 || c.contrast != 0.0 || c.highlights != 0.0 || c.shadows != 0.0
        || c.whites != 0.0 || c.blacks != 0.0 || c.saturation != 0.0
    {
        for px in img.data.iter_mut() {
            let e = ops::apply_correction(encode(*px), c);
            *px = decode(e);
        }
    }
    if c.sharpness > 0.0 {
        spatial::sharpen(img, c.sharpness, 1.0, 25.0, 0.0);
    }
}
