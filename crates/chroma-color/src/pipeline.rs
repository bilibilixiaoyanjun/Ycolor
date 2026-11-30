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

/// 渲染质量。
///
/// 播放中允许跳过降噪这类「动起来几乎看不出来、但每帧很贵」的细节；
/// 暂停取帧和导出始终走 [`Quality::Full`]，保证成片与最终画面一致。
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    Full,
    Preview,
}

/// 就地应用调色参数；`time` 为项目时间轴上的秒数（`None` 表示图片）。
///
/// 时间节点蒙版只在自己区间内参与渲染，其余与 [`apply`] 完全一致。
pub fn apply_at(img: &mut Image, p: &GradeParams, time: Option<f64>) {
    apply_at_quality(img, p, time, Quality::Full);
}

/// 带质量档位的 [`apply_at`]。
pub fn apply_at_quality(
    img: &mut Image,
    p: &GradeParams,
    time: Option<f64>,
    quality: Quality,
) {
    let b = &p.basic;

    // 1) 线性光：白平衡 + 曝光
    let g = wb_gains(b.temp, b.tint);
    let ev = b.exposure;
    if g != [1.0, 1.0, 1.0] || ev != 0.0 {
        let eg = 2.0f32.powf(ev);
        let w = img.width;
        par_rows(&mut img.data, w, |_, row| {
            for px in row.iter_mut() {
                *px = [
                    px[0] * g[0] * eg,
                    px[1] * g[1] * eg,
                    px[2] * g[2] * eg,
                ];
            }
        });
    }

    // 2) 编码空间：对比度 + 高光/阴影/白色/黑色
    if b.contrast != 0.0 || b.highlights != 0.0 || b.shadows != 0.0 || b.whites != 0.0
        || b.blacks != 0.0
    {
        let w = img.width;
        par_rows(&mut img.data, w, |_, row| {
            for px in row.iter_mut() {
                let e = ops::tonal(ops::contrast(encode(*px), b.contrast), b);
                *px = decode(e);
            }
        });
    }

    // 3) 线性光：纹理 / 清晰度 / 去朦胧
    if b.texture != 0.0 || b.clarity != 0.0 || b.dehaze != 0.0 {
        spatial::enhance(img, b.texture, b.clarity, b.dehaze);
    }

    // 4) 编码空间：鲜艳度/饱和度 → 曲线 → HSL → 颜色分级
    //
    // 合并成一趟：以前拆成两趟，每趟都要整帧 encode/decode 往返一次，
    // 4K 下白白多花一次全画面读写；GPU 端本来就是同一趟完成。
    let curves = CurveSet::build(&p.curve);
    let hsl = ops::HslTable::new(&p.hsl);
    let grading = ops::GradingTable::new(&p.grading);
    if b.vibrance != 0.0
        || b.saturation != 0.0
        || !curves.is_identity()
        || !p.hsl.is_identity()
        || !p.grading.is_identity()
    {
        let w = img.width;
        par_rows(&mut img.data, w, |_, row| {
            for px in row.iter_mut() {
                let mut e = encode(*px);
                e = ops::saturation(ops::vibrance(e, b.vibrance), b.saturation);
                if !curves.is_identity() {
                    e = [
                        curves.eval(e[0], 0),
                        curves.eval(e[1], 1),
                        curves.eval(e[2], 2),
                    ];
                }
                e = hsl.adjust(e);
                e = grading.apply(e);
                *px = decode(e);
            }
        });
    }

    // 6) 细节：降噪 → 锐化
    //
    // 降噪要做两次 6 趟模糊，是整条 CPU 管线最贵的环节之一；
    // 播放预览跳过它，暂停/导出仍完整应用，肉眼在运动画面里几乎看不出差别。
    let d = &p.detail;
    if quality == Quality::Full
        && (d.noise_luminance > 0.0 || d.noise_color > 0.0)
    {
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

thread_local! {
    /// 当前线程是否禁用内层并行（见 [`set_thread_serial`]）。
    static SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// 关闭当前线程的内层并行。
///
/// 导出时每个工作线程各处理一整帧，线程之间已经并行了；
/// 帧内再提交 rayon 任务会和其它帧互相抢核（实测 84 个线程抢 12 个核，
/// 并行效率只有 3.5 倍），所以导出线程应把内层改成串行。
pub fn set_thread_serial(serial: bool) {
    SERIAL.with(|s| s.set(serial));
}

fn thread_is_serial() -> bool {
    SERIAL.with(|s| s.get())
}

/// 按行切分像素并行执行。
///
/// 用 rayon 的全局线程池：一次调色有几十个 pass，若每个 pass 都新建线程，
/// 小分辨率下线程创建开销会反超计算（实测 360p 一帧 30+ 个 pass 要多花 30ms）。
pub(crate) fn par_rows<T: Send>(
    data: &mut [T],
    width: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    if width == 0 || data.is_empty() {
        return;
    }
    use rayon::prelude::*;
    // 一次调色有几十个 pass。像素太少时，每个 pass 的并行调度开销会超过计算，
    // 小图直接串行反而更快（360p 一帧能差出十几毫秒）。
    let threads = rayon::current_num_threads().max(1);
    if thread_is_serial() || data.len() < 4_000 * threads {
        for (y, row) in data.chunks_mut(width).enumerate() {
            f(y, row);
        }
        return;
    }
    data.par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| f(y, row));
}

/// 带源图副本的两路逐行并行（空间类局部修正：先算整帧副本，再按蒙版混合）。
fn par_rows_blend<T: Send, U: Sync>(
    dst: &mut [T],
    src: &[U],
    width: usize,
    f: impl Fn(usize, &[U], &mut [T]) + Sync,
) {
    if width == 0 || dst.is_empty() {
        return;
    }
    let rows = dst.len() / width;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows)
        .max(1);
    if threads <= 1 || rows < 16 {
        for (y, (d, s)) in dst
            .chunks_mut(width)
            .zip(src.chunks(width))
            .enumerate()
        {
            f(y, s, d);
        }
        return;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (block, (d, s)) in dst
            .chunks_mut(per * width)
            .zip(src.chunks(per * width))
            .enumerate()
        {
            let base = block * per;
            let f = &f;
            scope.spawn(move || {
                for (i, (d, s)) in d.chunks_mut(width).zip(s.chunks(width)).enumerate() {
                    f(base + i, s, d);
                }
            });
        }
    });
}

fn apply_locals(img: &mut Image, p: &GradeParams, time: Option<f64>) {
    let aspect = img.width as f32 / img.height.max(1) as f32;
    let (w, h) = (img.width, img.height);
    for adj in &p.local {
        if adj.correction.is_identity() || !adj.active_at(time) {
            continue;
        }
        let c = &adj.correction;
        // 预计算蒙版常量（径向的旋转三角函数等），逐像素只做算术。
        let sampler = adj.mask.sampler(aspect);
        let spatial = c.texture != 0.0
            || c.clarity != 0.0
            || c.dehaze != 0.0
            || c.sharpness > 0.0;

        if !spatial {
            // 没有空间项时不需要整帧副本：直接在原图上算修正值并按蒙版权重混合，
            // 每帧省掉一次整帧克隆和一遍全帧扫描（720p 约 20–30ms）。
            let g = ops::correction_wb_gains(c);
            par_rows(&mut img.data, w, |y, row| {
                let v = (y as f32 + 0.5) / h as f32;
                for (x, px) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) / w as f32;
                    let a = sampler.alpha(u, v);
                    if a <= 1e-4 {
                        continue;
                    }
                    let mut lin = *px;
                    if g != [1.0, 1.0, 1.0] {
                        lin = [lin[0] * g[0], lin[1] * g[1], lin[2] * g[2]];
                    }
                    let dst = decode(ops::apply_correction(encode(lin), c));
                    *px = [
                        px[0] + (dst[0] - px[0]) * a,
                        px[1] + (dst[1] - px[1]) * a,
                        px[2] + (dst[2] - px[2]) * a,
                    ];
                }
            });
            continue;
        }

        let mut tmp = img.clone();
        apply_correction_pass(&mut tmp, c);
        par_rows_blend(&mut img.data, &tmp.data, w, |y, src, dst| {
            let v = (y as f32 + 0.5) / h as f32;
            for (x, (s, d)) in src.iter().zip(dst.iter_mut()).enumerate() {
                let u = (x as f32 + 0.5) / w as f32;
                let a = sampler.alpha(u, v);
                if a <= 1e-4 {
                    continue;
                }
                *d = [
                    d[0] + (s[0] - d[0]) * a,
                    d[1] + (s[1] - d[1]) * a,
                    d[2] + (s[2] - d[2]) * a,
                ];
            }
        });
    }
}

fn apply_correction_pass(img: &mut Image, c: &Correction) {
    let w = img.width;
    let g = ops::correction_wb_gains(c);
    if g != [1.0, 1.0, 1.0] {
        par_rows(&mut img.data, w, |_, row| {
            for px in row.iter_mut() {
                *px = [px[0] * g[0], px[1] * g[1], px[2] * g[2]];
            }
        });
    }
    if c.texture != 0.0 || c.clarity != 0.0 || c.dehaze != 0.0 {
        spatial::enhance(img, c.texture, c.clarity, c.dehaze);
    }
    if c.exposure != 0.0 || c.contrast != 0.0 || c.highlights != 0.0 || c.shadows != 0.0
        || c.whites != 0.0 || c.blacks != 0.0 || c.saturation != 0.0
    {
        par_rows(&mut img.data, w, |_, row| {
            for px in row.iter_mut() {
                let e = ops::apply_correction(encode(*px), c);
                *px = decode(e);
            }
        });
    }
    if c.sharpness > 0.0 {
        spatial::sharpen(img, c.sharpness, 1.0, 25.0, 0.0);
    }
}
