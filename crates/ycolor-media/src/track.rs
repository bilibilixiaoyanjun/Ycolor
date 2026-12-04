//! 蒙版跟踪：在低分辨率帧序列上做灰度模板匹配，输出归一化位移路径。
//!
//! 跟踪只在后台线程跑一次，结果存进蒙版；渲染时按帧线性插值平移蒙版，
//! 因此预览、导出和 Android 都复用同一份路径数据，不依赖实时跟踪。

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use ycolor_color::params::TrackPoint;

use crate::{preview_size, StreamDecoder};

/// 一次跟踪的参数。时间单位为片段内秒数，位置为归一化画面坐标。
#[derive(Clone, Debug)]
pub struct TrackOptions {
    /// 跟踪起点（片段内秒数），通常取当前播放头。
    pub start_local: f64,
    /// 蒙版中心，归一化坐标。
    pub point: (f32, f32),
    /// 采样帧率：越高越平滑，但分析更慢。
    pub fps: f64,
}

/// 跟踪模板边长（像素）与搜索半径（像素），按 640 长边的分析分辨率计算。
const TEMPLATE_PX: i32 = 48;
const SEARCH_PX: i32 = 36;
/// 模板匹配的平均绝对误差上限（0–255），超过就认为跟丢了，保持上一位置。
const MAX_MEAN_ERROR: f32 = 48.0;
/// 分析分辨率的长边。
const TRACK_LONG_EDGE: u32 = 640;

/// 在 `in_s..out_s`（素材时间）区间上跟踪一个点。
///
/// 返回按时间排序的位移采样，第一个点固定在起点、位移为 0。
pub fn track_point(
    path: &Path,
    source: (u32, u32),
    in_s: f64,
    out_s: f64,
    speed: f64,
    opts: &TrackOptions,
    cancel: &AtomicBool,
    mut progress: impl FnMut(f32),
) -> Result<Vec<TrackPoint>, String> {
    let speed = speed.clamp(0.05, 8.0);
    let dur = (out_s - in_s).max(0.0) / speed;
    if dur <= 0.05 {
        return Err("片段剩余长度太短，无法跟踪".to_string());
    }
    let (w, h) = preview_size(source.0.max(2), source.1.max(2), TRACK_LONG_EDGE);
    let (wu, hu) = (w as usize, h as usize);
    let fps = opts.fps.clamp(4.0, 30.0);
    let expected = ((dur * fps).ceil() as usize).max(1);

    let mut decoder = StreamDecoder::open(path, in_s, out_s, (w, h), source, fps, speed)?;

    let cx0 = (opts.point.0.clamp(0.0, 1.0) * wu as f32).round() as i32;
    let cy0 = (opts.point.1.clamp(0.0, 1.0) * hu as f32).round() as i32;
    let half = TEMPLATE_PX / 2;

    let mut template: Option<Template> = None;
    let mut prev = (cx0, cy0);
    let mut points: Vec<TrackPoint> = Vec::new();
    let mut idx = 0usize;

    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("跟踪已取消".to_string());
        }
        let frame = match decoder.read_frame() {
            Ok(Some(frame)) => frame,
            Ok(None) => break,
            Err(e) => return Err(e),
        };
        let luma = to_luma(&frame, wu * hu);

        if idx == 0 {
            let t = build_template(&luma, wu, hu, cx0, cy0, half)
                .ok_or_else(|| "起点附近画面不足，换个位置再试".to_string())?;
            template = Some(t);
            points.push(TrackPoint {
                t: opts.start_local,
                dx: 0.0,
                dy: 0.0,
            });
        } else if let Some(tpl) = template.as_ref() {
            if let Some((nx, ny, score)) = best_offset(&luma, wu, hu, prev, half, tpl) {
                if score <= MAX_MEAN_ERROR {
                    prev = (nx, ny);
                }
            }
            points.push(TrackPoint {
                t: opts.start_local + idx as f64 / fps,
                dx: (prev.0 - cx0) as f32 / wu as f32,
                dy: (prev.1 - cy0) as f32 / hu as f32,
            });
        }
        idx += 1;
        progress((idx as f32 / expected as f32).min(0.99));
    }

    if points.len() < 2 {
        return Err("没有解出可用的跟踪帧".to_string());
    }
    progress(1.0);
    Ok(points)
}

/// 模板：相对中心采样的灰度点（步长 2，兼顾速度与稳定）。
struct Template {
    samples: Vec<(i32, i32, u8)>,
}

fn to_luma(rgb: &[u8], pixels: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels);
    for px in rgb.chunks_exact(3).take(pixels) {
        let l = 0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32;
        out.push(l.round().clamp(0.0, 255.0) as u8);
    }
    while out.len() < pixels {
        out.push(0);
    }
    out
}

fn build_template(
    luma: &[u8],
    w: usize,
    h: usize,
    cx: i32,
    cy: i32,
    half: i32,
) -> Option<Template> {
    let mut samples = Vec::new();
    let mut dy = -half;
    while dy <= half {
        let mut dx = -half;
        while dx <= half {
            let x = cx + dx;
            let y = cy + dy;
            if x >= 0 && y >= 0 && x < w as i32 && y < h as i32 {
                samples.push((dx, dy, luma[y as usize * w + x as usize]));
            }
            dx += 2;
        }
        dy += 2;
    }
    // 画面太小或点太靠边时样本太少，直接拒绝，避免跟踪出一堆噪声。
    if samples.len() < 64 {
        return None;
    }
    Some(Template { samples })
}

/// 在上一位置附近搜索最佳匹配，返回（新中心 X，新中心 Y，平均误差）。
fn best_offset(
    luma: &[u8],
    w: usize,
    h: usize,
    prev: (i32, i32),
    half: i32,
    tpl: &Template,
) -> Option<(i32, i32, f32)> {
    let mut best: Option<(i32, i32, f32)> = None;
    let mut dy = -SEARCH_PX;
    while dy <= SEARCH_PX {
        let mut dx = -SEARCH_PX;
        while dx <= SEARCH_PX {
            let cx = prev.0 + dx;
            let cy = prev.1 + dy;
            if cx - half < 0
                || cy - half < 0
                || cx + half >= w as i32
                || cy + half >= h as i32
            {
                dx += 2;
                continue;
            }
            let mut sum = 0u32;
            let mut n = 0u32;
            for &(sx, sy, v) in &tpl.samples {
                let x = (cx + sx) as usize;
                let y = (cy + sy) as usize;
                sum += (luma[y * w + x] as i32 - v as i32).unsigned_abs();
                n += 1;
            }
            if n == 0 {
                dx += 2;
                continue;
            }
            let mean = sum as f32 / n as f32;
            if best.map_or(true, |(_, _, b)| mean < b) {
                best = Some((cx, cy, mean));
            }
            dx += 2;
        }
        dy += 2;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 构造一张带明显纹理的灰度图，验证模板匹配能找到平移后的位置。
    #[test]
    fn template_matching_finds_shift() {
        let (w, h) = (160usize, 120usize);
        let mut frame = vec![0u8; w * h];
        // 用非周期纹理：周期图案会在多个位置得到相同误差，无法验证位移。
        for y in 0..h {
            for x in 0..w {
                frame[y * w + x] = ((x * 37 + y * 71 + (x * y) % 13) % 251) as u8;
            }
        }
        let cx = 80i32;
        let cy = 60i32;
        let tpl = build_template(&frame, w, h, cx, cy, TEMPLATE_PX / 2).unwrap();

        // 同一张图整体右移 8 像素：匹配结果应回到原中心。
        let mut shifted = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let sx = (x as i32 - 8).rem_euclid(w as i32) as usize;
                shifted[y * w + x] = frame[y * w + sx];
            }
        }
        let (nx, ny, score) = best_offset(&shifted, w, h, (cx + 8, cy), TEMPLATE_PX / 2, &tpl).unwrap();
        assert!((nx - (cx + 8)).abs() <= 2, "应在上一位置附近，实际 {nx}");
        assert!((ny - cy).abs() <= 2, "纵向不应漂移，实际 {ny}");
        assert!(score < 40.0, "匹配误差过大：{score}");
    }
}
