//! 生成 Ycolor 图标：圆角渐变底 + 白色 Y。
//!
//! 输出 `assets/ycolor.png`（256，窗口图标）和 `assets/ycolor.ico`（多尺寸）。
//! 运行：`cargo run --release -p ycolor-app --example make_icon`

use image::{ImageEncoder, Rgba, RgbaImage};
use std::path::PathBuf;

const SIZES: [u32; 6] = [256, 128, 64, 48, 32, 16];

fn lerp(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// 对角三段渐变：玫红 → 琥珀 → 青。
fn gradient(t: f32) -> [f32; 3] {
    let stops = [
        ([255.0, 90.0, 122.0], 0.0f32),
        ([255.0, 194.0, 77.0], 0.52),
        ([78.0, 208.0, 255.0], 1.0),
    ];
    if t <= stops[1].1 {
        let k = (t - stops[0].1) / (stops[1].1 - stops[0].1);
        lerp(stops[0].0, stops[1].0, k)
    } else {
        let k = (t - stops[1].1) / (stops[2].1 - stops[1].1);
        lerp(stops[1].0, stops[2].0, k)
    }
}

/// 圆角矩形的有符号距离（中心 cx,cy，半宽 hw，半高 hh，圆角 r）。
fn sd_round_rect(x: f32, y: f32, cx: f32, cy: f32, hw: f32, hh: f32, r: f32) -> f32 {
    let qx = (x - cx).abs() - (hw - r);
    let qy = (y - cy).abs() - (hh - r);
    let ax = qx.max(0.0);
    let ay = qy.max(0.0);
    (ax * ax + ay * ay).sqrt() + qx.max(qy).min(0.0) - r
}

/// 点到线段的有符号距离。
fn sd_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let len2 = (vx * vx + vy * vy).max(1e-6);
    let t = ((wx * vx + wy * vy) / len2).clamp(0.0, 1.0);
    let dx = wx - vx * t;
    let dy = wy - vy * t;
    (dx * dx + dy * dy).sqrt()
}

fn render(size: u32) -> RgbaImage {
    let s = size as f32;
    RgbaImage::from_fn(size, size, |x, y| {
        let px = x as f32 + 0.5;
        let py = y as f32 + 0.5;

        // 圆角底：边缘按距离做一像素抗锯齿。
        let pad = (s * 0.03).max(0.5);
        let r = (s * 0.22).max(1.0);
        let d = sd_round_rect(px, py, s * 0.5, s * 0.5, s * 0.5 - pad, s * 0.5 - pad, r);
        let bg_a = (0.5 - d).clamp(0.0, 1.0);
        if bg_a <= 0.0 {
            return Rgba([0, 0, 0, 0]);
        }
        let t = ((px + py) / (2.0 * s)).clamp(0.0, 1.0);
        let c = gradient(t);

        // 白色 Y：三条线段，圆头笔画。
        let lw = (s * 0.075).max(0.6);
        let d1 = sd_segment(px, py, 0.30 * s, 0.22 * s, 0.50 * s, 0.52 * s) - lw;
        let d2 = sd_segment(px, py, 0.70 * s, 0.22 * s, 0.50 * s, 0.52 * s) - lw;
        let d3 = sd_segment(px, py, 0.50 * s, 0.52 * s, 0.50 * s, 0.80 * s) - lw;
        let glyph_a = (0.5 - d1.min(d2).min(d3)).clamp(0.0, 1.0);

        let rgb = [
            c[0] * (1.0 - glyph_a) + 255.0 * glyph_a,
            c[1] * (1.0 - glyph_a) + 255.0 * glyph_a,
            c[2] * (1.0 - glyph_a) + 255.0 * glyph_a,
        ];
        Rgba([
            rgb[0].clamp(0.0, 255.0) as u8,
            rgb[1].clamp(0.0, 255.0) as u8,
            rgb[2].clamp(0.0, 255.0) as u8,
            (bg_a * 255.0) as u8,
        ])
    })
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let assets = root.join("assets");
    std::fs::create_dir_all(&assets).unwrap();

    let mut pngs: Vec<(u32, Vec<u8>)> = Vec::new();
    for size in SIZES {
        let img = render(size);
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(
                img.as_raw(),
                size,
                size,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
        pngs.push((size, png));
    }

    // 窗口图标：256 的 PNG。
    std::fs::write(assets.join("ycolor.png"), &pngs[0].1).unwrap();

    // ICO：每个尺寸存一份 PNG（Vista 以上支持）。
    let mut ico: Vec<u8> = Vec::new();
    ico.extend_from_slice(&0u16.to_le_bytes());
    ico.extend_from_slice(&1u16.to_le_bytes());
    ico.extend_from_slice(&(pngs.len() as u16).to_le_bytes());
    let mut offset = 6 + 16 * pngs.len();
    for (size, png) in &pngs {
        let dim = if *size >= 256 { 0u8 } else { *size as u8 };
        ico.push(dim);
        ico.push(dim);
        ico.push(0);
        ico.push(0);
        ico.extend_from_slice(&1u16.to_le_bytes());
        ico.extend_from_slice(&32u16.to_le_bytes());
        ico.extend_from_slice(&(png.len() as u32).to_le_bytes());
        ico.extend_from_slice(&(offset as u32).to_le_bytes());
        offset += png.len();
    }
    for (_, png) in &pngs {
        ico.extend_from_slice(png);
    }
    std::fs::write(assets.join("ycolor.ico"), &ico).unwrap();
    println!("已生成 {}", assets.display());
}
