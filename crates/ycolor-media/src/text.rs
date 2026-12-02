//! 文字 / 字幕烧录：把 `TextItem` 栅格化进导出帧。
//!
//! 预览用 egui 自己的字体绘制，导出没有界面上下文，这里用 `ab_glyph` 直接
//! 把字形画成覆盖度掩码再混进 RGB 缓冲；字号、位置、对齐与预览同一套参数
//! （都按画面短边归一化），所以两边看起来一致。

use std::collections::HashMap;
use std::path::PathBuf;

use ab_glyph::{Font, FontArc, PxScale, ScaleFont};

use crate::project::{TextItem, TEXT_FONTS};

/// 一组可复用的字形渲染器（字体只解析一次，逐帧复用）。
///
/// 支持多种字体：按 `TextItem::font` 取，取不到就用第一份可用字体。
/// 导出时这个渲染器会被多个工作线程同时借用，所以字体表只读、不做懒加载。
pub struct TextRenderer {
    fonts: HashMap<String, FontArc>,
    default: Option<FontArc>,
}

impl TextRenderer {
    pub fn new() -> Self {
        let mut fonts = HashMap::new();
        for (key, _, files) in TEXT_FONTS {
            if let Some(font) = load_font(files) {
                fonts.insert((*key).to_string(), font);
            }
        }
        let default = fonts.values().next().cloned().or_else(|| load_font(&["simhei.ttf"]));
        Self { fonts, default }
    }

    /// 字体是否可用；不可用时导出会跳过文字（界面上会提示）。
    pub fn available(&self) -> bool {
        self.default.is_some()
    }

    fn font_for(&self, item: &TextItem) -> Option<&FontArc> {
        self.fonts.get(&item.font).or(self.default.as_ref())
    }

    /// 把 `t` 时刻生效的文字烧进 8bit RGB 缓冲（每像素 3 字节）。
    pub fn draw_u8(&self, buf: &mut [u8], w: usize, h: usize, items: &[TextItem], t: f64) {
        if buf.len() < w * h * 3 {
            return;
        }
        self.draw_with(buf, w, h, items, t, |buf, i, r, g, b, a| {
            let o = i * 3;
            buf[o] = mix(buf[o], r, a);
            buf[o + 1] = mix(buf[o + 1], g, a);
            buf[o + 2] = mix(buf[o + 2], b, a);
        });
    }

    /// 把 `t` 时刻生效的文字烧进 16bit RGB 缓冲（每像素 3 个 u16，小端）。
    pub fn draw_u16(&self, buf: &mut [u8], w: usize, h: usize, items: &[TextItem], t: f64) {
        if buf.len() < w * h * 6 {
            return;
        }
        self.draw_with(buf, w, h, items, t, |buf, i, r, g, b, a| {
            let o = i * 6;
            for (k, v) in [r, g, b].into_iter().enumerate() {
                let cur = u16::from_le_bytes([buf[o + k * 2], buf[o + k * 2 + 1]]);
                let next = (cur as f32 + (v as f32 * 257.0 - cur as f32) * a).round();
                let bytes = (next.clamp(0.0, 65535.0) as u16).to_le_bytes();
                buf[o + k * 2] = bytes[0];
                buf[o + k * 2 + 1] = bytes[1];
            }
        });
    }

    /// 逐条文字栅格化并混色。
    fn draw_with<F>(
        &self,
        buf: &mut [u8],
        w: usize,
        h: usize,
        items: &[TextItem],
        t: f64,
        mut blend: F,
    ) where
        F: FnMut(&mut [u8], usize, u8, u8, u8, f32),
    {
        if self.default.is_none() {
            return;
        }
        let short = w.min(h) as f32;
        // 按字幕层排序：层号大的后画，覆盖下层。
        let mut order: Vec<&TextItem> = items.iter().filter(|i| i.active_at(t)).collect();
        order.sort_by_key(|i| i.track);
        for item in order {
            let Some(font) = self.font_for(item) else {
                continue;
            };
            let px = (item.size as f32 * short).clamp(6.0, short * 0.6);
            let scaled = font.as_scaled(PxScale::from(px));
            let lines: Vec<&str> = item.text.split('\n').collect();
            let line_h = px * 1.25;
            // 行宽：逐字累加 advance，不依赖系统的复杂排版。
            let mut widths = Vec::with_capacity(lines.len());
            for line in &lines {
                let mut adv = 0.0f32;
                let mut prev = None;
                for ch in line.chars() {
                    let gid = scaled.glyph_id(ch);
                    if let Some(p) = prev {
                        adv += scaled.kern(p, gid);
                    }
                    adv += scaled.h_advance(gid);
                    prev = Some(gid);
                }
                widths.push(adv);
            }
            let block_w = widths.iter().copied().fold(0.0f32, f32::max);
            let block_h = line_h * lines.len() as f32;
            let cx = (item.x as f32 * w as f32).clamp(0.0, w as f32);
            let cy = (item.y as f32 * h as f32).clamp(0.0, h as f32);
            let left = cx - block_w * 0.5;
            let top = cy - block_h * 0.5;

            // 背景条：整块底色，先铺在文字下面。长宽由横向/纵向内边距决定。
            if item.background > 0.001 {
                let pad_x = px * (item.bg_pad_x as f32).clamp(0.0, 2.0);
                let pad_y = px * (item.bg_pad_y as f32).clamp(0.0, 2.0);
                let x0 = (left - pad_x).floor().max(0.0) as usize;
                let y0 = (top - pad_y).floor().max(0.0) as usize;
                let x1 = ((left + block_w + pad_x).ceil() as isize).clamp(0, w as isize) as usize;
                let y1 = ((top + block_h + pad_y).ceil() as isize).clamp(0, h as isize) as usize;
                let bg = item.background_color;
                let a = (item.background as f32).clamp(0.0, 1.0) * (bg[3] as f32 / 255.0);
                for y in y0..y1 {
                    for x in x0..x1 {
                        blend(buf, y * w + x, bg[0], bg[1], bg[2], a);
                    }
                }
            }

            for (li, line) in lines.iter().enumerate() {
                let line_w = widths[li];
                let mut pen_x = match item.align {
                    0 => left,
                    2 => left + block_w - line_w,
                    _ => left + (block_w - line_w) * 0.5,
                };
                let baseline = top + line_h * li as f32 + px * 0.98;
                let mut prev = None;
                for ch in line.chars() {
                    let gid = scaled.glyph_id(ch);
                    if let Some(p) = prev {
                        pen_x += scaled.kern(p, gid);
                    }
                    prev = Some(gid);
                    let advance = scaled.h_advance(gid);
                    if ch != ' ' {
                        let glyph = gid.with_scale_and_position(
                            PxScale::from(px),
                            ab_glyph::point(pen_x, baseline),
                        );
                        if font.outline_glyph(glyph.clone()).is_some() {
                            // 描边：把同一份覆盖度向四周偏移着画一圈，再盖填充。
                            if item.outline > 0.001 {
                                let r = (item.outline as f32 * px).clamp(0.6, px * 0.25);
                                let steps = 12;
                                for k in 0..steps {
                                    let ang = k as f32 / steps as f32 * std::f32::consts::TAU;
                                    let dx = ang.cos() * r;
                                    let dy = ang.sin() * r;
                                    self.draw_glyph(
                                        font,
                                        &glyph,
                                        dx,
                                        dy,
                                        w,
                                        h,
                                        item.outline_color,
                                        item.outline_color[3] as f32 / 255.0,
                                        buf,
                                        &mut blend,
                                    );
                                }
                            }
                            self.draw_glyph(
                                font,
                                &glyph,
                                0.0,
                                0.0,
                                w,
                                h,
                                item.color,
                                item.color[3] as f32 / 255.0,
                                buf,
                                &mut blend,
                            );
                        }
                    }
                    pen_x += advance;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_glyph<F>(
        &self,
        font: &FontArc,
        glyph: &ab_glyph::Glyph,
        dx: f32,
        dy: f32,
        w: usize,
        h: usize,
        color: [u8; 4],
        alpha: f32,
        buf: &mut [u8],
        blend: &mut F,
    ) where
        F: FnMut(&mut [u8], usize, u8, u8, u8, f32),
    {
        let positioned = ab_glyph::Glyph {
            id: glyph.id,
            scale: glyph.scale,
            position: ab_glyph::point(glyph.position.x + dx, glyph.position.y + dy),
        };
        let Some(outlined) = font.outline_glyph(positioned) else {
            return;
        };
        let bounds = outlined.px_bounds();
        let x0 = bounds.min.x.floor() as isize;
        let y0 = bounds.min.y.floor() as isize;
        outlined.draw(|gx, gy, coverage| {
            let x = x0 + gx as isize;
            let y = y0 + gy as isize;
            if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
                return;
            }
            let a = coverage * alpha;
            if a <= 0.002 {
                return;
            }
            blend(buf, y as usize * w + x as usize, color[0], color[1], color[2], a);
        });
    }
}

/// 8bit 通道按覆盖度混色。
fn mix(dst: u8, src: u8, a: f32) -> u8 {
    let a = a.clamp(0.0, 1.0);
    (dst as f32 + (src as f32 - dst as f32) * a)
        .round()
        .clamp(0.0, 255.0) as u8
}

/// 按候选文件名逐个找字体：程序目录 `tools/` → 系统字体目录。
fn load_font(files: &[&str]) -> Option<FontArc> {
    for path in font_candidates(files) {
        if let Ok(bytes) = std::fs::read(&path) {
            if let Ok(font) = FontArc::try_from_vec(bytes) {
                return Some(font);
            }
        }
    }
    None
}

fn font_candidates(files: &[&str]) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.join("tools"));
            dirs.push(dir.to_path_buf());
        }
    }
    dirs.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("tools"),
    );
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
    dirs.push(PathBuf::from(&windir).join("Fonts"));
    for dir in dirs {
        for name in files {
            out.push(dir.join(name));
        }
    }
    out
}

/// 默认字体字节（预览端注册字体时也用这个列表）。
pub fn font_bytes() -> Option<Vec<u8>> {
    let first = TEXT_FONTS.first().map(|(_, _, files)| *files).unwrap_or(&["simhei.ttf"]);
    for path in font_candidates(first) {
        if let Ok(bytes) = std::fs::read(&path) {
            if FontArc::try_from_vec(bytes.clone()).is_ok() {
                return Some(bytes);
            }
        }
    }
    None
}

/// 按候选文件名读出字体字节（预览端注册 egui 字体用）。
///
/// 只返回 ab_glyph 能解析的文件：`.ttc` 字体集合通常不行，会按候选顺序跳过。
pub fn font_file_bytes(files: &[&str]) -> Option<Vec<u8>> {
    for path in font_candidates(files) {
        if let Ok(bytes) = std::fs::read(&path) {
            if FontArc::try_from_vec(bytes.clone()).is_ok() {
                return Some(bytes);
            }
        }
    }
    None
}
