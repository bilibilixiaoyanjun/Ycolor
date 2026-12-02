//! 浮点线性光图像缓冲。

use crate::color::{linear_to_rec709, linear_to_srgb, rec709_to_linear, srgb_to_linear};

// ---- 传递函数查表 ----
//
// 逐像素 powf 很贵（540p 一帧要 100ms+），而输入只有 256 种取值、
// 输出只保留 8bit，用查表能把预览和导出的热点降到几毫秒。

use std::sync::OnceLock;

fn srgb8_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0; 256];
        for (i, v) in t.iter_mut().enumerate() {
            *v = srgb_to_linear(i as f32 / 255.0);
        }
        t
    })
}

fn rec709_8_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0; 256];
        for (i, v) in t.iter_mut().enumerate() {
            *v = rec709_to_linear(i as f32 / 255.0);
        }
        t
    })
}

/// 线性光 → 显示值的表项数；配合线性插值误差 < 0.1/255。
const ENCODE_LUT_STEPS: usize = 4096;

fn srgb_encode_lut() -> &'static [f32; ENCODE_LUT_STEPS + 1] {
    static LUT: OnceLock<[f32; ENCODE_LUT_STEPS + 1]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0; ENCODE_LUT_STEPS + 1];
        for (i, v) in t.iter_mut().enumerate() {
            *v = linear_to_srgb(i as f32 / ENCODE_LUT_STEPS as f32);
        }
        t
    })
}

fn rec709_encode_lut() -> &'static [f32; ENCODE_LUT_STEPS + 1] {
    static LUT: OnceLock<[f32; ENCODE_LUT_STEPS + 1]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0; ENCODE_LUT_STEPS + 1];
        for (i, v) in t.iter_mut().enumerate() {
            *v = linear_to_rec709(i as f32 / ENCODE_LUT_STEPS as f32);
        }
        t
    })
}

#[inline]
fn encode8(lut: &[f32], c: f32) -> f32 {
    let x = (c * ENCODE_LUT_STEPS as f32).clamp(0.0, ENCODE_LUT_STEPS as f32);
    let i = x as usize;
    let f = x - i as f32;
    let a = lut[i];
    let b = lut[(i + 1).min(ENCODE_LUT_STEPS)];
    a + (b - a) * f
}

#[derive(Clone)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    /// 线性光 RGB，长度 = width * height。
    pub data: Vec<[f32; 3]>,
}

/// 输入素材的传递函数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    Srgb,
    Rec709,
}

impl Image {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![[0.0; 3]; width * height],
        }
    }

    pub fn filled(width: usize, height: usize, rgb: [f32; 3]) -> Self {
        Self {
            width,
            height,
            data: vec![rgb; width * height],
        }
    }

    /// 从 8bit 交错 RGB 解码为线性光。
    pub fn from_rgb8(bytes: &[u8], width: usize, height: usize, tf: Transfer) -> Self {
        let n = width * height;
        assert!(bytes.len() >= n * 3, "pixel buffer too small");
        let mut img = Image::new(width, height);
        // 输入只有 256 种取值，查表比逐像素 powf 快几十倍（播放/导出的热点）。
        let lut = match tf {
            Transfer::Srgb => srgb8_lut(),
            Transfer::Rec709 => rec709_8_lut(),
        };
        for i in 0..n {
            let b = i * 3;
            img.data[i] = [
                lut[bytes[b] as usize],
                lut[bytes[b + 1] as usize],
                lut[bytes[b + 2] as usize],
            ];
        }
        img
    }

    /// 编码回 8bit 交错 RGB（按行并行：4K 一帧串行要 100ms 左右）。
    pub fn to_rgb8(&self, out: &mut Vec<u8>, tf: Transfer) {
        let w = self.width.max(1);
        let n = self.data.len();
        out.clear();
        out.resize(n * 3, 0);
        let lut = match tf {
            Transfer::Srgb => srgb_encode_lut(),
            Transfer::Rec709 => rec709_encode_lut(),
        };
        crate::pipeline::par_rows(out, w * 3, |y, row| {
            let src = &self.data[y * w..(y + 1) * w];
            for (i, px) in src.iter().enumerate() {
                let o = i * 3;
                row[o] = (encode8(lut, px[0]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                row[o + 1] = (encode8(lut, px[1]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                row[o + 2] = (encode8(lut, px[2]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        });
    }

    /// 编码回 16bit 交错 RGB（无损导出用，避免 8bit 量化损失）。
    pub fn to_rgb16(&self, out: &mut Vec<u16>, tf: Transfer) {
        out.clear();
        out.reserve(self.data.len() * 3);
        let encode = match tf {
            Transfer::Srgb => linear_to_srgb,
            Transfer::Rec709 => linear_to_rec709,
        };
        for px in &self.data {
            for c in px {
                let v = (encode(*c) * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
                out.push(v);
            }
        }
    }

    #[inline]
    pub fn px(&self, x: usize, y: usize) -> [f32; 3] {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set_px(&mut self, x: usize, y: usize, rgb: [f32; 3]) {
        let i = y * self.width + x;
        self.data[i] = rgb;
    }
}
