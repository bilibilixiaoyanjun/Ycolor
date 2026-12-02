//! 画幅几何：裁切 + 输出比例。
//!
//! 几何在调色之前应用（裁切 → 比例留黑边 → 调色），这样预览、图片导出和
//! 视频导出三条路径的像素顺序完全一致，不会出现「预览没黑边、导出有黑边」。
//!
//! 比例采用「包含」语义：画面内容完整保留，多出来的方向补黑边，
//! 因此输出尺寸会跟随比例变化（导出时直接作为编码分辨率）。

use serde::{Deserialize, Serialize};

use crate::image::Image;

/// 归一化裁切：从各边裁掉的比例（0–0.45）。
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Crop {
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
}

impl Crop {
    /// 单边最多裁掉 45%，保证中心至少留下一点画面。
    pub const MAX: f32 = 0.45;

    pub fn is_identity(&self) -> bool {
        self.left.abs() < 1e-4
            && self.right.abs() < 1e-4
            && self.top.abs() < 1e-4
            && self.bottom.abs() < 1e-4
    }

    /// 限制到合法范围，且左右 / 上下加起来不超过 90%。
    pub fn clamped(&self) -> Self {
        let mut c = Self {
            left: self.left.clamp(0.0, Self::MAX),
            right: self.right.clamp(0.0, Self::MAX),
            top: self.top.clamp(0.0, Self::MAX),
            bottom: self.bottom.clamp(0.0, Self::MAX),
        };
        let keep = |a: f32, b: f32| {
            if a + b > 2.0 * Self::MAX {
                let k = 2.0 * Self::MAX / (a + b);
                (a * k, b * k)
            } else {
                (a, b)
            }
        };
        let (l, r) = keep(c.left, c.right);
        let (t, b) = keep(c.top, c.bottom);
        c.left = l;
        c.right = r;
        c.top = t;
        c.bottom = b;
        c
    }

    /// 裁切后的像素矩形 (x, y, 宽, 高)，宽高取偶数且至少 2px。
    pub fn pixels(&self, w: usize, h: usize) -> (usize, usize, usize, usize) {
        let c = self.clamped();
        let x = (c.left * w as f32).round() as usize;
        let y = (c.top * h as f32).round() as usize;
        let xr = (c.right * w as f32).round() as usize;
        let yb = (c.bottom * h as f32).round() as usize;
        let cw = w.saturating_sub(x).saturating_sub(xr).max(2) & !1;
        let ch = h.saturating_sub(y).saturating_sub(yb).max(2) & !1;
        let x = x.min(w.saturating_sub(cw));
        let y = y.min(h.saturating_sub(ch));
        (x, y, cw, ch)
    }
}

/// 输出比例选项（下标与 [`ASPECT_PRESETS`] 对齐，最后一项是自定义）。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Aspect {
    pub preset: usize,
    pub custom_w: f32,
    pub custom_h: f32,
}

impl Default for Aspect {
    fn default() -> Self {
        Self {
            preset: 0,
            custom_w: 16.0,
            custom_h: 9.0,
        }
    }
}

impl Aspect {
    fn ratio(&self) -> Option<f32> {
        match self.preset {
            0 => None,
            1 => Some(16.0 / 9.0),
            2 => Some(9.0 / 16.0),
            3 => Some(1.0),
            4 => Some(4.0 / 5.0),
            5 => Some(2.35),
            6 if self.custom_w > 0.01 && self.custom_h > 0.01 => {
                Some(self.custom_w / self.custom_h)
            }
            _ => None,
        }
    }

    pub fn label(&self) -> String {
        match self.preset {
            1 => "16:9".to_string(),
            2 => "9:16".to_string(),
            3 => "1:1".to_string(),
            4 => "4:5".to_string(),
            5 => "2.35:1".to_string(),
            6 => format!("{:.2}:{:.2}", self.custom_w, self.custom_h),
            _ => "原始".to_string(),
        }
    }
}

/// 比例预设：名称 + 对应 [`Aspect::preset`] 下标（0 为原始画面）。
pub const ASPECT_PRESETS: [&str; 7] = ["原始", "16:9", "9:16", "1:1", "4:5", "2.35:1", "自定义"];

/// 画幅设置：裁切 + 比例。
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Geometry {
    pub crop: Crop,
    pub aspect: Aspect,
}

impl Geometry {
    pub fn is_identity(&self) -> bool {
        self.crop.is_identity() && self.aspect.preset == 0
    }

    /// 输出画布尺寸（偶数）：先按裁切比例取内容，再按比例留黑边。
    pub fn canvas_size(&self, src_w: usize, src_h: usize) -> (usize, usize) {
        let (_, _, cw, ch) = self.crop.pixels(src_w, src_h);
        let (mut w, mut h) = (cw, ch);
        if let Some(r) = self.aspect.ratio() {
            if cw as f32 / ch as f32 >= r {
                h = (cw as f32 / r).round() as usize;
            } else {
                w = (ch as f32 * r).round() as usize;
            }
        }
        ((w.max(2) & !1), (h.max(2) & !1))
    }
}

/// 应用几何：裁切 + 比例黑边，返回新图（尺寸可能变化）。
pub fn render(src: &Image, g: &Geometry) -> Image {
    if g.is_identity() {
        return src.clone();
    }
    let (x, y, cw, ch) = g.crop.pixels(src.width, src.height);
    let (w, h) = g.canvas_size(src.width, src.height);
    if x == 0 && y == 0 && cw == src.width && ch == src.height && w == cw && h == ch {
        return src.clone();
    }

    let mut out = Image::new(w, h); // 默认全黑，即留边
    let ox = (w - cw) / 2;
    let oy = (h - ch) / 2;
    for row in 0..ch {
        let dst = (oy + row) * w + ox;
        let srow = (y + row) * src.width + x;
        out.data[dst..dst + cw].copy_from_slice(&src.data[srow..srow + cw]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(w: usize, h: usize) -> Image {
        let mut img = Image::new(w, h);
        for (i, px) in img.data.iter_mut().enumerate() {
            *px = [i as f32 / (w * h) as f32, 0.5, 0.25];
        }
        img
    }

    #[test]
    fn identity_keeps_size() {
        let g = Geometry::default();
        assert_eq!(g.canvas_size(1920, 1080), (1920, 1080));
        let img = fill(64, 32);
        assert_eq!(render(&img, &g).width, 64);
    }

    #[test]
    fn crop_removes_edges() {
        let g = Geometry {
            crop: Crop {
                left: 0.1,
                right: 0.1,
                top: 0.1,
                bottom: 0.1,
            },
            aspect: Aspect::default(),
        };
        let (x, y, cw, ch) = g.crop.pixels(200, 100);
        assert_eq!((x, y), (20, 10));
        assert_eq!((cw, ch), (160, 80));
        assert_eq!(g.canvas_size(200, 100), (160, 80));
    }

    #[test]
    fn aspect_adds_letterbox() {
        // 16:9 素材转 1:1：高度补到与宽度一致。
        let g = Geometry {
            crop: Crop::default(),
            aspect: Aspect {
                preset: 3,
                ..Default::default()
            },
        };
        assert_eq!(g.canvas_size(160, 90), (160, 160));
        let img = render(&fill(160, 90), &g);
        assert_eq!((img.width, img.height), (160, 160));
        // 顶部黑边
        assert_eq!(img.data[0], [0.0, 0.0, 0.0]);
        // 中间保留原画面
        assert!(img.data[80 * 160 + 80][1] > 0.4);
    }

    #[test]
    fn odd_sizes_round_even() {
        let g = Geometry::default();
        let (w, h) = g.canvas_size(101, 51);
        assert_eq!((w, h), (100, 50));
    }
}
