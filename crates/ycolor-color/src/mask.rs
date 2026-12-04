//! 蒙版：局部调整的覆盖度来源。
//!
//! 所有坐标使用归一化的 [0,1] 图像空间，与分辨率解耦，
//! 因此同一份工程文件在 Windows 预览和 Android 预览上完全一致。

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Mask {
    /// 线性渐变：沿 p0→p1 方向从 0 渐增到 1。
    Linear {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        #[serde(default)]
        invert: bool,
    },
    /// 径向渐变（椭圆）。
    Radial {
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        #[serde(default)]
        angle_deg: f32,
        /// 0–1，边缘羽化占半径的比例。
        #[serde(default = "default_feather")]
        feather: f32,
        #[serde(default)]
        invert: bool,
    },
    /// 画笔：一串 dab，渲染时按顺序叠加/擦除。
    Brush {
        dabs: Vec<Dab>,
        #[serde(default)]
        invert: bool,
    },
    /// 栅格蒙版：由 AI 分割（主体/天空/背景）或外部工具生成的 alpha。
    Raster {
        width: u32,
        height: u32,
        alpha: Vec<f32>,
        #[serde(default)]
        invert: bool,
    },
}

fn default_feather() -> f32 {
    0.5
}

impl Default for Mask {
    fn default() -> Self {
        Mask::Linear {
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 1.0,
            invert: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Dab {
    pub x: f32,
    pub y: f32,
    /// 相对图像短边的半径。
    pub radius: f32,
    /// 0–1，笔刷强度。
    #[serde(default = "default_flow")]
    pub flow: f32,
    /// 橡皮擦。
    #[serde(default)]
    pub erase: bool,
}

fn default_flow() -> f32 {
    1.0
}

impl Mask {
    pub fn invert(&self) -> bool {
        match self {
            Mask::Linear { invert, .. }
            | Mask::Radial { invert, .. }
            | Mask::Brush { invert, .. }
            | Mask::Raster { invert, .. } => *invert,
        }
    }

    /// 为逐像素采样做准备：径向蒙版的旋转三角函数等只算一次，
    /// 避免每帧、每个像素重复 `sin_cos`（720p 径向蒙版能省几十毫秒）。
    pub fn sampler(&self, aspect: f32) -> MaskSampler<'_> {
        MaskSampler::new(self, aspect)
    }

    /// 在归一化坐标 (u, v) 处求覆盖度。aspect = width / height。
    pub fn alpha_at(&self, u: f32, v: f32, aspect: f32) -> f32 {
        let a = self.raw_alpha(u, v, aspect).clamp(0.0, 1.0);
        if self.invert() {
            1.0 - a
        } else {
            a
        }
    }

    /// 平移到新位置（跟踪用），`dx` / `dy` 是归一化画面比例。
    ///
    /// 栅格蒙版没有矢量形状，原样返回；跟踪目前只作用于线性 / 径向 / 画笔。
    pub fn translated(&self, dx: f32, dy: f32) -> Mask {
        match self {
            Mask::Linear {
                x0,
                y0,
                x1,
                y1,
                invert,
            } => Mask::Linear {
                x0: x0 + dx,
                y0: y0 + dy,
                x1: x1 + dx,
                y1: y1 + dy,
                invert: *invert,
            },
            Mask::Radial {
                cx,
                cy,
                rx,
                ry,
                angle_deg,
                feather,
                invert,
            } => Mask::Radial {
                cx: cx + dx,
                cy: cy + dy,
                rx: *rx,
                ry: *ry,
                angle_deg: *angle_deg,
                feather: *feather,
                invert: *invert,
            },
            Mask::Brush { dabs, invert } => Mask::Brush {
                dabs: dabs
                    .iter()
                    .map(|d| Dab {
                        x: d.x + dx,
                        y: d.y + dy,
                        ..*d
                    })
                    .collect(),
                invert: *invert,
            },
            Mask::Raster { .. } => self.clone(),
        }
    }

    fn raw_alpha(&self, u: f32, v: f32, aspect: f32) -> f32 {
        match self {
            Mask::Linear { x0, y0, x1, y1, .. } => {
                let dx = x1 - x0;
                let dy = y1 - y0;
                let len2 = dx * dx + dy * dy;
                if len2 < 1e-9 {
                    return 1.0;
                }
                let t = ((u - x0) * dx + (v - y0) * dy) / len2;
                smoothstep(0.0, 1.0, t)
            }
            Mask::Radial {
                cx,
                cy,
                rx,
                ry,
                angle_deg,
                feather,
                ..
            } => {
                let (rx, ry) = (rx.max(1e-4), ry.max(1e-4));
                let th = -angle_deg.to_radians();
                let (sin, cos) = th.sin_cos();
                let dx = (u - cx) / rx;
                let dy = (v - cy) / ry;
                let lx = dx * cos - dy * sin * (ry / aspect).max(1e-4);
                let ly = dx * sin + dy * cos * (ry / aspect).max(1e-4);
                let d = (lx * lx + ly * ly).sqrt();
                let f = feather.clamp(0.0, 0.999);
                1.0 - smoothstep(1.0 - f, 1.0, d)
            }
            Mask::Brush { dabs, .. } => {
                let mut acc = 0.0f32;
                for d in dabs {
                    let dd = (((u - d.x) * aspect).powi(2) + (v - d.y).powi(2)).sqrt();
                    let r = d.radius.max(1e-4);
                    let cov = 1.0 - smoothstep(r * 0.5, r, dd);
                    let c = cov * d.flow.clamp(0.0, 1.0);
                    if d.erase {
                        acc *= 1.0 - c;
                    } else {
                        acc = acc.max(c);
                    }
                }
                acc
            }
            Mask::Raster {
                width,
                height,
                alpha,
                ..
            } => sample_bilinear(alpha, *width, *height, u, v),
        }
    }
}

/// 预计算过的蒙版采样器：逐像素调用时不再重复三角函数等常量。
pub struct MaskSampler<'a> {
    mask: &'a Mask,
    aspect: f32,
    // 径向
    rx: f32,
    ry: f32,
    sin: f32,
    cos: f32,
    k: f32,
    // 线性
    dx: f32,
    dy: f32,
    len2: f32,
}

impl<'a> MaskSampler<'a> {
    fn new(mask: &'a Mask, aspect: f32) -> Self {
        let mut s = Self {
            mask,
            aspect,
            rx: 1.0,
            ry: 1.0,
            sin: 0.0,
            cos: 1.0,
            k: 1.0,
            dx: 0.0,
            dy: 0.0,
            len2: 0.0,
        };
        match mask {
            Mask::Linear { x0, y0, x1, y1, .. } => {
                s.dx = x1 - x0;
                s.dy = y1 - y0;
                s.len2 = s.dx * s.dx + s.dy * s.dy;
            }
            Mask::Radial {
                rx,
                ry,
                angle_deg,
                ..
            } => {
                s.rx = rx.max(1e-4);
                s.ry = ry.max(1e-4);
                let th = -angle_deg.to_radians();
                let (sin, cos) = th.sin_cos();
                s.sin = sin;
                s.cos = cos;
                s.k = (s.ry / aspect).max(1e-4);
            }
            _ => {}
        }
        s
    }

    /// 覆盖度（已处理反向）。
    #[inline]
    pub fn alpha(&self, u: f32, v: f32) -> f32 {
        let a = self.raw(u, v).clamp(0.0, 1.0);
        if self.mask.invert() {
            1.0 - a
        } else {
            a
        }
    }

    fn raw(&self, u: f32, v: f32) -> f32 {
        match self.mask {
            Mask::Linear { x0, y0, .. } => {
                if self.len2 < 1e-9 {
                    return 1.0;
                }
                let t = ((u - x0) * self.dx + (v - y0) * self.dy) / self.len2;
                smoothstep(0.0, 1.0, t)
            }
            Mask::Radial {
                cx,
                cy,
                feather,
                ..
            } => {
                let dx = (u - cx) / self.rx;
                let dy = (v - cy) / self.ry;
                let lx = dx * self.cos - dy * self.sin * self.k;
                let ly = dx * self.sin + dy * self.cos * self.k;
                let d = (lx * lx + ly * ly).sqrt();
                let f = feather.clamp(0.0, 0.999);
                1.0 - smoothstep(1.0 - f, 1.0, d)
            }
            Mask::Brush { dabs, .. } => {
                let mut acc = 0.0f32;
                for d in dabs {
                    let dd = (((u - d.x) * self.aspect).powi(2) + (v - d.y).powi(2)).sqrt();
                    let r = d.radius.max(1e-4);
                    let cov = 1.0 - smoothstep(r * 0.5, r, dd);
                    let c = cov * d.flow.clamp(0.0, 1.0);
                    if d.erase {
                        acc *= 1.0 - c;
                    } else {
                        acc = acc.max(c);
                    }
                }
                acc
            }
            Mask::Raster {
                width,
                height,
                alpha,
                ..
            } => sample_bilinear(alpha, *width, *height, u, v),
        }
    }
}

fn sample_bilinear(data: &[f32], w: u32, h: u32, u: f32, v: f32) -> f32 {
    if w == 0 || h == 0 || data.len() < (w * h) as usize {
        return 0.0;
    }
    let x = (u.clamp(0.0, 1.0) * (w - 1) as f32).max(0.0);
    let y = (v.clamp(0.0, 1.0) * (h - 1) as f32).max(0.0);
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let at = |xx: u32, yy: u32| data[(yy * w + xx) as usize];
    let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
    let bot = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
    top * (1.0 - fy) + bot * fy
}

#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    if (e1 - e0).abs() < 1e-9 {
        return if x < e0 { 0.0 } else { 1.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translated_moves_geometry_and_keeps_invert() {
        let m = Mask::Radial {
            cx: 0.5,
            cy: 0.5,
            rx: 0.2,
            ry: 0.3,
            angle_deg: 10.0,
            feather: 0.5,
            invert: true,
        };
        match m.translated(0.1, -0.2) {
            Mask::Radial {
                cx, cy, rx, ry, ..
            } => {
                assert!((cx - 0.6).abs() < 1e-6);
                assert!((cy - 0.3).abs() < 1e-6);
                assert!((rx - 0.2).abs() < 1e-6 && (ry - 0.3).abs() < 1e-6);
            }
            _ => panic!("类型应保持不变"),
        }
        assert!(m.translated(0.1, 0.0).invert());
    }
}
