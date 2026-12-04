//! 参数模型：与 Lightroom 的滑块一一对应，是工程/预设文件的唯一真相。
//!
//! 约定：
//! - 所有字段默认值为「中性」，即空参数 = 恒等变换。
//! - 取值范围与 Lr 保持一致，便于直接导入 Lr 预设。

use serde::{Deserialize, Serialize};

use crate::geometry::Geometry;
use crate::mask::Mask;
use crate::ocio::ColorSettings;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GradeParams {
    pub version: u32,
    pub basic: Basic,
    pub hsl: Hsl,
    pub curve: CurveParams,
    pub grading: ColorGrading,
    pub detail: Detail,
    pub effects: Effects,
    pub local: Vec<LocalAdjustment>,
    pub lut: LutSettings,
    pub geometry: Geometry,
    /// OpenColorIO 色彩管理（输入空间 / 显示器 / 视图）。
    pub color: ColorSettings,
}

impl Default for GradeParams {
    fn default() -> Self {
        Self {
            version: crate::FORMAT_VERSION,
            basic: Basic::default(),
            hsl: Hsl::default(),
            curve: CurveParams::default(),
            grading: ColorGrading::default(),
            detail: Detail::default(),
            effects: Effects::default(),
            local: Vec::new(),
            lut: LutSettings::default(),
            geometry: Geometry::default(),
            color: ColorSettings::default(),
        }
    }
}

impl GradeParams {
    /// 把每个蒙版的跟踪路径解析成 `time` 时刻的位移（就地平移蒙版）。
    ///
    /// 渲染前调用一次即可：CPU 与 GPU 都直接使用解析后的蒙版形状，
    /// 管线内部不必再感知时间轴。
    pub fn resolve_mask_tracks(&mut self, time: Option<f64>) {
        let Some(t) = time else {
            return;
        };
        for adj in &mut self.local {
            if !adj.enabled {
                continue;
            }
            let Some(track) = adj.track.as_ref().filter(|t| !t.is_empty()) else {
                continue;
            };
            let (dx, dy) = track.offset_at(t);
            if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
                continue;
            }
            adj.mask = adj.mask.translated(dx, dy);
        }
    }
}

/// 外部 LUT：`.cube` 文件路径 + 强度。
/// 只保存路径与显示名，LUT 数据本身由 UI 载入后随渲染管线传入，
/// 这样工程文件仍然轻量、可跨平台打开。
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LutSettings {
    pub path: String,
    pub name: String,
    /// 0–100，0 表示不套用。
    pub strength: f32,
}

impl LutSettings {
    pub fn is_identity(&self) -> bool {
        self.path.is_empty() || self.strength <= 0.0
    }
}

/// 基本面板。默认值全部为中性，色温的中性点是 6500K。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Basic {
    /// 2000–50000，6500 为中性参考。
    pub temp: f32,
    /// -150–150，正值偏品红。
    pub tint: f32,
    /// -5–5 EV。
    pub exposure: f32,
    /// -100–100。
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub texture: f32,
    pub clarity: f32,
    pub dehaze: f32,
    /// -100–100，鲜艳度。
    pub vibrance: f32,
    pub saturation: f32,
}

impl Default for Basic {
    fn default() -> Self {
        Self {
            temp: 6500.0,
            tint: 0.0,
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            texture: 0.0,
            clarity: 0.0,
            dehaze: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
        }
    }
}

impl Basic {
    pub fn is_identity(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Hsl {
    pub red: Band,
    pub orange: Band,
    pub yellow: Band,
    pub green: Band,
    pub aqua: Band,
    pub blue: Band,
    pub purple: Band,
    pub magenta: Band,
}

impl Default for Hsl {
    fn default() -> Self {
        Self {
            red: Band::default(),
            orange: Band::default(),
            yellow: Band::default(),
            green: Band::default(),
            aqua: Band::default(),
            blue: Band::default(),
            purple: Band::default(),
            magenta: Band::default(),
        }
    }
}

impl Hsl {
    /// 8 个色带的中心色相（度），与 Lr 的命名顺序一致。
    pub const CENTERS_DEG: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 280.0, 320.0];

    pub fn bands(&self) -> [&Band; 8] {
        [
            &self.red,
            &self.orange,
            &self.yellow,
            &self.green,
            &self.aqua,
            &self.blue,
            &self.purple,
            &self.magenta,
        ]
    }

    pub fn is_identity(&self) -> bool {
        self.bands().iter().all(|b| b.is_identity())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Band {
    /// -100–100，色相偏移（相对所在色带）。
    pub hue: f32,
    pub saturation: f32,
    pub luminance: f32,
}

impl Band {
    pub fn is_identity(&self) -> bool {
        self.hue == 0.0 && self.saturation == 0.0 && self.luminance == 0.0
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CurveParams {
    /// 参数曲线四段：高光 / 亮调 / 暗调 / 阴影，-100–100。
    pub highlight: f32,
    pub light: f32,
    pub dark: f32,
    pub shadow: f32,
    /// 四段的区域分界点，0–100。
    pub shadow_split: f32,
    pub mid_split: f32,
    pub highlight_split: f32,
    /// 点曲线：[[输入, 输出], ...]，均在 0–1。
    pub point_rgb: Vec<[f32; 2]>,
    pub point_red: Vec<[f32; 2]>,
    pub point_green: Vec<[f32; 2]>,
    pub point_blue: Vec<[f32; 2]>,
}

impl Default for CurveParams {
    fn default() -> Self {
        Self {
            highlight: 0.0,
            light: 0.0,
            dark: 0.0,
            shadow: 0.0,
            shadow_split: 25.0,
            mid_split: 50.0,
            highlight_split: 75.0,
            point_rgb: Vec::new(),
            point_red: Vec::new(),
            point_green: Vec::new(),
            point_blue: Vec::new(),
        }
    }
}

impl CurveParams {
    pub fn has_parametric(&self) -> bool {
        self.highlight != 0.0 || self.light != 0.0 || self.dark != 0.0 || self.shadow != 0.0
    }

    pub fn has_points(&self) -> bool {
        !self.point_rgb.is_empty()
            || !self.point_red.is_empty()
            || !self.point_green.is_empty()
            || !self.point_blue.is_empty()
    }

    pub fn is_identity(&self) -> bool {
        !self.has_parametric() && !self.has_points()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ColorGrading {
    pub shadows: Wheel,
    pub midtones: Wheel,
    pub highlights: Wheel,
    /// 全局色轮：作用于整幅画面（Lr 的「全局」）。
    pub global: Wheel,
    /// 0–100，三区混合程度。
    pub blending: f32,
    /// -100–100，正值把权重推向高光。
    pub balance: f32,
}

impl ColorGrading {
    pub fn is_identity(&self) -> bool {
        self.shadows.is_identity()
            && self.midtones.is_identity()
            && self.highlights.is_identity()
            && self.global.is_identity()
    }
}

/// 三向色轮的取值。
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Wheel {
    /// 0–360 度。
    pub hue: f32,
    /// 0–100。
    pub saturation: f32,
    /// -100–100，只改变该区间的亮度。
    pub luminance: f32,
}

impl Wheel {
    pub fn is_identity(&self) -> bool {
        self.saturation == 0.0 && self.luminance == 0.0
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Detail {
    /// 锐化：0–150。
    pub sharpen_amount: f32,
    /// 0.5–3.0 px。
    pub sharpen_radius: f32,
    /// 0–100。
    pub sharpen_detail: f32,
    /// 0–100，蒙版保护平滑区域。
    pub sharpen_masking: f32,
    /// 明亮度降噪 0–100。
    pub noise_luminance: f32,
    pub noise_luminance_detail: f32,
    /// 颜色降噪 0–100。
    pub noise_color: f32,
    pub noise_color_detail: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Effects {
    /// 颗粒 0–100。
    pub grain_amount: f32,
    /// 10–100。
    pub grain_size: f32,
    /// 0–100。
    pub grain_roughness: f32,
    /// -100–100，负值为压暗四角。
    pub vignette_amount: f32,
    /// 0–100。
    pub vignette_midpoint: f32,
    /// 0–100。
    pub vignette_feather: f32,
    /// 0–100，保护高光不被暗角压暗。
    pub vignette_highlights: f32,
}

/// 蒙版跟踪的一个采样点。
///
/// `t` 的时间基准与蒙版的时间节点一致：片段级蒙版是片段内秒数，
/// 工程级蒙版是时间轴秒数；`dx` / `dy` 是相对蒙版初始位置的归一化位移。
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TrackPoint {
    pub t: f64,
    pub dx: f32,
    pub dy: f32,
}

/// 蒙版跟踪路径：按时间排序的位移采样，渲染时线性插值。
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct MaskTrack {
    pub points: Vec<TrackPoint>,
}

impl MaskTrack {
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// 取 `t` 时刻的位移；超出两端时保持首尾值。
    pub fn offset_at(&self, t: f64) -> (f32, f32) {
        if self.points.is_empty() {
            return (0.0, 0.0);
        }
        let first = self.points[0];
        if t <= first.t {
            return (first.dx, first.dy);
        }
        for pair in self.points.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if t <= b.t {
                let span = b.t - a.t;
                let k = if span.abs() < 1e-9 {
                    0.0
                } else {
                    ((t - a.t) / span).clamp(0.0, 1.0) as f32
                };
                return (a.dx + (b.dx - a.dx) * k, a.dy + (b.dy - a.dy) * k);
            }
        }
        let last = *self.points.last().unwrap();
        (last.dx, last.dy)
    }
}

/// 局部调整：蒙版 + 一组只作用于该蒙版的修正量。
///
/// 每个蒙版带自己的生效时间区间，因此可以做成「时间节点蒙版」：
/// 只在 `start`–`end`（项目时间轴秒数）内参与渲染。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LocalAdjustment {
    /// 显示名，例如「蒙版 1」。
    pub name: String,
    pub enabled: bool,
    /// 生效区间（秒）。`end <= start` 表示从 `start` 一直生效到结尾。
    pub start: f64,
    pub end: f64,
    pub mask: Mask,
    pub correction: Correction,
    /// 跟踪路径：有值时蒙版随片段内容平移。
    pub track: Option<MaskTrack>,
}

impl Default for LocalAdjustment {
    fn default() -> Self {
        Self {
            name: String::new(),
            enabled: true,
            start: 0.0,
            end: 0.0,
            mask: Mask::default(),
            correction: Correction::default(),
            track: None,
        }
    }
}

impl LocalAdjustment {
    /// 该蒙版在给定时刻是否生效；`time = None`（图片）时忽略时间区间。
    pub fn active_at(&self, time: Option<f64>) -> bool {
        if !self.enabled {
            return false;
        }
        match time {
            None => true,
            Some(t) => {
                let after = t + 1e-6 >= self.start;
                let before = self.end <= self.start || t <= self.end + 1e-6;
                after && before
            }
        }
    }

    /// 把区间整理成合法值：非负、end 至少比 start 大 0.01（end 为 0 时代表不限）。
    pub fn set_range(&mut self, start: f64, end: f64) {
        self.start = start.max(0.0);
        self.end = if end <= self.start {
            self.start
        } else {
            end.max(self.start + 0.01)
        };
    }
}

/// 局部可用的修正子集（对应 Lr 局部调整面板）。
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Correction {
    pub temp: f32,
    pub tint: f32,
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub texture: f32,
    pub clarity: f32,
    pub dehaze: f32,
    pub saturation: f32,
    pub sharpness: f32,
}

impl Correction {
    pub fn is_identity(&self) -> bool {
        *self == Self::default()
    }

    pub fn from_basic(b: &Basic) -> Self {
        Self {
            temp: b.temp,
            tint: b.tint,
            exposure: b.exposure,
            contrast: b.contrast,
            highlights: b.highlights,
            shadows: b.shadows,
            whites: b.whites,
            blacks: b.blacks,
            texture: b.texture,
            clarity: b.clarity,
            dehaze: b.dehaze,
            saturation: b.saturation,
            sharpness: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_offset_interpolates_and_clamps() {
        let track = MaskTrack {
            points: vec![
                TrackPoint {
                    t: 1.0,
                    dx: 0.0,
                    dy: 0.0,
                },
                TrackPoint {
                    t: 3.0,
                    dx: 0.2,
                    dy: -0.1,
                },
            ],
        };
        assert_eq!(track.offset_at(0.0), (0.0, 0.0));
        let (dx, dy) = track.offset_at(2.0);
        assert!((dx - 0.1).abs() < 1e-6);
        assert!((dy + 0.05).abs() < 1e-6);
        assert_eq!(track.offset_at(10.0), (0.2, -0.1));
    }

    #[test]
    fn resolve_mask_tracks_shifts_mask() {
        let mut p = GradeParams::default();
        p.local.push(LocalAdjustment {
            mask: Mask::Radial {
                cx: 0.5,
                cy: 0.5,
                rx: 0.2,
                ry: 0.2,
                angle_deg: 0.0,
                feather: 0.5,
                invert: false,
            },
            track: Some(MaskTrack {
                points: vec![
                    TrackPoint {
                        t: 0.0,
                        dx: 0.0,
                        dy: 0.0,
                    },
                    TrackPoint {
                        t: 2.0,
                        dx: 0.2,
                        dy: 0.1,
                    },
                ],
            }),
            ..Default::default()
        });
        p.resolve_mask_tracks(Some(1.0));
        match &p.local[0].mask {
            Mask::Radial { cx, cy, .. } => {
                assert!((cx - 0.6).abs() < 1e-6);
                assert!((cy - 0.55).abs() < 1e-6);
            }
            _ => panic!("蒙版类型应保持不变"),
        }
    }
}
