//! OpenColorIO 色彩管理（opencolorio-rs，内置 ACES 配置）。
//!
//! 只负责两段变换：
//!   1. 输入素材的编码值（相机 Log、显示编码）→ 线性光 sRGB 工作空间；
//!   2. 调色完成后的线性光 sRGB → 显示器 + 视图编码（8bit / 16bit 输出）。
//!
//! 中间调色仍然沿用 Lr 语义，固定在「线性光 sRGB（Rec.709 原色）」里运算，
//! 因此默认设置（sRGB 输入 + sRGB 显示器 + Un-tone-mapped 视图）与旧路径等价，
//! 只是把色彩空间的定义交给 OCIO，省去自己维护传递函数与色域矩阵。

use std::sync::{Arc, OnceLock};

use ocio::{Config, CpuProcessor, PackedImageDesc, TransformDirection};
use serde::{Deserialize, Serialize};

use crate::image::{Image, Transfer};

/// 调色内核固定的工作空间：线性光 sRGB / Rec.709 原色。
pub const WORKING_SPACE: &str = "Linear Rec.709 (sRGB)";
/// 默认输入：sRGB 编码视频帧（FFmpeg rgb24 的输出）。
pub const DEFAULT_INPUT: &str = "sRGB Encoded Rec.709 (sRGB)";
/// 默认显示：sRGB 屏幕。
pub const DEFAULT_DISPLAY: &str = "sRGB - Display";
/// 默认视图：不做色调映射，只做显示编码（与旧路径等价）。
pub const DEFAULT_VIEW: &str = "Un-tone-mapped";

/// 内置配置：ACES 2.1 / OCIO 2.6 的 studio 版（带相机 Log 空间）。
const BUILTIN_CONFIG: &str = "studio-config-latest";

/// 下拉框里的输入色彩空间。配置里没有的会被自动过滤掉。
const INPUT_CANDIDATES: &[&str] = &[
    DEFAULT_INPUT,
    "Gamma 2.2 Encoded Rec.709",
    "Gamma 2.4 Encoded Rec.709",
    "sRGB Encoded P3-D65",
    "Linear Rec.709 (sRGB)",
    "ACES2065-1",
    "ACEScg",
    "ACEScct",
    "ACEScc",
    "ARRI LogC3 (EI800)",
    "ARRI LogC4",
    "S-Log3 S-Gamut3",
    "S-Log3 S-Gamut3.Cine",
    "S-Log3 Venice S-Gamut3",
    "S-Log3 Venice S-Gamut3.Cine",
    "V-Log V-Gamut",
    "D-Log D-Gamut",
    "CanonLog2 CinemaGamut D55",
    "CanonLog3 CinemaGamut D55",
    "BMDFilm WideGamut Gen5",
    "DaVinci Intermediate WideGamut",
    "Log3G10 REDWideGamutRGB",
    "Apple Log",
    "Apple Log 2",
];

/// 只列 SDR 显示器；HDR 显示留到以后再做输出链路。
const DISPLAY_CANDIDATES: &[&str] = &[
    DEFAULT_DISPLAY,
    "Rec.1886 Rec.709 - Display",
    "Gamma 2.2 Rec.709 - Display",
    "Display P3 - Display",
];

/// 用户的色彩管理设置；随工程保存。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorSettings {
    pub input: String,
    pub display: String,
    pub view: String,
}

impl Default for ColorSettings {
    fn default() -> Self {
        Self {
            input: DEFAULT_INPUT.to_string(),
            display: DEFAULT_DISPLAY.to_string(),
            view: DEFAULT_VIEW.to_string(),
        }
    }
}

impl ColorSettings {
    /// 默认设置等价于旧的 sRGB 直通路径，可以走内置查表 / GPU 快路径。
    pub fn is_identity(&self) -> bool {
        self.input == DEFAULT_INPUT && self.display == DEFAULT_DISPLAY && self.view == DEFAULT_VIEW
    }

    /// 导出文件固定写 sRGB；显示器只影响预览观感。
    pub fn for_export(&self) -> Self {
        // 某些视图只属于某个显示器，sRGB 下不存在时回落到默认视图，避免静默丢色调映射。
        let view = if views_for(DEFAULT_DISPLAY).iter().any(|v| *v == self.view) {
            self.view.clone()
        } else {
            DEFAULT_VIEW.to_string()
        };
        Self {
            input: self.input.clone(),
            display: DEFAULT_DISPLAY.to_string(),
            view,
        }
    }
}

fn config() -> Option<&'static Arc<Config>> {
    static CONFIG: OnceLock<Option<Arc<Config>>> = OnceLock::new();
    CONFIG
        .get_or_init(|| Config::create_from_builtin_config(BUILTIN_CONFIG).ok())
        .as_ref()
}

/// 下拉框可选项。启动时不加载配置，第一次用到时枚举一次。
pub struct ColorCatalog {
    pub inputs: Vec<String>,
    pub displays: Vec<String>,
}

static CATALOG: OnceLock<ColorCatalog> = OnceLock::new();

pub fn catalog() -> &'static ColorCatalog {
    CATALOG.get_or_init(|| {
        let mut cat = ColorCatalog {
            inputs: vec![DEFAULT_INPUT.to_string()],
            displays: vec![DEFAULT_DISPLAY.to_string()],
        };
        let Some(cfg) = config() else {
            return cat;
        };

        let mut spaces = Vec::new();
        for i in 0..cfg.num_color_spaces() {
            spaces.push(String::from_utf8_lossy(cfg.color_space_name_by_index(i)).to_string());
        }
        let inputs: Vec<String> = INPUT_CANDIDATES
            .iter()
            .filter(|name| spaces.iter().any(|s| s == *name))
            .map(|name| name.to_string())
            .collect();
        if !inputs.is_empty() {
            cat.inputs = inputs;
        }

        let displays: Vec<String> = (0..cfg.num_displays())
            .map(|i| String::from_utf8_lossy(cfg.display(i)).to_string())
            .collect();
        let listed: Vec<String> = DISPLAY_CANDIDATES
            .iter()
            .filter(|name| displays.iter().any(|d| d == *name))
            .map(|name| name.to_string())
            .collect();
        if !listed.is_empty() {
            cat.displays = listed;
        }
        cat
    })
}

/// 某个显示器支持的视图（过滤掉 Raw：它会把场景线性值直接当显示值写出去）。
pub fn views_for(display: &str) -> Vec<String> {
    let Some(cfg) = config() else {
        return vec![DEFAULT_VIEW.to_string()];
    };
    let views = views_of(cfg, display);
    if views.is_empty() {
        vec![DEFAULT_VIEW.to_string()]
    } else {
        views
    }
}

fn views_of(cfg: &Config, display: &str) -> Vec<String> {
    (0..cfg.num_views(display))
        .map(|i| String::from_utf8_lossy(cfg.view(display, i)).to_string())
        .filter(|name| name != "Raw")
        .collect()
}

/// 绑定好输入 / 显示两段 OCIO 变换的调色管线。
///
/// `CpuProcessor` 内部不是线程安全的，所以每个线程各自持有一份（配置本身是共享缓存）。
#[derive(Clone)]
pub struct ColorPipeline {
    input: Option<Arc<CpuProcessor>>,
    display: Option<Arc<CpuProcessor>>,
}

impl ColorPipeline {
    pub fn new(settings: &ColorSettings) -> Self {
        let mut pipe = Self {
            input: None,
            display: None,
        };
        // 默认设置走内置查表，最快且与旧版逐位一致，没必要绕 OCIO。
        if settings.is_identity() {
            return pipe;
        }
        let Some(cfg) = config() else {
            return pipe;
        };
        if settings.input != DEFAULT_INPUT {
            pipe.input = cfg
                .processor_between(settings.input.as_bytes(), WORKING_SPACE)
                .ok()
                .and_then(|p| p.default_cpu_processor().ok());
        }
        if settings.display != DEFAULT_DISPLAY || settings.view != DEFAULT_VIEW {
            pipe.display = cfg
                .processor_for_display_view(
                    WORKING_SPACE,
                    settings.display.as_bytes(),
                    settings.view.as_bytes(),
                    TransformDirection::Forward,
                )
                .ok()
                .and_then(|p| p.default_cpu_processor().ok());
        }
        pipe
    }

    /// 原始 8bit RGB → 线性光工作空间。
    pub fn decode(&self, bytes: &[u8], width: usize, height: usize) -> Image {
        let n = width * height;
        if let Some(cpu) = &self.input {
            if bytes.len() >= n * 3 {
                let mut px = Vec::with_capacity(n * 3);
                for &b in &bytes[..n * 3] {
                    px.push(b as f32 / 255.0);
                }
                if apply(cpu, &mut px, width, height) {
                    let mut img = Image::new(width, height);
                    for i in 0..n {
                        img.data[i] = [px[i * 3], px[i * 3 + 1], px[i * 3 + 2]];
                    }
                    return img;
                }
            }
        }
        Image::from_rgb8(bytes, width, height, Transfer::Srgb)
    }

    /// 线性光工作空间 → 显示编码的 8bit 交错 RGB。
    pub fn to_rgb8(&self, img: &Image, out: &mut Vec<u8>) {
        out.clear();
        let Some(cpu) = &self.display else {
            img.to_rgb8(out, Transfer::Srgb);
            return;
        };
        let mut px = to_packed(img);
        if !apply(cpu, &mut px, img.width, img.height) {
            img.to_rgb8(out, Transfer::Srgb);
            return;
        }
        out.reserve(px.len());
        for v in &px {
            out.push((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
    }

    /// 线性光工作空间 → 显示编码的 16bit 交错 RGB。
    pub fn to_rgb16(&self, img: &Image, out: &mut Vec<u16>) {
        out.clear();
        let Some(cpu) = &self.display else {
            img.to_rgb16(out, Transfer::Srgb);
            return;
        };
        let mut px = to_packed(img);
        if !apply(cpu, &mut px, img.width, img.height) {
            img.to_rgb16(out, Transfer::Srgb);
            return;
        }
        out.reserve(px.len());
        for v in &px {
            out.push((v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
        }
    }
}

fn to_packed(img: &Image) -> Vec<f32> {
    let mut px = Vec::with_capacity(img.data.len() * 3);
    for p in &img.data {
        px.extend_from_slice(p);
    }
    px
}

fn apply(cpu: &CpuProcessor, px: &mut [f32], width: usize, height: usize) -> bool {
    let Ok(mut desc) = PackedImageDesc::new(&mut px[..], width, height, 3) else {
        return false;
    };
    cpu.apply(&mut desc).is_ok()
}
