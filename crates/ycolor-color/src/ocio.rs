//! OpenColorIO 色彩管理（opencolorio-rs，内置 ACES 配置）。
//!
//! 只负责两段变换：
//!   1. 输入素材的编码值（相机 Log、显示编码）→ 线性光 sRGB 工作空间；
//!   2. 调色完成后的线性光 sRGB → 显示器 + 视图编码（8bit / 16bit 输出）。
//!
//! 中间调色仍然沿用 Lr 语义，固定在「线性光 sRGB（Rec.709 原色）」里运算，
//! 因此默认设置（sRGB 输入 + sRGB 显示器 + Un-tone-mapped 视图）与旧路径等价，
//! 只是把色彩空间的定义交给 OCIO，省去自己维护传递函数与色域矩阵。

use std::collections::HashMap;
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

    /// 显示端（显示器 + 视图）是否保持默认。
    ///
    /// 输入空间换成 P3、Log 之后，预览仍然只做输出到 sRGB 的编码，
    /// 显示端不需要额外的色调映射，这时播放可以直接在 GPU 上完成；
    /// 一旦选了别的显示器/视图（可能带 Tone Mapping），就必须走 CPU 的 OCIO 输出。
    pub fn display_is_identity(&self) -> bool {
        self.display == DEFAULT_DISPLAY && self.view == DEFAULT_VIEW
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

/// 输入空间等价成一个「sRGB 编码 → 3×3 矩阵」的线性变换时返回该矩阵。
///
/// 编码类色彩空间（Display P3、Rec.2020…）本质就是 sRGB 传递函数加一条色域矩阵，
/// 播放预览可以直接在 GPU 上完成同样的解码，不必每帧在 CPU 上跑 OCIO
/// （1080p 一帧十几毫秒，正是真实素材播放卡顿的主因）。
/// 对数/场景参考空间（S-Log3、ACEScct…）不是这个形状，探测误差会超标，
/// 这里返回 `None`，调用方继续走 CPU 管线，画面不会因此变样。
///
/// 探测要建一份 CpuProcessor，结果按输入空间名缓存，不能逐帧做。
pub fn input_matrix(settings: &ColorSettings) -> Option<[[f32; 3]; 3]> {
    const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if settings.input == DEFAULT_INPUT {
        return Some(IDENTITY);
    }
    type Table = HashMap<String, Option<[[f32; 3]; 3]>>;
    static CACHE: OnceLock<std::sync::Mutex<Table>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Ok(map) = cache.lock() {
        if let Some(m) = map.get(&settings.input) {
            return *m;
        }
    }
    let m = derive_matrix(&settings.input);
    if let Ok(mut map) = cache.lock() {
        map.insert(settings.input.clone(), m);
    }
    m
}

fn derive_matrix(input: &str) -> Option<[[f32; 3]; 3]> {
    let cfg = config()?;
    let cpu = cfg
        .processor_between(input.as_bytes(), WORKING_SPACE)
        .ok()?
        .default_cpu_processor()
        .ok()?;

    /// 除 3 个基色外再验这么多随机色，确认变换确实是「编码 + 矩阵」。
    const TESTS: usize = 24;
    // 基色取 0.5（线性约 0.21）而不是 1.0：显示参考的变换在饱和原色上
    // 可能被裁到 0–1，探到的列向量就不准了。
    let basis = 0.5f32;
    let basis_lin = crate::color::srgb_to_linear(basis);
    let mut enc = Vec::with_capacity((3 + TESTS) * 3);
    enc.extend_from_slice(&[basis, 0.0, 0.0, 0.0, basis, 0.0, 0.0, 0.0, basis]);
    // 固定种子的 LCG：同一组测试色每次都一样，结果可复现。
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / 16_777_216.0
    };
    for _ in 0..TESTS {
        for _ in 0..3 {
            // 限制在 0.02–0.92：避开 8bit 端点，减少裁切造成的误判。
            enc.push(0.02 + next() * 0.90);
        }
    }

    let mut out = enc.clone();
    if !apply(&cpu, &mut out, 3 + TESTS, 1) {
        return None;
    }
    let px = |i: usize| [out[i * 3], out[i * 3 + 1], out[i * 3 + 2]];
    // 三个基色各占矩阵一列。
    let cols = [px(0), px(1), px(2)];
    let mut m = [[0.0f32; 3]; 3];
    for (row, row_out) in m.iter_mut().enumerate() {
        for (col, v) in row_out.iter_mut().enumerate() {
            *v = cols[col][row] / basis_lin;
        }
    }
    // 用随机色验证：矩阵预测与 OCIO 结果的差要小于半个 8bit 台阶。
    for i in 0..TESTS {
        let o = (3 + i) * 3;
        let lin = [
            crate::color::srgb_to_linear(enc[o]),
            crate::color::srgb_to_linear(enc[o + 1]),
            crate::color::srgb_to_linear(enc[o + 2]),
        ];
        for (row, row_m) in m.iter().enumerate() {
            let pred = row_m[0] * lin[0] + row_m[1] * lin[1] + row_m[2] * lin[2];
            if (pred - out[o + row]).abs() > 2.0e-3 {
                return None;
            }
        }
    }
    Some(m)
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
    if width == 0 || height == 0 || px.len() < width * height * 3 {
        return false;
    }
    // OCIO 的 CPU processor 单次 apply 是单线程的；1080p 一帧 10–20ms，
    // 按横条切给多核能降到几毫秒，而且每块都是独立 PackedImageDesc，互不影响。
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(height)
        .max(1);
    if threads <= 1 || height < 32 {
        let Ok(mut desc) = PackedImageDesc::new(px, width, height, 3) else {
            return false;
        };
        return cpu.apply(&mut desc).is_ok();
    }
    let per = height.div_ceil(threads);
    let mut all_ok = true;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in px.chunks_mut(per * width * 3) {
            let rows = chunk.len() / (width * 3);
            if rows == 0 {
                continue;
            }
            handles.push(scope.spawn(move || {
                let Ok(mut desc) = PackedImageDesc::new(chunk, width, rows, 3) else {
                    return false;
                };
                cpu.apply(&mut desc).is_ok()
            }));
        }
        for handle in handles {
            if !handle.join().unwrap_or(false) {
                all_ok = false;
            }
        }
    });
    all_ok
}

#[cfg(test)]
mod tests {
    use super::*;

    /// P3 这类编码空间必须能用 3×3 矩阵精确代替 OCIO 解码，
    /// 否则 GPU 播放预览会和暂停/导出的颜色对不上。
    #[test]
    fn p3_input_matrix_matches_ocio() {
        let settings = ColorSettings {
            input: "sRGB Encoded P3-D65".to_string(),
            ..Default::default()
        };
        let m = input_matrix(&settings).expect("P3 输入应能化成 3×3 矩阵");
        let pipe = ColorPipeline::new(&settings);
        for c in [[128u8, 64, 32], [200, 180, 160], [40, 90, 150], [120, 120, 120]] {
            let img = pipe.decode(&c, 1, 1);
            let lin = [
                crate::color::srgb_to_linear(c[0] as f32 / 255.0),
                crate::color::srgb_to_linear(c[1] as f32 / 255.0),
                crate::color::srgb_to_linear(c[2] as f32 / 255.0),
            ];
            for (row, want) in img.data[0].iter().enumerate() {
                let got = m[row][0] * lin[0] + m[row][1] * lin[1] + m[row][2] * lin[2];
                assert!(
                    (got - want).abs() < 2.0e-3,
                    "通道 {row} 差 {}：矩阵 {got} vs OCIO {want}",
                    (got - want).abs()
                );
            }
        }
    }
}
