// release 版不弹控制台窗口，双击即可启动。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Windows 端剪辑 + 调色 UI 外壳（egui）。
//!
//! - 调色面板全部由 `chroma-ui::panels()` 生成，与 Android 端共用同一份 schema；
//! - 预览优先用 wgpu 后端，不可用时回退 CPU；导出也优先 GPU；
//! - 视频由 `chroma-media` 调 FFmpeg 解码成裸 RGB 帧，调色后交回编码器。

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, TryRecvError};
use std::sync::Arc;

use chroma_color::geometry::{Geometry, ASPECT_PRESETS};
use chroma_color::mask::Mask;
use chroma_color::ocio;
use chroma_color::{ColorPipeline, ColorSettings, GradeParams, Image, LocalAdjustment};
use chroma_gpu::Gpu;
use chroma_media::{Clip, Project};
use raw_window_handle::HasWindowHandle;

mod store;
use store::SavedPreset;

/// 图片预览的长边上限。
const IMAGE_PREVIEW_MAX: u32 = 1024;
/// 视频预览的长边上限（播放与暂停共用）。1080p 素材按 1280 预览，
/// 观感接近原片；调色走 GPU 快路径时开销仍然很低。
const VIDEO_PREVIEW_MAX: u32 = 1280;
/// CPU 回退路径（有 LUT / 蒙版 / 几何）时的预览长边，避免逐帧调色拖垮播放。
const VIDEO_PREVIEW_CPU_MAX: u32 = 720;
/// 预览缓存的内存预算；分辨率固定，帧率按预算自动降低。
const MAX_PREVIEW_BYTES: f64 = 512.0 * 1024.0 * 1024.0;
/// 播放时的显示帧率上限：源不超过 60fps 就按源帧率播，更高的按 60fps 播。
const PLAY_MAX_FPS: f64 = 60.0;
/// 时间轴每条轨道的高度（像素）。
const TRACK_ROW_H: f32 = 44.0;

fn main() -> eframe::Result<()> {
    // 支持「把素材拖到 exe 上」或命令行传路径，启动后直接打开。
    let initial = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .find(|p| p.is_file());

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1240.0, 800.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Chroma 剪辑",
        options,
        Box::new(move |cc| {
            install_cjk_font(&cc.egui_ctx);
            if let Ok(handle) = cc.window_handle() {
                if let raw_window_handle::RawWindowHandle::Win32(w) = handle.as_raw() {
                    set_dark_title_bar(w.hwnd.get());
                }
            }
            let wgpu_state = cc.wgpu_render_state.clone();
            Ok(Box::new(ChromaApp::new(initial, wgpu_state)))
        }),
    )
}

/// 让 Windows 原生标题栏跟随应用的深色风格（Win10 1809+ / Win11）。
#[cfg(target_os = "windows")]
fn set_dark_title_bar(hwnd: isize) {
    // 运行时动态取 dwmapi，避免 mingw 工具链缺少 dwmapi 导入库导致链接失败。
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> isize;
        fn GetProcAddress(module: isize, name: *const u8) -> *const core::ffi::c_void;
    }
    type DwmSetWindowAttribute =
        unsafe extern "system" fn(isize, u32, *const core::ffi::c_void, u32) -> i32;

    const USE_IMMERSIVE_DARK_MODE: u32 = 20;
    let on: i32 = 1;
    unsafe {
        let lib = LoadLibraryA(b"dwmapi.dll\0".as_ptr());
        if lib == 0 {
            return;
        }
        let proc = GetProcAddress(lib, b"DwmSetWindowAttribute\0".as_ptr());
        if proc.is_null() {
            return;
        }
        let set: DwmSetWindowAttribute = core::mem::transmute(proc);
        set(
            hwnd,
            USE_IMMERSIVE_DARK_MODE,
            &on as *const i32 as *const core::ffi::c_void,
            4,
        );
    }
}

#[cfg(not(target_os = "windows"))]
fn set_dark_title_bar(_hwnd: isize) {}

/// 给 egui 挂一份中文字体，否则界面全是「方块」。
///
/// 优先用程序目录下 `tools/font.ttf`（方便打包分发），再退回系统中文字体。
fn install_cjk_font(ctx: &eframe::egui::Context) {
    use eframe::egui;

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("tools").join("font.ttf"));
            candidates.push(dir.join("font.ttf"));
        }
    }
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
    for name in [
        "simhei.ttf",
        "Deng.ttf",
        "NotoSansSC-VF.ttf",
        "simkai.ttf",
        "msyh.ttc",
    ] {
        candidates.push(PathBuf::from(&windir).join("Fonts").join(name));
    }

    for path in candidates {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "cjk".to_owned(),
            egui::FontData::from_owned(bytes),
        );
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            if let Some(list) = fonts.families.get_mut(&family) {
                list.insert(0, "cjk".to_owned());
            }
        }
        ctx.set_fonts(fonts);
        return;
    }
}

/// 一段已解码的低分辨率帧缓存（RGB8）。
///
/// `frames[0]` 对应素材时间 `base_in`。分割/裁剪只是换一个起点去查同一份缓存，
/// 所以两段可以共享同一份帧（`Arc`），不必各自重新解码。
#[derive(Clone)]
struct ClipCache {
    w: usize,
    h: usize,
    fps: f64,
    /// 缓存首帧在素材时间轴上的位置（秒）。
    base_in: f64,
    frames: Arc<Vec<Vec<u8>>>,
}

enum DecodeMsg {
    /// (素材路径, 进度)
    Progress(String, f32),
    /// (素材路径, 解码结果)
    Done(String, ClipCache),
    /// (素材路径, 错误)
    Failed(String, String),
}

enum ExportMsg {
    Progress(f32, String),
    Done(String),
    Failed(String),
}

/// 流式解码线程发回的消息。
enum StreamMsg {
    Frame(Vec<u8>),
    /// 解码结束（正常播完或硬解失败）。
    Ended,
}

/// 播放期间的流式解码状态：按时间从管道里取帧，内存里只留少量缓冲。
struct PlayStream {
    /// 当前片段下标，换片段就重开一条流。
    clip: usize,
    w: usize,
    h: usize,
    rx: Receiver<StreamMsg>,
    /// 已收到但还没到播放时间的帧：(素材时间, RGB)。
    ahead: VecDeque<(f64, Vec<u8>)>,
    /// 当前该显示的帧。
    current: Option<(f64, Vec<u8>)>,
    /// 已经上屏的帧时间，用来去重（显示 60Hz、视频 30fps 时不重复调色）。
    shown_ts: Option<f64>,
    /// 下一帧到达时的素材时间。
    next_ts: f64,
    /// 上次请求的播放时间，差值过大就当作拖动/跳转，重开解码流。
    last_req: f64,
    ended: bool,
}

/// 播放预览音频：FFmpeg 把当前片段解码成 48kHz 立体声 s16le 从管道吐出，
/// 这里按需读取并转成 f32 交给 rodio。离开作用域时顺手结束 FFmpeg。
struct FfmpegAudio {
    child: std::process::Child,
    stdout: std::process::ChildStdout,
    buf: Vec<u8>,
    pos: usize,
    ended: bool,
}

impl FfmpegAudio {
    /// 从素材 `start` 秒开始解码 `dur` 秒音频（只取音轨）。
    fn open(path: &Path, start: f64, dur: f64) -> Result<Self, String> {
        let mut cmd = std::process::Command::new(chroma_media::tool_path("ffmpeg"));
        cmd.args(["-v", "error", "-ss", &format!("{start:.3}")])
            .arg("-i")
            .arg(path)
            .args([
                "-t",
                &format!("{dur:.3}"),
                "-vn",
                "-f",
                "s16le",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-",
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .stdin(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| format!("无法启动音频解码：{e}"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "无法读取音频管道".to_string())?;
        Ok(Self {
            child,
            stdout,
            buf: Vec::with_capacity(16384),
            pos: 0,
            ended: false,
        })
    }

    /// 再读一块数据；返回 false 表示管道已结束。
    fn fill(&mut self) -> bool {
        use std::io::Read;
        let mut tmp = [0u8; 8192];
        match self.stdout.read(&mut tmp) {
            Ok(0) => false,
            Ok(n) => {
                self.buf.extend_from_slice(&tmp[..n]);
                true
            }
            Err(_) => false,
        }
    }
}

impl Iterator for FfmpegAudio {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if self.ended {
            return None;
        }
        if self.pos + 2 > self.buf.len() {
            self.buf.drain(..self.pos);
            self.pos = 0;
            while self.buf.len() < 2 {
                if !self.fill() {
                    self.ended = true;
                    return None;
                }
            }
        }
        let sample = i16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        Some(sample as f32 / 32768.0)
    }
}

impl rodio::Source for FfmpegAudio {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> u16 {
        2
    }

    fn sample_rate(&self) -> u32 {
        48_000
    }

    fn total_duration(&self) -> Option<std::time::Duration> {
        None
    }
}

impl Drop for FfmpegAudio {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 正在后台启动的音频解码。`FfmpegAudio::open` 里要起一个 ffmpeg 进程，
/// 放在界面线程上会把这一帧拖到 100ms 以上，所以丢到线程里做，起好了再接上播放。
struct PendingAudio {
    rx: Receiver<Result<FfmpegAudio, String>>,
    clip: usize,
}

/// 时间轴片段的拖拽状态。
struct TimelineDrag {
    index: usize,
    /// 按下时指针相对片段起点的偏移（秒），拖动时保持这个偏移。
    grab: f64,
}

/// 播放时最后一帧上屏的画面。
///
/// 预览缓存为了省内存会按很低的帧率解码（长片可能只有 2–6fps），
/// 暂停时若按缓存重新取帧，取到的时间点会明显早于刚看到的那一帧，
/// 观感就是「往回跳一下」。这里留住真正上屏的那一帧，暂停后直接复用它。
struct HeldFrame {
    index: usize,
    w: usize,
    h: usize,
    /// 该帧在项目时间轴上的起点（秒）。
    time: f64,
    bytes: Arc<Vec<u8>>,
}

/// 预览纹理当前显示的是哪一帧。
#[derive(Clone, Copy, PartialEq, Eq)]
enum PreviewKey {
    /// 内存缓存里的第 `frame_index` 帧。
    Cache(usize, usize),
    /// 播放时上屏、暂停后保留下来的那一帧。
    Held(usize),
}

/// 命中测试：`pos` 落在哪条轨道的哪个片段上（同轨不重叠，直接按轨道找）。
fn hit_timeline_clip(
    clips: &[Clip],
    pos: eframe::egui::Pos2,
    x0: f32,
    track_w: f32,
    total: f64,
    bottom: f32,
    rows: usize,
) -> Option<usize> {
    if pos.x < x0 {
        return None;
    }
    let row = (((bottom - pos.y) / TRACK_ROW_H).floor() as isize).clamp(0, rows as isize - 1) as usize;
    clips.iter().enumerate().find_map(|(i, c)| {
        if c.track != row {
            return None;
        }
        let left = x0 + (c.start_s / total).clamp(0.0, 1.0) as f32 * track_w;
        let right = x0 + (c.end_s() / total).clamp(0.0, 1.0) as f32 * track_w;
        (pos.x >= left && pos.x <= right.max(left + 2.0)).then_some(i)
    })
}

/// 深色配色，对齐参考图的「黑底 + 深灰面板 + 蓝色选中」。
mod theme {
    use eframe::egui::Color32;

    pub const VIEW: Color32 = Color32::from_rgb(10, 10, 12);
    pub const HEAD: Color32 = Color32::from_rgb(23, 23, 26);
    pub const PANEL: Color32 = Color32::from_rgb(23, 23, 26);
    pub const RAIL: Color32 = Color32::from_rgb(19, 19, 22);
    pub const TEXT: Color32 = Color32::from_rgb(240, 240, 242);
    pub const TEXT_DIM: Color32 = Color32::from_rgb(201, 201, 207);
    pub const TEXT_MUTE: Color32 = Color32::from_rgb(138, 138, 146);
    pub const TRACK: Color32 = Color32::from_rgb(92, 92, 100);
    pub const KNOB: Color32 = Color32::from_rgb(28, 28, 32);
    pub const KNOB_RING: Color32 = Color32::from_rgb(208, 208, 212);
    pub const ACCENT: Color32 = Color32::from_rgb(47, 123, 255);
    pub const LINE: Color32 = Color32::from_rgb(42, 42, 48);
    pub const CHIP: Color32 = Color32::from_rgb(35, 35, 39);
    pub const CHIP_HOVER: Color32 = Color32::from_rgb(45, 45, 51);
}

/// 右侧竖向工具轨的页面。
#[derive(Clone, Copy, PartialEq, Eq)]
enum ToolPage {
    Light,
    Color,
    Effects,
    Hsl,
    Curve,
    Grading,
    Detail,
    Mask,
    Crop,
    Lut,
    Preset,
}

const RAIL_ITEMS: [(ToolPage, &str); 11] = [
    (ToolPage::Light, "亮度"),
    (ToolPage::Color, "颜色"),
    (ToolPage::Effects, "效果"),
    (ToolPage::Hsl, "HSL"),
    (ToolPage::Curve, "曲线"),
    (ToolPage::Grading, "分级"),
    (ToolPage::Detail, "细节"),
    (ToolPage::Mask, "蒙版"),
    (ToolPage::Crop, "裁切"),
    (ToolPage::Lut, "LUT"),
    (ToolPage::Preset, "预设"),
];

const LIGHT_KEYS: &[(&str, &str)] = &[
    ("basic.exposure", "曝光度"),
    ("basic.contrast", "对比度"),
    ("basic.highlights", "高光"),
    ("basic.shadows", "阴影"),
    ("basic.whites", "白色色阶"),
    ("basic.blacks", "黑色色阶"),
];

const COLOR_KEYS: &[(&str, &str)] = &[
    ("basic.temp", "色温"),
    ("basic.tint", "色调"),
    ("basic.vibrance", "自然饱和度"),
    ("basic.saturation", "饱和度"),
];

const EFFECT_TABS: [&str; 3] = ["效果", "晕影", "颗粒"];

const EFFECT_KEYS: [&[(&str, &str)]; 3] = [
    &[
        ("basic.texture", "纹理"),
        ("basic.clarity", "清晰度"),
        ("basic.dehaze", "去朦胧"),
    ],
    &[
        ("effects.vignette_amount", "数量"),
        ("effects.vignette_midpoint", "中点"),
        ("effects.vignette_feather", "羽化"),
        ("effects.vignette_highlights", "高光保护"),
    ],
    &[
        ("effects.grain_amount", "数量"),
        ("effects.grain_size", "大小"),
        ("effects.grain_roughness", "粗糙度"),
    ],
];

const CURVE_KEYS: &[(&str, &str)] = &[
    ("curve.shadow", "阴影"),
    ("curve.dark", "暗调"),
    ("curve.light", "亮调"),
    ("curve.highlight", "高光"),
];

/// 曲线页的通道图标（前 4 个是点曲线，最后一个是参数曲线）。
const CURVE_CHANNELS: [(&str, eframe::egui::Color32); 4] = [
    ("RGB", eframe::egui::Color32::from_rgb(236, 236, 236)),
    ("红", eframe::egui::Color32::from_rgb(232, 72, 72)),
    ("绿", eframe::egui::Color32::from_rgb(96, 200, 96)),
    ("蓝", eframe::egui::Color32::from_rgb(84, 136, 236)),
];

/// 可导入的视频容器/编码（实际能解多少取决于 ffmpeg 构建）。
const VIDEO_EXTS: &[&str] = &[
    "mp4", "mov", "m4v", "mkv", "avi", "webm", "wmv", "flv", "ts", "mts", "m2ts", "mpg",
    "mpeg", "vob", "ogv", "3gp", "3g2", "mxf", "asf", "f4v", "rm", "rmvb", "divx", "dv",
    "gif", "heic",
];

const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"];

const GRADING_TABS: [&str; 4] = ["阴影", "中间调", "高光", "全局"];

const GRADING_KEYS: [&[(&str, &str)]; 4] = [
    &[
        ("grading.shadows.hue", "色相"),
        ("grading.shadows.saturation", "饱和度"),
        ("grading.shadows.luminance", "明度"),
    ],
    &[
        ("grading.midtones.hue", "色相"),
        ("grading.midtones.saturation", "饱和度"),
        ("grading.midtones.luminance", "明度"),
    ],
    &[
        ("grading.highlights.hue", "色相"),
        ("grading.highlights.saturation", "饱和度"),
        ("grading.highlights.luminance", "明度"),
    ],
    &[
        ("grading.global.hue", "色相"),
        ("grading.global.saturation", "饱和度"),
        ("grading.global.luminance", "明度"),
    ],
];

/// 颜色分级的四个色轮（下标与 GRADING_TABS 一致）。
const GRADING_ZONES: [&str; 4] = ["shadows", "midtones", "highlights", "global"];

const GRADING_EXTRA: &[(&str, &str)] = &[
    ("grading.blending", "混合"),
    ("grading.balance", "平衡"),
];

const DETAIL_KEYS: &[(&str, &str)] = &[
    ("detail.sharpen_amount", "锐化量"),
    ("detail.sharpen_radius", "锐化半径"),
    ("detail.sharpen_detail", "细节"),
    ("detail.sharpen_masking", "蒙版"),
    ("detail.noise_luminance", "明亮度降噪"),
    ("detail.noise_luminance_detail", "明亮度细节"),
    ("detail.noise_color", "颜色降噪"),
    ("detail.noise_color_detail", "颜色细节"),
];

/// HSL 的 8 个色带（与 chroma-color 的 Band 顺序一致）。
const BANDS: [(&str, &str, eframe::egui::Color32); 8] = [
    ("red", "红", eframe::egui::Color32::from_rgb(236, 48, 48)),
    ("orange", "橙", eframe::egui::Color32::from_rgb(243, 142, 42)),
    ("yellow", "黄", eframe::egui::Color32::from_rgb(240, 206, 46)),
    ("green", "绿", eframe::egui::Color32::from_rgb(112, 200, 72)),
    ("aqua", "浅绿", eframe::egui::Color32::from_rgb(56, 200, 198)),
    ("blue", "蓝", eframe::egui::Color32::from_rgb(58, 132, 232)),
    ("purple", "紫", eframe::egui::Color32::from_rgb(142, 92, 220)),
    ("magenta", "品红", eframe::egui::Color32::from_rgb(214, 58, 200)),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Menu {
    Open,
    Export,
    More,
}

/// 当前界面：项目首页 / 编辑器。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Screen {
    Home,
    Edit,
}

/// 预览直方图（64 档、按最大值归一化）。
struct Hist {
    bins: [[f32; 64]; 3],
}

struct ChromaApp {
    params: GradeParams,
    gpu: Option<Gpu>,
    use_gpu: bool,

    // 图片素材
    source: Option<Image>,
    preview: Option<Image>,
    img_path: Option<PathBuf>,
    img_tex: Option<eframe::egui::TextureHandle>,

    // 视频工程
    project: Project,
    caches: Vec<Option<ClipCache>>,
    decode_progress: Vec<Option<f32>>,
    decode_rx: Option<Receiver<DecodeMsg>>,
    /// 让正在跑的缓存解码尽快退出（播放开始时置位）。
    decode_cancel: Arc<AtomicBool>,
    /// 待解码任务：(片段下标, 入点, 出点)，范围可大于片段本身。
    pending_decode: Vec<(usize, f64, f64)>,
    selected: Option<usize>,
    /// 正在拖动的时间轴片段（按下时的抓取偏移）。
    timeline_drag: Option<TimelineDrag>,
    playhead: f64,
    playing: bool,
    /// 播放时的时间基准：(起播时刻, 起播时的播放头)。
    ///
    /// 播放头按真实墙钟推进，而不是累加每帧的帧间隔——帧间隔是经过平滑的估计值，
    /// 一旦某一帧掉到 30ms，累计出来的播放头就会落后真实时间，随后解码流里的帧
    /// 一堆积再被整段丢掉，看起来就是「一顿一顿」。
    play_clock: Option<(std::time::Instant, f64)>,
    /// 起播/重开流后等首帧：为真时播放头先不动，避免画面一起步就落后。
    play_wait_frame: bool,
    play_wait_t0: Option<std::time::Instant>,
    video_tex: Option<eframe::egui::TextureHandle>,
    video_tex_key: Option<PreviewKey>,
    /// 与 egui 共用的 wgpu 状态（有它才能把调色纹理直接交给 egui 采样）。
    wgpu_state: Option<eframe::egui_wgpu::RenderState>,
    /// 快速路径的预览纹理：egui 的纹理 id + 像素尺寸（尺寸变化时重新注册）。
    video_native: Option<(eframe::egui::TextureId, usize, usize)>,
    /// 播放时的流式解码状态；暂停时为 None（改走内存缓存）。
    play_stream: Option<PlayStream>,
    /// 提前起好的下一条解码流：快到片段末尾时准备，换片段时无缝接上。
    pending_stream: Option<PlayStream>,
    /// 上屏帧的项目时间（秒）。播放中只允许前进：解码启动期间的缓冲帧
    /// 早于当前播放头，直接上屏就会「回帧」，这里统一拦掉。
    last_frame_time: Option<f64>,
    /// 播放时上屏的最后一帧，暂停后先复用，避免按低帧率缓存取帧导致画面回跳。
    held_frame: Option<HeldFrame>,
    /// 硬解是否可用；某次硬解失败后置 false，后续直接走软解。
    hw_decode_ok: Arc<AtomicBool>,
    /// 正在拖时间轴，期间不重开解码流。
    scrubbing: bool,

    // 预览音频
    /// 音频输出流（保持存活，否则声音会断）。
    audio_out: Option<rodio::OutputStream>,
    audio_handle: Option<rodio::OutputStreamHandle>,
    audio_sink: Option<rodio::Sink>,
    /// 正在后台启动的音频解码（ffmpeg 起进程要几十毫秒，放界面线程上会卡一帧）。
    pending_audio: Option<PendingAudio>,
    /// 当前正在播音频的片段下标。
    audio_clip: Option<usize>,
    /// 上次启动音频时的播放头位置，用来发现跳转/拖动。
    audio_pos: f64,
    /// 上次重启音频的时刻，拖动时限制重启频率。
    audio_started: Option<std::time::Instant>,
    /// 预览音量（0–1）。
    audio_volume: f32,

    // 导出
    export_rx: Option<Receiver<ExportMsg>>,
    export_progress: f32,
    export_text: String,
    export_open: bool,
    export_cfg: chroma_media::ExportSettings,

    // 界面状态
    page: ToolPage,
    hsl_band: usize,
    effect_tab: usize,
    grading_tab: usize,
    curve_channel: usize,
    /// 蒙版页当前选中的局部调整。
    mask_sel: usize,
    /// 已载入的 LUT 数据（路径与强度在 `params.lut` 里）。
    lut: Option<chroma_color::lut::Lut>,
    /// 当前色彩设置对应的 OCIO 管线；克隆只复制内部的 Arc，很便宜。
    color_pipe: ColorPipeline,
    /// 与 `color_pipe` 配套的设置，用来判断是否需要重建。
    color_key: ColorSettings,
    /// 图片源当前是按哪个输入空间解码的。
    img_input: String,
    menu: Option<Menu>,
    menu_pos: eframe::egui::Pos2,
    /// 切页动画进度（0–1），驱动参数面板淡入上移。
    page_anim: f32,
    /// 上一帧显示的页面，用来判断是否发生了切换。
    page_seen: ToolPage,
    /// 预览缩放倍数，1.0 为适配窗口。
    zoom: f32,
    /// 缩放后的平移量（像素）。
    pan: eframe::egui::Vec2,
    hist: Option<Hist>,
    styled: bool,

    status: String,
    dirty: bool,
    /// 撤销/重做：每个元素是一份「已提交」的时间轴 + 调色参数。
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
    /// 启动时命令行传入的素材，首帧再打开（那时才拿得到 egui 上下文）。
    pending_open: Option<PathBuf>,

    // 项目与素材库
    screen: Screen,
    /// 当前项目在数据目录里的 id（None = 还没落到磁盘）。
    project_id: Option<String>,
    project_name: String,
    /// 本项目的素材库：导入过的媒体路径（去重，按导入顺序）。
    media: Vec<String>,
    /// 预设素材库（`%APPDATA%\Chroma\presets` 扫描结果）。
    presets: Vec<SavedPreset>,
    /// 首页新建项目的名称输入。
    new_project_name: String,
    /// 首页等待二次确认删除的项目 id。
    pending_delete: Option<String>,
}

/// 撤销快照：只存会改动的部分，`Project.params` 单独由 `params` 负责。
#[derive(Clone)]
struct Snapshot {
    clips: Vec<Clip>,
    width: u32,
    height: u32,
    fps: f64,
    params: GradeParams,
}

impl Snapshot {
    fn new(project: &Project, params: &GradeParams) -> Self {
        Self {
            clips: project.clips.clone(),
            width: project.width,
            height: project.height,
            fps: project.fps,
            params: params.clone(),
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.fps == other.fps
            && self.params == other.params
            && self.clips == other.clips
    }
}

impl ChromaApp {
    fn new(
        initial: Option<PathBuf>,
        wgpu_state: Option<eframe::egui_wgpu::RenderState>,
    ) -> Self {
        // 与 egui 共用同一个 wgpu 设备：预览帧调完色留在显存里直接上屏，
        // 不用每帧「回读 CPU → 转 Color32 → 再上传」。没有共享设备时退回独立设备，
        // 行为与以前一致（回读后走 egui 的普通纹理）。
        let gpu = match &wgpu_state {
            Some(state) => Gpu::from_device(state.device.clone(), state.queue.clone()),
            None => Gpu::new(),
        };
        let mut status = match &gpu {
            Ok(_) => "GPU 后端已就绪".to_string(),
            Err(e) => format!("GPU 不可用，回退 CPU：{e}"),
        };
        if !chroma_media::available() {
            status.push_str("　·　未找到 ffmpeg，视频功能不可用");
        }
        status.push_str("　·　左侧调色对图片和视频预览同时生效");
        let mut app = Self {
            params: GradeParams::default(),
            use_gpu: gpu.is_ok(),
            gpu: gpu.ok(),
            source: None,
            preview: None,
            img_path: None,
            img_tex: None,
            project: Project::default(),
            caches: Vec::new(),
            decode_progress: Vec::new(),
            decode_rx: None,
            decode_cancel: Arc::new(AtomicBool::new(false)),
            pending_decode: Vec::new(),
            selected: None,
            timeline_drag: None,
            playhead: 0.0,
            playing: false,
            play_clock: None,
            play_wait_frame: false,
            play_wait_t0: None,
            video_tex: None,
            video_tex_key: None,
            wgpu_state: wgpu_state.clone(),
            video_native: None,
            play_stream: None,
            pending_stream: None,
            last_frame_time: None,
            held_frame: None,
            hw_decode_ok: Arc::new(AtomicBool::new(true)),
            scrubbing: false,
            audio_out: None,
            audio_handle: None,
            audio_sink: None,
            pending_audio: None,
            audio_clip: None,
            audio_pos: 0.0,
            audio_started: None,
            audio_volume: 1.0,
            export_rx: None,
            export_progress: 0.0,
            export_text: String::new(),
            export_open: false,
            export_cfg: chroma_media::ExportSettings::default(),
            page: ToolPage::Light,
            hsl_band: 0,
            effect_tab: 0,
            grading_tab: 0,
            curve_channel: 0,
            mask_sel: 0,
            lut: None,
            color_pipe: ColorPipeline::new(&ColorSettings::default()),
            color_key: ColorSettings::default(),
            img_input: ColorSettings::default().input,
            menu: None,
            menu_pos: eframe::egui::Pos2::ZERO,
            page_anim: 1.0,
            page_seen: ToolPage::Light,
            zoom: 1.0,
            pan: eframe::egui::Vec2::ZERO,
            hist: None,
            styled: false,
            status,
            dirty: false,
            pending_open: None,
            undo: vec![Snapshot::new(&Project::default(), &GradeParams::default())],
            redo: Vec::new(),
            screen: Screen::Home,
            project_id: None,
            project_name: String::new(),
            media: Vec::new(),
            presets: store::list_presets(),
            new_project_name: String::new(),
            pending_delete: None,
        };
        // 把素材拖到 exe 上启动：自动新建一个同名项目再导入。
        if let Some(path) = initial {
            let name = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "未命名项目".to_string());
            if let Ok(id) = store::new_project(&name) {
                app.project_id = Some(id);
                app.project_name = name;
            }
            app.screen = Screen::Edit;
            app.pending_open = Some(path);
        }
        // 预热音频输出：第一次点播放时才建 OutputStream 会把那一帧拖慢一百多毫秒。
        // 这里失败就维持原来的状态文案，不打扰用户。
        let keep = app.status.clone();
        if !app.ensure_audio() {
            app.status = keep;
        }
        app
    }

    fn has_video(&self) -> bool {
        !self.project.clips.is_empty()
    }

    /// 按倍数缩放预览（Ctrl+= / Ctrl+-）。
    fn zoom_by(&mut self, factor: f32) {
        self.zoom = (self.zoom * factor).clamp(0.1, 8.0);
        if self.zoom <= 1.0 {
            self.pan = eframe::egui::Vec2::ZERO;
        }
    }

    /// 回到「适配窗口」（Ctrl+0 / 双击预览）。
    fn reset_view(&mut self) {
        self.zoom = 1.0;
        self.pan = eframe::egui::Vec2::ZERO;
    }

    /// 全局快捷键：预览缩放、打开菜单、保存工程、导出、关闭弹层。
    fn handle_shortcuts(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;
        if ctx.wants_keyboard_input() {
            return;
        }
        let (zoom_in, zoom_out, zoom_reset, open, save, export, export_frame, undo, redo, close) =
            ctx.input(|i| {
                let ctrl = i.modifiers.ctrl || i.modifiers.command;
                let shift = i.modifiers.shift;
                (
                    ctrl && (i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals)),
                    ctrl && i.key_pressed(egui::Key::Minus),
                    ctrl && i.key_pressed(egui::Key::Num0),
                    ctrl && i.key_pressed(egui::Key::O),
                    ctrl && !shift && i.key_pressed(egui::Key::S),
                    ctrl && !shift && i.key_pressed(egui::Key::E),
                    ctrl && shift && i.key_pressed(egui::Key::E),
                    ctrl && !shift && i.key_pressed(egui::Key::Z),
                    ctrl && (shift && i.key_pressed(egui::Key::Z) || i.key_pressed(egui::Key::Y)),
                    i.key_pressed(egui::Key::Escape),
                )
            });
        if zoom_in {
            self.zoom_by(1.25);
        }
        if zoom_out {
            self.zoom_by(0.8);
        }
        if zoom_reset {
            self.reset_view();
        }
        if open {
            self.menu = Some(Menu::Open);
            self.menu_pos = egui::pos2(30.0, 56.0);
        }
        if save {
            self.save_project();
        }
        if export {
            self.export_open = true;
        }
        if export_frame {
            self.save_frame_image();
        }
        if undo {
            self.undo_step(ctx);
        }
        if redo {
            self.redo_step(ctx);
        }
        if close {
            self.menu = None;
            self.export_open = false;
        }
    }

    // ---------- 图片 ----------

    fn open_image(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("图片", IMAGE_EXTS)
            .pick_file()
        else {
            return;
        };
        self.load_image_path(path);
    }

    fn load_image_path(&mut self, path: PathBuf) {
        // 输入空间描述的是素材本身（例如 Log 编码），换图时保留。
        let color = self.params.color.clone();
        match load_image_pair(&path, &color) {
            Ok((full, preview)) => {
                self.source = Some(full);
                self.preview = Some(preview);
                self.img_path = Some(path.clone());
                self.params = GradeParams::default();
                self.params.color = color;
                self.img_input = self.params.color.input.clone();
                self.img_tex = None;
                self.dirty = true;
                self.reset_view();
                // 图片与视频工程互斥，避免预览区语义混乱。
                self.clear_video();
                self.reset_undo();
                self.status = format!("已打开 {}", path.display());
            }
            Err(e) => self.status = e,
        }
    }

    /// 当前图片按新的输入空间重新解码（调色参数保持不变）。
    fn reload_image_source(&mut self) {
        let Some(path) = self.img_path.clone() else {
            return;
        };
        match load_image_pair(&path, &self.params.color) {
            Ok((full, preview)) => {
                self.source = Some(full);
                self.preview = Some(preview);
                self.img_tex = None;
                self.dirty = true;
            }
            Err(e) => self.status = e,
        }
        self.img_input = self.params.color.input.clone();
    }

    fn clear_video(&mut self) {
        self.project.clips.clear();
        self.caches.clear();
        self.decode_progress.clear();
        self.pending_decode.clear();
        self.selected = None;
        self.playhead = 0.0;
        self.playing = false;
        self.play_stream = None;
        self.pending_stream = None;
        self.last_frame_time = None;
        self.stop_audio();
        self.clear_video_preview();
        self.hist = None;
    }

    fn save_frame_image(&mut self) {
        let (Some(src), Some(path)) = (&self.source, &self.img_path) else {
            self.status = "请先打开一张图片".to_string();
            return;
        };
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "output".to_string());
        let Some(out_path) = rfd::FileDialog::new()
            .set_file_name(format!("{stem}-graded.png"))
            .add_filter("PNG 16bit 无损", &["png"])
            .add_filter("TIFF 16bit 无损", &["tif", "tiff"])
            .add_filter("JPEG 高质量（有损）", &["jpg", "jpeg"])
            .save_file()
        else {
            return;
        };

        let img = render_image(
            &src,
            &self.params,
            &self.gpu,
            self.use_gpu,
            None,
            self.lut.as_ref(),
        );
        let (w, h) = (img.width as u32, img.height as u32);
        let ext = out_path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_else(|| "png".to_string());

        // PNG/TIFF 走 16bit，避免 8bit 量化；JPEG 只能 8bit（有损，仅作分享）。
        // 静态图与视频导出一致：显示端固定 sRGB，显示器/视图只影响预览。
        let pipe = ColorPipeline::new(&self.params.color.for_export());
        let result = if ext == "jpg" || ext == "jpeg" {
            let mut rgb = Vec::new();
            pipe.to_rgb8(&img, &mut rgb);
            match std::fs::File::create(&out_path) {
                Ok(file) => image::codecs::jpeg::JpegEncoder::new_with_quality(
                    std::io::BufWriter::new(file),
                    95,
                )
                .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
                .map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            }
        } else {
            let mut px = Vec::new();
            pipe.to_rgb16(&img, &mut px);
            match image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(w, h, px) {
                Some(buf) => buf.save(&out_path).map_err(|e| e.to_string()),
                None => Err("像素尺寸不匹配".to_string()),
            }
        };
        match result {
            Ok(()) => self.status = format!("已导出 {}", out_path.display()),
            Err(e) => self.status = format!("导出失败：{e}"),
        }
    }

    // ---------- 视频 ----------

    fn import_videos(&mut self, ctx: &eframe::egui::Context) {
        if !chroma_media::available() {
            self.status = "未找到 ffmpeg / ffprobe，请把它们放到程序同级的 tools 目录".to_string();
            return;
        }
        let mut all: Vec<&str> = VIDEO_EXTS.to_vec();
        all.extend_from_slice(IMAGE_EXTS);
        let Some(paths) = rfd::FileDialog::new()
            .add_filter("所有支持的媒体", &all)
            .add_filter("视频", VIDEO_EXTS)
            .add_filter("图片", IMAGE_EXTS)
            .pick_files()
        else {
            return;
        };
        if paths.is_empty() {
            return;
        }
        self.add_video_paths(ctx, paths);
    }

    /// 打开一个素材：图片进调色，视频进时间轴。
    fn open_path(&mut self, ctx: &eframe::egui::Context, path: &Path) {
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if IMAGE_EXTS.contains(&ext.as_str()) {
            self.load_image_path(path.to_path_buf());
        } else {
            self.add_video_paths(ctx, vec![path.to_path_buf()]);
        }
    }

    fn add_video_paths(&mut self, ctx: &eframe::egui::Context, paths: Vec<PathBuf>) {
        if !chroma_media::available() {
            self.status = "未找到 ffmpeg / ffprobe，请把它们放到程序同级的 tools 目录".to_string();
            return;
        }

        let mut added = Vec::new();
        let mut errors = Vec::new();
        for path in paths {
            match chroma_media::probe(&path) {
                Ok(info) if info.duration > 0.05 => {
                    let clip = Clip {
                        path: path.to_string_lossy().to_string(),
                        in_s: 0.0,
                        out_s: info.duration,
                        src_duration: info.duration,
                        width: info.width,
                        height: info.height,
                        fps: info.fps,
                        has_audio: info.has_audio,
                        track: 0,
                        start_s: 0.0,
                    };
                    added.push(clip);
                }
                Ok(_) => errors.push(format!("{}：时长为 0", path.display())),
                Err(e) => errors.push(format!("{}：{e}", path.display())),
            }
        }
        if added.is_empty() {
            self.status = errors.join("；");
            return;
        }

        if self.project.clips.is_empty() {
            if let Some(first) = added.first() {
                self.project.width = (first.width & !1).max(16);
                self.project.height = (first.height & !1).max(16);
                self.project.fps = first.fps.clamp(1.0, 240.0);
            }
        }
        // 导入视频后图片素材让位。
        self.source = None;
        self.preview = None;
        self.img_path = None;
        self.img_tex = None;

        let first_new = self.project.clips.len();
        let count = added.len();
        for clip in &added {
            if !self.media.contains(&clip.path) {
                self.media.push(clip.path.clone());
            }
        }
        // 新片段依次接在当前 V1 末尾，保持「导入即顺序拼接」的老手感。
        let mut cursor = self
            .project
            .clips
            .iter()
            .filter(|c| c.track == 0)
            .map(|c| c.end_s())
            .fold(0.0f64, f64::max);
        for clip in &mut added {
            clip.track = 0;
            clip.start_s = cursor;
            cursor += clip.duration();
        }
        self.project.clips.extend(added);
        self.caches.resize(self.project.clips.len(), None);
        self.decode_progress.resize(self.project.clips.len(), None);
        self.selected = Some(first_new);
        self.playhead = self.project.clip_start(first_new);
        self.video_tex_key = None;
        self.reset_view();

        let indices: Vec<usize> = (first_new..first_new + count).collect();
        self.start_decode(ctx, indices);
        self.autosave();

        let mut msg = format!("已导入 {count} 个片段");
        if !errors.is_empty() {
            msg.push_str(&format!("，{} 个失败", errors.len()));
        }
        self.status = msg;
    }

    /// 当前色彩设置对应的 OCIO 管线；设置变了就重建（处理器创建不算便宜，别每帧建）。
    fn color_pipeline(&mut self) -> ColorPipeline {
        if self.color_key != self.params.color {
            self.color_key = self.params.color.clone();
            self.color_pipe = ColorPipeline::new(&self.color_key);
        }
        self.color_pipe.clone()
    }

    /// 预览能否走 GPU 8bit 快路径：没有几何变换，
    /// 局部蒙版在 GPU 支持下（线性/径向/画笔且数量不超限），
    /// 且色彩管理是默认的 sRGB 直通（否则必须走 CPU 的 OCIO 解码/编码）。
    ///
    /// 胶片 LUT 已经在 shader 里实现，加载 LUT 不再掉出快路径；
    /// 若 LUT 路径已设置但还没载入，这一帧本来也不会叠加 LUT，仍可走 GPU。
    fn fast_preview_ok(&self) -> bool {
        self.use_gpu
            && self.params.geometry.is_identity()
            && self.params.color.is_identity()
            && (self.params.lut.is_identity() || self.lut.is_some())
            && chroma_gpu::locals_supported(&self.params)
            // 锐化/降噪还没上 GPU，有值时必须回退 CPU 管线。
            && chroma_gpu::detail_supported(&self.params)
    }

    fn preview_long_edge(&self) -> u32 {
        if self.fast_preview_ok() {
            VIDEO_PREVIEW_MAX
        } else {
            VIDEO_PREVIEW_CPU_MAX
        }
    }

    /// 为一个片段算出预览缓存的尺寸与帧率。
    fn preview_geometry(&self, clip: &Clip) -> ((u32, u32), f64) {
        let size = chroma_media::preview_size(clip.width, clip.height, self.preview_long_edge());
        let dur = clip.duration().max(0.01);
        // 分辨率固定，帧率按内存预算降低：宁可变粗也不能把内存吃满。
        let frame_bytes = (size.0 as f64 * size.1 as f64 * 3.0).max(1.0);
        let by_bytes = (MAX_PREVIEW_BYTES / (frame_bytes * dur)).clamp(2.0, 24.0);
        let fps = clip.fps.clamp(5.0, 24.0).min(by_bytes).max(2.0);
        (size, fps)
    }

    /// 后台解码指定片段（同一时刻只跑一条解码线程）。
    fn start_decode(&mut self, ctx: &eframe::egui::Context, indices: Vec<usize>) {
        let jobs: Vec<(usize, f64, f64)> = indices
            .iter()
            .filter_map(|&i| self.project.clips.get(i).map(|c| (i, c.in_s, c.out_s)))
            .collect();
        self.start_decode_jobs(ctx, jobs);
    }

    /// 按 (片段下标, 入点, 出点) 排解码；范围可以比片段本身大，
    /// 这样分割时一次解码就能同时喂饱两段。
    fn start_decode_jobs(&mut self, ctx: &eframe::egui::Context, jobs: Vec<(usize, f64, f64)>) {
        let prepared: Vec<(String, f64, f64, (u32, u32), f64)> = jobs
            .iter()
            .filter_map(|&(i, in_s, out_s)| {
                let clip = self.project.clips.get(i)?;
                let mut range = clip.clone();
                range.in_s = in_s;
                range.out_s = out_s;
                let (size, fps) = self.preview_geometry(&range);
                Some((clip.path.clone(), in_s.max(0.0), out_s, size, fps))
            })
            .collect();
        if prepared.is_empty() {
            return;
        }

        self.caches.resize(self.project.clips.len(), None);
        self.decode_progress.resize(self.project.clips.len(), None);
        for (i, ..) in &jobs {
            if let Some(slot) = self.caches.get_mut(*i) {
                *slot = None;
            }
            if let Some(slot) = self.decode_progress.get_mut(*i) {
                *slot = Some(0.0);
            }
        }

        let (tx, rx) = channel();
        self.decode_rx = Some(rx);
        let cancel = Arc::new(AtomicBool::new(false));
        self.decode_cancel = cancel.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            for (path, in_s, out_s, size, fps) in prepared {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let tx_p = tx.clone();
                let key = path.clone();
                let label = Path::new(&path)
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| path.clone());
                let result = chroma_media::decode_clip(
                    Path::new(&path),
                    in_s,
                    out_s,
                    size,
                    fps,
                    &cancel,
                    |p| {
                        let _ = tx_p.send(DecodeMsg::Progress(key.clone(), p));
                    },
                );
                // 被取消（用户开播了）或接收端已经没了：这一段和后面的都别解了，
                // 调用方会把没缓存的片段重新排进队列，暂停后再解。
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let msg = match result {
                    Ok(frames) => DecodeMsg::Done(
                        path,
                        ClipCache {
                            w: size.0 as usize,
                            h: size.1 as usize,
                            fps,
                            base_in: in_s,
                            frames: Arc::new(frames),
                        },
                    ),
                    Err(e) => DecodeMsg::Failed(path, format!("{label}：{e}")),
                };
                if tx.send(msg).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
        });
    }

    /// 停掉后台的预览缓存解码，把还没缓存的片段退回待解码队列。
    ///
    /// 缓存解码要占满一个核（1080p60 素材上实测），和播放解码同时跑会把播放流
    /// 压到 40fps 以下：画面卡在某一帧，播放头却按墙钟继续走。所以一开播就让路，
    /// 暂停后再接着解（[`Self::start_decode_jobs`] 的调用方会重排这些片段）。
    fn cancel_decode_jobs(&mut self) {
        if self.decode_rx.take().is_none() {
            return;
        }
        self.decode_cancel.store(true, Ordering::Relaxed);
        self.decode_cancel = Arc::new(AtomicBool::new(false));
        for i in 0..self.project.clips.len() {
            let missing = self.caches.get(i).map_or(true, |c| c.is_none());
            if !missing {
                continue;
            }
            if let Some(slot) = self.decode_progress.get_mut(i) {
                *slot = None;
            }
            if !self.pending_decode.iter().any(|(j, ..)| *j == i) {
                if let Some(c) = self.project.clips.get(i) {
                    self.pending_decode.push((i, c.in_s, c.out_s));
                }
            }
        }
    }

    fn poll_decode(&mut self, ctx: &eframe::egui::Context) {
        let mut msgs = Vec::new();
        let mut disconnected = false;
        if let Some(rx) = &self.decode_rx {
            loop {
                match rx.try_recv() {
                    Ok(m) => msgs.push(m),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if msgs.is_empty() && !disconnected {
            return;
        }

        for msg in msgs {
            match msg {
                DecodeMsg::Progress(path, p) => {
                    for (i, clip) in self.project.clips.iter().enumerate() {
                        // 已有缓存的片段不再显示进度条（同一素材可能被多段共用）。
                        let empty = self.caches.get(i).map_or(true, |c| c.is_none());
                        if clip.path == path && empty {
                            if let Some(slot) = self.decode_progress.get_mut(i) {
                                *slot = Some(p);
                            }
                        }
                    }
                }
                DecodeMsg::Done(path, cache) => {
                    let span = cache.frames.len() as f64 / cache.fps.max(1.0);
                    // 同一素材、范围被缓存覆盖的片段都直接复用：
                    // 分割后的两段共用一份帧，后续裁剪也不用重新解码。
                    for (i, clip) in self.project.clips.iter().enumerate() {
                        if clip.path != path
                            || clip.in_s + 1e-3 < cache.base_in
                            || clip.out_s > cache.base_in + span + 1e-3
                        {
                            continue;
                        }
                        if i < self.caches.len() {
                            self.caches[i] = Some(cache.clone());
                            self.decode_progress[i] = Some(1.0);
                        }
                    }
                    self.video_tex_key = None;
                }
                DecodeMsg::Failed(path, e) => {
                    for (i, clip) in self.project.clips.iter().enumerate() {
                        if clip.path == path {
                            if let Some(slot) = self.decode_progress.get_mut(i) {
                                *slot = None;
                            }
                        }
                    }
                    self.status = format!("解码失败：{e}");
                }
            }
        }
        if disconnected {
            self.decode_rx = None;
        }
        ctx.request_repaint();
    }

    fn split_at_playhead(&mut self, _ctx: &eframe::egui::Context) {
        let playhead = self.playhead;
        let new_index = match self.project.split_at(playhead) {
            Ok(i) => i,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let left = new_index - 1;
        // 分割只是把同一份缓存换两个起点：两段共享已解码的帧，不再各解一遍。
        let cache = self.caches.get(left).cloned().flatten();
        let progress = self.decode_progress.get(left).copied().flatten();
        self.caches.insert(new_index, cache.clone());
        self.decode_progress.insert(new_index, progress);
        self.caches.resize(self.project.clips.len(), None);
        self.decode_progress.resize(self.project.clips.len(), None);
        // 插入片段后，后面的待解码下标整体后移一位。
        for (i, ..) in self.pending_decode.iter_mut() {
            if *i >= new_index {
                *i += 1;
            }
        }
        self.video_tex_key = None;
        self.pending_stream = None;
        self.selected = Some(left);
        if cache.is_none() {
            // 还没有缓存（多半仍在解码）：按两段合起来的范围补一次解码。
            // 入点必须用左半段的素材入点，不能用全局播放头（多片段时时间基准不同）。
            let left_in = self
                .project
                .clips
                .get(left)
                .map(|c| c.in_s)
                .unwrap_or(0.0);
            if let Some(out_s) = self.project.clips.get(new_index).map(|c| c.out_s) {
                self.pending_decode.push((left, left_in, out_s));
            }
        }
        self.status = format!("已在 {} 处分割", fmt_time(playhead));
    }

    fn delete_selected(&mut self) {
        let Some(i) = self.selected else {
            return;
        };
        if i >= self.project.clips.len() {
            return;
        }
        self.project.clips.remove(i);
        if i < self.caches.len() {
            self.caches.remove(i);
            self.decode_progress.remove(i);
        }
        // 待解码任务跟着下标一起挪，指向已删片段的任务直接丢弃。
        self.pending_decode.retain(|(j, ..)| *j != i);
        for (j, ..) in self.pending_decode.iter_mut() {
            if *j > i {
                *j -= 1;
            }
        }
        // 保留当前纹理：清成黑屏反而多一次闪烁，下一帧会立刻重画。
        self.video_tex_key = None;
        self.play_stream = None;
        self.pending_stream = None;
        self.last_frame_time = None;
        self.stop_audio();
        let total = self.project.total_duration();
        self.playhead = self.playhead.min(total);
        self.selected = if self.project.clips.is_empty() {
            None
        } else {
            Some(i.min(self.project.clips.len() - 1))
        };
        self.status = "已删除片段".to_string();
    }

    fn step_frame(&mut self, dir: i32) {
        let Some((index, _)) = self.project.top_clip_at(self.playhead) else {
            return;
        };
        let fps = self
            .project
            .clips
            .get(index)
            .map(|c| c.fps.clamp(1.0, 240.0))
            .unwrap_or(30.0);
        let total = self.project.total_duration();
        self.playhead = (self.playhead + dir as f64 / fps).clamp(0.0, total);
        self.playing = false;
        // 逐帧可以往回走，守卫要跟着重置，否则下次播放会被旧时间点卡住。
        self.reset_play_position();
    }

    /// 确保当前播放头位置有可显示的纹理。
    fn ensure_video_frame(&mut self, ctx: &eframe::egui::Context) {
        // 播放到结尾时 top_clip_at 会返回 None，这里把时间往回挪一点，停在最后一帧。
        let total = self.project.total_duration();
        let t = self.playhead.min((total - 1e-3).max(0.0));
        let Some((index, local)) = self.project.top_clip_at(t) else {
            return;
        };
        // 播放刚停下时，优先复用刚上屏的那一帧：缓存帧率可能只有几 fps，
        // 按缓存取帧会取到更早的时间点，画面就「往回跳一下」。
        // 播放头离开这一帧（拖动/逐帧/跨片段）后自然退回缓存路径。
        if let Some(held) = self.held_frame.as_ref() {
            if held.index == index {
                let src_fps = self
                    .project
                    .clips
                    .get(index)
                    .map(|c| c.fps)
                    .unwrap_or(30.0)
                    .max(1.0);
                // 播放头可能比这一帧的起点略早（片尾会夹到 total-1e-3），
                // 允许一帧的误差，避免恰好卡在边界上又退回缓存。
                let span = 1.0 / src_fps;
                if t + span >= held.time && t < held.time + span + 1e-6 {
                    if self.video_tex_key != Some(PreviewKey::Held(index)) {
                        let (bytes, w, h, time) = (held.bytes.clone(), held.w, held.h, held.time);
                        self.present_frame(ctx, bytes.as_slice(), w, h, Some(time));
                        self.video_tex_key = Some(PreviewKey::Held(index));
                    }
                    return;
                }
            }
        }
        // 缓存暂时缺失（刚分割、正在补解码）时保留上一帧画面，不要清成黑屏。
        let Some(cache) = self.caches.get(index).and_then(|c| c.clone()) else {
            return;
        };
        if cache.frames.is_empty() {
            return;
        }
        let fps = cache.fps.max(1.0);
        let clip_in = self.project.clips.get(index).map(|c| c.in_s).unwrap_or(0.0);
        // 缓存可能比片段本身宽（分割后两段共用），按素材时间换算帧号。
        let src_time = clip_in + local;
        let frame_index = ((((src_time - cache.base_in) * fps).floor()).max(0.0) as usize)
            .min(cache.frames.len() - 1);
        if self.video_tex_key == Some(PreviewKey::Cache(index, frame_index)) {
            return;
        }

        let (w, h) = (cache.w, cache.h);
        // 时间节点蒙版按项目时间判断当前帧是否在区间内。
        let frame_src_time = cache.base_in + frame_index as f64 / fps;
        let gtime = self.project.clip_start(index) + (frame_src_time - clip_in).max(0.0);
        self.present_frame(ctx, &cache.frames[frame_index], w, h, Some(gtime));
        // 被守卫拦下的帧也不会再变得有效（播放只许前进），一并记下，
        // 免得同一个过期帧每个界面帧都重新渲染一次。
        self.video_tex_key = Some(PreviewKey::Cache(index, frame_index));
    }

    /// 快速路径：调完色的帧留在显存里，注册成 egui 纹理直接采样。
    ///
    /// 返回 false 表示没有共享的 wgpu 设备或 GPU 出错，调用方回退到回读路径。
    fn present_native_frame(
        &mut self,
        ctx: &eframe::egui::Context,
        bytes: &[u8],
        w: usize,
        h: usize,
        time: Option<f64>,
    ) -> bool {
        let (Some(state), Some(gpu)) = (self.wgpu_state.clone(), self.gpu.as_ref()) else {
            return false;
        };
        let tex = match gpu.grade_preview_texture(
            bytes,
            w,
            h,
            &self.params,
            time,
            self.lut.as_ref(),
        ) {
            Ok(t) => t,
            // 这一帧画不出来（比如显存不够），让调用方走回读 / CPU 路径。
            Err(_) => return false,
        };
        // 尺寸没变就还是同一块纹理、同一个 id，这一帧已经画进去，等 egui 采样即可。
        if self.video_native.map(|(_, nw, nh)| (nw, nh)) != Some((w, h)) {
            // 纹理里存的是 sRGB 原值，注册给 egui 时必须用 sRGB 视图，
            // 让硬件在采样时解到线性光；否则 egui 会把 sRGB 值当线性再提亮一次。
            let view = tex.create_view(&wgpu::TextureViewDescriptor {
                format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                ..Default::default()
            });
            let id = state.renderer.write().register_native_texture(
                &state.device,
                &view,
                wgpu::FilterMode::Linear,
            );
            if let Some((old, _, _)) = self.video_native.take() {
                state.renderer.write().free_texture(&old);
            }
            self.video_native = Some((id, w, h));
            // 画面改由显存纹理提供，CPU 侧那张不再参与显示。
            self.video_tex = None;
            self.video_tex_key = None;
            ctx.request_repaint();
        }
        true
    }

    /// 一帧 RGB 调色后上传成预览纹理（缓存取帧和流式播放共用）。
    ///
    /// 返回 false 表示这一帧比上次上屏的更早，被「只许前进」的守卫拦下了。
    fn present_frame(
        &mut self,
        ctx: &eframe::egui::Context,
        bytes: &[u8],
        w: usize,
        h: usize,
        time: Option<f64>,
    ) -> bool {
        // 播放中画面只许前进：流式解码刚重启时管道里可能还留着更早的帧、
        // 缓存顶帧也可能比解码流新，直接上屏就会看到「回帧」。
        // 所有上屏路径都经过这里，统一在这一处拦；用户拖动播放头时除外。
        if let Some(t) = time {
            if self.playing && !self.scrubbing {
                if let Some(prev) = self.last_frame_time {
                    if t + 1.0e-4 < prev {
                        return false;
                    }
                }
                self.last_frame_time = Some(t);
            }
        }
        // GPU 快路径：GPU 能直接算完这组参数（含胶片 LUT，无几何和 OCIO 改动，
        // 蒙版类型也都支持）时，直接让它吃 8bit 帧再吐 8bit，
        // 省掉 CPU 侧的线性化、编码和 RGB→RGBA 扩张（1280 长边一帧要上百毫秒）。
        let fast_ok = self.fast_preview_ok();
        if fast_ok {
            // 首选：与 egui 共用 wgpu 设备，调色结果留在显存里直接采样上屏，
            // 连「回读 → Color32 → 再上传纹理」这一圈都省了。
            let native = self.present_native_frame(ctx, bytes, w, h, time);
            if native {
                // 直方图要像素才画得出来；播放中不读回显存（会卡住等 GPU），
                // 停在暂停的那一帧上，暂停后按下一次上屏刷新。
                if !self.playing {
                    if let Some(gpu) = self.gpu.as_ref() {
                        if let Ok(rgba) = gpu.read_preview(w, h) {
                            self.hist = Some(histogram_rgba8(&rgba));
                        }
                    }
                }
                return true;
            }
        }
        // 走到这里说明这一帧画在了 CPU 纹理上（有 LUT/蒙版/几何，或快速路径出错）：
        // 显存纹理先让位，否则画面会一直停在上一帧快速路径的结果上。
        self.drop_native_id();
        let fast = if fast_ok {
            self.gpu.as_ref().and_then(|g| {
                g.grade_preview(bytes, w, h, &self.params, time, self.lut.as_ref())
                    .ok()
            })
        } else {
            None
        };
        if let Some(rgba) = fast {
            // 直方图只在暂停时算：播放中每帧扫一遍像素纯属浪费，还会挤占预览帧时。
            if !self.playing {
                self.hist = Some(histogram_rgba8(&rgba));
            }
            // 回读的 RGBA 直接转成像素，省掉 from_rgba_unmultiplied 的逐像素反预乘。
            let color = eframe::egui::ColorImage {
                size: [w, h],
                pixels: rgba
                    .chunks_exact(4)
                    .map(|p| {
                        eframe::egui::Color32::from_rgba_premultiplied(p[0], p[1], p[2], p[3])
                    })
                    .collect(),
            };
            match &mut self.video_tex {
                // 复用同一张贴图，避免每帧重建 GPU 纹理。
                Some(tex) => tex.set(color, eframe::egui::TextureOptions::LINEAR),
                None => {
                    self.video_tex = Some(ctx.load_texture(
                        "video-frame",
                        color,
                        eframe::egui::TextureOptions::LINEAR,
                    ))
                }
            }
            return true;
        }

        // 输入空间 → 线性工作空间交给 OCIO（默认 sRGB 时就是原来的查表解码）。
        let pipe = self.color_pipeline();
        let src = pipe.decode(bytes, w, h);
        let img = render_image(
            &src,
            &self.params,
            &self.gpu,
            self.use_gpu,
            time,
            self.lut.as_ref(),
        );
        // 播放中跳过直方图（约 50 万像素逐点 powf，每帧几毫秒），暂停后再补算。
        if !self.playing {
            self.hist = Some(histogram(&img));
        }
        // CPU 路径同样复用贴图：每帧新建纹理等于每帧重新分配一块显存。
        let mut rgb = Vec::new();
        pipe.to_rgb8(&img, &mut rgb);
        let color = eframe::egui::ColorImage {
            size: [img.width, img.height],
            pixels: rgb
                .chunks_exact(3)
                .map(|p| eframe::egui::Color32::from_rgb(p[0], p[1], p[2]))
                .collect(),
        };
        match &mut self.video_tex {
            Some(tex) => tex.set(color, eframe::egui::TextureOptions::LINEAR),
            None => {
                self.video_tex = Some(ctx.load_texture(
                    "video-frame",
                    color,
                    eframe::egui::TextureOptions::LINEAR,
                ))
            }
        }
        true
    }

    /// 播放时的预览尺寸与帧率：源不超过 60fps 就按源帧率，更高的封顶 60fps。
    fn stream_geometry(clip: &Clip, long_edge: u32) -> ((u32, u32), f64) {
        let size = chroma_media::preview_size(clip.width, clip.height, long_edge);
        (size, clip.fps.clamp(5.0, PLAY_MAX_FPS))
    }

    /// 从 `index` 开始、在同一轨道上首尾相接的片段跑到哪一段结束。
    ///
    /// 分割出来的两段是同一文件、同尺寸帧率，虽然删掉了中间的一小段，
    /// 素材时间上只是往前跳了一点点。播放时用同一条解码流一路播下去即可：
    /// 跨过空隙时多解码的帧会被按播放时间直接跳过，代价远小于重开 ffmpeg
    /// （一次重开要 0.4–1.2s 才出首帧，剪成多个短段后预览就会一直卡）。
    /// 所以这里允许前向空隙，只有往回跳（下一段入点早于上一段出点）
    /// 或空隙大到 0.5s 才断开。
    fn contiguous_run_end(clips: &[Clip], index: usize) -> usize {
        /// 相邻片段之间允许的最大前向素材空隙（秒）。
        const MAX_FORWARD_GAP: f64 = 0.5;
        let mut end = index;
        while let (Some(cur), Some(next)) = (clips.get(end), clips.get(end + 1)) {
            let step = 0.5 / cur.fps.max(1.0);
            let gap = next.in_s - cur.out_s;
            if next.path != cur.path
                || next.track != cur.track
                || (next.fps - cur.fps).abs() > 1e-3
                || next.width != cur.width
                || next.height != cur.height
                || gap < -step
                || gap > MAX_FORWARD_GAP
                || (next.start_s - cur.end_s()).abs() > 0.05
            {
                break;
            }
            end += 1;
        }
        end
    }

    /// 起一条从 `src_time` 开始的流式解码流（只返回状态，不挂到播放上）。
    fn spawn_stream(&self, clip_index: usize, src_time: f64) -> Option<PlayStream> {
        let clip = self.project.clips.get(clip_index)?;
        let path = PathBuf::from(&clip.path);
        // 一次开到这段连续素材的末尾：跨过切分点时同一条流还能接着用。
        let out_s = self.project.clips
            [Self::contiguous_run_end(&self.project.clips, clip_index)]
        .out_s;
        let (size, fps) = Self::stream_geometry(clip, self.preview_long_edge());
        let base_in = src_time.max(clip.in_s).min(clip.out_s);
        // 1080p 及以下实测软解比 d3d11va 更快（硬解要多一次显存回读），
        // 只在更大分辨率的素材上尝试硬解；失败再自动退回软解。
        let want_hw = self.hw_decode_ok.load(Ordering::Relaxed)
            && clip.width * clip.height > 1920 * 1080;

        // 缓冲别开太深：8 帧（约 0.25s）既够吸收解码抖动，又不会让画面明显滞后。
        let (tx, rx) = sync_channel::<StreamMsg>(8);
        let hw_flag = self.hw_decode_ok.clone();
        std::thread::spawn(move || {
            let mut decoder = match chroma_media::StreamDecoder::open(
                &path, base_in, out_s, size, fps, want_hw,
            ) {
                Ok(d) => d,
                Err(_) => {
                    let _ = tx.send(StreamMsg::Ended);
                    return;
                }
            };
            let mut produced = 0usize;
            loop {
                match decoder.read_frame() {
                    Ok(Some(buf)) => {
                        produced += 1;
                        if tx.send(StreamMsg::Frame(buf)).is_err() {
                            return;
                        }
                    }
                    // 一帧都没出来且开了硬解：多半是该显卡/素材解不了，换软解重来。
                    Ok(None) if produced == 0 && want_hw => {
                        match chroma_media::StreamDecoder::open(
                            &path, base_in, out_s, size, fps, false,
                        ) {
                            Ok(d) => {
                                hw_flag.store(false, Ordering::Relaxed);
                                decoder = d;
                            }
                            Err(_) => break,
                        }
                    }
                    _ => break,
                }
            }
            let _ = tx.send(StreamMsg::Ended);
        });
        Some(PlayStream {
            clip: clip_index,
            w: size.0 as usize,
            h: size.1 as usize,
            rx,
            ahead: VecDeque::new(),
            current: None,
            shown_ts: None,
            next_ts: base_in,
            last_req: src_time,
            ended: false,
        })
    }

    /// 从 `src_time` 起重开一条流式解码流，替换掉旧的那条。
    fn start_play_stream(&mut self, clip_index: usize, src_time: f64) {
        // 先放掉旧流：解码线程发送失败后会自行退出，子进程随 Drop 结束。
        self.play_stream = self.spawn_stream(clip_index, src_time);
        self.pending_stream = None;
        // 新流刚起时出帧很慢（解码器要热身几百毫秒），先垫一下再让播放头走，
        // 否则画面一开始就落后，后面只能靠跳帧追时间，看起来一顿一顿。
        self.play_wait_frame = true;
        self.play_wait_t0 = Some(std::time::Instant::now());
        // 注意：这里不能清 `last_frame_time`。自动重开流（换片段、补解码）时
        // 新流的起点就在播放头附近，清了守卫就等于给「回帧」开了后门。
        // 只有用户主动跳转才清，见 `reset_play_position`。
    }

    /// 用户主动改变播放位置（点/拖时间轴、逐帧、跳转）：清掉「只许前进」守卫
    /// 和旧解码流，允许画面任意方向跳。
    fn reset_play_position(&mut self) {
        self.last_frame_time = None;
        self.held_frame = None;
        self.play_stream = None;
        self.pending_stream = None;
        self.video_tex_key = None;
    }

    /// 丢掉当前预览画面（换工程、撤销回滚）：显存里的预览纹理也一起注销。
    fn clear_video_preview(&mut self) {
        self.video_tex = None;
        self.video_tex_key = None;
        self.held_frame = None;
        self.drop_native_id();
    }

    /// 注销预览纹理在 egui 侧登记的 id。纹理本身仍留在 `Gpu` 的预览槽里，
    /// 下次走快速路径时按同一块纹理重新注册即可。
    fn drop_native_id(&mut self) {
        if let Some((id, _, _)) = self.video_native.take() {
            if let Some(state) = self.wgpu_state.clone() {
                state.renderer.write().free_texture(&id);
            }
        }
    }

    /// 快播到连续素材的末尾时提前起下一条流，剪成多段也能连续播。
    fn prepare_next_stream(&mut self, index: usize, src_time: f64) {
        let last = Self::contiguous_run_end(&self.project.clips, index);
        let (clip_out, next) = match self.project.clips.get(last) {
            Some(c) => (c.out_s, last + 1),
            None => return,
        };
        let remain = clip_out - src_time;
        // 新流从起进程到出首帧实测 0.3–1.2s（同时还有音频、另一条流在跑时更久），
        // 预起窗口要覆盖住这段时间，否则切点处会看到一下定格。
        let want = remain < 3.0 && next < self.project.clips.len();
        if !want {
            // 已离开预起窗口：保留同一目标的预起流即可，别的一律丢掉。
            if self.pending_stream.as_ref().map_or(false, |p| p.clip != next) {
                self.pending_stream = None;
            }
            return;
        }
        if self.pending_stream.as_ref().map_or(true, |p| p.clip != next) {
            let next_in = self.project.clips[next].in_s;
            self.pending_stream = self.spawn_stream(next, next_in);
        }
    }

    /// 播放时按当前时间从流式管道取帧上屏。
    fn update_play_stream(&mut self, ctx: &eframe::egui::Context) {
        // 播放解码要独占 CPU：缓存解码一开播就让路，暂停后再解。
        self.cancel_decode_jobs();
        let total = self.project.total_duration();
        let t = self.playhead.min((total - 1e-3).max(0.0));
        let Some((index, local)) = self.project.top_clip_at(t) else {
            self.play_stream = None;
            self.pending_stream = None;
            return;
        };
        let (clip_in, clip_fps, clip_w, clip_h) = match self.project.clips.get(index) {
            Some(c) => (c.in_s, c.fps, c.width, c.height),
            None => {
                self.play_stream = None;
                self.pending_stream = None;
                return;
            }
        };
        let src_time = clip_in + local;
        let fps = clip_fps.clamp(5.0, PLAY_MAX_FPS);
        let (want_w, want_h) = chroma_media::preview_size(clip_w, clip_h, self.preview_long_edge());
        let half = 0.5 / fps;

        // 拖时间轴时先用内存缓存顶住，别每一帧都重启一次 ffmpeg。
        if self.scrubbing {
            self.pending_stream = None;
            self.ensure_video_frame(ctx);
            return;
        }

        // 换片段、往回跳、或往前跳超过 0.5s，就重开一条流。
        // 同一段连续素材里前向的小空隙（分割时删掉的几帧到半秒）不重开：
        // 流本来就一路解码到这段末尾，跨过空隙时按播放时间跳帧即可，
        // 重开一次要等 0.4–1.2s 出首帧，那才是「卡在某一帧」的来源。
        let delta = self
            .play_stream
            .as_ref()
            .map_or(0.0, |s| src_time - s.last_req);
        // 容差留 80ms（约 5 帧）：暂停后恢复时播放头会回到刚显示的那一帧，
        // 这点回退不值得重开 ffmpeg（一次要 0.4–1.2s 才出首帧）。
        let jumped = delta < -0.08 || delta > 0.5;
        let restart = match &self.play_stream {
            None => true,
            Some(s) => {
                let same_run = s.clip == index
                    || (index > s.clip
                        && Self::contiguous_run_end(&self.project.clips, s.clip) >= index
                        && !s.ended);
                !same_run
                    || jumped
                    || s.w != want_w as usize
                    || s.h != want_h as usize
                    || (s.ended && src_time > s.next_ts + 2.0 / fps)
            }
        };
        if restart {
            // 换到预先准备好的下一段流时直接接上，不用再等 ffmpeg 启动。
            // 预起流必须就从当前位置附近开始（否则说明是跳转，重开更稳）。
            let reuse = match (&self.play_stream, &self.pending_stream) {
                (Some(s), Some(p)) => {
                    s.clip != index
                        && p.clip == index
                        && (src_time - p.last_req).abs() < 0.75
                }
                _ => false,
            };
            if reuse {
                self.play_stream = self.pending_stream.take();
                // 预起流可能还没吐出首帧（尤其同时有多条流在解码时），
                // 这时也要先垫住播放头，否则播放头独自往前走，画面只能定格等帧。
                self.play_wait_frame = true;
                self.play_wait_t0 = Some(std::time::Instant::now());
            } else {
                self.start_play_stream(index, src_time);
            }
        }
        // 跨过切分点后把流记到新片段上，时间换算与蒙版都按新片段来。
        if let Some(s) = self.play_stream.as_mut() {
            s.clip = index;
        }
        // 快播到连续素材末尾时，提前把下一条流起好。
        self.prepare_next_stream(index, src_time);

        let present = {
            let Some(stream) = self.play_stream.as_mut() else {
                return;
            };
            stream.last_req = src_time;
            // 收帧；缓冲按时间算，0.4s 足够吸收界面偶尔的卡顿（重绘慢、掉到 30fps、
            // 窗口被拖动），又不会让画面明显滞后于播放头。
            // 之前按 6 帧封顶，界面慢时每帧只取一帧，解码被 UI 帧率掐住，
            // 播放头按墙钟一路前进、画面却补不上来，就是「卡在某一帧、进度条还在走」。
            let max_ahead = ((fps * 0.4).ceil() as usize).max(6);
            while stream.ahead.len() < max_ahead {
                match stream.rx.try_recv() {
                    Ok(StreamMsg::Frame(bytes)) => {
                        let ts = stream.next_ts;
                        stream.next_ts += 1.0 / fps;
                        stream.ahead.push_back((ts, bytes));
                    }
                    Ok(StreamMsg::Ended) => {
                        stream.ended = true;
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        stream.ended = true;
                        break;
                    }
                }
            }
            // 上屏：解码是一阵一阵的，一次涌来好几帧时如果直接把「所有到点的帧」
            // 都吞掉，画面就会一下跳过两三帧，看着就是一顿。这里一次只前进一帧，
            // 让偶尔的延迟变成轻微滞后，而不是跳帧；只有落后超过 0.2s 才追一次时间。
            if let Some(&(ts, _)) = stream.ahead.front() {
                if ts <= src_time + half {
                    if src_time - ts > 0.2 {
                        while let Some(&(t, _)) = stream.ahead.front() {
                            if t > src_time + half {
                                break;
                            }
                            if let Some(f) = stream.ahead.pop_front() {
                                stream.current = Some(f);
                            }
                        }
                    } else if let Some(f) = stream.ahead.pop_front() {
                        stream.current = Some(f);
                    }
                }
            }

            // 直接取走这一帧的所有权，省掉每秒几十次整帧拷贝。
            match stream.current.take() {
                Some((ts, bytes)) if stream.shown_ts != Some(ts) => {
                    stream.shown_ts = Some(ts);
                    Some((ts, bytes, stream.w, stream.h))
                }
                _ => None,
            }
        };
        let Some((ts, bytes, w, h)) = present else {
            // 还没出帧（刚起播/刚跳转/刚换片段）：保持当前画面，等第一条流帧。
            // 这里不能拿内存缓存帧顶：缓存帧的时间往往落在刚起的流帧之后，
            // 会把「只许前进」的守卫推高，随后的流帧连续被拒，画面就长时间
            // 停在缓存帧上不动，而播放头还在往前走。
            return;
        };
        // 时间节点蒙版按项目时间判断当前帧是否在区间内。
        let gtime = self.project.clip_start(index) + (ts - clip_in).max(0.0);
        // 首帧到屏，预卷结束，播放头开始走。
        self.play_wait_frame = false;
        let bytes = Arc::new(bytes);
        if self.present_frame(ctx, bytes.as_slice(), w, h, Some(gtime)) {
            self.video_tex_key = None;
            // 留住这一帧：暂停后直接复用，别让低帧率的预览缓存把画面拉回去。
            self.held_frame = Some(HeldFrame {
                index,
                w,
                h,
                time: gtime,
                bytes,
            });
        }
    }

    fn render_image_preview(&mut self, ctx: &eframe::egui::Context) {
        let Some(src) = self.preview.clone() else {
            return;
        };
        let pipe = self.color_pipeline();
        let img = render_image(
            &src,
            &self.params,
            &self.gpu,
            self.use_gpu,
            None,
            self.lut.as_ref(),
        );
        self.hist = Some(histogram(&img));
        self.img_tex = Some(upload_texture(ctx, &img, "image-preview", &pipe));
    }

    // ---------- 项目 / 素材库 ----------

    /// 把当前工程写回数据目录（没有项目 id 时什么都不做）。
    fn autosave(&mut self) {
        let Some(id) = self.project_id.clone() else {
            return;
        };
        let mut project = self.project.clone();
        project.params = self.params.clone();
        project.params.version = chroma_color::FORMAT_VERSION;
        let file = store::ProjectFile {
            name: self.project_name.clone(),
            media: self.media.clone(),
            project,
        };
        if let Err(e) = store::save_project(&id, &file) {
            self.status = format!("自动保存失败：{e}");
        }
    }

    /// 接管一份工程数据：重置缓存、解码全部片段、切到编辑器。
    fn adopt_project(&mut self, mut project: Project, ctx: &eframe::egui::Context) {
        if project.width < 16 || project.height < 16 {
            project.width = 1280;
            project.height = 720;
        }
        // 兼容早期工程：补齐素材总时长，避免出点上限为 0。
        for clip in &mut project.clips {
            if clip.src_duration < clip.out_s {
                clip.src_duration = clip.out_s;
            }
        }
        // V1 工程是单轨顺序拼接：按原顺序回填绝对起点与轨道。
        project.migrate();
        self.params = project.params.clone();
        self.project = project;
        self.caches = vec![None; self.project.clips.len()];
        self.decode_progress = vec![None; self.project.clips.len()];
        self.pending_decode.clear();
        self.selected = if self.project.clips.is_empty() {
            None
        } else {
            Some(0)
        };
        self.playhead = 0.0;
        self.playing = false;
        self.play_stream = None;
        self.pending_stream = None;
        self.last_frame_time = None;
        self.stop_audio();
        self.clear_video_preview();
        self.source = None;
        self.preview = None;
        self.img_path = None;
        self.img_tex = None;
        self.dirty = true;
        self.reset_view();
        self.reset_undo();

        let indices: Vec<usize> = (0..self.project.clips.len()).collect();
        self.start_decode(ctx, indices);
        self.reload_lut();
        self.screen = Screen::Edit;
    }

    /// 从数据目录打开项目。
    fn open_saved_project(&mut self, ctx: &eframe::egui::Context, id: &str) {
        let file = match store::load_project(id) {
            Ok(f) => f,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        self.project_id = Some(id.to_string());
        self.project_name = file.name;
        self.media = file.media;
        self.adopt_project(file.project, ctx);
        let missing = self.missing_media();
        self.status = if missing.is_empty() {
            format!("已打开项目「{}」", self.project_name)
        } else {
            format!("项目已打开，缺少素材：{}", missing.join("、"))
        };
    }

    /// 时间轴上路径已不存在的素材名。
    fn missing_media(&self) -> Vec<String> {
        self.project
            .clips
            .iter()
            .filter(|c| !Path::new(&c.path).is_file())
            .map(|c| c.display_name())
            .collect()
    }

    /// 返回项目首页（先落盘）。
    fn back_home(&mut self) {
        self.autosave();
        self.playing = false;
        self.play_stream = None;
        self.pending_stream = None;
        self.last_frame_time = None;
        self.stop_audio();
        self.pending_delete = None;
        self.screen = Screen::Home;
    }

    /// 项目首页：新建 / 打开 / 删除项目。
    fn home_screen(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;

        let projects = store::list_projects();
        let mut open: Option<String> = None;
        let mut create = false;
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(theme::VIEW))
            .show(ctx, |ui| {
                let margin = egui::Margin {
                    left: 48.0,
                    right: 48.0,
                    top: 36.0,
                    bottom: 24.0,
                };
                egui::Frame::none().inner_margin(margin).show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Chroma 剪辑")
                            .size(30.0)
                            .color(egui::Color32::WHITE),
                    );
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new("打开一个项目继续剪辑，或者新建一个空项目。")
                            .size(12.5)
                            .color(theme::TEXT_MUTE),
                    );
                    ui.add_space(22.0);
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.new_project_name)
                                .hint_text("新项目名称")
                                .desired_width(260.0),
                        );
                        if pill(ui, "创建项目", true).clicked() {
                            create = true;
                        }
                    });

                    ui.add_space(18.0);
                    ui.separator();
                    ui.add_space(10.0);
                    ui.label(
                        egui::RichText::new("我的项目")
                            .size(15.0)
                            .color(theme::TEXT),
                    );
                    ui.add_space(6.0);
                    if projects.is_empty() {
                        ui.label(
                            egui::RichText::new("还没有项目，先在上方新建一个。")
                                .size(12.0)
                                .color(theme::TEXT_MUTE),
                        );
                    }
                    egui::ScrollArea::vertical()
                        .id_salt("project-list")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            for p in &projects {
                                egui::Frame::none()
                                    .fill(theme::PANEL)
                                    .rounding(10.0)
                                    .inner_margin(egui::Margin {
                                        left: 16.0,
                                        right: 12.0,
                                        top: 10.0,
                                        bottom: 10.0,
                                    })
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.vertical(|ui| {
                                                ui.label(
                                                    egui::RichText::new(&p.name)
                                                        .size(15.0)
                                                        .color(theme::TEXT),
                                                );
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{} 个片段 · {} 个素材 · {}",
                                                        p.clips,
                                                        p.media,
                                                        ago_text(p.modified)
                                                    ))
                                                    .size(11.5)
                                                    .color(theme::TEXT_MUTE),
                                                );
                                            });
                                            ui.with_layout(
                                                egui::Layout::right_to_left(
                                                    egui::Align::Center,
                                                ),
                                                |ui| {
                                                    if self.pending_delete.as_deref()
                                                        == Some(p.id.as_str())
                                                    {
                                                        if pill(ui, "取消", true).clicked() {
                                                            self.pending_delete = None;
                                                        }
                                                        if pill(ui, "确认删除", true).clicked() {
                                                            match store::delete_project(&p.id) {
                                                                Ok(()) => {
                                                                    self.status = format!(
                                                                        "已删除项目「{}」",
                                                                        p.name
                                                                    )
                                                                }
                                                                Err(e) => self.status = e,
                                                            }
                                                            self.pending_delete = None;
                                                        }
                                                    } else {
                                                        if pill(ui, "删除", true).clicked() {
                                                            self.pending_delete =
                                                                Some(p.id.clone());
                                                        }
                                                        if pill(ui, "打开", true).clicked() {
                                                            open = Some(p.id.clone());
                                                        }
                                                    }
                                                },
                                            );
                                        });
                                    });
                                ui.add_space(6.0);
                            }
                        });
                });
            });

        if create {
            let name = self.new_project_name.trim().to_string();
            match store::new_project(&name) {
                Ok(id) => {
                    self.new_project_name.clear();
                    open = Some(id);
                }
                Err(e) => self.status = e,
            }
        }
        if let Some(id) = open {
            self.open_saved_project(ctx, &id);
        }
    }

    /// 左侧素材库：顶部导入卡片 + 本项目导入过的媒体路径。
    fn media_panel(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;

        let mut add: Option<PathBuf> = None;
        let mut remove: Option<usize> = None;
        let mut import = false;
        let frame = egui::Frame::none()
            .fill(theme::PANEL)
            .inner_margin(egui::Margin {
                left: 14.0,
                right: 14.0,
                top: 12.0,
                bottom: 10.0,
            });
        egui::SidePanel::left("media")
            .exact_width(236.0)
            .resizable(false)
            .frame(frame)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("媒体")
                            .size(15.0)
                            .color(theme::TEXT),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if pill(ui, "＋ 导入", true).clicked() {
                            import = true;
                        }
                    });
                });
                ui.add_space(10.0);

                // 导入卡片：整块可点，和参考图的「导入素材」区域一致。
                let (card, resp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 96.0),
                    egui::Sense::click(),
                );
                let hover = resp.hovered();
                let painter = ui.painter().clone();
                painter.rect_filled(
                    card,
                    10.0,
                    if hover { theme::CHIP_HOVER } else { theme::CHIP },
                );
                painter.rect_stroke(
                    card,
                    10.0,
                    egui::Stroke::new(
                        1.0_f32,
                        if hover { theme::TEXT_MUTE } else { theme::LINE },
                    ),
                );
                let icon_c = card.center() - egui::vec2(22.0, 8.0);
                let s = egui::Stroke::new(1.4_f32, theme::TEXT_DIM);
                painter.circle_stroke(icon_c, 9.0, s);
                painter.line_segment(
                    [icon_c + egui::vec2(-4.5, 0.0), icon_c + egui::vec2(4.5, 0.0)],
                    s,
                );
                painter.line_segment(
                    [icon_c + egui::vec2(0.0, -4.5), icon_c + egui::vec2(0.0, 4.5)],
                    s,
                );
                painter.text(
                    icon_c + egui::vec2(16.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    "导入",
                    egui::FontId::proportional(14.0),
                    theme::TEXT,
                );
                painter.text(
                    card.center() + egui::vec2(0.0, 20.0),
                    egui::Align2::CENTER_CENTER,
                    "视频、图片，可拖入或点击选择",
                    egui::FontId::proportional(10.5),
                    theme::TEXT_MUTE,
                );
                if resp.clicked() {
                    import = true;
                }

                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("素材")
                            .size(12.0)
                            .color(theme::TEXT_DIM),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!("{}", self.media.len()))
                                .size(11.0)
                                .color(theme::TEXT_MUTE),
                        );
                    });
                });
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .id_salt("media-list")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.media.is_empty() {
                            ui.add_space(4.0);
                            ui.label(
                                egui::RichText::new("还没有素材，点上方导入。")
                                    .size(11.5)
                                    .color(theme::TEXT_MUTE),
                            );
                        }
                        for (i, path) in self.media.iter().enumerate() {
                            let name = Path::new(path)
                                .file_name()
                                .map(|s| s.to_string_lossy().to_string())
                                .unwrap_or_else(|| path.clone());
                            let exists = Path::new(path).is_file();
                            let color = if exists {
                                theme::TEXT_DIM
                            } else {
                                egui::Color32::from_rgb(224, 100, 100)
                            };
                            let (row, resp) = ui.allocate_exact_size(
                                egui::vec2(ui.available_width(), 40.0),
                                egui::Sense::click(),
                            );
                            if resp.hovered() {
                                ui.painter().rect_filled(row, 7.0, theme::CHIP);
                            }
                            ui.painter().text(
                                egui::pos2(row.left() + 8.0, row.top() + 6.0),
                                egui::Align2::LEFT_TOP,
                                truncate(&name, 17),
                                egui::FontId::proportional(12.5),
                                color,
                            );
                            ui.painter().text(
                                egui::pos2(row.left() + 8.0, row.bottom() - 7.0),
                                egui::Align2::LEFT_BOTTOM,
                                truncate(path, 24),
                                egui::FontId::proportional(9.5),
                                theme::TEXT_MUTE,
                            );
                            if resp.clicked() {
                                add = Some(PathBuf::from(path));
                            }
                            resp.on_hover_text(path).context_menu(|ui| {
                                if ui.button("从素材库移除").clicked() {
                                    remove = Some(i);
                                    ui.close_menu();
                                }
                            });
                        }
                    });
            });

        if import {
            self.import_videos(ctx);
        }
        if let Some(i) = remove {
            if i < self.media.len() {
                self.media.remove(i);
                self.autosave();
            }
        }
        if let Some(path) = add {
            self.add_video_paths(ctx, vec![path]);
        }
    }

    // ---------- 工程 ----------

    fn save_project(&mut self) {
        if self.project.clips.is_empty() {
            self.status = "时间轴是空的".to_string();
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("project.chroma")
            .add_filter("Chroma 工程", &["chroma", "json"])
            .save_file()
        else {
            return;
        };
        let mut project = self.project.clone();
        project.params = self.params.clone();
        project.params.version = chroma_color::FORMAT_VERSION;
        match serde_json::to_string_pretty(&project) {
            Ok(text) => match std::fs::write(&path, text) {
                Ok(()) => self.status = format!("工程已保存到 {}", path.display()),
                Err(e) => self.status = format!("保存失败：{e}"),
            },
            Err(e) => self.status = format!("序列化失败：{e}"),
        }
    }

    fn open_project(&mut self, ctx: &eframe::egui::Context) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Chroma 工程", &["chroma", "json"])
            .pick_file()
        else {
            return;
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                self.status = format!("读取失败：{e}");
                return;
            }
        };
        match serde_json::from_str::<Project>(&text) {
            Ok(project) => {
                // 从文件打开的旧工程不绑定首页项目，也不自动保存。
                self.project_id = None;
                self.project_name = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                let mut media: Vec<String> = Vec::new();
                for clip in &project.clips {
                    if !media.contains(&clip.path) {
                        media.push(clip.path.clone());
                    }
                }
                self.media = media;
                self.adopt_project(project, ctx);
                let missing = self.missing_media();
                self.status = if missing.is_empty() {
                    format!("已打开工程 {}", path.display())
                } else {
                    format!("工程已打开，缺少素材：{}", missing.join("、"))
                };
            }
            Err(e) => self.status = format!("不是有效的工程文件：{e}"),
        }
    }

    // ---------- 导出 ----------

    /// 导出设置窗口：封装 / 编码器 / 速度 / 质量 / 色度 / 音频。
    fn export_settings_window(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;
        use chroma_media::{AudioMode, Codec, Container, Speed};

        if !self.export_open {
            return;
        }
        let mut open = true;
        let mut start = false;
        let mut cancel = false;

        egui::Window::new("导出设置")
            .collapsible(false)
            .resizable(false)
            .default_width(372.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 9.0);
                let cfg = &mut self.export_cfg;

                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("封装").size(12.0).color(theme::TEXT_MUTE));
                    for (c, label) in [(Container::Mp4, "MP4"), (Container::Mkv, "MKV")] {
                        if ui.selectable_label(cfg.container == c, label).clicked() {
                            cfg.container = c;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("编码").size(12.0).color(theme::TEXT_MUTE));
                    for (c, label) in [(Codec::H264, "H.264"), (Codec::H265, "H.265")] {
                        if ui.selectable_label(cfg.codec == c, label).clicked() {
                            cfg.codec = c;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("速度").size(12.0).color(theme::TEXT_MUTE));
                    for s in [Speed::Ultra, Speed::Fast, Speed::Medium, Speed::Slow] {
                        if ui.selectable_label(cfg.speed == s, s.label()).clicked() {
                            cfg.speed = s;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("画质").size(12.0).color(theme::TEXT_MUTE));
                    ui.add_enabled_ui(!cfg.lossless, |ui| {
                        for (name, crf) in chroma_media::QUALITY_PRESETS {
                            let on = cfg.crf == crf;
                            if ui
                                .selectable_label(on, name)
                                .on_hover_text(format!("CRF {crf}；数值越小画质越高、体积越大"))
                                .clicked()
                            {
                                cfg.crf = crf;
                            }
                        }
                    });
                    let tag = match chroma_media::quality_label(cfg.crf) {
                        Some(n) => format!("{n}（CRF {}）", cfg.crf),
                        None => format!("自定义（CRF {}）", cfg.crf),
                    };
                    ui.label(egui::RichText::new(tag).size(11.0).color(theme::TEXT_MUTE));
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut cfg.lossless, "无损")
                        .on_hover_text("CRF 0 + 4:4:4，逐像素无损；文件会很大，部分播放器不支持 4:4:4");
                    ui.add_enabled(
                        !cfg.lossless,
                        egui::Slider::new(&mut cfg.crf, 0..=35).text("CRF 质量"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut cfg.chroma444, "4:4:4 色度")
                        .on_hover_text("不丢弃彩色细节；4:2:0 在纯色边缘会有轻微彩色损失");
                });
                ui.horizontal(|ui| {
                    let can10 = cfg.codec == Codec::H265 && !cfg.lossless && !cfg.chroma444;
                    if !can10 {
                        cfg.depth10 = false;
                    }
                    if ui
                        .add_enabled(can10, egui::Checkbox::new(&mut cfg.depth10, "10 位色深"))
                        .on_hover_text(
                            "H.265 10 位（yuv420p10le）：渐变与暗部色带明显更少，只走 CPU 编码；Windows 需安装「HEVC 视频扩展」",
                        )
                        .changed()
                        && cfg.depth10
                    {
                        cfg.hardware = false;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("并行线程").size(12.0).color(theme::TEXT_MUTE));
                    let mut auto = cfg.threads == 0;
                    if ui.checkbox(&mut auto, "自动").changed() {
                        cfg.threads = if auto {
                            0
                        } else {
                            std::thread::available_parallelism()
                                .map(|n| n.get())
                                .unwrap_or(8)
                        };
                    }
                    ui.add_enabled(
                        !auto,
                        egui::Slider::new(&mut cfg.threads, 1..=32).text("线程"),
                    )
                    .on_hover_text("同时调色的帧数（越多越吃核心，也更占内存）；自动 = 全部逻辑核心");
                    if auto {
                        let n = std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(8);
                        ui.label(
                            egui::RichText::new(format!("{n} 线程"))
                                .size(11.0)
                                .color(theme::TEXT_MUTE),
                        );
                    }
                });
                ui.horizontal(|ui| {
                    let enabled = !cfg.lossless && !cfg.chroma444 && !cfg.depth10;
                    ui.add_enabled(enabled, egui::Checkbox::new(&mut cfg.hardware, "硬件编码"))
                        .on_hover_text("优先用显卡编码（NVENC / QSV / AMF），速度更快、CPU 占用更低；探测不到会自动回退 CPU");
                    if !enabled && cfg.hardware {
                        ui.label(
                            egui::RichText::new("无损/4:4:4/10 位只能用 CPU 编码")
                                .size(11.0)
                                .color(theme::TEXT_MUTE),
                        );
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("音频").size(12.0).color(theme::TEXT_MUTE));
                    for (a, label) in [
                        (AudioMode::Lossless, "无损"),
                        (AudioMode::Aac, "AAC 320k"),
                        (AudioMode::Mute, "静音"),
                    ] {
                        if ui.selectable_label(cfg.audio == a, label).clicked() {
                            cfg.audio = a;
                        }
                    }
                });

                let hint = match (cfg.container, cfg.audio) {
                    (Container::Mkv, AudioMode::Lossless) => "无损音频使用 FLAC；视频按 bt709 全流程标记，避免偏色。",
                    (Container::Mp4, AudioMode::Lossless) => "无损音频使用 ALAC；Windows 自带播放器可能无法播放 ALAC，建议选 AAC。",
                    _ => "视频按 bt709 全流程标记，避免偏色。",
                };
                ui.label(egui::RichText::new(hint).size(11.0).color(theme::TEXT_MUTE));
                if cfg.codec == Codec::H265 {
                    ui.label(
                        egui::RichText::new(
                            "H.265 需要系统安装「HEVC 视频扩展」才能预览，Windows 自带播放器默认不支持",
                        )
                        .size(11.0)
                        .color(theme::TEXT_MUTE),
                    );
                }
                if cfg.lossless || cfg.chroma444 {
                    ui.label(
                        egui::RichText::new(
                            "4:4:4 视频体积可达原片十几倍，且 Windows 自带播放器多数无法播放；需要兼容性请关闭无损/4:4:4",
                        )
                        .size(11.0)
                        .color(theme::ACCENT),
                    );
                }

                ui.separator();
                let (w, h) = self
                    .params
                    .geometry
                    .canvas_size(self.project.width as usize, self.project.height as usize);
                ui.label(
                    egui::RichText::new(format!(
                        "输出 {w}×{h}　·　比例 {}　·　{} 帧/秒　·　{}",
                        self.params.geometry.aspect.label(),
                        self.project.fps,
                        cfg.codec.label()
                    ))
                    .size(11.5)
                    .color(theme::TEXT_MUTE),
                );
                let total: f64 = self.project.clips.iter().map(|c| c.duration()).sum();
                let estimate = cfg.estimated_max_bytes(total);
                ui.label(
                    egui::RichText::new(if estimate > 0 {
                        format!(
                            "时长 {:.1}s　·　预计体积上限约 {:.1} MB",
                            total,
                            estimate as f64 / (1024.0 * 1024.0)
                        )
                    } else {
                        format!("时长 {:.1}s　·　无损模式体积无法预估", total)
                    })
                    .size(11.5)
                    .color(theme::TEXT_MUTE),
                );
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    let busy = self.export_rx.is_some();
                    let go = ui.add_enabled(
                        !busy,
                        egui::Button::new(egui::RichText::new("开始导出").size(13.0))
                            .min_size(egui::vec2(132.0, 30.0))
                            .fill(theme::ACCENT),
                    );
                    if go.clicked() {
                        start = true;
                    }
                    if ui
                        .add_sized([80.0, 30.0], egui::Button::new("取消"))
                        .clicked()
                    {
                        cancel = true;
                    }
                });
            });

        if start {
            self.export_open = false;
            self.export_video();
        } else if !open || cancel {
            self.export_open = false;
        }
    }

    fn export_video(&mut self) {
        if !chroma_media::available() {
            self.status = "未找到 ffmpeg / ffprobe".to_string();
            return;
        }
        if self.project.clips.is_empty() {
            self.status = "时间轴是空的".to_string();
            return;
        }
        if self.export_rx.is_some() {
            self.status = "上一次导出还在进行".to_string();
            return;
        }
        let ext = self.export_cfg.container.ext();
        let Some(out_path) = rfd::FileDialog::new()
            .set_file_name(format!("chroma-export.{ext}"))
            .add_filter(
                if ext == "mp4" { "MP4 视频" } else { "MKV 视频" },
                &[ext],
            )
            .save_file()
        else {
            return;
        };
        // 让文件后缀与所选容器保持一致，否则 ffmpeg 会按后缀选错封装。
        let out_path = if out_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case(ext))
            .unwrap_or(false)
        {
            out_path
        } else {
            out_path.with_extension(ext)
        };

        let mut project = self.project.clone();
        project.params = self.params.clone();
        project.width = (project.width & !1).max(16);
        project.height = (project.height & !1).max(16);
        project.fps = project.fps.clamp(1.0, 240.0);

        let mut settings = self.export_cfg.clone();
        // 输出尺寸跟随比例设置：交替换算成编码画布，解码端负责裁切与补边。
        let (out_w, out_h) = project
            .params
            .geometry
            .canvas_size(project.width as usize, project.height as usize);
        settings.width = (out_w as u32 & !1).max(16);
        settings.height = (out_h as u32 & !1).max(16);
        settings.crop = project.params.geometry.crop;
        settings.fps = project.fps;
        let use_gpu = self.use_gpu;
        let lut = self.lut.clone();

        let (tx, rx) = channel();
        self.export_rx = Some(rx);
        self.export_progress = 0.0;
        self.export_text = "准备导出…".to_string();

        std::thread::spawn(move || {
            let gpu = if use_gpu { Gpu::new().ok() } else { None };
            let params = project.params.clone();
            let grade = |img: &mut Image, t: f64| {
                let mut done = false;
                if params.local.is_empty() && chroma_gpu::detail_supported(&params) {
                    if let Some(g) = gpu.as_ref() {
                        if let Ok(result) = g.grade(img, &params) {
                            *img = result;
                            done = true;
                        }
                    }
                }
                if !done {
                    chroma_color::apply_at(img, &params, Some(t));
                }
                if let Some(lut) = lut.as_ref() {
                    chroma_color::lut::apply(img, lut, params.lut.strength);
                }
            };
            let tx_progress = tx.clone();
            let mut progress = move |p: f32, text: String| {
                let _ = tx_progress.send(ExportMsg::Progress(p, text));
            };
            let result = chroma_media::export(
                &project,
                &out_path,
                &settings,
                &grade,
                &mut progress,
            );
            let msg = match result {
                Ok(()) => ExportMsg::Done(out_path.display().to_string()),
                Err(e) => ExportMsg::Failed(e),
            };
            let _ = tx.send(msg);
        });
    }

    fn poll_export(&mut self, ctx: &eframe::egui::Context) {
        let mut msgs = Vec::new();
        let mut disconnected = false;
        if let Some(rx) = &self.export_rx {
            loop {
                match rx.try_recv() {
                    Ok(m) => msgs.push(m),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        let mut stop = false;
        for msg in msgs {
            match msg {
                ExportMsg::Progress(p, text) => {
                    self.export_progress = p;
                    self.export_text = text;
                    ctx.request_repaint();
                }
                ExportMsg::Done(path) => {
                    self.export_progress = 1.0;
                    self.export_text = "导出完成".to_string();
                    self.status = format!("已导出 {path}");
                    stop = true;
                }
                ExportMsg::Failed(e) => {
                    self.export_text = format!("导出失败：{e}");
                    self.status = format!("导出失败：{e}");
                    stop = true;
                }
            }
        }
        if disconnected || stop {
            self.export_rx = None;
        }
    }

    // ---------- 界面 ----------

    /// 顶部导航：品牌 + 图标标签页（亮度/颜色/…），点击切换右侧参数页。
    fn top_nav(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;

        let frame = egui::Frame::none()
            .fill(theme::HEAD)
            .inner_margin(egui::Margin {
                left: 16.0,
                right: 16.0,
                top: 7.0,
                bottom: 7.0,
            });
        egui::TopBottomPanel::top("top-nav")
            .exact_height(58.0)
            .frame(frame)
            .show(ctx, |ui| {
                let full = ui.max_rect();
                ui.painter().rect_filled(
                    egui::Rect::from_min_size(
                        egui::pos2(full.left(), full.bottom() - 1.0),
                        egui::vec2(full.width(), 1.0),
                    ),
                    0.0,
                    theme::LINE,
                );

                ui.horizontal(|ui| {
                    let (logo, _) =
                        ui.allocate_exact_size(egui::vec2(26.0, 26.0), egui::Sense::hover());
                    ui.painter().rect_filled(logo, 7.0, theme::ACCENT);
                    let c = logo.center();
                    ui.painter().add(egui::Shape::convex_polygon(
                        vec![
                            c + egui::vec2(-3.5, -5.0),
                            c + egui::vec2(5.0, 0.0),
                            c + egui::vec2(-3.5, 5.0),
                        ],
                        egui::Color32::WHITE,
                        egui::Stroke::NONE,
                    ));
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new("Chroma")
                            .size(15.0)
                            .color(theme::TEXT)
                            .strong(),
                    );
                    ui.add_space(8.0);
                    ui.label(
                        egui::RichText::new("调色台")
                            .size(10.5)
                            .color(theme::TEXT_MUTE),
                    );
                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(4.0);

                    egui::ScrollArea::horizontal()
                        .id_salt("nav-tabs")
                        .auto_shrink([false, true])
                        .max_width(ui.available_width())
                        .scroll_bar_visibility(
                            egui::scroll_area::ScrollBarVisibility::AlwaysHidden,
                        )
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                for (page, label) in RAIL_ITEMS {
                                    if nav_tab(ui, page, label, self.page == page).clicked() {
                                        self.page = page;
                                    }
                                }
                            });
                        });
                });
            });
    }

    /// 右侧参数面板：标题行 + 子标签 + 一组滑块。
    fn param_panel(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;
        let frame = egui::Frame::none()
            .fill(theme::PANEL)
            .inner_margin(egui::Margin {
                left: 16.0,
                right: 16.0,
                top: 14.0,
                bottom: 8.0,
            });
        let mut changed = false;
        egui::SidePanel::right("params")
            .exact_width(322.0)
            .resizable(false)
            .frame(frame)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let (mark, _) =
                        ui.allocate_exact_size(egui::vec2(3.0, 14.0), egui::Sense::hover());
                    ui.painter().rect_filled(mark, 1.5, theme::ACCENT);
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(page_title(self.page))
                            .size(14.0)
                            .color(theme::TEXT),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if pill(ui, "重置", true).clicked() {
                            self.reset_page();
                        }
                    });
                });
                ui.add_space(8.0);
                ui.separator();
                ui.add_space(4.0);
                // 切页时内容淡入并轻微上移，用三次缓出曲线收尾。
                if self.page != self.page_seen {
                    self.page_seen = self.page;
                    self.page_anim = 0.0;
                }
                let dt = ctx.input(|i| i.stable_dt).min(0.05);
                self.page_anim = (self.page_anim + dt / 0.16).min(1.0);
                if self.page_anim < 1.0 {
                    ctx.request_repaint();
                }
                let ease = egui::emath::easing::cubic_out(self.page_anim);
                egui::ScrollArea::vertical()
                    .id_salt(page_title(self.page))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.add_space((1.0 - ease) * 14.0);
                        ui.set_opacity(0.2 + 0.8 * ease);
                        changed |= self.page_body(ui);
                    });
            });
        if changed {
            self.dirty = true;
            self.video_tex_key = None;
        }
    }

    fn page_body(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        let mut changed = false;
        match self.page {
            ToolPage::Light => changed |= slider_list(ui, &mut self.params, LIGHT_KEYS),
            ToolPage::Color => changed |= self.color_page(ui),
            ToolPage::Effects => {
                sub_tabs(ui, &EFFECT_TABS, &mut self.effect_tab);
                ui.add_space(6.0);
                changed |= slider_list(ui, &mut self.params, EFFECT_KEYS[self.effect_tab]);
            }
            ToolPage::Hsl => {
                ui.add_space(2.0);
                chips(ui, &mut self.hsl_band);
                ui.add_space(10.0);
                let band = BANDS[self.hsl_band].0;
                let keys = [
                    (format!("hsl.{band}.hue"), "色相"),
                    (format!("hsl.{band}.saturation"), "饱和度"),
                    (format!("hsl.{band}.luminance"), "明度"),
                ];
                let refs: Vec<(&str, &str)> = keys.iter().map(|(k, l)| (k.as_str(), *l)).collect();
                changed |= slider_list(ui, &mut self.params, &refs);
            }
            ToolPage::Curve => changed |= self.curve_page(ui),
            ToolPage::Grading => changed |= self.grading_page(ui),
            ToolPage::Detail => changed |= slider_list(ui, &mut self.params, DETAIL_KEYS),
            ToolPage::Mask => changed |= self.mask_page(ui),
            ToolPage::Crop => changed |= self.crop_page(ui),
            ToolPage::Lut => changed |= self.lut_page(ui),
            ToolPage::Preset => changed |= self.preset_page(ui),
        }
        changed
    }

    /// 颜色页：OpenColorIO 色彩管理（输入空间 / 显示器 / 视图）+ Lr 语义的颜色滑块。
    fn color_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        use eframe::egui;

        let mut changed = false;
        let cat = ocio::catalog();

        ui.label(
            egui::RichText::new("色彩管理 · OpenColorIO")
                .size(12.0)
                .color(theme::TEXT_MUTE),
        );
        ui.add_space(4.0);
        changed |= combo_row(
            ui,
            "输入空间",
            "ocio-input",
            &mut self.params.color.input,
            &cat.inputs,
        );
        changed |= combo_row(
            ui,
            "显示器",
            "ocio-display",
            &mut self.params.color.display,
            &cat.displays,
        );

        // 换了显示器，原来的视图可能不存在，回落到该显示器的第一个视图。
        let views = ocio::views_for(&self.params.color.display);
        if !views.is_empty() && !views.iter().any(|v| *v == self.params.color.view) {
            self.params.color.view = views[0].clone();
            changed = true;
        }
        changed |= combo_row(
            ui,
            "视图",
            "ocio-view",
            &mut self.params.color.view,
            &views,
        );
        ui.label(
            egui::RichText::new(
                "输入空间把素材解码到线性工作空间（Linear Rec.709）；显示器与视图只影响预览，导出统一输出 sRGB。",
            )
            .size(11.5)
            .color(theme::TEXT_MUTE),
        );

        if changed {
            // 输入空间变了会由 update() 统一安排重新解码源图，这里只丢掉旧直方图。
            self.hist = None;
        }

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(10.0);
        changed |= slider_list(ui, &mut self.params, COLOR_KEYS);
        changed
    }

    /// 曲线页：通道图标 + 点曲线编辑器（或参数曲线滑块）。
    fn curve_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        let mut changed = false;
        changed |= curve_tabs(ui, &mut self.curve_channel);
        ui.add_space(12.0);
        if self.curve_channel < 4 {
            let side = ui.available_width().min(302.0);
            let hist = self.hist.as_ref();
            changed |= curve_editor(ui, &mut self.params.curve, self.curve_channel, side, hist);
            ui.add_space(8.0);
            ui.label(
                eframe::egui::RichText::new("直方图铺底　·　单击加点　·　拖动调整　·　双击删点")
                    .size(11.5)
                    .color(theme::TEXT_MUTE),
            );
        } else {
            changed |= slider_list(ui, &mut self.params, CURVE_KEYS);
        }
        changed
    }

    /// 颜色分级页：色轮 + 明亮度 + 混合/平衡。
    fn grading_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        let mut changed = false;
        sub_tabs(ui, &GRADING_TABS, &mut self.grading_tab);
        ui.add_space(12.0);

        let zone = GRADING_ZONES[self.grading_tab];
        let hue_key = format!("grading.{zone}.hue");
        let sat_key = format!("grading.{zone}.saturation");
        let lum_key = format!("grading.{zone}.luminance");
        let hue = chroma_ui::get_value(&self.params, &hue_key);
        let sat = chroma_ui::get_value(&self.params, &sat_key);

        let side = ui.available_width().min(286.0);
        if let Some((h, s)) = color_wheel(ui, hue, sat, side) {
            chroma_ui::set_value(&mut self.params, &hue_key, h);
            chroma_ui::set_value(&mut self.params, &sat_key, s);
            changed = true;
        }

        ui.add_space(10.0);
        ui.horizontal(|ui| {
            let dim = eframe::egui::RichText::new("色相").size(12.5).color(theme::TEXT_MUTE);
            ui.label(dim);
            ui.label(
                eframe::egui::RichText::new(format!("{}", hue.round() as i32))
                    .size(12.5)
                    .color(theme::TEXT_DIM),
            );
            ui.add_space(14.0);
            ui.label(
                eframe::egui::RichText::new("饱和度")
                    .size(12.5)
                    .color(theme::TEXT_MUTE),
            );
            ui.label(
                eframe::egui::RichText::new(format!("{}", sat.round() as i32))
                    .size(12.5)
                    .color(theme::TEXT_DIM),
            );
        });
        ui.add_space(4.0);
        changed |= slider_list(ui, &mut self.params, &[(&lum_key, "明亮度")]);
        ui.add_space(6.0);
        changed |= slider_list(ui, &mut self.params, GRADING_EXTRA);
        changed
    }

    /// 蒙版页：蒙版列表 + 形状 + 时间节点 + 局部修正。
    fn mask_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        use eframe::egui;

        let mut changed = false;
        ui.horizontal(|ui| {
            if pill(ui, "＋ 新建蒙版", true).clicked() {
                let n = self.params.local.len() + 1;
                let mut adj = LocalAdjustment::default();
                adj.name = format!("蒙版 {n}");
                self.params.local.push(adj);
                self.mask_sel = self.params.local.len() - 1;
                changed = true;
            }
            let has = !self.params.local.is_empty();
            if pill(ui, "删除", has).clicked() && has {
                let i = self.mask_sel.min(self.params.local.len() - 1);
                self.params.local.remove(i);
                self.mask_sel = i.min(self.params.local.len().saturating_sub(1));
                changed = true;
            }
        });

        if self.params.local.is_empty() {
            ui.add_space(10.0);
            ui.label(
                egui::RichText::new(
                    "还没有蒙版。新建后可以设置它在时间轴上的生效区间，并只对蒙版覆盖的区域调色。",
                )
                .size(12.5)
                .color(theme::TEXT_MUTE),
            );
            return changed;
        }

        let total = if self.has_video() {
            self.project.total_duration().max(0.01)
        } else {
            0.0
        };

        ui.add_space(6.0);
        for i in 0..self.params.local.len() {
            let adj = &self.params.local[i];
            let range = if adj.end > adj.start {
                format!("{:.2}s–{:.2}s", adj.start, adj.end)
            } else {
                format!("{:.2}s–结尾", adj.start)
            };
            let text = format!(
                "{}{}　{range}",
                adj.name,
                if adj.enabled { "" } else { "（已关）" }
            );
            let color = if adj.enabled { theme::TEXT } else { theme::TEXT_MUTE };
            let on = self.mask_sel == i;
            if ui
                .selectable_label(on, egui::RichText::new(text).size(13.0).color(color))
                .clicked()
            {
                self.mask_sel = i;
            }
        }

        let index = self.mask_sel.min(self.params.local.len() - 1);
        let mut adj = self.params.local[index].clone();

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);
        if ui.checkbox(&mut adj.enabled, "启用该蒙版").changed() {
            changed = true;
        }

        // 时间节点（项目时间轴秒数）
        ui.add_space(4.0);
        ui.label(egui::RichText::new("时间节点").size(13.0).color(theme::TEXT));
        let video = self.has_video();
        ui.horizontal(|ui| {
            if pill(ui, "入点=播放头", video).clicked() {
                adj.start = self.playhead.clamp(0.0, total);
                changed = true;
            }
            if pill(ui, "出点=播放头", video).clicked() {
                adj.set_range(adj.start, self.playhead.clamp(0.0, total));
                changed = true;
            }
            if pill(ui, "整段", true).clicked() {
                adj.start = 0.0;
                adj.end = 0.0;
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("入点").size(12.5).color(theme::TEXT_MUTE));
            let r1 = ui.add(
                egui::DragValue::new(&mut adj.start)
                    .speed(0.02)
                    .range(0.0..=total)
                    .suffix(" s"),
            );
            ui.label(egui::RichText::new("出点").size(12.5).color(theme::TEXT_MUTE));
            let r2 = ui.add(
                egui::DragValue::new(&mut adj.end)
                    .speed(0.02)
                    .range(0.0..=total)
                    .suffix(" s"),
            );
            if r1.changed() || r2.changed() {
                changed = true;
            }
        });
        ui.label(
            egui::RichText::new("出点填 0 表示从入点一直生效到结尾；播放头落在区间内时蒙版才参与渲染。")
                .size(11.5)
                .color(theme::TEXT_MUTE),
        );

        // 形状
        ui.add_space(8.0);
        let radial = matches!(adj.mask, Mask::Radial { .. });
        ui.horizontal(|ui| {
            if ui
                .selectable_label(!radial, egui::RichText::new("线性渐变").size(12.5))
                .clicked()
                && radial
            {
                adj.mask = Mask::Linear {
                    x0: 0.0,
                    y0: 0.0,
                    x1: 0.0,
                    y1: 1.0,
                    invert: false,
                };
                changed = true;
            }
            if ui
                .selectable_label(radial, egui::RichText::new("径向渐变").size(12.5))
                .clicked()
                && !radial
            {
                adj.mask = Mask::Radial {
                    cx: 0.5,
                    cy: 0.5,
                    rx: 0.3,
                    ry: 0.3,
                    angle_deg: 0.0,
                    feather: 0.5,
                    invert: false,
                };
                changed = true;
            }
        });
        ui.add_space(2.0);
        match &mut adj.mask {
            Mask::Linear { x0, y0, x1, y1, .. } => {
                changed |= slider_row(ui, "起点 X", x0, 0.0, 1.0, 0.01, None);
                changed |= slider_row(ui, "起点 Y", y0, 0.0, 1.0, 0.01, None);
                changed |= slider_row(ui, "终点 X", x1, 0.0, 1.0, 0.01, None);
                changed |= slider_row(ui, "终点 Y", y1, 0.0, 1.0, 0.01, None);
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
                changed |= slider_row(ui, "中心 X", cx, 0.0, 1.0, 0.01, None);
                changed |= slider_row(ui, "中心 Y", cy, 0.0, 1.0, 0.01, None);
                changed |= slider_row(ui, "半径 X", rx, 0.02, 1.5, 0.01, None);
                changed |= slider_row(ui, "半径 Y", ry, 0.02, 1.5, 0.01, None);
                changed |= slider_row(ui, "旋转", angle_deg, -180.0, 180.0, 1.0, None);
                changed |= slider_row(ui, "羽化", feather, 0.0, 1.0, 0.01, None);
            }
            Mask::Brush { .. } | Mask::Raster { .. } => {
                ui.label(
                    egui::RichText::new("该蒙版来自外部数据，形状只能在其来源工具里修改。")
                        .size(11.5)
                        .color(theme::TEXT_MUTE),
                );
            }
        }
        let mut invert = adj.mask.invert();
        if ui.checkbox(&mut invert, "反向").changed() {
            changed = true;
            match &mut adj.mask {
                Mask::Linear { invert: v, .. }
                | Mask::Radial { invert: v, .. }
                | Mask::Brush { invert: v, .. }
                | Mask::Raster { invert: v, .. } => *v = invert,
            }
        }

        // 局部修正
        ui.add_space(8.0);
        ui.label(egui::RichText::new("局部调整").size(13.0).color(theme::TEXT));
        let c = &mut adj.correction;
        changed |= slider_row(ui, "曝光", &mut c.exposure, -5.0, 5.0, 0.05, None);
        changed |= slider_row(ui, "对比度", &mut c.contrast, -100.0, 100.0, 1.0, None);
        changed |= slider_row(ui, "高光", &mut c.highlights, -100.0, 100.0, 1.0, None);
        changed |= slider_row(ui, "阴影", &mut c.shadows, -100.0, 100.0, 1.0, None);
        changed |= slider_row(ui, "饱和度", &mut c.saturation, -100.0, 100.0, 1.0, None);
        changed |= slider_row(ui, "清晰度", &mut c.clarity, -100.0, 100.0, 1.0, None);

        if changed {
            self.params.local[index] = adj;
        }
        changed
    }

    /// 裁切与比例页：比例预设 / 自定义比例 / 四边裁切。
    fn crop_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        use eframe::egui;

        let mut g = self.params.geometry.clone();
        let mut changed = false;

        ui.label(egui::RichText::new("输出比例").size(13.0).color(theme::TEXT));
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
            for (i, label) in ASPECT_PRESETS.iter().enumerate() {
                let on = g.aspect.preset == i;
                let btn = egui::Button::new(
                    egui::RichText::new(*label).size(12.5).color(if on {
                        egui::Color32::WHITE
                    } else {
                        theme::TEXT_DIM
                    }),
                )
                .fill(if on { theme::ACCENT } else { theme::CHIP })
                .rounding(9.0)
                .min_size(egui::vec2(0.0, 28.0));
                if ui.add(btn).clicked() {
                    g.aspect.preset = i;
                    changed = true;
                }
            }
        });

        if g.aspect.preset == 6 {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("宽").size(12.5).color(theme::TEXT_MUTE));
                let r1 = ui.add(
                    egui::DragValue::new(&mut g.aspect.custom_w)
                        .speed(0.1)
                        .range(0.1..=100.0),
                );
                ui.label(egui::RichText::new("高").size(12.5).color(theme::TEXT_MUTE));
                let r2 = ui.add(
                    egui::DragValue::new(&mut g.aspect.custom_h)
                        .speed(0.1)
                        .range(0.1..=100.0),
                );
                if r1.changed() || r2.changed() {
                    changed = true;
                }
            });
        }

        ui.add_space(10.0);
        ui.label(egui::RichText::new("裁切（%）").size(13.0).color(theme::TEXT));
        let mut left = g.crop.left * 100.0;
        if slider_row(ui, "左侧", &mut left, 0.0, 45.0, 1.0, None) {
            g.crop.left = left / 100.0;
            changed = true;
        }
        let mut right = g.crop.right * 100.0;
        if slider_row(ui, "右侧", &mut right, 0.0, 45.0, 1.0, None) {
            g.crop.right = right / 100.0;
            changed = true;
        }
        let mut top = g.crop.top * 100.0;
        if slider_row(ui, "顶部", &mut top, 0.0, 45.0, 1.0, None) {
            g.crop.top = top / 100.0;
            changed = true;
        }
        let mut bottom = g.crop.bottom * 100.0;
        if slider_row(ui, "底部", &mut bottom, 0.0, 45.0, 1.0, None) {
            g.crop.bottom = bottom / 100.0;
            changed = true;
        }
        g.crop = g.crop.clamped();

        let (sw, sh) = match &self.source {
            Some(img) => (img.width, img.height.max(2)),
            None => (
                (self.project.width as usize).max(2),
                (self.project.height as usize).max(2),
            ),
        };
        let (ow, oh) = g.canvas_size(sw, sh);
        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(format!("输出 {ow}×{oh} · 比例 {}", g.aspect.label()))
                .size(12.5)
                .color(theme::TEXT_DIM),
        );
        ui.label(
            egui::RichText::new("比例采用「包含」语义：画面完整保留，多出的方向补黑边。")
                .size(11.5)
                .color(theme::TEXT_MUTE),
        );
        ui.add_space(4.0);
        if pill(ui, "重置画幅", !g.is_identity()).clicked() {
            g = Geometry::default();
            changed = true;
        }

        if changed {
            self.params.geometry = g;
        }
        changed
    }

    /// LUT 页：载入 .cube、移除、强度。
    fn lut_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        use eframe::egui;

        let mut changed = false;
        ui.horizontal(|ui| {
            if pill(ui, "载入 .cube…", true).clicked() {
                self.pick_lut();
                changed = true;
            }
            if pill(ui, "移除", !self.params.lut.path.is_empty()).clicked() {
                self.clear_lut();
                changed = true;
            }
        });

        ui.add_space(8.0);
        if self.params.lut.path.is_empty() {
            ui.label(
                egui::RichText::new("载入一个 .cube 文件（支持 1D 与 3D），再调整强度即可整体套色。")
                    .size(12.5)
                    .color(theme::TEXT_MUTE),
            );
            return changed;
        }

        ui.label(
            egui::RichText::new(&self.params.lut.name)
                .size(14.0)
                .color(theme::TEXT),
        );
        let meta = match self.lut.as_ref() {
            Some(l) => l.label(),
            None => "未载入（文件缺失或解析失败）".to_string(),
        };
        ui.label(
            egui::RichText::new(meta)
                .size(11.5)
                .color(theme::TEXT_MUTE),
        );
        ui.add_space(6.0);
        changed |= slider_list(ui, &mut self.params, &[("lut.strength", "强度")]);
        ui.add_space(4.0);
        if pill(ui, "重新载入", true).clicked() {
            self.reload_lut();
            changed = true;
        }
        ui.label(
            egui::RichText::new("LUT 在调色之后套用，强度 0 时画面与不套用完全一致。")
                .size(11.5)
                .color(theme::TEXT_MUTE),
        );
        changed
    }

    fn pick_lut(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Cube LUT", &["cube", "CUBE", "Cube"])
            .pick_file()
        else {
            return;
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                self.status = format!("读取 LUT 失败：{e}");
                return;
            }
        };
        match chroma_color::lut::Lut::parse(&text) {
            Ok(lut) => {
                let name = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "LUT".to_string());
                self.params.lut.path = path.display().to_string();
                self.params.lut.name = name;
                if self.params.lut.strength <= 0.0 {
                    self.params.lut.strength = 100.0;
                }
                self.lut = Some(lut);
                self.status = format!("已载入 LUT {}", path.display());
            }
            Err(e) => self.status = format!("LUT 解析失败：{e}"),
        }
    }

    fn clear_lut(&mut self) {
        self.params.lut = chroma_color::LutSettings::default();
        self.lut = None;
        self.status = "已移除 LUT".to_string();
    }

    /// 打开工程后按保存的路径重新载入 LUT（文件丢失时静默置空）。
    fn reload_lut(&mut self) {
        if self.params.lut.path.is_empty() {
            self.lut = None;
            return;
        }
        self.lut = std::fs::read_to_string(&self.params.lut.path)
            .ok()
            .and_then(|text| chroma_color::lut::Lut::parse(&text).ok());
    }

    /// 预设页：内部 JSON 预设的载入 / 保存，以及 Lightroom `.xmp` 的导入导出。
    fn preset_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        use eframe::egui;

        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            if pill(ui, "载入预设…", true).clicked() {
                changed |= self.load_preset();
            }
            if pill(ui, "保存预设…", true).clicked() {
                self.save_preset();
            }
        });
        ui.add_space(6.0);
        if pill(ui, "导出 Lightroom 预设…", true).clicked() {
            self.export_lr_preset();
        }

        // 我的预设：导入过的 .json / .xmp 一直留在这里，点一下就能重新套用。
        ui.add_space(16.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("我的预设")
                    .size(13.0)
                    .color(theme::TEXT),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("{} 个", self.presets.len()))
                        .size(11.0)
                        .color(theme::TEXT_MUTE),
                );
            });
        });
        ui.add_space(4.0);
        if self.presets.is_empty() {
            ui.label(
                egui::RichText::new("导入过的 .xmp / .json 预设会自动收进这里。")
                    .size(11.5)
                    .color(theme::TEXT_MUTE),
            );
        } else {
            for preset in self.presets.clone() {
                let mut apply = false;
                let mut delete = false;
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "{}　{}",
                            preset.name,
                            if preset.lr { "LR" } else { "Chroma" }
                        ))
                        .size(12.0)
                        .color(theme::TEXT_DIM),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if pill(ui, "删除", true).clicked() {
                            delete = true;
                        }
                        if pill(ui, "应用", true).clicked() {
                            apply = true;
                        }
                    });
                });
                if apply {
                    changed |= self.apply_preset_file(&preset.path);
                }
                if delete {
                    store::delete_preset(&preset);
                    self.refresh_presets();
                }
                ui.add_space(4.0);
            }
        }

        ui.add_space(14.0);
        ui.label(
            egui::RichText::new("Chroma 预设（.json）")
                .size(13.0)
                .color(theme::TEXT),
        );
        ui.add_space(3.0);
        ui.label(
            egui::RichText::new(
                "保存当前全部参数：基础、HSL、曲线、颜色分级、细节、效果，以及蒙版、时间范围、裁切比例与 LUT。载入后完全还原。",
            )
            .size(11.5)
            .color(theme::TEXT_MUTE),
        );

        ui.add_space(14.0);
        ui.label(
            egui::RichText::new("与 Lightroom 同步（.xmp）")
                .size(13.0)
                .color(theme::TEXT),
        );
        ui.add_space(3.0);
        ui.label(
            egui::RichText::new(
                "导出的 .xmp 可直接在 Lightroom 的预设面板导入；载入时也可以选 .xmp，只同步调色参数，蒙版、裁切与 LUT 会回到默认。",
            )
            .size(11.5)
            .color(theme::TEXT_MUTE),
        );
        changed
    }

    /// 载入预设：`.json` 还原全部参数，`.xmp` 只取 Lightroom 的调色部分。
    fn load_preset(&mut self) -> bool {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("预设文件", &["json", "xmp"])
            .add_filter("Chroma 预设", &["json"])
            .add_filter("Lightroom 预设", &["xmp"])
            .pick_file()
        else {
            return false;
        };
        if !self.apply_preset_file(&path) {
            return false;
        }
        // 导入过的预设自动进素材库，下次直接在预设页点选。
        match store::import_preset(&path) {
            Ok(saved) => {
                self.status = format!("已载入预设「{}」，并加入素材库", saved.name);
                self.refresh_presets();
            }
            Err(e) => self.status = format!("预设已应用，但未能加入素材库：{e}"),
        }
        true
    }

    /// 应用磁盘上的预设文件（素材库里的条目也走这里）。
    fn apply_preset_file(&mut self, path: &Path) -> bool {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                self.status = format!("读取预设失败：{e}");
                return false;
            }
        };
        let is_xmp = path
            .extension()
            .map(|e| e.eq_ignore_ascii_case("xmp"))
            .unwrap_or(false);
        let params = if is_xmp {
            match chroma_color::preset::from_xmp(&text) {
                Ok(p) => p,
                Err(e) => {
                    self.status = format!("载入 Lightroom 预设失败：{e}");
                    return false;
                }
            }
        } else {
            match serde_json::from_str::<GradeParams>(&text) {
                Ok(p) => p,
                Err(e) => {
                    self.status = format!("载入预设失败：{e}");
                    return false;
                }
            }
        };
        self.adopt_params(params);
        let kind = if is_xmp { "Lightroom" } else { "Chroma" };
        self.status = format!("已载入{kind}预设 {}", path.display());
        true
    }

    /// 重新扫描预设素材库。
    fn refresh_presets(&mut self) {
        self.presets = store::list_presets();
    }

    /// 保存内部 JSON 预设（包含蒙版 / 裁切 / LUT 等 Chroma 扩展）。
    fn save_preset(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("Chroma 预设.json")
            .add_filter("Chroma 预设", &["json"])
            .save_file()
        else {
            return;
        };
        let json = match serde_json::to_string_pretty(&self.params) {
            Ok(j) => j,
            Err(e) => {
                self.status = format!("生成预设失败：{e}");
                return;
            }
        };
        match std::fs::write(&path, json) {
            Ok(()) => self.status = format!("已保存预设 {}", path.display()),
            Err(e) => self.status = format!("保存预设失败：{e}"),
        }
    }

    /// 导出 Lightroom 可直接导入的 `.xmp` 预设。
    fn export_lr_preset(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("Chroma.xmp")
            .add_filter("Lightroom 预设", &["xmp"])
            .save_file()
        else {
            return;
        };
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "Chroma".to_string());
        let text = chroma_color::preset::to_xmp(&self.params, &name);
        match std::fs::write(&path, text) {
            Ok(()) => self.status = format!("已导出 Lightroom 预设 {}", path.display()),
            Err(e) => self.status = format!("导出 Lightroom 预设失败：{e}"),
        }
    }

    /// 替换整份参数后的收尾：重载 LUT、选中项归位并让预览重算。
    fn adopt_params(&mut self, params: GradeParams) {
        self.params = params;
        self.mask_sel = self
            .mask_sel
            .min(self.params.local.len().saturating_sub(1));
        self.reload_lut();
        self.dirty = true;
        self.video_tex_key = None;
    }

    // ---------- 预览音频 ----------

    /// 保证音频设备已打开（首次播放时才初始化，避免影响启动）。
    fn ensure_audio(&mut self) -> bool {
        if self.audio_handle.is_some() {
            return true;
        }
        match rodio::OutputStream::try_default() {
            Ok((stream, handle)) => {
                self.audio_out = Some(stream);
                self.audio_handle = Some(handle);
                true
            }
            Err(e) => {
                self.status = format!("音频输出不可用：{e}");
                false
            }
        }
    }

    fn stop_audio(&mut self) {
        if let Some(sink) = self.audio_sink.take() {
            sink.stop();
        }
        // 后台还在起的那个也丢掉：接收端一断，线程里的 ffmpeg 会被一起收掉。
        self.pending_audio = None;
        self.audio_clip = None;
        self.audio_started = None;
    }

    /// 从片段 `idx` 的 `local` 秒处开始播音频。
    fn start_audio(&mut self, idx: usize, local: f64) {
        self.stop_audio();
        let Some(clip) = self.project.clips.get(idx).cloned() else {
            return;
        };
        if !clip.has_audio || self.audio_volume <= 0.0 {
            return;
        }
        if !self.ensure_audio() {
            return;
        }
        // 连续素材（切分出来的相邻段）一路放到底，不在切点重启音频：
        // 重启要重新起一个 ffmpeg，在界面线程上会卡住一下，短段连播时最明显。
        let last = Self::contiguous_run_end(&self.project.clips, idx);
        let run_out = self
            .project
            .clips
            .get(last)
            .map_or(clip.out_s, |c| c.out_s);
        let dur = run_out - (clip.in_s + local);
        if dur <= 0.03 {
            return;
        }
        // 起进程放到后台线程：界面线程只记下「正在起」，下一帧再看有没有就绪。
        let path = PathBuf::from(&clip.path);
        let from = clip.in_s + local;
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let _ = tx.send(FfmpegAudio::open(&path, from, dur));
        });
        self.pending_audio = Some(PendingAudio { rx, clip: idx });
        self.audio_clip = Some(idx);
        self.audio_pos = self.playhead;
    }

    /// 后台起好的音频解码就绪后接到输出上。
    fn poll_pending_audio(&mut self) {
        let Some(pending) = self.pending_audio.take() else {
            return;
        };
        match pending.rx.try_recv() {
            Ok(Ok(src)) => self.play_audio_sink(pending.clip, src),
            Ok(Err(e)) => {
                self.status = e;
                self.audio_clip = None;
            }
            Err(TryRecvError::Empty) => self.pending_audio = Some(pending),
            Err(TryRecvError::Disconnected) => self.audio_clip = None,
        }
    }

    fn play_audio_sink(&mut self, idx: usize, src: FfmpegAudio) {
        let Some(handle) = self.audio_handle.as_ref() else {
            return;
        };
        match rodio::Sink::try_new(handle) {
            Ok(sink) => {
                sink.set_volume(self.audio_volume);
                sink.append(src);
                self.audio_sink = Some(sink);
                self.audio_clip = Some(idx);
                self.audio_started = Some(std::time::Instant::now());
            }
            Err(e) => {
                self.status = format!("音频输出失败：{e}");
                self.audio_clip = None;
            }
        }
    }

    /// 每帧对齐音频与播放头：暂停、跳转、换片段时停止或重启。
    fn sync_audio(&mut self) {
        // 后台起好的音频一到就接上（这一步不做任何耗时操作）。
        self.poll_pending_audio();
        if let Some(sink) = &self.audio_sink {
            sink.set_volume(self.audio_volume);
        }
        let target = if self.playing && self.has_video() && !self.scrubbing && !self.play_wait_frame {
            self.project.top_clip_at(self.playhead)
        } else {
            None
        };
        let Some((idx, local)) = target else {
            self.stop_audio();
            self.audio_pos = self.playhead;
            return;
        };
        // 同一条连续素材里的片段共用一条音频流，跨切点时不重启；
        // 还在后台起的那条也算数，否则每帧都会再起一个。
        let same_clip = (self.audio_sink.is_some() || self.pending_audio.is_some())
            && self.audio_clip.map_or(false, |a| {
                a <= idx && idx <= Self::contiguous_run_end(&self.project.clips, a)
            });
        // 上一帧到这一帧之间播放头跳了，说明用户拖动/点了时间轴。
        let jumped = (self.playhead - self.audio_pos).abs() > 0.4;
        self.audio_pos = self.playhead;
        if same_clip && !jumped {
            return;
        }
        // 拖动会连续触发跳转，限制重启频率，避免管道反复启停。
        if jumped {
            if let Some(t) = self.audio_started {
                if t.elapsed() < std::time::Duration::from_millis(300) {
                    return;
                }
            }
        }
        self.start_audio(idx, local);
    }

    // ---------- 撤销 / 重做 ----------

    fn snapshot(&self) -> Snapshot {
        Snapshot::new(&self.project, &self.params)
    }

    /// 把当前状态记入撤销栈（只在松手/非拖动时调用）。
    fn commit_undo(&mut self) {
        let snap = self.snapshot();
        if self.undo.last().map(|s| s.same(&snap)).unwrap_or(false) {
            return;
        }
        self.undo.push(snap);
        if self.undo.len() > 64 {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.autosave();
    }

    /// 每帧末尾同步撤销栈：拖动过程中不记录，松手后才落一步，
    /// 这样一次拖动只占一条撤销记录，而不是每帧一条。
    fn sync_undo(&mut self, ctx: &eframe::egui::Context) {
        let cur = self.snapshot();
        let changed = self.undo.last().map(|s| !s.same(&cur)).unwrap_or(true);
        if changed && !ctx.input(|i| i.pointer.any_down()) {
            self.commit_undo();
        }
    }

    /// 撤销后重新打开素材库式的整体重置（恢复片段后缓存要重建）。
    fn restore_snapshot(&mut self, s: Snapshot, ctx: &eframe::egui::Context) {
        let clips_changed = self.project.clips != s.clips;
        self.project.clips = s.clips;
        self.project.width = s.width;
        self.project.height = s.height;
        self.project.fps = s.fps;
        self.adopt_params(s.params);
        self.playing = false;
        self.play_stream = None;
        self.pending_stream = None;
        self.last_frame_time = None;
        self.clear_video_preview();
        self.scrubbing = false;
        self.playhead = self.playhead.min(self.project.total_duration().max(0.0));
        self.selected = if self.project.clips.is_empty() {
            None
        } else {
            Some(self.selected.unwrap_or(0).min(self.project.clips.len() - 1))
        };
        if clips_changed {
            self.caches = vec![None; self.project.clips.len()];
            self.decode_progress = vec![None; self.project.clips.len()];
            self.pending_decode.clear();
            let indices: Vec<usize> = (0..self.project.clips.len()).collect();
            self.start_decode(ctx, indices);
        }
    }

    fn undo_step(&mut self, ctx: &eframe::egui::Context) {
        let cur = self.snapshot();
        let same_as_top = self.undo.last().map(|s| s.same(&cur)).unwrap_or(false);
        if same_as_top {
            if self.undo.len() < 2 {
                self.status = "没有可撤销的操作".to_string();
                return;
            }
            self.undo.pop();
        }
        let Some(prev) = self.undo.last().cloned() else {
            return;
        };
        self.redo.push(cur);
        self.restore_snapshot(prev, ctx);
        self.autosave();
        self.status = "已撤销".to_string();
    }

    fn redo_step(&mut self, ctx: &eframe::egui::Context) {
        let Some(next) = self.redo.pop() else {
            self.status = "没有可重做的操作".to_string();
            return;
        };
        self.undo.push(next.clone());
        if self.undo.len() > 64 {
            self.undo.remove(0);
        }
        self.restore_snapshot(next, ctx);
        self.autosave();
        self.status = "已重做".to_string();
    }

    fn reset_undo(&mut self) {
        self.undo.clear();
        self.undo.push(self.snapshot());
        self.redo.clear();
    }

    /// 重置当前页面上的参数（回到出厂默认值）。
    fn reset_page(&mut self) {
        let defaults = GradeParams::default();
        let mut keys: Vec<String> = Vec::new();
        let list = match self.page {
            ToolPage::Light => LIGHT_KEYS,
            ToolPage::Color => COLOR_KEYS,
            ToolPage::Effects => EFFECT_KEYS[self.effect_tab],
            ToolPage::Curve => CURVE_KEYS,
            ToolPage::Detail => DETAIL_KEYS,
            ToolPage::Grading => GRADING_KEYS[self.grading_tab],
            ToolPage::Hsl | ToolPage::Mask | ToolPage::Crop | ToolPage::Lut | ToolPage::Preset => {
                &[]
            }
        };
        keys.extend(list.iter().map(|(k, _)| k.to_string()));
        if self.page == ToolPage::Hsl {
            let band = BANDS[self.hsl_band].0;
            for field in ["hue", "saturation", "luminance"] {
                keys.push(format!("hsl.{band}.{field}"));
            }
        }
        if self.page == ToolPage::Grading {
            keys.extend(GRADING_EXTRA.iter().map(|(k, _)| k.to_string()));
        }
        if self.page == ToolPage::Curve {
            self.params.curve.point_rgb.clear();
            self.params.curve.point_red.clear();
            self.params.curve.point_green.clear();
            self.params.curve.point_blue.clear();
            self.params.curve.shadow_split = defaults.curve.shadow_split;
            self.params.curve.mid_split = defaults.curve.mid_split;
            self.params.curve.highlight_split = defaults.curve.highlight_split;
        }
        if self.page == ToolPage::Crop {
            self.params.geometry = Geometry::default();
        }
        if self.page == ToolPage::Lut {
            self.params.lut = chroma_color::LutSettings::default();
            self.lut = None;
        }
        if self.page == ToolPage::Mask {
            self.params.local.clear();
            self.mask_sel = 0;
        }
        for key in &keys {
            let v = chroma_ui::get_value(&defaults, key);
            chroma_ui::set_value(&mut self.params, key, v);
        }
        self.dirty = true;
        self.video_tex_key = None;
        self.status = "已重置当前页面".to_string();
    }

    /// 目标轨道上的时间区间是否空闲（拖动换轨用）。
    fn track_span_free(&self, index: usize, track: usize, start: f64, dur: f64) -> bool {
        !self.project.clips.iter().enumerate().any(|(i, c)| {
            i != index
                && c.track == track
                && start < c.end_s() - 1e-4
                && start + dur > c.start_s + 1e-4
        })
    }

    /// 同轨内把片段推离已有片段，保证不重叠。
    fn clamp_start_on_track(&self, index: usize, track: usize, start: f64, dur: f64) -> f64 {
        let mut start = start.max(0.0);
        for _ in 0..self.project.clips.len().max(1) {
            let mut moved = false;
            for (i, c) in self.project.clips.iter().enumerate() {
                if i == index || c.track != track {
                    continue;
                }
                let (s, e) = (c.start_s, c.end_s());
                if start < e - 1e-4 && start + dur > s + 1e-4 {
                    // 越过对方中点就推到右边，否则退到左边。
                    if start + dur / 2.0 >= (s + e) / 2.0 {
                        start = e;
                    } else {
                        start = (s - dur).max(0.0);
                    }
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        start
    }

    /// 时间轴拖动：水平挪起点（吸附播放头/片段边缘），纵向换轨（目标轨必须够空）。
    #[allow(clippy::too_many_arguments)]
    fn drag_clip_on_timeline(
        &mut self,
        index: usize,
        grab: f64,
        pointer: eframe::egui::Pos2,
        rect: eframe::egui::Rect,
        x0: f32,
        track_w: f32,
        total: f64,
        rows: usize,
    ) {
        if track_w <= 1.0 || index >= self.project.clips.len() {
            return;
        }
        let dur = self.project.clips[index].duration();
        let sec_per_px = total / track_w as f64;
        let mut start = ((pointer.x - x0) as f64 * sec_per_px - grab).max(0.0);

        // 吸附：片头或片尾贴住播放头、其它片段的边缘（8 像素以内）。
        let mut best = start;
        let mut best_d = sec_per_px * 8.0;
        let playhead = self.playhead;
        let edges = std::iter::once(playhead).chain(
            self.project
                .clips
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != index)
                .flat_map(|(_, c)| [c.start_s, c.end_s()]),
        );
        for edge in edges {
            for cand in [start, start + dur] {
                let d = (cand - edge).abs();
                if d < best_d {
                    best_d = d;
                    best = start + (edge - cand);
                }
            }
        }
        start = best.max(0.0);

        // 纵向换轨：行号就是目标轨道。
        let row = (((rect.bottom() - pointer.y) / TRACK_ROW_H).floor() as isize)
            .clamp(0, rows as isize - 1) as usize;
        let mut track = self.project.clips[index].track;
        if row != track && self.track_span_free(index, row, start, dur) {
            track = row;
        }
        let start = self.clamp_start_on_track(index, track, start, dur);

        let clip = &mut self.project.clips[index];
        clip.start_s = start;
        clip.track = track;
    }

    fn timeline_panel(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;

        let total = self.project.total_duration().max(0.001);
        let rows = self.project.timeline_rows();
        let frame = egui::Frame::none()
            .fill(theme::RAIL)
            .stroke(egui::Stroke::new(1.0_f32, theme::LINE))
            .inner_margin(egui::Margin {
                left: 12.0,
                right: 12.0,
                top: 6.0,
                bottom: 10.0,
            });
        egui::TopBottomPanel::bottom("timeline")
            .resizable(false)
            .exact_height(58.0 + rows as f32 * TRACK_ROW_H + 8.0)
            .frame(frame)
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let playing = self.playing;
                    if tool_icon(ui, "播放 / 暂停", |p, c| {
                        draw_play_pause(p, c, playing, theme::TEXT)
                    })
                    .clicked()
                    {
                        if self.playing {
                            self.playing = false;
                        } else {
                            if self.playhead >= total - 1e-6 {
                                self.playhead = 0.0;
                                self.reset_play_position();
                            }
                            self.playing = true;
                        }
                    }
                    if tool_icon(ui, "上一帧", |p, c| draw_step(p, c, false, theme::TEXT_DIM)).clicked()
                    {
                        self.step_frame(-1);
                    }
                    if tool_icon(ui, "下一帧", |p, c| draw_step(p, c, true, theme::TEXT_DIM)).clicked()
                    {
                        self.step_frame(1);
                    }
                    if tool_icon(ui, "在播放头分割", |p, c| draw_split(p, c, theme::TEXT_DIM)).clicked()
                        && self.project.top_clip_at(self.playhead).is_some()
                    {
                        self.split_at_playhead(ctx);
                    }
                    if tool_icon(ui, "删除选中片段", |p, c| draw_trash(p, c, theme::TEXT_DIM)).clicked()
                        && self.selected.is_some()
                    {
                        self.delete_selected();
                    }
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{} / {}",
                            fmt_time(self.playhead),
                            fmt_time(total)
                        ))
                        .size(12.5)
                        .color(theme::TEXT_DIM),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{}×{} · {:.2}fps",
                            self.project.width, self.project.height, self.project.fps
                        ))
                        .size(11.5)
                        .color(theme::TEXT_MUTE),
                    );

                    // 选中片段的入点 / 出点精调
                    let sel = self.selected.and_then(|i| {
                        self.project
                            .clips
                            .get(i)
                            .map(|c| (i, c.in_s, c.out_s, c.src_duration))
                    });
                    if let Some((index, mut in_s, mut out_s, src_dur)) = sel {
                        // 片段长度上限：既不能超过素材本身，也不能撞上同轨后一个片段。
                        let (clip_track, clip_start) = {
                            let c = &self.project.clips[index];
                            (c.track, c.start_s)
                        };
                        let next_start = self
                            .project
                            .clips
                            .iter()
                            .enumerate()
                            .filter(|(i, c)| {
                                *i != index && c.track == clip_track && c.start_s > clip_start + 1e-6
                            })
                            .map(|(_, c)| c.start_s)
                            .fold(f64::INFINITY, f64::min);
                        let max_dur = src_dur.min(next_start - clip_start).max(0.05);
                        ui.separator();
                        ui.label("入点");
                        let in_resp = ui.add(
                            egui::DragValue::new(&mut in_s)
                                .speed(0.01)
                                .range((out_s - max_dur).max(0.0)..=(out_s - 0.05).max(0.0))
                                .suffix(" s"),
                        );
                        ui.label("出点");
                        let out_resp = ui.add(
                            egui::DragValue::new(&mut out_s)
                                .speed(0.01)
                                .range((in_s + 0.05)..=(in_s + max_dur).min(src_dur))
                                .suffix(" s"),
                        );
                        if in_resp.changed() || out_resp.changed() {
                            let clip = &mut self.project.clips[index];
                            clip.out_s = out_s.clamp(clip.in_s + 0.05, src_dur);
                            clip.in_s = in_s.clamp((clip.out_s - max_dur).max(0.0), (clip.out_s - 0.05).max(0.0));
                            // 缓存已经覆盖新范围就直接复用，拖动入出点即时生效。
                            let covered = self
                                .caches
                                .get(index)
                                .and_then(|c| c.as_ref())
                                .map(|c| {
                                    let span = c.frames.len() as f64 / c.fps.max(1.0);
                                    clip.in_s + 1e-3 >= c.base_in
                                        && clip.out_s <= c.base_in + span + 1e-3
                                })
                                .unwrap_or(false);
                            if !covered {
                                if !self.pending_decode.iter().any(|(i, ..)| *i == index) {
                                    self.pending_decode.push((index, clip.in_s, clip.out_s));
                                }
                                if let Some(slot) = self.caches.get_mut(index) {
                                    *slot = None;
                                }
                            }
                            self.video_tex_key = None;
                            self.playhead = self.playhead.min(self.project.total_duration());
                        }
                    }
                });

                ui.add_space(6.0);

                // 时间轴条：V1 在最下方，向上可以拖出新轨道。
                let rows = self.project.timeline_rows();
                let height = rows as f32 * TRACK_ROW_H + 8.0;
                let (rect, resp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), height),
                    egui::Sense::click_and_drag(),
                );
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 8.0, egui::Color32::from_rgb(25, 25, 28));
                // 拖动时间轴时先不重开解码流（每帧重启 ffmpeg 太浪费）。
                self.scrubbing = resp.dragged();

                // 左侧留出轨道头，右侧是时间轴内容区。
                let x0 = rect.left() + 50.0;
                let track_w = (rect.width() - 50.0).max(1.0);
                let time_to_x = |t: f64| x0 + (t / total).clamp(0.0, 1.0) as f32 * track_w;
                let x_to_time = |x: f32| (((x - x0) / track_w) as f64 * total).clamp(0.0, total);

                for row in 0..rows {
                    let y = rect.bottom() - (row + 1) as f32 * TRACK_ROW_H;
                    if row % 2 == 0 {
                        let band = egui::Rect::from_min_size(
                            egui::pos2(x0, y),
                            egui::vec2(track_w, TRACK_ROW_H),
                        );
                        painter.rect_filled(band, 0.0, egui::Color32::from_rgb(30, 30, 34));
                    }
                    painter.line_segment(
                        [egui::pos2(x0, y), egui::pos2(rect.right(), y)],
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(36, 36, 41)),
                    );
                }

                // 轨道头：深一层底色 + 右分隔线，标签压在它上面。
                let head = egui::Rect::from_min_max(
                    rect.min,
                    egui::pos2(rect.left() + 46.0, rect.bottom()),
                );
                painter.rect_filled(
                    head,
                    egui::Rounding {
                        nw: 8.0,
                        sw: 8.0,
                        ne: 0.0,
                        se: 0.0,
                    },
                    egui::Color32::from_rgb(32, 32, 37),
                );
                painter.line_segment(
                    [
                        egui::pos2(rect.left() + 46.0, rect.top() + 4.0),
                        egui::pos2(rect.left() + 46.0, rect.bottom() - 4.0),
                    ],
                    egui::Stroke::new(1.0_f32, theme::LINE),
                );
                for row in 0..rows {
                    let y = rect.bottom() - (row + 1) as f32 * TRACK_ROW_H;
                    let used = self.project.clips.iter().any(|c| c.track == row);
                    painter.text(
                        egui::pos2(rect.left() + 14.0, y + TRACK_ROW_H / 2.0),
                        egui::Align2::LEFT_CENTER,
                        format!("V{}", row + 1),
                        egui::FontId::proportional(11.0),
                        if used { theme::TEXT_DIM } else { theme::TEXT_MUTE },
                    );
                }

                for (i, clip) in self.project.clips.iter().enumerate() {
                    let row = clip.track.min(rows - 1);
                    let y = rect.bottom() - (row + 1) as f32 * TRACK_ROW_H;
                    let left = time_to_x(clip.start_s);
                    let right = time_to_x(clip.end_s());
                    let bar = egui::Rect::from_min_size(
                        egui::pos2(left, y + 3.0),
                        egui::vec2((right - left).max(2.0), TRACK_ROW_H - 6.0),
                    );
                    let selected = self.selected == Some(i);
                    let fill = if selected {
                        egui::Color32::from_rgb(35, 74, 143)
                    } else {
                        egui::Color32::from_rgb(45, 45, 52)
                    };
                    painter.rect_filled(bar, 6.0, fill);
                    painter.rect_stroke(
                        bar,
                        6.0,
                        egui::Stroke::new(
                            1.0_f32,
                            if selected {
                                egui::Color32::from_rgb(91, 157, 255)
                            } else {
                                egui::Color32::from_rgb(64, 64, 72)
                            },
                        ),
                    );

                    // 解码进度：底部一条细线
                    if let Some(Some(p)) = self.decode_progress.get(i) {
                        if *p < 1.0 {
                            let pw = bar.width() * *p;
                            painter.rect_filled(
                                egui::Rect::from_min_size(
                                    egui::pos2(bar.left(), bar.bottom() - 4.0),
                                    egui::vec2(pw, 4.0),
                                ),
                                0.0,
                                egui::Color32::from_rgb(90, 170, 120),
                            );
                        }
                    }

                    let name = clip.display_name();
                    let label = format!("{name}  {:.1}s", clip.duration());
                    painter.text(
                        egui::pos2(bar.left() + 6.0, bar.top() + 7.0),
                        egui::Align2::LEFT_TOP,
                        truncate(&label, (bar.width() / 7.0) as usize),
                        egui::FontId::proportional(12.0),
                        egui::Color32::from_gray(225),
                    );
                }

                if self.project.clips.is_empty() {
                    let c = egui::pos2(x0 + track_w * 0.5, rect.center().y);
                    // 小胶片图标 + 参考图的空态提示。
                    let ic = egui::Rect::from_center_size(
                        c - egui::vec2(0.0, 18.0),
                        egui::vec2(22.0, 16.0),
                    );
                    painter.rect_stroke(
                        ic,
                        3.0,
                        egui::Stroke::new(1.2_f32, theme::TEXT_MUTE),
                    );
                    for i in 0..3 {
                        let x = ic.left() + 4.0 + i as f32 * 7.0;
                        painter.rect_filled(
                            egui::Rect::from_center_size(
                                egui::pos2(x, ic.top() + 5.0),
                                egui::vec2(3.0, 3.0),
                            ),
                            0.5,
                            theme::TEXT_MUTE,
                        );
                        painter.rect_filled(
                            egui::Rect::from_center_size(
                                egui::pos2(x, ic.bottom() - 5.0),
                                egui::vec2(3.0, 3.0),
                            ),
                            0.5,
                            theme::TEXT_MUTE,
                        );
                    }
                    painter.text(
                        c,
                        egui::Align2::CENTER_CENTER,
                        "素材拖拽到这里，开始你的大作吧～",
                        egui::FontId::proportional(12.5),
                        theme::TEXT_MUTE,
                    );
                }

                // 蒙版时间区间标记：底部三条细轨，最多错开 3 行。
                for (i, adj) in self.params.local.iter().enumerate() {
                    if !adj.enabled {
                        continue;
                    }
                    let x0 = time_to_x(adj.start);
                    let end = if adj.end <= adj.start { total } else { adj.end.min(total) };
                    let x1 = time_to_x(end);
                    let row = (i % 3) as f32;
                    let y = rect.bottom() - 7.0 - row * 7.0;
                    let active = self.playhead + 1e-6 >= adj.start
                        && (adj.end <= adj.start || self.playhead <= adj.end + 1e-6);
                    let color = if i == self.mask_sel {
                        egui::Color32::from_rgb(242, 196, 84)
                    } else if active {
                        egui::Color32::from_rgb(196, 164, 92)
                    } else {
                        egui::Color32::from_rgb(126, 108, 62)
                    };
                    painter.rect_filled(
                        egui::Rect::from_min_max(
                            egui::pos2(x0, y - 3.0),
                            egui::pos2((x1).max(x0 + 2.0), y),
                        ),
                        2.0,
                        color,
                    );
                }

                // 播放头
                let px = time_to_x(self.playhead);
                painter.line_segment(
                    [
                        egui::pos2(px, rect.top()),
                        egui::pos2(px, rect.bottom()),
                    ],
                    egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
                );
                painter.add(egui::Shape::convex_polygon(
                    vec![
                        egui::pos2(px - 5.0, rect.top()),
                        egui::pos2(px + 5.0, rect.top()),
                        egui::pos2(px, rect.top() + 7.0),
                    ],
                    egui::Color32::WHITE,
                    egui::Stroke::NONE,
                ));

                if resp.drag_started() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if let Some(i) =
                            hit_timeline_clip(&self.project.clips, pos, x0, track_w, total, rect.bottom(), rows)
                        {
                            self.selected = Some(i);
                            let grab = (x_to_time(pos.x) - self.project.clips[i].start_s).max(0.0);
                            self.timeline_drag = Some(TimelineDrag { index: i, grab });
                        } else {
                            self.timeline_drag = None;
                        }
                    }
                }
                if resp.dragged() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if let Some(index) = self.timeline_drag.as_ref().map(|d| d.index) {
                            let grab = self.timeline_drag.as_ref().map(|d| d.grab).unwrap_or(0.0);
                            self.drag_clip_on_timeline(index, grab, pos, rect, x0, track_w, total, rows);
                        } else {
                            // 空白处拖动：擦洗播放头。
                            self.playhead = x_to_time(pos.x);
                            self.reset_play_position();
                            self.selected = self.project.top_clip_at(self.playhead).map(|(i, _)| i);
                        }
                    }
                }
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if let Some(i) =
                            hit_timeline_clip(&self.project.clips, pos, x0, track_w, total, rect.bottom(), rows)
                        {
                            self.selected = Some(i);
                        } else {
                            self.playhead = x_to_time(pos.x);
                            self.reset_play_position();
                            self.selected = self.project.top_clip_at(self.playhead).map(|(i, _)| i);
                        }
                    }
                }
                if resp.drag_stopped() {
                    self.timeline_drag = None;
                    // 片段位置变了：清掉「只许前进」守卫，避免旧时间点把画面拦掉。
                    self.reset_play_position();
                }
            });
    }

    /// 底部细状态条。
    fn status_bar(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;
        let frame = egui::Frame::none()
            .fill(theme::RAIL)
            .inner_margin(egui::Margin {
                left: 14.0,
                right: 14.0,
                top: 3.0,
                bottom: 3.0,
            });
        egui::TopBottomPanel::bottom("status")
            .exact_height(26.0)
            .frame(frame)
            .show(ctx, |ui| {
                let mut back = false;
                ui.horizontal(|ui| {
                    if ui.small_button("← 项目").clicked() {
                        back = true;
                    }
                    if !self.project_name.is_empty() {
                        ui.label(
                            egui::RichText::new(&self.project_name)
                                .size(11.5)
                                .color(theme::TEXT_DIM),
                        );
                        ui.label(
                            egui::RichText::new("·")
                                .size(11.0)
                                .color(theme::TEXT_MUTE),
                        );
                    }
                    ui.label(
                        egui::RichText::new(&self.status)
                            .size(11.5)
                            .color(theme::TEXT_MUTE),
                    );
                    if self.export_rx.is_some() {
                        ui.add(
                            egui::ProgressBar::new(self.export_progress)
                                .desired_width(200.0)
                                .text(egui::RichText::new(&self.export_text).size(11.0)),
                        );
                    }
                });
                if back {
                    self.back_home();
                }
            });
    }

    /// 中央预览：标题条 + 画面 + 底部播放控制 + 左上角直方图。
    fn preview_panel(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;

        let hint = if self.has_video() {
            "正在解码预览…（片段较多时需要一点时间）".to_string()
        } else if self.img_path.is_some() {
            String::new()
        } else {
            "把视频或图片拖到 Chroma.exe 上，或点左上角 ← 打开素材".to_string()
        };

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(theme::VIEW))
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                let painter = ui.painter().clone();
                // 顶部标题条 + 底部播放控制条，与参考图的播放器一致。
                let bar = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width(), 44.0));
                let ctrl = egui::Rect::from_min_size(
                    egui::pos2(rect.left(), rect.bottom() - 46.0),
                    egui::vec2(rect.width(), 46.0),
                );
                let area = egui::Rect::from_min_max(
                    rect.min + egui::vec2(16.0, bar.height() + 12.0),
                    egui::pos2(rect.right() - 16.0, ctrl.top() - 10.0),
                );
                painter.rect_filled(bar, 0.0, theme::HEAD);
                painter.rect_filled(ctrl, 0.0, theme::HEAD);
                let line = egui::Stroke::new(1.0_f32, theme::LINE);
                painter.line_segment(
                    [
                        egui::pos2(bar.left(), bar.bottom() - 0.5),
                        egui::pos2(bar.right(), bar.bottom() - 0.5),
                    ],
                    line,
                );
                painter.line_segment(
                    [
                        egui::pos2(ctrl.left(), ctrl.top() + 0.5),
                        egui::pos2(ctrl.right(), ctrl.top() + 0.5),
                    ],
                    line,
                );

                // 画面
                // 视频画面优先用显存里的纹理（快速路径），没有再退回 CPU 上传的纹理；
                // 图片预览只有普通纹理。
                let tex = if self.has_video() {
                    self.video_native
                        .map(|(id, w, h)| (id, eframe::egui::vec2(w as f32, h as f32)))
                        .or_else(|| {
                            self.video_tex
                                .as_ref()
                                .map(|t| (t.id(), t.size_vec2()))
                        })
                } else {
                    self.img_tex.as_ref().map(|t| (t.id(), t.size_vec2()))
                };
                match tex {
                    Some((tex_id, size)) => {
                        let fit = (area.width() / size.x)
                            .min(area.height() / size.y)
                            .max(0.01);

                        // 预览交互：放大后拖动平移、双击复位、Ctrl+滚轮以指针为锚点缩放。
                        let nav = ui.interact(
                            area,
                            ui.id().with("preview-nav"),
                            egui::Sense::click_and_drag(),
                        );
                        if nav.dragged() && self.zoom > 1.0 {
                            self.pan += nav.drag_delta();
                        }
                        if nav.double_clicked() {
                            self.reset_view();
                        }
                        if nav.hovered() {
                            let (scroll, ctrl) =
                                ui.input(|i| (i.raw_scroll_delta.y, i.modifiers.ctrl));
                            if ctrl && scroll.abs() > 0.01 {
                                let old = self.zoom;
                                self.zoom =
                                    (self.zoom * (scroll * 0.0035).exp()).clamp(0.1, 8.0);
                                if let Some(p) = nav.hover_pos() {
                                    let c = area.center() + self.pan;
                                    self.pan += (p - c) * (1.0 - self.zoom / old);
                                }
                            }
                            if self.zoom > 1.0 {
                                ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                            }
                        }

                        let scale = fit * self.zoom;
                        let half = egui::vec2(
                            ((size.x * scale - area.width()) * 0.5).max(0.0),
                            ((size.y * scale - area.height()) * 0.5).max(0.0),
                        );
                        self.pan.x = self.pan.x.clamp(-half.x, half.x);
                        self.pan.y = self.pan.y.clamp(-half.y, half.y);
                        let dst =
                            egui::Rect::from_center_size(area.center() + self.pan, size * scale);
                        ui.painter().with_clip_rect(area).image(
                            tex_id,
                            dst,
                            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                            egui::Color32::WHITE,
                        );

                        // 缩放比例角标（非 100% 时显示）。
                        if (self.zoom - 1.0).abs() > 0.005 {
                            let text = format!("{:.0}%", self.zoom * 100.0);
                            let font = egui::FontId::proportional(11.5);
                            let galley =
                                painter.layout_no_wrap(text, font, theme::TEXT_DIM);
                            let pad = egui::vec2(8.0, 3.0);
                            let badge = egui::Rect::from_min_size(
                                egui::pos2(
                                    area.right() - galley.size().x - pad.x * 2.0 - 10.0,
                                    area.bottom() - galley.size().y - pad.y * 2.0 - 8.0,
                                ),
                                galley.size() + pad * 2.0,
                            );
                            painter.rect_filled(
                                badge,
                                8.0,
                                egui::Color32::from_rgba_unmultiplied(8, 8, 8, 190),
                            );
                            painter.galley(
                                badge.center() - galley.size() * 0.5,
                                galley,
                                theme::TEXT_DIM,
                            );
                        }
                    }
                    None => {
                        if !hint.is_empty() {
                            painter.text(
                                area.center(),
                                egui::Align2::CENTER_CENTER,
                                hint,
                                egui::FontId::proportional(14.0),
                                theme::TEXT_MUTE,
                            );
                        }
                    }
                }

                // 左上角直方图
                if let Some(hist) = &self.hist {
                    let card = egui::Rect::from_min_size(
                        area.min + egui::vec2(12.0, 8.0),
                        egui::vec2(206.0, 94.0),
                    );
                    painter.rect_filled(
                        card,
                        10.0,
                        egui::Color32::from_rgba_unmultiplied(6, 6, 6, 200),
                    );
                    painter.rect_stroke(
                        card,
                        10.0,
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 28)),
                    );
                    let inner = card.shrink2(egui::vec2(9.0, 10.0));
                    let colors = [
                        egui::Color32::from_rgb(226, 72, 72),
                        egui::Color32::from_rgb(96, 208, 112),
                        egui::Color32::from_rgb(96, 148, 238),
                    ];
                    for (ch, color) in colors.iter().enumerate() {
                        let bins = &hist.bins[ch];
                        let pts: Vec<egui::Pos2> = bins
                            .iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let x = inner.left()
                                    + inner.width() * i as f32 / (bins.len() - 1) as f32;
                                let y = inner.bottom()
                                    - inner.height() * (*v).sqrt().clamp(0.0, 1.0);
                                egui::pos2(x, y)
                            })
                            .collect();
                        painter.add(egui::Shape::line(
                            pts,
                            egui::Stroke::new(1.2_f32, *color),
                        ));
                    }
                }

                // ---- 顶部标题条 ----
                let ty = bar.center().y;
                let back_rect = egui::Rect::from_center_size(
                    egui::pos2(bar.left() + 24.0, ty),
                    egui::vec2(28.0, 28.0),
                );
                let back = ui.interact(back_rect, ui.id().with("strip-back"), egui::Sense::click());
                if back.hovered() {
                    painter.rect_filled(back_rect, 7.0, theme::CHIP);
                }
                draw_back(&painter, back_rect.center(), theme::TEXT_DIM);
                if back.clicked() {
                    self.menu = if self.menu == Some(Menu::Open) {
                        None
                    } else {
                        Some(Menu::Open)
                    };
                    self.menu_pos = egui::pos2(bar.left() + 8.0, bar.bottom() + 2.0);
                }

                let title = if !self.project_name.is_empty() {
                    self.project_name.clone()
                } else if let Some(p) = &self.img_path {
                    p.file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_default()
                } else {
                    "未命名项目".to_string()
                };
                let clip_name = self
                    .selected
                    .or_else(|| {
                        if self.has_video() {
                            self.project.top_clip_at(self.playhead).map(|(i, _)| i)
                        } else {
                            None
                        }
                    })
                    .and_then(|i| self.project.clips.get(i))
                    .map(|c| c.display_name())
                    .unwrap_or_default();
                let head = if clip_name.is_empty() {
                    title
                } else {
                    format!("{title}  ·  {clip_name}")
                };
                painter.text(
                    egui::pos2(bar.left() + 48.0, ty),
                    egui::Align2::LEFT_CENTER,
                    truncate(&head, ((bar.width() * 0.55) / 8.0) as usize),
                    egui::FontId::proportional(13.0),
                    theme::TEXT,
                );

                // 右侧：撤销、更多、导出
                let undo_rect = egui::Rect::from_center_size(
                    egui::pos2(bar.right() - 20.0 - 68.0 - 34.0 - 34.0, ty),
                    egui::vec2(28.0, 28.0),
                );
                let undo = ui.interact(undo_rect, ui.id().with("strip-undo"), egui::Sense::click());
                if undo.hovered() {
                    painter.rect_filled(undo_rect, 7.0, theme::CHIP);
                }
                draw_undo(&painter, undo_rect.center(), theme::TEXT_DIM);
                if undo.clicked() {
                    self.params = GradeParams::default();
                    self.lut = None;
                    self.dirty = true;
                    self.video_tex_key = None;
                    self.status = "参数已重置".to_string();
                }

                let more_rect = egui::Rect::from_center_size(
                    egui::pos2(bar.right() - 20.0 - 68.0 - 17.0, ty),
                    egui::vec2(28.0, 28.0),
                );
                let more = ui.interact(more_rect, ui.id().with("strip-more"), egui::Sense::click());
                if more.hovered() {
                    painter.rect_filled(more_rect, 7.0, theme::CHIP);
                }
                draw_more(&painter, more_rect.center(), theme::TEXT_DIM);
                if more.clicked() {
                    self.menu = if self.menu == Some(Menu::More) {
                        None
                    } else {
                        Some(Menu::More)
                    };
                    self.menu_pos = egui::pos2(bar.right() - 220.0, bar.bottom() + 2.0);
                }

                let done_rect = egui::Rect::from_center_size(
                    egui::pos2(bar.right() - 20.0 - 32.0, ty),
                    egui::vec2(64.0, 26.0),
                );
                let done = ui.interact(done_rect, ui.id().with("strip-export"), egui::Sense::click());
                painter.rect_filled(
                    done_rect,
                    13.0,
                    if done.hovered() {
                        egui::Color32::from_rgb(70, 140, 255)
                    } else {
                        theme::ACCENT
                    },
                );
                painter.text(
                    done_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "导出",
                    egui::FontId::proportional(12.0),
                    egui::Color32::WHITE,
                );
                if done.clicked() {
                    self.menu = if self.menu == Some(Menu::Export) {
                        None
                    } else {
                        Some(Menu::Export)
                    };
                    self.menu_pos = egui::pos2(bar.right() - 240.0, bar.bottom() + 2.0);
                }

                // ---- 底部播放控制 ----
                let cy = ctrl.center().y;
                if self.has_video() {
                    painter.text(
                        egui::pos2(ctrl.left() + 16.0, cy),
                        egui::Align2::LEFT_CENTER,
                        format!(
                            "{}×{} · {:.0}fps",
                            self.project.width, self.project.height, self.project.fps
                        ),
                        egui::FontId::proportional(11.0),
                        theme::TEXT_MUTE,
                    );
                }

                let cc = ctrl.center().x;
                let prev_rect = egui::Rect::from_center_size(
                    egui::pos2(cc - 54.0, cy),
                    egui::vec2(28.0, 28.0),
                );
                let prev = ui.interact(prev_rect, ui.id().with("ctrl-prev"), egui::Sense::click());
                if prev.hovered() {
                    painter.rect_filled(prev_rect, 7.0, theme::CHIP);
                }
                draw_step(&painter, prev_rect.center(), false, theme::TEXT_DIM);
                if prev.clicked() && self.has_video() {
                    self.step_frame(-1);
                }

                let play_rect = egui::Rect::from_center_size(
                    egui::pos2(cc - 18.0, cy),
                    egui::vec2(32.0, 32.0),
                );
                let play = ui.interact(play_rect, ui.id().with("ctrl-play"), egui::Sense::click());
                painter.circle_filled(
                    play_rect.center(),
                    15.0,
                    if play.hovered() {
                        egui::Color32::from_gray(228)
                    } else {
                        egui::Color32::WHITE
                    },
                );
                if self.playing {
                    let c = play_rect.center();
                    painter.rect_filled(
                        egui::Rect::from_min_size(c + egui::vec2(-4.5, -5.5), egui::vec2(3.0, 11.0)),
                        1.0,
                        egui::Color32::from_rgb(16, 16, 18),
                    );
                    painter.rect_filled(
                        egui::Rect::from_min_size(c + egui::vec2(1.5, -5.5), egui::vec2(3.0, 11.0)),
                        1.0,
                        egui::Color32::from_rgb(16, 16, 18),
                    );
                } else {
                    let c = play_rect.center();
                    painter.add(egui::Shape::convex_polygon(
                        vec![
                            c + egui::vec2(-4.0, -6.0),
                            c + egui::vec2(6.0, 0.0),
                            c + egui::vec2(-4.0, 6.0),
                        ],
                        egui::Color32::from_rgb(16, 16, 18),
                        egui::Stroke::NONE,
                    ));
                }
                if play.clicked() && self.has_video() {
                    if self.playing {
                        self.playing = false;
                    } else {
                        let total = self.project.total_duration();
                        if self.playhead >= total - 1e-6 {
                            self.playhead = 0.0;
                            self.reset_play_position();
                        }
                        self.playing = true;
                    }
                }

                let next_rect = egui::Rect::from_center_size(
                    egui::pos2(cc + 18.0, cy),
                    egui::vec2(28.0, 28.0),
                );
                let next = ui.interact(next_rect, ui.id().with("ctrl-next"), egui::Sense::click());
                if next.hovered() {
                    painter.rect_filled(next_rect, 7.0, theme::CHIP);
                }
                draw_step(&painter, next_rect.center(), true, theme::TEXT_DIM);
                if next.clicked() && self.has_video() {
                    self.step_frame(1);
                }

                if self.has_video() {
                    painter.text(
                        egui::pos2(cc + 44.0, cy),
                        egui::Align2::LEFT_CENTER,
                        format!(
                            "{} / {}",
                            fmt_time(self.playhead),
                            fmt_time(self.project.total_duration())
                        ),
                        egui::FontId::proportional(12.0),
                        theme::TEXT_DIM,
                    );
                }

                let zoom_rect = egui::Rect::from_center_size(
                    egui::pos2(ctrl.right() - 34.0, cy),
                    egui::vec2(48.0, 26.0),
                );
                let zoom = ui.interact(zoom_rect, ui.id().with("ctrl-zoom"), egui::Sense::click());
                if zoom.hovered() {
                    painter.rect_filled(zoom_rect, 7.0, theme::CHIP);
                }
                painter.text(
                    zoom_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    format!("{:.0}%", self.zoom * 100.0),
                    egui::FontId::proportional(11.0),
                    if (self.zoom - 1.0).abs() > 0.005 {
                        theme::TEXT_DIM
                    } else {
                        theme::TEXT_MUTE
                    },
                );
                if zoom.clicked() {
                    self.reset_view();
                }
            });
    }

    /// 弹层菜单（打开 / 导出 / 更多），带一层点击外部关闭的遮罩。
    fn menus(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;
        let Some(menu) = self.menu else {
            return;
        };

        let mut close = false;
        egui::Area::new(egui::Id::new("menu-backdrop"))
            .order(egui::Order::Middle)
            .fixed_pos(egui::Pos2::ZERO)
            .show(ctx, |ui| {
                let (_, resp) =
                    ui.allocate_exact_size(ctx.screen_rect().size(), egui::Sense::click());
                if resp.clicked() {
                    close = true;
                }
            });

        let pos = self.menu_pos;
        egui::Area::new(egui::Id::new("menu-popup"))
            .order(egui::Order::Foreground)
            .fixed_pos(pos)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style())
                    .fill(egui::Color32::from_rgb(34, 34, 34))
                    .stroke(egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgb(62, 62, 62),
                    ))
                    .rounding(12.0)
                    .inner_margin(egui::Margin::same(8.0))
                    .show(ui, |ui| {
                        ui.set_min_width(176.0);
                        ui.visuals_mut().override_text_color = Some(theme::TEXT);
                        match menu {
                            Menu::Open => {
                                if menu_item(ui, "打开图片…") {
                                    self.menu = None;
                                    self.open_image();
                                }
                                if menu_item(ui, "导入视频…") {
                                    self.menu = None;
                                    self.import_videos(ctx);
                                }
                                if menu_item(ui, "打开工程…") {
                                    self.menu = None;
                                    self.open_project(ctx);
                                }
                            }
                            Menu::Export => {
                                if menu_item(ui, "导出视频…（编码/画质）") {
                                    self.menu = None;
                                    self.export_open = true;
                                }
                                if menu_item(ui, "导出当前帧…") {
                                    self.menu = None;
                                    self.save_frame_image();
                                }
                                if menu_item(ui, "保存工程…") {
                                    self.menu = None;
                                    self.save_project();
                                }
                            }
                            Menu::More => {
                                let mut gpu = self.use_gpu;
                                if ui.checkbox(&mut gpu, "GPU 加速").changed() {
                                    self.use_gpu = gpu;
                                    self.dirty = true;
                                    self.video_tex_key = None;
                                }
                                if menu_item(ui, "重置全部参数") {
                                    self.menu = None;
                                    self.params = GradeParams::default();
                                    self.lut = None;
                                    self.dirty = true;
                                    self.video_tex_key = None;
                                    self.status = "参数已重置".to_string();
                                }
                                ui.add_space(2.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new("预览音量")
                                            .size(12.0)
                                            .color(theme::TEXT_DIM),
                                    );
                                    ui.add(
                                        egui::Slider::new(&mut self.audio_volume, 0.0..=1.0)
                                            .show_value(false),
                                    );
                                });
                                ui.add_space(4.0);
                                ui.separator();
                                for line in [
                                    "空格 播放 / 暂停　←→ 逐帧",
                                    "S 分割　Delete 删除片段",
                                    "Ctrl+Z 撤销　Ctrl+Shift+Z 重做",
                                    "Ctrl+滚轮 缩放　Ctrl+0 适配",
                                    "Ctrl+O 打开　Ctrl+S 保存工程",
                                    "Ctrl+E 导出设置　Esc 关闭弹层",
                                ] {
                                    ui.label(
                                        egui::RichText::new(line)
                                            .size(11.0)
                                            .color(theme::TEXT_MUTE),
                                    );
                                }
                            }
                        }
                    });
            });

        if close {
            self.menu = None;
        }
    }
}

impl eframe::App for ChromaApp {
    fn update(&mut self, ctx: &eframe::egui::Context, _frame: &mut eframe::Frame) {
        use eframe::egui;

        if !self.styled {
            self.styled = true;
            apply_style(ctx);
        }

        // 项目首页：不画编辑器面板。
        if self.screen == Screen::Home {
            self.home_screen(ctx);
            return;
        }

        if let Some(path) = self.pending_open.take() {
            self.open_path(ctx, &path);
        }

        // 输入空间被改动（颜色页、撤销重做、载入预设或工程）后，图片源要按新设置重新解码。
        if self.img_path.is_some() && self.img_input != self.params.color.input {
            self.reload_image_source();
        }

        self.handle_shortcuts(ctx);

        // 空格播放/暂停，←/→ 逐帧，S 分割，Delete 删除（输入框聚焦时不抢键）。
        if self.has_video() && !ctx.wants_keyboard_input() {
            let (space, left, right, split, delete) = ctx.input(|i| {
                (
                    i.key_pressed(egui::Key::Space),
                    i.key_pressed(egui::Key::ArrowLeft),
                    i.key_pressed(egui::Key::ArrowRight),
                    i.key_pressed(egui::Key::S),
                    i.key_pressed(egui::Key::Delete),
                )
            });
            if space {
                if self.playing {
                    self.playing = false;
                } else {
                    let total = self.project.total_duration();
                    if self.playhead >= total - 1e-6 {
                        self.playhead = 0.0;
                        self.reset_play_position();
                    }
                    self.playing = true;
                }
            }
            if left {
                self.step_frame(-1);
            }
            if right {
                self.step_frame(1);
            }
            if split {
                self.split_at_playhead(ctx);
            }
            if delete {
                self.delete_selected();
            }
        }

        // 数字键 1-9 / 0 切换右侧工具页（与点击工具轨等效）。
        // 按住 Ctrl 时留给缩放快捷键（如 Ctrl+0），不切页。
        if !ctx.wants_keyboard_input() {
            let digit = ctx.input(|i| {
                let ctrl = i.modifiers.ctrl || i.modifiers.command;
                [
                    !ctrl && i.key_pressed(egui::Key::Num1),
                    !ctrl && i.key_pressed(egui::Key::Num2),
                    !ctrl && i.key_pressed(egui::Key::Num3),
                    !ctrl && i.key_pressed(egui::Key::Num4),
                    !ctrl && i.key_pressed(egui::Key::Num5),
                    !ctrl && i.key_pressed(egui::Key::Num6),
                    !ctrl && i.key_pressed(egui::Key::Num7),
                    !ctrl && i.key_pressed(egui::Key::Num8),
                    !ctrl && i.key_pressed(egui::Key::Num9),
                    !ctrl && i.key_pressed(egui::Key::Num0),
                ]
            });
            if let Some(i) = digit.iter().position(|p| *p) {
                self.page = RAIL_ITEMS[i].0;
            }
        }

        // 播放推进：按真实墙钟算播放头，掉帧时也不累计误差、不越拖越卡。
        if self.playing && self.has_video() {
            let total = self.project.total_duration();
            if total <= 0.0 {
                self.playing = false;
                self.play_clock = None;
            } else {
                // 预卷：新流刚起时解码器出帧慢，先等首帧再走播放头，
                // 否则播放头先跑出去，画面只能靠跳帧去追，看起来就是「卡住但进度条在走」。
                // 3s 只是兜底，避免解码彻底失败时永远停在这里。
                let waiting = self.play_wait_frame
                    && self.play_wait_t0.map_or(false, |t| t.elapsed().as_secs_f64() < 3.0);
                self.play_wait_frame = waiting;
                if waiting {
                    self.play_clock = None;
                    ctx.request_repaint();
                } else {
                    let now = std::time::Instant::now();
                    let (t0, ph0) = *self.play_clock.get_or_insert((now, self.playhead));
                    let expected = ph0 + (now - t0).as_secs_f64();
                    // 播放头被拖动/逐帧改过（与时钟预期差得多）就重新对表。
                    if (self.playhead - expected).abs() > 0.25 {
                        self.play_clock = Some((now, self.playhead));
                    } else {
                        self.playhead = expected;
                    }
                    if self.playhead >= total {
                        self.playhead = total;
                        self.playing = false;
                        self.play_clock = None;
                    }
                    ctx.request_repaint();
                }
            }
        } else {
            self.play_clock = None;
            self.play_wait_frame = false;
        }

        self.sync_audio();
        self.poll_decode(ctx);
        self.poll_export(ctx);

        // 待重解码（裁剪超出缓存范围）。播放中不起新的解码：缓存是给拖动/暂停用的，
        // 先让播放解码独占 CPU，暂停后再补（播放时会一直检查这条队列）。
        if !self.playing && !self.pending_decode.is_empty() && self.decode_rx.is_none() {
            // 期间若已有缓存覆盖新范围（比如解码刚好完成），就跳过这次解码。
            let jobs: Vec<(usize, f64, f64)> = std::mem::take(&mut self.pending_decode)
                .into_iter()
                .filter(|&(i, in_s, out_s)| {
                    let covered = self
                        .caches
                        .get(i)
                        .and_then(|c| c.as_ref())
                        .map(|c| {
                            let span = c.frames.len() as f64 / c.fps.max(1.0);
                            in_s + 1e-3 >= c.base_in && out_s <= c.base_in + span + 1e-3
                        })
                        .unwrap_or(false);
                    !covered
                })
                .collect();
            if !jobs.is_empty() {
                self.start_decode_jobs(ctx, jobs);
            }
        }
        if self.decode_rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }

        // 预览纹理先算好，面板里改动参数后同帧就能看到结果。
        if self.has_video() {
            if self.dirty {
                self.dirty = false;
                self.video_tex_key = None;
                // 调色参数变了：播放中当前这帧也要重新渲染。
                if let Some(s) = self.play_stream.as_mut() {
                    s.shown_ts = None;
                }
            }
            if self.playing {
                self.update_play_stream(ctx);
            } else {
                // 刚停下这一帧：把播放头对到真正上屏的那一帧上。
                // 流式显示允许领先播放头半帧，而缓存帧率又远低于源帧率，
                // 若仍按播放头取缓存帧，画面就会往回跳一下。
                // `last_frame_time` 只在播放中上屏时写入、暂停后立刻清掉，
                // 所以它非空就说明这一帧正好是「播放→暂停」的那一下。
                if self.last_frame_time.is_some() {
                    if let Some(t) = self.held_frame.as_ref().map(|h| h.time) {
                        self.playhead = t;
                    }
                }
                // 解码流留着不丢：恢复播放时直接接上已经缓冲好的帧，
                // 不必再等 ffmpeg 重启（一次要 0.4s 以上，剪得碎时更久）。
                // 预起流（pending）也一样留着：暂停往往就停在片段末尾附近，
                // 那份流已经预热好了，恢复播放就能立刻用上。
                self.last_frame_time = None;
                self.ensure_video_frame(ctx);
            }
        } else if self.dirty {
            self.dirty = false;
            self.render_image_preview(ctx);
        }

        // 顶部：导航标签（切线页）
        self.top_nav(ctx);
        // 底部：状态条 + 时间轴（横贯整个窗口）
        self.status_bar(ctx);
        if self.has_video() {
            self.timeline_panel(ctx);
        }
        // 左侧：素材库；右侧：参数面板
        self.media_panel(ctx);
        self.param_panel(ctx);
        // 中间：预览 + 播放控制 + 直方图
        self.preview_panel(ctx);
        // 弹层菜单
        self.menus(ctx);
        self.export_settings_window(ctx);
        // 界面画完再落撤销步：这一帧的所有改动都已生效，拖动中不记录。
        self.sync_undo(ctx);
    }
}

// ---------- 工具函数 ----------

/// 把毫秒时间戳转成「刚刚 / N 分钟前 / N 小时前 / N 天前」。
fn ago_text(ms: u128) -> String {
    if ms == 0 {
        return "未知".to_string();
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let secs = now.saturating_sub(ms) / 1000;
    match secs {
        0..=59 => "刚刚".to_string(),
        60..=3599 => format!("{} 分钟前", secs / 60),
        3600..=86399 => format!("{} 小时前", secs / 3600),
        _ => format!("{} 天前", secs / 86400),
    }
}

/// 全局深色样式（只应用一次）。
fn apply_style(ctx: &eframe::egui::Context) {
    use eframe::egui;
    // Ctrl+= / Ctrl+- 只缩放预览，不缩放整个界面。
    ctx.options_mut(|o| o.zoom_with_keyboard = false);
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.override_text_color = Some(theme::TEXT);
    style.visuals.panel_fill = theme::PANEL;
    style.visuals.window_fill = theme::HEAD;
    style.visuals.extreme_bg_color = egui::Color32::from_rgb(13, 13, 15);
    style.visuals.faint_bg_color = theme::CHIP;
    style.visuals.selection.bg_fill = theme::ACCENT;
    style.visuals.widgets.inactive.bg_fill = theme::CHIP;
    style.visuals.widgets.inactive.weak_bg_fill = theme::CHIP;
    style.visuals.widgets.inactive.fg_stroke =
        egui::Stroke::new(1.0_f32, theme::TEXT_DIM);
    style.visuals.widgets.hovered.bg_fill = theme::CHIP_HOVER;
    style.visuals.widgets.hovered.weak_bg_fill = theme::CHIP_HOVER;
    style.visuals.widgets.hovered.fg_stroke =
        egui::Stroke::new(1.0_f32, theme::TEXT);
    style.visuals.widgets.active.bg_fill = theme::CHIP_HOVER;
    style.visuals.widgets.active.weak_bg_fill = theme::CHIP_HOVER;
    for w in [
        &mut style.visuals.widgets.inactive,
        &mut style.visuals.widgets.hovered,
        &mut style.visuals.widgets.active,
        &mut style.visuals.widgets.open,
    ] {
        w.rounding = egui::Rounding::same(8.0);
    }
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.interact_size.y = 22.0;
    ctx.set_style(style);
}

/// 一行「标签 + 下拉框」，返回是否改了选中项。
fn combo_row(
    ui: &mut eframe::egui::Ui,
    label: &str,
    id: &str,
    value: &mut String,
    items: &[String],
) -> bool {
    use eframe::egui;

    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add_sized(
            [54.0, 16.0],
            egui::Label::new(
                egui::RichText::new(label)
                    .size(12.0)
                    .color(theme::TEXT_MUTE),
            ),
        );
        let width = (ui.available_width() - 4.0).max(120.0);
        egui::ComboBox::from_id_salt(id)
            .selected_text(egui::RichText::new(value.as_str()).size(12.5))
            .width(width)
            .show_ui(ui, |ui| {
                for item in items {
                    if ui.selectable_label(item.as_str() == value.as_str(), item).clicked()
                        && item.as_str() != value.as_str()
                    {
                        *value = item.clone();
                        changed = true;
                    }
                }
            });
    });
    changed
}

/// 小胶囊按钮（时间轴/重置用）。
fn pill(ui: &mut eframe::egui::Ui, text: &str, enabled: bool) -> eframe::egui::Response {
    use eframe::egui;
    let color = if enabled { theme::TEXT } else { theme::TEXT_MUTE };
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), egui::FontId::proportional(13.0), color);
    let size = egui::vec2(galley.size().x + 24.0, 28.0);
    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    // 悬停 / 按下的颜色变化与微缩用短促缓动，点击反馈更跟手。
    let hover = ui.ctx().animate_bool_with_time_and_easing(
        ui.id().with(("pill-hover", text)),
        enabled && resp.hovered(),
        0.1,
        egui::emath::easing::cubic_out,
    );
    let press = ui.ctx().animate_bool_with_time(
        ui.id().with(("pill-press", text)),
        enabled && resp.is_pointer_button_down_on(),
        0.06,
    );
    let r = rect.shrink2(egui::vec2(0.0, press * 1.2));
    let fill = lerp_color(theme::CHIP, egui::Color32::from_rgb(76, 76, 76), hover);
    let fill = lerp_color(fill, theme::ACCENT, press * 0.55);
    let painter = ui.painter();
    painter.rect_filled(r, 9.0, fill);
    if hover > 0.0 {
        painter.rect_stroke(
            r,
            9.0,
            egui::Stroke::new(
                1.0_f32,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, (26.0 * hover) as u8),
            ),
        );
    }
    painter.galley(r.center() - galley.size() * 0.5, galley, color);
    resp
}

/// 面板顶部的子标签（下划线指示当前页）。
fn sub_tabs(ui: &mut eframe::egui::Ui, labels: &[&str], active: &mut usize) {
    use eframe::egui;
    let n = labels.len().max(1) as f32;
    let spacing = 8.0;
    let w = ((ui.available_width() - spacing * (n - 1.0)) / n).max(30.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = spacing;
        for (i, label) in labels.iter().enumerate() {
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 32.0), egui::Sense::click());
            let on = *active == i;
            // 选中态与悬停都做缓动，下划线从中心展开。
            let t = ui.ctx().animate_bool_with_time_and_easing(
                ui.id().with(("subtab", *label)),
                on,
                0.16,
                egui::emath::easing::cubic_out,
            );
            let hover = ui.ctx().animate_bool_with_time_and_easing(
                ui.id().with(("subtab-hover", *label)),
                resp.hovered() && !on,
                0.1,
                egui::emath::easing::cubic_out,
            );
            let painter = ui.painter().clone();
            painter.text(
                rect.center() - egui::vec2(0.0, 3.0),
                egui::Align2::CENTER_CENTER,
                *label,
                egui::FontId::proportional(15.5),
                lerp_color(theme::TEXT_MUTE, theme::TEXT, t.max(hover)),
            );
            if t > 0.0 {
                let half = 16.0 * t;
                let y = rect.bottom() - 3.0;
                painter.line_segment(
                    [
                        egui::pos2(rect.center().x - half, y),
                        egui::pos2(rect.center().x + half, y),
                    ],
                    egui::Stroke::new(
                        2.0_f32,
                        egui::Color32::from_rgba_unmultiplied(236, 236, 236, (236.0 * t) as u8),
                    ),
                );
            }
            if resp.clicked() {
                *active = i;
            }
        }
    });
}

/// HSL 的 8 个色带圆点。
fn chips(ui: &mut eframe::egui::Ui, active: &mut usize) {
    use eframe::egui;
    let n = BANDS.len() as f32;
    let spacing = 6.0;
    let w = ((ui.available_width() - spacing * (n - 1.0)) / n).max(26.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = spacing;
        for (i, (_, _, color)) in BANDS.iter().enumerate() {
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 34.0), egui::Sense::click());
            let c = rect.center();
            let on = *active == i;
            // 选中的圆点微微放大并淡入外圈，悬停时出现浅色提示圈。
            let t = ui.ctx().animate_bool_with_time_and_easing(
                ui.id().with(("chip", i)),
                on,
                0.16,
                egui::emath::easing::cubic_out,
            );
            let hover = ui.ctx().animate_bool_with_time_and_easing(
                ui.id().with(("chip-hover", i)),
                resp.hovered() && !on,
                0.1,
                egui::emath::easing::cubic_out,
            );
            let painter = ui.painter().clone();
            painter.circle_filled(c, 10.0 + t, *color);
            if t > 0.0 {
                painter.circle_stroke(
                    c,
                    12.5 + 2.0 * t,
                    egui::Stroke::new(
                        1.6_f32,
                        egui::Color32::from_rgba_unmultiplied(240, 240, 240, (255.0 * t) as u8),
                    ),
                );
            }
            if hover > 0.0 {
                painter.circle_stroke(
                    c,
                    14.0,
                    egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(150, 150, 150, (120.0 * hover) as u8),
                    ),
                );
            }
            if resp.clicked() {
                *active = i;
            }
        }
    });
}

/// 曲线通道选择：RGB / 红 / 绿 / 蓝 / 参数曲线。
fn tab_color(ch: usize) -> eframe::egui::Color32 {
    CURVE_CHANNELS[ch.min(CURVE_CHANNELS.len() - 1)].1
}

/// 曲线页顶部的 5 个通道图标：RGB / 红 / 绿 / 蓝 / 参数曲线。
fn curve_tabs(ui: &mut eframe::egui::Ui, active: &mut usize) -> bool {
    use eframe::egui;
    let mut changed = false;
    let n = 5.0;
    let spacing = 10.0;
    let w = ((ui.available_width() - spacing * (n - 1.0)) / n).max(34.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = spacing;
        for i in 0..5 {
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 40.0), egui::Sense::click());
            let clicked = resp.clicked();
            let c = rect.center();
            let painter = ui.painter().clone();
            let on = *active == i;
            let t = ui.ctx().animate_bool_with_time_and_easing(
                ui.id().with(("curve-tab", i)),
                on,
                0.16,
                egui::emath::easing::cubic_out,
            );
            let hover = ui.ctx().animate_bool_with_time_and_easing(
                ui.id().with(("curve-tab-hover", i)),
                resp.hovered() && !on,
                0.1,
                egui::emath::easing::cubic_out,
            );
            if i < 4 {
                let color = CURVE_CHANNELS[i].1;
                if i == 0 {
                    painter.circle_filled(c, 10.0, lerp_color(egui::Color32::from_gray(168), color, t));
                } else {
                    painter.circle_stroke(c, 9.0, egui::Stroke::new(2.4_f32, color));
                }
            } else {
                // 参数曲线：S 形示意图标
                let mut pts = Vec::with_capacity(13);
                for k in 0..=12 {
                    let t = k as f32 / 12.0;
                    let y = t * t * (3.0 - 2.0 * t);
                    pts.push(egui::pos2(c.x - 9.0 + 18.0 * t, c.y + 9.0 - 18.0 * y));
                }
                painter.add(egui::Shape::line(
                    pts,
                    egui::Stroke::new(2.0_f32, lerp_color(theme::TEXT_DIM, theme::TEXT, t)),
                ));
            }
            if t > 0.0 {
                painter.circle_stroke(
                    c,
                    13.5 + 1.5 * t,
                    egui::Stroke::new(
                        1.6_f32,
                        egui::Color32::from_rgba_unmultiplied(240, 240, 240, (255.0 * t) as u8),
                    ),
                );
            }
            if hover > 0.0 {
                painter.circle_stroke(
                    c,
                    15.0,
                    egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(140, 140, 140, (120.0 * hover) as u8),
                    ),
                );
            }
            let tip = if i < 4 {
                format!("{} 点曲线", CURVE_CHANNELS[i].0)
            } else {
                "参数曲线".to_string()
            };
            resp.on_hover_text(tip);
            if clicked {
                *active = i;
                changed = true;
            }
        }
    });
    changed
}

/// 点曲线编辑器：拖点改曲线，单击空白加点，双击删点；背景叠加直方图。
fn curve_editor(
    ui: &mut eframe::egui::Ui,
    curve: &mut chroma_color::CurveParams,
    ch: usize,
    side: f32,
    hist: Option<&Hist>,
) -> bool {
    use eframe::egui;
    use egui::{Pos2, Sense, Shape, Stroke, Vec2};

    let (points, color) = match ch {
        1 => (&mut curve.point_red, CURVE_CHANNELS[1].1),
        2 => (&mut curve.point_green, CURVE_CHANNELS[2].1),
        3 => (&mut curve.point_blue, CURVE_CHANNELS[3].1),
        _ => (&mut curve.point_rgb, CURVE_CHANNELS[0].1),
    };
    let mut pts: Vec<[f32; 2]> = if points.is_empty() {
        vec![[0.0, 0.0], [1.0, 1.0]]
    } else {
        points.clone()
    };
    let mut changed = false;

    ui.horizontal(|ui| {
        ui.add_space(((ui.available_width() - side) * 0.5).max(0.0));
        let (rect, resp) = ui.allocate_exact_size(Vec2::splat(side), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 8.0, egui::Color32::from_rgb(9, 9, 9));
        painter.rect_stroke(rect, 8.0, Stroke::new(1.0_f32, theme::LINE));

        // 直方图铺底：主通道画 RGB 三条，单通道只画本色。
        if let Some(h) = hist {
            let bw = rect.width() / h.bins[0].len() as f32;
            let bottom = rect.bottom() - 2.0;
            let draw_band = |c: usize, color: egui::Color32| {
                let stroke = Stroke::new(bw + 1.2, color);
                for (i, v) in h.bins[c].iter().enumerate() {
                    let x = rect.left() + bw * (i as f32 + 0.5);
                    let y = bottom - (v * rect.height() * 0.96).clamp(0.0, rect.height());
                    painter.line_segment([Pos2::new(x, bottom), Pos2::new(x, y)], stroke);
                }
            };
            if ch == 0 {
                draw_band(0, egui::Color32::from_rgba_unmultiplied(232, 72, 72, 58));
                draw_band(1, egui::Color32::from_rgba_unmultiplied(96, 200, 96, 58));
                draw_band(2, egui::Color32::from_rgba_unmultiplied(84, 136, 236, 58));
            } else {
                let c = tab_color(ch);
                draw_band(ch - 1, egui::Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 66));
            }
        }

        // 四分网格 + 对角参考线
        for k in 1..4 {
            let t = k as f32 / 4.0;
            let x = rect.left() + rect.width() * t;
            let y = rect.top() + rect.height() * t;
            let g = Stroke::new(1.0_f32, egui::Color32::from_rgb(48, 48, 48));
            painter.line_segment(
                [Pos2::new(x, rect.top() + 1.0), Pos2::new(x, rect.bottom() - 1.0)],
                g,
            );
            painter.line_segment(
                [Pos2::new(rect.left() + 1.0, y), Pos2::new(rect.right() - 1.0, y)],
                g,
            );
        }
        painter.line_segment(
            [
                Pos2::new(rect.left() + 1.0, rect.bottom() - 1.0),
                Pos2::new(rect.right() - 1.0, rect.top() + 1.0),
            ],
            Stroke::new(1.0_f32, egui::Color32::from_rgb(62, 62, 62)),
        );

        let to_screen = |p: [f32; 2]| {
            Pos2::new(
                rect.left() + p[0] * rect.width(),
                rect.bottom() - p[1] * rect.height(),
            )
        };
        let from_screen = |pos: Pos2| {
            [
                ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0),
                ((rect.bottom() - pos.y) / rect.height()).clamp(0.0, 1.0),
            ]
        };

        let pc = chroma_color::curves::PointCurve::new(&pts);
        let mut line = Vec::with_capacity(98);
        for k in 0..=96 {
            let t = k as f32 / 96.0;
            line.push(to_screen([t, pc.eval(t)]));
        }
        painter.add(Shape::line(line, Stroke::new(1.8_f32, color)));

        for p in &pts {
            let sp = to_screen(*p);
            painter.circle_filled(sp, 4.6, color);
            painter.circle_stroke(sp, 4.6, Stroke::new(1.2_f32, egui::Color32::from_rgb(16, 16, 16)));
        }

        // 正在拖动的节点：画一条竖向参考并显示「输入 → 输出」。
        let active_id = resp.id.with("curve-drag");
        let active: Option<usize> = ui.data(|d| d.get_temp(active_id));
        if let Some(i) = active {
            if i < pts.len() {
                let sp = to_screen(pts[i]);
                painter.line_segment(
                    [Pos2::new(sp.x, rect.top() + 2.0), Pos2::new(sp.x, rect.bottom() - 2.0)],
                    Stroke::new(1.0_f32, egui::Color32::from_rgb(90, 90, 90)),
                );
                let text = format!(
                    "{} → {}",
                    (pts[i][0] * 255.0).round() as i32,
                    (pts[i][1] * 255.0).round() as i32
                );
                let anchor = if sp.x > rect.center().x { -1.0 } else { 1.0 };
                painter.text(
                    Pos2::new(sp.x + 9.0 * anchor, sp.y - 10.0),
                    if anchor > 0.0 {
                        egui::Align2::LEFT_BOTTOM
                    } else {
                        egui::Align2::RIGHT_BOTTOM
                    },
                    text,
                    egui::FontId::proportional(11.0),
                    theme::TEXT_DIM,
                );
            }
        }

        let nearest = |pos: Pos2| -> Option<usize> {
            let mut best: Option<(usize, f32)> = None;
            for (i, p) in pts.iter().enumerate() {
                let d = to_screen(*p).distance(pos);
                if d < 14.0 && best.map_or(true, |(_, bd)| d < bd) {
                    best = Some((i, d));
                }
            }
            best.map(|(i, _)| i)
        };

        if resp.double_clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                if let Some(i) = nearest(pos) {
                    if i > 0 && i + 1 < pts.len() {
                        pts.remove(i);
                        changed = true;
                    }
                }
            }
        } else if resp.clicked() || resp.drag_started() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let idx = match nearest(pos) {
                    Some(i) => Some(i),
                    None => {
                        let np = from_screen(pos);
                        let at = pts.iter().position(|p| p[0] > np[0]).unwrap_or(pts.len());
                        let lo = if at == 0 { 0.0 } else { pts[at - 1][0] + 0.005 };
                        let hi = if at >= pts.len() { 1.0 } else { pts[at][0] - 0.005 };
                        if hi - lo < 0.012 {
                            None
                        } else {
                            pts.insert(at, [np[0].clamp(lo, hi), np[1]]);
                            changed = true;
                            Some(at)
                        }
                    }
                };
                if let Some(i) = idx {
                    ui.data_mut(|d| d.insert_temp(active_id, i));
                }
            }
        }
        if resp.dragged() {
            let active: Option<usize> = ui.data(|d| d.get_temp(active_id));
            if let (Some(i), Some(pos)) = (active, resp.interact_pointer_pos()) {
                if i < pts.len() {
                    let np = from_screen(pos);
                    let lo = if i == 0 { 0.0 } else { pts[i - 1][0] + 0.004 };
                    let hi = if i + 1 == pts.len() {
                        1.0
                    } else {
                        pts[i + 1][0] - 0.004
                    };
                    let x = if i == 0 {
                        0.0
                    } else if i + 1 == pts.len() {
                        1.0
                    } else {
                        np[0].clamp(lo.min(hi), hi.max(lo))
                    };
                    if (pts[i][0] - x).abs() > 1e-6 || (pts[i][1] - np[1]).abs() > 1e-6 {
                        pts[i] = [x, np[1]];
                        changed = true;
                    }
                }
            }
        }
        if resp.drag_stopped() {
            ui.data_mut(|d| d.remove::<usize>(active_id));
        }
    });

    if changed {
        *points = pts;
    }
    changed
}

/// 颜色分级色轮：点击/拖动取色相 + 饱和度，返回新值。
fn color_wheel(ui: &mut eframe::egui::Ui, hue: f32, sat: f32, side: f32) -> Option<(f32, f32)> {
    use eframe::egui;
    use egui::{Pos2, Sense, Stroke, Vec2};

    let mut out = None;
    ui.horizontal(|ui| {
        ui.add_space(((ui.available_width() - side) * 0.5).max(0.0));
        let (rect, resp) = ui.allocate_exact_size(Vec2::splat(side), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        let center = rect.center();
        let r = side * 0.5 - 8.0;

        // 整个色轮一次性生成纹理，圆外透明、中心浅灰，比多边形拼接更顺滑。
        let tex = wheel_texture(ui.ctx());
        let rect_tex = egui::Rect::from_center_size(center, Vec2::splat(r * 2.0));
        painter.image(
            tex.id(),
            rect_tex,
            egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            egui::Color32::WHITE,
        );
        painter.circle_stroke(center, r + 3.0, Stroke::new(1.0_f32, egui::Color32::from_rgb(58, 58, 58)));
        painter.circle_filled(center, 2.0, egui::Color32::from_rgb(140, 140, 140));

        // 手柄：角度 = 色相，半径 = 饱和度
        let rad = (sat.clamp(0.0, 100.0) / 100.0) * r;
        let ang = hue.to_radians();
        let knob = Pos2::new(center.x + rad * ang.cos(), center.y - rad * ang.sin());
        painter.circle_stroke(knob, 9.0, Stroke::new(1.0_f32, egui::Color32::from_gray(70)));
        painter.circle_filled(knob, 7.0, egui::Color32::from_rgb(250, 250, 250));

        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        if resp.clicked() || resp.dragged() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let dx = pos.x - center.x;
                let dy = center.y - pos.y;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= r + 12.0 {
                    let h = dy.atan2(dx).to_degrees().rem_euclid(360.0);
                    let s = (dist / r * 100.0).clamp(0.0, 100.0);
                    if (h - hue).abs() > 0.2 || (s - sat).abs() > 0.2 {
                        out = Some((h, s));
                    }
                }
            }
        }
    });
    out
}

/// 生成（并缓存）色轮纹理：外圈纯色、中心浅灰，圆外透明。
fn wheel_texture(ctx: &eframe::egui::Context) -> eframe::egui::TextureHandle {
    use eframe::egui;

    const SIZE: usize = 320;
    let id = egui::Id::new("chroma-color-wheel");
    if let Some(tex) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(id)) {
        return tex;
    }

    let half = (SIZE as f32 - 1.0) * 0.5;
    let mut pixels = vec![egui::Color32::TRANSPARENT; SIZE * SIZE];
    for y in 0..SIZE {
        for x in 0..SIZE {
            let dx = (x as f32 - half) / half;
            let dy = (half - y as f32) / half;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist > 1.0 {
                continue;
            }
            let h = dy.atan2(dx).to_degrees().rem_euclid(360.0);
            let l = 0.5 + 0.32 * (1.0 - dist);
            pixels[y * SIZE + x] = hsl_color(h, dist, l);
        }
    }
    let image = egui::ColorImage {
        size: [SIZE, SIZE],
        pixels,
    };
    let tex = ctx.load_texture("color-wheel", image, egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(id, tex.clone()));
    tex
}

/// HSL → RGB（h 为 0–360 度）。
fn hsl_color(h: f32, s: f32, l: f32) -> eframe::egui::Color32 {
    let h = h.rem_euclid(360.0) / 60.0;
    let s = s.clamp(0.0, 1.0);
    let l = l.clamp(0.0, 1.0);
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h % 2.0) - 1.0).abs());
    let (r1, g1, b1) = match h as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c * 0.5;
    let to_u8 = |v: f32| ((v + m) * 255.0).clamp(0.0, 255.0) as u8;
    eframe::egui::Color32::from_rgb(to_u8(r1), to_u8(g1), to_u8(b1))
}

/// 参数 key -> (min, max, step)，取自双端共用的 panel schema。
fn control_index() -> &'static std::collections::HashMap<String, (f32, f32, f32)> {
    static INDEX: std::sync::OnceLock<std::collections::HashMap<String, (f32, f32, f32)>> =
        std::sync::OnceLock::new();
    INDEX.get_or_init(|| {
        chroma_ui::panels()
            .into_iter()
            .flat_map(|p| p.controls)
            .map(|c| (c.key.clone(), (c.min, c.max, c.step)))
            .collect()
    })
}

/// 滑块的渐变轨道（可选）。
fn gradient_for(key: &str) -> Option<[eframe::egui::Color32; 3]> {
    use eframe::egui::Color32;
    let gray = Color32::from_rgb(150, 150, 150);
    if key.starts_with("hsl.") {
        let band = key.split('.').nth(1).unwrap_or("red");
        let idx = BANDS.iter().position(|(n, _, _)| *n == band).unwrap_or(0);
        return Some([
            BANDS[(idx + BANDS.len() - 1) % BANDS.len()].2,
            BANDS[idx].2,
            BANDS[(idx + 1) % BANDS.len()].2,
        ]);
    }
    Some(match key {
        "basic.temp" => [
            Color32::from_rgb(74, 132, 240),
            gray,
            Color32::from_rgb(246, 206, 96),
        ],
        "basic.tint" => [
            Color32::from_rgb(104, 200, 122),
            gray,
            Color32::from_rgb(220, 112, 220),
        ],
        "basic.vibrance" | "basic.saturation" => [
            gray,
            Color32::from_rgb(246, 168, 80),
            Color32::from_rgb(232, 88, 76),
        ],
        _ => return None,
    })
}

fn slider_list(
    ui: &mut eframe::egui::Ui,
    params: &mut GradeParams,
    keys: &[(&str, &str)],
) -> bool {
    let mut changed = false;
    for (key, label) in keys {
        let Some(&(min, max, step)) = control_index().get(*key) else {
            continue;
        };
        let mut value = chroma_ui::get_value(params, key);
        if slider_row(ui, label, &mut value, min, max, step, gradient_for(key)) {
            chroma_ui::set_value(params, key, value);
            changed = true;
        }
    }
    changed
}

/// 参考图风格的滑块：左侧标签、右侧数值、发丝轨道 + 空心圆钮。
fn slider_row(
    ui: &mut eframe::egui::Ui,
    label: &str,
    value: &mut f32,
    min: f32,
    max: f32,
    step: f32,
    stops: Option<[eframe::egui::Color32; 3]>,
) -> bool {
    use eframe::egui;
    let width = ui.available_width();
    let (rect, resp) =
        ui.allocate_exact_size(egui::vec2(width, 56.0), egui::Sense::click_and_drag());
    let painter = ui.painter().clone();

    painter.text(
        rect.left_top() + egui::vec2(0.0, 1.0),
        egui::Align2::LEFT_TOP,
        label,
        egui::FontId::proportional(15.0),
        theme::TEXT,
    );
    painter.text(
        rect.right_top() + egui::vec2(0.0, 1.0),
        egui::Align2::RIGHT_TOP,
        fmt_value(*value, step, min < 0.0),
        egui::FontId::proportional(14.5),
        theme::TEXT_DIM,
    );

    let track_top = rect.top() + 40.0;
    let track = egui::Rect::from_min_max(
        egui::pos2(rect.left(), track_top),
        egui::pos2(rect.right(), track_top + 2.0),
    );
    match stops {
        Some(stops) => paint_gradient(&painter, track, stops),
        None => {
            painter.rect_filled(track, 1.0, theme::TRACK);
        }
    }
    if min < 0.0 && max > 0.0 {
        let cx = track.left() + track.width() * (0.0 - min) / (max - min);
        painter.line_segment(
            [
                egui::pos2(cx, track.center().y - 6.0),
                egui::pos2(cx, track.center().y + 6.0),
            ],
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(196)),
        );
    }

    let mut v = *value;
    if resp.dragged() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let t = ((pos.x - track.left()) / track.width().max(1.0)).clamp(0.0, 1.0);
            let s = eff_step(min, max, step);
            v = (((min + t * (max - min)) / s).round() * s).clamp(min, max);
        }
    }
    if resp.double_clicked() && min < 0.0 && max > 0.0 {
        v = 0.0;
    }
    let changed = (v - *value).abs() > 1e-9;
    if changed {
        *value = v;
    }

    let t = ((*value - min) / (max - min)).clamp(0.0, 1.0);
    let knob = egui::pos2(track.left() + track.width() * t, track.center().y);
    painter.circle_filled(knob, 10.0, theme::KNOB);
    painter.circle_stroke(knob, 10.0, egui::Stroke::new(2.0_f32, theme::KNOB_RING));

    changed
}

fn eff_step(min: f32, max: f32, step: f32) -> f32 {
    step.max((max - min).abs() / 600.0)
}

fn fmt_value(v: f32, step: f32, signed: bool) -> String {
    if v.abs() < 1e-4 {
        return "0".to_string();
    }
    if !signed {
        return if step < 1.0 {
            format!("{v:.1}")
        } else {
            format!("{}", v.round() as i64)
        };
    }
    if step < 0.1 {
        format!("{v:+.2}")
    } else if step < 1.0 {
        format!("{v:+.1}")
    } else {
        format!("{:+}", v.round() as i64)
    }
}

fn paint_gradient(
    painter: &eframe::egui::Painter,
    rect: eframe::egui::Rect,
    stops: [eframe::egui::Color32; 3],
) {
    use eframe::egui;
    let steps = (rect.width() / 2.0).ceil().max(1.0) as usize;
    for i in 0..steps {
        let t0 = i as f32 / steps as f32;
        let t1 = (i + 1) as f32 / steps as f32;
        let color = sample_stops(&stops, (t0 + t1) * 0.5);
        let a = egui::pos2(rect.left() + rect.width() * t0, rect.top());
        let b = egui::pos2(rect.left() + rect.width() * t1 + 0.4, rect.bottom());
        painter.rect_filled(egui::Rect::from_min_max(a, b), 0.0, color);
    }
}

fn sample_stops(stops: &[eframe::egui::Color32; 3], t: f32) -> eframe::egui::Color32 {
    let (a, b, k) = if t < 0.5 {
        (stops[0], stops[1], t * 2.0)
    } else {
        (stops[1], stops[2], (t - 0.5) * 2.0)
    };
    lerp_color(a, b, k)
}

fn lerp_color(a: eframe::egui::Color32, b: eframe::egui::Color32, t: f32) -> eframe::egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| -> u8 { (x as f32 + (y as f32 - x as f32) * t).round() as u8 };
    // 保留透明度，方便做淡入淡出的高亮。
    eframe::egui::Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

fn page_title(page: ToolPage) -> &'static str {
    match page {
        ToolPage::Light => "亮度",
        ToolPage::Color => "颜色",
        ToolPage::Effects => "效果",
        ToolPage::Hsl => "混色器",
        ToolPage::Curve => "曲线",
        ToolPage::Grading => "颜色分级",
        ToolPage::Detail => "细节",
        ToolPage::Mask => "蒙版",
        ToolPage::Crop => "裁切与比例",
        ToolPage::Lut => "LUT",
        ToolPage::Preset => "预设",
    }
}

/// 顶部导航的一个标签：圆角图标块 + 小字标签。
fn nav_tab(
    ui: &mut eframe::egui::Ui,
    page: ToolPage,
    label: &str,
    active: bool,
) -> eframe::egui::Response {
    use eframe::egui;

    let (rect, resp) = ui.allocate_exact_size(egui::vec2(62.0, 42.0), egui::Sense::click());
    let painter = ui.painter().clone();
    let tile = egui::Rect::from_center_size(
        rect.center() - egui::vec2(0.0, 7.0),
        egui::vec2(27.0, 27.0),
    );
    if active {
        painter.rect_filled(tile, 8.0, theme::ACCENT);
    } else if resp.hovered() {
        painter.rect_filled(tile, 8.0, theme::CHIP_HOVER);
    }
    let color = if active {
        egui::Color32::WHITE
    } else if resp.hovered() {
        theme::TEXT
    } else {
        theme::TEXT_DIM
    };
    draw_tool_icon(&painter, page, tile.center(), color);
    painter.text(
        egui::pos2(rect.center().x, tile.bottom() + 2.0),
        egui::Align2::CENTER_TOP,
        label,
        egui::FontId::proportional(11.0),
        color,
    );
    resp
}

/// 工具轨上的线性小图标（不依赖字体里的符号）。
fn draw_tool_icon(
    painter: &eframe::egui::Painter,
    page: ToolPage,
    c: eframe::egui::Pos2,
    color: eframe::egui::Color32,
) {
    use eframe::egui;
    let s = egui::Stroke::new(1.6_f32, color);
    match page {
        ToolPage::Light => {
            painter.circle_stroke(c, 5.5, s);
            for i in 0..8 {
                let a = i as f32 * std::f32::consts::TAU / 8.0;
                let d = egui::vec2(a.cos(), a.sin());
                painter.line_segment([c + d * 8.5, c + d * 11.5], s);
            }
        }
        ToolPage::Color => {
            painter.circle_stroke(c + egui::vec2(-3.5, 0.0), 6.0, s);
            painter.circle_stroke(c + egui::vec2(3.5, 0.0), 6.0, s);
        }
        ToolPage::Effects => {
            painter.rect_stroke(egui::Rect::from_center_size(c, egui::vec2(17.0, 17.0)), 4.0, s);
        }
        ToolPage::Hsl => {
            painter.circle_filled(c + egui::vec2(-6.5, 2.5), 3.2, color);
            painter.circle_filled(c + egui::vec2(0.0, -3.0), 3.2, color);
            painter.circle_filled(c + egui::vec2(6.5, 2.5), 3.2, color);
        }
        ToolPage::Curve => {
            painter.add(egui::Shape::line(
                vec![
                    c + egui::vec2(-9.0, 7.0),
                    c + egui::vec2(-3.0, -4.0),
                    c + egui::vec2(3.0, 4.0),
                    c + egui::vec2(9.0, -7.0),
                ],
                s,
            ));
        }
        ToolPage::Grading => {
            painter.circle_stroke(c, 8.0, s);
            painter.line_segment([c + egui::vec2(-8.0, 0.0), c + egui::vec2(8.0, 0.0)], s);
            painter.line_segment([c + egui::vec2(0.0, -8.0), c + egui::vec2(0.0, 8.0)], s);
        }
        ToolPage::Detail => {
            for i in 0..3 {
                let y = c.y - 6.0 + i as f32 * 6.0;
                painter.line_segment(
                    [egui::pos2(c.x - 8.0, y), egui::pos2(c.x + 8.0, y)],
                    s,
                );
            }
        }
        ToolPage::Mask => {
            painter.circle_stroke(c, 8.0, s);
            painter.circle_filled(c + egui::vec2(2.5, -2.5), 3.0, color);
        }
        ToolPage::Crop => {
            let r = 8.0;
            for (sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let p = c + egui::vec2(sx * r, sy * r);
                painter.line_segment([p, p + egui::vec2(-sx * 5.0, 0.0)], s);
                painter.line_segment([p, p + egui::vec2(0.0, -sy * 5.0)], s);
            }
        }
        ToolPage::Lut => {
            for (dx, dy) in [(-4.0f32, -4.0f32), (4.0, -4.0), (-4.0, 4.0), (4.0, 4.0)] {
                painter.rect_filled(
                    egui::Rect::from_center_size(c + egui::vec2(dx, dy), egui::vec2(6.0, 6.0)),
                    1.5,
                    color,
                );
            }
        }
        ToolPage::Preset => {
            // 叠放的两张卡片，表示「套用 / 保存预设」。
            painter.rect_stroke(
                egui::Rect::from_center_size(c + egui::vec2(2.5, -2.5), egui::vec2(11.0, 11.0)),
                2.5,
                s,
            );
            painter.rect_stroke(
                egui::Rect::from_center_size(c + egui::vec2(-2.5, 2.5), egui::vec2(11.0, 11.0)),
                2.5,
                s,
            );
        }
    }
}

fn draw_back(painter: &eframe::egui::Painter, c: eframe::egui::Pos2, color: eframe::egui::Color32) {
    use eframe::egui;
    let s = egui::Stroke::new(2.0_f32, color);
    painter.line_segment([c + egui::vec2(7.0, -8.0), c + egui::vec2(-5.0, 0.0)], s);
    painter.line_segment([c + egui::vec2(-5.0, 0.0), c + egui::vec2(7.0, 8.0)], s);
}

/// 逐帧步进图标：单竖线 + 三角，`forward` 控制方向。
fn draw_step(
    painter: &eframe::egui::Painter,
    c: eframe::egui::Pos2,
    forward: bool,
    color: eframe::egui::Color32,
) {
    use eframe::egui;
    let d = if forward { 1.0 } else { -1.0 };
    let s = egui::Stroke::new(1.6_f32, color);
    // 竖线在前进方向一侧，三角指向前进方向。
    painter.line_segment(
        [c + egui::vec2(6.0 * d, -5.0), c + egui::vec2(6.0 * d, 5.0)],
        s,
    );
    let tip = c + egui::vec2(4.0 * d, 0.0);
    let base = c - egui::vec2(4.0 * d, 0.0);
    painter.add(egui::Shape::convex_polygon(
        vec![base + egui::vec2(0.0, -5.0), tip, base + egui::vec2(0.0, 5.0)],
        color,
        egui::Stroke::NONE,
    ));
}

/// 时间轴工具条上的图标按钮（28×26，悬停给一层底色）。
fn tool_icon(
    ui: &mut eframe::egui::Ui,
    hint: &str,
    draw: impl Fn(&eframe::egui::Painter, eframe::egui::Pos2),
) -> eframe::egui::Response {
    use eframe::egui;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(28.0, 26.0), egui::Sense::click());
    let painter = ui.painter().clone();
    if resp.hovered() {
        painter.rect_filled(rect, 6.0, theme::CHIP);
    }
    draw(&painter, rect.center());
    resp.on_hover_text(hint)
}

fn draw_play_pause(
    painter: &eframe::egui::Painter,
    c: eframe::egui::Pos2,
    playing: bool,
    color: eframe::egui::Color32,
) {
    use eframe::egui;
    if playing {
        let s = egui::Stroke::new(2.0_f32, color);
        painter.line_segment([c + egui::vec2(-3.5, -6.0), c + egui::vec2(-3.5, 6.0)], s);
        painter.line_segment([c + egui::vec2(3.5, -6.0), c + egui::vec2(3.5, 6.0)], s);
    } else {
        painter.add(egui::Shape::convex_polygon(
            vec![
                c + egui::vec2(-4.0, -6.0),
                c + egui::vec2(6.0, 0.0),
                c + egui::vec2(-4.0, 6.0),
            ],
            color,
            egui::Stroke::NONE,
        ));
    }
}

/// 剪刀图标：分割。
fn draw_split(
    painter: &eframe::egui::Painter,
    c: eframe::egui::Pos2,
    color: eframe::egui::Color32,
) {
    use eframe::egui;
    let s = egui::Stroke::new(1.4_f32, color);
    painter.circle_stroke(c + egui::vec2(-3.5, 4.5), 2.2, s);
    painter.circle_stroke(c + egui::vec2(3.5, 4.5), 2.2, s);
    painter.line_segment([c + egui::vec2(-5.0, 3.0), c + egui::vec2(5.0, -6.5)], s);
    painter.line_segment([c + egui::vec2(5.0, 3.0), c + egui::vec2(-5.0, -6.5)], s);
}

/// 垃圾桶图标：删除片段。
fn draw_trash(
    painter: &eframe::egui::Painter,
    c: eframe::egui::Pos2,
    color: eframe::egui::Color32,
) {
    use eframe::egui;
    let s = egui::Stroke::new(1.4_f32, color);
    painter.line_segment([c + egui::vec2(-6.5, -4.5), c + egui::vec2(6.5, -4.5)], s);
    painter.line_segment([c + egui::vec2(-2.0, -4.5), c + egui::vec2(-2.0, -6.5)], s);
    painter.line_segment([c + egui::vec2(2.0, -4.5), c + egui::vec2(2.0, -6.5)], s);
    painter.line_segment([c + egui::vec2(-2.0, -6.5), c + egui::vec2(2.0, -6.5)], s);
    painter.add(egui::Shape::line(
        vec![
            c + egui::vec2(-4.5, -3.0),
            c + egui::vec2(-3.5, 6.5),
            c + egui::vec2(3.5, 6.5),
            c + egui::vec2(4.5, -3.0),
        ],
        s,
    ));
}

fn draw_more(painter: &eframe::egui::Painter, c: eframe::egui::Pos2, color: eframe::egui::Color32) {
    for dy in [-6.0f32, 0.0, 6.0] {
        painter.circle_filled(c + eframe::egui::vec2(0.0, dy), 1.8, color);
    }
}

fn draw_undo(painter: &eframe::egui::Painter, c: eframe::egui::Pos2, color: eframe::egui::Color32) {
    use eframe::egui;
    let s = egui::Stroke::new(1.8_f32, color);
    let r = 8.5;
    let pts: Vec<egui::Pos2> = (0..=20)
        .map(|i| {
            let a = -1.1 + 4.7 * i as f32 / 20.0;
            c + egui::vec2(a.cos() * r, a.sin() * r)
        })
        .collect();
    painter.add(egui::Shape::line(pts, s));
    let start = c + egui::vec2((-1.1f32).cos() * r, (-1.1f32).sin() * r);
    painter.line_segment([start, start + egui::vec2(-5.5, -2.5)], s);
    painter.line_segment([start, start + egui::vec2(-2.0, 5.5)], s);
}

fn menu_item(ui: &mut eframe::egui::Ui, label: &str) -> bool {
    use eframe::egui;
    let btn = egui::Button::new(egui::RichText::new(label).size(13.0))
        .frame(false)
        .min_size(egui::vec2(ui.available_width(), 30.0));
    ui.add(btn).clicked()
}

/// 从线性光预览图里统计 RGB 直方图（采样 + 归一化，够画曲线就行）。
fn histogram(img: &Image) -> Hist {
    let mut counts = [[0.0f32; 64]; 3];
    let step = (img.data.len() / 48000).max(1);
    for px in img.data.iter().step_by(step) {
        for c in 0..3 {
            let v = px[c].clamp(0.0, 1.0).powf(1.0 / 2.2);
            let i = ((v * 63.0) as usize).min(63);
            counts[c][i] += 1.0;
        }
    }
    let max = counts.iter().flatten().fold(1.0f32, |a, b| a.max(*b));
    for c in counts.iter_mut() {
        for v in c.iter_mut() {
            *v /= max;
        }
    }
    Hist { bins: counts }
}

/// 直接从 sRGB 的 RGBA8 帧统计直方图（GPU 预览快路径用，免去线性化）。
fn histogram_rgba8(rgba: &[u8]) -> Hist {
    let mut counts = [[0.0f32; 64]; 3];
    let n = rgba.len() / 4;
    let step = (n / 48000).max(1);
    for i in (0..n).step_by(step) {
        let o = i * 4;
        for c in 0..3 {
            // 8bit 显示值已经带 gamma，直接按 4 级一档分箱。
            counts[c][(rgba[o + c] as usize >> 2).min(63)] += 1.0;
        }
    }
    let max = counts.iter().flatten().fold(1.0f32, |a, b| a.max(*b));
    for c in counts.iter_mut() {
        for v in c.iter_mut() {
            *v /= max;
        }
    }
    Hist { bins: counts }
}

/// 预览 / 导出图片的统一渲染：几何（裁切+比例）→ 调色 → LUT。
fn render_image(
    src: &Image,
    params: &GradeParams,
    gpu: &Option<Gpu>,
    use_gpu: bool,
    time: Option<f64>,
    lut: Option<&chroma_color::lut::Lut>,
) -> Image {
    let mut img = chroma_color::geometry::render(src, &params.geometry);
    // 局部蒙版和锐化/降噪只有 CPU 管线支持，用到时强制走 CPU。
    let gpu_ok = use_gpu && params.local.is_empty() && chroma_gpu::detail_supported(params);
    grade_image(&mut img, params, gpu, gpu_ok, time);
    if let Some(lut) = lut {
        chroma_color::lut::apply(&mut img, lut, params.lut.strength);
    }
    img
}

fn grade_image(
    img: &mut Image,
    params: &GradeParams,
    gpu: &Option<Gpu>,
    use_gpu: bool,
    time: Option<f64>,
) {
    if use_gpu {
        if let Some(g) = gpu {
            if let Ok(result) = g.grade(img, params) {
                *img = result;
                return;
            }
        }
    }
    chroma_color::apply_at(img, params, time);
}

fn upload_texture(
    ctx: &eframe::egui::Context,
    img: &Image,
    name: &str,
    pipe: &ColorPipeline,
) -> eframe::egui::TextureHandle {
    let mut rgb = Vec::new();
    pipe.to_rgb8(img, &mut rgb);
    let mut rgba = Vec::with_capacity(img.width * img.height * 4);
    for px in rgb.chunks_exact(3) {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    let color = eframe::egui::ColorImage::from_rgba_unmultiplied([img.width, img.height], &rgba);
    ctx.load_texture(name, color, eframe::egui::TextureOptions::LINEAR)
}

fn fmt_time(t: f64) -> String {
    // 播放头可能带浮点负零，统一按 0 显示，避免出现「-0.00」。
    let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
    let m = (t / 60.0).floor() as i64;
    let s = t - m as f64 * 60.0;
    format!("{m:02}:{s:05.2}")
}

/// 按可用宽度粗略截断文件名，避免文字溢出到相邻片段上。
fn truncate(text: &str, max_chars: usize) -> String {
    let max = max_chars.max(4);
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max - 1).collect();
    out.push('…');
    out
}

/// 解码原图，同时生成用于实时预览的缩小版（都在线性光下保存）。
fn load_image_pair(path: &Path, color: &ColorSettings) -> Result<(Image, Image), String> {
    let dynimg = image::open(path).map_err(|e| format!("打开失败：{e}"))?;
    let rgb = dynimg.to_rgb8();
    let (w, h) = rgb.dimensions();
    let pipe = ColorPipeline::new(color);

    let full = pipe.decode(rgb.as_raw(), w as usize, h as usize);

    let longest = w.max(h);
    let (pw, ph) = if longest > IMAGE_PREVIEW_MAX {
        let scale = IMAGE_PREVIEW_MAX as f32 / longest as f32;
        (
            ((w as f32 * scale) as u32).max(1),
            ((h as f32 * scale) as u32).max(1),
        )
    } else {
        (w, h)
    };
    let small = image::imageops::resize(&rgb, pw, ph, image::imageops::FilterType::Triangle);
    let preview = pipe.decode(small.as_raw(), pw as usize, ph as usize);

    Ok((full, preview))
}
