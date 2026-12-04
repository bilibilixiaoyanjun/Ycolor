// release 版不弹控制台窗口，双击即可启动。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Windows 端剪辑 + 调色 UI 外壳（egui）。
//!
//! - 调色面板全部由 `ycolor-ui::panels()` 生成，与 Android 端共用同一份 schema；
//! - 预览优先用 wgpu 后端，不可用时回退 CPU；导出也优先 GPU；
//! - 视频由 `ycolor-media` 调 FFmpeg 解码成裸 RGB 帧，调色后交回编码器。

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, TryRecvError};
use std::sync::Arc;

use ycolor_color::geometry::{Geometry, ASPECT_PRESETS};
use ycolor_color::mask::Mask;
use ycolor_color::ocio;
use ycolor_color::{ColorPipeline, ColorSettings, GradeParams, Image, LocalAdjustment};
use ycolor_gpu::Gpu;
use ycolor_media::project::{MediaKind, TrackKind};
use ycolor_media::{Clip, Project};
use raw_window_handle::HasWindowHandle;

mod store;
use store::SavedPreset;

/// 图片预览的长边上限。
const IMAGE_PREVIEW_MAX: u32 = 1024;
/// 视频预览的长边下限：1080p 素材在普通窗口下按 1280 预览，观感接近原片。
const VIDEO_PREVIEW_MIN: u32 = 1280;
/// 视频预览的长边上限：高 DPI / 放大窗口时最多按 1920 解码。
/// 再高对肉眼收益很小，但解码、上传和显存开销增长很快。
const VIDEO_PREVIEW_MAX: u32 = 1920;
/// 内存缓存（拖动播放头 / 暂停取帧）的长边上限。
/// 缓存要在内存里常驻整段帧，跟随窗口放大会成倍吃内存、拉低缓存帧率，
/// 所以维持 1280；播放流仍按窗口自适应到 1920，观感提升落在真正看片的时候。
const CACHE_PREVIEW_MAX: u32 = 1280;
/// CPU 回退路径（有 LUT / 蒙版 / 几何）时的预览长边，避免逐帧调色拖垮播放。
const VIDEO_PREVIEW_CPU_MAX: u32 = 720;
/// 预览缓存的内存预算（单个片段）；分辨率随窗口自适应，帧率按预算自动降低。
const MAX_PREVIEW_BYTES: f64 = 512.0 * 1024.0 * 1024.0;
/// 播放时的显示帧率上限。
///
/// 播放帧率按「源帧率 × 变速倍率」算（时间轴上的有效运动帧率），
/// 超过 60fps 的封顶到 60fps。
const PLAY_MAX_FPS: f64 = 60.0;
/// 时间轴每条轨道的高度（像素）。
const TRACK_ROW_H: f32 = 44.0;
/// 时间轴上字幕行的固定高度：字幕不占视频/音频轨道，单独一条。
const TEXT_ROW_H: f32 = 24.0;
/// 时间轴左侧轨道头的宽度：轨道名 + 静音/隐藏/锁定按钮。
const TRACK_HEAD_W: f32 = 78.0;

fn main() -> eframe::Result<()> {
    // 支持「把素材拖到 exe 上」或命令行传路径，启动后直接打开。
    let initial = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .find(|p| p.is_file());

    let mut viewport = eframe::egui::ViewportBuilder::default().with_inner_size([1240.0, 800.0]);
    if let Some(icon) = app_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Ycolor",
        options,
        Box::new(move |cc| {
            install_cjk_font(&cc.egui_ctx);
            if let Ok(handle) = cc.window_handle() {
                if let raw_window_handle::RawWindowHandle::Win32(w) = handle.as_raw() {
                    set_dark_title_bar(w.hwnd.get());
                }
            }
            let wgpu_state = cc.wgpu_render_state.clone();
            Ok(Box::new(YcolorApp::new(initial, wgpu_state)))
        }),
    )
}

/// 窗口/任务栏图标（`assets/ycolor.png`，由 `examples/make_icon.rs` 生成）。
fn app_icon() -> Option<eframe::egui::IconData> {
    let bytes = include_bytes!("../../../assets/ycolor.png");
    let img = image::load_from_memory(bytes).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    Some(eframe::egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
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

/// 给 egui 挂中文字体，并给每种字幕字体注册一个独立字体族。
///
/// 界面用默认那份；字幕按 `TextItem::font` 选 `FontFamily::Name(key)`，
/// 这样预览里的字体和导出烧进去的一致。
fn install_cjk_font(ctx: &eframe::egui::Context) {
    use eframe::egui;

    let mut fonts = egui::FontDefinitions::default();
    let mut first: Option<String> = None;
    for (key, _, files) in ycolor_media::project::TEXT_FONTS {
        let Some(bytes) = ycolor_media::text::font_file_bytes(files) else {
            continue;
        };
        let name = format!("text-{key}");
        fonts
            .font_data
            .insert(name.clone(), egui::FontData::from_owned(bytes));
        fonts.families.insert(
            egui::FontFamily::Name((*key).into()),
            vec![name.clone()],
        );
        if first.is_none() {
            first = Some(name);
        }
    }

    // 默认界面字体：程序目录的 font.ttf 优先，再退回系统字体。
    let mut fallback: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            fallback.push(dir.join("tools").join("font.ttf"));
            fallback.push(dir.join("font.ttf"));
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
        fallback.push(PathBuf::from(&windir).join("Fonts").join(name));
    }
    let fallback = fallback.iter().find_map(|p| std::fs::read(p).ok());
    let default = match first {
        Some(name) => name,
        None => match fallback {
            Some(bytes) => {
                fonts
                    .font_data
                    .insert("cjk".to_owned(), egui::FontData::from_owned(bytes));
                "cjk".to_owned()
            }
            None => return,
        },
    };
    for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        if let Some(list) = fonts.families.get_mut(&family) {
            list.insert(0, default.clone());
        }
    }
    ctx.set_fonts(fonts);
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
    /// 每输出一帧素材时间前进多少（= 速度 / 解码帧率）。
    step: f64,
    /// 上次请求的播放时间，差值过大就当作拖动/跳转，重开解码流。
    last_req: f64,
    /// 上次刷新这条流的墙钟时刻：用来区分「用户跳转」和「界面偶尔卡了一下」。
    last_tick: std::time::Instant,
    /// 连续落后播放头的起点；解码长期跟不上时用来自动降分辨率。
    late_since: Option<std::time::Instant>,
    ended: bool,
}

/// 预览音频的瞬时峰值（放大 1000 倍存整数）。音频回调线程写，界面线程读，
/// 用来在「更多」菜单里显示电平——「没声音」时能分清是解码没出数据还是设备没出声。
static AUDIO_PEAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// 播放预览音频：FFmpeg 把当前片段解码成 s16le 从管道吐出，
/// 这里转成 f32 交给 rodio。离开作用域时顺手结束 FFmpeg。
///
/// 管道由后台线程预读进有界队列：rodio 的 `next()` 是在音频回调线程里被调用的，
/// 直接在回调里 `read` 管道会被 FFmpeg 的启停拖住，声音就会断续甚至完全不出。
struct FfmpegAudio {
    child: std::process::Child,
    /// 后台线程预读出来的 PCM 块（s16le 交错）。
    rx: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
    /// 输出采样率（跟随系统输出设备，避免 rodio 直接播导致变调）。
    rate: u32,
    ended: bool,
}

/// 默认输出设备的采样率；拿不到时退回 48kHz。
fn default_output_rate() -> u32 {
    use cpal::traits::{DeviceTrait, HostTrait};
    cpal::default_host()
        .default_output_device()
        .and_then(|d| d.default_output_config().ok())
        .map(|c| c.sample_rate().0)
        .unwrap_or(48_000)
}

/// 默认输出设备的名称：排查「没声音」时能直接看出是不是选错了设备（HDMI/虚拟声卡）。
fn default_output_name() -> String {
    use cpal::traits::{DeviceTrait, HostTrait};
    cpal::default_host()
        .default_output_device()
        .and_then(|d| d.name().ok())
        .unwrap_or_default()
}

/// `atempo` 单次只支持 0.5–2.0，用多级串联覆盖 0.25–4.0。
fn atempo_chain(speed: f64) -> String {
    let mut left = speed.clamp(0.05, 8.0);
    let mut parts: Vec<String> = Vec::new();
    while left > 2.0 + 1e-6 {
        parts.push("atempo=2.0".to_string());
        left /= 2.0;
    }
    while left < 0.5 - 1e-6 {
        parts.push("atempo=0.5".to_string());
        left /= 0.5;
    }
    parts.push(format!("atempo={left:.6}"));
    parts.join(",")
}

/// 音频淡入淡出参数（秒，相对本次解码流的起点）。
#[derive(Clone, Copy, Default)]
struct FadeSpec {
    in_d: f64,
    out_st: f64,
    out_d: f64,
}

/// 按片段当前的淡入淡出设置，换算出本次解码流需要的淡入淡出参数。
fn fade_spec_for(clip: &Clip, local: f64) -> FadeSpec {
    let dur = clip.duration();
    let local = local.clamp(0.0, dur);
    let in_d = (clip.fade_in_s - local).max(0.0);
    let out_start = (dur - clip.fade_out_s - local).max(0.0);
    let out_d = (dur - local - out_start).max(0.0);
    FadeSpec {
        in_d,
        out_st: out_start,
        out_d,
    }
}

impl FfmpegAudio {
    /// 从素材 `start` 秒开始解码 `dur` 秒（输出时长），并应用变速、音量与淡入淡出。
    ///
    /// `channel` 为 `Some(k)` 时只取第 k 个声道，并铺到左右两声道（分离出来的声道轨用）。
    /// `rate` 取系统输出设备的采样率，rodio 不做重采样，必须和它一致。
    fn open(
        path: &Path,
        start: f64,
        dur: f64,
        speed: f64,
        volume: f32,
        fade: FadeSpec,
        channel: Option<u32>,
        rate: u32,
    ) -> Result<Self, String> {
        let speed = speed.clamp(0.05, 8.0);
        let rate = rate.clamp(8_000, 192_000);
        let mut cmd = std::process::Command::new(ycolor_media::tool_path("ffmpeg"));
        cmd.args(["-v", "error", "-ss", &format!("{start:.3}")])
            // 输入时长按源素材给：变速后输出正好覆盖 dur 秒。
            .args(["-t", &format!("{:.3}", dur * speed)])
            .arg("-i")
            .arg(path);
        let mut af: Vec<String> = Vec::new();
        if let Some(k) = channel {
            // 单声道素材 k 只能是 0；多声道按 k 取，铺满左右。
            af.push(format!("pan=stereo|c0=c{k}|c1=c{k}"));
        }
        if (speed - 1.0).abs() > 1e-3 {
            af.push(atempo_chain(speed));
        }
        if (volume - 1.0).abs() > 1e-3 {
            af.push(format!("volume={volume:.4}"));
        }
        if fade.in_d > 0.01 {
            af.push(format!("afade=t=in:st=0:d={:.4}", fade.in_d));
        }
        if fade.out_d > 0.01 {
            af.push(format!(
                "afade=t=out:st={:.4}:d={:.4}",
                fade.out_st, fade.out_d
            ));
        }
        if !af.is_empty() {
            cmd.args(["-af", &af.join(",")]);
        }
        cmd.args([
                "-vn",
                "-f",
                "s16le",
                "-ac",
                "2",
                "-ar",
                &rate.to_string(),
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
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| "无法读取音频管道".to_string())?;
        // 后台预读：音频回调线程只碰队列，不会被管道读卡住。
        let (tx, rx) = sync_channel::<Vec<u8>>(64);
        std::thread::spawn(move || {
            use std::io::Read;
            let mut tmp = [0u8; 8192];
            loop {
                match stdout.read(&mut tmp) {
                    Ok(0) => break,
                    Ok(n) => {
                        if tx.send(tmp[..n].to_vec()).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Ok(Self {
            child,
            rx,
            buf: Vec::with_capacity(16384),
            pos: 0,
            rate,
            ended: false,
        })
    }

    /// 再取一块数据；返回 false 表示管道已结束。
    fn fill(&mut self) -> bool {
        match self.rx.recv() {
            Ok(mut chunk) => {
                self.buf.append(&mut chunk);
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
        let v = sample as f32 / 32768.0;
        // 记峰值供界面显示电平：几十纳秒的原子操作，不会拖慢音频回调。
        let scaled = (v.abs() * 1000.0) as u32;
        if scaled > 1 {
            AUDIO_PEAK.fetch_max(scaled, Ordering::Relaxed);
        }
        Some(v)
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
        self.rate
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

/// 字幕条上按下时抓的是哪一段。
#[derive(Clone, Copy, PartialEq, Eq)]
enum TextGrab {
    /// 左缘：改入点。
    Left,
    /// 中间：整体平移。
    Move,
    /// 右缘：改出点。
    Right,
}

/// 正在拖动的字幕条。
struct TextDrag {
    id: u64,
    mode: TextGrab,
    /// 按下时的指针时间：平移时用差值，避免条一抓就跳到指针下。
    press_t: f64,
    start0: f64,
    end0: f64,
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

/// 暂停后补一张「同时间点、完整分辨率」的帧。
///
/// 播放跟不上时会把播放流的分辨率降下来，暂停时留住的那一帧也就偏软。
/// 这里在后台用 ffmpeg 重新取同一时间点的高清帧，到了直接换掉画面，
/// 时间点完全一致，不会出现「暂停后画面往回跳」。
struct SharpFrameJob {
    index: usize,
    /// 该帧在项目时间轴上的时间（秒）。
    time: f64,
    w: usize,
    h: usize,
    rx: Receiver<Option<Vec<u8>>>,
}

/// 命中的跟踪任务目标：用稳定 id 定位，期间分割/删除也不会套错对象。
struct TrackTarget {
    clip_id: u64,
    node_id: u64,
    mask: usize,
}

enum TrackMsg {
    Progress(f32),
    Done(Result<Vec<ycolor_color::params::TrackPoint>, String>),
}

/// 正在后台跑的蒙版跟踪。
struct TrackJob {
    rx: Receiver<TrackMsg>,
    target: TrackTarget,
    cancel: Arc<AtomicBool>,
}

/// 命中测试：`pos` 落在哪条轨道的哪个片段上（同轨不重叠，直接按轨道找）。
/// 轨道显示名：音频 A1、视频 V1。
fn track_name(audio: bool, track: usize) -> String {
    if audio {
        format!("A{}", track + 1)
    } else {
        format!("V{}", track + 1)
    }
}

fn hit_timeline_clip(
    clips: &[Clip],
    pos: eframe::egui::Pos2,
    x0: f32,
    track_w: f32,
    total: f64,
    bottom: f32,
    audio_rows: usize,
    rows: usize,
) -> Option<usize> {
    if pos.x < x0 {
        return None;
    }
    let row = (((bottom - pos.y) / TRACK_ROW_H).floor() as isize).clamp(0, rows as isize - 1) as usize;
    // 时间轴下方是音频轨（A1/A2..），上方是视频轨（V1..）：把片段轨道号映射到实际显示行。
    let audio_rows = audio_rows.min(rows);
    clips.iter().enumerate().find_map(|(i, c)| {
        let display_row = if c.is_audio() {
            c.track
        } else {
            audio_rows + c.track
        }
        .min(rows - 1);
        if display_row != row {
            return None;
        }
        let left = x0 + (c.start_s / total).clamp(0.0, 1.0) as f32 * track_w;
        let right = x0 + (c.end_s() / total).clamp(0.0, 1.0) as f32 * track_w;
        (pos.x >= left && pos.x <= right.max(left + 2.0)).then_some(i)
    })
}

/// 预览里画一段文字：与导出端同一套归一化参数（中心点、字号占比、对齐、描边、底色）。
fn draw_text_preview(
    painter: &eframe::egui::Painter,
    canvas: eframe::egui::Rect,
    item: &ycolor_media::TextItem,
) {
    use eframe::egui;
    let short = canvas.width().min(canvas.height()).max(1.0);
    let px = (item.size as f32 * short).clamp(6.0, short * 0.6);
    // 按字幕选的字体族绘制；该族不存在时 egui 会退回比例字体。
    let family = if item.font.is_empty() {
        egui::FontFamily::Proportional
    } else {
        egui::FontFamily::Name(item.font.clone().into())
    };
    let font = egui::FontId::new(px, family);
    let color = egui::Color32::from_rgba_unmultiplied(
        item.color[0],
        item.color[1],
        item.color[2],
        item.color[3],
    );
    let outline = egui::Color32::from_rgba_unmultiplied(
        item.outline_color[0],
        item.outline_color[1],
        item.outline_color[2],
        item.outline_color[3],
    );
    let lines: Vec<&str> = item.text.split('\n').collect();
    let line_h = px * 1.25;
    let cx = canvas.left() + item.x as f32 * canvas.width();
    let cy = canvas.top() + item.y as f32 * canvas.height();
    let top = cy - line_h * lines.len() as f32 * 0.5;

    let galleys: Vec<_> = lines
        .iter()
        .map(|l| painter.layout_no_wrap(l.to_string(), font.clone(), color))
        .collect();
    let block_w = galleys.iter().map(|g| g.size().x).fold(0.0f32, f32::max);

    if item.background > 0.001 {
        let pad_x = px * (item.bg_pad_x as f32).clamp(0.0, 2.0);
        let pad_y = px * (item.bg_pad_y as f32).clamp(0.0, 2.0);
        let rect = egui::Rect::from_min_size(
            egui::pos2(cx - block_w * 0.5 - pad_x, top - pad_y),
            egui::vec2(
                block_w + pad_x * 2.0,
                line_h * lines.len() as f32 + pad_y * 2.0,
            ),
        );
        let bg = item.background_color;
        let alpha = (item.background as f32 * bg[3] as f32 / 255.0 * 255.0) as u8;
        painter.rect_filled(
            rect,
            2.0,
            egui::Color32::from_rgba_unmultiplied(bg[0], bg[1], bg[2], alpha),
        );
    }

    let outline_w = item.outline as f32 * px;
    for (i, galley) in galleys.into_iter().enumerate() {
        let w = galley.size().x;
        let x = match item.align {
            0 => cx - block_w * 0.5,
            2 => cx + block_w * 0.5 - w,
            _ => cx - w * 0.5,
        };
        let y = top + line_h * i as f32 + (line_h - galley.size().y) * 0.5;
        if outline_w > 0.5 {
            let o = lines[i].to_string();
            let og = painter.layout_no_wrap(o, font.clone(), outline);
            for (dx, dy) in [
                (-1.0, 0.0),
                (1.0, 0.0),
                (0.0, -1.0),
                (0.0, 1.0),
                (-0.7, -0.7),
                (0.7, -0.7),
                (-0.7, 0.7),
                (0.7, 0.7),
            ] {
                painter.galley(
                    egui::pos2(x + dx * outline_w, y + dy * outline_w),
                    og.clone(),
                    outline,
                );
            }
        }
        painter.galley(egui::pos2(x, y), galley, color);
    }
}

/// 一个字幕块在画布上的像素尺寸（预览里拖字幕、画选框用）。
fn text_block_size(
    painter: &eframe::egui::Painter,
    canvas: eframe::egui::Rect,
    item: &ycolor_media::TextItem,
) -> eframe::egui::Vec2 {
    use eframe::egui;
    let short = canvas.width().min(canvas.height()).max(1.0);
    let px = (item.size as f32 * short).clamp(6.0, short * 0.6);
    let family = if item.font.is_empty() {
        egui::FontFamily::Proportional
    } else {
        egui::FontFamily::Name(item.font.clone().into())
    };
    let font = egui::FontId::new(px, family);
    let lines: Vec<&str> = item.text.split('\n').collect();
    let w = lines
        .iter()
        .map(|l| {
            painter
                .layout_no_wrap(l.to_string(), font.clone(), egui::Color32::WHITE)
                .size()
                .x
        })
        .fold(0.0f32, f32::max);
    egui::vec2(w.max(8.0), px * 1.25 * lines.len().max(1) as f32)
}

/// 在音频片段里画出波形包络（中线上下对称，安静段留一条基线）。
///
/// `peaks` 是素材区间内每桶的（最小值, 最大值）；按片段宽度铺满整条，
/// 变速片段自然被拉伸/压缩，不需要额外换算。
fn draw_audio_wave(
    painter: &eframe::egui::Painter,
    bar: eframe::egui::Rect,
    peaks: &[(f32, f32)],
    selected: bool,
    audio_clip: bool,
) {
    use eframe::egui;
    if peaks.is_empty() || bar.width() < 4.0 {
        return;
    }
    // 音频片段整条都用得上；视频片段压在下半部分，别盖住文件名。
    let (top, bottom) = if audio_clip {
        (bar.top() + 17.0, bar.bottom() - 3.0)
    } else {
        (bar.top() + 20.0, bar.bottom() - 7.0)
    };
    if bottom <= top + 2.0 {
        return;
    }
    let mid = (top + bottom) * 0.5;
    let half = (bottom - top) * 0.5;
    let color = match (audio_clip, selected) {
        (true, true) => egui::Color32::from_rgba_unmultiplied(140, 245, 216, 220),
        (true, false) => egui::Color32::from_rgba_unmultiplied(96, 205, 176, 150),
        (false, true) => egui::Color32::from_rgba_unmultiplied(120, 190, 235, 150),
        (false, false) => egui::Color32::from_rgba_unmultiplied(110, 165, 200, 85),
    };
    let stroke = egui::Stroke::new(1.0_f32, color);
    // 一列一个桶：最多 1200 列，再宽也看不出更多细节，只会浪费图元。
    let cols = (bar.width() as usize).clamp(4, 1200);
    let step = bar.width() / cols as f32;
    let n = peaks.len();
    let mut shapes = Vec::with_capacity(cols);
    for k in 0..cols {
        let (lo, hi) = peaks[(k * n / cols).min(n - 1)];
        let x = bar.left() + (k as f32 + 0.5) * step;
        let y0 = (mid - hi.clamp(-1.0, 1.0) * half).min(mid - 0.5);
        let y1 = (mid - lo.clamp(-1.0, 1.0) * half).max(mid + 0.5);
        shapes.push(egui::Shape::line_segment(
            [egui::pos2(x, y0), egui::pos2(x, y1)],
            stroke,
        ));
    }
    painter.extend(shapes);
}

/// 导出设置的一行：标签 + 下拉菜单 + 灰色说明。
fn combo_row<T: PartialEq + Copy>(
    ui: &mut eframe::egui::Ui,
    id: &str,
    label: &str,
    current: T,
    items: &[(T, String)],
    hint: &str,
) -> Option<T> {
    use eframe::egui;
    let mut picked = None;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).size(12.0).color(theme::TEXT_MUTE));
        let text = items
            .iter()
            .find(|(v, _)| *v == current)
            .map(|(_, s)| s.clone())
            .unwrap_or_default();
        egui::ComboBox::from_id_salt(egui::Id::new(id))
            .selected_text(egui::RichText::new(text).size(12.5))
            .width(210.0)
            .show_ui(ui, |ui| {
                for (v, s) in items {
                    if ui.selectable_label(*v == current, s).clicked() {
                        picked = Some(*v);
                    }
                }
            });
    });
    if !hint.is_empty() {
        ui.label(egui::RichText::new(hint).size(10.5).color(theme::TEXT_MUTE));
    }
    picked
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
    /// 剪辑：片段属性、剪辑动作与轨道管理。
    Clip,
    /// 字幕：文字条目的列表与全部属性。
    Text,
    /// 片段调色：只作用于当前片段的「第一级」调色，和工程级叠加。
    ClipGrade,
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

const RAIL_ITEMS: [(ToolPage, &str); 14] = [
    (ToolPage::Clip, "剪辑"),
    (ToolPage::Text, "字幕"),
    (ToolPage::ClipGrade, "节点"),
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

/// 独立音频轨可导入的音频格式。
const AUDIO_EXTS: &[&str] = &[
    "mp3", "wav", "flac", "aac", "m4a", "ogg", "oga", "opus", "wma", "aiff", "aif", "ac3",
];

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

/// HSL 的 8 个色带（与 ycolor-color 的 Band 顺序一致）。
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

/// 伪色映射：按显示亮度给出监视用颜色（死黑/暗部/中间调/高光/过曝）。
fn false_color_rgb(l: f32) -> [u8; 3] {
    const STOPS: [(f32, [f32; 3]); 9] = [
        (0.00, [70.0, 0.0, 120.0]),
        (0.02, [0.0, 60.0, 255.0]),
        (0.10, [0.0, 200.0, 255.0]),
        (0.30, [0.0, 220.0, 120.0]),
        (0.50, [140.0, 230.0, 0.0]),
        (0.65, [255.0, 225.0, 0.0]),
        (0.80, [255.0, 145.0, 0.0]),
        (0.92, [255.0, 55.0, 0.0]),
        (1.00, [255.0, 0.0, 110.0]),
    ];
    let l = l.clamp(0.0, 1.0);
    let mut i = 0;
    while i + 2 < STOPS.len() && l > STOPS[i + 1].0 {
        i += 1;
    }
    let (p0, c0) = STOPS[i];
    let (p1, c1) = STOPS[i + 1];
    let t = if (p1 - p0).abs() < 1e-6 {
        0.0
    } else {
        ((l - p0) / (p1 - p0)).clamp(0.0, 1.0)
    };
    [
        (c0[0] + (c1[0] - c0[0]) * t) as u8,
        (c0[1] + (c1[1] - c0[1]) * t) as u8,
        (c0[2] + (c1[2] - c0[2]) * t) as u8,
    ]
}

/// 把一段 sRGB 的 RGB8 像素就地换成伪色（CPU 预览路径用，与 GPU 版同参数）。
fn apply_false_color(rgb: &mut [u8]) {
    for p in rgb.chunks_exact_mut(3) {
        let l = (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 255.0;
        let c = false_color_rgb(l);
        p[0] = c[0];
        p[1] = c[1];
        p[2] = c[2];
    }
}

/// 线性光 → sRGB 8bit，用于从 CPU 调色结果抽样画示波器。
fn lin_to_srgb8(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

/// 预览里叠在下层轨道上的纹理。
struct LowerLayerTex {
    clip: usize,
    texture: eframe::egui::TextureHandle,
    w: usize,
    h: usize,
}

/// 预览框四角缩放手柄。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl Corner {
    fn is_right(self) -> bool {
        matches!(self, Self::TopRight | Self::BottomRight)
    }

    fn is_bottom(self) -> bool {
        matches!(self, Self::BottomLeft | Self::BottomRight)
    }
}

/// 正在拖动的预览缩放手柄。
#[derive(Clone, Copy)]
struct HandleDrag {
    index: usize,
    corner: Corner,
    start_rect: eframe::egui::Rect,
    canvas: eframe::egui::Rect,
    start_scale: f64,
}

/// 按宽高比把一个矩形等比放进 `outer` 并居中。
fn fit_rect(outer: eframe::egui::Rect, aspect: f32) -> eframe::egui::Rect {
    let aspect = aspect.max(0.01);
    let outer_aspect = outer.width().max(1.0) / outer.height().max(1.0);
    let size = if outer_aspect > aspect {
        eframe::egui::vec2(outer.height() * aspect, outer.height())
    } else {
        eframe::egui::vec2(outer.width(), outer.width() / aspect)
    };
    eframe::egui::Rect::from_center_size(outer.center(), size)
}

/// 最近邻缩小一帧 RGB8（下层预览用；小图足够，成本比逐帧高质量缩放低得多）。
fn downscale_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy = y * sh / dh.max(1);
        for x in 0..dw {
            let sx = x * sw / dw.max(1);
            let si = (sy * sw + sx) * 3;
            let di = (y * dw + x) * 3;
            if si + 2 < src.len() {
                out[di..di + 3].copy_from_slice(&src[si..si + 3]);
            }
        }
    }
    out
}

/// 调色参数的轻量哈希：只用于判断下层预览是否需要重算。
fn params_hash(params: &GradeParams) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    serde_json::to_string(params)
        .unwrap_or_default()
        .hash(&mut hasher);
    hasher.finish()
}

/// 命中四个角附近的缩放手柄。
fn corner_at(rect: eframe::egui::Rect, pos: eframe::egui::Pos2) -> Option<Corner> {
    const HIT: f32 = 12.0;
    [
        (Corner::TopLeft, rect.left_top()),
        (Corner::TopRight, rect.right_top()),
        (Corner::BottomLeft, rect.left_bottom()),
        (Corner::BottomRight, rect.right_bottom()),
    ]
    .into_iter()
    .find(|(_, p)| (pos.x - p.x).abs() <= HIT && (pos.y - p.y).abs() <= HIT)
    .map(|(corner, _)| corner)
}

struct YcolorApp {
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
    /// 音频片段波形：片段 id → (素材区间键, 每桶最小/最大幅度)。
    wave_cache: std::collections::HashMap<u64, ((String, u64, u64), Arc<Vec<(f32, f32)>>)>,
    /// 正在后台提取波形的片段 id。
    wave_pending: std::collections::HashSet<u64>,
    /// 波形任务通道：收发端整个生命周期不变，避免换接收端丢掉在飞的结果。
    wave_tx: std::sync::mpsc::Sender<(u64, (String, u64, u64), Vec<(f32, f32)>)>,
    wave_rx: Receiver<(u64, (String, u64, u64), Vec<(f32, f32)>)>,
    /// 上次扫描波形任务的时间（限频，不必每帧扫）。
    wave_scan_at: Option<std::time::Instant>,
    /// 让正在跑的缓存解码尽快退出（播放开始时置位）。
    decode_cancel: Arc<AtomicBool>,
    /// 待解码任务：(片段下标, 入点, 出点)，范围可大于片段本身。
    pending_decode: Vec<(usize, f64, f64)>,
    selected: Option<usize>,
    /// 复制/剪切暂存的片段（粘贴时重新分配 id 与起点）。
    clipboard: Option<Clip>,
    /// 正在拖动的时间轴片段（按下时的抓取偏移）。
    timeline_drag: Option<TimelineDrag>,
    /// 展开所有空视频轨：默认紧凑显示（只占用到的轨道），拖动片段时自动展开，
    /// 也可以手动点开，方便把片段移到别的轨道。
    show_empty_tracks: bool,
    /// 时间轴面板的 id 代数：行数一变就换 id，让面板回到「刚好放下轨道」的高度
    /// （或用户自己拖出来的高度），不会留下多余的空白。
    timeline_panel_gen: u32,
    /// 上一次的时间轴行数：行数变化时重置面板高度。
    timeline_prev_rows: usize,
    /// 用户手动拖出来的时间轴高度（没拖过就是 None，始终按内容自适应）。
    timeline_user_h: Option<f32>,
    /// 这一次按下是否落在面板上边缘（用来区分「调高度」和「点工具栏」）。
    timeline_edge_drag: bool,
    /// 上一帧时间轴面板的高度，松手时记成用户高度。
    timeline_last_h: f32,
    /// 上一帧轨道区的底边（屏幕坐标）：判断拖动时指针有没有托到轨道上方。
    timeline_bottom: f32,
    /// 这次拖动里空轨是否已经展开：往上托过才展开，松手复位。
    drag_expand: bool,
    /// 拖动开始时显示的视频轨数：拖动期间行数不变，避免时间轴忽高忽低。
    drag_base_rows: usize,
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
    /// 本次播放开始的时刻：起播前两秒的掉帧多半是纹理/管线热身，不能据此降级。
    play_started: Option<std::time::Instant>,
    video_tex: Option<eframe::egui::TextureHandle>,
    video_tex_key: Option<PreviewKey>,
    /// 叠在最上层之下的其它视频轨预览纹理（按轨道从下到上排列）。
    preview_layers: Vec<LowerLayerTex>,
    /// 下层纹理上次刷新的时刻，播放时限制在约 8fps，避免每帧重算多层调色。
    last_layers_refresh: std::time::Instant,
    /// 下层纹理的内容键（播放帧 + 片段/参数哈希），没变化就不重复调色。
    preview_layers_key: Option<(i64, u64)>,
    /// 正在拖动的预览缩放手柄。
    preview_drag: Option<HandleDrag>,
    /// 与 egui 共用的 wgpu 状态（有它才能把调色纹理直接交给 egui 采样）。
    wgpu_state: Option<eframe::egui_wgpu::RenderState>,
    /// 快速路径的预览纹理：egui 的纹理 id + 像素尺寸（尺寸变化时重新注册）。
    video_native: Option<(eframe::egui::TextureId, usize, usize)>,
    /// 当前注册给 egui 的是否是伪色纹理：伪色开关切换时要重新注册。
    video_native_fc: bool,
    /// 播放时的流式解码状态；暂停时为 None（改走内存缓存）。
    play_stream: Option<PlayStream>,
    /// 提前起好的下一条解码流：快到片段末尾时准备，换片段时无缝接上。
    pending_stream: Option<PlayStream>,
    /// 上屏帧的项目时间（秒）。播放中只允许前进：解码启动期间的缓冲帧
    /// 早于当前播放头，直接上屏就会「回帧」，这里统一拦掉。
    last_frame_time: Option<f64>,
    /// 播放时上屏的最后一帧，暂停后先复用，避免按低帧率缓存取帧导致画面回跳。
    held_frame: Option<HeldFrame>,
    /// 正在拖时间轴，期间不重开解码流。
    scrubbing: bool,
    /// 播放渲染持续掉帧时自动下调的播放分辨率系数（1.0 为不降级）。
    /// 只影响播放流，缓存/暂停取帧仍按完整分辨率。
    playback_scale: f32,
    /// 这次降级是否由 GPU（界面掉帧）引起：空间类效果关掉后要恢复完整分辨率。
    playback_scale_gpu: bool,
    /// 播放时界面帧时间的滑动平均（秒）。单帧尖峰不算卡，持续掉帧才算。
    ui_dt_avg: f32,
    /// 播放性能采样（每秒写一行到 %TEMP%\ycolor_perf.log）。
    /// 性能日志开关：设置环境变量 `YCOLOR_PERF=1` 后，播放时每秒往
    /// `%TEMP%\ycolor_perf.log` 追加一行帧率与分段耗时，平时不写文件。
    perf_log: bool,
    perf_last: std::time::Instant,
    perf_frames: u32,
    perf_present_ms: f64,
    perf_decode_ms: f64,
    perf_render_ms: f64,
    perf_rgb_ms: f64,
    perf_upload_ms: f64,
    /// 暂停后在后台补的高清帧（播放降过分辨率时才有）。
    sharp_frame: Option<SharpFrameJob>,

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
    /// 输出设备的采样率；FFmpeg 按它解码，rodio 才不会变调。
    audio_rate: u32,
    /// 输出设备名（状态栏/菜单里显示，方便判断是不是选错了设备）。
    audio_device: String,
    /// 预览音频的瞬时电平（dBFS，-60 表示静音），只在菜单里显示。
    audio_level_db: f32,
    /// 独立音频轨（A1/A2）正在播放的音频：片段下标 + 播放器。
    audio_extra: Vec<(usize, rodio::Sink)>,
    /// 独立音频轨正在后台启动的解码。
    pending_extra: Vec<(usize, Receiver<Result<FfmpegAudio, String>>)>,
    /// 独立音频轨上次对齐的播放头，用来判断是否发生了跳转。
    extra_audio_pos: f64,

    // 导出
    export_rx: Option<Receiver<ExportMsg>>,
    export_progress: f32,
    export_text: String,
    export_open: bool,
    export_cfg: ycolor_media::ExportSettings,

    // 文字 / 字幕
    /// 当前选中的文字 id。
    text_sel: Option<u64>,
    /// 正在拖动的字幕条（移动 / 改入点 / 改出点）。
    text_drag: Option<TextDrag>,

    // 界面状态
    page: ToolPage,
    hsl_band: usize,
    effect_tab: usize,
    /// 片段调色页的子标签（基本 / 颜色 / 效果 / 细节）。
    clip_grade_tab: usize,
    /// 片段调色页当前选中的节点下标。
    node_sel: usize,
    /// 节点蒙版页当前选中的蒙版下标。
    node_mask_sel: usize,
    /// 正在后台跑的蒙版跟踪。
    track_job: Option<TrackJob>,
    mask_track_progress: f32,
    grading_tab: usize,
    curve_channel: usize,
    /// 蒙版页当前选中的局部调整。
    mask_sel: usize,
    /// 已载入的 LUT 数据（路径与强度在 `params.lut` 里）。
    lut: Option<ycolor_color::lut::Lut>,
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
    /// 播放器画面区域上一帧的实际像素尺寸（逻辑点 × 缩放系数）。
    /// 预览解码的长边跟着它走：大窗口 / 高 DPI 下不会因为固定 1280 而发虚。
    preview_area_px: eframe::egui::Vec2,
    hist: Option<Hist>,
    /// 预览监视工具开关：波形 / 矢量示波器 / 伪色（只影响预览显示，不写入导出）。
    show_waveform: bool,
    show_vectorscope: bool,
    false_color: bool,
    /// 示波器的显示纹理，有像素更新时重建。
    scope_wave: Option<eframe::egui::TextureHandle>,
    scope_vec: Option<eframe::egui::TextureHandle>,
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
    /// 预设素材库（`%APPDATA%\Ycolor\presets` 扫描结果）。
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
    texts: Vec<ycolor_media::TextItem>,
    width: u32,
    height: u32,
    fps: f64,
    params: GradeParams,
}

impl Snapshot {
    fn new(project: &Project, params: &GradeParams) -> Self {
        Self {
            clips: project.clips.clone(),
            texts: project.texts.clone(),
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
            && self.texts == other.texts
    }
}

impl YcolorApp {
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
        if !ycolor_media::available() {
            status.push_str("　·　未找到 ffmpeg，视频功能不可用");
        }
        status.push_str("　·　左侧调色对图片和视频预览同时生效");
        let (wave_tx, wave_rx) = channel();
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
            wave_cache: std::collections::HashMap::new(),
            wave_pending: std::collections::HashSet::new(),
            wave_tx: wave_tx.clone(),
            wave_rx,
            wave_scan_at: None,
            decode_cancel: Arc::new(AtomicBool::new(false)),
            pending_decode: Vec::new(),
            selected: None,
            clipboard: None,
            timeline_drag: None,
            show_empty_tracks: false,
            timeline_panel_gen: 0,
            timeline_prev_rows: 0,
            timeline_user_h: None,
            timeline_edge_drag: false,
            timeline_last_h: 0.0,
            timeline_bottom: 0.0,
            drag_expand: false,
            drag_base_rows: 0,
            playhead: 0.0,
            playing: false,
            play_clock: None,
            play_wait_frame: false,
            play_wait_t0: None,
            play_started: None,
            video_tex: None,
            video_tex_key: None,
            preview_layers: Vec::new(),
            last_layers_refresh: std::time::Instant::now(),
            preview_layers_key: None,
            preview_drag: None,
            wgpu_state: wgpu_state.clone(),
            video_native: None,
            video_native_fc: false,
            play_stream: None,
            pending_stream: None,
            last_frame_time: None,
            held_frame: None,
            scrubbing: false,
            playback_scale: 1.0,
            playback_scale_gpu: false,
            ui_dt_avg: 0.0,
            perf_log: std::env::var_os("YCOLOR_PERF").is_some(),
            perf_last: std::time::Instant::now(),
            perf_frames: 0,
            perf_present_ms: 0.0,
            perf_decode_ms: 0.0,
            perf_render_ms: 0.0,
            perf_rgb_ms: 0.0,
            perf_upload_ms: 0.0,
            sharp_frame: None,
            audio_out: None,
            audio_handle: None,
            audio_sink: None,
            pending_audio: None,
            audio_clip: None,
            audio_pos: 0.0,
            audio_started: None,
            audio_volume: 1.0,
            audio_rate: 48_000,
            audio_device: String::new(),
            audio_level_db: -60.0,
            audio_extra: Vec::new(),
            pending_extra: Vec::new(),
            extra_audio_pos: 0.0,
            export_rx: None,
            export_progress: 0.0,
            export_text: String::new(),
            export_open: false,
            export_cfg: ycolor_media::ExportSettings::default(),
            page: ToolPage::Light,
            hsl_band: 0,
            effect_tab: 0,
            clip_grade_tab: 0,
            node_sel: 0,
            node_mask_sel: 0,
            track_job: None,
            mask_track_progress: 0.0,
            grading_tab: 0,
            curve_channel: 0,
            text_sel: None,
            text_drag: None,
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
            // 首帧还没量到播放器尺寸，先按 1080p 素材的 1280 预览起步。
            preview_area_px: eframe::egui::vec2(1280.0, 720.0),
            hist: None,
            show_waveform: false,
            show_vectorscope: false,
            false_color: false,
            scope_wave: None,
            scope_vec: None,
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
        // 失败不能静默——否则用户只会觉得「没声音」，不知道是设备的问题。
        let keep = app.status.clone();
        if !app.ensure_audio() {
            let why = app.status.clone();
            app.status = format!("{keep}　·　{why}");
        }
        app
    }

    fn has_video(&self) -> bool {
        !self.project.clips.is_empty()
    }

    /// 当前播放位置的等效帧率：所在片段按「源帧率 × 变速倍率」折算。
    /// 播放头落在空白处或纯音频片段上时，退回整个时间轴的等效帧率。
    fn playhead_fps(&self) -> f64 {
        if let Some((i, _)) = self.project.top_clip_at(self.playhead) {
            if let Some(c) = self.project.clips.get(i) {
                if c.fps > 0.0 {
                    return (c.fps * c.speed.clamp(0.05, 8.0)).clamp(1.0, 120.0);
                }
            }
        }
        self.project.effective_fps()
    }

    /// 当前帧号与时间轴总帧数（都按时间轴等效帧率折算）。
    fn frame_stats(&self) -> (u64, u64) {
        let fps = self.project.effective_fps();
        let total = self.project.total_duration().max(0.0);
        let total_frames = (total * fps).round().max(0.0) as u64;
        let now = (self.playhead.clamp(0.0, total) * fps).round().max(0.0) as u64;
        (now.min(total_frames), total_frames)
    }

    /// 预览监视工具（波形 / 矢量 / 伪色）是否有任意一项打开。
    fn scopes_on(&self) -> bool {
        self.show_waveform || self.show_vectorscope
    }

    /// 用一帧调色后的 sRGB 像素刷新波形/矢量示波器。
    ///
    /// `channels` 为 3（RGB）或 4（RGBA）。GPU 路径传进来的已经是长边 320 的采样图，
    /// 直接逐点统计；CPU 整帧路径先降采样到约两万个点再统计。
    fn update_scopes(
        &mut self,
        ctx: &eframe::egui::Context,
        px: &[u8],
        w: usize,
        h: usize,
        channels: usize,
    ) {
        use eframe::egui;
        if !self.scopes_on() || w == 0 || h == 0 || px.len() < w * h * channels {
            return;
        }
        let step = if w * h <= 64_000 {
            1
        } else {
            (((w * h) as f32 / 18_000.0).sqrt().ceil() as usize).max(1)
        };
        let sw = (w + step - 1) / step;
        // 波形：横轴是画面列、纵轴是亮度，格子记录落点次数。
        let mut wave = vec![0u32; 256 * 128];
        // 矢量：Cb/Cr 平面，同时累计每个格子的平均颜色。
        let mut vec_cnt = vec![0u32; 128 * 128];
        let mut vec_rgb = vec![[0u32; 3]; 128 * 128];
        for y in (0..h).step_by(step) {
            for (sx, x) in (0..w).step_by(step).enumerate() {
                let o = (y * w + x) * channels;
                let (r, g, b) = (px[o], px[o + 1], px[o + 2]);
                let l = (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0;
                if self.show_waveform {
                    let wx = (sx * 256 / sw.max(1)).min(255);
                    let wy = ((1.0 - l) * 127.0).round().clamp(0.0, 127.0) as usize;
                    wave[wy * 256 + wx] += 1;
                }
                if self.show_vectorscope {
                    let cb = (b as f32 / 255.0 - l) / 1.8556;
                    let cr = (r as f32 / 255.0 - l) / 1.5748;
                    let vx = (64.0 + cb * 128.0).round().clamp(0.0, 127.0) as usize;
                    let vy = (64.0 - cr * 128.0).round().clamp(0.0, 127.0) as usize;
                    let i = vy * 128 + vx;
                    vec_cnt[i] += 1;
                    vec_rgb[i][0] += r as u32;
                    vec_rgb[i][1] += g as u32;
                    vec_rgb[i][2] += b as u32;
                }
            }
        }

        if self.show_waveform {
            let max = wave.iter().copied().max().unwrap_or(1).max(1) as f32;
            let pixels: Vec<egui::Color32> = wave
                .iter()
                .map(|v| {
                    let t = (*v as f32 / max).sqrt().clamp(0.0, 1.0);
                    egui::Color32::from_rgb(
                        (40.0 * t) as u8,
                        (255.0 * t) as u8,
                        (120.0 * t) as u8,
                    )
                })
                .collect();
            let img = egui::ColorImage {
                size: [256, 128],
                pixels,
            };
            self.set_scope_tex(ctx, 0, img);
        }
        if self.show_vectorscope {
            let max = vec_cnt.iter().copied().max().unwrap_or(1).max(1) as f32;
            let mut pixels = Vec::with_capacity(128 * 128);
            for (i, c) in vec_cnt.iter().enumerate() {
                if *c == 0 {
                    pixels.push(egui::Color32::BLACK);
                    continue;
                }
                let t = (*c as f32 / max).sqrt().clamp(0.0, 1.0);
                let n = *c as f32;
                let k = 0.25 + 0.75 * t;
                pixels.push(egui::Color32::from_rgb(
                    (vec_rgb[i][0] as f32 / n * k) as u8,
                    (vec_rgb[i][1] as f32 / n * k) as u8,
                    (vec_rgb[i][2] as f32 / n * k) as u8,
                ));
            }
            let img = egui::ColorImage {
                size: [128, 128],
                pixels,
            };
            self.set_scope_tex(ctx, 1, img);
        }
    }

    /// 从 CPU 调色结果（线性光）抽样刷新示波器，免去整帧 8bit 转换。
    fn update_scopes_image(&mut self, ctx: &eframe::egui::Context, img: &Image) {
        if !self.scopes_on() {
            return;
        }
        let (w, h) = (img.width, img.height);
        if w == 0 || h == 0 || img.data.len() < w * h {
            return;
        }
        let step = (((w * h) as f32 / 18_000.0).sqrt().ceil() as usize).max(1);
        let sw = (w + step - 1) / step;
        let sh = (h + step - 1) / step;
        let mut px = Vec::with_capacity(sw * sh * 3);
        for y in (0..h).step_by(step) {
            for x in (0..w).step_by(step) {
                let c = img.data[y * w + x];
                px.push(lin_to_srgb8(c[0]));
                px.push(lin_to_srgb8(c[1]));
                px.push(lin_to_srgb8(c[2]));
            }
        }
        self.update_scopes(ctx, &px, sw, sh, 3);
    }

    /// 更新示波器纹理：0 = 波形，1 = 矢量。
    fn set_scope_tex(
        &mut self,
        ctx: &eframe::egui::Context,
        which: usize,
        img: eframe::egui::ColorImage,
    ) {
        use eframe::egui;
        let opts = egui::TextureOptions::LINEAR;
        match which {
            0 => match &mut self.scope_wave {
                Some(t) => t.set(img, opts),
                None => self.scope_wave = Some(ctx.load_texture("scope-wave", img, opts)),
            },
            _ => match &mut self.scope_vec {
                Some(t) => t.set(img, opts),
                None => self.scope_vec = Some(ctx.load_texture("scope-vec", img, opts)),
            },
        }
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
        // 片段复制/剪切/粘贴/复制一份：与剪映的 Ctrl+C/X/V/D 一致。
        let (copy, cut, paste, duplicate) = ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            (
                ctrl && i.key_pressed(egui::Key::C),
                ctrl && i.key_pressed(egui::Key::X),
                ctrl && i.key_pressed(egui::Key::V),
                ctrl && i.key_pressed(egui::Key::D),
            )
        });
        if copy {
            self.copy_selected();
        }
        if cut {
            self.cut_selected();
        }
        if paste {
            self.paste_clip();
        }
        if duplicate {
            self.duplicate_selected();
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
        self.playback_scale = 1.0;
        self.playback_scale_gpu = false;
        self.ui_dt_avg = 0.0;
        self.stop_audio();
        self.clear_video_preview();
        self.hist = None;
    }

    fn save_frame_image(&mut self) {
        if self.has_video() {
            self.save_video_frame();
            return;
        }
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

    /// 视频项目：把播放头位置的画面按当前调色导出成 PNG（16bit）。
    ///
    /// 走与预览相同的渲染路径（几何/蒙版/LUT），再叠上该时刻生效的文字，
    /// 所以存下来的帧和编辑时看到的一致。
    fn save_video_frame(&mut self) {
        let Some((index, _)) = self.project.top_clip_at(self.playhead) else {
            self.status = "当前时间点没有画面".to_string();
            return;
        };
        let Some(clip) = self.project.clips.get(index) else {
            return;
        };
        let Some(out_path) = rfd::FileDialog::new()
            .set_file_name(format!("frame-{:08.3}.png", self.playhead))
            .add_filter("PNG 16bit 无损", &["png"])
            .save_file()
        else {
            return;
        };
        let clip_start = self.project.clip_start(index);
        let local = (self.playhead - clip_start).max(0.0);
        let src_time = clip.source_time(local);
        let (w, h) = (clip.width.max(2), clip.height.max(2));
        let src = match ycolor_media::frame_at(&PathBuf::from(&clip.path), src_time, (w, h)) {
            Ok(img) => img,
            Err(e) => {
                self.status = format!("取帧失败：{e}");
                return;
            }
        };
        let (params, mask_time) = self.clip_params(Some(index), Some(self.playhead));
        let clip_grades = self.clip_grade_passes(Some(index), Some(self.playhead));
        let img = render_image_layered(
            &src,
            &clip_grades,
            &params,
            &self.gpu,
            self.use_gpu,
            mask_time,
            self.lut.as_ref(),
            ycolor_color::Quality::Full,
        );
        let pipe = ColorPipeline::new(&params.color.for_export());
        let (iw, ih) = (img.width, img.height);
        let mut px: Vec<u16> = Vec::new();
        pipe.to_rgb16(&img, &mut px);
        if !self.project.texts.is_empty() {
            // 文字烧录接口按小端字节流工作，转一次喂进去再转回来。
            let mut bytes: Vec<u8> = Vec::with_capacity(px.len() * 2);
            for v in &px {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            ycolor_media::text::TextRenderer::new().draw_u16(
                &mut bytes,
                iw,
                ih,
                &self.project.texts,
                self.playhead,
            );
            px = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
        }
        let result = match image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(
            iw as u32, ih as u32, px,
        ) {
            Some(buf) => buf.save(&out_path).map_err(|e| e.to_string()),
            None => Err("像素尺寸不匹配".to_string()),
        };
        match result {
            Ok(()) => self.status = format!("已导出 {}", out_path.display()),
            Err(e) => self.status = format!("导出失败：{e}"),
        }
    }

    // ---------- 视频 ----------

    fn import_videos(&mut self, ctx: &eframe::egui::Context) {
        if !ycolor_media::available() {
            self.status = "未找到 ffmpeg / ffprobe，请把它们放到程序同级的 tools 目录".to_string();
            return;
        }
        let mut all: Vec<&str> = VIDEO_EXTS.to_vec();
        all.extend_from_slice(IMAGE_EXTS);
        all.extend_from_slice(AUDIO_EXTS);
        let Some(paths) = rfd::FileDialog::new()
            .add_filter("所有支持的媒体", &all)
            .add_filter("视频", VIDEO_EXTS)
            .add_filter("音频", AUDIO_EXTS)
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
        if !ycolor_media::available() {
            self.status = "未找到 ffmpeg / ffprobe，请把它们放到程序同级的 tools 目录".to_string();
            return;
        }

        let mut added = Vec::new();
        let mut errors = Vec::new();
        // 素材路径 → 声道数：导入后按声道分离音频用。
        let mut audio_channels_by_path: std::collections::HashMap<String, u32> =
            std::collections::HashMap::new();
        for path in paths {
            match ycolor_media::probe(&path) {
                Ok(info) if info.duration > 0.05 => {
                    let ext = path
                        .extension()
                        .map(|e| e.to_string_lossy().to_ascii_lowercase())
                        .unwrap_or_default();
                    // 纯音频文件（或没有视频流）落到 A1 轨，不参与画面合成。
                    let kind = if AUDIO_EXTS.contains(&ext.as_str())
                        || info.width == 0
                        || info.height == 0
                    {
                        ycolor_media::project::MediaKind::Audio
                    } else {
                        ycolor_media::project::MediaKind::Video
                    };
                    let src_fps = info.fps.clamp(1.0, 240.0);
                    // 出点吸附到素材帧，分割/导出都按整帧对齐。
                    let out_s = ycolor_media::project::snap_to_frame(info.duration, src_fps)
                        .clamp(0.05, info.duration.max(0.05));
                    let clip = Clip {
                        path: path.to_string_lossy().to_string(),
                        in_s: 0.0,
                        out_s,
                        src_duration: info.duration,
                        width: info.width,
                        height: info.height,
                        fps: info.fps,
                        has_audio: info.has_audio,
                        track: 0,
                        start_s: 0.0,
                        kind,
                        ..Default::default()
                    };
                    if info.has_audio {
                        audio_channels_by_path
                            .insert(clip.path.clone(), info.audio_channels);
                    }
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

        // 新片段分配稳定 id，后续复制/分割/撤销都靠它识别。
        for clip in &mut added {
            clip.id = self.project.alloc_clip_id();
        }

        if self.project.clips.is_empty() {
            if let Some(first) = added.iter().find(|c| c.is_video() && c.width > 0) {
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
        // 哪些新片段要按声道分离音频：(added 内下标, 声道数)。
        let mut split_audio: Vec<(usize, u32)> = Vec::new();
        for (k, clip) in added.iter().enumerate() {
            if clip.is_video() && clip.has_audio {
                let channels = audio_channels_by_path
                    .get(&clip.path)
                    .copied()
                    .unwrap_or(2)
                    .clamp(1, 8);
                if channels > 0 {
                    split_audio.push((k, channels));
                }
            }
        }
        // 空工程导入第一批素材是这个工程的起点，不该被撤销成空时间轴：
        // 否则刚导入就按 Ctrl+Z（或连续撤销）会把预览清成黑屏。
        let was_empty = self.project.clips.is_empty();
        for clip in &added {
            if !self.media.contains(&clip.path) {
                self.media.push(clip.path.clone());
            }
        }
        // 视频接在 V1 末尾、音频接在 A1 末尾，两类轨道互不干扰。
        let mut video_cursor = self
            .project
            .clips
            .iter()
            .filter(|c| c.is_video() && c.track == 0)
            .map(|c| c.end_s())
            .fold(0.0f64, f64::max);
        let mut audio_cursor = self
            .project
            .clips
            .iter()
            .filter(|c| c.is_audio() && c.track == 0)
            .map(|c| c.end_s())
            .fold(0.0f64, f64::max);
        let fps = self.project.fps.clamp(1.0, 240.0);
        for clip in &mut added {
            clip.track = 0;
            // 片段起点吸附到项目帧，长工程顺序拼接不会累计漂移。
            if clip.is_audio() {
                clip.start_s = ycolor_media::project::snap_to_frame(audio_cursor, fps);
                audio_cursor = clip.end_s();
            } else {
                clip.start_s = ycolor_media::project::snap_to_frame(video_cursor, fps);
                video_cursor = clip.end_s();
            }
        }
        self.project.clips.extend(added);
        // 有声音的视频：每个声道分离出一条音频轨，并与视频片段联动。
        let made = self.separate_channels(&split_audio, first_new);
        self.caches.resize(self.project.clips.len(), None);
        self.decode_progress.resize(self.project.clips.len(), None);
        self.selected = Some(first_new);
        self.playhead = self.project.clip_start(first_new);
        self.video_tex_key = None;
        self.reset_view();

        let indices: Vec<usize> = (first_new..first_new + count)
            .filter(|i| self.project.clips[*i].is_video())
            .collect();
        self.start_decode(ctx, indices);
        if was_empty {
            // 导入完成后把当前状态设为撤销基线，第一次 Ctrl+Z 不会清空工程。
            self.reset_undo();
        }
        self.autosave();

        let mut msg = format!("已导入 {count} 个片段");
        if made > 0 {
            msg.push_str(&format!("，分离出 {made} 条声道音频"));
        } else if !split_audio.is_empty() {
            msg.push_str("（该素材已有分离音频，未重复创建）");
        }
        if !errors.is_empty() {
            msg.push_str(&format!("，{} 个失败", errors.len()));
        }
        self.status = msg;
    }

    /// 手动把选中视频片段的音频按声道分离成音频轨。
    ///
    /// 导入时会自动分离；旧工程、或重复导入被跳过时可以用这个补一次。
    fn separate_selected_audio(&mut self) {
        let Some(i) = self.selected else {
            self.status = "先选中一条视频片段".to_string();
            return;
        };
        let Some(clip) = self.project.clips.get(i).cloned() else {
            return;
        };
        if !clip.is_video() {
            self.status = "先选中一条视频片段".to_string();
            return;
        }
        if !clip.has_audio {
            self.status = "这条片段没有音轨".to_string();
            return;
        }
        let channels = ycolor_media::probe(Path::new(&clip.path))
            .map(|m| m.audio_channels.max(1))
            .unwrap_or(2)
            .clamp(1, 8);
        // 先清掉上一轮分离出来的声道片段，避免重复叠加。
        if let Some(g) = clip.linked_group {
            let vid = clip.id;
            let mut olds: Vec<usize> = self
                .project
                .clips
                .iter()
                .enumerate()
                .filter(|(_, c)| c.linked_group == Some(g) && c.id != vid && c.channel.is_some())
                .map(|(j, _)| j)
                .collect();
            olds.sort_unstable();
            for j in olds.into_iter().rev() {
                self.delete_clip_at(j);
            }
        }
        let Some(i) = self.project.clips.iter().position(|c| c.id == clip.id) else {
            return;
        };
        let made = self.separate_channels(&[(0, channels)], i);
        self.caches.resize(self.project.clips.len(), None);
        self.decode_progress.resize(self.project.clips.len(), None);
        self.dirty = true;
        self.video_tex_key = None;
        self.status = if made > 0 {
            format!("已分离出 {made} 条声道音频（视频自身音轨已静音）")
        } else {
            "分离失败：没有可用的音轨".to_string()
        };
    }

    /// 把新导入的有声视频按声道分离成音频片段。
    ///
    /// 每个声道一条 A 轨片段（时间/入出点/速度/淡化与视频一致），
    /// 与视频共享 `linked_group`：分割、删除、拖动、改速度都一起走。
    /// 视频片段自身静音，避免和分离出来的声道重复发声。
    fn separate_channels(&mut self, list: &[(usize, u32)], base: usize) -> usize {
        if list.is_empty() {
            return 0;
        }
        let mut made = 0usize;
        let mut group = self
            .project
            .clips
            .iter()
            .filter_map(|c| c.linked_group)
            .max()
            .unwrap_or(0)
            + 1;
        for (vi, channels) in list {
            let vi = base + *vi;
            let Some(video) = self.project.clips.get(vi).cloned() else {
                continue;
            };
            // 同一素材、同一位置已经分离过就跳过（重复导入不会叠加声道轨）。
            if self.project.clips.iter().any(|c| {
                c.channel.is_some()
                    && c.path == video.path
                    && (c.start_s - video.start_s).abs() < 1e-6
            }) {
                continue;
            }
            let g = group;
            group += 1;
            if let Some(v) = self.project.clips.get_mut(vi) {
                v.linked_group = Some(g);
                // 分离后由各声道音频片段发声，视频自带的混缩音轨不再播。
                v.muted = true;
            }
            let (start, end) = (video.start_s, video.end_s());
            for ch in 0..(*channels).min(6) {
                let track = self.project.free_audio_track(start, end);
                let id = self.project.alloc_clip_id();
                let audio = Clip {
                    id,
                    path: video.path.clone(),
                    in_s: video.in_s,
                    out_s: video.out_s,
                    src_duration: video.src_duration,
                    width: 0,
                    height: 0,
                    fps: video.fps,
                    has_audio: true,
                    track,
                    start_s: start,
                    kind: MediaKind::Audio,
                    speed: video.speed,
                    volume: 1.0,
                    muted: false,
                    opacity: 1.0,
                    fade_in_s: video.fade_in_s,
                    fade_out_s: video.fade_out_s,
                    linked_group: Some(g),
                    channel: Some(ch),
                    ..Default::default()
                };
                self.project.clips.push(audio);
                made += 1;
            }
        }
        made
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
    /// 渲染某个片段时实际使用的调色参数与蒙版时间。
    ///
    /// 片段带自己的蒙版时换成片段蒙版，时间也换算成片段内秒数（蒙版跟随片段移动）；
    /// 否则直接用工程参数、时间保持项目时间轴秒数 —— 旧工程的行为完全不变。
    fn clip_params(&self, clip: Option<usize>, time: Option<f64>) -> (GradeParams, Option<f64>) {
        let Some(c) = clip.and_then(|i| self.project.clips.get(i)) else {
            return (self.params.clone(), time);
        };
        // 片段带调色节点时，工程级这一趟保持工程自己的蒙版：
        // 节点与片段的蒙版都在各自的一趟里处理，避免两级混在一起。
        if c.grade != GradeParams::default() || !c.nodes.is_empty() {
            return (self.params.clone(), time);
        }
        if c.local.is_empty() {
            return (self.params.clone(), time);
        }
        let mut p = self.params.clone();
        p.local = c.local.clone();
        (p, time.map(|t| (t - c.start_s).max(0.0)))
    }

    /// 片段的有效调色节点链：按顺序执行，全部节点之后再套工程级调色。
    fn clip_grade_passes(
        &self,
        clip: Option<usize>,
        time: Option<f64>,
    ) -> Vec<(GradeParams, Option<f64>)> {
        clip.and_then(|i| self.project.clips.get(i))
            .map(|c| c.grade_passes(time))
            .unwrap_or_default()
    }

    fn fast_preview_ok(&self, params: &GradeParams) -> bool {
        self.use_gpu
            && params.geometry.is_identity()
            && params.color.is_identity()
            && (params.lut.is_identity() || self.lut.is_some())
            && ycolor_gpu::locals_supported(params)
    }

    /// 播放能不能整帧交给 GPU：几何、蒙版、胶片 LUT、锐化/降噪都在 GPU 支持范围内，
    /// 显示端保持默认（不需要 Tone Mapping），输入色彩空间能等价成
    /// 「sRGB 编码 + 3×3 矩阵」（默认 sRGB、Display P3 这类编码空间都算）。
    fn gpu_playback_ok(&self, params: &GradeParams) -> bool {
        if !self.use_gpu
            || !params.geometry.is_identity()
            || !ycolor_gpu::locals_supported(params)
            || !params.color.display_is_identity()
        {
            return false;
        }
        if !params.lut.is_identity() && self.lut.is_none() {
            return false;
        }
        // 默认 sRGB 输入返回单位矩阵，不必再跑 OCIO 探测。
        ycolor_color::ocio::input_matrix(&params.color).is_some()
    }

    /// 预览解码的长边：跟随播放器画面实际显示的物理像素，
    /// 只往 64 的整数倍取整（窗口边缘拖动几个像素不必重建缓存/解码流）。
    ///
    /// 以前固定 1280，在高 DPI 屏或放大窗口里会把 1280 的画面再放大 1.5–2 倍，
    /// 看起来就是「预览糊」。现在大窗口最多解到 1920，小窗口仍保持 1280；
    /// CPU 回退路径逐帧调色吃不消更高分辨率，维持 720。
    fn preview_long_edge(&self) -> u32 {
        // 调色节点要逐节点跑多趟 CPU 管线，按 CPU 上限给分辨率。
        if !self.fast_preview_ok(&self.params) || self.playhead_has_grade_nodes() {
            return VIDEO_PREVIEW_CPU_MAX;
        }
        self.adaptive_long_edge()
    }

    /// 播放头所在的片段是否带会渲染的调色节点。
    ///
    /// 有节点时预览走 CPU 多趟管线，分辨率要按 CPU 上限收，
    /// 否则 1920 上每帧叠几趟调色会把播放拖成幻灯片。
    fn playhead_has_grade_nodes(&self) -> bool {
        self.project
            .top_clip_at(self.playhead)
            .and_then(|(i, _)| self.project.clips.get(i))
            .map(|c| c.has_grade_passes())
            .unwrap_or(false)
    }

    /// 按窗口里播放器画面的物理像素算长边，64 对齐。
    fn adaptive_long_edge(&self) -> u32 {
        let shown = self.preview_area_px.x.max(self.preview_area_px.y);
        // 留 10% 余量：egui 采样和窗口轻微缩放都不至于立刻发虚。
        let want = (shown * 1.1).ceil().max(1.0) as u32;
        let quantized = ((want + 63) / 64) * 64;
        quantized.clamp(VIDEO_PREVIEW_MIN, VIDEO_PREVIEW_MAX)
    }

    /// 播放流的长边。
    ///
    /// GPU 播放路径（含 OCIO 输入矩阵）处理一帧只要几毫秒，可以按窗口分辨率播；
    /// 只有必须逐帧走 CPU 调色的工程才压到 720，再由 `playback_scale` 继续下调。
    /// 空间类/细节类效果即使在 GPU 上也要几十毫秒（核显 1080p 去朦胧约 54ms），
    /// 播放时先把长边压到 1280，避免开头几秒明显掉帧；暂停取帧仍是完整分辨率。
    fn stream_long_edge(&self) -> u32 {
        // 调色节点与空间类效果一样，播放时按较低分辨率跑，避免 CPU 多趟管线掉帧。
        let heavy = self.heavy_effects() || self.playhead_has_grade_nodes();
        let full = if self.fast_preview_ok(&self.params) || self.gpu_playback_ok(&self.params) {
            let edge = self.adaptive_long_edge();
            if heavy {
                // 核显上 1080p 去朦胧一帧要 50ms 以上，播放先按 960 播。
                edge.min(960)
            } else {
                edge
            }
        } else {
            VIDEO_PREVIEW_CPU_MAX
        };
        if self.playback_scale >= 0.999 {
            return full;
        }
        let want = (full as f32 * self.playback_scale).ceil().max(1.0) as u32;
        let quantized = ((want + 63) / 64) * 64;
        // CPU 回退路径（蒙版/锐化/OCIO）本来就只有 720，必须允许继续降到 360；
        // GPU 上开着空间类/细节类时同理：720 一帧仍要 20ms 以上，
        // 不给继续降的余地就永远卡在 30fps 以下。
        let floor = if full <= VIDEO_PREVIEW_CPU_MAX || heavy {
            360
        } else {
            720
        };
        quantized.clamp(floor, VIDEO_PREVIEW_MAX)
    }

    /// 是否启用了在 GPU 上也偏贵的空间类/细节类效果。
    fn heavy_effects(&self) -> bool {
        self.params.basic.texture != 0.0
            || self.params.basic.clarity != 0.0
            || self.params.basic.dehaze != 0.0
            || self.params.detail.sharpen_amount > 0.0
            || self.params.detail.noise_luminance > 0.0
            || self.params.detail.noise_color > 0.0
    }

    /// 为一个片段算出预览缓存的尺寸与帧率。
    fn preview_geometry(&self, clip: &Clip) -> ((u32, u32), f64) {
        // 缓存分辨率不跟着大窗口无限涨：它常驻内存，优先保证帧率和内存占用。
        let longest = self.preview_long_edge().min(CACHE_PREVIEW_MAX);
        // 没有画面尺寸的片段（音频）兜底用工程尺寸：直接传 0×0 会被
        // `preview_size` 压成 2×2，解码出来的「画面」就是一块色块。
        let (sw, sh) = if clip.width > 0 && clip.height > 0 {
            (clip.width, clip.height)
        } else {
            (self.project.width.max(2), self.project.height.max(2))
        };
        let size = ycolor_media::preview_size(sw, sh, longest);
        let dur = clip.duration().max(0.01);
        // 分辨率随窗口自适应，帧率按内存预算降低：宁可变粗也不能把内存吃满。
        let frame_bytes = (size.0 as f64 * size.1 as f64 * 3.0).max(1.0);
        let by_bytes = (MAX_PREVIEW_BYTES / (frame_bytes * dur)).clamp(2.0, 24.0);
        let fps = clip.fps.clamp(5.0, 24.0).min(by_bytes).max(2.0);
        (size, fps)
    }

    /// 后台解码指定片段（同一时刻只跑一条解码线程）。
    ///
    /// 只解码视频片段：音频片段没有画面尺寸（0×0），跟着进来会被
    /// `preview_size` 兜成 2×2，既白费解码，又可能被同素材的视频片段
    /// 当成缓存借走，预览就变成一块放大的色块。
    fn start_decode(&mut self, ctx: &eframe::egui::Context, indices: Vec<usize>) {
        let jobs: Vec<(usize, f64, f64)> = indices
            .iter()
            .filter(|&&i| {
                self.project
                    .clips
                    .get(i)
                    .map(|c| c.is_video())
                    .unwrap_or(false)
            })
            .filter_map(|&i| self.project.clips.get(i).map(|c| (i, c.in_s, c.out_s)))
            .collect();
        self.start_decode_jobs(ctx, jobs);
    }

    /// 按 (片段下标, 入点, 出点) 排解码；范围可以比片段本身大，
    /// 这样分割时一次解码就能同时喂饱两段。
    fn start_decode_jobs(&mut self, ctx: &eframe::egui::Context, jobs: Vec<(usize, f64, f64)>) {
        let prepared: Vec<(String, f64, f64, (u32, u32), (u32, u32), f64)> = jobs
            .iter()
            .filter_map(|&(i, in_s, out_s)| {
                let clip = self.project.clips.get(i)?;
                let mut range = clip.clone();
                range.in_s = in_s;
                range.out_s = out_s;
                let (size, fps) = self.preview_geometry(&range);
                Some((
                    clip.path.clone(),
                    in_s.max(0.0),
                    out_s,
                    size,
                    (clip.width, clip.height),
                    fps,
                ))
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
            for (path, in_s, out_s, size, source, fps) in prepared {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let tx_p = tx.clone();
                let key = path.clone();
                let label = Path::new(&path)
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| path.clone());
                let result = ycolor_media::decode_clip(
                    Path::new(&path),
                    in_s,
                    out_s,
                    size,
                    source,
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
                    // 纯音频片段没有画面可解，跳过缓存解码。
                    if c.is_video() {
                        self.pending_decode.push((i, c.in_s, c.out_s));
                    }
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

    /// 波形缓存的素材区间键：路径 + 入点 + 出点。
    fn wave_key(clip: &Clip) -> (String, u64, u64) {
        (clip.path.clone(), clip.in_s.to_bits(), clip.out_s.to_bits())
    }

    /// 给还没波形的音频片段起后台提取任务。
    ///
    /// 限频扫描（400ms）：波形只在片段增删/裁剪后才有变化，不必每帧检查。
    fn ensure_waveforms(&mut self, ctx: &eframe::egui::Context) {
        if self.project.clips.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        if let Some(t) = self.wave_scan_at {
            if now.duration_since(t) < std::time::Duration::from_millis(400) {
                return;
            }
        }
        self.wave_scan_at = Some(now);

        // 删掉的片段顺手清掉缓存与在飞标记。
        let ids: std::collections::HashSet<u64> =
            self.project.clips.iter().map(|c| c.id).collect();
        self.wave_cache.retain(|id, _| ids.contains(id));
        self.wave_pending.retain(|id| ids.contains(id));

        for clip in &self.project.clips {
            if !(clip.is_audio() || clip.has_audio) || clip.source_span() <= 0.0 {
                continue;
            }
            let key = Self::wave_key(clip);
            if self.wave_cache.get(&clip.id).map(|(k, _)| k) == Some(&key) {
                continue;
            }
            if self.wave_pending.contains(&clip.id) {
                continue;
            }
            self.wave_pending.insert(clip.id);
            let id = clip.id;
            let path = clip.path.clone();
            let start = clip.in_s;
            let span = clip.source_span();
            let tx = self.wave_tx.clone();
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                // 每秒约 90 桶：几百像素宽的片段画出来正好，长片段封顶 4096 桶。
                let buckets = ((span * 90.0).round() as usize).clamp(64, 4096);
                let peaks =
                    ycolor_media::audio_peaks(Path::new(&path), start, span, buckets)
                        .unwrap_or_default();
                let _ = tx.send((id, key, peaks));
                ctx.request_repaint();
            });
        }
    }

    /// 收下后台提取好的波形。
    fn poll_waveforms(&mut self) {
        while let Ok((id, key, peaks)) = self.wave_rx.try_recv() {
            self.wave_pending.remove(&id);
            self.wave_cache.insert(id, (key, Arc::new(peaks)));
        }
    }

    fn split_at_playhead(&mut self, _ctx: &eframe::egui::Context) {
        let playhead = self.playhead;
        // 分割会一次插入多个片段（视频 + 分离出来的声道），下标整体变化：
        // 先按片段 id 记住缓存，切完再按 id 装回去。
        let before: Vec<(u64, Option<ClipCache>, Option<f32>)> = self
            .project
            .clips
            .iter()
            .enumerate()
            .map(|(i, c)| {
                (
                    c.id,
                    self.caches.get(i).cloned().flatten(),
                    self.decode_progress.get(i).copied().flatten(),
                )
            })
            .collect();
        let new_index = match self.project.split_at(playhead) {
            Ok(i) => i,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let mut caches: Vec<Option<ClipCache>> = Vec::with_capacity(self.project.clips.len());
        let mut progress: Vec<Option<f32>> = Vec::with_capacity(self.project.clips.len());
        for c in &self.project.clips {
            match before.iter().find(|(id, ..)| *id == c.id) {
                Some((_, cache, prog)) => {
                    caches.push(cache.clone());
                    progress.push(*prog);
                }
                None => {
                    caches.push(None);
                    progress.push(None);
                }
            }
        }
        // 新切出来的右半段沿用同一素材的缓存（同一份帧，只是换一个起点）。
        // 只从「视频片段」借，而且缓存尺寸要正常：音频片段也可能带着同路径的
        // 缓存（0×0 被兜成 2×2），借过来预览就只剩一块放大色块。
        for i in 0..self.project.clips.len() {
            if caches[i].is_some() || !self.project.clips[i].is_video() {
                continue;
            }
            let path = self.project.clips[i].path.clone();
            if let Some(j) = (0..self.project.clips.len()).find(|&j| {
                j != i
                    && self.project.clips[j].is_video()
                    && self.project.clips[j].path == path
                    && caches[j]
                        .as_ref()
                        .map_or(false, |c| c.w.max(c.h) >= 16)
            }) {
                caches[i] = caches[j].clone();
                progress[i] = progress[j];
            }
        }
        self.caches = caches;
        self.decode_progress = progress;
        self.video_tex_key = None;
        // 下标整体变了，播放流/预起流/高清帧一律作废，下一帧按新时间轴重开。
        self.play_stream = None;
        self.pending_stream = None;
        self.held_frame = None;
        self.sharp_frame = None;
        self.pending_decode.clear();
        for (i, c) in self.project.clips.iter().enumerate() {
            if c.is_video() && self.caches.get(i).map_or(true, |x| x.is_none()) {
                self.pending_decode.push((i, c.in_s, c.out_s));
            }
        }
        self.selected = Some(new_index.saturating_sub(1));
        self.status = format!("已在 {} 处分割（视频与分离音频同步）", fmt_time(playhead));
    }

    fn delete_selected(&mut self) {
        let Some(i) = self.selected else {
            return;
        };
        if i >= self.project.clips.len() {
            return;
        }
        if self.project.clip_locked(i) {
            self.status = "轨道已锁定，先解锁再删除".to_string();
            return;
        }
        // 联动组（视频 + 分离出来的声道音频）一起删，从后往前删下标才不乱。
        let mut targets = self.project.linked_indices(i);
        targets.sort_unstable();
        targets.dedup();
        for t in targets.into_iter().rev() {
            if self.project.clip_locked(t) {
                continue;
            }
            self.delete_clip_at(t);
        }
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

    /// 删掉下标 `i` 的单个片段，并把缓存/解码队列/播放流的下标一起挪正。
    fn delete_clip_at(&mut self, i: usize) {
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
        // 留下的是「上一帧画面」，不能让它落到已经换位的片段下标上。
        match self.held_frame.as_mut() {
            Some(h) if h.index == i => self.held_frame = None,
            Some(h) if h.index > i => h.index -= 1,
            _ => {}
        }
        self.play_stream = None;
        self.pending_stream = None;
        self.last_frame_time = None;
        self.sharp_frame = None;
    }

    /// 把一段复制出来的片段追加到工程末尾（下标不变，避免搬动播放流）。
    fn append_clip(&mut self, mut clip: Clip, start: f64) -> usize {
        clip.id = self.project.alloc_clip_id();
        clip.start_s = ycolor_media::project::snap_to_frame(
            start.max(0.0),
            self.project.fps,
        );
        clip.linked_group = None;
        let index = self.project.clips.len();
        let is_video = clip.is_video();
        let (in_s, out_s) = (clip.in_s, clip.out_s);
        self.project.clips.push(clip);
        self.caches.push(None);
        self.decode_progress.push(None);
        if is_video {
            self.pending_decode.push((index, in_s, out_s));
        }
        self.selected = Some(index);
        self.dirty = true;
        self.video_tex_key = None;
        self.preview_layers_key = None;
        self.held_frame = None;
        self.sharp_frame = None;
        self.reset_play_position();
        index
    }

    /// 同类型同轨道上从 `start` 起找第一个不重叠的落点。
    fn first_free_start(
        &self,
        kind: MediaKind,
        track: usize,
        start: f64,
        dur: f64,
    ) -> f64 {
        let fps = self.project.fps.clamp(1.0, 240.0);
        let mut start = ycolor_media::project::snap_to_frame(start.max(0.0), fps);
        let mut spans: Vec<(f64, f64)> = self
            .project
            .clips
            .iter()
            .filter(|c| c.kind == kind && c.track == track)
            .map(|c| (c.start_s, c.end_s()))
            .collect();
        spans.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (s, e) in spans {
            if start < e - 1e-4 && start + dur > s + 1e-4 {
                start = ycolor_media::project::snap_to_frame(e, fps);
            }
        }
        start
    }

    fn copy_selected(&mut self) {
        let Some(i) = self.selected else {
            return;
        };
        let Some(clip) = self.project.clips.get(i) else {
            return;
        };
        self.clipboard = Some(clip.clone());
        self.status = format!("已复制 {}", clip.display_name());
    }

    fn cut_selected(&mut self) {
        let Some(i) = self.selected else {
            return;
        };
        if self.project.clip_locked(i) {
            self.status = "轨道已锁定，先解锁再剪切".to_string();
            return;
        }
        self.copy_selected();
        self.delete_selected();
        self.status = "已剪切片段".to_string();
    }

    fn paste_clip(&mut self) {
        let Some(src) = self.clipboard.clone() else {
            self.status = "剪贴板为空".to_string();
            return;
        };
        let dur = src.duration();
        if dur <= 0.0 {
            return;
        }
        let start = self.first_free_start(src.kind, src.track, self.playhead, dur);
        let index = self.append_with_links(src, start);
        let name = self
            .project
            .clips
            .get(index)
            .map(|c| c.display_name())
            .unwrap_or_default();
        self.status = format!("已粘贴 {name} 到 {}", fmt_time(start));
    }

    fn duplicate_selected(&mut self) {
        let Some(i) = self.selected else {
            return;
        };
        let Some(clip) = self.project.clips.get(i).cloned() else {
            return;
        };
        let dur = clip.duration();
        let kind = clip.kind;
        let track = clip.track;
        // 剪映的「复制一份」默认贴在原片段右侧；右侧被占则继续往后找空位。
        let desired = clip.end_s().max(self.playhead);
        let start = self.first_free_start(kind, track, desired, dur);
        let index = self.append_with_links(clip, start);
        let name = self
            .project
            .clips
            .get(index)
            .map(|c| c.display_name())
            .unwrap_or_default();
        self.status = format!("已复制一份 {name}");
    }

    /// 追加一个片段；如果是联动组里的视频，把同组的分离音频一起复制过去，
    /// 副本之间重新建一个联动组，复制出来的片段照样能同步裁剪。
    fn append_with_links(&mut self, clip: Clip, start: f64) -> usize {
        let members: Vec<Clip> = match clip.linked_group {
            Some(g) => self
                .project
                .clips
                .iter()
                .filter(|c| c.linked_group == Some(g) && c.id != clip.id)
                .cloned()
                .collect(),
            None => Vec::new(),
        };
        let index = self.append_clip(clip.clone(), start);
        if members.is_empty() {
            return index;
        }
        let group = self
            .project
            .clips
            .iter()
            .filter_map(|c| c.linked_group)
            .max()
            .unwrap_or(0)
            + 1;
        self.project.clips[index].linked_group = Some(group);
        self.project.clips[index].muted = true;
        for mut m in members {
            let offset = m.start_s - clip.start_s;
            m.id = self.project.alloc_clip_id();
            m.start_s = ycolor_media::project::snap_to_frame(
                (start + offset).max(0.0),
                self.project.fps,
            );
            m.linked_group = Some(group);
            self.project.clips.push(m);
            self.caches.push(None);
            self.decode_progress.push(None);
        }
        self.dirty = true;
        index
    }

    /// 波纹删除：删除后同轨后续片段整体前移，补上空隙。
    fn ripple_delete_selected(&mut self) {
        let Some(i) = self.selected else {
            return;
        };
        let Some(clip) = self.project.clips.get(i) else {
            return;
        };
        if self.project.clip_locked(i) {
            self.status = "轨道已锁定，先解锁再删除".to_string();
            return;
        }
        let (kind, track, start, end) = (clip.kind, clip.track, clip.start_s, clip.end_s());
        let shift = end - start;
        self.delete_selected();
        let fps = self.project.fps.clamp(1.0, 240.0);
        for c in &mut self.project.clips {
            if c.kind == kind && c.track == track && c.start_s >= end - 1e-6 {
                c.start_s = ycolor_media::project::snap_to_frame(
                    (c.start_s - shift).max(0.0),
                    fps,
                );
            }
        }
        self.playhead = self
            .playhead
            .min(self.project.total_duration())
            .max(0.0);
        self.reset_play_position();
        self.status = "已波纹删除片段".to_string();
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
    ///
    /// `forward_guard` 为假时只把帧画出来，不参与播放「只许前进」的时间守卫：
    /// 解码流热身期间用内存缓存先顶上，不能因为缓存帧时间稍晚就把后面的流帧全拦掉。
    fn ensure_video_frame(&mut self, ctx: &eframe::egui::Context, forward_guard: bool) {
        // 播放到结尾时 top_clip_at 会返回 None，这里把时间往回挪一点，停在最后一帧。
        let total = self.project.total_duration();
        let t = self.playhead.min((total - 1e-3).max(0.0));
        let Some((index, local)) = self.project.top_clip_at(t) else {
            return;
        };
        // 播放刚停下时，优先复用刚上屏的那一帧：缓存帧率可能只有几 fps，
        // 按缓存取帧会取到更早的时间点，画面就「往回跳一下」。
        // 播放头离开这一帧（拖动/逐帧/跨片段）后自然退回缓存路径。
        //
        // 拖播放头时例外：这一帧是按播放降级分辨率（playback_scale 可能压到 360/720）
        // 解码的，放大到预览区就是一块糊掉的颜色。拖动一律走内存缓存（1280 长边起）。
        if let Some(held) = self.held_frame.as_ref().filter(|_| !self.scrubbing) {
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
                        self.present_frame(
                            ctx,
                            bytes.as_slice(),
                            w,
                            h,
                            Some(time),
                            forward_guard,
                            Some(index),
                        );
                        self.video_tex_key = Some(PreviewKey::Held(index));
                    }
                    return;
                }
            }
        }
        // 缓存暂时缺失（刚分割、正在补解码）时保留上一帧画面，不要清成黑屏。
        // 尺寸异常小的缓存（例如 0×0 的音频片段被兜成 2×2）直接丢掉重解，
        // 否则预览会一直显示放大后的色块。
        let cache = match self.caches.get(index).and_then(|c| c.clone()) {
            Some(c) if c.w.max(c.h) >= 16 && !c.frames.is_empty() => c,
            other => {
                if other.as_ref().map_or(false, |c| c.w.max(c.h) < 16) {
                    if let Some(slot) = self.caches.get_mut(index) {
                        *slot = None;
                    }
                    if !self.playing {
                        if let Some(c) = self.project.clips.get(index) {
                            let job = (index, c.in_s, c.out_s);
                            if !self.pending_decode.iter().any(|(j, ..)| *j == index) {
                                self.pending_decode.push(job);
                            }
                        }
                    }
                }
                return;
            }
        };
        let fps = cache.fps.max(1.0);
        let (clip_in, speed) = self
            .project
            .clips
            .get(index)
            .map(|c| (c.in_s, c.speed.clamp(0.05, 8.0)))
            .unwrap_or((0.0, 1.0));
        // 缓存可能比片段本身宽（分割后两段共用），按素材时间换算帧号。
        // 快放/慢放时片段内时间要乘速度才是素材时间。
        let src_time = clip_in + local * speed;
        let frame_index = ((((src_time - cache.base_in) * fps).floor()).max(0.0) as usize)
            .min(cache.frames.len() - 1);
        if self.video_tex_key == Some(PreviewKey::Cache(index, frame_index)) {
            return;
        }

        let (w, h) = (cache.w, cache.h);
        // 时间节点蒙版按项目时间判断当前帧是否在区间内。
        let frame_src_time = cache.base_in + frame_index as f64 / fps;
        let gtime = self.project.clip_start(index) + (frame_src_time - clip_in).max(0.0) / speed;
        self.present_frame(
            ctx,
            &cache.frames[frame_index],
            w,
            h,
            Some(gtime),
            forward_guard,
            Some(index),
        );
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
        matrix: Option<&[[f32; 3]; 3]>,
        params: &GradeParams,
    ) -> bool {
        let (Some(state), Some(gpu)) = (self.wgpu_state.clone(), self.gpu.as_ref()) else {
            return false;
        };
        let tex = match gpu.grade_preview_texture(
            bytes,
            w,
            h,
            params,
            time,
            self.lut.as_ref(),
            matrix,
            self.false_color,
        ) {
            Ok(t) => t,
            // 这一帧画不出来（比如显存不够），让调用方走回读 / CPU 路径。
            Err(_) => return false,
        };
        // 尺寸没变、显示的也还是同一块纹理（真实画面 / 伪色）时不用重注册，
        // 这一帧已经画进去，等 egui 采样即可。
        let fc_changed = self.video_native_fc != self.false_color;
        if self.video_native.map(|(_, nw, nh)| (nw, nh)) != Some((w, h)) || fc_changed {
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
            self.video_native_fc = self.false_color;
            // 画面改由显存纹理提供，CPU 侧那张不再参与显示。
            self.video_tex = None;
            self.video_tex_key = None;
            ctx.request_repaint();
        }
        true
    }

    /// 显存快路径上屏后刷新直方图/示波器。
    ///
    /// 播放中只回读缩到长边 320 的采样（整帧的几十分之一），而且是异步的：
    /// 这一帧提交、下一帧取结果，不卡 `poll(Wait)`，示波器只落后一帧。
    /// 暂停时回读整帧，直方图更准，也只在换帧时跑一次。
    fn monitor_native(&mut self, ctx: &eframe::egui::Context, w: usize, h: usize, scopes_on: bool) {
        if self.playing {
            let sample = match self.gpu.as_ref() {
                Some(gpu) if scopes_on => gpu.read_preview_scaled(w, h).ok().flatten(),
                _ => None,
            };
            if let Some((rgba, sw, sh)) = sample {
                self.update_scopes(ctx, &rgba, sw, sh, 4);
            }
            if scopes_on {
                // 回读结果要到下一轮 poll 才就绪，保证还有一帧去收。
                ctx.request_repaint();
            }
            return;
        }
        let full = self.gpu.as_ref().and_then(|g| g.read_preview(w, h).ok());
        if let Some(rgba) = full {
            self.hist = Some(histogram_rgba8(&rgba));
            if scopes_on {
                self.update_scopes(ctx, &rgba, w, h, 4);
            }
        }
    }

    /// 后台取一张与暂停帧同时间点的高清帧。
    ///
    /// 播放跟不上时播放流的分辨率会被自动降下来，暂停留下的那一帧也就偏软。
    /// 这里用 ffmpeg 单独取同一时间点的完整分辨率帧，到了再无缝替换，
    /// 因为时间点完全一致，不会出现「暂停后画面往回跳」。
    fn spawn_sharp_frame(&mut self, index: usize, time: f64) -> Option<SharpFrameJob> {
        let clip = self.project.clips.get(index)?;
        let clip_start = self.project.clip_start(index);
        // `time` 是项目时间，换算回该片段的素材时间（变速片段按速度折算）。
        let src_time = clip.source_time((time - clip_start).max(0.0));
        let (w, h) = ycolor_media::preview_size(clip.width, clip.height, self.preview_long_edge());
        let path = PathBuf::from(&clip.path);
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let frame = ycolor_media::frame_at(&path, src_time, (w, h))
                .ok()
                .map(|img| {
                    let mut out = Vec::with_capacity(w as usize * h as usize * 3);
                    img.to_rgb8(&mut out, ycolor_color::Transfer::Srgb);
                    out
                });
            let _ = tx.send(frame);
        });
        Some(SharpFrameJob {
            index,
            time,
            w: w as usize,
            h: h as usize,
            rx,
        })
    }

    /// 暂停时检查后台高清帧是否到了；到了就替换画面（并留在 `held_frame` 里复用）。
    fn poll_sharp_frame(&mut self, ctx: &eframe::egui::Context) {
        let Some(job) = self.sharp_frame.take() else {
            return;
        };
        match job.rx.try_recv() {
            Ok(Some(bytes)) => {
                self.present_frame(ctx, &bytes, job.w, job.h, Some(job.time), false, Some(job.index));
                self.held_frame = Some(HeldFrame {
                    index: job.index,
                    w: job.w,
                    h: job.h,
                    time: job.time,
                    bytes: Arc::new(bytes),
                });
                self.video_tex_key = Some(PreviewKey::Held(job.index));
            }
            Ok(None) | Err(TryRecvError::Disconnected) => {}
            Err(TryRecvError::Empty) => self.sharp_frame = Some(job),
        }
    }

    /// 蒙版跟踪任务的进度与结果。
    fn poll_mask_track(&mut self) {
        let Some(job) = self.track_job.as_mut() else {
            return;
        };
        let mut done = None;
        while let Ok(msg) = job.rx.try_recv() {
            match msg {
                TrackMsg::Progress(p) => self.mask_track_progress = p,
                TrackMsg::Done(result) => {
                    done = Some(result);
                    break;
                }
            }
        }
        let Some(result) = done else {
            return;
        };
        let job = self.track_job.take().unwrap();
        match result {
            Ok(points) => {
                let target = job.target;
                let mut applied = false;
                if let Some(clip) = self.project.clips.iter_mut().find(|c| c.id == target.clip_id) {
                    if let Some(node) = clip.nodes.iter_mut().find(|n| n.id == target.node_id) {
                        if let Some(adj) = node.grade.local.get_mut(target.mask) {
                            adj.track = Some(ycolor_color::params::MaskTrack {
                                points: points.clone(),
                            });
                            applied = true;
                        }
                    }
                }
                if applied {
                    self.status = format!("蒙版跟踪完成：{} 个采样点", points.len());
                    self.dirty = true;
                    self.video_tex_key = None;
                    self.preview_layers_key = None;
                } else {
                    self.status = "跟踪完成，但目标节点已被修改".to_string();
                }
            }
            Err(e) => self.status = format!("蒙版跟踪失败：{e}"),
        }
    }

    /// 从播放头开始跟踪一个节点蒙版。
    fn start_mask_track(&mut self, clip_index: usize, node_id: u64, mask_index: usize) {
        if self.track_job.is_some() {
            self.status = "上一个跟踪还在进行".to_string();
            return;
        }
        let Some(clip) = self.project.clips.get(clip_index) else {
            return;
        };
        let Some(node) = clip.nodes.iter().find(|n| n.id == node_id) else {
            return;
        };
        let Some(adj) = node.grade.local.get(mask_index) else {
            return;
        };
        let Some(point) = mask_center(&adj.mask) else {
            self.status = "这个蒙版类型暂不支持跟踪".to_string();
            return;
        };
        let dur = clip.duration().max(0.01);
        let start_local = (self.playhead - clip.start_s).clamp(0.0, (dur - 0.05).max(0.0));
        let from = clip.source_time(start_local);
        if clip.out_s - from < 0.08 {
            self.status = "播放头太靠近片段结尾，无法跟踪".to_string();
            return;
        }
        let path = PathBuf::from(&clip.path);
        let source = (clip.width.max(2), clip.height.max(2));
        let out_s = clip.out_s;
        let speed = clip.speed.clamp(0.05, 8.0);
        let fps = clip.fps.clamp(6.0, 20.0);
        let opts = ycolor_media::track::TrackOptions {
            start_local,
            point,
            fps,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_thread = cancel.clone();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let tx_progress = tx.clone();
            let result = ycolor_media::track::track_point(
                &path,
                source,
                from,
                out_s,
                speed,
                &opts,
                &cancel_thread,
                |p| {
                    let _ = tx_progress.send(TrackMsg::Progress(p));
                },
            );
            let _ = tx.send(TrackMsg::Done(result));
        });
        self.track_job = Some(TrackJob {
            rx,
            target: TrackTarget {
                clip_id: clip.id,
                node_id,
                mask: mask_index,
            },
            cancel,
        });
        self.mask_track_progress = 0.0;
        self.status = "正在跟踪蒙版…".to_string();
    }

    /// 一帧 RGB 调色后上传成预览纹理（缓存取帧和流式播放共用）。
    ///
    /// `clip` 是这一帧所属的片段下标：片段自带蒙版时按它的蒙版渲染。
    /// 返回 false 表示这一帧比上次上屏的更早，被「只许前进」的守卫拦下了。
    fn present_frame(
        &mut self,
        ctx: &eframe::egui::Context,
        bytes: &[u8],
        w: usize,
        h: usize,
        time: Option<f64>,
        forward_guard: bool,
        clip: Option<usize>,
    ) -> bool {
        // 播放中画面只许前进：流式解码刚重启时管道里可能还留着更早的帧、
        // 缓存顶帧也可能比解码流新，直接上屏就会看到「回帧」。
        // 所有上屏路径都经过这里，统一在这一处拦；用户拖动播放头时除外。
        if let (Some(t), true) = (time, forward_guard) {
            if self.playing && !self.scrubbing {
                if let Some(prev) = self.last_frame_time {
                    if t + 1.0e-4 < prev {
                        return false;
                    }
                }
                self.last_frame_time = Some(t);
            }
        }
        // 示波器（波形/矢量）逐帧刷新：GPU 路径下只回读缩小到长边 320 的采样，
        // 数据量是整帧的几十分之一，播放中也能跟上画面。
        let scopes_on = self.scopes_on();
        // 片段自带蒙版时换成该片段的参数，蒙版时间也换成片段内秒数。
        let (params, mask_time) = self.clip_params(clip, time);
        // 片段调色节点链：有节点时强制走 CPU 多趟渲染，保证节点顺序与蒙版正确。
        let clip_grades = self.clip_grade_passes(clip, time);
        // GPU 快路径：GPU 能直接算完这组参数（含胶片 LUT，无几何和 OCIO 改动，
        // 蒙版类型也都支持）时，直接让它吃 8bit 帧再吐 8bit，
        // 省掉 CPU 侧的线性化、编码和 RGB→RGBA 扩张（1280 长边一帧要上百毫秒）。
        // 节点链需要多趟渲染，交给下面的 CPU 路径。
        let fast_ok = self.fast_preview_ok(&params) && clip_grades.is_empty();
        if fast_ok {
            // 首选：与 egui 共用 wgpu 设备，调色结果留在显存里直接采样上屏，
            // 连「回读 → Color32 → 再上传纹理」这一圈都省了。
            let native = self.present_native_frame(ctx, bytes, w, h, mask_time, None, &params);
            if native {
                self.monitor_native(ctx, w, h, scopes_on);
                return true;
            }
        }
        // 播放/拖时间轴时：OCIO 输入空间能化成 3×3 矩阵时，整帧调色同样交给 GPU。
        // 这里只跳过锐化/降噪（GPU 未实现），暂停取帧与导出仍是 CPU 完整质量。
        if !fast_ok && clip_grades.is_empty() && (self.playing || self.scrubbing) {
            if let Some(matrix) = ycolor_color::ocio::input_matrix(&params.color) {
                if self.gpu_playback_ok(&params)
                    && self.present_native_frame(ctx, bytes, w, h, mask_time, Some(&matrix), &params)
                {
                    self.monitor_native(ctx, w, h, scopes_on);
                    return true;
                }
            }
        }
        // 走到这里说明这一帧画在了 CPU 纹理上（有 LUT/蒙版/几何，或快速路径出错）：
        // 显存纹理先让位，否则画面会一直停在上一帧快速路径的结果上。
        self.drop_native_id();
        // 回读路径只在默认输入空间下可用：非默认输入的 OCIO 解码在 CPU 侧。
        let fast = if fast_ok {
            self.gpu.as_ref().and_then(|g| {
                g.grade_preview(bytes, w, h, &params, mask_time, self.lut.as_ref(), None)
                    .ok()
            })
        } else {
            None
        };
        if let Some(rgba) = fast {
            // 直方图只在暂停时算；示波器跟着画面逐帧刷新。
            if !self.playing {
                self.hist = Some(histogram_rgba8(&rgba));
            }
            if scopes_on {
                self.update_scopes(ctx, &rgba, w, h, 4);
            }
            // 回读的 RGBA 直接转成像素，省掉 from_rgba_unmultiplied 的逐像素反预乘；
            // 伪色在 CPU 侧整帧映射（这一路径没有 GPU 显示纹理）。
            let pixels: Vec<eframe::egui::Color32> = if self.false_color {
                rgba
                    .chunks_exact(4)
                    .map(|p| {
                        let l = (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32)
                            / 255.0;
                        let c = false_color_rgb(l);
                        eframe::egui::Color32::from_rgb(c[0], c[1], c[2])
                    })
                    .collect()
            } else {
                rgba
                    .chunks_exact(4)
                    .map(|p| {
                        eframe::egui::Color32::from_rgba_premultiplied(p[0], p[1], p[2], p[3])
                    })
                    .collect()
            };
            let color = eframe::egui::ColorImage {
                size: [w, h],
                pixels,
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
        let t_decode = std::time::Instant::now();
        let src = pipe.decode(bytes, w, h);
        self.perf_decode_ms += t_decode.elapsed().as_secs_f64() * 1000.0;
        let t_render = std::time::Instant::now();
        // 播放中用 Preview 质量：跳过降噪等昂贵细节，暂停/导出仍走 Full。
        let quality = if self.playing {
            ycolor_color::Quality::Preview
        } else {
            ycolor_color::Quality::Full
        };
        let img = render_image_layered(
            &src,
            &clip_grades,
            &params,
            &self.gpu,
            self.use_gpu,
            mask_time,
            self.lut.as_ref(),
            quality,
        );
        self.perf_render_ms += t_render.elapsed().as_secs_f64() * 1000.0;
        // 播放中跳过直方图（约 50 万像素逐点 powf，每帧几毫秒），暂停后再补算；
        // 示波器只需要抽样，播放中也逐帧刷新。
        if !self.playing {
            self.hist = Some(histogram(&img));
        }
        if scopes_on {
            self.update_scopes_image(ctx, &img);
        }
        // CPU 路径同样复用贴图：每帧新建纹理等于每帧重新分配一块显存。
        let t_rgb = std::time::Instant::now();
        let mut rgb = Vec::new();
        pipe.to_rgb8(&img, &mut rgb);
        if self.false_color {
            apply_false_color(&mut rgb);
        }
        let color = eframe::egui::ColorImage {
            size: [img.width, img.height],
            pixels: rgb
                .chunks_exact(3)
                .map(|p| eframe::egui::Color32::from_rgb(p[0], p[1], p[2]))
                .collect(),
        };
        self.perf_rgb_ms += t_rgb.elapsed().as_secs_f64() * 1000.0;
        let t_upload = std::time::Instant::now();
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
        self.perf_upload_ms += t_upload.elapsed().as_secs_f64() * 1000.0;
        true
    }

    /// 播放时的预览尺寸与帧率。
    ///
    /// 帧率按「时间轴上的有效运动帧率」算：慢放/升格素材源帧率再高，
    /// 时间轴上每帧也只前进 speed/源帧率，按源帧率输出只是把同一画面
    /// 重复渲染 1/speed 次（0.25× 的 120fps 素材会被当成 60fps 播，
    /// 每帧调色要跑两遍），所以按 `源帧率 × speed` 输出，封顶 60fps。
    fn stream_geometry(clip: &Clip, long_edge: u32) -> ((u32, u32), f64) {
        let size = ycolor_media::preview_size(clip.width, clip.height, long_edge);
        let speed = clip.speed.clamp(0.05, 8.0);
        let fps = (clip.fps * speed).clamp(5.0, PLAY_MAX_FPS);
        (size, fps)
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
                || (next.speed - cur.speed).abs() > 1e-6
                // 切点两侧有淡入淡出时不能连成一条流，否则淡入淡出会被跳过。
                || cur.fade_out_s > 0.01
                || next.fade_in_s > 0.01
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
        let (size, fps) = Self::stream_geometry(clip, self.stream_long_edge());
        let base_in = src_time.max(clip.in_s).min(clip.out_s);
        let speed = clip.speed.clamp(0.05, 8.0);
        // 实测硬解（d3d11va）要多一次显存回读，4K 预览反而明显慢于软解，
        // 播放流统一走软解；解码跟不上时由 `update_play_stream` 自动降分辨率。

        // 缓冲别开太深：8 帧（约 0.25s）既够吸收解码抖动，又不会让画面明显滞后。
        let (tx, rx) = sync_channel::<StreamMsg>(8);
        let source = (clip.width, clip.height);
        std::thread::spawn(move || {
            let mut decoder = match ycolor_media::StreamDecoder::open(
                &path, base_in, out_s, size, source, fps, speed,
            ) {
                Ok(d) => d,
                Err(_) => {
                    let _ = tx.send(StreamMsg::Ended);
                    return;
                }
            };
            loop {
                match decoder.read_frame() {
                    Ok(Some(buf)) => {
                        if tx.send(StreamMsg::Frame(buf)).is_err() {
                            return;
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
            // 解码器输出按目标帧率走，setpts 已把时间压缩/拉长，这里按源时间步进。
            step: speed / fps,
            last_req: src_time,
            last_tick: std::time::Instant::now(),
            late_since: None,
            ended: false,
        })
    }

    /// 从 `src_time` 起重开一条流式解码流，替换掉旧的那条。
    fn start_play_stream(&mut self, clip_index: usize, src_time: f64) {
        // CPU 预览路径（OCIO、降噪、纹理/清晰度/去朦胧）在 720p 一帧要几十毫秒，
        // 起播就别先跑满分辨率再等自动降级：直接从半分辨率起播，
        // 避免开头几秒像 PPT 一样卡。GPU 播放路径（含 OCIO 输入矩阵）不用降。
        if self.playback_scale >= 0.999
            && !(self.fast_preview_ok(&self.params) || self.gpu_playback_ok(&self.params))
        {
            self.playback_scale = 0.5;
            self.playback_scale_gpu = false;
            self.ui_dt_avg = 0.0;
        }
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
        self.sharp_frame = None;
    }

    /// 丢掉当前预览画面（换工程、撤销回滚）：显存里的预览纹理也一起注销。
    fn clear_video_preview(&mut self) {
        self.video_tex = None;
        self.video_tex_key = None;
        self.held_frame = None;
        self.sharp_frame = None;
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
        // 开播后暂停补帧的结果已经没用了（时间点会被新画面顶掉）。
        self.sharp_frame = None;
        let total = self.project.total_duration();
        let t = self.playhead.min((total - 1e-3).max(0.0));
        let Some((index, local)) = self.project.top_clip_at(t) else {
            self.play_stream = None;
            self.pending_stream = None;
            return;
        };
        let (clip_in, clip_fps, clip_w, clip_h, clip_speed) = match self.project.clips.get(index) {
            Some(c) => (
                c.in_s,
                c.fps,
                c.width,
                c.height,
                c.speed.clamp(0.05, 8.0),
            ),
            None => {
                self.play_stream = None;
                self.pending_stream = None;
                return;
            }
        };
        let src_time = clip_in + local * clip_speed;
        // 与 `stream_geometry` 保持一致：慢放素材按时间轴上的有效帧率取帧。
        let fps = (clip_fps * clip_speed).clamp(5.0, PLAY_MAX_FPS);
        let (want_w, _) = ycolor_media::preview_size(clip_w, clip_h, self.stream_long_edge());
        let half = 0.5 * clip_speed / fps;

        // 拖时间轴时先用内存缓存顶住，别每一帧都重启一次 ffmpeg。
        if self.scrubbing {
            self.pending_stream = None;
            self.ensure_video_frame(ctx, true);
            return;
        }

        // 空间类效果全关后播放不再需要降分辨率：直接恢复完整分辨率。
        // （降级也可能是被这三项拖垮的，关掉它们就没必要一直软着播。）
        if self.playback_scale_gpu
            && self.playback_scale < 1.0
            && self.params.basic.texture == 0.0
            && self.params.basic.clarity == 0.0
            && self.params.basic.dehaze == 0.0
        {
            self.playback_scale = 1.0;
            self.playback_scale_gpu = false;
            self.ui_dt_avg = 0.0;
            self.play_stream = None;
        }

        // 新流热身（点播放、跳转、换片段）时先用内存缓存把播放头位置画出来：
        // 否则屏幕上会停在跳转前的旧画面，体感就是「点了没反应」。
        // 这里不参与「只许前进」守卫，避免缓存帧把随后到达的流帧全拦掉。
        if self.play_wait_frame {
            self.ensure_video_frame(ctx, false);
        }

        // 换片段、往回跳、或往前跳超过 1.5s，就重开一条流。
        // 同一段连续素材里前向的小空隙（分割时删掉的几帧到半秒）不重开：
        // 流本来就一路解码到这段末尾，跨过空隙时按播放时间跳帧即可，
        // 重开一次要等 0.4–1.2s 出首帧，那才是「卡在某一帧」的来源。
        let now = std::time::Instant::now();
        let play_since = *self.play_started.get_or_insert(now);
        let (delta, wall) = match self.play_stream.as_ref() {
            Some(s) => (
                src_time - s.last_req,
                now.duration_since(s.last_tick).as_secs_f64(),
            ),
            None => (0.0, 0.0),
        };
        // 容差留 80ms（约 5 帧）：暂停后恢复时播放头会回到刚显示的那一帧，
        // 这点回退不值得重开 ffmpeg（一次要 0.4–1.2s 才出首帧）。
        // 前向只在「播放头走得比墙钟还快」时才当作跳转：
        // 拖窗口/界面掉帧时播放头是被墙钟推着走的，delta 和 wall 一起变大，
        // 这种卡顿不该触发 ffmpeg 冷启动（冷启动反而会卡得更久）。
        let jumped = delta < -0.08 || delta > wall.max(0.02) + 0.35;
        let restart = match &self.play_stream {
            None => true,
            Some(s) => {
                let same_run = s.clip == index
                    || (index > s.clip
                        && Self::contiguous_run_end(&self.project.clips, s.clip) >= index
                        && !s.ended);
                !same_run
                    || jumped
                    // 窗口大小变化不立刻重开：解码流冷启动要等首帧，
                    // 拖窗口时每变一点就重启会一直卡。尺寸差超过 25% 才值得换。
                    || want_w as usize * 4 > s.w * 5
                    || want_w as usize * 5 < s.w * 4
                    || (s.ended && src_time > s.next_ts + 2.0 * clip_speed / fps)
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
                if let Some(s) = self.play_stream.as_mut() {
                    s.last_tick = now;
                }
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
            stream.last_tick = now;
            // 收帧；缓冲按时间算，0.4s 足够吸收界面偶尔的卡顿（重绘慢、掉到 30fps、
            // 窗口被拖动），又不会让画面明显滞后于播放头。
            // 之前按 6 帧封顶，界面慢时每帧只取一帧，解码被 UI 帧率掐住，
            // 播放头按墙钟一路前进、画面却补不上来，就是「卡在某一帧、进度条还在走」。
            let max_ahead = ((fps * 0.4).ceil() as usize).max(6);
            while stream.ahead.len() < max_ahead {
                match stream.rx.try_recv() {
                    Ok(StreamMsg::Frame(bytes)) => {
                        let ts = stream.next_ts;
                        stream.next_ts += stream.step;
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
            // 上屏：把已经到点的帧一次取完，只显示最新的一帧。
            // 之前每个界面帧只前进一帧，界面帧率低于源帧率（比如 50Hz 界面对 60fps
            // 素材）时画面会持续落后，积到 0.2s 再整段跳过，看起来就是周期性一顿。
            // 直接丢掉中间帧、永远显示最接近播放头的一帧，运动才跟得上墙钟。
            if let Some(&(ts, _)) = stream.ahead.front() {
                if ts <= src_time + half {
                    let mut picked = None;
                    while let Some(&(t, _)) = stream.ahead.front() {
                        if t > src_time + half {
                            break;
                        }
                        if let Some(f) = stream.ahead.pop_front() {
                            picked = Some(f);
                        }
                    }
                    if picked.is_some() {
                        stream.current = picked;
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
            // 预卷阶段已经用缓存帧把播放头位置画出来了（见 update_play_stream 开头），
            // 这里不动画面，避免缓存帧把「只许前进」守卫推高。
            return;
        };
        // 时间节点蒙版按项目时间判断当前帧是否在区间内。
        let gtime = self.project.clip_start(index) + (ts - clip_in).max(0.0) / clip_speed;
        // 首帧到屏，预卷结束，播放头开始走。
        self.play_wait_frame = false;
        let bytes = Arc::new(bytes);
        let t0 = std::time::Instant::now();
        let presented = self.present_frame(
            ctx,
            bytes.as_slice(),
            w,
            h,
            Some(gtime),
            true,
            Some(index),
        );
        let elapsed = self.perf_last.elapsed().as_secs_f64();
        if self.perf_log {
            self.perf_frames += 1;
            self.perf_present_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        if self.perf_log && elapsed >= 1.0 && self.perf_frames > 0 {
            let fps = self.perf_frames as f64 / elapsed;
            let n = self.perf_frames as f64;
            let avg = self.perf_present_ms / n;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(std::env::temp_dir().join("ycolor_perf.log"))
            {
                use std::io::Write as _;
                let _ = writeln!(
                    f,
                    "fps={fps:.1} present={avg:.1}ms [decode={:.1} render={:.1} rgb={:.1} upload={:.1}] scale={:.2} size={w}x{h} ui_dt={:.1}ms fast={} gpu={}",
                    self.perf_decode_ms / n,
                    self.perf_render_ms / n,
                    self.perf_rgb_ms / n,
                    self.perf_upload_ms / n,
                    self.playback_scale,
                    self.ui_dt_avg * 1000.0,
                    self.fast_preview_ok(&self.params),
                    self.gpu_playback_ok(&self.params)
                );
            }
            self.perf_last = std::time::Instant::now();
            self.perf_frames = 0;
            self.perf_present_ms = 0.0;
            self.perf_decode_ms = 0.0;
            self.perf_render_ms = 0.0;
            self.perf_rgb_ms = 0.0;
            self.perf_upload_ms = 0.0;
        }
        if presented {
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

        // 播放流畅度自适应。
        //
        // 两类跟不上都归到这里：
        // - 解码落后（帧时间比播放头早 150ms 以上）：4K、长 GOP、弱 CPU 都可能这样；
        // - 界面掉帧（播放中平均帧时间超过 42ms）：集成显卡上纹理/清晰度/去朦胧
        //   每帧要跑二十多趟全帧 compute，GPU 吞吐不够时界面只能跑到十几 fps。
        //
        // 处理方式都是下调播放流的分辨率：GPU 计算量和缩放开销都跟像素数成正比，
        // 一档就能从十几 fps 回到 60fps。只影响播放流，缓存和暂停取帧仍是完整分辨率，
        // 暂停后还会再补一张同时间点的高清帧（见 `spawn_sharp_frame`）。
        let late = src_time - ts;
        let ui_dt = ctx.input(|i| i.stable_dt);
        // 起播前两秒的掉帧多是建纹理/编译着色器的热身，不能据此降级。
        let warmed_up = now.duration_since(play_since).as_secs_f64() > 2.0;
        // 用滑动平均判断「持续掉帧」：单帧尖峰（建纹理、音频启动）不该触发降级，
        // 但偶发的一两帧变快也不该把整段卡顿「洗掉」。
        self.ui_dt_avg = if self.ui_dt_avg <= 0.0 {
            ui_dt
        } else {
            self.ui_dt_avg * 0.85 + ui_dt * 0.15
        };
        let mut slow_for = 0.0;
        if let Some(s) = self.play_stream.as_mut() {
            if late > 0.15 {
                let start = *s.late_since.get_or_insert(now);
                slow_for = now.duration_since(start).as_secs_f64();
            } else if late < 0.05 {
                s.late_since = None;
            }
        }
        // 不到 48fps 就算明显不跟手（正常是 16–20ms）。
        // 60Hz 屏上超过一帧的预算会直接掉到 30fps（两帧间隔），所以阈值要卡在 21ms。
        let ui_slow = warmed_up && late <= 0.15 && self.ui_dt_avg > 0.021;
        // 重特效播放允许降到 1/3 分辨率；否则 720p 就是尽头，
        // 核显上每帧仍要 20ms 以上，界面永远卡在 30fps 以下。
        let scale_floor = if self.heavy_effects() { 0.33 } else { 0.5 };
        if (ui_slow || slow_for > 0.9) && self.playback_scale > scale_floor + 0.01 {
            if ui_slow {
                // GPU 撑不住：调色/空间效果的开销大致跟像素数成正比，
                // 按实测帧时间直接算出「刚好回到 60fps」的比例（像素数∝面积，
                // 所以比值开方），重特效允许一步降得更狠，减少反复重开流。
                let lo = if self.heavy_effects() { 0.35 } else { 0.5 };
                let ratio = ((1.0 / 70.0) / self.ui_dt_avg).sqrt().clamp(lo, 0.9);
                self.playback_scale = (self.playback_scale * ratio).max(scale_floor);
                self.playback_scale_gpu = true;
            } else {
                self.playback_scale = (self.playback_scale * 0.8).max(scale_floor);
            }
            // 换了新流重新量：不然旧的滑动平均会把新分辨率也判成卡。
            self.ui_dt_avg = 0.0;
            self.status = if ui_slow {
                "预览渲染吃力，已自动降低播放分辨率以保证流畅".to_string()
            } else {
                "解码跟不上，已自动降低预览分辨率以保证流畅".to_string()
            };
            self.start_play_stream(index, src_time);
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
        self.update_scopes_image(ctx, &img);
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
        project.params.version = ycolor_color::FORMAT_VERSION;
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
        // 旧版本分割出的左右两段可能还共用一个联动组，打开时先按时间拆开，
        // 否则删一段会连带删掉另一段。
        project.normalize_linked_groups();
        // 旧工程的单级片段调色迁移成节点链，预览/导出只保留一条渲染路径。
        project.migrate_grade_nodes();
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
        self.node_sel = 0;
        self.playhead = 0.0;
        self.playing = false;
        self.play_stream = None;
        self.pending_stream = None;
        self.last_frame_time = None;
        // 新工程重新给播放分辨率一次机会（上一个工程学到的降级不沿用）。
        self.playback_scale = 1.0;
        self.playback_scale_gpu = false;
        self.ui_dt_avg = 0.0;
        self.stop_audio();
        self.clear_video_preview();
        self.preview_layers.clear();
        self.preview_layers_key = None;
        self.preview_drag = None;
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
                        egui::RichText::new("Ycolor")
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
            .default_width(236.0)
            .width_range(180.0..=460.0)
            .resizable(true)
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
            .set_file_name("project.ycolor")
            .add_filter("Ycolor 工程", &["ycolor", "json"])
            .save_file()
        else {
            return;
        };
        let mut project = self.project.clone();
        project.params = self.params.clone();
        project.params.version = ycolor_color::FORMAT_VERSION;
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
            // 改名前的工程后缀是 .chroma，一并列出来，免得旧工程找不到。
            .add_filter("Ycolor 工程", &["ycolor", "chroma", "json"])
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

    /// 在播放头处新增一段文字（默认 3 秒），并切到「字幕」页继续编辑。
    ///
    /// 自动挑一个这段时间没被占用的字幕层：已有的层都占满才新开一层。
    fn add_text_at_playhead(&mut self) {
        let id = self.project.alloc_text_id();
        let mut item = ycolor_media::TextItem::default();
        item.id = id;
        item.start_s = self.playhead.max(0.0);
        item.end_s = item.start_s + 3.0;
        let span = (item.start_s, item.end_s);
        let track = (0..self.project.text_track_count())
            .find(|t| {
                !self.project.texts.iter().any(|x| {
                    x.track == *t
                        && x.start_s < span.1 - 1e-6
                        && x.end_s > span.0 + 1e-6
                })
            })
            .unwrap_or_else(|| self.project.text_track_count().saturating_sub(1));
        item.track = track;
        self.project.texts.push(item);
        self.text_sel = Some(id);
        self.page = ToolPage::Text;
        self.dirty = true;
        self.video_tex_key = None;
        self.status = format!(
            "已在第 {} 层添加文字，可在右侧「字幕」页改内容与位置",
            track + 1
        );
    }

    /// 导出设置窗口：封装 / 编码器 / 速度 / 质量 / 色度 / 音频。
    fn export_settings_window(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;
        use ycolor_media::{
            AudioMode, Codec, ColorRange, ColorSpace, Container, PixelFormat, RateMode, Speed,
        };

        if !self.export_open {
            return;
        }
        let mut open = true;
        let mut start = false;
        let mut cancel = false;

        egui::Window::new("导出设置")
            .collapsible(false)
            .resizable(false)
            .default_width(420.0)
            .max_height(680.0)
            .scroll(true)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 9.0);
                let cfg = &mut self.export_cfg;
                // 预估和实际导出用同一个帧率（慢放素材按有效帧率算）。
                cfg.fps = self.project.effective_fps();

                if cfg.codec.needs_mov() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("封装").size(12.0).color(theme::TEXT_MUTE));
                        ui.label(
                            egui::RichText::new(format!("MOV（{} 固定）", cfg.codec.label()))
                                .size(12.5),
                        );
                    });
                } else if let Some(c) = combo_row(
                    ui,
                    "exp-container",
                    "封装",
                    cfg.container,
                    &[
                        (Container::Mp4, "MP4".to_string()),
                        (Container::Mkv, "MKV".to_string()),
                        (Container::Mov, "MOV".to_string()),
                    ],
                    "",
                ) {
                    cfg.container = c;
                }
                let codecs = [
                    Codec::H264,
                    Codec::H265,
                    Codec::Av1,
                    Codec::ProRes,
                    Codec::ProRes4444,
                    Codec::DnxHr,
                ];
                let codec_items: Vec<(Codec, String)> = codecs
                    .iter()
                    .map(|c| (*c, c.label().to_string()))
                    .collect();
                let codec_hint = match cfg.codec {
                    Codec::H264 => "兼容性最好，任何播放器都能放；同画质体积比 H.265 大约 30–50%",
                    Codec::H265 => "同画质比 H.264 小 30–50%；Windows 需装「HEVC 视频扩展」才能预览",
                    Codec::Av1 => "开源免专利费，同画质比 H.265 再小 20–30%；编码较慢，老播放器可能不支持",
                    _ => "中间片：画质高、体积大，适合送后期继续调色",
                };
                if let Some(c) = combo_row(ui, "exp-codec", "编码", cfg.codec, &codec_items, codec_hint) {
                    cfg.codec = c;
                    // 换编码器后 CRF 档位区间可能不同（AV1 是 0–63），归一到新表的「高」。
                    let presets = ycolor_media::quality_presets(c);
                    if !presets.iter().any(|(_, v)| *v == cfg.crf) {
                        cfg.crf = presets[1].1;
                    }
                    if c.needs_mov() {
                        // ProRes / DNxHR 的标准封装是 MOV；无损、CRF 对它们没有意义。
                        cfg.container = Container::Mov;
                        cfg.lossless = false;
                        if c == Codec::ProRes4444 {
                            cfg.pixel_format = PixelFormat::Yuv444p10;
                        } else if c == Codec::ProRes {
                            cfg.pixel_format = PixelFormat::Yuv422p10;
                        } else if !cfg.pixel_format.supported_by(c) {
                            cfg.pixel_format = PixelFormat::Yuv422p10;
                        }
                    } else if !cfg.pixel_format.supported_by(c) {
                        cfg.pixel_format = PixelFormat::Yuv420p;
                    }
                }
                if !cfg.codec.needs_mov() {
                    let speeds = [Speed::Ultra, Speed::Fast, Speed::Medium, Speed::Slow];
                    let items: Vec<(Speed, String)> =
                        speeds.iter().map(|s| (*s, s.label().to_string())).collect();
                    if let Some(s) = combo_row(
                        ui,
                        "exp-speed",
                        "编码速度",
                        cfg.speed,
                        &items,
                        "越慢同画质体积越小（medium 比 veryfast 约小 25–35%）",
                    ) {
                        cfg.speed = s;
                    }
                }
                if !cfg.codec.needs_mov() && !cfg.lossless {
                    let modes = [RateMode::Crf, RateMode::Abr, RateMode::Vbr, RateMode::Cbr];
                    let items: Vec<(RateMode, String)> = modes
                        .iter()
                        .map(|m| (*m, m.label().to_string()))
                        .collect();
                    if let Some(m) =
                        combo_row(ui, "exp-rate", "码率控制", cfg.rate_mode, &items, cfg.rate_mode.hint())
                    {
                        cfg.rate_mode = m;
                    }
                    if cfg.rate_mode == RateMode::Crf {
                        let mut items: Vec<(u32, String)> = ycolor_media::quality_presets(cfg.codec)
                            .iter()
                            .map(|(n, c)| (*c, format!("{n}（CRF {c}）")))
                            .collect();
                        items.push((0, "自定义…".to_string()));
                        let known = items.iter().any(|(c, _)| *c == cfg.crf && *c != 0);
                        let sel = if known { cfg.crf } else { 0 };
                        if let Some(c) = combo_row(ui, "exp-crf", "画质", sel, &items, "") {
                            if c != 0 {
                                cfg.crf = c;
                            }
                        }
                        if !known {
                            ui.add(
                                egui::Slider::new(&mut cfg.crf, 0..=35)
                                    .text("CRF（越小越清晰、体积越大）"),
                            );
                        }
                    } else {
                        let presets = [4u32, 6, 8, 10, 12, 16, 20, 25, 30, 40, 60, 80];
                        let mut items: Vec<(u32, String)> = presets
                            .iter()
                            .map(|k| (*k, format!("{k} Mbps")))
                            .collect();
                        items.push((0, "自定义…".to_string()));
                        let known = presets.contains(&cfg.target_kbps);
                        let sel = if known { cfg.target_kbps } else { 0 };
                        if let Some(k) = combo_row(
                            ui,
                            "exp-target",
                            "目标码率",
                            sel,
                            &items,
                            "按目标码率编码：体积 ≈ 码率 × 时长；同码率下 VBR 画质最均匀",
                        ) {
                            if k != 0 {
                                cfg.target_kbps = k;
                            }
                        }
                        if !known {
                            ui.add(
                                egui::Slider::new(&mut cfg.target_kbps, 500..=120_000)
                                    .logarithmic(true)
                                    .text("目标码率（kbps）"),
                            );
                        }
                        ui.label(
                            egui::RichText::new(format!(
                                "约 {:.1} MB/分钟",
                                cfg.target_kbps as f64 * 60.0 / 8.0 / 1024.0
                            ))
                            .size(10.5)
                            .color(theme::TEXT_MUTE),
                        );
                    }
                }
                if !cfg.codec.needs_mov() {
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut cfg.lossless, "无损").on_hover_text(
                            "CRF 0 + 4:4:4，逐像素无损；文件会很大，部分播放器不支持 4:4:4",
                        );
                    });
                }
                if cfg.codec.needs_mov() || cfg.lossless {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("采样").size(12.0).color(theme::TEXT_MUTE));
                        let fixed = if cfg.lossless {
                            "4:4:4 8 位（无损固定）".to_string()
                        } else {
                            match cfg.codec {
                                Codec::ProRes4444 => "4:4:4 12 位（ProRes 4444 固定）".to_string(),
                                Codec::DnxHr => "4:2:2 10 位（DNxHR HQX 固定）".to_string(),
                                _ => "4:2:2 10 位（ProRes 422 HQ 固定）".to_string(),
                            }
                        };
                        ui.label(egui::RichText::new(fixed).size(12.5));
                    });
                } else {
                    let formats: Vec<PixelFormat> = [
                        PixelFormat::Yuv420p,
                        PixelFormat::Yuv420p10,
                        PixelFormat::Yuv422p10,
                        PixelFormat::Yuv444p10,
                        PixelFormat::Yuv422p12,
                    ]
                    .into_iter()
                    .filter(|p| p.supported_by(cfg.codec))
                    .collect();
                    let items: Vec<(PixelFormat, String)> = formats
                        .iter()
                        .map(|p| {
                            (
                                *p,
                                format!(
                                    "{}{}",
                                    p.label(),
                                    if *p == PixelFormat::Yuv420p { "（兼容）" } else { "" }
                                ),
                            )
                        })
                        .collect();
                    let hint = if cfg.codec == Codec::H264 {
                        "H.264 只能 4:2:0 8 位"
                    } else {
                        "位深越高渐变越不容易出色带；4:4:4 体积大且很多播放器不支持"
                    };
                    if let Some(p) =
                        combo_row(ui, "exp-pix", "采样", cfg.pixel_format, &items, hint)
                    {
                        cfg.pixel_format = p;
                    }
                }
                let thread_items: Vec<(usize, String)> = [
                    (0usize, "自动（全部核心）".to_string()),
                    (2, "2 线程".to_string()),
                    (4, "4 线程".to_string()),
                    (6, "6 线程".to_string()),
                    (8, "8 线程".to_string()),
                    (12, "12 线程".to_string()),
                    (16, "16 线程".to_string()),
                    (32, "32 线程".to_string()),
                ]
                .to_vec();
                let cur = if thread_items.iter().any(|(n, _)| *n == cfg.threads) {
                    cfg.threads
                } else {
                    0
                };
                if let Some(n) = combo_row(
                    ui,
                    "exp-threads",
                    "并行线程",
                    cur,
                    &thread_items,
                    "同时调色的帧数；越多越吃内存，自动 = 全部逻辑核心",
                ) {
                    cfg.threads = n;
                }
                ui.horizontal(|ui| {
                    let enabled = !cfg.lossless
                        && !cfg.codec.needs_mov()
                        && cfg.pixel_format == PixelFormat::Yuv420p
                        && cfg.color_space == ColorSpace::Rec709
                        && cfg.color_range == ColorRange::Limited;
                    ui.add_enabled(enabled, egui::Checkbox::new(&mut cfg.hardware, "硬件编码"))
                        .on_hover_text("优先用显卡编码（NVENC / QSV / AMF），速度更快、CPU 占用更低；探测不到会自动回退 CPU");
                    if !enabled && cfg.hardware {
                        ui.label(
                            egui::RichText::new("仅 4:2:0 8 位 + Rec.709 限制范围可用")
                                .size(11.0)
                                .color(theme::TEXT_MUTE),
                        );
                    }
                });
                let audio_items = [
                    (AudioMode::Aac(96), "AAC 96k（体积最小）".to_string()),
                    (AudioMode::Aac(128), "AAC 128k".to_string()),
                    (AudioMode::Aac(192), "AAC 192k（推荐）".to_string()),
                    (AudioMode::Aac(256), "AAC 256k".to_string()),
                    (AudioMode::Aac(320), "AAC 320k".to_string()),
                    (AudioMode::Lossless, "无损（ALAC / FLAC）".to_string()),
                    (AudioMode::Mute, "静音".to_string()),
                ];
                if let Some(a) = combo_row(
                    ui,
                    "exp-audio",
                    "音频",
                    cfg.audio,
                    &audio_items,
                    "AAC 192k 基本听不出差别；无损体积是 AAC 的 5–8 倍",
                ) {
                    cfg.audio = a;
                }
                if let Some(c) = combo_row(
                    ui,
                    "exp-color",
                    "色彩空间",
                    cfg.color_space,
                    &[
                        (ColorSpace::Rec709, "Rec.709 / sRGB（兼容）".to_string()),
                        (ColorSpace::DisplayP3, "Display P3".to_string()),
                        (ColorSpace::Rec2020, "Rec.2020（10 位母版）".to_string()),
                    ],
                    "P3 / Rec.2020 会先做真实色域转换再编码；普通播放器可能偏色",
                ) {
                    cfg.color_space = c;
                }
                if let Some(r) = combo_row(
                    ui,
                    "exp-range",
                    "亮度范围",
                    cfg.color_range,
                    &[
                        (ColorRange::Limited, "限制范围 16–235（视频标准）".to_string()),
                        (ColorRange::Full, "全范围 0–255".to_string()),
                    ],
                    "网络/播放器兼容性最好是限制范围；全范围部分播放器会显示错误",
                ) {
                    cfg.color_range = r;
                }

                let hint = match (cfg.container, cfg.audio) {
                    (Container::Mkv, AudioMode::Lossless) => "无损音频使用 FLAC。",
                    (Container::Mp4, AudioMode::Lossless) | (Container::Mov, AudioMode::Lossless) => {
                        "无损音频使用 ALAC；Windows 自带播放器可能无法播放 ALAC，建议选 AAC。"
                    }
                    _ => "",
                };
                if !hint.is_empty() {
                    ui.label(egui::RichText::new(hint).size(11.0).color(theme::TEXT_MUTE));
                }
                ui.label(
                    egui::RichText::new(format!(
                        "视频标记：{} · {}；P3 / Rec.2020 会先做色域转换再编码。",
                        cfg.color_space.label(),
                        cfg.color_range.label()
                    ))
                    .size(11.0)
                    .color(theme::TEXT_MUTE),
                );
                if cfg.codec.needs_mov() {
                    ui.label(
                        egui::RichText::new(
                            "中间片体积约为 H.264 的十倍以上，适合送后期；普通播放器可能需要第三方解码器",
                        )
                        .size(11.0)
                        .color(theme::TEXT_MUTE),
                    );
                }
                if cfg.codec == Codec::H265 {
                    ui.label(
                        egui::RichText::new(
                            "H.265 需要系统安装「HEVC 视频扩展」才能预览，Windows 自带播放器默认不支持",
                        )
                        .size(11.0)
                        .color(theme::TEXT_MUTE),
                    );
                }
                if cfg.lossless || (!cfg.codec.needs_mov() && cfg.pixel_format.chroma444()) {
                    ui.label(
                        egui::RichText::new(
                            "4:4:4 视频体积可达原片十几倍，且 Windows 自带播放器多数无法播放；需要兼容性请改用 4:2:0",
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
                let pix_label = if cfg.lossless {
                    "4:4:4 8 位"
                } else {
                    cfg.pixel_format.label()
                };
                ui.label(
                    egui::RichText::new(format!(
                        "输出 {w}×{h}　·　比例 {}　·　{} 帧/秒　·　{} · {} · {}",
                        self.params.geometry.aspect.label(),
                        self.project.effective_fps(),
                        cfg.codec.label(),
                        pix_label,
                        cfg.color_space.label()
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
        if !ycolor_media::available() {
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
        // ProRes / DNxHR 强制使用 MOV（QuickTime 生态的标准封装）；其余按用户选择。
        let prores = self.export_cfg.codec.needs_mov();
        let ext = if prores {
            "mov"
        } else {
            self.export_cfg.container.ext()
        };
        let filter_label = match ext {
            "mp4" => "MP4 视频",
            "mov" => "MOV 视频",
            _ => "MKV 视频",
        };
        let Some(out_path) = rfd::FileDialog::new()
            .set_file_name(format!("ycolor-export.{ext}"))
            .add_filter(filter_label, &[ext])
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
        if settings.codec.needs_mov() {
            settings.container = ycolor_media::Container::Mov;
        }
        // 输出尺寸跟随比例设置：交替换算成编码画布，解码端负责裁切与补边。
        let (out_w, out_h) = project
            .params
            .geometry
            .canvas_size(project.width as usize, project.height as usize);
        settings.width = (out_w as u32 & !1).max(16);
        settings.height = (out_h as u32 & !1).max(16);
        settings.crop = project.params.geometry.crop;
        // 导出帧率按时间轴的有效帧率走：慢放素材不会再把同一画面重复导出多遍。
        settings.fps = project.effective_fps();
        let lut = self.lut.clone();

        let (tx, rx) = channel();
        self.export_rx = Some(rx);
        self.export_progress = 0.0;
        self.export_text = "准备导出…".to_string();

        std::thread::spawn(move || {
            // 导出统一走 CPU 调色：4K 素材在 GPU 上每帧要分配上 GB 的中间纹理，
            // 多线程并发时会把集成显卡的共享显存打满，整台机器卡死在准备阶段。
            let params = project.params.clone();
            // 导出与预览同一条路径：各调色节点按顺序 → 工程级 → LUT。
            let grade = |img: &mut Image, t: f64, clip: Option<usize>| {
                let c = clip.and_then(|i| project.clips.get(i));
                let passes = c.map(|c| c.grade_passes(Some(t))).unwrap_or_default();
                if !passes.is_empty() {
                    for (g, gt) in passes {
                        ycolor_color::apply_at(img, &g, gt);
                    }
                    ycolor_color::apply_at(img, &params, Some(t));
                } else if let Some(c) = c.filter(|c| !c.local.is_empty()) {
                    // 旧行为：片段只有蒙版时，把蒙版换到工程参数里、时间换成片段内秒数。
                    let mut p = params.clone();
                    p.local = c.local.clone();
                    ycolor_color::apply_at(img, &p, Some((t - c.start_s).max(0.0)));
                } else {
                    ycolor_color::apply_at(img, &params, Some(t));
                }
                if let Some(lut) = lut.as_ref() {
                    ycolor_color::lut::apply(img, lut, params.lut.strength);
                }
            };
            let tx_progress = tx.clone();
            let mut progress = move |p: f32, text: String| {
                let _ = tx_progress.send(ExportMsg::Progress(p, text));
            };
            // 导出线程里任何 panic（显存不足、ffmpeg 解析异常等）都要变成
            // 界面上的失败提示；否则通道断开后界面会一直停在「准备导出…」。
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ycolor_media::export(&project, &out_path, &settings, &grade, &mut progress)
            }));
            let msg = match result {
                Ok(Ok(())) => ExportMsg::Done(out_path.display().to_string()),
                Ok(Err(e)) => ExportMsg::Failed(e),
                Err(_) => ExportMsg::Failed("导出线程异常退出（可能是内存不足）".to_string()),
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
        // 通道断开却没收到完成/失败消息：导出线程没了，别让界面停在「准备导出…」。
        if disconnected && !stop {
            self.export_text = "导出失败：后台线程意外退出".to_string();
            self.status = self.export_text.clone();
            stop = true;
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
                        egui::RichText::new("Ycolor")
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
            .default_width(322.0)
            .width_range(260.0..=560.0)
            .resizable(true)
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
                        // 剪辑 / 字幕页不打「重置」：那两个页没有调色参数。
                        if !matches!(self.page, ToolPage::Clip | ToolPage::Text)
                            && pill(ui, "重置", true).clicked()
                        {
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
            ToolPage::Clip => changed |= self.clip_page(ui),
            ToolPage::Text => changed |= self.text_page(ui),
            ToolPage::ClipGrade => changed |= self.clip_grade_page(ui),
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

    /// 剪辑页：选中片段的入出点、速度、音量、不透明度与淡入淡出，外加片段级操作。
    ///
    /// 这些控件原来挤在时间轴上方那一排，窗口一窄就换行；挪到这里后
    /// 时间轴上方只留轨道与时间相关的按钮。
    fn clip_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        use eframe::egui;

        let changed = false;
        let Some(index) = self.selected else {
            ui.label(
                egui::RichText::new("在时间轴上选中一个片段，这里会显示入出点、速度、音量与淡入淡出。")
                    .size(11.5)
                    .color(theme::TEXT_MUTE),
            );
            ui.add_space(12.0);
            ui.label(
                egui::RichText::new("片段操作")
                    .size(12.0)
                    .color(theme::TEXT_MUTE),
            );
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if pill(ui, "粘贴", false).clicked() {
                    self.paste_clip();
                }
                if pill(ui, "波纹删除", false).clicked() {
                    self.ripple_delete_selected();
                }
            });
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new("提示：在时间轴上双击片段可全选，Delete 删除，S 分割。")
                    .size(11.0)
                    .color(theme::TEXT_MUTE),
            );
            return changed;
        };
        let Some(clip) = self.project.clips.get(index) else {
            return changed;
        };

        // 片段名与轨道，给页面一个上下文。
        let name = clip.display_name();
        let track_label = if clip.is_audio() {
            format!("A{}", clip.track + 1)
        } else {
            format!("V{}", clip.track + 1)
        };
        ui.label(
            egui::RichText::new(format!("{track_label} · {name}"))
                .size(12.0)
                .color(theme::TEXT_DIM),
        );
        ui.add_space(6.0);

        let mut in_s = clip.in_s;
        let mut out_s = clip.out_s;
        let src_dur = clip.src_duration;
        let kind = clip.kind;
        let mut speed = clip.speed;
        let mut volume = clip.volume;
        let mut muted = clip.muted;
        let mut opacity = clip.opacity;
        let mut fade_in = clip.fade_in_s;
        let mut fade_out = clip.fade_out_s;
        let locked = self.project.clip_locked(index);
        let clip_track = clip.track;
        let clip_start = clip.start_s;

        // 片段长度上限：既不能超过素材本身，也不能撞上同轨后一个片段。
        let next_start = self
            .project
            .clips
            .iter()
            .enumerate()
            .filter(|(i, c)| {
                *i != index && c.track == clip_track && c.kind == kind && c.start_s > clip_start + 1e-6
            })
            .map(|(_, c)| c.start_s)
            .fold(f64::INFINITY, f64::min);
        let max_dur = src_dur.min(next_start - clip_start).max(0.05);

        ui.label(
            egui::RichText::new("时间范围")
                .size(12.0)
                .color(theme::TEXT_MUTE),
        );
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.label("入点");
            let in_resp = ui.add_enabled(
                !locked,
                egui::DragValue::new(&mut in_s)
                    .speed(0.01)
                    .range((out_s - max_dur).max(0.0)..=(out_s - 0.05).max(0.0))
                    .suffix(" s"),
            );
            ui.label("出点");
            let out_resp = ui.add_enabled(
                !locked,
                egui::DragValue::new(&mut out_s)
                    .speed(0.01)
                    .range((in_s + 0.05)..=(in_s + max_dur).min(src_dur))
                    .suffix(" s"),
            );
            if in_resp.changed() || out_resp.changed() {
                let clip = &mut self.project.clips[index];
                let fps = clip.fps.clamp(1.0, 240.0);
                // 入出点吸附到素材帧，避免裁剪出半帧区间。
                let out = ycolor_media::project::snap_to_frame(out_s, fps)
                    .clamp(clip.in_s + 0.05, src_dur);
                let inn = ycolor_media::project::snap_to_frame(in_s, fps)
                    .clamp((out - max_dur).max(0.0), (out - 0.05).max(0.0));
                clip.in_s = inn;
                clip.out_s = out;
                // 缓存已经覆盖新范围就直接复用，拖动入出点即时生效。
                let covered = self
                    .caches
                    .get(index)
                    .and_then(|c| c.as_ref())
                    .map(|c| {
                        let span = c.frames.len() as f64 / c.fps.max(1.0);
                        clip.in_s + 1e-3 >= c.base_in && clip.out_s <= c.base_in + span + 1e-3
                    })
                    .unwrap_or(false);
                if !covered && clip.is_video() {
                    if !self.pending_decode.iter().any(|(i, ..)| *i == index) {
                        self.pending_decode.push((index, clip.in_s, clip.out_s));
                    }
                    if let Some(slot) = self.caches.get_mut(index) {
                        *slot = None;
                    }
                }
                self.video_tex_key = None;
                self.playhead = self.playhead.min(self.project.total_duration());
                // 联动组里的分离音频按同样的入出点裁，声画对齐。
                self.sync_linked_timing(index);
            }
        });
        ui.label(
            egui::RichText::new(format!("可用长度 {:.2}s（素材 {:.2}s）", max_dur, src_dur))
                .size(11.0)
                .color(theme::TEXT_MUTE),
        );

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("速度")
                .size(12.0)
                .color(theme::TEXT_MUTE),
        );
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.add_enabled(
                !locked,
                egui::DragValue::new(&mut speed)
                    .speed(0.05)
                    .range(0.25..=4.0)
                    .suffix("×"),
            );
            for preset in [0.5_f64, 1.0, 2.0] {
                if !locked && pill(ui, &format!("{preset}×"), (speed - preset).abs() < 1e-6).clicked()
                {
                    speed = preset;
                }
            }
        });
        if (speed - self.project.clips[index].speed).abs() > 1e-6 {
            self.set_clip_speed(index, speed);
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("音频")
                .size(12.0)
                .color(theme::TEXT_MUTE),
        );
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.label("音量");
            // 上限 400%：相机内置麦克风录的片子常常只有 -20dB 出头，需要能抬上来。
            ui.add_enabled(
                !locked,
                egui::DragValue::new(&mut volume)
                    .speed(0.02)
                    .range(0.0..=4.0),
            );
            let mute_clicked = !locked
                && ui
                    .add_enabled(!locked, egui::SelectableLabel::new(muted, "静音"))
                    .clicked();
            if mute_clicked {
                muted = !muted;
            }
            if mute_clicked || (volume - self.project.clips[index].volume).abs() > 1e-4 {
                let c = &mut self.project.clips[index];
                c.volume = volume.clamp(0.0, 4.0);
                c.muted = muted;
                self.refresh_audio_preview();
            }
        });
        if ui
            .add_enabled(!locked, egui::Button::new("分离音频到 A 轨"))
            .on_hover_text("把选中视频片段的声音按声道拆到 A 轨（导入时已自动做过）")
            .clicked()
        {
            self.separate_selected_audio();
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("画面")
                .size(12.0)
                .color(theme::TEXT_MUTE),
        );
        ui.add_space(2.0);
        if kind == MediaKind::Video {
            ui.horizontal(|ui| {
                ui.label("不透明度");
                let mut percent = opacity * 100.0;
                let resp = ui.add_enabled(
                    !locked,
                    egui::DragValue::new(&mut percent)
                        .speed(1.0)
                        .range(0.0..=100.0)
                        .suffix("%"),
                );
                if resp.changed() {
                    opacity = (percent / 100.0).clamp(0.0, 1.0);
                    self.project.clips[index].opacity = opacity;
                    self.preview_layers_key = None;
                }
            });
        }
        let clip_dur = self.project.clips[index].duration();
        let max_fade = clip_dur.max(0.0);
        ui.horizontal(|ui| {
            ui.label("淡入");
            let in_fade_resp = ui.add_enabled(
                !locked,
                egui::DragValue::new(&mut fade_in)
                    .speed(0.02)
                    .range(0.0..=max_fade)
                    .suffix(" s"),
            );
            ui.label("淡出");
            let out_fade_resp = ui.add_enabled(
                !locked,
                egui::DragValue::new(&mut fade_out)
                    .speed(0.02)
                    .range(0.0..=max_fade)
                    .suffix(" s"),
            );
            if in_fade_resp.changed() || out_fade_resp.changed() {
                let fps = self.project.fps.clamp(1.0, 240.0);
                let mut fin = ycolor_media::project::snap_to_frame(fade_in, fps);
                let mut fout = ycolor_media::project::snap_to_frame(fade_out, fps);
                if fin + fout > clip_dur {
                    if in_fade_resp.changed() {
                        fin = (clip_dur - fout).max(0.0);
                    } else {
                        fout = (clip_dur - fin).max(0.0);
                    }
                }
                let c = &mut self.project.clips[index];
                c.fade_in_s = fin.clamp(0.0, clip_dur);
                c.fade_out_s = fout.clamp(0.0, clip_dur);
                self.refresh_audio_preview();
                self.preview_layers_key = None;
            }
        });
        if kind == MediaKind::Video {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("变换")
                    .size(12.0)
                    .color(theme::TEXT_MUTE),
            );
            ui.add_space(2.0);
            let mut scale = self.project.clips[index].scale;
            let mut stretch_x = self.project.clips[index].scale_x;
            let mut stretch_y = self.project.clips[index].scale_y;
            let mut tf_changed = false;
            let mut reset_all = false;
            ui.horizontal(|ui| {
                ui.label("缩放");
                tf_changed |= ui
                    .add_enabled(
                        !locked,
                        egui::DragValue::new(&mut scale)
                            .speed(0.01)
                            .range(0.1..=4.0),
                    )
                    .changed();
                ui.label("横向");
                tf_changed |= ui
                    .add_enabled(
                        !locked,
                        egui::DragValue::new(&mut stretch_x)
                            .speed(0.01)
                            .range(0.1..=4.0),
                    )
                    .changed();
                ui.label("纵向");
                tf_changed |= ui
                    .add_enabled(
                        !locked,
                        egui::DragValue::new(&mut stretch_y)
                            .speed(0.01)
                            .range(0.1..=4.0),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                if pill(ui, "复位变换", false).clicked() {
                    scale = 1.0;
                    stretch_x = 1.0;
                    stretch_y = 1.0;
                    reset_all = true;
                    tf_changed = true;
                }
                ui.label(
                    egui::RichText::new("缩放为等比基数，横向/纵向在当前基础上单独拉伸")
                        .size(10.5)
                        .color(theme::TEXT_MUTE),
                );
            });
            if tf_changed {
                let c = &mut self.project.clips[index];
                c.scale = scale.clamp(0.1, 4.0);
                c.scale_x = stretch_x.clamp(0.1, 4.0);
                c.scale_y = stretch_y.clamp(0.1, 4.0);
                if reset_all {
                    c.offset_x = 0.0;
                    c.offset_y = 0.0;
                }
                self.video_tex_key = None;
                self.preview_layers_key = None;
            }
            ui.label(
                egui::RichText::new("预览里拖动画面移动 · 滚轮或四角手柄缩放 · 双击复位")
                    .size(11.0)
                    .color(theme::TEXT_MUTE),
            );
        }
        if locked {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("轨道已锁定，先解锁再改片段")
                    .small()
                    .color(egui::Color32::from_rgb(214, 176, 96)),
            );
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new("片段操作")
                .size(12.0)
                .color(theme::TEXT_MUTE),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if pill(ui, "复制", false).on_hover_text("Ctrl+C").clicked() {
                self.copy_selected();
            }
            if pill(ui, "粘贴", false).on_hover_text("Ctrl+V").clicked() {
                self.paste_clip();
            }
            if pill(ui, "复制一份", false).on_hover_text("Ctrl+D").clicked() {
                self.duplicate_selected();
            }
            if pill(ui, "波纹删除", false)
                .on_hover_text("Shift+Delete：删除后同轨后续片段前移")
                .clicked()
            {
                self.ripple_delete_selected();
            }
            if pill(ui, "删除", false).clicked() {
                self.delete_selected();
            }
        });

        changed
    }

    /// 字幕页：文字条目列表 + 内容、时间、位置、字号、颜色、描边、对齐。
    ///
    /// 取代原来的「文字 / 字幕」浮窗：编辑区只有一处，不会两个入口改同一份数据。
    fn text_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        use eframe::egui;

        let mut changed = false;
        let total = self.project.total_duration().max(0.01);

        ui.horizontal(|ui| {
            if pill(ui, "＋ 新建文字", true)
                .on_hover_text("在播放头加一段 3 秒的文字")
                .clicked()
            {
                self.add_text_at_playhead();
            }
            ui.label(
                egui::RichText::new("按时间区间烧进导出画面")
                    .size(11.0)
                    .color(theme::TEXT_MUTE),
            );
        });
        ui.add_space(6.0);

        if self.project.texts.is_empty() {
            ui.label(
                egui::RichText::new("还没有字幕。点上面的「新建文字」，会出现在播放头位置。")
                    .size(11.5)
                    .color(theme::TEXT_MUTE),
            );
            return changed;
        }

        // 列表：一行一条，显示首行文字与时间。
        let ids: Vec<u64> = self.project.texts.iter().map(|t| t.id).collect();
        for id in ids {
            let on = self.text_sel == Some(id);
            let (label, span) = self
                .project
                .texts
                .iter()
                .find(|t| t.id == id)
                .map(|t| {
                    let head = if t.text.is_empty() {
                        "（空）".to_string()
                    } else {
                        t.text.lines().next().unwrap_or("").chars().take(12).collect()
                    };
                    // 前面标出字幕层号，多条同时间段的字幕才好区分。
                    (
                        format!("L{}  {head}", t.track + 1),
                        format!("{:.1}–{:.1}s", t.start_s, t.end_s),
                    )
                })
                .unwrap_or_default();
            ui.horizontal(|ui| {
                if ui
                    .selectable_label(on, egui::RichText::new(label).size(12.0))
                    .clicked()
                {
                    self.text_sel = Some(id);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(span)
                            .size(10.5)
                            .color(theme::TEXT_MUTE),
                    );
                });
            });
        }

        let Some(id) = self.text_sel else {
            return changed;
        };
        let Some(index) = self.project.texts.iter().position(|t| t.id == id) else {
            return changed;
        };
        let mut item = self.project.texts[index].clone();

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);
        let mut remove = false;
        ui.horizontal(|ui| {
            if pill(ui, "删除", true).clicked() {
                remove = true;
            } else if ui.checkbox(&mut item.enabled, "启用").changed() {
                changed = true;
            }
        });
        if remove {
            self.project.texts.remove(index);
            self.text_sel = None;
            self.dirty = true;
            self.video_tex_key = None;
            return changed;
        }
        ui.add_space(4.0);
        ui.label(egui::RichText::new("内容").size(12.0).color(theme::TEXT_MUTE));
        if ui
            .add(
                egui::TextEdit::multiline(&mut item.text)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            )
            .changed()
        {
            changed = true;
        }

        // 字体：标识存进工程，显示名给用户看。
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("字体").size(12.0).color(theme::TEXT_MUTE));
            let current = ycolor_media::project::TEXT_FONTS
                .iter()
                .find(|(key, ..)| *key == item.font.as_str())
                .map(|(_, name, _)| *name)
                .unwrap_or("默认");
            egui::ComboBox::from_id_salt("text-font")
                .selected_text(egui::RichText::new(current).size(12.5))
                .width(140.0)
                .show_ui(ui, |ui| {
                    for (key, name, _) in ycolor_media::project::TEXT_FONTS {
                        if ui.selectable_label(current == *name, *name).clicked() {
                            item.font = (*key).to_string();
                            changed = true;
                        }
                    }
                });
            ui.label(
                egui::RichText::new(format!("第 {} 层", item.track + 1))
                    .size(11.0)
                    .color(theme::TEXT_MUTE),
            );
        });

        // 字幕层：上下移动就是换图层顺序，层号大的盖在上面。
        ui.horizontal(|ui| {
            let max_track = ycolor_media::project::MAX_TEXT_TRACKS;
            ui.label(egui::RichText::new("图层").size(12.0).color(theme::TEXT_MUTE));
            if pill(ui, "↓ 下移", item.track > 0).clicked() && item.track > 0 {
                item.track -= 1;
                changed = true;
            }
            let can_up = item.track + 1 < max_track;
            if pill(ui, "↑ 上移", can_up).clicked() && can_up {
                item.track += 1;
                changed = true;
            }
            ui.label(
                egui::RichText::new(format!("{}/{max_track} 层 · 时间轴上直接上下拖也能换层", item.track + 1))
                    .size(10.5)
                    .color(theme::TEXT_MUTE),
            );
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if pill(ui, "入点=播放头", true).clicked() {
                item.start_s = self.playhead.clamp(0.0, total);
                if item.end_s <= item.start_s {
                    item.end_s = item.start_s + 3.0;
                }
                changed = true;
            }
            if pill(ui, "出点=播放头", true).clicked() {
                item.end_s = self
                    .playhead
                    .clamp(item.start_s + 0.1, total.max(item.start_s + 0.1));
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("入点").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .add(egui::DragValue::new(&mut item.start_s).speed(0.02).suffix(" s"))
                .changed();
            ui.label(egui::RichText::new("出点").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .add(egui::DragValue::new(&mut item.end_s).speed(0.02).suffix(" s"))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("位置").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .add(
                    egui::DragValue::new(&mut item.x)
                        .speed(0.005)
                        .range(0.0..=1.0)
                        .prefix("X "),
                )
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(&mut item.y)
                        .speed(0.005)
                        .range(0.0..=1.0)
                        .prefix("Y "),
                )
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("字号").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .add(
                    egui::Slider::new(&mut item.size, 0.02..=0.3)
                        .show_value(true)
                        .text("占画面短边"),
                )
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("对齐").size(12.0).color(theme::TEXT_MUTE));
            for (v, label) in [(0u8, "左"), (1, "中"), (2, "右")] {
                if ui.selectable_label(item.align == v, label).clicked() {
                    item.align = v;
                    changed = true;
                }
            }
            ui.label(egui::RichText::new("描边").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .add(egui::Slider::new(&mut item.outline, 0.0..=0.25).show_value(false))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("颜色").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .color_edit_button_srgba_unmultiplied(&mut item.color)
                .changed();
            ui.label(egui::RichText::new("描边色").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .color_edit_button_srgba_unmultiplied(&mut item.outline_color)
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("底色").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .add(egui::Slider::new(&mut item.background, 0.0..=1.0).show_value(false))
                .changed();
            ui.label(egui::RichText::new("颜色").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .color_edit_button_srgba_unmultiplied(&mut item.background_color)
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("底色宽").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .add(
                    egui::Slider::new(&mut item.bg_pad_x, 0.0..=1.5)
                        .show_value(true)
                        .text("×字号"),
                )
                .changed();
            ui.label(egui::RichText::new("底色高").size(12.0).color(theme::TEXT_MUTE));
            changed |= ui
                .add(
                    egui::Slider::new(&mut item.bg_pad_y, 0.0..=1.5)
                        .show_value(true)
                        .text("×字号"),
                )
                .changed();
        });

        if changed {
            self.project.texts[index] = item;
            self.dirty = true;
            self.video_tex_key = None;
        }
        changed
    }

    /// 调色节点页：管理选中视频片段的节点链，并编辑当前节点的参数。
    ///
    /// 节点按列表顺序串联渲染，全部节点之后再套工程级调色。
    fn clip_grade_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        use eframe::egui;

        const TABS: [&str; 5] = ["基本", "颜色", "效果", "细节", "蒙版"];

        #[derive(Clone, Copy)]
        enum NodeAction {
            Select(usize),
            Toggle(usize),
            Up(usize),
            Down(usize),
            Duplicate(usize),
            Delete(usize),
            Add,
        }

        let mut changed = false;
        let Some(index) = self.selected else {
            ui.label(
                egui::RichText::new("在时间轴上选中一个视频片段，这里管理它的调色节点链。")
                    .size(11.5)
                    .color(theme::TEXT_MUTE),
            );
            ui.add_space(10.0);
            ui.label(
                egui::RichText::new("工程级调色仍在「亮度 / 颜色 / 效果」等页面，节点链之后应用。")
                    .size(11.0)
                    .color(theme::TEXT_MUTE),
            );
            return changed;
        };
        let Some(clip) = self.project.clips.get(index) else {
            return changed;
        };
        if !clip.is_video() {
            ui.label(
                egui::RichText::new("音频片段没有画面调色，请选中视频片段。")
                    .size(11.5)
                    .color(theme::TEXT_MUTE),
            );
            return changed;
        }
        let name = clip.display_name();
        let track = clip.track;
        ui.label(
            egui::RichText::new(format!("V{} · {name}", track + 1))
                .size(12.0)
                .color(theme::TEXT_DIM),
        );
        ui.label(
            egui::RichText::new("节点按顺序串联，最后再套工程级调色")
                .size(10.5)
                .color(theme::TEXT_MUTE),
        );
        ui.add_space(8.0);

        // 节点列表先取快照，按钮回调只记录动作，避免边遍历边改列表。
        let rows: Vec<(String, bool)> = self.project.clips[index]
            .nodes
            .iter()
            .map(|n| (n.name.clone(), n.enabled))
            .collect();
        let mut action: Option<NodeAction> = None;

        for (i, (node_name, enabled)) in rows.iter().enumerate() {
            ui.horizontal(|ui| {
                let mut on = *enabled;
                if ui
                    .checkbox(&mut on, "")
                    .on_hover_text("停用后整个节点不参与渲染")
                    .changed()
                {
                    action = Some(NodeAction::Toggle(i));
                }
                let selected = self.node_sel == i;
                let label = format!("{}. {}", i + 1, truncate(node_name, 10));
                if ui.selectable_label(selected, label).clicked() {
                    action = Some(NodeAction::Select(i));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("删").on_hover_text("删除节点").clicked() {
                        action = Some(NodeAction::Delete(i));
                    }
                    if ui.small_button("副").on_hover_text("复制节点").clicked() {
                        action = Some(NodeAction::Duplicate(i));
                    }
                    if ui.small_button("↓").clicked() {
                        action = Some(NodeAction::Down(i));
                    }
                    if ui.small_button("↑").clicked() {
                        action = Some(NodeAction::Up(i));
                    }
                });
            });
        }

        ui.add_space(4.0);
        if pill(ui, "＋ 新建节点", false).clicked() {
            action = Some(NodeAction::Add);
        }

        // 执行列表动作。
        let count = self.project.clips[index].nodes.len();
        match action {
            Some(NodeAction::Select(i)) => self.node_sel = i,
            Some(NodeAction::Toggle(i)) => {
                if let Some(n) = self.project.clips[index].nodes.get_mut(i) {
                    n.enabled = !n.enabled;
                }
                changed = true;
            }
            Some(NodeAction::Up(i)) if i > 0 => {
                self.project.clips[index].nodes.swap(i, i - 1);
                self.node_sel = i - 1;
                changed = true;
            }
            Some(NodeAction::Down(i)) if i + 1 < count => {
                self.project.clips[index].nodes.swap(i, i + 1);
                self.node_sel = i + 1;
                changed = true;
            }
            Some(NodeAction::Duplicate(i)) => {
                let id = self.project.alloc_node_id();
                if let Some(mut node) = self.project.clips[index].nodes.get(i).cloned() {
                    node.id = id;
                    node.name = format!("{} 副本", node.name);
                    self.project.clips[index].nodes.insert(i + 1, node);
                    self.node_sel = i + 1;
                    changed = true;
                }
            }
            Some(NodeAction::Delete(i)) => {
                if i < count {
                    self.project.clips[index].nodes.remove(i);
                    self.node_sel = self.node_sel.min(count.saturating_sub(2));
                    changed = true;
                }
            }
            Some(NodeAction::Add) => {
                let id = self.project.alloc_node_id();
                let mut node = ycolor_media::project::GradeNode {
                    id,
                    name: format!("节点 {}", count + 1),
                    ..Default::default()
                };
                // 第一次加节点时，把旧版片段蒙版并进这个节点，避免蒙版丢失。
                if count == 0 {
                    let legacy = std::mem::take(&mut self.project.clips[index].local);
                    node.grade.local = legacy;
                }
                self.project.clips[index].nodes.push(node);
                self.node_sel = count;
                changed = true;
            }
            _ => {}
        }

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);
        let node_count = self.project.clips[index].nodes.len();
        if node_count == 0 {
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new("还没有节点。新建后调任意参数即生效；中性节点不额外渲染。")
                    .size(11.0)
                    .color(theme::TEXT_MUTE),
            );
        } else {
            self.node_sel = self.node_sel.min(node_count - 1);
            let sel = self.node_sel;
            ui.add_space(6.0);

            let mut node_name = self.project.clips[index].nodes[sel].name.clone();
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("名称")
                        .size(12.0)
                        .color(theme::TEXT_MUTE),
                );
                if ui
                    .add(egui::TextEdit::singleline(&mut node_name).desired_width(150.0))
                    .changed()
                {
                    self.project.clips[index].nodes[sel].name = node_name;
                    changed = true;
                }
            });
            ui.add_space(6.0);

            sub_tabs(ui, &TABS, &mut self.clip_grade_tab);
            ui.add_space(8.0);

            let tab = self.clip_grade_tab.min(TABS.len() - 1);
            if tab == 4 {
                changed |= self.node_mask_editor(ui, index);
            } else if let Some(node) = self.project.clips[index].nodes.get_mut(sel) {
                changed |= match tab {
                    0 => slider_list(ui, &mut node.grade, LIGHT_KEYS),
                    1 => slider_list(ui, &mut node.grade, COLOR_KEYS),
                    2 => slider_list(ui, &mut node.grade, EFFECT_KEYS[0]),
                    _ => slider_list(ui, &mut node.grade, DETAIL_KEYS),
                };
            }

            let active = self.project.clips[index].nodes[sel].is_active();
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new(if active {
                    "此节点会渲染；工程级调色在整条节点链之后应用"
                } else {
                    "此节点为中性或已停用，不产生额外渲染"
                })
                .size(10.5)
                .color(if active {
                    theme::TEXT_DIM
                } else {
                    theme::TEXT_MUTE
                }),
            );
        }
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            if pill(ui, "同步到所有视频片段", false)
                .on_hover_text("把当前片段的整条节点链复制给时间轴上的每个视频片段")
                .clicked()
            {
                let chain = self.project.clips[index].nodes.clone();
                for c in self.project.clips.iter_mut().filter(|c| c.is_video()) {
                    c.nodes = chain.clone();
                }
                self.status = "已把节点链同步到所有视频片段".to_string();
                self.dirty = true;
                self.video_tex_key = None;
                self.preview_layers_key = None;
            }
            if pill(ui, "清空节点链", false).clicked() {
                self.project.clips[index].nodes.clear();
                self.node_sel = 0;
                self.status = "已清空节点链".to_string();
                self.dirty = true;
                self.video_tex_key = None;
                self.preview_layers_key = None;
            }
        });

        if changed {
            self.dirty = true;
            self.video_tex_key = None;
            self.preview_layers_key = None;
        }

        changed
    }

    /// 把节点蒙版写回工程（按当前节点下标定位）。
    fn write_node_masks(&mut self, clip_index: usize, masks: Vec<LocalAdjustment>) {
        if let Some(clip) = self.project.clips.get_mut(clip_index) {
            if let Some(node) = clip.nodes.get_mut(self.node_sel) {
                node.grade.local = masks;
            }
        }
    }

    /// 节点蒙版页：给当前节点加局部蒙版，并支持从播放头开始跟踪。
    fn node_mask_editor(&mut self, ui: &mut eframe::egui::Ui, clip_index: usize) -> bool {
        use eframe::egui;

        let Some(clip) = self.project.clips.get(clip_index) else {
            return false;
        };
        let Some(node) = clip.nodes.get(self.node_sel) else {
            return false;
        };
        let node_id = node.id;
        let mut masks = node.grade.local.clone();
        let clip_start = clip.start_s;
        let total = clip.duration().max(0.01);
        let trackable = !clip.path.is_empty();
        let mut changed = false;

        ui.horizontal(|ui| {
            if pill(ui, "＋ 线性", true).clicked() {
                let mut adj = LocalAdjustment::default();
                adj.name = format!("蒙版 {}", masks.len() + 1);
                adj.mask = Mask::Linear {
                    x0: 0.5,
                    y0: 0.0,
                    x1: 0.5,
                    y1: 1.0,
                    invert: false,
                };
                masks.push(adj);
                self.node_mask_sel = masks.len() - 1;
                changed = true;
            }
            if pill(ui, "＋ 径向", true).clicked() {
                let mut adj = LocalAdjustment::default();
                adj.name = format!("蒙版 {}", masks.len() + 1);
                adj.mask = Mask::Radial {
                    cx: 0.5,
                    cy: 0.5,
                    rx: 0.3,
                    ry: 0.3,
                    angle_deg: 0.0,
                    feather: 0.5,
                    invert: false,
                };
                masks.push(adj);
                self.node_mask_sel = masks.len() - 1;
                changed = true;
            }
            let has = !masks.is_empty();
            if pill(ui, "删除", has).clicked() && has {
                let i = self.node_mask_sel.min(masks.len() - 1);
                masks.remove(i);
                self.node_mask_sel = i.min(masks.len().saturating_sub(1));
                changed = true;
            }
        });

        if masks.is_empty() {
            ui.add_space(8.0);
            ui.label(
                egui::RichText::new("节点蒙版只作用于当前节点；新建后调形状与局部调整即可。")
                    .size(11.0)
                    .color(theme::TEXT_MUTE),
            );
            if changed {
                self.write_node_masks(clip_index, masks);
            }
            return changed;
        }

        ui.add_space(6.0);
        for i in 0..masks.len() {
            let adj = &masks[i];
            let mut text = format!("{} · {}", adj.name, mask_kind_label(&adj.mask));
            if adj.track.as_ref().map_or(false, |t| !t.is_empty()) {
                text.push_str(" · 已跟踪");
            }
            if !adj.enabled {
                text.push_str("（已关）");
            }
            let on = self.node_mask_sel == i;
            if ui
                .selectable_label(on, egui::RichText::new(text).size(12.5))
                .clicked()
            {
                self.node_mask_sel = i;
            }
        }

        let index = self.node_mask_sel.min(masks.len() - 1);
        self.node_mask_sel = index;
        let mut adj = masks[index].clone();

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);
        changed |= ui.checkbox(&mut adj.enabled, "启用该蒙版").changed();

        // 时间节点（片段内秒数）
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new("时间节点（片段内秒数）")
                .size(12.5)
                .color(theme::TEXT),
        );
        let now_local = (self.playhead - clip_start).clamp(0.0, total);
        ui.horizontal(|ui| {
            if pill(ui, "入点=播放头", true).clicked() {
                adj.start = now_local;
                changed = true;
            }
            if pill(ui, "出点=播放头", true).clicked() {
                adj.set_range(adj.start, now_local);
                changed = true;
            }
            if pill(ui, "整段", true).clicked() {
                adj.start = 0.0;
                adj.end = 0.0;
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("入点")
                    .size(12.0)
                    .color(theme::TEXT_MUTE),
            );
            changed |= ui
                .add(
                    egui::DragValue::new(&mut adj.start)
                        .speed(0.02)
                        .range(0.0..=total)
                        .suffix(" s"),
                )
                .changed();
            ui.label(
                egui::RichText::new("出点")
                    .size(12.0)
                    .color(theme::TEXT_MUTE),
            );
            changed |= ui
                .add(
                    egui::DragValue::new(&mut adj.end)
                        .speed(0.02)
                        .range(0.0..=total)
                        .suffix(" s"),
                )
                .changed();
        });

        // 形状
        ui.add_space(8.0);
        let radial = matches!(adj.mask, Mask::Radial { .. });
        ui.horizontal(|ui| {
            if ui
                .selectable_label(!radial, egui::RichText::new("线性").size(12.5))
                .clicked()
                && radial
            {
                adj.mask = Mask::Linear {
                    x0: 0.5,
                    y0: 0.0,
                    x1: 0.5,
                    y1: 1.0,
                    invert: false,
                };
                changed = true;
            }
            if ui
                .selectable_label(radial, egui::RichText::new("径向").size(12.5))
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
                    egui::RichText::new("该蒙版形状来自外部，暂不支持在节点里编辑。")
                        .size(11.0)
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
        ui.label(
            egui::RichText::new("局部调整")
                .size(12.5)
                .color(theme::TEXT),
        );
        let c = &mut adj.correction;
        changed |= slider_row(ui, "曝光", &mut c.exposure, -5.0, 5.0, 0.05, None);
        changed |= slider_row(ui, "对比度", &mut c.contrast, -100.0, 100.0, 1.0, None);
        changed |= slider_row(ui, "高光", &mut c.highlights, -100.0, 100.0, 1.0, None);
        changed |= slider_row(ui, "阴影", &mut c.shadows, -100.0, 100.0, 1.0, None);
        changed |= slider_row(ui, "饱和度", &mut c.saturation, -100.0, 100.0, 1.0, None);
        changed |= slider_row(ui, "清晰度", &mut c.clarity, -100.0, 100.0, 1.0, None);

        // 跟踪
        ui.add_space(8.0);
        ui.label(egui::RichText::new("跟踪").size(12.5).color(theme::TEXT));
        let tracked = adj.track.as_ref().map_or(false, |t| !t.is_empty());
        let supported = trackable
            && matches!(
                adj.mask,
                Mask::Linear { .. } | Mask::Radial { .. } | Mask::Brush { .. }
            );
        if self.track_job.is_some() {
            ui.add(
                egui::ProgressBar::new(self.mask_track_progress)
                    .desired_width(ui.available_width())
                    .text("正在分析画面…"),
            );
            if pill(ui, "取消跟踪", true).clicked() {
                if let Some(job) = &self.track_job {
                    job.cancel.store(true, Ordering::Relaxed);
                }
                self.status = "正在取消跟踪…".to_string();
            }
        } else {
            ui.horizontal_wrapped(|ui| {
                if pill(ui, "从播放头跟踪", supported)
                    .on_hover_text("以蒙版中心为起点跟踪到片段结尾，结果会按帧平移蒙版")
                    .clicked()
                {
                    // 先把当前编辑写回，再启动跟踪。
                    let mut latest = masks.clone();
                    latest[index] = adj.clone();
                    if let Some(node) = self.project.clips[clip_index]
                        .nodes
                        .iter_mut()
                        .find(|n| n.id == node_id)
                    {
                        node.grade.local = latest;
                    }
                    self.start_mask_track(clip_index, node_id, index);
                }
                if tracked {
                    if pill(ui, "清除跟踪", true).clicked() {
                        adj.track = None;
                        changed = true;
                    }
                    let n = adj.track.as_ref().map(|t| t.points.len()).unwrap_or(0);
                    ui.label(
                        egui::RichText::new(format!("已跟踪 {n} 个采样点"))
                            .size(11.0)
                            .color(theme::TEXT_MUTE),
                    );
                }
            });
            if !supported {
                ui.label(
                    egui::RichText::new("栅格蒙版或没有素材路径的片段暂不支持跟踪。")
                        .size(11.0)
                        .color(theme::TEXT_MUTE),
                );
            } else {
                ui.label(
                    egui::RichText::new("跟踪从播放头开始，按帧记录蒙版位移；插值为逐帧平滑。")
                        .size(11.0)
                        .color(theme::TEXT_MUTE),
                );
            }
        }

        if changed {
            masks[index] = adj;
            self.write_node_masks(clip_index, masks);
        }
        changed
    }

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
        changed |= text_combo_row(
            ui,
            "输入空间",
            "ocio-input",
            &mut self.params.color.input,
            &cat.inputs,
        );
        changed |= text_combo_row(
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
        changed |= text_combo_row(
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
        let hue = ycolor_ui::get_value(&self.params, &hue_key);
        let sat = ycolor_ui::get_value(&self.params, &sat_key);

        let side = ui.available_width().min(286.0);
        if let Some((h, s)) = color_wheel(ui, hue, sat, side) {
            ycolor_ui::set_value(&mut self.params, &hue_key, h);
            ycolor_ui::set_value(&mut self.params, &sat_key, s);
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
    ///
    /// 蒙版挂在片段上：选中视频片段时编辑该片段自己的蒙版（时间按片段内秒数，
    /// 片段一挪蒙版跟着走）；没选中片段时编辑工程级蒙版，旧工程行为不变。
    fn mask_page(&mut self, ui: &mut eframe::egui::Ui) -> bool {
        use eframe::egui;

        let clip_sel = self.selected.filter(|&i| {
            self.project
                .clips
                .get(i)
                .map(|c| c.is_video())
                .unwrap_or(false)
        });
        let mut masks = match clip_sel {
            Some(i) => self.project.clips[i].local.clone(),
            None => self.params.local.clone(),
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            if pill(ui, "＋ 新建蒙版", true).clicked() {
                let n = masks.len() + 1;
                let mut adj = LocalAdjustment::default();
                adj.name = format!("蒙版 {n}");
                masks.push(adj);
                self.mask_sel = masks.len() - 1;
                changed = true;
            }
            let has = !masks.is_empty();
            if pill(ui, "删除", has).clicked() && has {
                let i = self.mask_sel.min(masks.len() - 1);
                masks.remove(i);
                self.mask_sel = i.min(masks.len().saturating_sub(1));
                changed = true;
            }
        });

        if masks.is_empty() {
            ui.add_space(10.0);
            let hint = if clip_sel.is_some() {
                "还没有蒙版。新建后只作用在这条片段上，片段移动或裁剪时蒙版会跟着走。"
            } else {
                "还没有蒙版。选中一条视频片段再新建，蒙版就会跟着这条片段；没选中时为整个工程生效。"
            };
            ui.label(egui::RichText::new(hint).size(12.5).color(theme::TEXT_MUTE));
            return changed;
        }

        // 时间节点：片段蒙版用片段内秒数，工程级蒙版用时间轴秒数。
        let (total, now_t) = match clip_sel {
            Some(i) => {
                let c = &self.project.clips[i];
                let d = c.duration().max(0.01);
                (d, (self.playhead - c.start_s).clamp(0.0, d))
            }
            None => {
                let total = if self.has_video() {
                    self.project.total_duration().max(0.01)
                } else {
                    0.0
                };
                (total, self.playhead.clamp(0.0, total))
            }
        };

        ui.add_space(6.0);
        for i in 0..masks.len() {
            let adj = &masks[i];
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

        let index = self.mask_sel.min(masks.len() - 1);
        let mut adj = masks[index].clone();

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
                adj.start = now_t;
                changed = true;
            }
            if pill(ui, "出点=播放头", video).clicked() {
                adj.set_range(adj.start, now_t);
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
            masks[index] = adj;
            match clip_sel {
                Some(i) => self.project.clips[i].local = masks,
                None => self.params.local = masks,
            }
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
        match ycolor_color::lut::Lut::parse(&text) {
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
        self.params.lut = ycolor_color::LutSettings::default();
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
            .and_then(|text| ycolor_color::lut::Lut::parse(&text).ok());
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
                            if preset.lr { "LR" } else { "Ycolor" }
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
            egui::RichText::new("Ycolor 预设（.json）")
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
            .add_filter("Ycolor 预设", &["json"])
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
            match ycolor_color::preset::from_xmp(&text) {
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
        let kind = if is_xmp { "Lightroom" } else { "Ycolor" };
        self.status = format!("已载入{kind}预设 {}", path.display());
        true
    }

    /// 重新扫描预设素材库。
    fn refresh_presets(&mut self) {
        self.presets = store::list_presets();
    }

    /// 保存内部 JSON 预设（包含蒙版 / 裁切 / LUT 等 Ycolor 扩展）。
    fn save_preset(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("Ycolor 预设.json")
            .add_filter("Ycolor 预设", &["json"])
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
            .set_file_name("Ycolor.xmp")
            .add_filter("Lightroom 预设", &["xmp"])
            .save_file()
        else {
            return;
        };
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "Ycolor".to_string());
        let text = ycolor_color::preset::to_xmp(&self.params, &name);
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
        // 先问设备要采样率：rodio 0.17 不做重采样，源采样率与设备不一致会变调、
        // 声画对不上。宁可让 FFmpeg 按设备采样率解码。
        self.audio_rate = default_output_rate();
        self.audio_device = default_output_name();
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

    /// 音量/静音/变速改动后重新对齐预览音频（下一帧会自动重启）。
    fn refresh_audio_preview(&mut self) {
        self.stop_audio();
        for (_, sink) in self.audio_extra.drain(..) {
            sink.stop();
        }
        self.pending_extra.clear();
        self.audio_pos = -1.0e9;
        self.extra_audio_pos = -1.0e9;
    }

    /// 修改片段速度，并把同轨后续片段整体平移，避免出现空洞或重叠。
    /// 删除最后一条空轨；优先视频轨，其次音频轨。
    fn remove_empty_track(&mut self) {
        for kind in [TrackKind::Video, TrackKind::Audio] {
            if let Ok(index) = self.project.remove_last_empty_track(kind) {
                self.status = format!("已删除空轨道 #{}", index + 1);
                self.dirty = true;
                self.video_tex_key = None;
                return;
            }
        }
        self.status = "没有可删除的空轨道".to_string();
    }

    fn set_clip_speed(&mut self, index: usize, speed: f64) {
        let speed = speed.clamp(0.25, 4.0);
        let Some(clip) = self.project.clips.get(index) else {
            return;
        };
        if self.project.clip_locked(index) {
            self.status = "轨道已锁定，先解锁再变速".to_string();
            return;
        }
        if (clip.speed - speed).abs() < 1e-6 {
            return;
        }
        let (old_end, kind, track) = (clip.end_s(), clip.kind, clip.track);
        let fps = self.project.fps.clamp(1.0, 240.0);
        let old_end_q = ycolor_media::project::snap_to_frame(old_end, fps);
        self.project.clips[index].speed = speed;
        let new_end_q =
            ycolor_media::project::snap_to_frame(self.project.clips[index].end_s(), fps);
        let delta = new_end_q - old_end_q;
        if delta.abs() > 1e-9 {
            for (i, c) in self.project.clips.iter_mut().enumerate() {
                if i != index && c.kind == kind && c.track == track && c.start_s >= old_end - 1e-6 {
                    c.start_s =
                        ycolor_media::project::snap_to_frame((c.start_s + delta).max(0.0), fps);
                }
            }
        }
        self.playhead = self
            .playhead
            .min(self.project.total_duration())
            .max(0.0);
        self.play_stream = None;
        self.pending_stream = None;
        self.sharp_frame = None;
        self.video_tex_key = None;
        self.playback_scale = 1.0;
        self.playback_scale_gpu = false;
        // 联动组里的分离音频跟着变速，声画不会分叉。
        self.sync_linked_timing(index);
        self.refresh_audio_preview();
        self.status = format!("速度已调整为 {speed}×");
    }

    /// 从片段 `idx` 的 `local` 秒处开始播音频。
    fn start_audio(&mut self, idx: usize, local: f64) {
        self.stop_audio();
        let Some(clip) = self.project.clips.get(idx).cloned() else {
            return;
        };
        if !clip.has_audio || clip.muted || clip.volume <= 0.001 || self.audio_volume <= 0.0 {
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
        let speed = clip.speed.clamp(0.05, 8.0);
        // 片段内时间 → 素材时间；输出时长按速度折算。
        let from = clip.source_time(local);
        let dur = (run_out - from) / speed;
        if dur <= 0.03 {
            return;
        }
        // 起进程放到后台线程：界面线程只记下「正在起」，下一帧再看有没有就绪。
        let path = PathBuf::from(&clip.path);
        let volume = clip.volume;
        let fade = fade_spec_for(&clip, local);
        let (tx, rx) = channel();
        let rate = self.audio_rate;
        std::thread::spawn(move || {
            let _ = tx.send(FfmpegAudio::open(
                &path, from, dur, speed, volume, fade, None, rate,
            ));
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

    fn stop_extra_audio(&mut self) {
        for (_, sink) in self.audio_extra.drain(..) {
            sink.stop();
        }
        self.pending_extra.clear();
        self.extra_audio_pos = self.playhead;
    }

    /// 起一段独立音频轨：从片段内 `local` 秒开始，按片段变速/音量解码。
    fn start_extra_audio(&mut self, idx: usize, local: f64) {
        let Some(clip) = self.project.clips.get(idx).cloned() else {
            return;
        };
        if clip.muted || clip.volume <= 0.001 || self.audio_volume <= 0.0 {
            return;
        }
        let speed = clip.speed.clamp(0.05, 8.0);
        let from = clip.source_time(local);
        let dur = (clip.source_span() - (from - clip.in_s)).max(0.0) / speed;
        if dur <= 0.03 {
            return;
        }
        let path = PathBuf::from(&clip.path);
        let volume = clip.volume;
        let fade = fade_spec_for(&clip, local);
        let chan = clip.channel;
        let (tx, rx) = channel();
        let rate = self.audio_rate;
        std::thread::spawn(move || {
            let _ = tx.send(FfmpegAudio::open(
                &path, from, dur, speed, volume, fade, chan, rate,
            ));
        });
        self.pending_extra.push((idx, rx));
    }

    /// 每帧对齐独立音频轨：播放时让所有覆盖播放头的音频片段同时发声。
    fn sync_extra_audio(&mut self) {
        // 后台解码好了就接上播放器。
        let mut ready = Vec::new();
        for i in (0..self.pending_extra.len()).rev() {
            match self.pending_extra[i].1.try_recv() {
                Ok(Ok(audio)) => {
                    let idx = self.pending_extra[i].0;
                    self.pending_extra.remove(i);
                    ready.push((idx, audio));
                }
                Ok(Err(e)) => {
                    self.pending_extra.remove(i);
                    self.status = format!("音频解码失败：{e}");
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.pending_extra.remove(i);
                }
            }
        }
        for (idx, audio) in ready {
            if !self.playing {
                continue;
            }
            let Some(device) = self.audio_handle.as_ref() else {
                break;
            };
            match rodio::Sink::try_new(device) {
                Ok(sink) => {
                    sink.set_volume(self.audio_volume);
                    sink.append(audio);
                    sink.play();
                    self.audio_extra.push((idx, sink));
                }
                Err(e) => {
                    self.status = format!("音频输出失败：{e}");
                    break;
                }
            }
        }
        for (_, sink) in &self.audio_extra {
            sink.set_volume(self.audio_volume);
        }

        let active = self.playing && !self.scrubbing && !self.play_wait_frame;
        // 独立音频轨的播放不经过 `start_audio`，这里补一次设备初始化：
        // 否则启动预热失败后 handle 一直是 None，解码好的音频会被静默丢掉。
        if active && self.audio_handle.is_none() && !self.ensure_audio() {
            return;
        }
        let target: Vec<(usize, f64)> = if active && self.audio_volume > 0.001 {
            self.project
                .audio_clips_at(self.playhead)
                .into_iter()
                // 只保留真正会起流的片段：
                // - 音量 0 / 接近结尾的片段不会启动解码器，
                //   留着它们会让 desired 与 current 一直不相等，于是每帧都重启所有音频；
                // - 预览音量为 0 时同理，整条链路直接静音。
                .filter(|(i, local)| {
                    let Some(c) = self.project.clips.get(*i) else {
                        return false;
                    };
                    if c.volume <= 0.001 {
                        return false;
                    }
                    let speed = c.speed.clamp(0.05, 8.0);
                    let played = (c.source_time(*local) - c.in_s).max(0.0);
                    (c.source_span() - played).max(0.0) / speed > 0.03
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut desired: Vec<usize> = target.iter().map(|(i, _)| *i).collect();
        let mut current: Vec<usize> = self
            .audio_extra
            .iter()
            .map(|(i, _)| *i)
            .chain(self.pending_extra.iter().map(|(i, _)| *i))
            .collect();
        desired.sort_unstable();
        desired.dedup();
        current.sort_unstable();
        current.dedup();
        // 这里必须每帧推进：只靠 `stop_extra_audio` 更新的话，
        // 正常播放时它就停在启动位置，播过 0.4 秒后会被误判成用户跳转，
        // 于是每 0.4 秒停掉重开一次音频流（每次都重新起 ffmpeg），
        // 听感就是断断续续、基本没声音。
        let jumped = (self.playhead - self.extra_audio_pos).abs() > 0.4;
        self.extra_audio_pos = self.playhead;
        if desired == current && !jumped {
            return;
        }
        self.stop_extra_audio();
        for (idx, local) in target {
            self.start_extra_audio(idx, local);
        }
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
        self.project.texts = s.texts;
        self.project.width = s.width;
        self.project.height = s.height;
        self.project.fps = s.fps;
        self.adopt_params(s.params);
        self.playing = false;
        self.play_stream = None;
        self.pending_stream = None;
        self.last_frame_time = None;
        // 保留上一帧纹理：撤销后缓存可能还在重建，直接清掉会看到明显的一下黑屏。
        // 下一帧会用恢复后的工程重新取帧（缓存缺失时旧画面先顶着）。
        self.video_tex_key = None;
        self.held_frame = None;
        self.sharp_frame = None;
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
            // 剪辑 / 字幕页编辑的是片段与文字，不是调色参数，没有可重置的项。
            ToolPage::Clip | ToolPage::Text => return,
            // 片段调色页重置的是「当前节点」的参数，不走工程参数。
            ToolPage::ClipGrade => {
                let Some(index) = self.selected else {
                    self.status = "先选中一个视频片段".to_string();
                    return;
                };
                if self
                    .project
                    .clips
                    .get(index)
                    .map(|c| c.is_video())
                    .unwrap_or(false)
                {
                    let sel = self.node_sel;
                    if let Some(node) = self.project.clips[index].nodes.get_mut(sel) {
                        node.grade = GradeParams::default();
                        self.status = "已重置当前节点".to_string();
                    } else {
                        // 没有节点时兼容旧版单级调色。
                        self.project.clips[index].grade = GradeParams::default();
                        self.status = "已重置片段调色".to_string();
                    }
                    self.dirty = true;
                    self.video_tex_key = None;
                    self.preview_layers_key = None;
                }
                return;
            }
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
            self.params.lut = ycolor_color::LutSettings::default();
            self.lut = None;
        }
        if self.page == ToolPage::Mask {
            self.params.local.clear();
            self.mask_sel = 0;
        }
        for key in &keys {
            let v = ycolor_ui::get_value(&defaults, key);
            ycolor_ui::set_value(&mut self.params, key, v);
        }
        self.dirty = true;
        self.video_tex_key = None;
        self.status = "已重置当前页面".to_string();
    }

    /// 目标轨道上的时间区间是否空闲（拖动换轨用）。
    fn track_span_free(&self, index: usize, track: usize, start: f64, dur: f64) -> bool {
        let kind = self.project.clips[index].kind;
        !self.project.clips.iter().enumerate().any(|(i, c)| {
            i != index
                && c.kind == kind
                && c.track == track
                && start < c.end_s() - 1e-4
                && start + dur > c.start_s + 1e-4
        })
    }

    /// 同轨内把片段推离已有片段，保证不重叠。
    fn clamp_start_on_track(&self, index: usize, track: usize, start: f64, dur: f64) -> f64 {
        let kind = self.project.clips[index].kind;
        let mut start = start.max(0.0);
        for _ in 0..self.project.clips.len().max(1) {
            let mut moved = false;
            for (i, c) in self.project.clips.iter().enumerate() {
                if i == index || c.track != track || c.kind != kind {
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
        if self.project.clip_locked(index) {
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

        // 纵向换轨：底部是 A1/A2 音频轨，上面是 V1..V4 视频轨。
        let row = (((rect.bottom() - pointer.y) / TRACK_ROW_H).floor() as isize)
            .clamp(0, rows as isize - 1) as usize;
        let audio_rows = self.project.audio_track_count().min(rows);
        let kind = self.project.clips[index].kind;
        let target = match kind {
            MediaKind::Audio if row < audio_rows => Some(row),
            MediaKind::Video if row >= audio_rows => Some(row - audio_rows),
            _ => None,
        };
        let mut track = self.project.clips[index].track;
        if let Some(t) = target {
            // 拖到视频区顶部空行：自动补一条新轨再落位。
            if kind == MediaKind::Video && t >= self.project.video_track_count() {
                if self.project.add_track(TrackKind::Video).is_some() {
                    self.dirty = true;
                }
            }
            let track_count = match kind {
                MediaKind::Audio => self.project.audio_track_count(),
                MediaKind::Video => self.project.video_track_count(),
            };
            if t != track && t < track_count && self.track_span_free(index, t, start, dur) {
                track = t;
            }
        }
        // 拖动落点吸附到项目帧，避免片段起点出现半帧；吸附后再避让一次，防止压到相邻片段。
        let start = ycolor_media::project::snap_to_frame(start, self.project.fps);
        let start = self.clamp_start_on_track(index, track, start, dur);

        let old_start = self.project.clips[index].start_s;
        let group = self.project.clips[index].linked_group;
        {
            let clip = &mut self.project.clips[index];
            clip.start_s = start;
            clip.track = track;
        }
        // 联动组（视频 + 分离出来的声道音频）一起平移，保持同步。
        let delta = start - old_start;
        if let Some(g) = group {
            if delta.abs() > 1e-9 {
                for (i, c) in self.project.clips.iter_mut().enumerate() {
                    if i != index && c.linked_group == Some(g) {
                        c.start_s = (c.start_s + delta).max(0.0);
                    }
                }
            }
        }
    }

    /// 把片段的入出点/速度/淡化同步给联动组里的其它片段（视频与分离音频对齐）。
    fn sync_linked_timing(&mut self, index: usize) {
        let Some(src) = self.project.clips.get(index).cloned() else {
            return;
        };
        let Some(g) = src.linked_group else {
            return;
        };
        for (i, c) in self.project.clips.iter_mut().enumerate() {
            if i == index || c.linked_group != Some(g) {
                continue;
            }
            c.in_s = src.in_s;
            c.out_s = src.out_s;
            c.speed = src.speed;
            c.fade_in_s = src.fade_in_s;
            c.fade_out_s = src.fade_out_s;
        }
        self.stop_audio();
    }

    /// 视频片段用到的轨道数（从 V1 往上连续占用）。
    fn used_video_rows(&self) -> usize {
        self.project
            .clips
            .iter()
            .filter(|c| c.kind == MediaKind::Video)
            .map(|c| c.track + 1)
            .max()
            .unwrap_or(0)
    }

    /// 正在拖的是不是视频片段。
    fn dragging_video(&self) -> bool {
        self.timeline_drag
            .as_ref()
            .and_then(|d| self.project.clips.get(d.index))
            .map(|c| c.kind == MediaKind::Video)
            .unwrap_or(false)
    }

    /// 时间轴当前显示的行数。
    ///
    /// 默认只摆出「用到的视频轨 + 一条空轨」，其余空轨先藏起来不占地方；
    /// 拖动视频片段时，**把指针托到已显示轨道上方** 才展开全部空轨。
    /// 拖动期间行数固定在开始拖动时的值，避免片段每换一行时间轴就变一次高度。
    fn timeline_rows_shown(&self) -> usize {
        let audio = self.project.audio_track_count();
        let all_video = self.project.video_rows();
        let compact = if self.drag_base_rows > 0 {
            self.drag_base_rows.min(all_video)
        } else {
            // 至少留一条空轨：把片段往上挪一格时仍有落点。
            (self.used_video_rows() + 1).clamp(1, all_video)
        };
        let video = if self.show_empty_tracks || self.drag_expand {
            all_video
        } else {
            compact
        };
        audio + video
    }

    fn timeline_panel(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;

        let total = self.project.total_duration().max(0.001);

        // 兜底：拖动状态只应该在按住鼠标时存在。万一抬起事件丢了
        // （切窗口、触控板手势被打断），这里放开，避免片段一直黏在手上。
        if self.timeline_drag.is_some() && !ctx.input(|i| i.pointer.any_down()) {
            self.timeline_drag = None;
        }

        // 拖动视频片段期间固定行数；宁可多一条也不让它边拖边跳。
        if !self.dragging_video() {
            self.drag_expand = false;
            self.drag_base_rows = 0;
        } else {
            if self.drag_base_rows == 0 {
                self.drag_base_rows = (self.used_video_rows() + 1)
                    .clamp(1, self.project.video_rows());
            }
            // 只有指针托到这几行上方，才把空轨露出来。
            if !self.drag_expand && self.timeline_bottom > 0.0 {
                if let Some(p) = ctx.input(|i| i.pointer.interact_pos()) {
                    let row = (self.timeline_bottom - p.y) / TRACK_ROW_H;
                    if row >= (self.project.audio_track_count() + self.drag_base_rows) as f32 {
                        self.drag_expand = true;
                    }
                }
            }
        }

        let rows = self.timeline_rows_shown();
        // 行数一变就换面板 id：高度回到默认值，不会留下上一次的空白。
        if rows != self.timeline_prev_rows {
            self.timeline_prev_rows = rows;
            self.timeline_panel_gen = self.timeline_panel_gen.wrapping_add(1);
        }
        let frame = egui::Frame::none()
            .fill(theme::RAIL)
            .stroke(egui::Stroke::new(1.0_f32, theme::LINE))
            .inner_margin(egui::Margin {
                left: 12.0,
                right: 12.0,
                top: 6.0,
                bottom: 10.0,
            });
        // 默认高度刚好放下当前轨道；用户自己拖过就按用户的高度，
        // 但不会小于内容高度（避免裁掉轨道）。
        // 48 只给精简后的工具栏留一行（不再塞片段参数，正常窗口宽度不会换行）。
        // 字幕行有字幕时才出现，避免空工程白占一条。
        let text_row = if self.project.texts.is_empty() {
            0.0
        } else {
            self.project.text_track_count().max(1) as f32 * TEXT_ROW_H
        };
        let auto_h = (48.0 + text_row + rows as f32 * TRACK_ROW_H + 8.0).min(600.0);
        let default_h = self.timeline_user_h.map_or(auto_h, |h| h.max(auto_h));
        egui::TopBottomPanel::bottom(egui::Id::new(("timeline", self.timeline_panel_gen)))
            .resizable(true)
            .default_height(default_h)
            .height_range(auto_h..=640.0)
            .frame(frame)
            .show(ctx, |ui| {
                // 这次按下是否落在面板上边缘：只有这种拖动才记成用户高度。
                let edge_y = ui.max_rect().top() - 7.0;
                let (press, down) =
                    ctx.input(|i| (i.pointer.press_origin(), i.pointer.any_down()));
                if let Some(p) = press {
                    if down && !self.timeline_edge_drag && (p.y - edge_y).abs() <= 9.0 {
                        self.timeline_edge_drag = true;
                    }
                }
                if self.timeline_edge_drag && !down {
                    self.timeline_user_h = Some(self.timeline_last_h.max(auto_h));
                    self.timeline_edge_drag = false;
                }
                self.timeline_last_h = ui.max_rect().height() + 16.0;
                ui.horizontal_wrapped(|ui| {
                    // 这一排只保留轨道与时间相关的动作：
                    // 播放 / 时间码 / 分辨率在底部控制条，片段属性与复制粘贴在右侧「剪辑」页。
                    if tool_icon(ui, "在播放头分割（S）", |p, c| draw_split(p, c, theme::TEXT_DIM))
                        .clicked()
                    {
                        self.split_at_playhead(ctx);
                    }
                    if tool_icon(ui, "删除选中片段（Delete）", |p, c| {
                        draw_trash(p, c, theme::TEXT_DIM)
                    })
                    .clicked()
                        && self.selected.is_some()
                    {
                        self.delete_selected();
                    }
                    ui.separator();
                    if ui
                        .small_button("＋ 文字")
                        .on_hover_text("在播放头加一段字幕 / 文字")
                        .clicked()
                    {
                        self.add_text_at_playhead();
                    }
                    ui.separator();
                    if ui.small_button("+V").on_hover_text("新增视频轨").clicked()
                        && self.project.add_track(TrackKind::Video).is_some()
                    {
                        // 新轨还是空的，紧凑模式会把它藏起来，先展开让用户看到。
                        self.show_empty_tracks = true;
                        self.dirty = true;
                    }
                    if ui.small_button("+A").on_hover_text("新增音频轨").clicked()
                        && self.project.add_track(TrackKind::Audio).is_some()
                    {
                        self.dirty = true;
                    }
                    let expand = self.show_empty_tracks;
                    if ui
                        .selectable_label(expand, "空轨")
                        .on_hover_text("显示所有空视频轨；拖动片段时会自动展开")
                        .clicked()
                    {
                        self.show_empty_tracks = !expand;
                    }
                    if ui.small_button("−轨").on_hover_text("删除最后一条空轨").clicked() {
                        self.remove_empty_track();
                    }
                });

                ui.add_space(6.0);

                // 时间轴条：V1 在最下方，向上可以拖出新轨道。
                // 面板被拖高时把余量留在轨道上方，轨道始终贴底排列；
                // 用 max(0) 保证面板不被撑破（工具栏换行时也不会把 V1 顶出去）。
                let rows = self.timeline_rows_shown();
                let text_row = if self.project.texts.is_empty() {
            0.0
        } else {
            self.project.text_track_count().max(1) as f32 * TEXT_ROW_H
        };
                let height = text_row + rows as f32 * TRACK_ROW_H + 8.0;
                let extra = (ui.available_height() - height).max(0.0);
                if extra > 0.0 {
                    ui.add_space(extra);
                }
                let (rect, resp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), height),
                    egui::Sense::click_and_drag(),
                );
                // 记住轨道区底边：下一帧判断拖动时指针有没有托到轨道上方。
                self.timeline_bottom = rect.bottom();
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 8.0, egui::Color32::from_rgb(25, 25, 28));
                // 拖动时间轴时先不重开解码流（每帧重启 ffmpeg 太浪费）。
                self.scrubbing = resp.dragged();

                // 左侧留出轨道头，右侧是时间轴内容区。
                let x0 = rect.left() + TRACK_HEAD_W;
                let track_w = (rect.width() - TRACK_HEAD_W).max(1.0);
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
                    egui::pos2(rect.left() + TRACK_HEAD_W - 2.0, rect.bottom()),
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
                        egui::pos2(rect.left() + TRACK_HEAD_W - 2.0, rect.top() + 4.0),
                        egui::pos2(rect.left() + TRACK_HEAD_W - 2.0, rect.bottom() - 4.0),
                    ],
                    egui::Stroke::new(1.0_f32, theme::LINE),
                );
                let audio_rows = self.project.audio_track_count().min(rows);
                for row in 0..rows {
                    let y = rect.bottom() - (row + 1) as f32 * TRACK_ROW_H;
                    let used = self.project.clips.iter().any(|c| {
                        let clip_row = if c.is_audio() {
                            c.track
                        } else {
                            audio_rows + c.track
                        };
                        clip_row == row
                    });
                    let label = if row < audio_rows {
                        format!("A{}", row + 1)
                    } else {
                        format!("V{}", row - audio_rows + 1)
                    };
                    painter.text(
                        egui::pos2(rect.left() + 12.0, y + TRACK_ROW_H / 2.0),
                        egui::Align2::LEFT_CENTER,
                        label,
                        egui::FontId::proportional(11.0),
                        if used { theme::TEXT_DIM } else { theme::TEXT_MUTE },
                    );

                    // 轨道开关：音频 M（静音）/ 视频「隐」+ 锁定。
                    let Some((kind, track)) = self.project.track_at_row(row) else {
                        continue;
                    };
                    let Some(info) = self.project.track_of(kind, track).cloned() else {
                        continue;
                    };
                    let btn = 15.0;
                    let gap = 5.0;
                    let cy = y + TRACK_ROW_H / 2.0;
                    let lock_rect = egui::Rect::from_center_size(
                        egui::pos2(head.right() - 12.0, cy),
                        egui::vec2(btn, btn),
                    );
                    let flag_rect = egui::Rect::from_center_size(
                        egui::pos2(lock_rect.left() - gap - btn / 2.0, cy),
                        egui::vec2(btn, btn),
                    );
                    let audio = kind.is_audio();
                    let flag_on = if audio { info.muted } else { info.hidden };
                    let flag_text = if audio { "M" } else { "隐" };
                    let flag_tip = if audio { "静音这条音频轨" } else { "隐藏这条视频轨" };
                    let amber = egui::Color32::from_rgb(232, 188, 96);
                    if flag_on {
                        painter.rect_filled(
                            flag_rect,
                            3.0,
                            egui::Color32::from_rgba_unmultiplied(232, 188, 96, 36),
                        );
                    }
                    painter.text(
                        flag_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        flag_text,
                        egui::FontId::proportional(9.5),
                        if flag_on { amber } else { theme::TEXT_MUTE },
                    );
                    let flag_resp = ui.interact(
                        flag_rect,
                        ui.id().with(("track-flag", row)),
                        egui::Sense::click(),
                    );
                    if flag_resp.on_hover_text(flag_tip).clicked() {
                        if let Some(t) = self.project.track_mut(kind, track) {
                            if audio {
                                t.muted = !t.muted;
                                self.status = format!(
                                    "{} {}",
                                    track_name(audio, track),
                                    if t.muted { "已静音" } else { "已取消静音" }
                                );
                            } else {
                                t.hidden = !t.hidden;
                                self.status = format!(
                                    "{} {}",
                                    track_name(audio, track),
                                    if t.hidden { "已隐藏" } else { "已显示" }
                                );
                            }
                        }
                        self.dirty = true;
                        self.video_tex_key = None;
                        self.preview_layers_key = None;
                        self.reset_play_position();
                        self.refresh_audio_preview();
                    }

                    if info.locked {
                        painter.rect_filled(
                            lock_rect,
                            3.0,
                            egui::Color32::from_rgba_unmultiplied(232, 188, 96, 36),
                        );
                    }
                    painter.text(
                        lock_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "锁",
                        egui::FontId::proportional(9.5),
                        if info.locked { amber } else { theme::TEXT_MUTE },
                    );
                    let lock_resp = ui.interact(
                        lock_rect,
                        ui.id().with(("track-lock", row)),
                        egui::Sense::click(),
                    );
                    if lock_resp
                        .on_hover_text("锁定后不能拖动、裁剪或删除片段")
                        .clicked()
                    {
                        let mut locked = false;
                        if let Some(t) = self.project.track_mut(kind, track) {
                            t.locked = !t.locked;
                            locked = t.locked;
                        }
                        self.dirty = true;
                        self.status = format!(
                            "{} {}",
                            track_name(audio, track),
                            if locked { "已锁定" } else { "已解锁" }
                        );
                    }
                }

                for (i, clip) in self.project.clips.iter().enumerate() {
                    let row = if clip.is_audio() {
                        clip.track
                    } else {
                        audio_rows + clip.track
                    }
                    .min(rows - 1);
                    let y = rect.bottom() - (row + 1) as f32 * TRACK_ROW_H;
                    let left = time_to_x(clip.start_s);
                    let right = time_to_x(clip.end_s());
                    let bar = egui::Rect::from_min_size(
                        egui::pos2(left, y + 3.0),
                        egui::vec2((right - left).max(2.0), TRACK_ROW_H - 6.0),
                    );
                    let selected = self.selected == Some(i);
                    let fill = if clip.is_audio() {
                        if selected {
                            egui::Color32::from_rgb(30, 104, 92)
                        } else {
                            egui::Color32::from_rgb(34, 58, 56)
                        }
                    } else if selected {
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
                                if clip.is_audio() {
                                    egui::Color32::from_rgb(94, 214, 186)
                                } else {
                                    egui::Color32::from_rgb(91, 157, 255)
                                }
                            } else if clip.is_audio() {
                                egui::Color32::from_rgb(52, 96, 90)
                            } else {
                                egui::Color32::from_rgb(64, 64, 72)
                            },
                        ),
                    );

                    // 淡入淡出：用一条斜线标出包络，和剪映的片段淡化提示一致。
                    let dur = clip.duration().max(1e-6);
                    let fade_in_w =
                        (clip.fade_in_s.clamp(0.0, dur) / dur) as f32 * bar.width();
                    let fade_out_w =
                        (clip.fade_out_s.clamp(0.0, dur) / dur) as f32 * bar.width();
                    let fade_stroke = egui::Stroke::new(
                        1.4_f32,
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 130),
                    );
                    if fade_in_w > 1.0 {
                        painter.line_segment(
                            [
                                egui::pos2(bar.left(), bar.bottom() - 1.0),
                                egui::pos2(bar.left() + fade_in_w, bar.top() + 1.0),
                            ],
                            fade_stroke,
                        );
                    }
                    if fade_out_w > 1.0 {
                        painter.line_segment(
                            [
                                egui::pos2(bar.right() - fade_out_w, bar.top() + 1.0),
                                egui::pos2(bar.right(), bar.bottom() - 1.0),
                            ],
                            fade_stroke,
                        );
                    }

                    // 音频片段画波形包络，卡点/口播节奏一眼能看到；
                    // 带声音的视频片段也画一条淡色的，方便对着音乐剪点。
                    if clip.is_audio() || clip.has_audio {
                        if let Some((_, peaks)) = self.wave_cache.get(&clip.id) {
                            draw_audio_wave(&painter, bar, peaks, selected, clip.is_audio());
                        }
                    }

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
                    // 分离出来的声道片段在名字后面标出是第几个声道。
                    let mut label = match clip.channel {
                        Some(ch) => format!("{name}  声道{}  {:.1}s", ch + 1, clip.duration()),
                        None => format!("{name}  {:.1}s", clip.duration()),
                    };
                    if (clip.speed - 1.0).abs() > 0.01 {
                        label.push_str(&format!("  {:.2}×", clip.speed));
                    }
                    if clip.muted {
                        label.push_str("  静音");
                    } else if clip.volume < 0.999 {
                        label.push_str(&format!("  {:.0}%", clip.volume * 100.0));
                    }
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

                // 字幕行：独立一条轨道，可选中、拖动平移、拖左右边缘改时间范围。
                if !self.project.texts.is_empty() {
                    let tracks = self.project.text_track_count().max(1);
                    let row_h = TEXT_ROW_H;
                    // 整块字幕区：层号大的排在上面，像图层栈一样叠着。
                    let area = egui::Rect::from_min_max(
                        egui::pos2(rect.left(), rect.top()),
                        egui::pos2(rect.right(), rect.top() + tracks as f32 * row_h),
                    );
                    painter.rect_filled(area, 0.0, egui::Color32::from_rgb(28, 27, 24));
                    for row in 0..tracks {
                        let y = rect.top() + row as f32 * row_h;
                        if row % 2 == 1 {
                            painter.rect_filled(
                                egui::Rect::from_min_size(
                                    egui::pos2(rect.left(), y),
                                    egui::vec2(rect.width(), row_h),
                                ),
                                0.0,
                                egui::Color32::from_rgb(31, 30, 27),
                            );
                        }
                        // 轨道头写「字幕N」，N 与字幕页里的层号一致。
                        painter.text(
                            egui::pos2(rect.left() + 8.0, y + row_h * 0.5),
                            egui::Align2::LEFT_CENTER,
                            format!("字幕{}", tracks - row),
                            egui::FontId::proportional(10.5),
                            egui::Color32::from_rgb(180, 156, 96),
                        );
                        painter.line_segment(
                            [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
                            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(38, 37, 32)),
                        );
                    }

                    // 先收集一份，绘制期间要改工程数据，不能一直借着 texts。
                    let bars: Vec<(u64, f64, f64, usize, String)> = self
                        .project
                        .texts
                        .iter()
                        .map(|t| {
                            let head = if t.text.is_empty() {
                                "（空）".to_string()
                            } else {
                                t.text.lines().next().unwrap_or("").to_string()
                            };
                            (t.id, t.start_s, t.end_s, t.track.min(tracks - 1), head)
                        })
                        .collect();
                    let released = ctx.input(|i| i.pointer.any_released());
                    for (id, start, end, track, head) in bars {
                        let bx0 = time_to_x(start);
                        let bx1 = time_to_x(end.max(start + 0.05));
                        let row = tracks - 1 - track;
                        let top = rect.top() + row as f32 * row_h + 2.0;
                        let bar = egui::Rect::from_min_max(
                            egui::pos2(bx0, top),
                            egui::pos2(bx1.max(bx0 + 2.0), top + row_h - 4.0),
                        );
                        // 绘制宽度如实反映时间，只把可点击热区补到最小 10px，
                        // 这样「看到的边缘」就是真正的边缘。
                        let hit = egui::Rect::from_min_max(
                            bar.min,
                            egui::pos2(bar.right().max(bar.left() + 10.0), bar.bottom()),
                        );
                        let on = self.text_sel == Some(id);
                        painter.rect_filled(
                            bar,
                            3.0,
                            if on {
                                egui::Color32::from_rgb(242, 196, 84)
                            } else {
                                egui::Color32::from_rgb(146, 118, 68)
                            },
                        );
                        // 选中的条在左右各画一条把手，提示可以拖边缘。
                        if on {
                            for x in [bar.left(), (bar.right() - 2.0).max(bar.left())] {
                                painter.rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(x, bar.top() + 2.0),
                                        egui::vec2(2.0, bar.height() - 4.0),
                                    ),
                                    1.0,
                                    egui::Color32::from_rgb(80, 62, 24),
                                );
                            }
                        }
                        painter.text(
                            egui::pos2(bar.left() + 5.0, bar.center().y),
                            egui::Align2::LEFT_CENTER,
                            truncate(&head, ((bar.width() - 10.0) / 7.0).max(1.0) as usize),
                            egui::FontId::proportional(10.5),
                            if on {
                                egui::Color32::from_rgb(40, 32, 10)
                            } else {
                                egui::Color32::from_rgb(236, 220, 186)
                            },
                        );

                        let resp = ui.interact(
                            hit,
                            egui::Id::new(("text-bar", id)),
                            egui::Sense::click_and_drag(),
                        );
                        if resp.clicked() || resp.drag_started() {
                            self.text_sel = Some(id);
                        }
                        // 边缘判定按条的真实宽度分段；太短的条没有中间移动区。
                        // 必须用「按下点」而不是当前指针：egui 要移动几像素才会触发
                        // drag_started，那时指针已经滑进条内部，会被误判成整体移动。
                        let edge_w = ((bx1 - bx0) * 0.3).clamp(5.0, 12.0);
                        let narrow = bx1 - bx0 < 14.0;
                        let grab_at = |x: f32| -> TextGrab {
                            if narrow {
                                if x < (bx0 + bx1) * 0.5 {
                                    TextGrab::Left
                                } else {
                                    TextGrab::Right
                                }
                            } else if x <= bx0 + edge_w {
                                TextGrab::Left
                            } else if x >= bx1 - edge_w {
                                TextGrab::Right
                            } else {
                                TextGrab::Move
                            }
                        };
                        if resp.hovered() {
                            if let Some(p) = ctx.input(|i| i.pointer.hover_pos()) {
                                ctx.set_cursor_icon(match grab_at(p.x) {
                                    TextGrab::Move => egui::CursorIcon::Grab,
                                    _ => egui::CursorIcon::ResizeHorizontal,
                                });
                            }
                        }
                        if resp.drag_started() {
                            if let Some(p) = ctx.input(|i| i.pointer.press_origin()) {
                                let mode = grab_at(p.x);
                                self.text_drag = Some(TextDrag {
                                    id,
                                    mode,
                                    press_t: x_to_time(p.x),
                                    start0: start,
                                    end0: end,
                                });
                            }
                        }
                        if resp.dragged() {
                            if let Some(drag) = &self.text_drag {
                                if drag.id == id {
                                    if let Some(p) = ctx.input(|i| i.pointer.interact_pos()) {
                                        let t = x_to_time(p.x);
                                        let fps = self.project.fps.clamp(1.0, 240.0);
                                        let snap = |v: f64| {
                                            ycolor_media::project::snap_to_frame(v, fps)
                                                .clamp(0.0, total)
                                        };
                                        let (s, e) = match drag.mode {
                                            TextGrab::Move => {
                                                // 保持抓取点相对条的位置，整体平移。
                                                let d = t - drag.press_t;
                                                let len = (drag.end0 - drag.start0).max(0.05);
                                                let s = (drag.start0 + d).clamp(0.0, total - len);
                                                (s, s + len)
                                            }
                                            TextGrab::Left => {
                                                (snap(t).clamp(0.0, drag.end0 - 0.05), drag.end0)
                                            }
                                            TextGrab::Right => (
                                                drag.start0,
                                                snap(t).clamp(drag.start0 + 0.05, total),
                                            ),
                                        };
                                        let s = snap(s);
                                        let e = snap(e).max(s + 0.05);
                                        // 垂直方向换层：拖到哪一行就放到哪一层。
                                        let row_f = ((p.y - rect.top()) / row_h)
                                            .floor()
                                            .clamp(0.0, (tracks - 1) as f32);
                                        let new_track = (tracks - 1) as f32 - row_f;
                                        if let Some(item) =
                                            self.project.texts.iter_mut().find(|x| x.id == id)
                                        {
                                            item.start_s = s;
                                            item.end_s = e;
                                            item.track = new_track.max(0.0) as usize;
                                        }
                                        self.dirty = true;
                                        self.video_tex_key = None;
                                    }
                                }
                            }
                        }
                    }
                    if released {
                        self.text_drag = None;
                    }
                } else {
                    self.text_drag = None;
                }

                // 蒙版时间区间标记：底部三条细轨，最多错开 3 行。
                // 选中的视频片段带蒙版时按它的片段内时间换算到时间轴。
                let clip_masks = self.selected.filter(|&i| {
                    self.project
                        .clips
                        .get(i)
                        .map(|c| c.is_video())
                        .unwrap_or(false)
                });
                let (mask_list, mask_off, mask_end): (&[LocalAdjustment], f64, f64) =
                    match clip_masks {
                        Some(i) => {
                            let c = &self.project.clips[i];
                            (&c.local, c.start_s, c.end_s())
                        }
                        None => (&self.params.local, 0.0, total),
                    };
                for (i, adj) in mask_list.iter().enumerate() {
                    if !adj.enabled {
                        continue;
                    }
                    let raw_end = if adj.end <= adj.start {
                        mask_end
                    } else {
                        mask_off + adj.end
                    };
                    let x0 = time_to_x(mask_off + adj.start);
                    let x1 = time_to_x(raw_end.min(total));
                    let row = (i % 3) as f32;
                    let y = rect.bottom() - 7.0 - row * 7.0;
                    let local_now = self.playhead - mask_off;
                    let active = local_now + 1e-6 >= adj.start
                        && (adj.end <= adj.start || local_now <= adj.end + 1e-6);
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
                    // 用按下时的位置判断抓的是哪个片段：拖动真正开始时指针可能
                    // 已经移出片段边缘（快拖、或者从两行交界处按下），
                    // 用当前位置会误判成「拖空白处擦洗」。
                    let press = ui
                        .input(|i| i.pointer.press_origin())
                        .or_else(|| resp.interact_pointer_pos())
                        .filter(|p| p.x >= x0);
                    if let Some(pos) = press {
                        if let Some(i) =
                            hit_timeline_clip(
                                &self.project.clips,
                                pos,
                                x0,
                                track_w,
                                total,
                                rect.bottom(),
                                self.project.audio_track_count(),
                                rows,
                            )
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
                    if let Some(pos) = resp.interact_pointer_pos().filter(|p| p.x >= x0) {
                        if let Some(index) = self.timeline_drag.as_ref().map(|d| d.index) {
                            let grab = self.timeline_drag.as_ref().map(|d| d.grab).unwrap_or(0.0);
                            self.drag_clip_on_timeline(index, grab, pos, rect, x0, track_w, total, rows);
                        } else {
                            // 空白处拖动：擦洗播放头。
                            self.playhead = ycolor_media::project::snap_to_frame(
                                x_to_time(pos.x),
                                self.project.fps,
                            );
                            self.reset_play_position();
                            self.selected = self.project.top_clip_at(self.playhead).map(|(i, _)| i);
                        }
                    }
                }
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos().filter(|p| p.x >= x0) {
                        if let Some(i) =
                            hit_timeline_clip(
                                &self.project.clips,
                                pos,
                                x0,
                                track_w,
                                total,
                                rect.bottom(),
                                self.project.audio_track_count(),
                                rows,
                            )
                        {
                            self.selected = Some(i);
                        } else {
                            self.playhead = ycolor_media::project::snap_to_frame(
                                x_to_time(pos.x),
                                self.project.fps,
                            );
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
    /// 片段画面在预览画布上的目标矩形：先等比放进画布，再乘缩放与偏移。
    fn layer_rect(&self, index: usize, canvas: eframe::egui::Rect) -> eframe::egui::Rect {
        let Some(c) = self.project.clips.get(index) else {
            return canvas;
        };
        let aspect = if c.width > 0 && c.height > 0 {
            c.width as f32 / c.height as f32
        } else {
            canvas.width().max(1.0) / canvas.height().max(1.0)
        };
        let base = fit_rect(canvas, aspect);
        // 与导出端一致：等比缩放 × 单轴拉伸，范围 0.1–4.0。
        let (sx, sy) = c.scale_xy();
        let center = base.center()
            + eframe::egui::vec2(
                c.offset_x as f32 * canvas.width(),
                c.offset_y as f32 * canvas.height(),
            );
        eframe::egui::Rect::from_center_size(
            center,
            eframe::egui::vec2(
                base.width() * sx as f32,
                base.height() * sy as f32,
            ),
        )
    }

    /// 片段在播放头处的有效不透明度（含淡入淡出），用于预览叠加。
    fn layer_alpha(&self, index: usize) -> u8 {
        self.project
            .clips
            .get(index)
            .map(|c| {
                (c.opacity_at(self.playhead - c.start_s).clamp(0.0, 1.0) * 255.0).round()
                    as u8
            })
            .unwrap_or(255)
    }

    /// 把一帧裸 RGB 调色成 egui 可直接上传的像素（下层轨道预览用）。
    fn grade_color_image(
        &mut self,
        clip: usize,
        bytes: &[u8],
        w: usize,
        h: usize,
        time: Option<f64>,
    ) -> eframe::egui::ColorImage {
        let pipe = self.color_pipeline();
        let src = pipe.decode(bytes, w, h);
        // 图层也可能带自己的蒙版（片段级），参数按片段取。
        let (params, mask_time) = self.clip_params(Some(clip), time);
        let clip_grades = self.clip_grade_passes(Some(clip), time);
        let img = render_image_layered(
            &src,
            &clip_grades,
            &params,
            &self.gpu,
            self.use_gpu,
            mask_time,
            self.lut.as_ref(),
            ycolor_color::Quality::Full,
        );
        let mut rgb = Vec::new();
        pipe.to_rgb8(&img, &mut rgb);
        // 伪色同样作用于下层图层，多层合成时整幅画面一致。
        if self.false_color {
            apply_false_color(&mut rgb);
        }
        eframe::egui::ColorImage {
            size: [img.width, img.height],
            pixels: rgb
                .chunks_exact(3)
                .map(|p| eframe::egui::Color32::from_rgb(p[0], p[1], p[2]))
                .collect(),
        }
    }

    /// 刷新叠在最上层下面的视频轨纹理。
    ///
    /// 播放时限制在约 8fps：每层都要调色 + 上传，跟着 60fps 重算会拖垮播放；
    /// 暂停拖动播放头时也会在一个刷新周期内跟上。
    fn refresh_lower_layers(&mut self, ctx: &eframe::egui::Context) {
        let now = std::time::Instant::now();
        // 先做频率限制：参数哈希要序列化调色参数，空闲时也不必每帧算。
        if now.duration_since(self.last_layers_refresh) < std::time::Duration::from_millis(100) {
            return;
        }
        let frame = ycolor_media::project::frame_index(self.playhead, self.project.fps);
        let layers = self.project.active_layers_at(self.playhead);
        // 最后一层由播放流/缓存主路径负责，这里只画它下面的层。
        let lower = layers.len().saturating_sub(1);

        // 内容键：播放帧 + 下层片段及其入点/起点/速度 + 调色参数。
        // 没变化就直接复用上一帧纹理，空闲时完全不占 CPU。
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for layer in &layers[..lower] {
            layer.clip.hash(&mut hasher);
            if let Some(c) = self.project.clips.get(layer.clip) {
                c.in_s.to_bits().hash(&mut hasher);
                c.start_s.to_bits().hash(&mut hasher);
                c.speed.to_bits().hash(&mut hasher);
                // 调色节点改变后下层纹理也要重算。
                c.nodes.len().hash(&mut hasher);
                for node in &c.nodes {
                    node.id.hash(&mut hasher);
                    node.enabled.hash(&mut hasher);
                    params_hash(&node.grade).hash(&mut hasher);
                }
                params_hash(&c.grade).hash(&mut hasher);
            }
        }
        params_hash(&self.params).hash(&mut hasher);
        let key = (frame, hasher.finish());
        self.last_layers_refresh = now;
        if self.preview_layers_key == Some(key) {
            return;
        }

        let mut next = Vec::new();
        let mut complete = true;
        for layer in &layers[..lower] {
            let index = layer.clip;
            let Some(cache) = self
                .caches
                .get(index)
                .and_then(|c| c.clone())
                .filter(|c| c.w.max(c.h) >= 16)
            else {
                // 缓存还在后台解码（或尺寸异常）：下个周期再试，别把「暂时没有」当成最终结果。
                complete = false;
                continue;
            };
            if cache.frames.is_empty() {
                complete = false;
                continue;
            }
            let Some(clip) = self.project.clips.get(index) else {
                continue;
            };
            let src = clip.source_time(layer.local);
            let fi = ((((src - cache.base_in) * cache.fps).floor()).max(0.0) as usize)
                .min(cache.frames.len() - 1);
            let gtime = clip.start_s + layer.local;
            // 下层通常以画中画尺寸出现，降到 720 再调色，避免多层逐帧调色拖慢预览。
            let mut small: Option<Vec<u8>> = None;
            let (gw, gh) = if cache.w.max(cache.h) > 720 {
                let (w, h) =
                    ycolor_media::preview_size(cache.w as u32, cache.h as u32, 720);
                small = Some(downscale_rgb(
                    &cache.frames[fi],
                    cache.w,
                    cache.h,
                    w as usize,
                    h as usize,
                ));
                (w as usize, h as usize)
            } else {
                (cache.w, cache.h)
            };
            let bytes = small.as_deref().unwrap_or(&cache.frames[fi]);
            let color = self.grade_color_image(index, bytes, gw, gh, Some(gtime));

            let reuse = self
                .preview_layers
                .iter()
                .find(|t| t.clip == index && t.w == gw && t.h == gh)
                .map(|t| t.texture.clone());
            let texture = match reuse {
                Some(mut tex) => {
                    tex.set(color, eframe::egui::TextureOptions::LINEAR);
                    tex
                }
                None => ctx.load_texture(
                    format!("preview-layer-{index}"),
                    color,
                    eframe::egui::TextureOptions::LINEAR,
                ),
            };
            next.push(LowerLayerTex {
                clip: index,
                texture,
                w: gw,
                h: gh,
            });
        }
        self.preview_layers = next;
        // 只有所有下层纹理都取到了才记内容键；缺缓存时下个周期继续补。
        if complete {
            self.preview_layers_key = Some(key);
        }
    }

    /// 拖动四角手柄：保持对角不动，按缩放比例更新画面大小与中心偏移。
    fn apply_handle_drag(&mut self, drag: &HandleDrag, pointer: eframe::egui::Pos2) {
        let Some(c) = self.project.clips.get_mut(drag.index) else {
            return;
        };
        let fixed = match drag.corner {
            Corner::TopLeft => drag.start_rect.right_bottom(),
            Corner::TopRight => drag.start_rect.left_bottom(),
            Corner::BottomLeft => drag.start_rect.right_top(),
            Corner::BottomRight => drag.start_rect.left_top(),
        };
        let dx = (pointer.x - fixed.x).abs().max(2.0);
        let dy = (pointer.y - fixed.y).abs().max(2.0);
        let fx = dx / drag.start_rect.width().max(1.0);
        let fy = dy / drag.start_rect.height().max(1.0);
        // 以变化更明显的方向为准，斜拖时不会只放大一半。
        let factor = if (fx - 1.0).abs() > (fy - 1.0).abs() {
            fx
        } else {
            fy
        };
        let new_scale = (drag.start_scale * factor as f64).clamp(0.1, 4.0);
        let k = (new_scale / drag.start_scale.max(0.1)) as f32;
        let size = drag.start_rect.size() * k;
        let sx = if drag.corner.is_right() { 1.0 } else { -1.0 };
        let sy = if drag.corner.is_bottom() { 1.0 } else { -1.0 };
        let center = fixed + eframe::egui::vec2(sx * size.x / 2.0, sy * size.y / 2.0);
        c.scale = new_scale;
        c.offset_x = ((center.x - drag.canvas.center().x) / drag.canvas.width().max(1.0)) as f64;
        c.offset_y = ((center.y - drag.canvas.center().y) / drag.canvas.height().max(1.0)) as f64;
    }

    fn preview_panel(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;

        let hint = if self.has_video() {
            "正在解码预览…（片段较多时需要一点时间）".to_string()
        } else if self.img_path.is_some() {
            String::new()
        } else {
            "把视频或图片拖到 Ycolor.exe 上，或点左上角 ← 打开素材".to_string()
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
                // 记下画面区域的实际像素尺寸：下一帧的解码分辨率按它自适应。
                self.preview_area_px = area.size() * ctx.pixels_per_point();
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

                // 画面：所有可见视频轨按轨道从下到上合成。
                self.refresh_lower_layers(ctx);

                // 最上层仍走原来的播放流/缓存主路径（GPU 纹理优先，其次 CPU 纹理）。
                let top_tex = if self.has_video() {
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

                // 画布 = 工程输出尺寸等比适配预览区；缩放/偏移换算都以它为基准，
                // 与导出端「先适配画布再 scale/offset」保持一致。
                let project_size = egui::vec2(
                    self.project.width.max(2) as f32,
                    self.project.height.max(2) as f32,
                );
                let fit = (area.width() / project_size.x)
                    .min(area.height() / project_size.y)
                    .max(0.001);
                let canvas_size = project_size * fit * self.zoom;
                let half = egui::vec2(
                    ((canvas_size.x - area.width()) * 0.5).max(0.0),
                    ((canvas_size.y - area.height()) * 0.5).max(0.0),
                );
                self.pan.x = self.pan.x.clamp(-half.x, half.x);
                self.pan.y = self.pan.y.clamp(-half.y, half.y);
                let canvas = egui::Rect::from_center_size(
                    area.center() + self.pan,
                    canvas_size,
                );

                // 选中的片段只要当前可见就能在预览里调，不再限定必须是顶层。
                let active = self.project.active_layers_at(self.playhead);
                let edit_idx = self.selected.filter(|&i| {
                    self.project
                        .clips
                        .get(i)
                        .map(|c| c.is_video())
                        .unwrap_or(false)
                        && active.iter().any(|l| l.clip == i)
                });

                let nav = ui.interact(
                    area,
                    ui.id().with("preview-nav"),
                    egui::Sense::click_and_drag(),
                );

                // 四角手柄优先于画面平移：按下时先判断是否落在角点附近。
                if nav.drag_started() {
                    self.preview_drag = match (edit_idx, nav.interact_pointer_pos()) {
                        (Some(idx), Some(pos)) => {
                            let rect = self.layer_rect(idx, canvas);
                            corner_at(rect, pos).map(|corner| HandleDrag {
                                index: idx,
                                corner,
                                start_rect: rect,
                                canvas,
                                start_scale: self.project.clips[idx].scale,
                            })
                        }
                        _ => None,
                    };
                }

                if nav.dragged() {
                    if let Some(drag) = self.preview_drag {
                        if let Some(pos) = nav.interact_pointer_pos() {
                            self.apply_handle_drag(&drag, pos);
                        }
                    } else if let Some(idx) = edit_idx {
                        // 未按在角点上：拖动画面本身。
                        let d = nav.drag_delta();
                        let c = &mut self.project.clips[idx];
                        if canvas.width() > 1.0 {
                            c.offset_x =
                                (c.offset_x + (d.x / canvas.width()) as f64).clamp(-2.0, 2.0);
                        }
                        if canvas.height() > 1.0 {
                            c.offset_y =
                                (c.offset_y + (d.y / canvas.height()) as f64).clamp(-2.0, 2.0);
                        }
                    } else if self.zoom > 1.0 {
                        self.pan += nav.drag_delta();
                    }
                }
                if nav.drag_stopped() {
                    self.preview_drag = None;
                }
                if nav.double_clicked() {
                    if let Some(idx) = edit_idx {
                        let c = &mut self.project.clips[idx];
                        c.scale = 1.0;
                        c.scale_x = 1.0;
                        c.scale_y = 1.0;
                        c.offset_x = 0.0;
                        c.offset_y = 0.0;
                    } else {
                        self.reset_view();
                    }
                }
                if nav.hovered() {
                    let (scroll, ctrl) =
                        ui.input(|i| (i.raw_scroll_delta.y, i.modifiers.ctrl));
                    if scroll.abs() > 0.01 {
                        if let Some(idx) = edit_idx {
                            if ctrl {
                                // Ctrl+滚轮缩放查看器。
                                let old = self.zoom;
                                self.zoom =
                                    (self.zoom * (scroll * 0.0035).exp()).clamp(0.1, 8.0);
                                if let Some(p) = nav.hover_pos() {
                                    let c = area.center() + self.pan;
                                    self.pan += (p - c) * (1.0 - self.zoom / old);
                                }
                            } else {
                                // 普通滚轮直接缩放选中片段，配合四角手柄。
                                let c = &mut self.project.clips[idx];
                                c.scale = (c.scale * (scroll * 0.0035).exp() as f64)
                                    .clamp(0.1, 4.0);
                            }
                        } else if ctrl {
                            let old = self.zoom;
                            self.zoom = (self.zoom * (scroll * 0.0035).exp()).clamp(0.1, 8.0);
                            if let Some(p) = nav.hover_pos() {
                                let c = area.center() + self.pan;
                                self.pan += (p - c) * (1.0 - self.zoom / old);
                            }
                        }
                    }
                    let cursor = if self.preview_drag.is_some() {
                        egui::CursorIcon::Grabbing
                    } else if let Some(idx) = edit_idx {
                        match nav
                            .hover_pos()
                            .map(|p| corner_at(self.layer_rect(idx, canvas), p))
                        {
                            Some(Some(Corner::TopLeft))
                            | Some(Some(Corner::BottomRight)) => {
                                egui::CursorIcon::ResizeNwSe
                            }
                            Some(Some(Corner::TopRight))
                            | Some(Some(Corner::BottomLeft)) => {
                                egui::CursorIcon::ResizeNeSw
                            }
                            _ => egui::CursorIcon::Grab,
                        }
                    } else if self.zoom > 1.0 {
                        egui::CursorIcon::Grab
                    } else {
                        egui::CursorIcon::Default
                    };
                    ui.ctx().set_cursor_icon(cursor);
                }

                let uv = egui::Rect::from_min_max(
                    egui::pos2(0.0, 0.0),
                    egui::pos2(1.0, 1.0),
                );
                // 视频层裁剪到画布内：画面放大/偏移到画布外的部分不应漏到黑边上。
                let layer_painter = painter.with_clip_rect(canvas.intersect(area));
                let area_painter = painter.with_clip_rect(area);
                if self.has_video() {
                    // 底层轨道 → 最上层。
                    for layer in &self.preview_layers {
                        let dst = self.layer_rect(layer.clip, canvas);
                        let tint =
                            egui::Color32::from_white_alpha(self.layer_alpha(layer.clip));
                        layer_painter.image(
                            layer.texture.id(),
                            dst,
                            uv,
                            tint,
                        );
                    }
                    if let (Some((tex_id, _)), Some((idx, _))) =
                        (top_tex, self.project.top_clip_at(self.playhead))
                    {
                        let dst = self.layer_rect(idx, canvas);
                        let tint = egui::Color32::from_white_alpha(self.layer_alpha(idx));
                        layer_painter.image(tex_id, dst, uv, tint);
                    }
                    // 字幕/文字：与导出同一套归一化参数，直接画在画布上。
                    // 按字幕层排序，层号大的后画（盖住下层）。
                    let mut active: Vec<&ycolor_media::TextItem> = self
                        .project
                        .texts
                        .iter()
                        .filter(|t| t.active_at(self.playhead))
                        .collect();
                    active.sort_by_key(|t| t.track);
                    for item in active {
                        draw_text_preview(&layer_painter, canvas, item);
                    }

                    // 选中的字幕：画选框，并允许在预览里直接拖动改画面位置。
                    // 靠近画布对称轴时自动吸附，并显示一条参考线。
                    let mut snap_axis: Option<(bool, bool)> = None;
                    if let Some(sel) = self.text_sel {
                        if let Some(item) =
                            self.project.texts.iter().find(|t| t.id == sel).cloned()
                        {
                            let size = text_block_size(&layer_painter, canvas, &item);
                            let center = egui::pos2(
                                canvas.left() + item.x as f32 * canvas.width(),
                                canvas.top() + item.y as f32 * canvas.height(),
                            );
                            let pick =
                                egui::Rect::from_center_size(center, size + egui::vec2(8.0, 8.0));
                            layer_painter.rect_stroke(
                                pick,
                                3.0,
                                egui::Stroke::new(1.0_f32, theme::ACCENT),
                            );
                            let resp = ui.interact(
                                pick,
                                egui::Id::new(("text-preview-drag", sel)),
                                egui::Sense::drag(),
                            );
                            if resp.hovered() {
                                ctx.set_cursor_icon(egui::CursorIcon::Grab);
                            }
                            if resp.dragged() {
                                let d = resp.drag_delta();
                                // 吸附半径 8 像素：视觉上几乎重合时就贴到中轴，手感更稳。
                                const SNAP_PX: f64 = 8.0;
                                let mut sx = false;
                                let mut sy = false;
                                if let Some(it) =
                                    self.project.texts.iter_mut().find(|t| t.id == sel)
                                {
                                    let mut nx =
                                        (it.x + (d.x / canvas.width()) as f64).clamp(0.0, 1.0);
                                    let mut ny =
                                        (it.y + (d.y / canvas.height()) as f64).clamp(0.0, 1.0);
                                    if ((nx - 0.5).abs() * canvas.width() as f64) <= SNAP_PX {
                                        nx = 0.5;
                                        sx = true;
                                    }
                                    if ((ny - 0.5).abs() * canvas.height() as f64) <= SNAP_PX {
                                        ny = 0.5;
                                        sy = true;
                                    }
                                    it.x = nx;
                                    it.y = ny;
                                }
                                snap_axis = Some((sx, sy));
                                self.dirty = true;
                                self.video_tex_key = None;
                            }
                        }
                    }
                    if let Some((snap_x, snap_y)) = snap_axis {
                        let stroke = egui::Stroke::new(1.0_f32, theme::ACCENT);
                        if snap_x {
                            let x = canvas.center().x;
                            layer_painter.line_segment(
                                [
                                    egui::pos2(x, canvas.top()),
                                    egui::pos2(x, canvas.bottom()),
                                ],
                                stroke,
                            );
                        }
                        if snap_y {
                            let y = canvas.center().y;
                            layer_painter.line_segment(
                                [
                                    egui::pos2(canvas.left(), y),
                                    egui::pos2(canvas.right(), y),
                                ],
                                stroke,
                            );
                        }
                    }
                } else if let Some((tex_id, size)) = top_tex {
                    // 图片预览保持原来的查看器行为。
                    let img_fit = (area.width() / size.x)
                        .min(area.height() / size.y)
                        .max(0.01);
                    let dst = egui::Rect::from_center_size(
                        area.center() + self.pan,
                        size * img_fit * self.zoom,
                    );
                    area_painter.image(tex_id, dst, uv, egui::Color32::WHITE);
                }

                // 选中片段的四角缩放手柄。
                if let Some(idx) = edit_idx {
                    let rect = self.layer_rect(idx, canvas);
                    painter.rect_stroke(
                        rect,
                        0.0,
                        egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(91, 157, 255)),
                    );
                    for p in [
                        rect.left_top(),
                        rect.right_top(),
                        rect.left_bottom(),
                        rect.right_bottom(),
                    ] {
                        let r =
                            egui::Rect::from_center_size(p, egui::vec2(9.0, 9.0));
                        painter.rect_filled(r, 2.0, egui::Color32::WHITE);
                        painter.rect_stroke(
                            r,
                            2.0,
                            egui::Stroke::new(
                                1.0_f32,
                                egui::Color32::from_rgb(20, 60, 120),
                            ),
                        );
                    }
                }

                if top_tex.is_none() && self.preview_layers.is_empty() && !hint.is_empty() {
                    painter.text(
                        area.center(),
                        egui::Align2::CENTER_CENTER,
                        hint,
                        egui::FontId::proportional(14.0),
                        theme::TEXT_MUTE,
                    );
                }

                // 查看器缩放角标（非 100% 时显示）。
                if (self.zoom - 1.0).abs() > 0.005 {
                    let text = format!("{:.0}%", self.zoom * 100.0);
                    let font = egui::FontId::proportional(11.5);
                    let galley = painter.layout_no_wrap(text, font, theme::TEXT_DIM);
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

                // 波形 / 矢量示波器：叠在直方图下方，只在有像素时显示。
                let mut scope_y = area.min.y + 8.0;
                if self.hist.is_some() {
                    scope_y += 94.0 + 8.0;
                }
                let uv0 = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                if self.show_waveform {
                    if let Some(tex) = &self.scope_wave {
                        let card = egui::Rect::from_min_size(
                            egui::pos2(area.min.x + 12.0, scope_y),
                            egui::vec2(300.0, 120.0),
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
                        painter.image(tex.id(), inner, uv0, egui::Color32::WHITE);
                        painter.text(
                            card.left_top() + egui::vec2(10.0, 6.0),
                            egui::Align2::LEFT_TOP,
                            "波形",
                            egui::FontId::proportional(10.0),
                            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 130),
                        );
                        scope_y += 120.0 + 8.0;
                    }
                }
                if self.show_vectorscope {
                    if let Some(tex) = &self.scope_vec {
                        let card = egui::Rect::from_min_size(
                            egui::pos2(area.min.x + 12.0, scope_y),
                            egui::vec2(150.0, 150.0),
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
                        let inner = card.shrink2(egui::vec2(9.0, 9.0));
                        let c = inner.center();
                        let rad = inner.width().min(inner.height()) * 0.5;
                        painter.image(tex.id(), inner, uv0, egui::Color32::WHITE);
                        let faint = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 46);
                        painter.circle_stroke(c, rad, egui::Stroke::new(1.0_f32, faint));
                        painter.line_segment(
                            [egui::pos2(c.x - rad, c.y), egui::pos2(c.x + rad, c.y)],
                            egui::Stroke::new(1.0_f32, faint),
                        );
                        painter.line_segment(
                            [egui::pos2(c.x, c.y - rad), egui::pos2(c.x, c.y + rad)],
                            egui::Stroke::new(1.0_f32, faint),
                        );
                        // 肤色线：Cb/Cr 平面约 123°。
                        let a = 123.0_f32.to_radians();
                        painter.line_segment(
                            [c, egui::pos2(c.x + a.cos() * rad, c.y - a.sin() * rad)],
                            egui::Stroke::new(
                                1.0_f32,
                                egui::Color32::from_rgba_unmultiplied(226, 184, 138, 160),
                            ),
                        );
                        painter.text(
                            card.left_top() + egui::vec2(10.0, 6.0),
                            egui::Align2::LEFT_TOP,
                            "矢量",
                            egui::FontId::proportional(10.0),
                            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 130),
                        );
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
                // 片段名和项目名往往就是同一个素材名，重复拼接只会把标题撑长。
                let head = if clip_name.is_empty() || clip_name.starts_with(title.trim()) {
                    title
                } else {
                    format!("{title}  ·  {clip_name}")
                };
                // 右侧控件（监视工具 + 撤销 / 导出帧 / 保存 / 更多 / 导出）占掉的宽度，
                // 标题只用手上真正剩下的空间，避免和按钮挤在一起。
                const STRIP_RIGHT_W: f32 = 512.0;
                let text_w = (bar.width() - 48.0 - STRIP_RIGHT_W).max(80.0);
                painter.text(
                    egui::pos2(bar.left() + 48.0, ty),
                    egui::Align2::LEFT_CENTER,
                    truncate(&head, (text_w / 7.2) as usize),
                    egui::FontId::proportional(13.0),
                    theme::TEXT,
                );

                // 监视工具开关：波形 / 矢量 / 伪色（只影响预览显示，不进导出）。
                let marks = [
                    ("波形", self.show_waveform),
                    ("矢量", self.show_vectorscope),
                    ("伪色", self.false_color),
                ];
                let mut pill_right = bar.right() - 20.0 - 68.0 - 34.0 - 34.0 - 34.0 - 112.0;
                for (i, (label, on)) in marks.iter().enumerate().rev() {
                    let r = egui::Rect::from_center_size(
                        egui::pos2(pill_right - 23.0, ty),
                        egui::vec2(46.0, 24.0),
                    );
                    pill_right = r.left() - 6.0;
                    let resp =
                        ui.interact(r, ui.id().with(("scope-toggle", i)), egui::Sense::click());
                    if *on || resp.hovered() {
                        painter.rect_filled(
                            r,
                            6.0,
                            if *on { theme::ACCENT } else { theme::CHIP },
                        );
                    }
                    painter.text(
                        r.center(),
                        egui::Align2::CENTER_CENTER,
                        *label,
                        egui::FontId::proportional(11.5),
                        if *on {
                            egui::Color32::WHITE
                        } else {
                            theme::TEXT_DIM
                        },
                    );
                    if resp.clicked() {
                        match i {
                            0 => self.show_waveform = !self.show_waveform,
                            1 => self.show_vectorscope = !self.show_vectorscope,
                            _ => self.false_color = !self.false_color,
                        }
                        // 强制下一帧重新上屏，让示波器/伪色立即生效。
                        self.video_tex_key = None;
                        ctx.request_repaint();
                    }
                }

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

                // 导出当前帧 / 保存工程：单独放在标题栏，不再藏进导出菜单。
                let mut left = undo_rect.left() - 6.0;
                for (label, id, w) in [
                    ("导出帧", "strip-save-frame", 50.0_f32),
                    ("保存", "strip-save-proj", 40.0),
                ] {
                    let r = egui::Rect::from_center_size(
                        egui::pos2(left - w * 0.5, ty),
                        egui::vec2(w, 24.0),
                    );
                    left = r.left() - 6.0;
                    let resp = ui.interact(r, ui.id().with(id), egui::Sense::click());
                    if resp.hovered() {
                        painter.rect_filled(r, 6.0, theme::CHIP);
                    }
                    painter.text(
                        r.center(),
                        egui::Align2::CENTER_CENTER,
                        label,
                        egui::FontId::proportional(11.5),
                        theme::TEXT_DIM,
                    );
                    if resp.clicked() {
                        if id == "strip-save-frame" {
                            self.save_frame_image();
                        } else {
                            self.save_project();
                        }
                    }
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
                    // 直接打开导出设置窗口，不再多一层菜单。
                    self.menu = None;
                    self.export_open = true;
                }

                // ---- 底部播放控制 ----
                let cy = ctrl.center().y;
                if self.has_video() {
                    painter.text(
                        egui::pos2(ctrl.left() + 16.0, cy),
                        egui::Align2::LEFT_CENTER,
                        format!(
                            "{}×{} · 等效 {:.2}fps",
                            self.project.width,
                            self.project.height,
                            self.playhead_fps()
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
                    let (now_frame, total_frames) = self.frame_stats();
                    painter.text(
                        egui::pos2(cc + 44.0, cy),
                        egui::Align2::LEFT_CENTER,
                        format!(
                            "{} / {}　·　帧 {} / {}",
                            fmt_time(self.playhead),
                            fmt_time(self.project.total_duration()),
                            now_frame,
                            total_frames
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
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{:.0}%",
                                            self.audio_volume * 100.0
                                        ))
                                        .size(11.0)
                                        .color(if self.audio_volume <= 0.01 {
                                            egui::Color32::from_rgb(214, 120, 96)
                                        } else {
                                            theme::TEXT_MUTE
                                        }),
                                    );
                                });
                                // 输出设备与采样率：没声音时先看这里是不是选错了设备。
                                ui.label(
                                    egui::RichText::new(if self.audio_device.is_empty() {
                                        "音频输出：未检测到设备".to_string()
                                    } else {
                                        format!(
                                            "音频输出：{} @ {}Hz",
                                            self.audio_device, self.audio_rate
                                        )
                                    })
                                    .size(11.0)
                                    .color(if self.audio_handle.is_some() {
                                        theme::TEXT_MUTE
                                    } else {
                                        egui::Color32::from_rgb(214, 120, 96)
                                    }),
                                );
                                // 实时电平：一直在 -60dB 说明解码没出数据，有读数但听不见
                                // 就是系统设备/音量的问题。
                                ui.label(
                                    egui::RichText::new(if self.audio_level_db <= -59.0 {
                                        "音频电平：静音".to_string()
                                    } else {
                                        format!("音频电平：{:.0} dB", self.audio_level_db)
                                    })
                                    .size(11.0)
                                    .color(if self.audio_level_db <= -59.0 {
                                        theme::TEXT_MUTE
                                    } else {
                                        egui::Color32::from_rgb(120, 200, 140)
                                    }),
                                );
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

impl eframe::App for YcolorApp {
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
            let (space, left, right, split, delete, ripple_delete) = ctx.input(|i| {
                (
                    i.key_pressed(egui::Key::Space),
                    i.key_pressed(egui::Key::ArrowLeft),
                    i.key_pressed(egui::Key::ArrowRight),
                    i.key_pressed(egui::Key::S),
                    i.key_pressed(egui::Key::Delete) && !i.modifiers.shift,
                    i.key_pressed(egui::Key::Delete) && i.modifiers.shift,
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
            if ripple_delete {
                self.ripple_delete_selected();
            } else if delete {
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
            self.play_started = None;
        }

        self.sync_audio();
        self.sync_extra_audio();
        // 音频电平：只用于「更多」菜单里的指示灯，帮助判断「到底有没有出声」。
        let peak = AUDIO_PEAK.swap(0, Ordering::Relaxed) as f32 / 1000.0;
        let db = if peak > 0.0008 {
            20.0 * peak.log10()
        } else {
            -60.0
        };
        self.audio_level_db = self.audio_level_db * 0.55 + db * 0.45;
        self.poll_decode(ctx);
        self.poll_waveforms();
        self.ensure_waveforms(ctx);
        self.poll_export(ctx);
        self.poll_mask_track();

        // 待重解码（裁剪超出缓存范围）。播放中不起新的解码：缓存是给拖动/暂停用的，
        // 先让播放解码独占 CPU，暂停后再补（播放时会一直检查这条队列）。
        if !self.playing && !self.pending_decode.is_empty() && self.decode_rx.is_none() {
            // 期间若已有缓存覆盖新范围（比如解码刚好完成），就跳过这次解码。
            let jobs: Vec<(usize, f64, f64)> = std::mem::take(&mut self.pending_decode)
                .into_iter()
                .filter(|&(i, in_s, out_s)| {
                    if !self.project.clips.get(i).map(|c| c.is_video()).unwrap_or(false) {
                        return false;
                    }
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
                    // 播放降过分辨率：暂停后补一张同时间点的高清帧，
                    // 先原样停住当前画面，后台取到后再替换。
                    if self.playback_scale < 0.999 {
                        if let Some(held) = self.held_frame.as_ref() {
                            let full_w = self
                                .project
                                .clips
                                .get(held.index)
                                .map(|c| {
                                    ycolor_media::preview_size(
                                        c.width,
                                        c.height,
                                        self.preview_long_edge(),
                                    )
                                    .0
                                })
                                .unwrap_or(0);
                            if held.w < full_w as usize {
                                self.sharp_frame =
                                    self.spawn_sharp_frame(held.index, held.time);
                            }
                        }
                    }
                }
                // 解码流留着不丢：恢复播放时直接接上已经缓冲好的帧，
                // 不必再等 ffmpeg 重启（一次要 0.4s 以上，剪得碎时更久）。
                // 预起流（pending）也一样留着：暂停往往就停在片段末尾附近，
                // 那份流已经预热好了，恢复播放就能立刻用上。
                self.last_frame_time = None;
                self.ensure_video_frame(ctx, true);
                self.poll_sharp_frame(ctx);
                if self.sharp_frame.is_some() {
                    // 后台取帧期间保持重绘，到了才能立刻换上。
                    ctx.request_repaint_after(std::time::Duration::from_millis(120));
                }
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

/// 一行「标签 + 下拉框」（字符串版本），返回是否改了选中项。
fn text_combo_row(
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
    curve: &mut ycolor_color::CurveParams,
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

        let pc = ycolor_color::curves::PointCurve::new(&pts);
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
        ycolor_ui::panels()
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
        let mut value = ycolor_ui::get_value(params, key);
        if slider_row(ui, label, &mut value, min, max, step, gradient_for(key)) {
            ycolor_ui::set_value(params, key, value);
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
        ToolPage::Clip => "剪辑",
        ToolPage::Text => "字幕",
        ToolPage::ClipGrade => "调色节点",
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
        ToolPage::Clip => {
            // 胶片：外框 + 两排齿孔。
            let r = egui::Rect::from_center_size(c, egui::vec2(15.0, 11.0));
            painter.rect_stroke(r, 2.0, s);
            for dx in [-4.6_f32, 4.6] {
                painter.circle_filled(c + egui::vec2(dx, -2.2), 1.2, color);
                painter.circle_filled(c + egui::vec2(dx, 2.2), 1.2, color);
            }
        }
        ToolPage::Text => {
            // 字幕：大写 T。
            painter.line_segment([c + egui::vec2(-6.0, -6.0), c + egui::vec2(6.0, -6.0)], s);
            painter.line_segment([c + egui::vec2(0.0, -6.0), c + egui::vec2(0.0, 6.5)], s);
        }
        ToolPage::ClipGrade => {
            // 两级调色：一条滑轨，两个节点一高一低。
            painter.line_segment([c + egui::vec2(-8.0, 5.0), c + egui::vec2(8.0, 5.0)], s);
            painter.circle_filled(c + egui::vec2(-3.5, 5.0), 2.2, color);
            painter.circle_filled(c + egui::vec2(3.5, 5.0), 2.2, color);
            painter.circle_stroke(c + egui::vec2(0.0, -4.0), 4.5, s);
        }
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
    lut: Option<&ycolor_color::lut::Lut>,
) -> Image {
    render_image_with(
        src,
        params,
        gpu,
        use_gpu,
        time,
        lut,
        ycolor_color::pipeline::Quality::Full,
    )
}

fn render_image_with(
    src: &Image,
    params: &GradeParams,
    gpu: &Option<Gpu>,
    use_gpu: bool,
    time: Option<f64>,
    lut: Option<&ycolor_color::lut::Lut>,
    quality: ycolor_color::pipeline::Quality,
) -> Image {
    let mut img = ycolor_color::geometry::render(src, &params.geometry);
    // 局部蒙版只有 CPU 管线支持（GPU 的 grade 不带逐帧时间窗），用到时强制走 CPU。
    let gpu_ok = use_gpu && params.local.is_empty();
    grade_image(&mut img, params, gpu, gpu_ok, time, quality);
    if let Some(lut) = lut {
        ycolor_color::lut::apply(&mut img, lut, params.lut.strength);
    }
    img
}

/// 多级调色的统一渲染：几何（工程级）→ 各调色节点（按顺序）→ 工程级调色 → LUT。
///
/// `clip_grades` 为空时等价于原来的单级路径（只跑工程参数）。
fn render_image_layered(
    src: &Image,
    clip_grades: &[(GradeParams, Option<f64>)],
    params: &GradeParams,
    gpu: &Option<Gpu>,
    use_gpu: bool,
    time: Option<f64>,
    lut: Option<&ycolor_color::lut::Lut>,
    quality: ycolor_color::pipeline::Quality,
) -> Image {
    // 几何只做一次：裁切/比例属于工程级，所有节点都在同一块画布上叠加。
    let mut img = ycolor_color::geometry::render(src, &params.geometry);
    for (g, gt) in clip_grades {
        let gpu_ok = use_gpu && g.local.is_empty();
        grade_image(&mut img, g, gpu, gpu_ok, *gt, quality);
    }
    // 工程级：几何已经在上面应用过，这里清零避免重复；LUT 统一最后套一次。
    let mut p = params.clone();
    p.geometry = Geometry::default();
    let gpu_ok = use_gpu && p.local.is_empty();
    grade_image(&mut img, &p, gpu, gpu_ok, time, quality);
    if let Some(lut) = lut {
        ycolor_color::lut::apply(&mut img, lut, params.lut.strength);
    }
    img
}

fn grade_image(
    img: &mut Image,
    params: &GradeParams,
    gpu: &Option<Gpu>,
    use_gpu: bool,
    time: Option<f64>,
    quality: ycolor_color::pipeline::Quality,
) {
    if use_gpu {
        if let Some(g) = gpu {
            if let Ok(result) = g.grade(img, params) {
                *img = result;
                return;
            }
        }
    }
    ycolor_color::apply_at_quality(img, params, time, quality);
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

/// 蒙版类型的显示名。
fn mask_kind_label(mask: &Mask) -> &'static str {
    match mask {
        Mask::Linear { .. } => "线性",
        Mask::Radial { .. } => "径向",
        Mask::Brush { .. } => "画笔",
        Mask::Raster { .. } => "栅格",
    }
}

/// 蒙版的归一化中心点（跟踪初始点）；栅格蒙版没有几何中心，返回 `None`。
fn mask_center(mask: &Mask) -> Option<(f32, f32)> {
    match mask {
        Mask::Linear { x0, y0, x1, y1, .. } => Some(((x0 + x1) * 0.5, (y0 + y1) * 0.5)),
        Mask::Radial { cx, cy, .. } => Some((*cx, *cy)),
        Mask::Brush { dabs, .. } if !dabs.is_empty() => {
            let n = dabs.len() as f32;
            Some((
                dabs.iter().map(|d| d.x).sum::<f32>() / n,
                dabs.iter().map(|d| d.y).sum::<f32>() / n,
            ))
        }
        _ => None,
    }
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
