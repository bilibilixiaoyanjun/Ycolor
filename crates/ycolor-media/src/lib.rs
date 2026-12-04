//! ycolor-media —— 视频素材的探测、解码与导出。
//!
//! 设计取舍：
//! - 不绑定 FFmpeg 库（避免交叉编译的麻烦），统一走命令行 + 管道；
//!   解码出来的裸 RGB 帧交给 `ycolor-color` 调色，再送回编码器。
//! - 时间轴 V1 是「单轨顺序拼接」：逐片段编码成临时 mp4，再用 concat 无损拼接。
//! - 每个片段都保证有音频流（无音轨时补静音），这样 concat 可以直接 `-c copy`。
//!
//! FFmpeg 可执行文件的查找顺序：`YCOLOR_FFMPEG_DIR` → 程序同级的 `tools/`
//! → 程序同级 → 源码树根 `tools/` → PATH。

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use ycolor_color::{ColorPipeline, Image, Transfer};
use serde_json::Value;

pub mod project;
pub mod text;
pub mod track;
pub use project::{Clip, Project, TextItem};

/// 素材基本信息。
#[derive(Clone, Debug, Default)]
pub struct MediaInfo {
    pub duration: f64,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
    pub has_audio: bool,
    /// 音频声道数（没有音轨时为 0）；导入时按声道分离音频轨要用。
    pub audio_channels: u32,
}

fn exe_name(tool: &str) -> String {
    if cfg!(windows) {
        format!("{tool}.exe")
    } else {
        tool.to_string()
    }
}

/// 解析 ffmpeg / ffprobe 的实际路径；找不到时返回裸名字，交给系统 PATH。
pub fn tool_path(tool: &str) -> PathBuf {
    let name = exe_name(tool);
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(dir) = std::env::var("YCOLOR_FFMPEG_DIR") {
        candidates.push(PathBuf::from(dir).join(&name));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("tools").join(&name));
            candidates.push(dir.join(&name));
        }
    }
    // 开发期：工作区根目录的 tools/（编译期路径，仅在源码树里有效）。
    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("tools")
            .join(&name),
    );

    for c in candidates {
        if c.is_file() {
            return c;
        }
    }
    PathBuf::from(name)
}

/// 是否找到了可用的 ffmpeg / ffprobe。
pub fn available() -> bool {
    tool_path("ffmpeg").is_file() && tool_path("ffprobe").is_file()
}

fn command(path: &Path) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(path);
    // Windows 发布版是 GUI 子系统，不加这个标志每次调用都会闪一下黑框。
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// 把子进程的 stderr 放到后台读取，避免管道写满导致死锁。
fn drain_stderr(child: &mut std::process::Child) -> Option<std::thread::JoinHandle<String>> {
    let stderr = child.stderr.take()?;
    Some(std::thread::spawn(move || {
        let mut s = String::new();
        let mut r = stderr;
        let _ = r.read_to_string(&mut s);
        s
    }))
}

fn stderr_tail(handle: Option<std::thread::JoinHandle<String>>) -> String {
    let text = handle.and_then(|h| h.join().ok()).unwrap_or_default();
    let tail: Vec<&str> = text.lines().rev().take(3).collect();
    tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
}

/// 读取素材一段区间的音频包络，用于时间轴波形。
///
/// 把区间内的音频解码成 4kHz 单声道，再按 `buckets` 分桶取每桶的（最小值, 最大值），
/// 幅度按 -1.0–1.0 归一。素材没有音轨时返回空表，调用方据此缓存「无波形」不再重试。
pub fn audio_peaks(
    path: &Path,
    start: f64,
    span: f64,
    buckets: usize,
) -> Result<Vec<(f32, f32)>, String> {
    if span <= 0.0 {
        return Ok(Vec::new());
    }
    let buckets = buckets.clamp(8, 8192);
    // 4kHz 足够画出包络：每秒 4000 个样本，60 秒也才 480KB。
    const RATE: u32 = 4000;
    let mut cmd = command(&tool_path("ffmpeg"));
    cmd.args(["-v", "error", "-ss", &format!("{start:.3}")])
        .args(["-t", &format!("{span:.3}")])
        .arg("-i")
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", &RATE.to_string()])
        .args(["-f", "s16le", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .stdin(Stdio::null());
    let mut child = cmd.spawn().map_err(|e| format!("无法启动音频解码：{e}"))?;
    let mut data = Vec::new();
    if let Some(mut out) = child.stdout.take() {
        out.read_to_end(&mut data)
            .map_err(|e| format!("读取音频失败：{e}"))?;
    }
    let _ = child.wait();
    let samples = data.len() / 2;
    if samples == 0 {
        return Ok(Vec::new());
    }

    let mut peaks = Vec::with_capacity(buckets);
    for b in 0..buckets {
        let i0 = b * samples / buckets;
        let i1 = ((b + 1) * samples / buckets).min(samples);
        if i0 >= i1 {
            peaks.push((0.0, 0.0));
            continue;
        }
        let (mut lo, mut hi) = (0.0f32, 0.0f32);
        for i in i0..i1 {
            let s = i16::from_le_bytes([data[i * 2], data[i * 2 + 1]]) as f32 / 32768.0;
            lo = lo.min(s);
            hi = hi.max(s);
        }
        peaks.push((lo, hi));
    }
    Ok(peaks)
}

/// 读取 FFprobe 的 JSON，得到时长 / 帧率 / 分辨率 / 是否有音轨。
pub fn probe(path: &Path) -> Result<MediaInfo, String> {
    let out = command(&tool_path("ffprobe"))
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("无法启动 ffprobe：{e}"))?;

    if !out.status.success() {
        return Err(format!(
            "ffprobe 解析失败：{}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let json: Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("ffprobe 输出无法解析：{e}"))?;

    let streams = json["streams"].as_array().cloned().unwrap_or_default();
    let video = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("video"));
    let audio = streams
        .iter()
        .find(|s| s["codec_type"].as_str() == Some("audio"));
    if video.is_none() && audio.is_none() {
        return Err("该文件没有音视频流".to_string());
    }

    // 纯音频素材没有视频流：宽高记 0，导入后只落在音频轨上。
    let width = video
        .and_then(|v| v["width"].as_u64())
        .unwrap_or(0) as u32;
    let height = video
        .and_then(|v| v["height"].as_u64())
        .unwrap_or(0) as u32;

    let fps = video
        .and_then(|v| {
            parse_rate(v["avg_frame_rate"].as_str().unwrap_or(""))
                .or_else(|| parse_rate(v["r_frame_rate"].as_str().unwrap_or("")))
        })
        .unwrap_or(30.0)
        .clamp(1.0, 240.0);

    let duration = video
        .and_then(|v| v["duration"].as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| audio.and_then(|a| a["duration"].as_str()).and_then(|s| s.parse::<f64>().ok()))
        .or_else(|| json["format"]["duration"].as_str().and_then(|s| s.parse::<f64>().ok()))
        .unwrap_or(0.0);

    let has_audio = audio.is_some();
    let audio_channels = audio
        .and_then(|a| a["channels"].as_u64())
        .unwrap_or(0)
        .min(8) as u32;

    Ok(MediaInfo {
        duration,
        fps,
        width,
        height,
        has_audio,
        audio_channels,
    })
}

/// "30000/1001" -> 29.97
fn parse_rate(s: &str) -> Option<f64> {
    let (num, den) = s.split_once('/')?;
    let n: f64 = num.parse().ok()?;
    let d: f64 = den.parse().ok()?;
    if d == 0.0 || n == 0.0 {
        None
    } else {
        Some(n / d)
    }
}

/// 按长边等比缩放后的尺寸（偶数，编码器要求）。
pub fn preview_size(width: u32, height: u32, longest: u32) -> (u32, u32) {
    let longest = longest.max(2);
    let (w, h) = if width.max(height) > longest {
        let scale = longest as f64 / width.max(height) as f64;
        (
            (width as f64 * scale).round() as u32,
            (height as f64 * scale).round() as u32,
        )
    } else {
        (width, height)
    };
    (w.max(2) & !1, h.max(2) & !1)
}

/// 拼一条「缩放到目标尺寸并转 RGB24」的 FFmpeg 滤镜链。
///
/// 一律按等比缩放 + 补边（`force_original_aspect_ratio=decrease` + `pad`），
/// 这样竖拍素材的旋转元数据、非标准宽高比都不会被拉伸变形。
/// `high_quality` 为假（播放路径）时按缩放比例选滤波器：轻微缩放用双线性，
/// 大幅缩小（4K → 1080p）用双三次，避免双线性跳采样带来的摩尔纹和软糊。
fn scale_chain(source: (u32, u32), target: (u32, u32), high_quality: bool) -> String {
    let (w, h) = (target.0.max(2), target.1.max(2));
    if high_quality {
        return format!(
            "scale={w}:{h}:force_original_aspect_ratio=decrease:flags=+accurate_rnd+full_chroma_int,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=rgb24"
        );
    }
    let factor = (source.0 as f64 / w as f64).max(source.1 as f64 / h as f64);
    let flags = if factor >= 1.5 { "bicubic" } else { "bilinear" };
    format!(
        "scale={w}:{h}:force_original_aspect_ratio=decrease:flags={flags},pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=rgb24"
    )
}

/// 解码指定时间点的单帧（用于拖动播放头、导出封面等）。
pub fn frame_at(path: &Path, time_s: f64, size: (u32, u32)) -> Result<Image, String> {
    let (w, h) = (size.0.max(2), size.1.max(2));
    let out = command(&tool_path("ffmpeg"))
        .args(["-v", "error", "-ss", &format!("{time_s:.3}")])
        .arg("-i")
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &format!("scale={w}:{h}:flags=+accurate_rnd+full_chroma_int,format=rgb24"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
        .map_err(|e| format!("无法启动 ffmpeg：{e}"))?;

    if !out.status.success() {
        return Err(format!(
            "解码失败：{}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let need = w as usize * h as usize * 3;
    if out.stdout.len() < need {
        return Err("解码结果不完整".to_string());
    }
    Ok(Image::from_rgb8(
        &out.stdout[..need],
        w as usize,
        h as usize,
        Transfer::Srgb,
    ))
}

/// [`decode_clip`] 被取消时返回的错误文本（调用方据此静默丢弃，不当成故障上报）。
pub const DECODE_CANCELLED: &str = "已取消";

/// 一次性把某个片段解码成低分辨率 RGB8 帧序列（时间轴预览缓存用）。
///
/// `progress` 收到 0–1 的进度；帧数上限由调用方通过 `fps` 控制。
/// `cancel` 置位时立刻杀掉 FFmpeg 并返回 [`DECODE_CANCELLED`]：
/// 缓存解码是后台活，用户一开播就得让出 CPU，否则播放流会被压到源帧率以下。
pub fn decode_clip(
    path: &Path,
    in_s: f64,
    out_s: f64,
    size: (u32, u32),
    source: (u32, u32),
    fps: f64,
    cancel: &AtomicBool,
    mut progress: impl FnMut(f32),
) -> Result<Vec<Vec<u8>>, String> {
    let (w, h) = (size.0.max(2), size.1.max(2));
    let dur = (out_s - in_s).max(0.01);
    let expected = ((dur * fps).ceil() as usize).max(1);

    let mut cmd = command(&tool_path("ffmpeg"));
    // 预览缓存是后台活：降到低于普通优先级，别和播放中的解码抢 CPU
    //（两者同时解码 1080p60 时，播放流会掉到 40fps 左右，画面就补不上了）。
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
        cmd.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
    }
    let mut child = cmd
        .args(["-v", "error", "-ss", &format!("{in_s:.3}")])
        .arg("-i")
        .arg(path)
        .args([
            "-t",
            &format!("{dur:.3}"),
            "-vf",
            &scale_chain(source, (w, h), true),
            "-r",
            &format!("{fps}"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("无法启动 ffmpeg：{e}"))?;

    let errs = drain_stderr(&mut child);
    let mut stdout = child.stdout.take().ok_or("无法读取 ffmpeg 输出")?;

    let frame_bytes = w as usize * h as usize * 3;
    let mut frames: Vec<Vec<u8>> = Vec::with_capacity(expected);
    let mut buf = vec![0u8; frame_bytes];
    loop {
        // 必须在阻塞读之前检查：取消后立刻杀掉子进程，不再等下一帧。
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(DECODE_CANCELLED.to_string());
        }
        let n = read_full(&mut stdout, &mut buf).map_err(|e| format!("读取解码数据失败：{e}"))?;
        // 只接受完整帧，尾部残帧丢弃。
        if n < frame_bytes {
            break;
        }
        frames.push(buf.clone());
        if frames.len() % 4 == 0 {
            progress((frames.len() as f32 / expected as f32).min(0.99));
        }
    }

    let status = child.wait().map_err(|e| e.to_string())?;
    let tail = stderr_tail(errs);
    if !status.success() {
        return Err(format!("解码失败：{tail}"));
    }
    if frames.is_empty() {
        return Err(format!("没有解码出画面：{tail}"));
    }
    progress(1.0);
    Ok(frames)
}

/// 播放用的流式解码器：按输出帧率顺序吐出 RGB 帧，内存里只留管道缓冲，
/// 不像 [`decode_clip`] 那样把整段都攒在内存里。
///
/// 统一走软解：实测 d3d11va 硬解要多一次显存回读，4K 预览反而明显慢于软解。
pub struct StreamDecoder {
    child: std::process::Child,
    stdout: std::process::ChildStdout,
    frame_bytes: usize,
}

impl StreamDecoder {
    pub fn open(
        path: &Path,
        in_s: f64,
        out_s: f64,
        size: (u32, u32),
        source: (u32, u32),
        fps: f64,
        speed: f64,
    ) -> Result<Self, String> {
        let (w, h) = (size.0.max(2), size.1.max(2));
        let dur = (out_s - in_s).max(0.01);
        let speed = speed.clamp(0.05, 8.0);
        // `-t` 限的是滤镜后的输出时长：setpts 会把慢放素材拉长 1/speed 倍，
        // 仍按源时长截断就会只播到 dur×speed 那么长，之后整条流提前结束、
        // 播放器反复重开 ffmpeg，慢放/升格看起来就是一顿一顿。
        let out_dur = dur / speed;
        let mut cmd = command(&tool_path("ffmpeg"));
        cmd.args(["-v", "error"]);
        cmd.args(["-ss", &format!("{in_s:.3}")])
            .arg("-i")
            .arg(path)
            .args(["-t", &format!("{out_dur:.3}")])
            .args([
                "-vf",
                // 播放路径按缩放比例选滤波：轻微缩放用双线性（1080p→720p
                // 实测吞吐 118fps→89fps 的差异来自高质量缩放，双线性足够），
                // 大幅缩小用双三次；始终等比缩放 + 补边，避免拉伸。
                // 速度不是 1 时用 setpts 重排时间戳，输出仍按固定帧率吐帧。
                &format!(
                    "{}{}",
                    scale_chain(source, (w, h), false),
                    if (speed - 1.0).abs() > 1e-3 {
                        format!(",setpts=PTS/{speed:.6}")
                    } else {
                        String::new()
                    }
                ),
            ])
            .args(["-r", &format!("{fps:.6}")])
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| format!("无法启动 ffmpeg：{e}"))?;
        // stderr 必须有人读，否则日志写满管道会把 ffmpeg 卡死。
        let _errs = drain_stderr(&mut child);
        let stdout = child.stdout.take().ok_or("无法读取 ffmpeg 输出")?;
        Ok(Self {
            child,
            stdout,
            frame_bytes: w as usize * h as usize * 3,
        })
    }

    /// 读下一帧；`Ok(None)` 表示到头（或硬解失败提前退出）。
    pub fn read_frame(&mut self) -> Result<Option<Vec<u8>>, String> {
        let mut buf = vec![0u8; self.frame_bytes];
        match read_full(&mut self.stdout, &mut buf) {
            Ok(n) if n == self.frame_bytes => Ok(Some(buf)),
            Ok(_) => Ok(None),
            Err(e) => Err(format!("读取解码数据失败：{e}")),
        }
    }
}

impl Drop for StreamDecoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// 视频编码器。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    H264,
    H265,
    /// Apple ProRes 422 HQ（10 位 4:2:2，后期交换格式，体积大但几乎无损于 10 位中间片）。
    ProRes,
    /// Apple ProRes 4444（12 位 4:4:4，保留最多色彩细节，适合继续合成/抠像）。
    ProRes4444,
    /// Avid DNxHR HQX（10 位 4:2:2，Avid 生态的中间片格式）。
    DnxHr,
    /// AV1（SVT-AV1 软件编码）：开源免专利费，同画质比 H.265 再小 20–30%。
    Av1,
}

impl Codec {
    pub fn name(self) -> &'static str {
        match self {
            Codec::H264 => "libx264",
            Codec::H265 => "libx265",
            Codec::ProRes | Codec::ProRes4444 => "prores_ks",
            Codec::DnxHr => "dnxhd",
            Codec::Av1 => "libsvtav1",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Codec::H264 => "H.264",
            Codec::H265 => "H.265 / HEVC",
            Codec::ProRes => "ProRes 422 HQ",
            Codec::ProRes4444 => "ProRes 4444",
            Codec::DnxHr => "DNxHR HQX",
            Codec::Av1 => "AV1（SVT-AV1）",
        }
    }

    pub fn is_prores(self) -> bool {
        matches!(self, Codec::ProRes | Codec::ProRes4444)
    }

    /// 必须用 MOV 封装的编码器（ProRes / DNxHR 都是 QuickTime 生态的中间片）。
    pub fn needs_mov(self) -> bool {
        self.is_prores() || self == Codec::DnxHr
    }
}

/// 编码像素格式：色度采样 + 位深。
///
/// 4:2:0 8 位兼容性最好；4:2:0 10 位明显减少色带；
/// 4:2:2 / 4:4:4 10 位保留更多彩色细节，适合继续后期调色。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Yuv420p,
    Yuv420p10,
    Yuv422p10,
    Yuv444p10,
    /// 12 位 4:2:2：DNxHR HQX / HEVC 的 12 位档次，暗部与渐变最不容易出色带。
    Yuv422p12,
}

impl PixelFormat {
    /// ffmpeg 的像素格式名。
    pub fn name(self) -> &'static str {
        match self {
            PixelFormat::Yuv420p => "yuv420p",
            PixelFormat::Yuv420p10 => "yuv420p10le",
            PixelFormat::Yuv422p10 => "yuv422p10le",
            PixelFormat::Yuv444p10 => "yuv444p10le",
            PixelFormat::Yuv422p12 => "yuv422p12le",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PixelFormat::Yuv420p => "4:2:0 8 位",
            PixelFormat::Yuv420p10 => "4:2:0 10 位",
            PixelFormat::Yuv422p10 => "4:2:2 10 位",
            PixelFormat::Yuv444p10 => "4:4:4 10 位",
            PixelFormat::Yuv422p12 => "4:2:2 12 位",
        }
    }

    pub fn depth10(self) -> bool {
        self != PixelFormat::Yuv420p
    }

    pub fn chroma444(self) -> bool {
        self == PixelFormat::Yuv444p10
    }

    /// 该编码器是否支持这个像素格式。
    pub fn supported_by(self, codec: Codec) -> bool {
        match codec {
            Codec::H264 => self == PixelFormat::Yuv420p,
            Codec::H265 => matches!(
                self,
                PixelFormat::Yuv420p10
                    | PixelFormat::Yuv422p10
                    | PixelFormat::Yuv444p10
                    | PixelFormat::Yuv422p12
            ),
            Codec::ProRes => self == PixelFormat::Yuv422p10,
            Codec::ProRes4444 => self == PixelFormat::Yuv444p10,
            // DNxHR HQX 在 ffmpeg 里实际落盘是 10 位 4:2:2（12 位会被静默降档）。
            Codec::DnxHr => self == PixelFormat::Yuv422p10,
            // SVT-AV1 支持 8/10 位 4:2:0 与 4:4:4；4:2:2 / 12 位不开放。
            Codec::Av1 => matches!(
                self,
                PixelFormat::Yuv420p | PixelFormat::Yuv420p10 | PixelFormat::Yuv444p10
            ),
        }
    }
}

/// 导出色彩空间：决定写入文件的 primaries / transfer / matrix 标记。
///
/// 不只写标记：导出前会在 sRGB 参考基础上做真实的色域转换（P3/Rec.2020），
/// 否则播放器按标记解释时颜色会被拉偏。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSpace {
    Rec709,
    DisplayP3,
    Rec2020,
}

impl ColorSpace {
    pub fn label(self) -> &'static str {
        match self {
            ColorSpace::Rec709 => "Rec.709",
            ColorSpace::DisplayP3 => "P3-D65",
            ColorSpace::Rec2020 => "Rec.2020",
        }
    }

    /// ffmpeg `-color_primaries`
    pub fn primaries(self) -> &'static str {
        match self {
            ColorSpace::Rec709 => "bt709",
            ColorSpace::DisplayP3 => "smpte432",
            ColorSpace::Rec2020 => "bt2020",
        }
    }

    /// ffmpeg `-color_trc`（显示参考 SDR：P3 沿用 bt709 曲线，Rec.2020 用 10 位 OETF）。
    pub fn transfer(self) -> &'static str {
        match self {
            ColorSpace::Rec709 => "bt709",
            ColorSpace::DisplayP3 => "bt709",
            ColorSpace::Rec2020 => "bt2020-10",
        }
    }

    /// ffmpeg `-colorspace`（YCbCr 矩阵系数）。
    pub fn matrix(self) -> &'static str {
        match self {
            ColorSpace::Rec709 => "bt709",
            ColorSpace::DisplayP3 => "bt709",
            ColorSpace::Rec2020 => "bt2020nc",
        }
    }
}

/// 导出亮度范围：limited（tv，16–235）或 full（pc，0–255）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorRange {
    Limited,
    Full,
}

impl ColorRange {
    pub fn label(self) -> &'static str {
        match self {
            ColorRange::Limited => "限制范围",
            ColorRange::Full => "全范围",
        }
    }

    /// ffmpeg 的取值范围名。
    pub fn ffmpeg(self) -> &'static str {
        match self {
            ColorRange::Limited => "tv",
            ColorRange::Full => "pc",
        }
    }
}

/// 封装格式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Mp4,
    Mkv,
    /// QuickTime MOV：ProRes 的标准封装。
    Mov,
}

impl Container {
    pub fn ext(self) -> &'static str {
        match self {
            Container::Mp4 => "mp4",
            Container::Mkv => "mkv",
            Container::Mov => "mov",
        }
    }

    /// 该封装是否用 QuickTime 系（moov 前置 / hvc1 标签）。
    pub fn is_quicktime(self) -> bool {
        matches!(self, Container::Mp4 | Container::Mov)
    }
}

/// 音频处理方式。无损优先：MKV 用 FLAC、MP4 用 ALAC，都是数字无损。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioMode {
    Lossless,
    /// AAC，参数为码率（kbps）。
    Aac(u32),
    Mute,
}

impl AudioMode {
    pub fn label(self) -> String {
        match self {
            AudioMode::Lossless => "无损（ALAC / FLAC）".to_string(),
            AudioMode::Aac(k) => format!("AAC {k}k"),
            AudioMode::Mute => "静音".to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speed {
    Ultra,
    Fast,
    Medium,
    Slow,
}

impl Speed {
    pub fn preset(self) -> &'static str {
        match self {
            Speed::Ultra => "ultrafast",
            Speed::Fast => "veryfast",
            Speed::Medium => "medium",
            Speed::Slow => "slow",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Speed::Ultra => "极快",
            Speed::Fast => "快",
            Speed::Medium => "中",
            Speed::Slow => "慢（体积最小）",
        }
    }
}

/// 码率控制方式：决定「画质怎么换体积」。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateMode {
    /// 恒定质量（CRF）：画质固定，体积随画面复杂度浮动。
    Crf,
    /// 平均码率（ABR，单遍）：按目标码率分配，体积最接近目标，画质波动略大。
    Abr,
    /// 可变码率（VBR）：目标码率附近允许较大浮动，复杂画面多给码率，同体积下画质更均匀。
    Vbr,
    /// 恒定码率（CBR）：码率几乎不浮动，适合直播/固定带宽，同码率画质通常最差。
    Cbr,
}

impl RateMode {
    pub fn label(self) -> &'static str {
        match self {
            RateMode::Crf => "CRF · 恒定质量",
            RateMode::Abr => "ABR · 平均码率",
            RateMode::Vbr => "VBR · 可变码率",
            RateMode::Cbr => "CBR · 恒定码率",
        }
    }

    /// 下拉菜单/提示里的说明。
    pub fn hint(self) -> &'static str {
        match self {
            RateMode::Crf => {
                "画质优先：固定质量档，体积随画面复杂度变化；同档位下复杂画面会明显更大"
            }
            RateMode::Abr => {
                "体积优先：单遍按目标码率分配，导出体积最接近目标值，画质会随画面复杂度波动"
            }
            RateMode::Vbr => {
                "平衡：在目标码率附近允许 ±50% 浮动，复杂镜头多给码率、简单镜头省码率，同体积下画质更均匀"
            }
            RateMode::Cbr => {
                "固定码率：码率几乎不变（±5%），适合直播/固定带宽；同码率下画质通常不如 ABR/VBR"
            }
        }
    }

    /// ProRes / DNxHR 等中间片不吃码率控制。
    pub fn needs_bitrate(self) -> bool {
        !matches!(self, RateMode::Crf)
    }
}

/// 导出参数。
#[derive(Clone, Debug)]
pub struct ExportSettings {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// 恒定质量，数值越小画质越高；0 等价于无损（与 lossless 一起使用）。
    pub crf: u32,
    /// 码率控制方式（CRF / ABR / VBR / CBR）。
    pub rate_mode: RateMode,
    /// 目标码率（kbps）：ABR / VBR / CBR 使用。
    pub target_kbps: u32,
    /// 无损：CRF 0 + 4:4:4，画面逐像素无损（体积很大）。
    pub lossless: bool,
    /// 编码像素格式（色度采样 + 位深）。
    pub pixel_format: PixelFormat,
    /// 输出色彩空间与范围标记（会做真实色域转换）。
    pub color_space: ColorSpace,
    pub color_range: ColorRange,
    pub codec: Codec,
    pub speed: Speed,
    pub container: Container,
    pub audio: AudioMode,
    /// 优先用显卡的硬件编码器（NVENC/QSV/AMF）；探测不到或无损/4:4:4 时自动回退 CPU。
    pub hardware: bool,
    /// 并行线程数（同时调色的帧数）；0 表示按逻辑核心数自动。
    pub threads: usize,
    /// 解码后先按归一化比例裁切，再缩放补边到输出尺寸（保证与预览一致）。
    pub crop: ycolor_color::geometry::Crop,
}

/// 导出画质档位：只映射到 CRF，码率上限由 [`ExportSettings::bitrate_cap`] 随 CRF 变化。
pub const QUALITY_PRESETS: [(&str, u32); 4] =
    [("极高", 16), ("高", 20), ("中", 23), ("低", 28)];

/// AV1（SVT-AV1）的画质档：CRF 0–63 的有效区间与 H.26x 完全不同，
/// 直接套用 16–28 会导出偏大的文件。
pub const AV1_QUALITY_PRESETS: [(&str, u32); 4] =
    [("极高", 24), ("高", 30), ("中", 35), ("低", 42)];

/// 按编码器取对应的画质档位表。
pub fn quality_presets(codec: Codec) -> &'static [(&'static str, u32)] {
    if codec == Codec::Av1 {
        &AV1_QUALITY_PRESETS
    } else {
        &QUALITY_PRESETS
    }
}

/// 当前 CRF 对应的档位名；自定义 CRF 返回 `None`。
pub fn quality_label(crf: u32) -> Option<&'static str> {
    QUALITY_PRESETS
        .iter()
        .find(|(_, c)| *c == crf)
        .map(|(n, _)| *n)
}

impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            fps: 30.0,
            crf: 20,
            rate_mode: RateMode::Crf,
            target_kbps: 12_000,
            lossless: false,
            pixel_format: PixelFormat::Yuv420p,
            color_space: ColorSpace::Rec709,
            color_range: ColorRange::Limited,
            codec: Codec::H264,
            speed: Speed::Fast,
            container: Container::Mp4,
            audio: AudioMode::Aac(192),
            hardware: true,
            threads: 0,
            crop: ycolor_color::geometry::Crop::default(),
        }
    }
}

impl ExportSettings {
    /// 拼出视频编码参数（含硬件编码、色彩标记与 4:4:4/无损开关）。
    ///
    /// `hw` 为已探测可用的硬件编码器名；为 `None` 时走 libx264/libx265。
    fn video_args(&self, hw: Option<&str>) -> Vec<String> {
        let cap = self.bitrate_cap();
        let pix = self.pix_fmt(hw);
        let mut a: Vec<String> = Vec::new();
        if self.codec.is_prores() {
            // ProRes 422 HQ = profile 3（4:2:2 10 位），4444 = profile 4444（4:4:4 10 位）：
            // 码率由编码器按画幅自动分配，不走 CRF / VBV，也没有 `-preset` 参数。
            a.extend([
                "-c:v".into(),
                "prores_ks".into(),
                "-profile:v".into(),
                if self.codec == Codec::ProRes4444 {
                    "4444".into()
                } else {
                    "3".into()
                },
            ]);
        }
        if self.codec == Codec::DnxHr {
            // DNxHR HQX：10/12 位 4:2:2，同样是码率固定的中间片格式。
            a.extend([
                "-c:v".into(),
                "dnxhd".into(),
                "-profile:v".into(),
                "dnxhr_hqx".into(),
            ]);
        }
        if !self.codec.needs_mov() {
            // 码率控制的公共参数：CRF 用像素率上限兜底，其余模式用用户给的目标码率。
            let target = (self.target_kbps as u64).saturating_mul(1000).max(200_000);
            let (br, maxr, buf) = match self.rate_mode {
                RateMode::Crf => (cap * 3 / 4, cap, cap / 3),
                // ABR：贴着目标码率走，体积最接近目标。
                RateMode::Abr => (target, target * 11 / 10, target),
                // VBR：允许更大的浮动，复杂镜头多给码率。
                RateMode::Vbr => (target, target * 3 / 2, target * 2),
                // CBR：上下限重合，几乎不浮动。
                RateMode::Cbr => (target, target, target / 2),
            };
            match hw {
            Some(name) if name.ends_with("_nvenc") => {
                a.extend([
                    "-c:v".into(),
                    name.into(),
                    "-preset".into(),
                    "p5".into(),
                    "-tune".into(),
                    "hq".into(),
                    // 空间自适应量化：平坦/暗部区域少分点码率就会出色块，开 AQ 后明显改善。
                    "-spatial-aq".into(),
                    "1".into(),
                    "-rc".into(),
                    if self.rate_mode == RateMode::Cbr {
                        "cbr".into()
                    } else {
                        "vbr".into()
                    },
                ]);
                // 纯 CQ（-cq + -b:v 0）会无视 maxrate，4K 短片能跑到上百 Mbps，
                // 只留作 CRF 模式的质量参考，码率始终由目标值兜住。
                if self.rate_mode == RateMode::Crf {
                    a.extend(["-cq".into(), format!("{}", self.crf)]);
                }
                a.extend([
                    "-b:v".into(),
                    format!("{br}"),
                    "-maxrate".into(),
                    format!("{maxr}"),
                    "-bufsize".into(),
                    format!("{buf}"),
                ]);
            }
            Some(name) if name.ends_with("_qsv") => {
                // ICQ（global_quality）模式会忽略 maxrate，实测能导出上百 Mbps 的巨文件，
                // 这里统一用目标码率控制，保证体积与预估一致。
                a.extend([
                    "-c:v".into(),
                    name.into(),
                    "-preset".into(),
                    "veryfast".into(),
                    "-b:v".into(),
                    format!("{br}"),
                    "-maxrate".into(),
                    format!("{maxr}"),
                    "-bufsize".into(),
                    format!("{buf}"),
                ]);
            }
            Some(name) if name.ends_with("_amf") => {
                // CQP 模式同样不受码率上限约束，改成峰值受限的 VBR / CBR。
                a.extend([
                    "-c:v".into(),
                    name.into(),
                    "-quality".into(),
                    "speed".into(),
                    "-rc".into(),
                    if self.rate_mode == RateMode::Cbr {
                        "cbr".into()
                    } else {
                        "vbr_peak".into()
                    },
                    "-b:v".into(),
                    format!("{br}"),
                    "-maxrate".into(),
                    format!("{maxr}"),
                    "-bufsize".into(),
                    format!("{buf}"),
                ]);
            }
            _ => {
                a.extend(["-c:v".into(), self.codec.name().into()]);
                if self.codec == Codec::Av1 {
                    // SVT-AV1 的 preset 是 0–13 的数字（越小越慢、画质越好），不认 veryfast 这类名字。
                    let p = match self.speed {
                        Speed::Ultra => 12,
                        Speed::Fast => 10,
                        Speed::Medium => 8,
                        Speed::Slow => 6,
                    };
                    a.extend(["-preset".into(), p.to_string()]);
                } else {
                    a.extend(["-preset".into(), self.speed.preset().into()]);
                }
                if self.lossless {
                    match self.codec {
                        Codec::H264 => a.extend(["-qp".into(), "0".into()]),
                        Codec::H265 => a.extend(["-x265-params".into(), "lossless=1".into()]),
                        _ => {}
                    }
                } else if self.rate_mode == RateMode::Crf {
                    a.extend(["-crf".into(), format!("{}", self.crf)]);
                    // 恒定质量不限制码率时，高分辨率/高帧率素材很容易导出成几百 MB，
                    // 这里按像素率给一个上限（VBV），画质不受影响的部分仍由 CRF 决定。
                    // VBV 缓冲留 0.5s：给太大时，几秒的短片段会把整块缓冲一次花掉，
                    // 实际体积远超预估（4K30 预估 15MB、实际 42MB）。
                    a.extend([
                        "-maxrate".into(),
                        format!("{cap}"),
                        "-bufsize".into(),
                        format!("{}", cap / 2),
                    ]);
                    // aq-mode=3：自动方差 AQ，向暗部/平坦区多分码率，压暗部色块与色带。
                    match self.codec {
                        Codec::H264 => a.extend([
                            "-x264-params".into(),
                            "aq-mode=3:aq-strength=1.0".into(),
                        ]),
                        Codec::H265 => {
                            a.extend(["-x265-params".into(), "aq-mode=3".into()])
                        }
                        _ => {}
                    }
                } else {
                    // ABR / VBR / CBR：直接按目标码率编码。
                    a.extend(["-b:v".into(), format!("{target}")]);
                    a.extend([
                        "-maxrate".into(),
                        format!("{maxr}"),
                        "-bufsize".into(),
                        format!("{buf}"),
                    ]);
                    if self.rate_mode == RateMode::Cbr {
                        a.extend(["-minrate".into(), format!("{target}")]);
                        // x264 的严格 CBR 需要 HRD 声明，否则播放器/推流端会按 VBR 处理。
                        if self.codec == Codec::H264 {
                            a.extend(["-x264-params".into(), "nal-hrd=cbr".into()]);
                        }
                    }
                }
            }
            }
        }
        a.extend(["-pix_fmt".into(), pix.into()]);
        // 10/12 位编码需要显式声明 profile，否则播放器可能按 8 位解读。
        if self.codec == Codec::H265 {
            match pix {
                "yuv420p10le" => a.extend(["-profile:v".into(), "main10".into()]),
                "yuv422p10le" => a.extend(["-profile:v".into(), "main422-10".into()]),
                "yuv444p10le" => a.extend(["-profile:v".into(), "main444-10".into()]),
                "yuv422p12le" => a.extend(["-profile:v".into(), "main422-12".into()]),
                _ => {}
            }
        }
        // 色彩标记必须与像素数据一致：P3/Rec.2020 在编码前已经做过真实色域转换，
        // 这里写的是转换后的目标空间，播放器才能按正确原色/传递函数解释。
        a.extend([
            "-colorspace".into(),
            self.color_space.matrix().into(),
            "-color_primaries".into(),
            self.color_space.primaries().into(),
            "-color_trc".into(),
            self.color_space.transfer().into(),
            "-color_range".into(),
            self.color_range.ffmpeg().into(),
        ]);
        if self.container.is_quicktime() {
            // hvc1 标签：Windows 自带的 HEVC 解码只认 hvc1，默认的 hev1 会无法预览。
            if self.codec == Codec::H265 {
                a.extend(["-tag:v".into(), "hvc1".into()]);
            }
            a.extend(["-movflags".into(), "+faststart".into()]);
        }
        a
    }

    fn audio_args(&self, container: Container) -> Vec<String> {
        match self.audio {
            AudioMode::Lossless => {
                if container == Container::Mkv {
                    vec!["-c:a".into(), "flac".into()]
                } else {
                    vec!["-c:a".into(), "alac".into()]
                }
            }
            AudioMode::Aac(kbps) => vec![
                "-c:a".into(),
                "aac".into(),
                // 192k 立体声已经是透明档：主流剪辑软件的默认值，
                // 320k 只是徒增体积（一分钟多占约 1MB）。
                "-b:a".into(),
                format!("{kbps}k"),
            ],
            AudioMode::Mute => vec!["-an".into()],
        }
    }

    /// 编码像素格式：ProRes / DNxHR 用各自固定的格式；无损固定 4:4:4；硬件编码只支持 4:2:0 8 位。
    fn pix_fmt(&self, hw: Option<&str>) -> &'static str {
        match self.codec {
            Codec::ProRes => "yuv422p10le",
            Codec::ProRes4444 => "yuv444p10le",
            Codec::DnxHr => "yuv422p10le",
            _ if hw.is_some() => "yuv420p",
            _ if self.lossless => "yuv444p",
            Codec::H264 => "yuv420p",
            Codec::H265 | Codec::Av1 => self.pixel_format.name(),
        }
    }

    /// 编码前的 RGB→YUV 滤镜：把 sRGB 参考帧转到目标色彩空间/范围。
    ///
    /// Rec.709 + 限制范围是兼容路径，继续用 `scale`（已大量验证）；
    /// 其它空间用 `colorspace` 滤镜做真实的原色转换与传递函数重编码。
    fn encode_filter(&self, pix: &str) -> String {
        // ProRes 的 MOV 封装按帧属性写 colr，必须走 colorspace 滤镜让帧带上完整标记；
        // Rec.709 + 限制范围仍用已验证的 scale 路径。
        if self.color_space == ColorSpace::Rec709
            && self.color_range == ColorRange::Limited
            && !self.codec.needs_mov()
        {
            return format!(
                "scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format={pix}"
            );
        }
        // colorspace 滤镜的 format 选项只认短名（yuv422p10 而不是 yuv422p10le）。
        let out_fmt = match pix {
            "yuv420p10le" => "yuv420p10",
            "yuv422p10le" => "yuv422p10",
            "yuv444p10le" => "yuv444p10",
            "yuv422p12le" => "yuv422p12",
            _ => pix,
        };
        // 先把 RGB 转成 10 位 4:4:4 YUV，再让 colorspace 在 YUV 域做原色/传递函数转换：
        // 该滤镜直接吃 RGB 时结果不对，YUV 输入下与标准矩阵的误差小于 1 个 8bit 台阶。
        format!(
            "scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv444p10le,\
colorspace=ispace=bt709:iprimaries=bt709:itrc=iec61966-2-1:irange=tv:space={}:primaries={}:trc={}:range={}:format={out_fmt}",
            self.color_space.matrix(),
            self.color_space.primaries(),
            self.color_space.transfer(),
            self.color_range.ffmpeg()
        )
    }

    /// 编码器的输入像素格式：10/12 位输出用 16 位 RGB 送帧，避免调色结果先被压回 8 位。
    fn input_pix(&self, pix: &str) -> &'static str {
        if pix.ends_with("10le") || pix.ends_with("12le") {
            "rgb48le"
        } else {
            "rgb24"
        }
    }

    /// 码率上限（bit/s）：按画质档位取系数，限制在 8–120 Mbps。
    ///
    /// 上限只兜住极端情况（高噪声/强压缩需求），正常画面仍由 CRF 决定码率；
    /// 系数按主流剪辑软件的实测值校准：1080p30「高」≈ 8 Mbps，
    /// 避免 CRF 在噪声/运动画面上把码率顶到十几 Mbps 导致体积成倍膨胀。
    pub fn bitrate_cap(&self) -> u64 {
        let mut bpp = match self.crf {
            0..=17 => 0.22,
            18..=20 => 0.13,
            21..=24 => 0.085,
            _ => 0.055,
        };
        if self.pixel_format.chroma444() {
            bpp *= 1.5;
        }
        if self.pixel_format.depth10() {
            bpp *= 1.25;
        }
        // HEVC 同画质的码率约为 H.264 的 60–70%，把上限按效率折算，
        // 否则选 H.265 反而因为上限太高而导出更大的文件。
        if self.codec == Codec::H265 {
            bpp *= 0.65;
        }
        // AV1 比 HEVC 再省 20–30%。
        if self.codec == Codec::Av1 {
            bpp *= 0.5;
        }
        let raw = self.width as f64 * self.height as f64 * self.fps * bpp;
        (raw as u64).clamp(8_000_000, 120_000_000)
    }

    /// 按码率上限粗估的导出体积（字节）；无损模式无法估算，返回 0。
    pub fn estimated_max_bytes(&self, seconds: f64) -> u64 {
        if self.lossless {
            return 0;
        }
        let audio = match self.audio {
            AudioMode::Mute => 0,
            AudioMode::Aac(kbps) => kbps as u64 * 1000,
            AudioMode::Lossless => 1_000_000,
        };
        if self.codec.needs_mov() {
            // 中间片的码率基本固定，按编码器档位的 bit/像素估算体积。
            let bpp = match self.codec {
                // ProRes 422 HQ ≈ 3.4 bit/像素（1080p30 ≈ 220 Mbps）。
                Codec::ProRes => 3.4,
                // ProRes 4444 保留 4:4:4 色度，约是 422 HQ 的 1.6 倍。
                Codec::ProRes4444 => 5.4,
                // DNxHR HQX（4:2:2 10/12 位）约 4 bit/像素。
                _ => 4.0,
            };
            let video = self.width as f64 * self.height as f64 * self.fps * bpp;
            return ((video + audio as f64) * seconds.max(0.0) / 8.0) as u64;
        }
        // ABR / VBR / CBR 按目标码率估算，误差比 CRF 的 bpp 估算小得多。
        if self.rate_mode.needs_bitrate() {
            let bps = (self.target_kbps as f64).max(200.0) * 1000.0;
            let video = bps * seconds.max(0.0);
            return ((video + audio as f64 * seconds.max(0.0)) / 8.0) as u64;
        }
        // 硬件路径的目标码率约为上限的 3/4，软件 CRF 多数素材也不会顶满；
        // 再加上与编码参数一致的 0.5s VBV 缓冲，避免短片段预估明显偏低。
        let cap = self.bitrate_cap() as f64;
        let video = cap * 0.75 * seconds.max(0.0) + cap * 0.5;
        ((video + audio as f64 * seconds.max(0.0)) / 8.0) as u64
    }

    /// 解码端裁切滤镜（无裁切时为空串）。
    fn crop_filter(&self) -> String {
        let c = self.crop.clamped();
        if c.is_identity() {
            return String::new();
        }
        let kw = (1.0 - c.left - c.right).max(0.02);
        let kh = (1.0 - c.top - c.bottom).max(0.02);
        format!(
            "crop=w=iw*{kw:.6}:h=ih*{kh:.6}:x=iw*{:.6}:y=ih*{:.6},",
            c.left, c.top
        )
    }
}

/// 按优先级探测可用的硬件编码器：NVIDIA → Intel → AMD。
///
/// 只检查编码器是否存在于 ffmpeg 构建里是不够的（驱动/显卡不匹配时初始化会失败），
/// 这里直接在目标分辨率上试编两帧黑场，成功才算可用。
fn pick_hw_encoder(codec: Codec, w: u32, h: u32) -> Option<&'static str> {
    let names: &[&'static str] = match codec {
        Codec::H264 => &["h264_nvenc", "h264_qsv", "h264_amf"],
        Codec::H265 => &["hevc_nvenc", "hevc_qsv", "hevc_amf"],
        Codec::Av1 => &["av1_nvenc", "av1_qsv", "av1_amf"],
        // ProRes / DNxHR 只有软件编码器。
        Codec::ProRes | Codec::ProRes4444 | Codec::DnxHr => &[],
    };
    names.iter().copied().find(|name| probe_encoder(name, w, h))
}

fn probe_encoder(name: &str, w: u32, h: u32) -> bool {
    command(&tool_path("ffmpeg"))
        .args([
            "-v", "error", "-f", "lavfi", "-i",
        ])
        .arg(format!("color=black:s={w}x{h}:r=30:d=0.2"))
        .args(["-frames:v", "2", "-c:v", name, "-pix_fmt", "yuv420p", "-f", "null", "-"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// 按片段的缩放/偏移与播放速度拼解码滤镜链。
///
/// 画布固定为导出尺寸：先等比适配画布，再乘片段缩放，超出画布就居中裁切、
/// 不足则补黑边；`offset` 是相对画布的归一化偏移，与预览里的拖动保持一致。
fn clip_video_chain(
    c: &Clip,
    crop: &str,
    w: u32,
    h: u32,
    speed: f64,
) -> String {
    let (cw, ch) = if c.width > 0 && c.height > 0 {
        (c.width as f64, c.height as f64)
    } else {
        (w as f64, h as f64)
    };
    let fit = (w as f64 / cw).min(h as f64 / ch);
    // 等比缩放 × 单轴拉伸：与预览的 `layer_rect` 完全一致。
    let (sx, sy) = c.scale_xy();
    let fw = (((cw * fit * sx).round() as u32).max(2)) & !1;
    let fh = (((ch * fit * sy).round() as u32).max(2)) & !1;
    let ox = (c.offset_x * w as f64).round() as i64;
    let oy = (c.offset_y * h as f64).round() as i64;
    let geom = if fw <= w && fh <= h {
        let px = ((w - fw) as i64 / 2 + ox).clamp(0, (w - fw) as i64);
        let py = ((h - fh) as i64 / 2 + oy).clamp(0, (h - fh) as i64);
        format!("scale={fw}:{fh}:flags=lanczos,pad={w}:{h}:{px}:{py}:color=black")
    } else {
        let cx = ((fw - w) as i64 / 2 - ox).clamp(0, (fw - w) as i64);
        let cy = ((fh - h) as i64 / 2 - oy).clamp(0, (fh - h) as i64);
        format!("scale={fw}:{fh}:flags=lanczos,crop={w}:{h}:{cx}:{cy}")
    };
    let mut chain = format!("{crop}{geom},setsar=1,format=rgb24");
    if (speed - 1.0).abs() > 1e-3 {
        chain.push_str(&format!(",setpts=PTS/{speed:.6}"));
    }
    chain
}

/// 图层内容在输出画布里的位置。
///
/// `full` 表示缩放后比画布大、已经按画布裁过，整帧都是内容；
/// 否则内容只占 `fw×fh`，左上角在 `(px, py)`，合成时不能把补的黑边盖到下层。
fn layer_content_rect(c: &Clip, w: u32, h: u32) -> (usize, usize, i64, i64, bool) {
    let (cw, ch) = if c.width > 0 && c.height > 0 {
        (c.width as f64, c.height as f64)
    } else {
        (w as f64, h as f64)
    };
    let fit = (w as f64 / cw).min(h as f64 / ch);
    let (sx, sy) = c.scale_xy();
    let fw = (((cw * fit * sx).round() as u32).max(2)) & !1;
    let fh = (((ch * fit * sy).round() as u32).max(2)) & !1;
    let ox = (c.offset_x * w as f64).round() as i64;
    let oy = (c.offset_y * h as f64).round() as i64;
    if fw <= w && fh <= h {
        let px = ((w - fw) as i64 / 2 + ox).clamp(0, (w - fw) as i64);
        let py = ((h - fh) as i64 / 2 + oy).clamp(0, (h - fh) as i64);
        (fw as usize, fh as usize, px, py, false)
    } else {
        (fw as usize, fh as usize, 0, 0, true)
    }
}

/// 把一层画面合成到画布：只拷内容矩形，补边区域保持透明（不遮住下层）。
///
/// `alpha` 小于 1 时按不透明度与下层做线性混合，用于画中画透明与淡入淡出。
fn composite_layer(
    canvas: &mut [u8],
    layer: &[u8],
    w: usize,
    h: usize,
    rect: (usize, usize, i64, i64, bool),
    alpha: f32,
) {
    let alpha = alpha.clamp(0.0, 1.0);
    if alpha <= 0.001 {
        return;
    }
    let (fw, fh, px, py, full) = rect;
    if full || (fw >= w && fh >= h) {
        let n = (w * h * 3).min(canvas.len()).min(layer.len());
        if alpha >= 0.999 {
            canvas[..n].copy_from_slice(&layer[..n]);
        } else {
            for i in 0..n {
                let dst = canvas[i] as f32;
                canvas[i] = (dst * (1.0 - alpha) + layer[i] as f32 * alpha)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
        return;
    }
    for y in 0..fh {
        let cy = py + y as i64;
        if cy < 0 || cy >= h as i64 {
            continue;
        }
        let x0 = px.max(0) as usize;
        let x1 = ((px + fw as i64).max(0) as usize).min(w);
        if x1 <= x0 {
            continue;
        }
        let row = cy as usize * w * 3;
        let dst = &mut canvas[row + x0 * 3..row + x1 * 3];
        let src = &layer[row + x0 * 3..row + x1 * 3];
        if alpha >= 0.999 {
            dst.copy_from_slice(src);
        } else {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d = (*d as f32 * (1.0 - alpha) + *s as f32 * alpha)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// 单层画面按不透明度压暗到黑底上（等价于把整层与黑场混合）。
fn fade_rgb_over_black(rgb: &mut [u8], alpha: f32) {
    let alpha = alpha.clamp(0.0, 1.0);
    if alpha >= 0.999 {
        return;
    }
    for v in rgb.iter_mut() {
        *v = (*v as f32 * alpha).round().clamp(0.0, 255.0) as u8;
    }
}

/// 10 位 RGB 帧的淡入淡出：在 16 位端口上相乘，避免先压回 8 位。
fn fade_rgb16_over_black(px: &mut [u16], alpha: f32) {
    let alpha = alpha.clamp(0.0, 1.0);
    if alpha >= 0.999 {
        return;
    }
    for v in px.iter_mut() {
        *v = (*v as f32 * alpha).round().clamp(0.0, 65535.0) as u16;
    }
}

/// `atempo` 单次只支持 0.5–2.0，用多级串联覆盖 0.25–4.0。
fn atempo_chain(speed: f64) -> String {
    let mut left = speed.clamp(0.05, 16.0);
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

/// 导出时的一路音频：某个片段落在当前区段里的那一段。
struct AudioSrc {
    path: String,
    /// 素材入点（秒）。
    ss: f64,
    /// 素材时长（秒，已按速度换算）。
    span: f64,
    speed: f64,
    volume: f32,
    /// 只取第几个声道（按声道分离出来的音频片段用）。
    channel: Option<u32>,
    fade_in: f64,
    fade_out_st: f64,
    fade_out_d: f64,
}

/// 收集一个区段里要混进成片的音频：顶层视频自带的音轨 + 所有音频轨片段。
fn collect_audio_sources(
    project: &Project,
    seg_start: f64,
    seg_end: f64,
    top: Option<&Clip>,
) -> Vec<AudioSrc> {
    let dur = (seg_end - seg_start).max(0.0);
    let mut out = Vec::new();
    if let Some(c) = top {
        let vol = if c.muted { 0.0 } else { c.volume };
        if c.has_audio && vol > 0.001 && dur > 0.01 {
            let local0 = (seg_start - c.start_s).max(0.0);
            let speed = c.speed.clamp(0.05, 8.0);
            let fade_out = c.fade_out_s.clamp(0.0, c.duration());
            let out_st = (c.duration() - fade_out - local0).max(0.0);
            out.push(AudioSrc {
                path: c.path.clone(),
                ss: c.source_time(local0),
                span: dur * speed,
                speed,
                volume: vol,
                channel: None,
                fade_in: (c.fade_in_s - local0).max(0.0),
                fade_out_st: out_st,
                fade_out_d: (c.duration() - (local0 + out_st)).max(0.0),
            });
        }
    }
    for c in &project.clips {
        if !c.is_audio() || c.muted || c.volume <= 0.001 {
            continue;
        }
        // 整条音频轨静音时不参与混音。
        if project.track_muted(crate::project::MediaKind::Audio, c.track) {
            continue;
        }
        let s = seg_start.max(c.start_s);
        let e = seg_end.min(c.end_s());
        if e - s <= 0.01 {
            continue;
        }
        let local0 = s - c.start_s;
        let speed = c.speed.clamp(0.05, 8.0);
        let fade_out = c.fade_out_s.clamp(0.0, c.duration());
        let out_st = (c.duration() - fade_out - local0).max(0.0);
        out.push(AudioSrc {
            path: c.path.clone(),
            ss: c.source_time(local0),
            span: (e - s) * speed,
            speed,
            volume: c.volume,
            channel: c.channel,
            fade_in: (c.fade_in_s - local0).max(0.0),
            fade_out_st: out_st,
            fade_out_d: (c.duration() - (local0 + out_st)).max(0.0),
        });
    }
    out
}

/// 单路音频的滤镜链（不含末尾补静音）。
fn audio_chain(s: &AudioSrc, dur: f64) -> String {
    let mut af: Vec<String> = Vec::new();
    if let Some(k) = s.channel {
        // 声道分离：把第 k 个声道铺到左右两声道，单独听/单独调。
        af.push(format!("pan=stereo|c0=c{k}|c1=c{k}"));
    }
    if (s.volume - 1.0).abs() > 1e-3 {
        af.push(format!("volume={:.4}", s.volume));
    }
    if (s.speed - 1.0).abs() > 1e-3 {
        af.push(atempo_chain(s.speed));
    }
    if s.fade_in > 0.01 {
        af.push(format!("afade=t=in:st=0:d={:.4}", s.fade_in));
    }
    if s.fade_out_d > 0.01 && s.fade_out_st < dur - 0.005 {
        af.push(format!(
            "afade=t=out:st={:.4}:d={:.4}",
            s.fade_out_st, s.fade_out_d
        ));
    }
    af.join(",")
}

/// 按时间轴导出整段视频。
///
/// `grade` 由调用方注入（CPU 或 GPU 实现），逐帧原地修改线性光图像；
/// 第二个参数是该帧在项目时间轴上的秒数，第三个是这一层对应的片段下标
/// （`None` 表示黑场；片段级蒙版要用它取参数）。
pub fn export(
    project: &Project,
    out: &Path,
    settings: &ExportSettings,
    grade: &(dyn Fn(&mut Image, f64, Option<usize>) + Sync),
    progress: &mut dyn FnMut(f32, String),
) -> Result<(), String> {
    if project.clips.is_empty() {
        return Err("工程里还没有片段".to_string());
    }
    let w = (settings.width & !1).max(16);
    let h = (settings.height & !1).max(16);
    let fps = settings.fps.clamp(1.0, 240.0);

    // 显卡编码器只支持 4:2:0 8 位 + Rec.709 限制范围；无损/色深/色域/ProRes 必须走 CPU。
    let hw = if settings.hardware
        && !settings.lossless
        && !settings.codec.needs_mov()
        && settings.pixel_format == PixelFormat::Yuv420p
        && settings.color_space == ColorSpace::Rec709
        && settings.color_range == ColorRange::Limited
    {
        pick_hw_encoder(settings.codec, w, h)
    } else {
        None
    };
    let enc_label = hw.unwrap_or_else(|| settings.codec.name());

    let temp = TempDir::new("ycolor-export")?;
    // 按可见区段编码：区段内所有视频层从下到上合成，空隙补黑场；
    // 这样导出的画面与预览看到的完全一致。
    let segments = project.layer_segments();
    let total_frames: f64 = segments
        .iter()
        .map(|s| ((s.end - s.start) * fps).ceil().max(1.0))
        .sum();
    let mut done_frames = 0usize;
    let mut parts: Vec<PathBuf> = Vec::new();
    // 字幕渲染器：字体只解析一次，所有区段/线程共用。
    let text_renderer = crate::text::TextRenderer::new();

    for (index, seg) in segments.iter().enumerate() {
        let dur = seg.end - seg.start;
        if dur <= 0.01 {
            continue;
        }
        // 音频：顶层视频自带的音轨（未静音时）+ 音频轨上的片段（含按声道分离出来的）。
        // 画面按 `seg.layers` 从下到上合成。
        let clip = seg
            .layers
            .last()
            .and_then(|&i| project.clips.get(i))
            .filter(|c| c.duration() > 0.0);
        let audio_srcs = collect_audio_sources(project, seg.start, seg.end, clip);
        // 单层路径解码用的素材入点与速度（片段起点可能早于区段起点）。
        let src_in = clip
            .map(|c| c.source_time((seg.start - c.start_s).max(0.0)))
            .unwrap_or(0.0);
        let speed = clip.map_or(1.0, |c| c.speed.clamp(0.05, 8.0));
        // 单层路径的调色也带上顶层片段下标（片段级蒙版要用）。
        let top_index = clip.and(seg.layers.last().copied());
        let clip_start = seg.start;
        let part = temp
            .0
            .join(format!("part_{index:03}.{}", settings.container.ext()));

        // 线程数：0 = 全部逻辑核心；再按内存上限收一下（每线程最多约 4 帧在途）。
        let frame_bytes = w as usize * h as usize * 3;
        let requested = if settings.threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        } else {
            settings.threads
        };
        // 每个工作线程约 4 帧在途 + 一块线性光图像（4K 约 100MB）。
        // 预算给足一些，让工作线程数能铺满逻辑核：帧内已改成串行，
        // 并行全靠这些线程，线程数不够就会直接慢几倍。
        let mem_cap = (1536usize * 1024 * 1024) / (frame_bytes * 4);
        let workers = requested.clamp(1, 32).min(mem_cap.max(1));

        // 1) 编码器：从 stdin 吃裸 RGB 帧，音频直接从源文件按入出点裁。
        // 10 位输出时逐像素传 16 位 RGB（rgb48le），避免调色结果先被压回 8 位。
        let pix = settings.pix_fmt(hw);
        let in_pix = settings.input_pix(pix);
        let mut enc_args: Vec<String> = vec![
            "-y".into(),
            "-v".into(),
            "error".into(),
            "-f".into(),
            "rawvideo".into(),
            "-pix_fmt".into(),
            in_pix.into(),
            "-s".into(),
            format!("{w}x{h}"),
            "-r".into(),
            format!("{fps}"),
            "-i".into(),
            "-".into(),
        ];
        if audio_srcs.is_empty() {
            enc_args.extend([
                "-f".into(),
                "lavfi".into(),
                // 音轨比画面多留一点：极短分段里 `-shortest` 会按音频截断，
                // 音频若恰好等于分段时长，唯一的画面帧会被裁掉。
                "-t".into(),
                format!("{:.3}", dur + 0.2),
                "-i".into(),
                "anullsrc=channel_layout=stereo:sample_rate=48000".into(),
            ]);
        } else {
            for s in &audio_srcs {
                enc_args.extend([
                    "-ss".into(),
                    format!("{:.3}", s.ss),
                    "-t".into(),
                    format!("{:.3}", s.span),
                    "-i".into(),
                    s.path.clone(),
                ]);
            }
        }
        // 显式指定输入的 RGB 范围与矩阵，按所选色彩空间做真实色域转换，
        // 避免不同机器上自动选择 bt601 造成偏色。
        enc_args.extend([
            "-map".into(),
            "0:v:0".into(),
            "-vf".into(),
            settings.encode_filter(pix),
        ]);
        enc_args.extend(settings.video_args(hw));
        // 音频链：变速 / 音量 / 声道选择 / 淡入淡出；多路时再混音。
        if audio_srcs.is_empty() {
            enc_args.extend([
                "-map".into(),
                "1:a:0".into(),
                "-af".into(),
                "apad=pad_dur=0.2".into(),
            ]);
        } else if audio_srcs.len() == 1 {
            let chain = audio_chain(&audio_srcs[0], dur);
            enc_args.extend(["-map".into(), "1:a:0".into()]);
            enc_args.extend([
                "-af".into(),
                if chain.is_empty() {
                    "apad=pad_dur=0.2".to_string()
                } else {
                    format!("{chain},apad=pad_dur=0.2")
                },
            ]);
        } else {
            let mut fc = String::new();
            for (k, s) in audio_srcs.iter().enumerate() {
                let chain = audio_chain(s, dur);
                if chain.is_empty() {
                    fc.push_str(&format!("[{}:a]anull[a{k}];", k + 1));
                } else {
                    fc.push_str(&format!("[{}:a]{chain}[a{k}];", k + 1));
                }
            }
            let labels: String = (0..audio_srcs.len()).map(|k| format!("[a{k}]")).collect();
            fc.push_str(&format!(
                "{labels}amix=inputs={}:duration=longest:normalize=0,apad=pad_dur=0.2[aout]",
                audio_srcs.len()
            ));
            enc_args.extend(["-filter_complex".into(), fc, "-map".into(), "[aout]".into()]);
        }
        // 用户指定线程数时，同时限制软件编码器线程，避免和调色线程抢核心。
        if hw.is_none() && settings.threads > 0 {
            enc_args.extend(["-threads".into(), format!("{workers}")]);
        }
        enc_args.extend(settings.audio_args(settings.container));
        enc_args.extend([
            "-ar".into(),
            "48000".into(),
            "-ac".into(),
            "2".into(),
            "-shortest".into(),
            part.to_string_lossy().to_string(),
        ]);

        let mut enc = command(&tool_path("ffmpeg"))
            .args(&enc_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("无法启动编码器：{e}"))?;
        let enc_errs = drain_stderr(&mut enc);
        let mut enc_in = enc.stdin.take().ok_or("无法写入编码器")?;

        // 多层区段：每层一条解码流，逐帧调色后按轨道顺序合成到画布。
        // 单层/空段仍走下面的原路径，避免破坏已验证的导出性能。
        if seg.layers.len() > 1 {
            let color = project.params.color.for_export();
            let frame_count = ((dur * fps).ceil() as usize).max(1);
            let mut receivers = Vec::new();
            let mut readers = Vec::new();
            let mut decoders = Vec::new();
            let mut dec_errs = Vec::new();
            let mut metas = Vec::new();
            let mut layer_clips: Vec<&Clip> = Vec::new();

            for &li in &seg.layers {
                let Some(c) = project.clips.get(li) else {
                    continue;
                };
                let src_in = c.source_time((seg.start - c.start_s).max(0.0));
                let speed = c.speed.clamp(0.05, 8.0);
                let meta = layer_content_rect(c, w, h);
                let mut dec_cmd = command(&tool_path("ffmpeg"));
                dec_cmd.args(["-v", "error"]);
                dec_cmd.args(["-ss", &format!("{src_in:.3}")]);
                if settings.threads > 0 {
                    dec_cmd.args(["-threads", &format!("{workers}")]);
                }
                dec_cmd.arg("-i").arg(&c.path);
                if settings.threads > 0 {
                    dec_cmd.args(["-filter_threads", &format!("{workers}")]);
                }
                let crop = settings.crop_filter();
                let filter = clip_video_chain(c, &crop, w, h, speed);
                dec_cmd.args([
                    "-t",
                    &format!("{dur:.3}"),
                    "-an",
                    "-vf",
                    &filter,
                    "-r",
                    &format!("{fps}"),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ]);
                let mut child = dec_cmd
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|e| format!("无法启动第 {} 层解码器：{e}", li + 1))?;
                let err = drain_stderr(&mut child);
                let out = child.stdout.take().ok_or("无法读取解码器输出")?;
                let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(4);
                let handle = std::thread::spawn(move || -> std::io::Result<()> {
                    let mut out = out;
                    let mut buf = vec![0u8; frame_bytes];
                    loop {
                        let n = read_full(&mut out, &mut buf)?;
                        if n < frame_bytes {
                            break;
                        }
                        if tx.send(buf.clone()).is_err() {
                            break;
                        }
                    }
                    Ok(())
                });
                receivers.push(rx);
                readers.push(handle);
                decoders.push(child);
                dec_errs.push(err);
                metas.push(meta);
                layer_clips.push(c);
            }

            let pipe = ColorPipeline::new(&color);
            let mut canvas = vec![0u8; frame_bytes];
            let mut canvas16: Vec<u8> = Vec::new();
            let mut write_err: Option<String> = None;
            for n in 0..frame_count {
                canvas.fill(0);
                for (pos, rx) in receivers.iter().enumerate() {
                    // 某一层提前结束时保持黑场，不影响其它层继续合成。
                    if let Ok(buf) = rx.recv() {
                        let mut img = pipe.decode(&buf, w as usize, h as usize);
                        let t = seg.start + n as f64 / fps;
                        // 第三个参数是这一层对应的片段下标：片段级蒙版要用它取参数。
                        grade(&mut img, t, seg.layers.get(pos).copied());
                        let mut rgb = vec![0u8; frame_bytes];
                        pipe.to_rgb8(&mut img, &mut rgb);
                        let alpha = layer_clips
                            .get(pos)
                            .map(|c| c.opacity_at(t - c.start_s))
                            .unwrap_or(1.0);
                        composite_layer(
                            &mut canvas,
                            &rgb,
                            w as usize,
                            h as usize,
                            metas[pos],
                            alpha,
                        );
                    }
                }
                // 字幕/文字烧在合成结果上（多层时只烧一次，不会每层重复）。
                if !project.texts.is_empty() {
                    let t = seg.start + n as f64 / fps;
                    text_renderer.draw_u8(&mut canvas, w as usize, h as usize, &project.texts, t);
                }
                // 多层合成目前在 8 位画布上完成；10 位输出时扩到 16 位再送编码器，
                // 至少不会在编码入口再压一次位深。
                let frame: &[u8] = if in_pix == "rgb48le" {
                    canvas16.clear();
                    canvas16.reserve(frame_bytes * 2);
                    for &v in &canvas {
                        canvas16.extend_from_slice(&(v as u16 * 257).to_le_bytes());
                    }
                    &canvas16
                } else {
                    &canvas
                };
                if let Err(e) = enc_in.write_all(frame) {
                    write_err = Some(e.to_string());
                    break;
                }
                done_frames += 1;
                if done_frames % 2 == 0 {
                    let p = (done_frames as f32 / total_frames as f32).min(0.97);
                    progress(
                        p,
                        format!(
                            "合成区段 {}/{}（{} 层，{enc_label}）：{}/{} 帧",
                            index + 1,
                            segments.len(),
                            seg.layers.len(),
                            done_frames,
                            total_frames as usize
                        ),
                    );
                }
            }

            // 先丢接收端再等线程：避免解码器在满管道上永久阻塞。
            drop(receivers);
            drop(enc_in);
            for handle in readers {
                let _ = handle.join();
            }
            let mut dec_ok = true;
            let mut tails: Vec<String> = Vec::new();
            for (mut child, err) in decoders.into_iter().zip(dec_errs.into_iter()) {
                if !child.wait().map(|s| s.success()).unwrap_or(false) {
                    dec_ok = false;
                }
                let tail = stderr_tail(err);
                if !tail.is_empty() {
                    tails.push(tail);
                }
            }
            if let Some(e) = write_err {
                let _ = enc.kill();
                return Err(format!(
                    "写入编码器失败：{e}｜{}",
                    stderr_tail(enc_errs)
                ));
            }
            if !dec_ok {
                let _ = enc.kill();
                return Err(format!(
                    "区段 {} 多层解码失败：{}",
                    index + 1,
                    tails.join(" | ")
                ));
            }
            let enc_status = enc.wait().map_err(|e| e.to_string())?;
            if !enc_status.success() {
                return Err(format!(
                    "区段 {} 编码失败：{}",
                    index + 1,
                    stderr_tail(enc_errs)
                ));
            }
            if !part.is_file() {
                return Err(format!("区段 {} 没有产出文件", index + 1));
            }
            parts.push(part);
            continue;
        }

        // 2) 解码器：先裁切，再按输出规格等比缩放 + 补边，保证每帧都是 w×h。
        //    空隙区段没有素材，直接用 lavfi 的黑场当输入。
        let mut dec_cmd = command(&tool_path("ffmpeg"));
        dec_cmd.args(["-v", "error"]);
        let dec_filter = match clip {
            Some(c) => {
                dec_cmd.args(["-ss", &format!("{src_in:.3}")]);
                // 手动指定线程数时同时约束解码与滤镜线程，否则「4 线程」挡不住 ffmpeg 自己开满核。
                if settings.threads > 0 {
                    dec_cmd.args(["-threads", &format!("{workers}")]);
                }
                dec_cmd.arg("-i").arg(&c.path);
                if settings.threads > 0 {
                    dec_cmd.args(["-filter_threads", &format!("{workers}")]);
                }
                let crop = settings.crop_filter();
                clip_video_chain(c, &crop, w, h, speed)
            }
            None => {
                dec_cmd.args([
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("color=black:s={w}x{h}:r={fps}:d={dur:.3}"),
                ]);
                "setsar=1,format=rgb24".to_string()
            }
        };
        let mut dec = dec_cmd
            .args([
                "-t",
                &format!("{dur:.3}"),
                "-an",
                "-vf",
                &dec_filter,
                "-r",
                &format!("{fps}"),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("无法启动解码器：{e}"))?;
        let dec_errs = drain_stderr(&mut dec);
        let mut dec_out = dec.stdout.take().ok_or("无法读取解码器输出")?;

        // 3) 三段并行：读帧线程 → 调色线程池 → 主线程按序写编码器。
        let (raw_tx, raw_rx) = mpsc::sync_channel::<(usize, Vec<u8>)>(workers * 2);
        let (out_tx, out_rx) = mpsc::sync_channel::<(usize, Vec<u8>)>(workers * 2);
        let raw_rx = Arc::new(Mutex::new(raw_rx));

        let reader = std::thread::spawn(move || -> std::io::Result<usize> {
            let mut buf = vec![0u8; frame_bytes];
            let mut sent = 0usize;
            loop {
                let n = read_full(&mut dec_out, &mut buf)?;
                if n < frame_bytes {
                    break;
                }
                if raw_tx.send((sent, buf.clone())).is_err() {
                    break;
                }
                sent += 1;
            }
            Ok(sent)
        });

        // 每段素材都按用户选的输入空间解码；处理器不跨线程，所以每个工作线程自建一份。
        let color = project.params.color.for_export();
        let depth10 = in_pix == "rgb48le";
        // 淡入淡出/不透明度按时间轴时间求值；每个线程各持一份片段快照。
        let fade_clip = clip.cloned();
        let mut write_err: Option<String> = None;
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let rx = Arc::clone(&raw_rx);
                let tx = out_tx.clone();
                let color = color.clone();
                let fade_clip = fade_clip.clone();
                let texts: &[crate::project::TextItem] = &project.texts;
                let text_renderer = &text_renderer;
                scope.spawn(move || {
                    // 帧级已经并行，帧内再开 rayon 只会互相抢核。
                    ycolor_color::pipeline::set_thread_serial(true);
                    let pipe = ColorPipeline::new(&color);
                    let mut px16: Vec<u16> = Vec::new();
                    loop {
                        let Ok((frame_index, buf)) = rx.lock().unwrap().recv() else {
                            break;
                        };
                        let mut img = pipe.decode(&buf, w as usize, h as usize);
                        let t = (clip_start + frame_index as f64 / fps).min(clip_start + dur);
                        grade(&mut img, t, top_index);
                        let alpha = fade_clip
                            .as_ref()
                            .map(|c| c.opacity_at(t - c.start_s))
                            .unwrap_or(1.0);
                        let rgb = if depth10 {
                            pipe.to_rgb16(&mut img, &mut px16);
                            fade_rgb16_over_black(&mut px16, alpha);
                            let mut bytes = Vec::with_capacity(px16.len() * 2);
                            for v in &px16 {
                                bytes.extend_from_slice(&v.to_le_bytes());
                            }
                            // 字幕同样烧在 16 位帧上，避免高光边缘出现台阶。
                            if !texts.is_empty() {
                                text_renderer.draw_u16(&mut bytes, w as usize, h as usize, texts, t);
                            }
                            bytes
                        } else {
                            let mut rgb = vec![0u8; frame_bytes];
                            pipe.to_rgb8(&mut img, &mut rgb);
                            fade_rgb_over_black(&mut rgb, alpha);
                            if !texts.is_empty() {
                                text_renderer.draw_u8(&mut rgb, w as usize, h as usize, texts, t);
                            }
                            rgb
                        };
                        if tx.send((frame_index, rgb)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(out_tx);

            // 编码器要求帧序严格递增，这里用序号重排后再写。
            let mut pending: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
            let mut next = 0usize;
            while let Ok((frame_index, rgb)) = out_rx.recv() {
                // 编码器已出错时继续把队列排空，避免工作线程卡在发送上。
                if write_err.is_some() {
                    continue;
                }
                pending.insert(frame_index, rgb);
                while let Some(frame) = pending.remove(&next) {
                    if let Err(e) = enc_in.write_all(&frame) {
                        write_err = Some(e.to_string());
                        break;
                    }
                    next += 1;
                    done_frames += 1;
                    if done_frames % 2 == 0 {
                        let p = (done_frames as f32 / total_frames as f32).min(0.97);
                        progress(
                            p,
                            format!(
                                "编码区段 {}/{}（{enc_label}）：{}/{} 帧",
                                index + 1,
                                segments.len(),
                                done_frames,
                                total_frames as usize
                            ),
                        );
                    }
                }
            }
        });

        let sent = reader
            .join()
            .map_err(|_| "读帧线程异常退出".to_string())?
            .map_err(|e| format!("读取帧失败：{e}"))?;
        if let Some(e) = write_err {
            drop(enc_in);
            let _ = enc.kill();
            let tail = stderr_tail(enc_errs);
            return Err(format!("写入编码器失败：{e}｜{tail}"));
        }
        if sent == 0 {
            drop(enc_in);
            let _ = enc.kill();
            let tail = stderr_tail(enc_errs);
            return Err(format!("区段 {} 没有解码出画面：{tail}", index + 1));
        }

        drop(enc_in);
        let enc_status = enc.wait().map_err(|e| e.to_string())?;
        let dec_status = dec.wait().map_err(|e| e.to_string())?;
        let dec_tail = stderr_tail(dec_errs);
        let enc_tail = stderr_tail(enc_errs);
        if !dec_status.success() {
            return Err(format!("区段 {} 解码失败：{dec_tail}", index + 1));
        }
        if !enc_status.success() {
            return Err(format!("区段 {} 编码失败：{enc_tail}", index + 1));
        }
        if !part.is_file() {
            return Err(format!("区段 {} 没有产出文件：{enc_tail}", index + 1));
        }
        parts.push(part);
    }

    if parts.is_empty() {
        return Err("没有可导出的片段".to_string());
    }

    progress(0.98, "拼接片段…".to_string());
    if parts.len() == 1 {
        std::fs::copy(&parts[0], out).map_err(|e| format!("写出文件失败：{e}"))?;
    } else {
        let list = temp.0.join("list.txt");
        let mut text = String::new();
        for p in &parts {
            // concat 列表里单引号需要转义，路径统一用正斜杠。
            let s = p.to_string_lossy().replace('\\', "/").replace('\'', "'\\''");
            text.push_str(&format!("file '{s}'\n"));
        }
        std::fs::write(&list, text).map_err(|e| format!("写拼接列表失败：{e}"))?;

        let mut cat_args: Vec<String> = vec![
            "-y".into(),
            "-v".into(),
            "error".into(),
            "-f".into(),
            "concat".into(),
            "-safe".into(),
            "0".into(),
            "-i".into(),
            list.to_string_lossy().to_string(),
            "-c".into(),
            "copy".into(),
        ];
        // 与片段保持一致：moov 前置，播放器/资源管理器预览不必先扫到文件尾。
        if settings.container.is_quicktime() {
            cat_args.extend(["-movflags".into(), "+faststart".into()]);
        }
        cat_args.push(out.to_string_lossy().to_string());
        let out_run = command(&tool_path("ffmpeg"))
            .args(&cat_args)
            .output()
            .map_err(|e| format!("启动拼接失败：{e}"))?;
        if !out_run.status.success() {
            return Err(format!(
                "拼接失败：{}",
                String::from_utf8_lossy(&out_run.stderr).trim()
            ));
        }
    }

    // 独立音频轨：视频片段的原声已经烘进各区间，这里把 A1/A2 的音频片段
    // 按时间轴位置延迟后混到成片音轨上。
    let audio_clips: Vec<&Clip> = project
        .clips
        .iter()
        .filter(|c| {
            c.is_audio()
                && c.has_audio
                && !c.muted
                && c.volume > 0.001
                && !project.track_muted(project::MediaKind::Audio, c.track)
        })
        .collect();
    if !audio_clips.is_empty() {
        progress(0.99, "混合音频轨…".to_string());
        let mixed = temp
            .0
            .join(format!("mixed_out.{}", settings.container.ext()));
        let mut args: Vec<String> = vec![
            "-y".into(),
            "-v".into(),
            "error".into(),
            "-i".into(),
            out.to_string_lossy().to_string(),
        ];
        let mut filters: Vec<String> = Vec::new();
        for (n, c) in audio_clips.iter().enumerate() {
            args.push("-i".into());
            args.push(c.path.clone());
            let delay = (c.start_s * 1000.0).round().max(0.0) as i64;
            // 音频片段自己的淡入淡出：atrim 之后从 0 开始计时，按裁剪后的时长收口。
            let mut extra = String::new();
            let dur = c.duration();
            let fade_in = c.fade_in_s.clamp(0.0, dur);
            if fade_in > 0.01 {
                extra.push_str(&format!(",afade=t=in:st=0:d={fade_in:.4}"));
            }
            let fade_out = c.fade_out_s.clamp(0.0, dur);
            if fade_out > 0.01 {
                extra.push_str(&format!(
                    ",afade=t=out:st={:.4}:d={fade_out:.4}",
                    (dur - fade_out).max(0.0)
                ));
            }
            filters.push(format!(
                "[{}:a:0]atrim=start={:.3}:end={:.3},asetpts=PTS-STARTPTS,{},volume={:.4}{extra},adelay={delay}:all=1[a{n}]",
                n + 1,
                c.in_s,
                c.out_s,
                atempo_chain(c.speed.clamp(0.05, 8.0)),
                c.volume,
            ));
        }
        let labels: String = (0..audio_clips.len()).map(|n| format!("[a{n}]")).collect();
        filters.push(format!(
            "[0:a:0]{labels}amix=inputs={}:duration=first:dropout_transition=0:normalize=0[aout]",
            audio_clips.len() + 1
        ));
        args.extend([
            "-filter_complex".into(),
            filters.join(";"),
            "-map".into(),
            "0:v:0".into(),
            "-map".into(),
            "[aout]".into(),
            "-c:v".into(),
            "copy".into(),
        ]);
        args.extend(settings.audio_args(settings.container));
        args.extend(["-ar".into(), "48000".into(), "-ac".into(), "2".into()]);
        if settings.container.is_quicktime() {
            args.extend(["-movflags".into(), "+faststart".into()]);
        }
        args.push(mixed.to_string_lossy().to_string());
        let run = command(&tool_path("ffmpeg"))
            .args(&args)
            .output()
            .map_err(|e| format!("启动音频混合失败：{e}"))?;
        if !run.status.success() {
            return Err(format!(
                "音频混合失败：{}",
                String::from_utf8_lossy(&run.stderr).trim()
            ));
        }
        let _ = std::fs::remove_file(out);
        std::fs::rename(&mixed, out).map_err(|e| format!("写出文件失败：{e}"))?;
    }

    progress(1.0, "导出完成".to_string());
    Ok(())
}

/// 填满缓冲区；返回实际读到的字节数（EOF 时可能不足）。
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match r.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

/// 导出用的临时目录，离开作用域自动删除。
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Result<Self, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        // 同一进程里可能同时有多次导出（测试并行跑），目录名必须带序号，
        // 否则一次导出结束时的清理会把另一次导出的中间文件删掉。
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "{tag}-{}-{stamp}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).map_err(|e| format!("创建临时目录失败：{e}"))?;
        Ok(Self(dir))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_parsing() {
        assert!((parse_rate("30000/1001").unwrap() - 29.97).abs() < 0.01);
        assert!(parse_rate("0/0").is_none());
    }

    #[test]
    fn preview_size_keeps_even() {
        let (w, h) = preview_size(1921, 1081, 640);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
        assert!(w.max(h) <= 640);
    }
}
