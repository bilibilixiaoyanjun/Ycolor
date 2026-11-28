//! chroma-media —— 视频素材的探测、解码与导出。
//!
//! 设计取舍：
//! - 不绑定 FFmpeg 库（避免交叉编译的麻烦），统一走命令行 + 管道；
//!   解码出来的裸 RGB 帧交给 `chroma-color` 调色，再送回编码器。
//! - 时间轴 V1 是「单轨顺序拼接」：逐片段编码成临时 mp4，再用 concat 无损拼接。
//! - 每个片段都保证有音频流（无音轨时补静音），这样 concat 可以直接 `-c copy`。
//!
//! FFmpeg 可执行文件的查找顺序：`CHROMA_FFMPEG_DIR` → 程序同级的 `tools/`
//! → 程序同级 → 源码树根 `tools/` → PATH。

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use chroma_color::{ColorPipeline, Image, Transfer};
use serde_json::Value;

pub mod project;
pub use project::{Clip, Project};

/// 素材基本信息。
#[derive(Clone, Debug, Default)]
pub struct MediaInfo {
    pub duration: f64,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
    pub has_audio: bool,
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

    if let Ok(dir) = std::env::var("CHROMA_FFMPEG_DIR") {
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
        .find(|s| s["codec_type"].as_str() == Some("video"))
        .ok_or_else(|| "该文件没有视频流".to_string())?;

    let width = video["width"].as_u64().unwrap_or(0) as u32;
    let height = video["height"].as_u64().unwrap_or(0) as u32;
    if width == 0 || height == 0 {
        return Err("无法读取视频分辨率".to_string());
    }

    let fps = parse_rate(video["avg_frame_rate"].as_str().unwrap_or(""))
        .or_else(|| parse_rate(video["r_frame_rate"].as_str().unwrap_or("")))
        .unwrap_or(30.0)
        .clamp(1.0, 240.0);

    let duration = video["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| json["format"]["duration"].as_str().and_then(|s| s.parse::<f64>().ok()))
        .unwrap_or(0.0);

    let has_audio = streams
        .iter()
        .any(|s| s["codec_type"].as_str() == Some("audio"));

    Ok(MediaInfo {
        duration,
        fps,
        width,
        height,
        has_audio,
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
            &format!(
                "scale={w}:{h}:force_original_aspect_ratio=decrease:flags=+accurate_rnd+full_chroma_int,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=rgb24"
            ),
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
/// `hwaccel` 打开时用 D3D11 硬解（ffmpeg 会自动把显存帧下载给 scale 用）。
/// 若该机器/该素材不支持硬解，解码会一帧都出不来就退出，调用方应以
/// `hwaccel=false` 再开一次。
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
        fps: f64,
        hwaccel: bool,
    ) -> Result<Self, String> {
        let (w, h) = (size.0.max(2), size.1.max(2));
        let dur = (out_s - in_s).max(0.01);
        let mut cmd = command(&tool_path("ffmpeg"));
        cmd.args(["-v", "error"]);
        if hwaccel {
            cmd.args(["-hwaccel", "d3d11va"]);
        }
        cmd.args(["-ss", &format!("{in_s:.3}")])
            .arg("-i")
            .arg(path)
            .args(["-t", &format!("{dur:.3}")])
            .args([
                "-vf",
                // 播放路径只用双线性缩放：本机 1080p60 素材实测 `+accurate_rnd+
                // full_chroma_int` 会把吞吐从 118fps 压到 89fps，而播放流必须稳定
                // 跑满源帧率；缓存解码和导出仍走高质量缩放。
                &format!(
                    "scale={w}:{h}:force_original_aspect_ratio=decrease:flags=bilinear,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=rgb24"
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
pub enum Codec {    H264,
    H265,
}

impl Codec {
    pub fn name(self) -> &'static str {
        match self {
            Codec::H264 => "libx264",
            Codec::H265 => "libx265",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Codec::H264 => "H.264",
            Codec::H265 => "H.265 / HEVC",
        }
    }
}

/// 封装格式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Mp4,
    Mkv,
}

impl Container {
    pub fn ext(self) -> &'static str {
        match self {
            Container::Mp4 => "mp4",
            Container::Mkv => "mkv",
        }
    }
}

/// 音频处理方式。无损优先：MKV 用 FLAC、MP4 用 ALAC，都是数字无损。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioMode {
    Lossless,
    Aac,
    Mute,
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

/// 导出参数。
#[derive(Clone, Debug)]
pub struct ExportSettings {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// 恒定质量，数值越小画质越高；0 等价于无损（与 lossless 一起使用）。
    pub crf: u32,
    /// 无损：CRF 0 + 4:4:4，画面逐像素无损（体积很大）。
    pub lossless: bool,
    /// 4:4:4 色度采样，避免 4:2:0 的彩色细节损失。
    pub chroma444: bool,
    /// H.265 10 位输出（yuv420p10le）：渐变/暗部的色带明显更少，但只能用 CPU 编码。
    pub depth10: bool,
    pub codec: Codec,
    pub speed: Speed,
    pub container: Container,
    pub audio: AudioMode,
    /// 优先用显卡的硬件编码器（NVENC/QSV/AMF）；探测不到或无损/4:4:4 时自动回退 CPU。
    pub hardware: bool,
    /// 并行线程数（同时调色的帧数）；0 表示按逻辑核心数自动。
    pub threads: usize,
    /// 解码后先按归一化比例裁切，再缩放补边到输出尺寸（保证与预览一致）。
    pub crop: chroma_color::geometry::Crop,
}

/// 导出画质档位：只映射到 CRF，码率上限由 [`ExportSettings::bitrate_cap`] 随 CRF 变化。
pub const QUALITY_PRESETS: [(&str, u32); 4] =
    [("极高", 16), ("高", 20), ("中", 23), ("低", 28)];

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
            lossless: false,
            chroma444: false,
            depth10: false,
            codec: Codec::H264,
            speed: Speed::Fast,
            container: Container::Mp4,
            audio: AudioMode::Aac,
            hardware: true,
            threads: 0,
            crop: chroma_color::geometry::Crop::default(),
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
                    "vbr".into(),
                    "-cq".into(),
                    format!("{}", self.crf),
                    "-b:v".into(),
                    "0".into(),
                ]);
                a.extend([
                    "-maxrate".into(),
                    format!("{cap}"),
                    "-bufsize".into(),
                    format!("{}", cap * 4),
                ]);
            }
            Some(name) if name.ends_with("_qsv") => {
                // ICQ（global_quality）模式会忽略 maxrate，实测能导出上百 Mbps 的巨文件，
                // 这里改用带目标码率的 VBR，保证体积与预估一致。
                a.extend([
                    "-c:v".into(),
                    name.into(),
                    "-preset".into(),
                    "veryfast".into(),
                    "-b:v".into(),
                    format!("{}", cap * 3 / 4),
                    "-maxrate".into(),
                    format!("{cap}"),
                    "-bufsize".into(),
                    format!("{}", cap * 4),
                ]);
            }
            Some(name) if name.ends_with("_amf") => {
                // CQP 模式同样不受码率上限约束，改成峰值受限的 VBR。
                a.extend([
                    "-c:v".into(),
                    name.into(),
                    "-quality".into(),
                    "speed".into(),
                    "-rc".into(),
                    "vbr_peak".into(),
                    "-b:v".into(),
                    format!("{}", cap * 3 / 4),
                    "-maxrate".into(),
                    format!("{cap}"),
                    "-bufsize".into(),
                    format!("{}", cap * 4),
                ]);
            }
            _ => {
                a.extend([
                    "-c:v".into(),
                    self.codec.name().into(),
                    "-preset".into(),
                    self.speed.preset().into(),
                ]);
                if self.lossless {
                    match self.codec {
                        Codec::H264 => a.extend(["-qp".into(), "0".into()]),
                        Codec::H265 => a.extend(["-x265-params".into(), "lossless=1".into()]),
                    }
                } else {
                    a.extend(["-crf".into(), format!("{}", self.crf)]);
                    // 恒定质量不限制码率时，高分辨率/高帧率素材很容易导出成几百 MB，
                    // 这里按像素率给一个上限（VBV），画质不受影响的部分仍由 CRF 决定。
                    a.extend([
                        "-maxrate".into(),
                        format!("{cap}"),
                        "-bufsize".into(),
                        format!("{}", cap * 4),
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
                    }
                }
            }
        }
        a.extend(["-pix_fmt".into(), pix.into()]);
        if pix == "yuv420p10le" {
            a.extend(["-profile:v".into(), "main10".into()]);
        }
        // 统一按 bt709 全流程标记，避免播放器按 bt601 解释导致偏色。
        a.extend([
            "-colorspace".into(),
            "bt709".into(),
            "-color_primaries".into(),
            "bt709".into(),
            "-color_trc".into(),
            "bt709".into(),
            "-color_range".into(),
            "tv".into(),
        ]);
        if self.container == Container::Mp4 {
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
            AudioMode::Aac => vec![
                "-c:a".into(),
                "aac".into(),
                "-b:a".into(),
                "320k".into(),
            ],
            AudioMode::Mute => vec!["-an".into()],
        }
    }

    /// 编码像素格式：无损/4:4:4 走 yuv444p，H.265 可选 10 位 4:2:0，其余 8 位 4:2:0。
    fn pix_fmt(&self, hw: Option<&str>) -> &'static str {
        if hw.is_none() && (self.lossless || self.chroma444) {
            "yuv444p"
        } else if hw.is_none() && self.depth10 && self.codec == Codec::H265 {
            "yuv420p10le"
        } else {
            "yuv420p"
        }
    }

    /// 码率上限（bit/s）：按画质档位取系数，限制在 8–120 Mbps。
    ///
    /// 上限只兜住极端情况（高噪声/强压缩需求），正常画面仍由 CRF 决定码率；
    /// 系数较早期版本更高，避免上限介入时把渐变和暗部压出色块。
    pub fn bitrate_cap(&self) -> u64 {
        let mut bpp = match self.crf {
            0..=17 => 0.30,
            18..=20 => 0.20,
            21..=24 => 0.12,
            _ => 0.07,
        };
        if self.chroma444 {
            bpp *= 1.5;
        }
        if self.depth10 {
            bpp *= 1.25;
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
            AudioMode::Aac => 320_000,
            AudioMode::Lossless => 1_000_000,
        };
        ((self.bitrate_cap() + audio) as f64 * seconds.max(0.0) / 8.0) as u64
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

/// 按时间轴导出整段视频。
///
/// `grade` 由调用方注入（CPU 或 GPU 实现），逐帧原地修改线性光图像；
/// 第二个参数是该帧在项目时间轴上的秒数（用于时间节点蒙版）。
pub fn export(
    project: &Project,
    out: &Path,
    settings: &ExportSettings,
    grade: &(dyn Fn(&mut Image, f64) + Sync),
    progress: &mut dyn FnMut(f32, String),
) -> Result<(), String> {
    if project.clips.is_empty() {
        return Err("工程里还没有片段".to_string());
    }
    let w = (settings.width & !1).max(16);
    let h = (settings.height & !1).max(16);
    let fps = settings.fps.clamp(1.0, 240.0);

    // 显卡编码器只支持 4:2:0，无损/4:4:4/10 位必须走 CPU；探测失败也回退 CPU。
    let hw = if settings.hardware && !settings.lossless && !settings.chroma444 && !settings.depth10
    {
        pick_hw_encoder(settings.codec, w, h)
    } else {
        None
    };
    let enc_label = hw.unwrap_or_else(|| settings.codec.name());

    let temp = TempDir::new("chroma-export")?;
    // 按可见区段编码：多轨时每个时间段只取最上层片段，空隙补黑场；
    // 这样导出的画面与预览看到的完全一致。
    let segments = project.visible_segments();
    let total_frames: f64 = segments
        .iter()
        .map(|s| ((s.end - s.start) * fps).ceil().max(1.0))
        .sum();
    let mut done_frames = 0usize;
    let mut parts: Vec<PathBuf> = Vec::new();

    for (index, seg) in segments.iter().enumerate() {
        let dur = seg.end - seg.start;
        if dur <= 0.01 {
            continue;
        }
        // 该区段看得见的片段（空隙为 None，按黑场处理）。
        let clip = seg
            .clip
            .and_then(|i| project.clips.get(i))
            .filter(|c| c.duration() > 0.0);
        // 片段内的源入点：片段起点可能早于区段起点。
        let src_in = clip
            .map(|c| c.in_s + (seg.start - c.start_s).max(0.0))
            .unwrap_or(0.0);
        let has_audio = clip.map_or(false, |c| c.has_audio);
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
        let mem_cap = (768usize * 1024 * 1024) / (frame_bytes * 4);
        let workers = requested.clamp(1, 32).min(mem_cap.max(1));

        // 1) 编码器：从 stdin 吃裸 RGB 帧，音频直接从源文件按入出点裁。
        // 10 位输出时逐像素传 16 位 RGB（rgb48le），避免调色结果先被压回 8 位。
        let pix = settings.pix_fmt(hw);
        let in_pix = if pix == "yuv420p10le" { "rgb48le" } else { "rgb24" };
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
        if has_audio {
            enc_args.extend(["-ss".into(), format!("{src_in:.3}")]);
            enc_args.extend(["-t".into(), format!("{dur:.3}")]);
            enc_args.push("-i".into());
            enc_args.push(clip.map(|c| c.path.clone()).unwrap_or_default());
        } else {
            enc_args.extend([
                "-f".into(),
                "lavfi".into(),
                "-t".into(),
                format!("{dur:.3}"),
                "-i".into(),
                "anullsrc=channel_layout=stereo:sample_rate=48000".into(),
            ]);
        }
        // 显式指定 RGB→YUV 的矩阵与范围，避免不同机器上自动选择 bt601 造成偏色。
        enc_args.extend([
            "-map".into(),
            "0:v:0".into(),
            "-map".into(),
            "1:a:0".into(),
            "-vf".into(),
            format!("scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format={pix}"),
        ]);
        enc_args.extend(settings.video_args(hw));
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
                format!(
                    "{}scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=rgb24",
                    settings.crop_filter()
                )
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
        let depth10 = pix == "yuv420p10le";
        let mut write_err: Option<String> = None;
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let rx = Arc::clone(&raw_rx);
                let tx = out_tx.clone();
                let color = color.clone();
                scope.spawn(move || {
                    let pipe = ColorPipeline::new(&color);
                    let mut px16: Vec<u16> = Vec::new();
                    loop {
                        let Ok((frame_index, buf)) = rx.lock().unwrap().recv() else {
                            break;
                        };
                        let mut img = pipe.decode(&buf, w as usize, h as usize);
                        let t = (clip_start + frame_index as f64 / fps).min(clip_start + dur);
                        grade(&mut img, t);
                        let rgb = if depth10 {
                            pipe.to_rgb16(&mut img, &mut px16);
                            let mut bytes = Vec::with_capacity(px16.len() * 2);
                            for v in &px16 {
                                bytes.extend_from_slice(&v.to_le_bytes());
                            }
                            bytes
                        } else {
                            let mut rgb = vec![0u8; frame_bytes];
                            pipe.to_rgb8(&mut img, &mut rgb);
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
        if settings.container == Container::Mp4 {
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
