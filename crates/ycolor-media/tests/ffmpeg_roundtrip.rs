//! 端到端验证：生成测试视频 → 探测 → 解码 → 导出 → 再探测。
//!
//! 机器上没有 ffmpeg 时直接跳过，不阻塞 CI。

use std::path::PathBuf;
use std::process::Command;

use ycolor_media::{Clip, ExportSettings, Project};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ycolor-media-test-{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_ffmpeg(args: &[&str]) {
    let status = Command::new(ycolor_media::tool_path("ffmpeg"))
        .args(["-y", "-v", "error"])
        .args(args)
        .status()
        .expect("启动 ffmpeg 失败");
    assert!(status.success(), "ffmpeg 失败：{args:?}");
}

#[test]
fn probe_decode_export_roundtrip() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    let dir = temp_dir("roundtrip");
    let with_audio = dir.join("src.mp4");
    let silent = dir.join("silent.mp4");

    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=320x240:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-t",
        "2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        with_audio.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=25",
        "-t",
        "1",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        silent.to_str().unwrap(),
    ]);

    // 1) 探测
    let info = ycolor_media::probe(&with_audio).expect("探测失败");
    assert!((info.duration - 2.0).abs() < 0.2, "时长 {}", info.duration);
    assert_eq!((info.width, info.height), (320, 240));
    assert!(info.has_audio);
    assert!((info.fps - 30.0).abs() < 0.5);

    let info_silent = ycolor_media::probe(&silent).expect("探测失败");
    assert!(!info_silent.has_audio);

    // 2) 解码片段
    let frames = ycolor_media::decode_clip(
        &with_audio,
        0.0,
        1.0,
        (160, 120),
        (320, 240),
        10.0,
        &std::sync::atomic::AtomicBool::new(false),
        |_| {},
    )
    .expect("解码失败");
    assert!(frames.len() >= 9, "帧数 {}", frames.len());
    assert_eq!(frames[0].len(), 160 * 120 * 3);

    // 3) 单帧
    let img = ycolor_media::frame_at(&with_audio, 0.5, (128, 96)).expect("取帧失败");
    assert_eq!((img.width, img.height), (128, 96));

    // 4) 导出：两个片段（有音轨 + 无音轨混合，规格不同）
    let project = Project {
        width: 320,
        height: 240,
        fps: 30.0,
        clips: vec![
            Clip {
                path: with_audio.to_string_lossy().to_string(),
                in_s: 0.0,
                out_s: 1.0,
                src_duration: 2.0,
                width: 320,
                height: 240,
                fps: 30.0,
                has_audio: true,
                track: 0,
                start_s: 0.0,
                ..Default::default()
            },
            Clip {
                path: silent.to_string_lossy().to_string(),
                in_s: 0.2,
                out_s: 0.8,
                src_duration: 1.0,
                width: 640,
                height: 360,
                fps: 25.0,
                has_audio: false,
                track: 0,
                start_s: 1.0,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let out = dir.join("out.mp4");
    let settings = ExportSettings {
        width: 320,
        height: 240,
        fps: 30.0,
        crf: 26,
        ..Default::default()
    };
    let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
    let mut last = 0.0f32;
    ycolor_media::export(&project, &out, &settings, &mut identity, &mut |p, _| last = p)
        .expect("导出失败");
    assert!((last - 1.0).abs() < 1e-6);
    assert!(out.is_file());

    let out_info = ycolor_media::probe(&out).expect("导出结果无法探测");
    assert!((out_info.duration - 1.6).abs() < 0.4, "输出时长 {}", out_info.duration);
    assert!(out_info.has_audio, "输出应带音轨");
    assert_eq!(out_info.width, 320);
}

/// 多轨 + 空隙导出：上层片段盖住下层、空档补黑场，输出时长按可见区段累计。
#[test]
fn export_multi_track_with_gap() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    let dir = temp_dir("multitrack");
    let a = dir.join("a.mp4");
    let b = dir.join("b.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=320x240:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-t",
        "2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        a.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30",
        "-t",
        "1",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        b.to_str().unwrap(),
    ]);

    let base = |path: &std::path::Path,
                in_s: f64,
                out_s: f64,
                has_audio: bool,
                track: usize,
                start_s: f64| Clip {
        path: path.to_string_lossy().to_string(),
        in_s,
        out_s,
        src_duration: 2.0,
        width: 320,
        height: 240,
        fps: 30.0,
        has_audio,
        track,
        start_s,
        ..Default::default()
    };
    // V1: 0.0–1.0 与 1.5–2.0；V2: 0.5–1.0 盖住 V1；1.0–1.5 是空隙。
    let project = Project {
        width: 320,
        height: 240,
        fps: 30.0,
        clips: vec![
            base(&a, 0.0, 1.0, true, 0, 0.0),
            base(&b, 0.0, 0.5, false, 1, 0.5),
            base(&a, 1.0, 1.5, true, 0, 1.5),
        ],
        ..Default::default()
    };
    let out = dir.join("out.mp4");
    let settings = ExportSettings {
        width: 320,
        height: 240,
        fps: 30.0,
        crf: 26,
        ..Default::default()
    };
    let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
    let mut last = 0.0f32;
    ycolor_media::export(&project, &out, &settings, &mut identity, &mut |p, _| last = p)
        .expect("多轨导出失败");
    assert!((last - 1.0).abs() < 1e-6);
    let info = ycolor_media::probe(&out).expect("导出结果无法探测");
    assert!((info.duration - 2.0).abs() < 0.4, "输出时长 {}", info.duration);
    assert!(info.has_audio, "空隙也应有静音音轨");
}

/// 多层合成：上层缩小后应能看到下层，而不是被上层的黑边盖住。
#[test]
fn export_composites_scaled_lower_track() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    let dir = temp_dir("composite");
    let red = dir.join("red.mp4");
    let blue = dir.join("blue.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=160x120:r=30",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        red.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=160x120:r=30",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        blue.to_str().unwrap(),
    ]);

    let make = |path: &std::path::Path, track: usize, scale: f64| Clip {
        path: path.to_string_lossy().to_string(),
        in_s: 0.0,
        out_s: 1.0,
        src_duration: 1.0,
        width: 160,
        height: 120,
        fps: 30.0,
        has_audio: false,
        track,
        start_s: 0.0,
        scale,
        ..Default::default()
    };
    let project = Project {
        width: 160,
        height: 120,
        fps: 30.0,
        clips: vec![make(&red, 0, 1.0), make(&blue, 1, 0.5)],
        ..Default::default()
    };
    let out = dir.join("out.mp4");
    let settings = ExportSettings {
        width: 160,
        height: 120,
        fps: 30.0,
        crf: 18,
        ..Default::default()
    };
    let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
    ycolor_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("多层导出失败");

    let img = ycolor_media::frame_at(&out, 0.5, (160, 120)).expect("读取导出帧失败");
    let mut rgb = Vec::new();
    img.to_rgb8(&mut rgb, ycolor_color::Transfer::Srgb);
    let pixel = |x: usize, y: usize| {
        let i = (y * img.width + x) * 3;
        (rgb[i], rgb[i + 1], rgb[i + 2])
    };
    // 上层蓝色只占中间 80×60，四角必须还是下层的红色。
    let corner = pixel(4, 4);
    let center = pixel(80, 60);
    assert!(corner.0 > 120 && corner.1 < 100 && corner.2 < 100, "角落应为红色：{corner:?}");
    assert!(center.2 > 120 && center.0 < 100, "中心应为蓝色：{center:?}");
}

/// 不透明度：上层半透明时应与下层混合；单层半透明时应压暗到黑底。
#[test]
fn export_blends_opacity() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    let dir = temp_dir("opacity");
    let red = dir.join("red.mp4");
    let blue = dir.join("blue.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=160x120:r=30",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        red.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=160x120:r=30",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        blue.to_str().unwrap(),
    ]);

    let make = |path: &std::path::Path, track: usize, opacity: f32| Clip {
        path: path.to_string_lossy().to_string(),
        in_s: 0.0,
        out_s: 1.0,
        src_duration: 1.0,
        width: 160,
        height: 120,
        fps: 30.0,
        has_audio: false,
        track,
        start_s: 0.0,
        opacity,
        ..Default::default()
    };
    let settings = ExportSettings {
        width: 160,
        height: 120,
        fps: 30.0,
        crf: 18,
        ..Default::default()
    };
    let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};

    // 两层：蓝 50% 盖在红上，中心应接近紫色。
    let project = Project {
        width: 160,
        height: 120,
        fps: 30.0,
        clips: vec![make(&red, 0, 1.0), make(&blue, 1, 0.5)],
        ..Default::default()
    };
    let out = dir.join("blend.mp4");
    ycolor_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("不透明度合成导出失败");
    let img = ycolor_media::frame_at(&out, 0.5, (160, 120)).expect("读取导出帧失败");
    let mut rgb = Vec::new();
    img.to_rgb8(&mut rgb, ycolor_color::Transfer::Srgb);
    let center = |img: &ycolor_color::Image, rgb: &[u8]| {
        let i = ((img.height / 2) * img.width + img.width / 2) * 3;
        (rgb[i], rgb[i + 1], rgb[i + 2])
    };
    let c = center(&img, &rgb);
    assert!(c.0 > 60 && c.2 > 60, "蓝 50% 叠红应接近紫色：{c:?}");

    // 单层：蓝 50% 叠黑底，通道值应约为原来的一半。
    let single = Project {
        width: 160,
        height: 120,
        fps: 30.0,
        clips: vec![make(&blue, 0, 0.5)],
        ..Default::default()
    };
    let out = dir.join("single.mp4");
    ycolor_media::export(&single, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("单层不透明度导出失败");
    let img = ycolor_media::frame_at(&out, 0.5, (160, 120)).expect("读取导出帧失败");
    let mut rgb = Vec::new();
    img.to_rgb8(&mut rgb, ycolor_color::Transfer::Srgb);
    let c = center(&img, &rgb);
    assert!(c.2 > 40 && c.2 < 170 && c.0 < 80, "半透明蓝色应压暗：{c:?}");
}

/// 声道分离：视频静音 + 两条声道音频片段，导出应把音频轨混进成片。
#[test]
fn export_mixes_separated_channel_tracks() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    use ycolor_media::project::MediaKind;

    let dir = temp_dir("channels");
    let src = dir.join("src.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ac",
        "2",
        src.to_str().unwrap(),
    ]);

    let base = Clip {
        path: src.to_string_lossy().to_string(),
        in_s: 0.0,
        out_s: 1.0,
        src_duration: 1.0,
        width: 160,
        height: 120,
        fps: 30.0,
        has_audio: true,
        start_s: 0.0,
        ..Default::default()
    };
    // 视频自身静音，两个声道各一条音频轨（和导入时自动分离出来的结构一致）。
    let video = Clip {
        muted: true,
        linked_group: Some(1),
        ..base.clone()
    };
    let ch0 = Clip {
        id: 10,
        kind: MediaKind::Audio,
        track: 0,
        channel: Some(0),
        linked_group: Some(1),
        ..base.clone()
    };
    let ch1 = Clip {
        id: 11,
        kind: MediaKind::Audio,
        track: 1,
        channel: Some(1),
        linked_group: Some(1),
        ..base
    };

    let project = Project {
        width: 160,
        height: 120,
        fps: 30.0,
        clips: vec![video, ch0, ch1],
        ..Default::default()
    };
    let settings = ExportSettings {
        width: 160,
        height: 120,
        fps: 30.0,
        crf: 20,
        ..Default::default()
    };
    let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
    let out = dir.join("out.mp4");
    ycolor_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("声道混音导出失败");

    // 抽成 PCM，确认不是静音。
    let pcm = dir.join("out.pcm");
    run_ffmpeg(&[
        "-i",
        out.to_str().unwrap(),
        "-vn",
        "-f",
        "s16le",
        "-ac",
        "2",
        "-ar",
        "48000",
        pcm.to_str().unwrap(),
    ]);
    let bytes = std::fs::read(&pcm).expect("读取 PCM 失败");
    let mut peak = 0i32;
    for chunk in bytes.chunks_exact(2) {
        let v = i16::from_le_bytes([chunk[0], chunk[1]]) as i32;
        peak = peak.max(v.abs());
    }
    assert!(peak > 500, "分离声道没有混进成片（峰值 {peak}）");
}

/// 码率控制模式：CRF / ABR / VBR / CBR 都要能正常出片，ABR 体积应接近目标码率。
#[test]
fn export_rate_modes() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    use ycolor_media::RateMode;

    let dir = temp_dir("rate-modes");
    let src = dir.join("src.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        src.to_str().unwrap(),
    ]);
    let clip = Clip {
        path: src.to_string_lossy().to_string(),
        in_s: 0.0,
        out_s: 1.0,
        src_duration: 1.0,
        width: 320,
        height: 240,
        fps: 30.0,
        has_audio: true,
        ..Default::default()
    };
    let project = Project {
        width: 320,
        height: 240,
        fps: 30.0,
        clips: vec![clip],
        ..Default::default()
    };

    for mode in [RateMode::Abr, RateMode::Vbr, RateMode::Cbr] {
        let settings = ExportSettings {
            width: 320,
            height: 240,
            fps: 30.0,
            rate_mode: mode,
            target_kbps: 4_000,
            hardware: false,
            ..Default::default()
        };
        let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
        let out = dir.join(format!("{mode:?}.mp4"));
        ycolor_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
            .unwrap_or_else(|e| panic!("{mode:?} 导出失败：{e}"));
        let size = std::fs::metadata(&out).expect("读文件失败").len();
        assert!(size > 4096, "{mode:?} 导出的文件太小：{size} 字节");
        if mode == RateMode::Abr {
            // 简单画面达不到 4 Mbps 目标（ABR 不强行填码），只要不是空文件即可。
            assert!(
                (100_000..900_000).contains(&size),
                "ABR 4 Mbps 1 秒体积异常：{size} 字节"
            );
        }
        if mode == RateMode::Cbr {
            // CBR 会按目标码率填充：4 Mbps × 1 秒 ≈ 0.5 MB。
            assert!(
                (300_000..900_000).contains(&size),
                "CBR 4 Mbps 1 秒体积异常：{size} 字节"
            );
        }
    }
}

/// AV1（SVT-AV1）：能正常出片，码流标记为 av1。
#[test]
fn export_av1() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    use ycolor_media::{Codec, Speed};

    let dir = temp_dir("av1");
    let src = dir.join("src.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30",
        "-t",
        "1",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        src.to_str().unwrap(),
    ]);
    let clip = Clip {
        path: src.to_string_lossy().to_string(),
        in_s: 0.0,
        out_s: 1.0,
        src_duration: 1.0,
        width: 320,
        height: 240,
        fps: 30.0,
        ..Default::default()
    };
    let project = Project {
        width: 320,
        height: 240,
        fps: 30.0,
        clips: vec![clip],
        ..Default::default()
    };
    let settings = ExportSettings {
        width: 320,
        height: 240,
        fps: 30.0,
        codec: Codec::Av1,
        crf: 30,
        speed: Speed::Ultra,
        pixel_format: ycolor_media::PixelFormat::Yuv420p,
        hardware: false,
        ..Default::default()
    };
    let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
    let out = dir.join("av1.mp4");
    ycolor_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("AV1 导出失败");

    let output = Command::new(ycolor_media::tool_path("ffprobe"))
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&out)
        .output()
        .expect("启动 ffprobe 失败");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        text.contains("codec_name=av1"),
        "AV1 码流标记不对：{text}"
    );
}

/// 文字 / 字幕：黑场上烧一条白色大字，导出后中间区域应出现亮像素。
#[test]
fn export_burns_text_overlay() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    let dir = temp_dir("text");
    let black = dir.join("black.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=320x240:r=30",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        black.to_str().unwrap(),
    ]);

    let clip = Clip {
        path: black.to_string_lossy().to_string(),
        in_s: 0.0,
        out_s: 1.0,
        src_duration: 1.0,
        width: 320,
        height: 240,
        fps: 30.0,
        ..Default::default()
    };
    let mut text = ycolor_media::TextItem::default();
    // 用拉丁字母，任何字体都有覆盖，测试结果稳定。
    text.text = "TEXT".to_string();
    text.start_s = 0.0;
    text.end_s = 2.0;
    text.x = 0.5;
    text.y = 0.5;
    text.size = 0.3;
    text.outline = 0.0;
    text.background = 0.0;

    let project = Project {
        width: 320,
        height: 240,
        fps: 30.0,
        clips: vec![clip],
        texts: vec![text],
        ..Default::default()
    };
    let settings = ExportSettings {
        width: 320,
        height: 240,
        fps: 30.0,
        crf: 18,
        ..Default::default()
    };
    let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
    let out = dir.join("text.mp4");
    ycolor_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("文字导出失败");

    let img = ycolor_media::frame_at(&out, 0.5, (320, 240)).expect("读取导出帧失败");
    let mut rgb = Vec::new();
    img.to_rgb8(&mut rgb, ycolor_color::Transfer::Srgb);
    // 画面中央 1/3 区域里统计亮像素：有文字就会明显多于纯黑。
    let mut bright = 0usize;
    for y in (img.height * 2 / 5)..(img.height * 3 / 5) {
        for x in (img.width * 2 / 5)..(img.width * 3 / 5) {
            let o = (y * img.width + x) * 3;
            if rgb[o] > 120 && rgb[o + 1] > 120 && rgb[o + 2] > 120 {
                bright += 1;
            }
        }
    }
    assert!(bright > 200, "文字没有烧进画面（亮像素 {bright} 个）");
}

/// 无损 / 编码选项组合：H.264+MP4+ALAC、H.265+MKV+FLAC，都要能正常出片。
#[test]
fn export_lossless_combinations() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    use ycolor_media::{AudioMode, Codec, Container};

    let dir = temp_dir("lossless");
    let src = dir.join("src.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=220:sample_rate=48000",
        "-t",
        "0.6",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        src.to_str().unwrap(),
    ]);

    let project = Project {
        width: 160,
        height: 120,
        fps: 25.0,
        clips: vec![Clip {
            path: src.to_string_lossy().to_string(),
            in_s: 0.0,
            out_s: 0.5,
            src_duration: 0.6,
            width: 160,
            height: 120,
            fps: 25.0,
            has_audio: true,
            track: 0,
            start_s: 0.0,
            ..Default::default()
        }],
        ..Default::default()
    };

    for (codec, container, name) in [
        (Codec::H264, Container::Mp4, "lossless.mp4"),
        (Codec::H265, Container::Mkv, "lossless.mkv"),
    ] {
        let out = dir.join(name);
        let settings = ExportSettings {
            width: 160,
            height: 120,
            fps: 25.0,
            crf: 0,
            rate_mode: ycolor_media::RateMode::Crf,
            target_kbps: 12_000,
            lossless: true,
            pixel_format: ycolor_media::PixelFormat::Yuv420p,
            color_space: ycolor_media::ColorSpace::Rec709,
            color_range: ycolor_media::ColorRange::Limited,
            codec,
            speed: ycolor_media::Speed::Ultra,
            container,
            audio: AudioMode::Lossless,
            hardware: false,
            threads: 0,
            crop: Default::default(),
        };
        let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
        ycolor_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
            .unwrap_or_else(|e| panic!("{name} 导出失败：{e}"));
        assert!(out.is_file(), "{name} 没有生成");
        let info = ycolor_media::probe(&out).unwrap_or_else(|e| panic!("{name} 探测失败：{e}"));
        assert!(info.has_audio, "{name} 丢失音轨");
        assert_eq!((info.width, info.height), (160, 120));
    }
}

/// 各种常见容器/编码都能导入（探测 + 解出一帧）。
#[test]
fn imports_common_formats() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    let dir = temp_dir("formats");
    // (扩展名, 视频编码, 额外参数)
    let cases: [(&str, &str, &[&str]); 6] = [
        ("mkv", "libx264", &["-pix_fmt", "yuv420p"]),
        ("mov", "prores_ks", &["-profile:v", "0"]),
        ("avi", "mpeg4", &["-q:v", "5"]),
        ("ts", "libx264", &["-pix_fmt", "yuv420p"]),
        ("flv", "flv", &[]),
        ("mpg", "mpeg2video", &["-q:v", "5"]),
    ];

    for (ext, codec, extra) in cases {
        let file = dir.join(format!("sample.{ext}"));
        let mut args = vec![
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x96:rate=10",
            "-t",
            "0.5",
            "-an",
            "-c:v",
            codec,
        ];
        args.extend_from_slice(extra);
        let path = file.to_str().unwrap().to_string();
        args.push(&path);
        run_ffmpeg(&args);

        let info = ycolor_media::probe(&file).unwrap_or_else(|e| panic!("{ext} 探测失败：{e}"));
        assert_eq!((info.width, info.height), (128, 96), "{ext} 分辨率不对");
        let frames = ycolor_media::decode_clip(
            &file,
            0.0,
            0.3,
            (64, 48),
            (128, 96),
            10.0,
            &std::sync::atomic::AtomicBool::new(false),
            |_| {},
        )
        .unwrap_or_else(|e| panic!("{ext} 解码失败：{e}"));
        assert!(!frames.is_empty(), "{ext} 没解出画面");
        assert_eq!(frames[0].len(), 64 * 48 * 3);
    }
}

/// 独立音频轨 + 变速 + 画面缩放/偏移：导出应带音轨，时长按变速后的时间轴计算。
#[test]
fn export_audio_track_with_speed_and_transform() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    let dir = temp_dir("audio-track");
    let video = dir.join("v.mp4");
    run_ffmpeg(&[
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30", "-t", "2", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        video.to_str().unwrap(),
    ]);
    let audio = dir.join("a.wav");
    run_ffmpeg(&[
        "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000", "-t", "1.2",
        "-c:a", "pcm_s16le",
        audio.to_str().unwrap(),
    ]);

    let project = Project {
        width: 320,
        height: 240,
        fps: 30.0,
        clips: vec![
            Clip {
                path: video.to_string_lossy().to_string(),
                in_s: 0.0,
                out_s: 2.0,
                src_duration: 2.0,
                width: 320,
                height: 240,
                fps: 30.0,
                has_audio: false,
                track: 0,
                start_s: 0.0,
                speed: 2.0,
                scale: 1.3,
                offset_x: 0.1,
                offset_y: -0.1,
                ..Default::default()
            },
            Clip {
                path: audio.to_string_lossy().to_string(),
                in_s: 0.1,
                out_s: 1.1,
                src_duration: 1.2,
                width: 0,
                height: 0,
                fps: 0.0,
                has_audio: true,
                track: 0,
                start_s: 0.3,
                kind: ycolor_media::project::MediaKind::Audio,
                speed: 1.5,
                volume: 0.8,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let out = dir.join("out.mp4");
    let settings = ExportSettings {
        width: 320,
        height: 240,
        fps: 30.0,
        crf: 26,
        ..Default::default()
    };
    let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
    ycolor_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("导出失败");
    let info = ycolor_media::probe(&out).expect("探测失败");
    assert!(info.has_audio, "输出应带音轨");
    // 2s 素材按 2× 播放 → 时间轴 1s。
    assert!((info.duration - 1.0).abs() < 0.35, "输出时长 {}", info.duration);
}

/// 导出规格与色彩标签：像素格式、profile 和 nclx 元数据必须真实写进文件。
#[test]
fn export_pixel_format_and_color_tags() {
    use ycolor_media::{Codec, ColorRange, ColorSpace, Container, PixelFormat};

    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    let dir = temp_dir("spec-tags");
    let src = dir.join("src.mp4");
    run_ffmpeg(&[
        "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25", "-t", "1", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        src.to_str().unwrap(),
    ]);
    let project = Project {
        width: 160,
        height: 120,
        fps: 25.0,
        clips: vec![Clip {
            path: src.to_string_lossy().to_string(),
            in_s: 0.0,
            out_s: 1.0,
            src_duration: 1.0,
            width: 160,
            height: 120,
            fps: 25.0,
            has_audio: false,
            track: 0,
            start_s: 0.0,
            ..Default::default()
        }],
        ..Default::default()
    };

    // (编码, 封装, 像素格式, 色彩空间, 范围, 文件名, 期望的 ffprobe 字段)
    let cases = [
        (
            Codec::H265,
            Container::Mp4,
            PixelFormat::Yuv422p10,
            ColorSpace::DisplayP3,
            ColorRange::Limited,
            "h265-422p10-p3.mp4",
            [
                ("codec_name", "hevc"),
                ("profile", "Rext"),
                ("pix_fmt", "yuv422p10le"),
                ("color_primaries", "smpte432"),
                ("color_transfer", "bt709"),
                ("color_space", "bt709"),
                ("color_range", "tv"),
            ],
        ),
        (
            Codec::H265,
            Container::Mkv,
            PixelFormat::Yuv444p10,
            ColorSpace::Rec2020,
            ColorRange::Full,
            "h265-444p10-2020-full.mkv",
            [
                ("codec_name", "hevc"),
                ("profile", "Rext"),
                ("pix_fmt", "yuv444p10le"),
                ("color_primaries", "bt2020"),
                ("color_transfer", "bt2020-10"),
                ("color_space", "bt2020nc"),
                ("color_range", "pc"),
            ],
        ),
        (
            Codec::ProRes,
            Container::Mov,
            PixelFormat::Yuv422p10,
            ColorSpace::Rec709,
            ColorRange::Limited,
            "prores-hq.mov",
            [
                ("codec_name", "prores"),
                ("profile", "HQ"),
                ("pix_fmt", "yuv422p10le"),
                ("color_primaries", "bt709"),
                ("color_transfer", "bt709"),
                ("color_space", "bt709"),
                ("color_range", "tv"),
            ],
        ),
        (
            Codec::ProRes4444,
            Container::Mov,
            PixelFormat::Yuv444p10,
            ColorSpace::Rec709,
            ColorRange::Limited,
            "prores-4444.mov",
            [
                ("codec_name", "prores"),
                ("profile", "4444"),
                // ProRes 4444 按 12 位存储，ffprobe 会报 yuv444p12le。
                ("pix_fmt", "yuv444p12le"),
                ("color_primaries", "bt709"),
                ("color_transfer", "bt709"),
                ("color_space", "bt709"),
                ("color_range", "tv"),
            ],
        ),
        (
            Codec::DnxHr,
            Container::Mov,
            PixelFormat::Yuv422p10,
            ColorSpace::Rec709,
            ColorRange::Limited,
            "dnxhr-hqx.mov",
            [
                ("codec_name", "dnxhd"),
                ("profile", "DNXHR HQX"),
                ("pix_fmt", "yuv422p10le"),
                ("color_primaries", "bt709"),
                ("color_transfer", "bt709"),
                ("color_space", "bt709"),
                ("color_range", "tv"),
            ],
        ),
    ];

    for (codec, container, pixel_format, color_space, color_range, name, expected) in cases {
        let out = dir.join(name);
        // DNxHR 对画幅有下限（至少 256×120），这一条用大一点的画幅。
        let (width, height) = if codec == Codec::DnxHr {
            (320, 240)
        } else {
            (160, 120)
        };
        let settings = ExportSettings {
            width,
            height,
            fps: 25.0,
            pixel_format,
            color_space,
            color_range,
            codec,
            container,
            hardware: false,
            audio: ycolor_media::AudioMode::Mute,
            ..Default::default()
        };
        let mut identity = |_img: &mut ycolor_color::Image, _t: f64, _clip: Option<usize>| {};
        ycolor_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
            .unwrap_or_else(|e| panic!("{name} 导出失败：{e}"));

        let output = Command::new(ycolor_media::tool_path("ffprobe"))
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,profile,pix_fmt,color_range,color_space,color_transfer,color_primaries",
                "-of",
                "default=noprint_wrappers=1",
            ])
            .arg(&out)
            .output()
            .expect("启动 ffprobe 失败");
        let text = String::from_utf8_lossy(&output.stdout);
        for (key, want) in expected {
            let got = text
                .lines()
                .find_map(|l| l.strip_prefix(&format!("{key}=")))
                .unwrap_or_else(|| panic!("{name} 缺少 {key}：\n{text}"));
            assert_eq!(got, want, "{name} 的 {key} 不对");
        }
    }
}

/// 慢放/升格播放流要覆盖整段素材。
///
/// `-t` 限制的是 setpts 之后的输出时长，之前按源时长截断，
/// 0.5 倍速只播到一半就结束，播放器只能反复重开 ffmpeg（画面一顿一顿）。
#[test]
fn stream_decoder_slow_motion_covers_full_clip() {
    if !ycolor_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    let dir = temp_dir("stream-slowmo");
    let src = dir.join("src.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x180:rate=30",
        "-t",
        "2",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        src.to_str().unwrap(),
    ]);

    let mut decoder =
        ycolor_media::StreamDecoder::open(&src, 0.0, 2.0, (160, 90), (320, 180), 30.0, 0.5)
            .expect("打开播放流失败");
    let mut frames = 0;
    while let Ok(Some(_)) = decoder.read_frame() {
        frames += 1;
    }
    // 2s 源 × 0.5 倍速 = 4s 输出，30fps 约 120 帧；按源时长截断只有约 60 帧。
    assert!(
        frames >= 116,
        "慢放流只出了 {frames} 帧，整段素材应约 120 帧"
    );
}
