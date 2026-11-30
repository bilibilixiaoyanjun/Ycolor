//! 端到端验证：生成测试视频 → 探测 → 解码 → 导出 → 再探测。
//!
//! 机器上没有 ffmpeg 时直接跳过，不阻塞 CI。

use std::path::PathBuf;
use std::process::Command;

use chroma_media::{Clip, ExportSettings, Project};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("chroma-media-test-{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_ffmpeg(args: &[&str]) {
    let status = Command::new(chroma_media::tool_path("ffmpeg"))
        .args(["-y", "-v", "error"])
        .args(args)
        .status()
        .expect("启动 ffmpeg 失败");
    assert!(status.success(), "ffmpeg 失败：{args:?}");
}

#[test]
fn probe_decode_export_roundtrip() {
    if !chroma_media::available() {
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
    let info = chroma_media::probe(&with_audio).expect("探测失败");
    assert!((info.duration - 2.0).abs() < 0.2, "时长 {}", info.duration);
    assert_eq!((info.width, info.height), (320, 240));
    assert!(info.has_audio);
    assert!((info.fps - 30.0).abs() < 0.5);

    let info_silent = chroma_media::probe(&silent).expect("探测失败");
    assert!(!info_silent.has_audio);

    // 2) 解码片段
    let frames = chroma_media::decode_clip(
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
    let img = chroma_media::frame_at(&with_audio, 0.5, (128, 96)).expect("取帧失败");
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
    let mut identity = |_img: &mut chroma_color::Image, _t: f64| {};
    let mut last = 0.0f32;
    chroma_media::export(&project, &out, &settings, &mut identity, &mut |p, _| last = p)
        .expect("导出失败");
    assert!((last - 1.0).abs() < 1e-6);
    assert!(out.is_file());

    let out_info = chroma_media::probe(&out).expect("导出结果无法探测");
    assert!((out_info.duration - 1.6).abs() < 0.4, "输出时长 {}", out_info.duration);
    assert!(out_info.has_audio, "输出应带音轨");
    assert_eq!(out_info.width, 320);
}

/// 多轨 + 空隙导出：上层片段盖住下层、空档补黑场，输出时长按可见区段累计。
#[test]
fn export_multi_track_with_gap() {
    if !chroma_media::available() {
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
    let mut identity = |_img: &mut chroma_color::Image, _t: f64| {};
    let mut last = 0.0f32;
    chroma_media::export(&project, &out, &settings, &mut identity, &mut |p, _| last = p)
        .expect("多轨导出失败");
    assert!((last - 1.0).abs() < 1e-6);
    let info = chroma_media::probe(&out).expect("导出结果无法探测");
    assert!((info.duration - 2.0).abs() < 0.4, "输出时长 {}", info.duration);
    assert!(info.has_audio, "空隙也应有静音音轨");
}

/// 多层合成：上层缩小后应能看到下层，而不是被上层的黑边盖住。
#[test]
fn export_composites_scaled_lower_track() {
    if !chroma_media::available() {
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
    let mut identity = |_img: &mut chroma_color::Image, _t: f64| {};
    chroma_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("多层导出失败");

    let img = chroma_media::frame_at(&out, 0.5, (160, 120)).expect("读取导出帧失败");
    let mut rgb = Vec::new();
    img.to_rgb8(&mut rgb, chroma_color::Transfer::Srgb);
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
    if !chroma_media::available() {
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
    let mut identity = |_img: &mut chroma_color::Image, _t: f64| {};

    // 两层：蓝 50% 盖在红上，中心应接近紫色。
    let project = Project {
        width: 160,
        height: 120,
        fps: 30.0,
        clips: vec![make(&red, 0, 1.0), make(&blue, 1, 0.5)],
        ..Default::default()
    };
    let out = dir.join("blend.mp4");
    chroma_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("不透明度合成导出失败");
    let img = chroma_media::frame_at(&out, 0.5, (160, 120)).expect("读取导出帧失败");
    let mut rgb = Vec::new();
    img.to_rgb8(&mut rgb, chroma_color::Transfer::Srgb);
    let center = |img: &chroma_color::Image, rgb: &[u8]| {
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
    chroma_media::export(&single, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("单层不透明度导出失败");
    let img = chroma_media::frame_at(&out, 0.5, (160, 120)).expect("读取导出帧失败");
    let mut rgb = Vec::new();
    img.to_rgb8(&mut rgb, chroma_color::Transfer::Srgb);
    let c = center(&img, &rgb);
    assert!(c.2 > 40 && c.2 < 170 && c.0 < 80, "半透明蓝色应压暗：{c:?}");
}

/// 无损 / 编码选项组合：H.264+MP4+ALAC、H.265+MKV+FLAC，都要能正常出片。
#[test]
fn export_lossless_combinations() {
    if !chroma_media::available() {
        eprintln!("跳过：没有找到 ffmpeg / ffprobe");
        return;
    }
    use chroma_media::{AudioMode, Codec, Container};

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
            lossless: true,
            pixel_format: chroma_media::PixelFormat::Yuv420p,
            color_space: chroma_media::ColorSpace::Rec709,
            color_range: chroma_media::ColorRange::Limited,
            codec,
            speed: chroma_media::Speed::Ultra,
            container,
            audio: AudioMode::Lossless,
            hardware: false,
            threads: 0,
            crop: Default::default(),
        };
        let mut identity = |_img: &mut chroma_color::Image, _t: f64| {};
        chroma_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
            .unwrap_or_else(|e| panic!("{name} 导出失败：{e}"));
        assert!(out.is_file(), "{name} 没有生成");
        let info = chroma_media::probe(&out).unwrap_or_else(|e| panic!("{name} 探测失败：{e}"));
        assert!(info.has_audio, "{name} 丢失音轨");
        assert_eq!((info.width, info.height), (160, 120));
    }
}

/// 各种常见容器/编码都能导入（探测 + 解出一帧）。
#[test]
fn imports_common_formats() {
    if !chroma_media::available() {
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

        let info = chroma_media::probe(&file).unwrap_or_else(|e| panic!("{ext} 探测失败：{e}"));
        assert_eq!((info.width, info.height), (128, 96), "{ext} 分辨率不对");
        let frames = chroma_media::decode_clip(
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
    if !chroma_media::available() {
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
                kind: chroma_media::project::MediaKind::Audio,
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
    let mut identity = |_img: &mut chroma_color::Image, _t: f64| {};
    chroma_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
        .expect("导出失败");
    let info = chroma_media::probe(&out).expect("探测失败");
    assert!(info.has_audio, "输出应带音轨");
    // 2s 素材按 2× 播放 → 时间轴 1s。
    assert!((info.duration - 1.0).abs() < 0.35, "输出时长 {}", info.duration);
}

/// 导出规格与色彩标签：像素格式、profile 和 nclx 元数据必须真实写进文件。
#[test]
fn export_pixel_format_and_color_tags() {
    use chroma_media::{Codec, ColorRange, ColorSpace, Container, PixelFormat};

    if !chroma_media::available() {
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
    ];

    for (codec, container, pixel_format, color_space, color_range, name, expected) in cases {
        let out = dir.join(name);
        let settings = ExportSettings {
            width: 160,
            height: 120,
            fps: 25.0,
            pixel_format,
            color_space,
            color_range,
            codec,
            container,
            hardware: false,
            audio: chroma_media::AudioMode::Mute,
            ..Default::default()
        };
        let mut identity = |_img: &mut chroma_color::Image, _t: f64| {};
        chroma_media::export(&project, &out, &settings, &mut identity, &mut |_, _| {})
            .unwrap_or_else(|e| panic!("{name} 导出失败：{e}"));

        let output = Command::new(chroma_media::tool_path("ffprobe"))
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
    if !chroma_media::available() {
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
        chroma_media::StreamDecoder::open(&src, 0.0, 2.0, (160, 90), (320, 180), 30.0, 0.5)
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
