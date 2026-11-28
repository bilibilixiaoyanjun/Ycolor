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
            chroma444: true,
            depth10: false,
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
            10.0,
            &std::sync::atomic::AtomicBool::new(false),
            |_| {},
        )
        .unwrap_or_else(|e| panic!("{ext} 解码失败：{e}"));
        assert!(!frames.is_empty(), "{ext} 没解出画面");
        assert_eq!(frames[0].len(), 64 * 48 * 3);
    }
}
