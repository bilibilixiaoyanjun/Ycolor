//! 最小验证工具：`ycolor-cli in.ppm out.ppm preset.json [--gpu]`
//! 另有 `ycolor-cli schema [out.json]`，导出双端共用的面板 schema。
//! 没有第三方图像依赖，PPM(P6) 足够用来做端到端的数值比对。
//! 默认走 CPU 参考实现，加 `--gpu` 走 wgpu 后端，便于双端对齐。

use std::env;
use std::fs;
use std::process::ExitCode;

use ycolor_color::{apply, GradeParams, Image, Transfer};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();

    if args.get(1).map(String::as_str) == Some("schema") {
        let json = ycolor_ui::to_json();
        return match args.get(2) {
            Some(path) => match fs::write(path, json) {
                Ok(()) => {
                    println!("已导出面板 schema {path}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("写入失败: {e}");
                    ExitCode::FAILURE
                }
            },
            None => {
                println!("{json}");
                ExitCode::SUCCESS
            }
        };
    }

    if args.len() < 4 {
        eprintln!("用法: ycolor-cli <in.ppm> <out.ppm> <preset.json> [--gpu]");
        eprintln!("      ycolor-cli schema [out.json]");
        return ExitCode::FAILURE;
    }
    let (input, output, preset_path) = (&args[1], &args[2], &args[3]);
    let use_gpu = args.iter().any(|a| a == "--gpu");

    let raw = match fs::read(input) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("读取失败 {input}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (w, h, pixels) = match parse_ppm(&raw) {
        Some(v) => v,
        None => {
            eprintln!("不是合法的 P6 PPM");
            return ExitCode::FAILURE;
        }
    };

    let preset_text = match fs::read_to_string(preset_path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("读取预设失败: {e}");
            return ExitCode::FAILURE;
        }
    };
    let params: GradeParams = match serde_json::from_str(&preset_text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("预设解析失败: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut img = Image::from_rgb8(&pixels, w, h, Transfer::Srgb);
    if use_gpu {
        let gpu = match ycolor_gpu::Gpu::new() {
            Ok(g) => g,
            Err(e) => {
                eprintln!("GPU 后端不可用（{e}），请去掉 --gpu");
                return ExitCode::FAILURE;
            }
        };
        img = match gpu.grade(&img, &params) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("GPU 调色失败: {e}");
                return ExitCode::FAILURE;
            }
        };
    } else {
        apply(&mut img, &params);
    }
    let mut out = Vec::new();
    img.to_rgb8(&mut out, Transfer::Srgb);

    if let Err(e) = fs::write(output, build_ppm(w, h, &out)) {
        eprintln!("写入失败: {e}");
        return ExitCode::FAILURE;
    }
    println!("已输出 {output} ({w}x{h})，后端: {}", if use_gpu { "gpu" } else { "cpu" });
    ExitCode::SUCCESS
}

fn parse_ppm(raw: &[u8]) -> Option<(usize, usize, Vec<u8>)> {
    let mut idx = 0usize;
    let mut tokens = Vec::new();
    // 头部三个 token：魔数、宽、高、最大值
    while tokens.len() < 4 && idx < raw.len() {
        while idx < raw.len() && raw[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx < raw.len() && raw[idx] == b'#' {
            while idx < raw.len() && raw[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }
        let start = idx;
        while idx < raw.len() && !raw[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if start == idx {
            break;
        }
        tokens.push(String::from_utf8_lossy(&raw[start..idx]).to_string());
    }
    if tokens.len() < 4 || tokens[0] != "P6" {
        return None;
    }
    let w: usize = tokens[1].parse().ok()?;
    let h: usize = tokens[2].parse().ok()?;
    let max: usize = tokens[3].parse().ok()?;
    if max != 255 {
        return None;
    }
    idx += 1; // 跳过单个空白
    let need = w * h * 3;
    if raw.len() < idx + need {
        return None;
    }
    Some((w, h, raw[idx..idx + need].to_vec()))
}

fn build_ppm(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend_from_slice(rgb);
    out
}
