//! GPU 与 CPU 参考实现的逐像素对齐测试。
//!
//! 没有可用 GPU 适配器时直接跳过（CI 环境常见），有适配器则必须一致。

use chroma_color::color::srgb_to_linear;
use chroma_color::{CurveParams, GradeParams, Image, Wheel};
use chroma_gpu::Gpu;

/// 覆盖全色相与全亮度范围的合成测试图。
fn test_image(w: usize, h: usize) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let v = (y as f32 + 0.5) / h as f32;
            // 三个通道用不同频率的正弦，保证既有高饱和也有接近灰的像素。
            let r = 0.5 + 0.5 * (u * 6.28 + v * 1.7).sin();
            let g = 0.5 + 0.5 * (u * 3.1 - v * 4.3).sin();
            let b = 0.5 + 0.5 * (u * 1.9 + v * 2.9).cos();
            img.set_px(
                x,
                y,
                [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)],
            );
        }
    }
    img
}

fn basic_params() -> GradeParams {
    let mut p = GradeParams::default();
    p.basic.temp = 7600.0;
    p.basic.tint = 6.0;
    p.basic.exposure = 0.12;
    p.basic.contrast = 22.0;
    p.basic.highlights = -38.0;
    p.basic.shadows = 32.0;
    p.basic.whites = 12.0;
    p.basic.blacks = -9.0;
    p.basic.vibrance = 22.0;
    p.basic.saturation = 8.0;
    p
}

fn curve_params() -> CurveParams {
    CurveParams {
        highlight: -10.0,
        light: 6.0,
        dark: -4.0,
        shadow: 12.0,
        point_rgb: vec![[0.25, 0.2], [0.75, 0.82]],
        point_blue: vec![[0.4, 0.45]],
        ..CurveParams::default()
    }
}

fn full_params() -> GradeParams {
    let mut p = basic_params();

    p.hsl.red.hue = -6.0;
    p.hsl.orange.saturation = 14.0;
    p.hsl.blue.saturation = 25.0;
    p.hsl.green.luminance = -12.0;
    p.hsl.aqua.hue = 9.0;

    p.curve = curve_params();

    p.grading.shadows = Wheel {
        hue: 210.0,
        saturation: 18.0,
        luminance: -4.0,
    };
    p.grading.midtones = Wheel {
        hue: 40.0,
        saturation: 8.0,
        luminance: 0.0,
    };
    p.grading.highlights = Wheel {
        hue: 30.0,
        saturation: 12.0,
        luminance: 5.0,
    };
    p.grading.blending = 55.0;
    p.grading.balance = 10.0;

    p.effects.grain_amount = 16.0;
    p.effects.grain_size = 30.0;
    p.effects.grain_roughness = 40.0;
    p.effects.vignette_amount = -22.0;
    p.effects.vignette_midpoint = 50.0;
    p.effects.vignette_feather = 50.0;
    p.effects.vignette_highlights = 30.0;
    p
}

fn measure(name: &str, p: &GradeParams) -> Option<f32> {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[{name}] 跳过 GPU 对齐：{e}");
            return None;
        }
    };
    let (w, h) = (37usize, 23usize);
    let img = test_image(w, h);
    let mut cpu = img.clone();
    chroma_color::apply(&mut cpu, p);
    let g = gpu.grade(&img, p).expect("GPU 调色失败");

    assert_eq!((g.width, g.height), (w, h));
    let mut worst = 0f32;
    let mut worst_at = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let a = cpu.px(x, y);
            let b = g.px(x, y);
            for c in 0..3 {
                let d = (a[c] - b[c]).abs();
                if d > worst {
                    worst = d;
                    worst_at = (x, y);
                }
            }
        }
    }
    eprintln!("[{name}] 最大绝对误差 {worst:.3e} @ {worst_at:?}");
    Some(worst)
}

fn assert_close(name: &str, p: &GradeParams) {
    let tol = 2e-4f32;
    if let Some(worst) = measure(name, p) {
        assert!(worst <= tol, "[{name}] GPU 与 CPU 偏差 {worst:.3e} 超过容差 {tol:.3e}");
    }
}

#[test]
fn parity_identity() {
    assert_close("identity", &GradeParams::default());
}

#[test]
fn parity_basic() {
    assert_close("basic", &basic_params());
}

#[test]
fn parity_curve() {
    let mut p = GradeParams::default();
    p.curve = curve_params();
    assert_close("curve", &p);
}

#[test]
fn parity_hsl() {
    let mut p = GradeParams::default();
    p.hsl.red.hue = -6.0;
    p.hsl.orange.saturation = 14.0;
    p.hsl.blue.saturation = 25.0;
    p.hsl.green.luminance = -12.0;
    p.hsl.aqua.hue = 9.0;
    assert_close("hsl", &p);
}

#[test]
fn parity_grading() {
    let mut p = GradeParams::default();
    p.grading.shadows = Wheel {
        hue: 210.0,
        saturation: 18.0,
        luminance: -4.0,
    };
    p.grading.highlights = Wheel {
        hue: 30.0,
        saturation: 12.0,
        luminance: 5.0,
    };
    p.grading.blending = 55.0;
    p.grading.balance = 10.0;
    assert_close("grading", &p);
}

#[test]
fn parity_grain() {
    let mut p = GradeParams::default();
    p.effects.grain_amount = 16.0;
    p.effects.grain_size = 30.0;
    p.effects.grain_roughness = 40.0;
    assert_close("grain", &p);
}

#[test]
fn parity_vignette() {
    let mut p = GradeParams::default();
    p.effects.vignette_amount = -22.0;
    p.effects.vignette_midpoint = 50.0;
    p.effects.vignette_feather = 50.0;
    p.effects.vignette_highlights = 30.0;
    assert_close("vignette", &p);
}

#[test]
fn parity_all_pixelwise() {
    assert_close("full", &full_params());
}

/// 预览快路径的 CPU 参考：8bit sRGB 输入 → 解码 → 调色 → 编码回 8bit。
fn cpu_preview(
    rgb8: &[u8],
    w: usize,
    h: usize,
    p: &GradeParams,
    time: Option<f64>,
    lut: Option<&chroma_color::lut::Lut>,
) -> Vec<u8> {
    let mut img = Image::new(w, h);
    for (i, px) in img.data.iter_mut().enumerate() {
        let o = i * 3;
        *px = [
            srgb_to_linear(rgb8[o] as f32 / 255.0),
            srgb_to_linear(rgb8[o + 1] as f32 / 255.0),
            srgb_to_linear(rgb8[o + 2] as f32 / 255.0),
        ];
    }
    chroma_color::apply_at(&mut img, p, time);
    if let Some(l) = lut {
        chroma_color::lut::apply(&mut img, l, p.lut.strength);
    }
    let mut out = Vec::with_capacity(w * h * 4);
    for px in &img.data {
        for c in 0..3 {
            let v = chroma_color::color::linear_to_srgb(px[c]).clamp(0.0, 1.0);
            out.push((v * 255.0).round() as u8);
        }
        out.push(255);
    }
    out
}

/// 局部蒙版走 GPU 预览路径时与 CPU 逐像素一致（8bit 量化差 2 LSB 以内）。
fn assert_preview_close(name: &str, p: &GradeParams) {
    assert_preview_close_lut(name, p, None);
}

fn assert_preview_close_lut(
    name: &str,
    p: &GradeParams,
    lut: Option<&chroma_color::lut::Lut>,
) {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[{name}] 跳过 GPU 对齐：{e}");
            return;
        }
    };
    let (w, h) = (37usize, 23usize);
    let mut rgb8 = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            rgb8.push(((x * 7 + y * 3) % 256) as u8);
            rgb8.push(((x * 2 + y * 11 + 40) % 256) as u8);
            rgb8.push((255 - (x * 5 + y * 9) % 256) as u8);
        }
    }
    let cpu = cpu_preview(&rgb8, w, h, p, Some(1.0), lut);
    let gpu_out = gpu
        .grade_preview(&rgb8, w, h, p, Some(1.0), lut, None)
        .expect("GPU 预览调色失败");
    let mut worst = 0u8;
    for (a, b) in cpu.iter().zip(gpu_out.iter()) {
        let d = a.abs_diff(*b);
        if d > worst {
            worst = d;
        }
    }
    eprintln!("[{name}] 预览最大量化误差 {worst} LSB");
    assert!(worst <= 2, "[{name}] GPU 预览与 CPU 偏差 {worst} LSB 超过容差 2");
}

#[test]
fn parity_local_linear_preview() {
    let mut p = basic_params();
    p.local.push(chroma_color::LocalAdjustment {
        name: "线性".into(),
        start: 0.0,
        end: 0.0,
        mask: chroma_color::mask::Mask::Linear {
            x0: 0.15,
            y0: 0.1,
            x1: 0.85,
            y1: 0.9,
            invert: false,
        },
        correction: chroma_color::Correction {
            exposure: 1.0,
            contrast: 15.0,
            highlights: -20.0,
            saturation: 10.0,
            temp: 3200.0,
            ..chroma_color::Correction::default()
        },
        ..Default::default()
    });
    p.local.push(chroma_color::LocalAdjustment {
        name: "径向".into(),
        mask: chroma_color::mask::Mask::Radial {
            cx: 0.5,
            cy: 0.5,
            rx: 0.4,
            ry: 0.25,
            angle_deg: 30.0,
            feather: 0.6,
            invert: true,
        },
        correction: chroma_color::Correction {
            exposure: -0.5,
            shadows: 25.0,
            ..chroma_color::Correction::default()
        },
        ..Default::default()
    });
    assert_preview_close("local-linear-radial", &p);
}

#[test]
fn parity_local_brush_preview() {
    use chroma_color::mask::{Dab, Mask};
    let mut p = GradeParams::default();
    p.local.push(chroma_color::LocalAdjustment {
        name: "画笔".into(),
        mask: Mask::Brush {
            dabs: vec![
                Dab { x: 0.3, y: 0.3, radius: 0.25, flow: 0.8, erase: false },
                Dab { x: 0.6, y: 0.5, radius: 0.3, flow: 0.6, erase: false },
                Dab { x: 0.5, y: 0.4, radius: 0.1, flow: 1.0, erase: true },
            ],
            invert: false,
        },
        correction: chroma_color::Correction {
            exposure: 0.8,
            contrast: -10.0,
            saturation: -20.0,
            ..chroma_color::Correction::default()
        },
        ..Default::default()
    });
    assert_preview_close("local-brush", &p);
}

/// 1D 胶片 LUT 在 GPU 预览路径上与 CPU 一致。#[test]
fn parity_lut_1d_preview() {
    let lut = chroma_color::lut::Lut::parse(
        "LUT_1D_SIZE 4\n0 0 0\n0.2 0.3 0.4\n0.7 0.6 0.5\n1 1 1\n",
    )
    .expect("解析 1D LUT 失败");
    let mut p = basic_params();
    p.lut.path = "test-1d.cube".into();
    p.lut.strength = 80.0;
    assert_preview_close_lut("lut-1d", &p, Some(&lut));
}

/// 3D 胶片 LUT（含非默认输入域）在 GPU 预览路径上与 CPU 一致。
#[test]
fn parity_lut_3d_preview() {
    // DOMAIN_MAX 取 0.9，顺带验证归一化与 CPU 的 norm 一致。
    let mut text = String::from("TITLE \"test\"\nLUT_3D_SIZE 3\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 0.9 0.9 0.9\n");
    for b in 0..3 {
        for g in 0..3 {
            for r in 0..3 {
                // 轻微偏色，确保不是恒等表。
                let rf = r as f32 / 2.0 * 0.9;
                let gf = (g as f32 / 2.0) * 0.8 + 0.1;
                let bf = (b as f32 / 2.0) * 0.7 + 0.2;
                text.push_str(&format!("{rf:.4} {gf:.4} {bf:.4}\n"));
            }
        }
    }
    let lut = chroma_color::lut::Lut::parse(&text).expect("解析 3D LUT 失败");
    let mut p = basic_params();
    p.lut.path = "test-3d.cube".into();
    p.lut.strength = 65.0;
    assert_preview_close_lut("lut-3d", &p, Some(&lut));
}

/// 空间类（纹理/清晰度/去朦胧）单项与组合都要与 CPU 一致。
fn spatial_params(texture: f32, clarity: f32, dehaze: f32) -> GradeParams {
    let mut p = basic_params();
    p.basic.texture = texture;
    p.basic.clarity = clarity;
    p.basic.dehaze = dehaze;
    p
}

#[test]
fn parity_texture() {
    assert_close("texture", &spatial_params(45.0, 0.0, 0.0));
}

#[test]
fn parity_clarity() {
    assert_close("clarity", &spatial_params(0.0, 55.0, 0.0));
}

#[test]
fn parity_dehaze() {
    assert_close("dehaze", &spatial_params(0.0, 0.0, 40.0));
}

#[test]
fn parity_dehaze_negative() {
    assert_close("dehaze-negative", &spatial_params(0.0, 0.0, -30.0));
}

#[test]
fn parity_spatial_all() {
    assert_close("spatial-all", &spatial_params(30.0, 40.0, 25.0));
}

#[test]
fn parity_spatial_preview() {
    assert_preview_close("spatial-preview", &spatial_params(30.0, 40.0, 25.0));
}

/// 细节类（锐化/降噪）参数；双边滤波的 exp 精度差允许略大的容差。
fn detail_params(sharpen: f32, noise_luma: f32, noise_color: f32) -> GradeParams {
    let mut p = basic_params();
    p.detail.sharpen_amount = sharpen;
    p.detail.sharpen_radius = 1.2;
    p.detail.sharpen_detail = 40.0;
    p.detail.sharpen_masking = 25.0;
    p.detail.noise_luminance = noise_luma;
    p.detail.noise_color = noise_color;
    p
}

fn assert_close_tol(name: &str, p: &GradeParams, tol: f32) {
    if let Some(worst) = measure(name, p) {
        assert!(worst <= tol, "[{name}] GPU 与 CPU 偏差 {worst:.3e} 超过容差 {tol:.3e}");
    }
}

#[test]
fn parity_sharpen() {
    assert_close_tol("sharpen", &detail_params(90.0, 0.0, 0.0), 5e-4);
}

#[test]
fn parity_denoise_luminance() {
    assert_close_tol("denoise-luma", &detail_params(0.0, 60.0, 0.0), 5e-4);
}

#[test]
fn parity_denoise_color() {
    assert_close_tol("denoise-color", &detail_params(0.0, 0.0, 70.0), 5e-4);
}

#[test]
fn parity_detail_all() {
    assert_close_tol("detail-all", &detail_params(80.0, 55.0, 65.0), 1e-3);
}

#[test]
fn parity_detail_preview() {
    assert_preview_close("detail-preview", &detail_params(80.0, 55.0, 65.0));
}


/// 非默认输入空间（P3）：GPU 用 OCIO 等价矩阵解码，整条预览链路必须和
/// CPU 的「OCIO 解码 → 调色 → sRGB 编码」一致（8bit 量化差 3 LSB 以内）。
#[test]
fn parity_matrix_input_preview() {
    let settings = chroma_color::ColorSettings {
        input: "sRGB Encoded P3-D65".to_string(),
        ..Default::default()
    };
    let matrix = match chroma_color::ocio::input_matrix(&settings) {
        Some(m) => m,
        None => {
            eprintln!("[matrix] 配置里没有 P3，跳过");
            return;
        }
    };
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[matrix] 跳过 GPU 对齐：{e}");
            return;
        }
    };
    let (w, h) = (37usize, 23usize);
    let mut rgb8 = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            rgb8.push(((x * 7 + y * 3) % 256) as u8);
            rgb8.push(((x * 2 + y * 11 + 40) % 256) as u8);
            rgb8.push((255 - (x * 5 + y * 9) % 256) as u8);
        }
    }
    let p = full_params();
    let pipe = chroma_color::ColorPipeline::new(&settings);
    let mut img = pipe.decode(&rgb8, w, h);
    chroma_color::apply_at(&mut img, &p, Some(1.0));
    let mut cpu = Vec::new();
    pipe.to_rgb8(&img, &mut cpu);
    let gpu_out = gpu
        .grade_preview(&rgb8, w, h, &p, Some(1.0), None, Some(&matrix))
        .expect("GPU 预览调色失败");
    let mut worst = 0u8;
    for i in 0..w * h {
        for c in 0..3 {
            worst = worst.max(cpu[i * 3 + c].abs_diff(gpu_out[i * 4 + c]));
        }
    }
    eprintln!("[matrix] 预览最大量化误差 {worst} LSB");
    assert!(worst <= 3, "[matrix] GPU 预览与 CPU 偏差 {worst} LSB 超过容差 3");
}
