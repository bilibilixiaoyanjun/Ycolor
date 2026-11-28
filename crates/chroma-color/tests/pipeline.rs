use chroma_color::color::wb_gains;
use chroma_color::curves::PointCurve;
use chroma_color::mask::Mask;
use chroma_color::params::{Band, Correction, LocalAdjustment, Wheel};
use chroma_color::{apply, GradeParams, Image};

fn gray(v: f32, n: usize) -> Image {
    Image::filled(n, n, [v, v, v])
}

#[test]
fn default_params_are_identity() {
    let mut img = gray(0.18, 4);
    img.data[3] = [0.4, 0.2, 0.05];
    let before = img.data.clone();
    apply(&mut img, &GradeParams::default());
    for (a, b) in before.iter().zip(img.data.iter()) {
        assert!((a[0] - b[0]).abs() < 1e-6, "{a:?} != {b:?}");
        assert!((a[1] - b[1]).abs() < 1e-6);
        assert!((a[2] - b[2]).abs() < 1e-6);
    }
}

#[test]
fn exposure_is_one_stop_per_unit() {
    let mut img = gray(0.18, 2);
    let mut p = GradeParams::default();
    p.basic.exposure = 1.0;
    apply(&mut img, &p);
    assert!((img.data[0][0] - 0.36).abs() < 1e-5, "{:?}", img.data[0]);
}

#[test]
fn white_balance_neutral_at_6500() {
    let g = wb_gains(6500.0, 0.0);
    for c in g {
        assert!((c - 1.0).abs() < 0.02, "{g:?}");
    }
}

#[test]
fn raising_temperature_warms_image() {
    let mut img = gray(0.5, 2);
    let mut p = GradeParams::default();
    p.basic.temp = 9000.0;
    apply(&mut img, &p);
    let px = img.data[0];
    assert!(px[0] > px[2], "温度升高应偏暖: {px:?}");
}

#[test]
fn positive_tint_shifts_magenta() {
    // Lr 的 tint 正值是「画面加品红」，绿通道增益必须小于红/蓝。
    let g = wb_gains(6500.0, 40.0);
    assert!(g[1] < g[0] && g[1] < g[2], "{g:?}");
}

#[test]
fn channel_curve_without_origin_anchor_does_not_sag() {
    // Lr 的单通道曲线常见 (6,0)-(255,238)，补 (0,0) 锚点会把中段压塌成偏黄。
    let c = PointCurve::new(&[[6.0 / 255.0, 0.0], [1.0, 238.0 / 255.0]]);
    let mid = c.eval(0.5);
    assert!((mid - 0.4554).abs() < 0.01, "{mid}");
}

#[test]
fn full_desaturation_is_gray() {
    let mut img = Image::filled(2, 2, [0.6, 0.2, 0.1]);
    let mut p = GradeParams::default();
    p.basic.saturation = -100.0;
    apply(&mut img, &p);
    let px = img.data[0];
    assert!((px[0] - px[1]).abs() < 1e-4 && (px[1] - px[2]).abs() < 1e-4, "{px:?}");
}

#[test]
fn point_curve_hits_control_points_and_stays_monotone() {
    let c = PointCurve::new(&[[0.0, 0.0], [0.5, 0.72], [1.0, 1.0]]);
    assert!((c.eval(0.5) - 0.72).abs() < 1e-4, "{}", c.eval(0.5));
    let mut prev = 0.0;
    for i in 0..=100 {
        let v = c.eval(i as f32 / 100.0);
        assert!(v >= prev - 1e-4, "曲线应单调递增: {v} < {prev}");
        prev = v;
    }
}

#[test]
fn linear_mask_ramps_along_axis() {
    let m = Mask::Linear {
        x0: 0.0,
        y0: 0.0,
        x1: 0.0,
        y1: 1.0,
        invert: false,
    };
    assert!(m.alpha_at(0.5, 0.0, 1.0) < 0.01);
    assert!(m.alpha_at(0.5, 1.0, 1.0) > 0.99);
    let mid = m.alpha_at(0.5, 0.5, 1.0);
    assert!((mid - 0.5).abs() < 0.05, "{mid}");
}

#[test]
fn local_adjustment_only_touches_masked_area() {
    let mut img = gray(0.2, 8);
    let mut p = GradeParams::default();
    p.local.push(LocalAdjustment {
        mask: Mask::Radial {
            cx: 0.0,
            cy: 0.5,
            rx: 0.25,
            ry: 0.25,
            angle_deg: 0.0,
            feather: 0.0,
            invert: false,
        },
        correction: Correction {
            exposure: 1.0,
            ..Correction::default()
        },
        ..LocalAdjustment::default()
    });
    apply(&mut img, &p);
    let left = img.px(0, 4)[1];
    let right = img.px(7, 4)[1];
    assert!(left > 0.35, "蒙版内应提亮: {left}");
    assert!((right - 0.2).abs() < 1e-4, "蒙版外不应变化: {right}");
}

#[test]
fn color_grading_shadows_cools_dark_tones() {
    let mut img = gray(0.08, 4);
    let mut right = gray(0.08, 4);
    let mut p = GradeParams::default();
    p.grading.shadows = Wheel {
        hue: 240.0,
        saturation: 100.0,
        luminance: 0.0,
    };
    apply(&mut img, &p);
    let a = img.data[0];
    let b = right.data[0];
    assert!(a[2] > b[2], "阴影应偏蓝: {a:?}");
    assert!(a[0] < b[0], "阴影应由红向蓝偏移: {a:?}");
    right.data.clear();
}

#[test]
fn hsl_band_luminance_affects_only_that_hue() {
    let mut red = Image::filled(1, 1, [0.7, 0.1, 0.1]);
    let mut blue = Image::filled(1, 1, [0.1, 0.1, 0.7]);
    let mut p = GradeParams::default();
    p.hsl.red = Band {
        hue: 0.0,
        saturation: 0.0,
        luminance: 50.0,
    };
    apply(&mut red, &p);
    apply(&mut blue, &p);
    assert!(red.data[0][0] > 0.7, "红色应变亮: {:?}", red.data[0]);
    assert!((blue.data[0][2] - 0.7).abs() < 1e-4, "蓝色不应变: {:?}", blue.data[0]);
}

#[test]
fn params_roundtrip_json() {
    let mut p = GradeParams::default();
    p.basic.exposure = 0.35;
    p.basic.temp = 7200.0;
    p.local.push(LocalAdjustment {
        mask: Mask::Brush {
            dabs: vec![],
            invert: true,
        },
        correction: Correction {
            clarity: 20.0,
            ..Correction::default()
        },
        ..LocalAdjustment::default()
    });
    let s = serde_json::to_string(&p).unwrap();
    let back: GradeParams = serde_json::from_str(&s).unwrap();
    assert_eq!(p, back);
}

#[test]
fn partial_json_uses_defaults() {
    let p: GradeParams = serde_json::from_str(r#"{"basic":{"exposure":1.0}}"#).unwrap();
    assert_eq!(p.basic.exposure, 1.0);
    assert_eq!(p.basic.temp, 6500.0);
    assert!(p.local.is_empty());
}
