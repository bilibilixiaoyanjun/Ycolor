//! 双端共用的调色面板 schema。
//!
//! 面板顺序、控件名称、取值区间与步进都只在这里定义一次：
//! Windows 端直接遍历 `panels()` 渲染，Android 端读取 `to_json()` 生成的
//! `panels.json` 资源渲染，从而保证两端 UI 一致。
//!
//! `key` 是形如 `basic.exposure` / `hsl.blue.saturation` 的点分路径，
//! `get_value` / `set_value` 负责把它映射到 `GradeParams` 上。

use chroma_color::{Band, Basic, Detail, Effects, GradeParams, Hsl, Wheel};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Control {
    pub key: String,
    pub label: String,
    pub min: f32,
    pub max: f32,
    pub step: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Panel {
    pub title: String,
    pub controls: Vec<Control>,
}

#[derive(Serialize)]
struct Schema {
    version: u32,
    panels: Vec<JsonPanel>,
}

#[derive(Serialize)]
struct JsonPanel {
    title: String,
    controls: Vec<JsonControl>,
}

#[derive(Serialize)]
struct JsonControl {
    key: String,
    label: String,
    min: f32,
    max: f32,
    step: f32,
    /// 默认值直接取自 Rust 内核，避免 Android 端重复维护默认参数。
    default: f32,
}

fn ctl(key: &str, label: &str, min: f32, max: f32, step: f32) -> Control {
    Control {
        key: key.to_string(),
        label: label.to_string(),
        min,
        max,
        step,
    }
}

/// 完整的 Lr 风格面板（局部调整是列表式编辑，不在这里）。
pub fn panels() -> Vec<Panel> {
    let basic = Panel {
        title: "基础".into(),
        controls: vec![
            ctl("basic.temp", "色温", 2000.0, 50000.0, 50.0),
            ctl("basic.tint", "色调", -150.0, 150.0, 1.0),
            ctl("basic.exposure", "曝光", -5.0, 5.0, 0.05),
            ctl("basic.contrast", "对比度", -100.0, 100.0, 1.0),
            ctl("basic.highlights", "高光", -100.0, 100.0, 1.0),
            ctl("basic.shadows", "阴影", -100.0, 100.0, 1.0),
            ctl("basic.whites", "白色", -100.0, 100.0, 1.0),
            ctl("basic.blacks", "黑色", -100.0, 100.0, 1.0),
            ctl("basic.texture", "纹理", -100.0, 100.0, 1.0),
            ctl("basic.clarity", "清晰度", -100.0, 100.0, 1.0),
            ctl("basic.dehaze", "去朦胧", -100.0, 100.0, 1.0),
            ctl("basic.vibrance", "鲜艳度", -100.0, 100.0, 1.0),
            ctl("basic.saturation", "饱和度", -100.0, 100.0, 1.0),
        ],
    };

    let mut hsl = Panel {
        title: "HSL".into(),
        controls: Vec::with_capacity(24),
    };
    for (name, label) in [
        ("red", "红"),
        ("orange", "橙"),
        ("yellow", "黄"),
        ("green", "绿"),
        ("aqua", "浅绿"),
        ("blue", "蓝"),
        ("purple", "紫"),
        ("magenta", "品红"),
    ] {
        hsl.controls.push(ctl(
            &format!("hsl.{name}.hue"),
            &format!("{label} 色相"),
            -100.0,
            100.0,
            1.0,
        ));
        hsl.controls.push(ctl(
            &format!("hsl.{name}.saturation"),
            &format!("{label} 饱和度"),
            -100.0,
            100.0,
            1.0,
        ));
        hsl.controls.push(ctl(
            &format!("hsl.{name}.luminance"),
            &format!("{label} 明度"),
            -100.0,
            100.0,
            1.0,
        ));
    }

    let curve = Panel {
        title: "色调曲线".into(),
        controls: vec![
            ctl("curve.shadow", "阴影", -100.0, 100.0, 1.0),
            ctl("curve.dark", "暗调", -100.0, 100.0, 1.0),
            ctl("curve.light", "亮调", -100.0, 100.0, 1.0),
            ctl("curve.highlight", "高光", -100.0, 100.0, 1.0),
        ],
    };

    let mut grading = Panel {
        title: "颜色分级".into(),
        controls: Vec::with_capacity(11),
    };
    for (name, label) in [
        ("shadows", "阴影"),
        ("midtones", "中间调"),
        ("highlights", "高光"),
        ("global", "全局"),
    ] {
        grading.controls.push(ctl(
            &format!("grading.{name}.hue"),
            &format!("{label} 色相"),
            0.0,
            360.0,
            1.0,
        ));
        grading.controls.push(ctl(
            &format!("grading.{name}.saturation"),
            &format!("{label} 饱和度"),
            0.0,
            100.0,
            1.0,
        ));
        grading.controls.push(ctl(
            &format!("grading.{name}.luminance"),
            &format!("{label} 明度"),
            -100.0,
            100.0,
            1.0,
        ));
    }
    grading.controls.push(ctl("grading.blending", "混合", 0.0, 100.0, 1.0));
    grading.controls.push(ctl("grading.balance", "平衡", -100.0, 100.0, 1.0));

    let detail = Panel {
        title: "细节".into(),
        controls: vec![
            ctl("detail.sharpen_amount", "锐化量", 0.0, 150.0, 1.0),
            ctl("detail.sharpen_radius", "锐化半径", 0.5, 3.0, 0.1),
            ctl("detail.sharpen_detail", "锐化细节", 0.0, 100.0, 1.0),
            ctl("detail.sharpen_masking", "锐化蒙版", 0.0, 100.0, 1.0),
            ctl("detail.noise_luminance", "明亮度降噪", 0.0, 100.0, 1.0),
            ctl("detail.noise_luminance_detail", "明亮度细节", 0.0, 100.0, 1.0),
            ctl("detail.noise_color", "颜色降噪", 0.0, 100.0, 1.0),
            ctl("detail.noise_color_detail", "颜色细节", 0.0, 100.0, 1.0),
        ],
    };

    let effects = Panel {
        title: "效果".into(),
        controls: vec![
            ctl("effects.grain_amount", "颗粒量", 0.0, 100.0, 1.0),
            ctl("effects.grain_size", "颗粒大小", 0.0, 100.0, 1.0),
            ctl("effects.grain_roughness", "颗粒粗糙度", 0.0, 100.0, 1.0),
            ctl("effects.vignette_amount", "暗角量", -100.0, 100.0, 1.0),
            ctl("effects.vignette_midpoint", "暗角中点", 0.0, 100.0, 1.0),
            ctl("effects.vignette_feather", "暗角羽化", 0.0, 100.0, 1.0),
            ctl("effects.vignette_highlights", "暗角高光保护", 0.0, 100.0, 1.0),
        ],
    };

    let lut = Panel {
        title: "LUT".into(),
        controls: vec![ctl("lut.strength", "强度", 0.0, 100.0, 1.0)],
    };

    vec![basic, hsl, curve, grading, detail, effects, lut]
}

/// 导出给 Android 端消费的 schema JSON（含默认值）。
pub fn to_json() -> String {
    let defaults = GradeParams::default();
    let panels = panels()
        .into_iter()
        .map(|p| JsonPanel {
            title: p.title,
            controls: p
                .controls
                .into_iter()
                .map(|c| {
                    let default = get_value(&defaults, &c.key);
                    JsonControl {
                        key: c.key,
                        label: c.label,
                        min: c.min,
                        max: c.max,
                        step: c.step,
                        default,
                    }
                })
                .collect(),
        })
        .collect();
    let schema = Schema { version: 1, panels };
    serde_json::to_string_pretty(&schema).expect("schema 序列化失败")
}

fn band<'a>(h: &'a Hsl, name: &str) -> Option<&'a Band> {
    Some(match name {
        "red" => &h.red,
        "orange" => &h.orange,
        "yellow" => &h.yellow,
        "green" => &h.green,
        "aqua" => &h.aqua,
        "blue" => &h.blue,
        "purple" => &h.purple,
        "magenta" => &h.magenta,
        _ => return None,
    })
}

fn band_mut<'a>(h: &'a mut Hsl, name: &str) -> Option<&'a mut Band> {
    Some(match name {
        "red" => &mut h.red,
        "orange" => &mut h.orange,
        "yellow" => &mut h.yellow,
        "green" => &mut h.green,
        "aqua" => &mut h.aqua,
        "blue" => &mut h.blue,
        "purple" => &mut h.purple,
        "magenta" => &mut h.magenta,
        _ => return None,
    })
}

fn wheel<'a>(g: &'a chroma_color::ColorGrading, name: &str) -> Option<&'a Wheel> {
    Some(match name {
        "shadows" => &g.shadows,
        "midtones" => &g.midtones,
        "highlights" => &g.highlights,
        "global" => &g.global,
        _ => return None,
    })
}

fn wheel_mut<'a>(g: &'a mut chroma_color::ColorGrading, name: &str) -> Option<&'a mut Wheel> {
    Some(match name {
        "shadows" => &mut g.shadows,
        "midtones" => &mut g.midtones,
        "highlights" => &mut g.highlights,
        "global" => &mut g.global,
        _ => return None,
    })
}

fn basic_get(b: &Basic, f: &str) -> Option<f32> {
    Some(match f {
        "temp" => b.temp,
        "tint" => b.tint,
        "exposure" => b.exposure,
        "contrast" => b.contrast,
        "highlights" => b.highlights,
        "shadows" => b.shadows,
        "whites" => b.whites,
        "blacks" => b.blacks,
        "texture" => b.texture,
        "clarity" => b.clarity,
        "dehaze" => b.dehaze,
        "vibrance" => b.vibrance,
        "saturation" => b.saturation,
        _ => return None,
    })
}

fn basic_set(b: &mut Basic, f: &str, v: f32) -> bool {
    let slot = match f {
        "temp" => &mut b.temp,
        "tint" => &mut b.tint,
        "exposure" => &mut b.exposure,
        "contrast" => &mut b.contrast,
        "highlights" => &mut b.highlights,
        "shadows" => &mut b.shadows,
        "whites" => &mut b.whites,
        "blacks" => &mut b.blacks,
        "texture" => &mut b.texture,
        "clarity" => &mut b.clarity,
        "dehaze" => &mut b.dehaze,
        "vibrance" => &mut b.vibrance,
        "saturation" => &mut b.saturation,
        _ => return false,
    };
    *slot = v;
    true
}

fn detail<'a>(d: &'a Detail, f: &str) -> Option<&'a f32> {
    Some(match f {
        "sharpen_amount" => &d.sharpen_amount,
        "sharpen_radius" => &d.sharpen_radius,
        "sharpen_detail" => &d.sharpen_detail,
        "sharpen_masking" => &d.sharpen_masking,
        "noise_luminance" => &d.noise_luminance,
        "noise_luminance_detail" => &d.noise_luminance_detail,
        "noise_color" => &d.noise_color,
        "noise_color_detail" => &d.noise_color_detail,
        _ => return None,
    })
}

fn effects<'a>(e: &'a Effects, f: &str) -> Option<&'a f32> {
    Some(match f {
        "grain_amount" => &e.grain_amount,
        "grain_size" => &e.grain_size,
        "grain_roughness" => &e.grain_roughness,
        "vignette_amount" => &e.vignette_amount,
        "vignette_midpoint" => &e.vignette_midpoint,
        "vignette_feather" => &e.vignette_feather,
        "vignette_highlights" => &e.vignette_highlights,
        _ => return None,
    })
}

/// 读取某个 key 的当前值；未知 key 返回 0。
pub fn get_value(p: &GradeParams, key: &str) -> f32 {
    let s: Vec<&str> = key.split('.').collect();
    let v = match s.as_slice() {
        ["basic", f] => basic_get(&p.basic, f),
        ["hsl", name, f] => band(&p.hsl, name).and_then(|b| match *f {
            "hue" => Some(b.hue),
            "saturation" => Some(b.saturation),
            "luminance" => Some(b.luminance),
            _ => None,
        }),
        ["curve", f] => Some(match *f {
            "shadow" => p.curve.shadow,
            "dark" => p.curve.dark,
            "light" => p.curve.light,
            "highlight" => p.curve.highlight,
            _ => return 0.0,
        }),
        ["grading", name, f] => wheel(&p.grading, name).and_then(|w| match *f {
            "hue" => Some(w.hue),
            "saturation" => Some(w.saturation),
            "luminance" => Some(w.luminance),
            _ => None,
        }),
        ["grading", f] => Some(match *f {
            "blending" => p.grading.blending,
            "balance" => p.grading.balance,
            _ => return 0.0,
        }),
        ["detail", f] => detail(&p.detail, f).copied(),
        ["effects", f] => effects(&p.effects, f).copied(),
        ["lut", "strength"] => Some(p.lut.strength),
        _ => None,
    };
    v.unwrap_or(0.0)
}

/// 写入某个 key 的值；未知 key 返回 false。
pub fn set_value(p: &mut GradeParams, key: &str, value: f32) -> bool {
    let s: Vec<&str> = key.split('.').collect();
    match s.as_slice() {
        ["basic", f] => basic_set(&mut p.basic, f, value),
        ["hsl", name, f] => {
            let Some(b) = band_mut(&mut p.hsl, name) else {
                return false;
            };
            let slot = match *f {
                "hue" => &mut b.hue,
                "saturation" => &mut b.saturation,
                "luminance" => &mut b.luminance,
                _ => return false,
            };
            *slot = value;
            true
        }
        ["curve", f] => {
            let slot = match *f {
                "shadow" => &mut p.curve.shadow,
                "dark" => &mut p.curve.dark,
                "light" => &mut p.curve.light,
                "highlight" => &mut p.curve.highlight,
                _ => return false,
            };
            *slot = value;
            true
        }
        ["grading", name, f] => {
            let Some(w) = wheel_mut(&mut p.grading, name) else {
                return false;
            };
            let slot = match *f {
                "hue" => &mut w.hue,
                "saturation" => &mut w.saturation,
                "luminance" => &mut w.luminance,
                _ => return false,
            };
            *slot = value;
            true
        }
        ["grading", f] => {
            let slot = match *f {
                "blending" => &mut p.grading.blending,
                "balance" => &mut p.grading.balance,
                _ => return false,
            };
            *slot = value;
            true
        }
        ["detail", f] => {
            let Some(slot) = detail_mut(&mut p.detail, f) else {
                return false;
            };
            *slot = value;
            true
        }
        ["effects", f] => {
            let Some(slot) = effects_mut(&mut p.effects, f) else {
                return false;
            };
            *slot = value;
            true
        }
        ["lut", "strength"] => {
            p.lut.strength = value;
            true
        }
        _ => false,
    }
}

fn detail_mut<'a>(d: &'a mut Detail, f: &str) -> Option<&'a mut f32> {
    Some(match f {
        "sharpen_amount" => &mut d.sharpen_amount,
        "sharpen_radius" => &mut d.sharpen_radius,
        "sharpen_detail" => &mut d.sharpen_detail,
        "sharpen_masking" => &mut d.sharpen_masking,
        "noise_luminance" => &mut d.noise_luminance,
        "noise_luminance_detail" => &mut d.noise_luminance_detail,
        "noise_color" => &mut d.noise_color,
        "noise_color_detail" => &mut d.noise_color_detail,
        _ => return None,
    })
}

fn effects_mut<'a>(e: &'a mut Effects, f: &str) -> Option<&'a mut f32> {
    Some(match f {
        "grain_amount" => &mut e.grain_amount,
        "grain_size" => &mut e.grain_size,
        "grain_roughness" => &mut e.grain_roughness,
        "vignette_amount" => &mut e.vignette_amount,
        "vignette_midpoint" => &mut e.vignette_midpoint,
        "vignette_feather" => &mut e.vignette_feather,
        "vignette_highlights" => &mut e.vignette_highlights,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_schema_key_roundtrips() {
        let mut p = GradeParams::default();
        for panel in panels() {
            for c in &panel.controls {
                assert!(set_value(&mut p, &c.key, 12.5), "无法写入 {}", c.key);
                assert_eq!(get_value(&p, &c.key), 12.5, "读取不一致 {}", c.key);
                assert!(c.min < c.max, "区间非法 {}", c.key);
                assert!(c.step > 0.0, "步进非法 {}", c.key);
            }
        }
    }

    #[test]
    fn unknown_key_is_rejected() {
        let mut p = GradeParams::default();
        assert!(!set_value(&mut p, "basic.nope", 1.0));
        assert_eq!(get_value(&p, "basic.nope"), 0.0);
    }

    #[test]
    fn json_contains_all_keys() {
        let json = to_json();
        for panel in panels() {
            for c in &panel.controls {
                assert!(json.contains(&c.key), "JSON 缺少 {}", c.key);
            }
        }
    }
}
