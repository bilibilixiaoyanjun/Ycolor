//! 预设同步：与 Lightroom 的 `.xmp` 开发设置互转。
//!
//! Lightroom 的预设本质是一段带 `crs:` 命名空间的 XMP，字段名与滑块一一对应。
//! 这里只覆盖「调色」相关的子集（基础 / HSL / 曲线 / 颜色分级 / 细节 / 效果），
//! 蒙版、裁切、比例与 LUT 属于 Ycolor 扩展，仍由内部的 JSON 预设保存。

use std::collections::HashMap;

use crate::params::*;

/// 生成一份 Lightroom 可直接导入的预设文件内容。
pub fn to_xmp(p: &GradeParams, name: &str) -> String {
    let b = &p.basic;
    let c = &p.curve;
    let g = &p.grading;
    let d = &p.detail;
    let e = &p.effects;

    let mut s = String::new();
    s.push_str("<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n");
    s.push_str("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"Ycolor\">\n");
    s.push_str(" <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n");
    s.push_str("  <rdf:Description rdf:about=\"\"\n");
    s.push_str("    xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"\n");
    s.push_str("    crs:Version=\"16.0\"\n");
    s.push_str("    crs:ProcessVersion=\"15.4\"\n");
    s.push_str("    crs:WhiteBalance=\"Custom\"\n");
    // 本软件的色温是「相对 6500K 中性」的偏移，写上基准让重新导入时能还原。
    s.push_str("    crs:AsShotTemperature=\"6500\"\n");
    s.push_str("    crs:AsShotTint=\"0\"\n");
    attr(&mut s, "Temperature", b.temp);
    attr(&mut s, "Tint", b.tint);
    attr(&mut s, "Exposure2012", b.exposure);
    attr(&mut s, "Contrast2012", b.contrast);
    attr(&mut s, "Highlights2012", b.highlights);
    attr(&mut s, "Shadows2012", b.shadows);
    attr(&mut s, "Whites2012", b.whites);
    attr(&mut s, "Blacks2012", b.blacks);
    attr(&mut s, "Texture", b.texture);
    attr(&mut s, "Clarity2012", b.clarity);
    attr(&mut s, "Dehaze", b.dehaze);
    attr(&mut s, "Vibrance", b.vibrance);
    attr(&mut s, "Saturation", b.saturation);

    for (name, band) in [
        ("Red", &p.hsl.red),
        ("Orange", &p.hsl.orange),
        ("Yellow", &p.hsl.yellow),
        ("Green", &p.hsl.green),
        ("Aqua", &p.hsl.aqua),
        ("Blue", &p.hsl.blue),
        ("Purple", &p.hsl.purple),
        ("Magenta", &p.hsl.magenta),
    ] {
        attr(&mut s, &format!("HueAdjustment{name}"), band.hue);
        attr(
            &mut s,
            &format!("SaturationAdjustment{name}"),
            band.saturation,
        );
        attr(
            &mut s,
            &format!("LuminanceAdjustment{name}"),
            band.luminance,
        );
    }

    attr(&mut s, "ParametricShadows", c.shadow);
    attr(&mut s, "ParametricDarks", c.dark);
    attr(&mut s, "ParametricLights", c.light);
    attr(&mut s, "ParametricHighlights", c.highlight);

    let zones = [
        ("Shadow", &g.shadows),
        ("Midtone", &g.midtones),
        ("Highlight", &g.highlights),
        ("Global", &g.global),
    ];
    for (name, w) in zones {
        attr(&mut s, &format!("ColorGrade{name}Hue"), w.hue);
        attr(&mut s, &format!("ColorGrade{name}Sat"), w.saturation);
        attr(&mut s, &format!("ColorGrade{name}Lum"), w.luminance);
    }
    attr(&mut s, "ColorGradeBlending", g.blending);
    attr(&mut s, "ColorGradeBalance", g.balance);

    attr(&mut s, "SharpenAmount", d.sharpen_amount);
    attr(&mut s, "SharpenRadius", d.sharpen_radius);
    attr(&mut s, "SharpenDetail", d.sharpen_detail);
    attr(&mut s, "SharpenEdgeMasking", d.sharpen_masking);
    attr(&mut s, "LuminanceSmoothing", d.noise_luminance);
    attr(
        &mut s,
        "LuminanceNoiseReductionDetail",
        d.noise_luminance_detail,
    );
    attr(&mut s, "ColorNoiseReduction", d.noise_color);
    attr(&mut s, "ColorNoiseReductionDetail", d.noise_color_detail);

    attr(&mut s, "GrainAmount", e.grain_amount);
    attr(&mut s, "GrainSize", e.grain_size);
    attr(&mut s, "GrainFrequency", e.grain_roughness);
    attr(&mut s, "PostCropVignetteAmount", e.vignette_amount);
    attr(&mut s, "PostCropVignetteMidpoint", e.vignette_midpoint);
    attr(&mut s, "PostCropVignetteFeather", e.vignette_feather);
    attr(
        &mut s,
        "PostCropVignetteHighlightContrast",
        e.vignette_highlights,
    );
    s.push_str("    crs:HasSettings=\"True\">\n");
    s.push_str("   <crs:Name>\n    <rdf:Alt>\n");
    s.push_str(&format!(
        "     <rdf:li xml:lang=\"x-default\">{}</rdf:li>\n",
        escape(name)
    ));
    s.push_str("    </rdf:Alt>\n   </crs:Name>\n");
    point_seq(&mut s, "ToneCurvePV2012", &c.point_rgb);
    point_seq(&mut s, "ToneCurvePV2012Red", &c.point_red);
    point_seq(&mut s, "ToneCurvePV2012Green", &c.point_green);
    point_seq(&mut s, "ToneCurvePV2012Blue", &c.point_blue);
    s.push_str("  </rdf:Description>\n");
    s.push_str(" </rdf:RDF>\n");
    s.push_str("</x:xmpmeta>\n");
    s.push_str("<?xpacket end=\"w\"?>\n");
    s
}

/// 解析 Lightroom 的 `.xmp` / `.xmp` 预设；返回一份只含调色参数的默认工程。
pub fn from_xmp(text: &str) -> Result<GradeParams, String> {
    // `<crs:Look>` 是配置文件自带的 Look，它的参数不属于预设本体，
    // 混进来会把预设的真实值覆盖掉（例如 Adobe Landscape 的
    // Highlights=-12 / Shadows=+12 / Clarity=+10 会盖掉预设的 -60 / +69 / 0）。
    let cut = text.find("<crs:Look").unwrap_or(text.len());
    let map = crs_fields(&text[..cut]);
    if map.is_empty() {
        return Err("文件里没有找到 crs: 调色参数".to_string());
    }
    // AsShot* 是原片的白平衡基准，写在文档靠后的位置上，单独从全文里取。
    let all = crs_fields(text);

    let mut p = GradeParams::default();
    let b = &mut p.basic;
    let mut temp = b.temp;
    let mut tint = b.tint;
    num(&map, &["Temperature"], &mut temp);
    num(&map, &["Tint"], &mut tint);
    if map.get("WhiteBalance").map(|s| s.trim()) == Some("As Shot") {
        // 原片按拍摄白平衡显示，对没有基准信息的素材就是中性。
        b.temp = 6500.0;
        b.tint = 0.0;
    } else {
        (b.temp, b.tint) = relative_wb(
            temp,
            tint,
            num_of(&all, "AsShotTemperature"),
            num_of(&all, "AsShotTint"),
        );
    }
    num(&map, &["Exposure2012", "Exposure"], &mut b.exposure);
    num(&map, &["Contrast2012", "Contrast"], &mut b.contrast);
    num(
        &map,
        &["Highlights2012", "Highlights"],
        &mut b.highlights,
    );
    num(&map, &["Shadows2012", "Shadows"], &mut b.shadows);
    num(&map, &["Whites2012", "Whites"], &mut b.whites);
    num(&map, &["Blacks2012", "Blacks"], &mut b.blacks);
    num(&map, &["Texture"], &mut b.texture);
    num(&map, &["Clarity2012", "Clarity"], &mut b.clarity);
    num(&map, &["Dehaze"], &mut b.dehaze);
    num(&map, &["Vibrance"], &mut b.vibrance);
    num(&map, &["Saturation"], &mut b.saturation);

    for (name, band) in [
        ("Red", &mut p.hsl.red),
        ("Orange", &mut p.hsl.orange),
        ("Yellow", &mut p.hsl.yellow),
        ("Green", &mut p.hsl.green),
        ("Aqua", &mut p.hsl.aqua),
        ("Blue", &mut p.hsl.blue),
        ("Purple", &mut p.hsl.purple),
        ("Magenta", &mut p.hsl.magenta),
    ] {
        num(&map, &[&format!("HueAdjustment{name}")], &mut band.hue);
        num(
            &map,
            &[&format!("SaturationAdjustment{name}")],
            &mut band.saturation,
        );
        num(
            &map,
            &[&format!("LuminanceAdjustment{name}")],
            &mut band.luminance,
        );
    }

    let c = &mut p.curve;
    num(&map, &["ParametricShadows"], &mut c.shadow);
    num(&map, &["ParametricDarks"], &mut c.dark);
    num(&map, &["ParametricLights"], &mut c.light);
    num(&map, &["ParametricHighlights"], &mut c.highlight);
    // Lr 的点曲线写在 <crs:ToneCurvePV2012> 序列里，不解析的话预设的
    // 影调曲线会整段丢失，画面明显偏灰、与 Lr 观感对不上。
    c.point_rgb = curve_points(text, "ToneCurvePV2012");
    c.point_red = curve_points(text, "ToneCurvePV2012Red");
    c.point_green = curve_points(text, "ToneCurvePV2012Green");
    c.point_blue = curve_points(text, "ToneCurvePV2012Blue");

    let g = &mut p.grading;
    for (name, w) in [
        ("Shadow", &mut g.shadows),
        ("Midtone", &mut g.midtones),
        ("Highlight", &mut g.highlights),
        ("Global", &mut g.global),
    ] {
        num(
            &map,
            &[&format!("ColorGrade{name}Hue"), &legacy_hue(name, "Shadow")],
            &mut w.hue,
        );
        num(
            &map,
            &[&format!("ColorGrade{name}Sat"), &legacy_hue(name, "Sat")],
            &mut w.saturation,
        );
        num(
            &map,
            &[&format!("ColorGrade{name}Lum"), &legacy_hue(name, "Lum")],
            &mut w.luminance,
        );
    }
    num(&map, &["ColorGradeBlending"], &mut g.blending);
    num(&map, &["ColorGradeBalance", "SplitToningBalance"], &mut g.balance);

    let d = &mut p.detail;
    num(&map, &["SharpenAmount"], &mut d.sharpen_amount);
    num(&map, &["SharpenRadius"], &mut d.sharpen_radius);
    num(&map, &["SharpenDetail"], &mut d.sharpen_detail);
    num(&map, &["SharpenEdgeMasking"], &mut d.sharpen_masking);
    num(&map, &["LuminanceSmoothing"], &mut d.noise_luminance);
    num(
        &map,
        &["LuminanceNoiseReductionDetail"],
        &mut d.noise_luminance_detail,
    );
    num(&map, &["ColorNoiseReduction"], &mut d.noise_color);
    num(
        &map,
        &["ColorNoiseReductionDetail"],
        &mut d.noise_color_detail,
    );

    let e = &mut p.effects;
    num(&map, &["GrainAmount"], &mut e.grain_amount);
    num(&map, &["GrainSize"], &mut e.grain_size);
    num(&map, &["GrainFrequency"], &mut e.grain_roughness);
    num(
        &map,
        &["PostCropVignetteAmount"],
        &mut e.vignette_amount,
    );
    num(
        &map,
        &["PostCropVignetteMidpoint"],
        &mut e.vignette_midpoint,
    );
    num(
        &map,
        &["PostCropVignetteFeather"],
        &mut e.vignette_feather,
    );
    num(
        &map,
        &["PostCropVignetteHighlightContrast"],
        &mut e.vignette_highlights,
    );

    Ok(p)
}

/// 把 Lr 的绝对色温/色调换算成本软件的相对偏移。
///
/// Lr 的色温是「这张照片的拍照光源色温」，预设里的 4000–5500K 并不是要把画面调冷，
/// 而是默认原片基准就在那个温度上。本软件没有原片白平衡信息、以 6500K 为中性，
/// 直接照搬绝对色温会让所有素材整体偏蓝绿，所以这里按 mired（色温倒数的差）
/// 换算成相对 `AsShot` 的偏移：预设没改白平衡时，本软件也不改白平衡。
fn relative_wb(temp: f32, tint: f32, as_temp: Option<f32>, as_tint: Option<f32>) -> (f32, f32) {
    // 预设文件一般不带 AsShot，按日光 5500K 估计作者拍摄时的基准。
    let base = as_temp.unwrap_or(5500.0).clamp(2000.0, 50_000.0);
    let mired = 1.0e6 / 6500.0 + (1.0e6 / temp.clamp(2000.0, 50_000.0) - 1.0e6 / base);
    let kelvin = (1.0e6 / mired).clamp(2000.0, 50_000.0);
    (
        (kelvin * 10.0).round() / 10.0,
        tint - as_tint.unwrap_or(0.0),
    )
}

fn num_of(map: &HashMap<String, String>, key: &str) -> Option<f32> {
    map.get(key)?.trim().parse::<f32>().ok()
}

/// 旧版分离色调字段名（LR 11 之前）。
fn legacy_hue(zone: &str, field: &str) -> String {
    match (zone, field) {
        ("Shadow", "Shadow") => "SplitToningShadowHue".to_string(),
        ("Shadow", "Sat") => "SplitToningShadowSaturation".to_string(),
        ("Highlight", "Shadow") => "SplitToningHighlightHue".to_string(),
        ("Highlight", "Sat") => "SplitToningHighlightSaturation".to_string(),
        _ => format!("__none_{zone}_{field}"),
    }
}

/// 读取 `<crs:ToneCurvePV2012>` 这类点曲线序列，返回归一化到 0–1 的点。
///
/// Lr 的曲线写成 `0, 4` 这种 8bit 输入/输出对；标签名必须整串匹配，
/// 否则 `ToneCurvePV2012` 会把 `ToneCurvePV2012Red` 也吞进去。
fn curve_points(text: &str, tag: &str) -> Vec<[f32; 2]> {
    let open = format!("<crs:{tag}");
    let close = format!("</crs:{tag}>");
    let Some(mut pos) = text.find(&open) else {
        return Vec::new();
    };
    // 确认标签在此处结束（后面只能是 `>` 或空白），排除同前缀的兄弟标签。
    loop {
        let after = &text[pos + open.len()..];
        if after.starts_with('>') || after.starts_with(|c: char| c.is_whitespace()) {
            break;
        }
        match text[pos + 1..].find(&open) {
            Some(next) => pos = pos + 1 + next,
            None => return Vec::new(),
        }
    }
    let start = pos + open.len();
    let Some(end_rel) = text[start..].find(&close) else {
        return Vec::new();
    };
    let body = &text[start..start + end_rel];
    let mut out: Vec<[f32; 2]> = Vec::new();
    let mut cur = 0usize;
    while let Some(i) = body[cur..].find("<rdf:li") {
        let open_end = match body[cur + i..].find('>') {
            Some(j) => cur + i + j + 1,
            None => break,
        };
        let Some(k) = body[open_end..].find("</rdf:li>") else {
            break;
        };
        let item = &body[open_end..open_end + k];
        let mut it = item.split(',');
        if let (Some(a), Some(b)) = (it.next(), it.next()) {
            if let (Ok(x), Ok(y)) = (a.trim().parse::<f32>(), b.trim().parse::<f32>()) {
                out.push([(x / 255.0).clamp(0.0, 1.0), (y / 255.0).clamp(0.0, 1.0)]);
            }
        }
        cur = open_end + k + "</rdf:li>".len();
    }
    if out.len() < 2 {
        out.clear();
    }
    out
}

fn point_seq(s: &mut String, tag: &str, pts: &[[f32; 2]]) {
    if pts.len() < 2 {
        return;
    }
    s.push_str(&format!("   <crs:{tag}>\n    <rdf:Seq>\n"));
    for p in pts {
        let x = (p[0].clamp(0.0, 1.0) * 255.0).round() as i32;
        let y = (p[1].clamp(0.0, 1.0) * 255.0).round() as i32;
        s.push_str(&format!("     <rdf:li>{x}, {y}</rdf:li>\n"));
    }
    s.push_str("    </rdf:Seq>\n   </crs:");
    s.push_str(tag);
    s.push_str(">\n");
}

fn attr(s: &mut String, key: &str, v: f32) {
    s.push_str(&format!("    crs:{key}=\"{}\"\n", num_str(v)));
}

fn num_str(v: f32) -> String {
    let v = if v.abs() < 5e-5 { 0.0 } else { v };
    let t = format!("{v:.4}");
    let t = t.trim_end_matches('0').trim_end_matches('.');
    if t.is_empty() || t == "-0" {
        "0".to_string()
    } else {
        t.to_string()
    }
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn num(map: &HashMap<String, String>, keys: &[&str], dst: &mut f32) {
    for k in keys {
        if let Some(v) = map.get(*k) {
            if let Ok(x) = v.trim().parse::<f32>() {
                *dst = x;
                return;
            }
        }
    }
}

/// 收集所有 `crs:` 字段，兼容 `crs:X="1"` 与 `<crs:X>1</crs:X>` 两种写法。
fn crs_fields(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut pos = 0usize;
    while let Some(found) = text[pos..].find("crs:") {
        let start = pos + found + 4;
        // `</crs:X>` 是结束标签，跳过，否则会用空值覆盖前面读到的数值。
        let closing = text[..pos + found].ends_with('/');
        let rest = &text[start..];
        let name_end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let name = &rest[..name_end];
        let after = rest[name_end..].trim_start();
        if name.is_empty() {
            pos = start;
            continue;
        }
        if closing {
            pos = start + name_end;
            continue;
        }
        if let Some(v) = after.strip_prefix('=') {
            let v = v.trim_start();
            if let Some(q) = v.chars().next().filter(|c| *c == '"' || *c == '\'') {
                if let Some(end) = v[1..].find(q) {
                    map.insert(name.to_string(), v[1..1 + end].to_string());
                }
            }
        } else if let Some(v) = after.strip_prefix('>') {
            if let Some(end) = v.find('<') {
                map.insert(name.to_string(), v[..end].trim().to_string());
            }
        }
        pos = start + name_end;
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> GradeParams {
        let mut p = GradeParams::default();
        p.basic.temp = 5320.0;
        p.basic.tint = 12.0;
        p.basic.exposure = 0.85;
        p.basic.contrast = 24.0;
        p.basic.highlights = -38.0;
        p.basic.shadows = 41.0;
        p.basic.whites = 9.0;
        p.basic.blacks = -7.0;
        p.basic.texture = 15.0;
        p.basic.clarity = -11.0;
        p.basic.dehaze = 6.0;
        p.basic.vibrance = 18.0;
        p.basic.saturation = -4.0;
        p.hsl.orange.hue = -14.0;
        p.hsl.blue.saturation = 27.0;
        p.hsl.aqua.luminance = -9.0;
        p.curve.shadow = 5.0;
        p.curve.dark = -6.0;
        p.curve.light = 7.0;
        p.curve.highlight = -8.0;
        p.grading.shadows.hue = 212.0;
        p.grading.shadows.saturation = 14.0;
        p.grading.highlights.hue = 44.0;
        p.grading.highlights.saturation = 9.0;
        p.grading.global.luminance = -3.0;
        p.grading.blending = 62.0;
        p.grading.balance = 12.0;
        p.detail.sharpen_amount = 88.0;
        p.detail.sharpen_radius = 1.4;
        p.detail.sharpen_detail = 30.0;
        p.detail.sharpen_masking = 21.0;
        p.detail.noise_luminance = 12.0;
        p.detail.noise_color = 8.0;
        p.effects.grain_amount = 22.0;
        p.effects.grain_size = 30.0;
        p.effects.grain_roughness = 45.0;
        p.effects.vignette_amount = -18.0;
        p.effects.vignette_midpoint = 40.0;
        p.effects.vignette_feather = 60.0;
        p.effects.vignette_highlights = 10.0;
        p
    }

    #[test]
    fn xmp_roundtrip_keeps_look() {
        let p = sample();
        let text = to_xmp(&p, "Ycolor 测试");
        let back = from_xmp(&text).expect("解析失败");
        assert_eq!(back.basic, p.basic);
        assert_eq!(back.hsl, p.hsl);
        assert_eq!(back.curve, p.curve);
        assert_eq!(back.grading, p.grading);
        assert_eq!(back.detail, p.detail);
        assert_eq!(back.effects, p.effects);
        // 预设只带调色，蒙版 / 裁切 / LUT 应当是干净的默认值。
        assert!(back.local.is_empty());
        assert!(back.lut.is_identity());
        assert!(back.geometry.is_identity());
    }

    #[test]
    fn xmp_reads_child_element_form() {
        let text = r#"<rdf:Description xmlns:crs="x">
            <crs:Exposure2012>1.25</crs:Exposure2012>
            <crs:Temperature>4800</crs:Temperature>
            <crs:AsShotTemperature>4800</crs:AsShotTemperature>
            <crs:Tint>+18</crs:Tint>
            <crs:AsShotTint>18</crs:AsShotTint>
        </rdf:Description>"#;
        let p = from_xmp(text).expect("解析失败");
        assert!((p.basic.exposure - 1.25).abs() < 1e-4);
        // 预设没动白平衡：相对基准没有偏移，落在本软件的中性点上。
        assert!((p.basic.temp - 6500.0).abs() < 1e-3);
        assert!(p.basic.tint.abs() < 1e-3);
    }

    #[test]
    fn xmp_preset_uses_relative_white_balance() {
        // 结构取自 Lr 导出的 DNG：本体参数在前，Look 与 Preset 块在后。
        let text = r#"<rdf:Description xmlns:crs="x" crs:WhiteBalance="Custom"
            crs:Temperature="5300" crs:Tint="+27" crs:Highlights2012="-60"
            crs:Shadows2012="+69">
            <crs:Look Name="Adobe Landscape" Amount="1">
             <rdf:Description crs:Highlights2012="-12" crs:Shadows2012="+12"
              crs:Clarity2012="+10" />
            </crs:Look>
            <crs:Preset crs:AsShotTemperature="5300" crs:AsShotTint="18" />
           </rdf:Description>"#;
        let p = from_xmp(text).expect("解析失败");
        // 色温与拍照基准一致 → 不产生冷暖偏移，只保留 +9 的色调差。
        assert!((p.basic.temp - 6500.0).abs() < 1e-3, "temp={}", p.basic.temp);
        assert!((p.basic.tint - 9.0).abs() < 1e-3, "tint={}", p.basic.tint);
        // Look 里的高光/阴影/清晰度不能覆盖预设本体。
        assert!((p.basic.highlights + 60.0).abs() < 1e-3);
        assert!((p.basic.shadows - 69.0).abs() < 1e-3);
        assert!(p.basic.clarity.abs() < 1e-3);
    }

    #[test]
    fn xmp_absolute_wb_matches_warm_as_shot() {
        // 预设写死 5300K，而原片 AsShot 是 3450K：Lr 按绝对值暖化约 101 mired，
        // 相当于本软件（6500K 为中性）里约 19000K 的色温。
        let text = r#"<rdf:Description xmlns:crs="x" crs:WhiteBalance="Custom"
            crs:Temperature="5300" crs:Tint="+27">
            <crs:Preset crs:AsShotTemperature="3450" crs:AsShotTint="11" />
           </rdf:Description>"#;
        let p = from_xmp(text).expect("解析失败");
        assert!((p.basic.temp - 18986.0).abs() < 5.0, "temp={}", p.basic.temp);
        assert!((p.basic.tint - 16.0).abs() < 1e-3, "tint={}", p.basic.tint);
    }

    #[test]
    fn xmp_reads_legacy_split_toning() {
        let text = r#"<x crs:SplitToningShadowHue="180" crs:SplitToningShadowSaturation="25"
            crs:SplitToningHighlightHue="30" crs:SplitToningHighlightSaturation="10"
            crs:SplitToningBalance="-20" />"#;
        let p = from_xmp(text).expect("解析失败");
        assert!((p.grading.shadows.hue - 180.0).abs() < 1e-3);
        assert!((p.grading.shadows.saturation - 25.0).abs() < 1e-3);
        assert!((p.grading.highlights.hue - 30.0).abs() < 1e-3);
        assert!((p.grading.balance + 20.0).abs() < 1e-3);
    }

    #[test]
    fn xmp_reads_tone_curves() {
        let text = r#"<rdf:Description xmlns:crs="x" crs:Shadows2012="+69">
            <crs:ToneCurvePV2012>
             <rdf:Seq>
              <rdf:li>0, 4</rdf:li>
              <rdf:li>142, 130</rdf:li>
              <rdf:li>255, 240</rdf:li>
             </rdf:Seq>
            </crs:ToneCurvePV2012>
            <crs:ToneCurvePV2012Red>
             <rdf:Seq>
              <rdf:li>0, 5</rdf:li>
              <rdf:li>255, 255</rdf:li>
             </rdf:Seq>
            </crs:ToneCurvePV2012Red>
            <crs:ToneCurvePV2012Blue>
             <rdf:Seq>
              <rdf:li>6, 0</rdf:li>
              <rdf:li>255, 238</rdf:li>
             </rdf:Seq>
            </crs:ToneCurvePV2012Blue>
           </rdf:Description>"#;
        let p = from_xmp(text).expect("解析失败");
        // 主曲线不能被 Red/Blue 前缀误吞。
        assert_eq!(p.curve.point_rgb.len(), 3);
        assert!((p.curve.point_rgb[1][0] - 142.0 / 255.0).abs() < 1e-6);
        assert!((p.curve.point_rgb[1][1] - 130.0 / 255.0).abs() < 1e-6);
        assert_eq!(p.curve.point_red.len(), 2);
        assert!((p.curve.point_blue[0][0] - 6.0 / 255.0).abs() < 1e-6);
        assert!(p.curve.point_green.is_empty());
        // 再导出一次应保持同样的曲线。
        let back = from_xmp(&to_xmp(&p, "曲线")).expect("重新解析失败");
        assert_eq!(back.curve.point_rgb.len(), 3);
        assert_eq!(back.curve.point_blue.len(), 2);
    }

    #[test]
    fn xmp_without_crs_is_error() {
        assert!(from_xmp("<xmpmeta/>").is_err());
    }
}
