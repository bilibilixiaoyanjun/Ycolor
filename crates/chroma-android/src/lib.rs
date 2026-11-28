//! Android JNI 桥：把 [`chroma_color`] 的调色管线暴露给 Kotlin 层。
//!
//! Kotlin 端只负责取像素、时间轴与画界面，所有调色运算都走 Rust 内核，
//! 因此手机上看到的画面与 Windows 端导出的结果一致。
//!
//! 参数直接使用与桌面端工程文件相同的 `GradeParams` JSON（含蒙版、裁切、LUT 设置），
//! 两端共用一份结构，避免各维护一套字段。

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, OnceLock};

use chroma_color::color::{linear_to_srgb, srgb_to_linear};
use chroma_color::geometry;
use chroma_color::{GradeParams, Image, Lut};
use jni::objects::{JByteArray, JObject, JString};
use jni::sys::{jbyteArray, jdouble, jfloat, jint, jintArray, jlong};
use jni::JNIEnv;

/// 已载入的 LUT：句柄 → 数据。桌面端保存在内存里，安卓同样如此。
fn luts() -> &'static Mutex<HashMap<i64, Lut>> {
    static LUTS: OnceLock<Mutex<HashMap<i64, Lut>>> = OnceLock::new();
    LUTS.get_or_init(|| Mutex::new(HashMap::new()))
}

static LUT_SEQ: AtomicI64 = AtomicI64::new(1);

fn parse_params(json: &str) -> Result<GradeParams, String> {
    serde_json::from_str(json).map_err(|e| format!("参数解析失败：{e}"))
}

/// RGBA8（sRGB）→ 线性光浮点。
fn decode_rgba(buf: &[u8], w: usize, h: usize) -> Image {
    let mut img = Image::new(w, h);
    for i in 0..w * h {
        let b = i * 4;
        img.data[i] = [
            srgb_to_linear(buf[b] as f32 / 255.0),
            srgb_to_linear(buf[b + 1] as f32 / 255.0),
            srgb_to_linear(buf[b + 2] as f32 / 255.0),
        ];
    }
    img
}

/// 线性光浮点 → RGBA8，就地写回同一块缓冲区，省一次大分配。
fn encode_rgba(img: &Image, out: &mut [u8]) {
    for i in 0..img.width * img.height {
        let b = i * 4;
        let px = img.data[i];
        out[b] = (linear_to_srgb(px[0]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        out[b + 1] = (linear_to_srgb(px[1]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        out[b + 2] = (linear_to_srgb(px[2]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        out[b + 3] = 255;
    }
}

/// 输出几何：裁切矩形 + 画布尺寸。
///
/// `base_w/base_h` 决定画布大小（图片用素材尺寸，视频用工程尺寸，与桌面端一致），
/// `src_w/src_h` 决定裁切像素。
fn geometry_info(g: &geometry::Geometry, base: (usize, usize), src: (usize, usize)) -> [i32; 6] {
    let (x, y, cw, ch) = g.crop.pixels(src.0, src.1);
    let (ow, oh) = g.canvas_size(base.0, base.1);
    [x as i32, y as i32, cw as i32, ch as i32, ow as i32, oh as i32]
}

/// 读 Java 字符串；失败时退化成空串。
fn read_string(env: &mut JNIEnv<'_>, s: &JString<'_>) -> String {
    env.get_string(s)
        .ok()
        .and_then(|v| v.to_str().ok().map(str::to_owned))
        .unwrap_or_default()
}

/// 对 RGBA8 像素跑一遍完整调色管线，返回新的 RGBA8。
///
/// - `params_json`：完整 `GradeParams` JSON（含蒙版 / 裁切 / LUT 设置）。
/// - `time_seconds`：项目时间轴秒数；小于 0 表示图片（忽略蒙版时间区间）。
/// - `lut_handle`：由 [`Java_com_chroma_app_Native_loadLut`] 返回的句柄，0 表示不套用。
/// - `lut_strength`：0–100，与桌面端一致。
#[no_mangle]
pub extern "system" fn Java_com_chroma_app_Native_render<'local>(
    mut env: JNIEnv<'local>,
    _this: JObject<'local>,
    pixels: JByteArray<'local>,
    width: jint,
    height: jint,
    params_json: JString<'local>,
    time_seconds: jdouble,
    lut_handle: jlong,
    lut_strength: jfloat,
) -> jbyteArray {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;

    let params = match parse_params(&read_string(&mut env, &params_json)) {
        Ok(p) => p,
        Err(msg) => return throw(&mut env, &msg),
    };

    let mut buf = match env.convert_byte_array(&pixels) {
        Ok(b) => b,
        Err(e) => return throw(&mut env, &format!("读取像素失败：{e}")),
    };
    if buf.len() < w * h * 4 {
        return throw(&mut env, "像素缓冲区比声明的尺寸小");
    }

    let mut img = decode_rgba(&buf, w, h);
    let time = if time_seconds < 0.0 {
        None
    } else {
        Some(time_seconds)
    };
    chroma_color::apply_at(&mut img, &params, time);

    // LUT 在调色之后套用（与桌面端渲染顺序一致）。
    if lut_handle != 0 {
        if let Ok(map) = luts().lock() {
            if let Some(lut) = map.get(&lut_handle) {
                chroma_color::lut::apply(&mut img, lut, lut_strength);
            }
        }
    }

    encode_rgba(&img, &mut buf);

    match env.byte_array_from_slice(&buf) {
        Ok(arr) => arr.into_raw(),
        Err(e) => throw(&mut env, &format!("回写像素失败：{e}")),
    }
}

/// 图片路径的几何：裁切 + 比例补黑边（不缩放），返回新尺寸的 RGBA8。
///
/// 输出尺寸先用 [`Java_com_chroma_app_Native_geometryInfo`] 取得。
#[no_mangle]
pub extern "system" fn Java_com_chroma_app_Native_cropPad<'local>(
    mut env: JNIEnv<'local>,
    _this: JObject<'local>,
    pixels: JByteArray<'local>,
    width: jint,
    height: jint,
    params_json: JString<'local>,
) -> jbyteArray {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;

    let params = match parse_params(&read_string(&mut env, &params_json)) {
        Ok(p) => p,
        Err(msg) => return throw(&mut env, &msg),
    };
    let buf = match env.convert_byte_array(&pixels) {
        Ok(b) => b,
        Err(e) => return throw(&mut env, &format!("读取像素失败：{e}")),
    };
    if buf.len() < w * h * 4 {
        return throw(&mut env, "像素缓冲区比声明的尺寸小");
    }

    let src = decode_rgba(&buf, w, h);
    let out = geometry::render(&src, &params.geometry);
    let mut dst = vec![0u8; out.width * out.height * 4];
    encode_rgba(&out, &mut dst);

    match env.byte_array_from_slice(&dst) {
        Ok(arr) => arr.into_raw(),
        Err(e) => throw(&mut env, &format!("回写像素失败：{e}")),
    }
}

/// 返回 `[裁切 x, 裁切 y, 裁切宽, 裁切高, 画布宽, 画布高]`。
#[no_mangle]
pub extern "system" fn Java_com_chroma_app_Native_geometryInfo<'local>(
    mut env: JNIEnv<'local>,
    _this: JObject<'local>,
    base_width: jint,
    base_height: jint,
    src_width: jint,
    src_height: jint,
    params_json: JString<'local>,
) -> jintArray {
    let params = match parse_params(&read_string(&mut env, &params_json)) {
        Ok(p) => p,
        Err(msg) => return throw_ints(&mut env, &msg),
    };
    let info = geometry_info(
        &params.geometry,
        (base_width.max(2) as usize, base_height.max(2) as usize),
        (src_width.max(2) as usize, src_height.max(2) as usize),
    );
    match env.new_int_array(6) {
        Ok(arr) => {
            if env.set_int_array_region(&arr, 0, &info).is_ok() {
                arr.into_raw()
            } else {
                std::ptr::null_mut()
            }
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// 默认参数 JSON；Kotlin 以它为底稿再写入当前值。
#[no_mangle]
pub extern "system" fn Java_com_chroma_app_Native_defaultParamsJson<'local>(
    env: JNIEnv<'local>,
    _this: JObject<'local>,
) -> jni::sys::jstring {
    let json = serde_json::to_string_pretty(&GradeParams::default()).unwrap_or_else(|_| "{}".into());
    match env.new_string(json) {
        Ok(s) => s.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// 解析 `.cube` 文本，返回句柄；失败时抛 `IllegalArgumentException` 并返回 0。
#[no_mangle]
pub extern "system" fn Java_com_chroma_app_Native_loadLut<'local>(
    mut env: JNIEnv<'local>,
    _this: JObject<'local>,
    text: JString<'local>,
) -> jlong {
    match Lut::parse(&read_string(&mut env, &text)) {
        Ok(lut) => {
            let id = LUT_SEQ.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut map) = luts().lock() {
                map.insert(id, lut);
            }
            id
        }
        Err(msg) => {
            let _ = env.throw_new("java/lang/IllegalArgumentException", format!("LUT 解析失败：{msg}"));
            0
        }
    }
}

/// 释放 LUT 句柄。
#[no_mangle]
pub extern "system" fn Java_com_chroma_app_Native_freeLut<'local>(
    _env: JNIEnv<'local>,
    _this: JObject<'local>,
    handle: jlong,
) {
    if let Ok(mut map) = luts().lock() {
        map.remove(&handle);
    }
}

/// LUT 的显示信息（尺寸 / 类型），未载入时返回空串。
#[no_mangle]
pub extern "system" fn Java_com_chroma_app_Native_lutLabel<'local>(
    env: JNIEnv<'local>,
    _this: JObject<'local>,
    handle: jlong,
) -> jni::sys::jstring {
    let label = luts()
        .lock()
        .ok()
        .and_then(|m| m.get(&handle).map(|l| l.label()))
        .unwrap_or_default();
    match env.new_string(label) {
        Ok(s) => s.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// 导出 Lightroom `.xmp` 预设文本。
#[no_mangle]
pub extern "system" fn Java_com_chroma_app_Native_toXmp<'local>(
    mut env: JNIEnv<'local>,
    _this: JObject<'local>,
    params_json: JString<'local>,
    name: JString<'local>,
) -> jni::sys::jstring {
    let params = match parse_params(&read_string(&mut env, &params_json)) {
        Ok(p) => p,
        Err(msg) => return throw_str(&mut env, &msg),
    };
    let name = read_string(&mut env, &name);
    let text = chroma_color::preset::to_xmp(&params, &name);
    match env.new_string(text) {
        Ok(s) => s.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// 解析 Lightroom `.xmp`，返回完整参数 JSON；失败时抛异常。
#[no_mangle]
pub extern "system" fn Java_com_chroma_app_Native_fromXmp<'local>(
    mut env: JNIEnv<'local>,
    _this: JObject<'local>,
    text: JString<'local>,
) -> jni::sys::jstring {
    match chroma_color::preset::from_xmp(&read_string(&mut env, &text)) {
        Ok(params) => {
            let json = serde_json::to_string_pretty(&params).unwrap_or_else(|_| "{}".into());
            match env.new_string(json) {
                Ok(s) => s.into_raw(),
                Err(_) => std::ptr::null_mut(),
            }
        }
        Err(msg) => throw_str(&mut env, &format!("载入 Lightroom 预设失败：{msg}")),
    }
}

fn throw(env: &mut JNIEnv<'_>, msg: &str) -> jbyteArray {
    let _ = env.throw_new("java/lang/IllegalArgumentException", msg);
    std::ptr::null_mut()
}

fn throw_ints(env: &mut JNIEnv<'_>, msg: &str) -> jintArray {
    let _ = env.throw_new("java/lang/IllegalArgumentException", msg);
    std::ptr::null_mut()
}

fn throw_str(env: &mut JNIEnv<'_>, msg: &str) -> jni::sys::jstring {
    let _ = env.throw_new("java/lang/IllegalArgumentException", msg);
    std::ptr::null_mut()
}

#[cfg(test)]
mod tests {
    use super::*;
    use chroma_color::{Aspect, Crop};

    #[test]
    fn geometry_info_matches_desktop_canvas() {
        let g = geometry::Geometry {
            crop: Crop {
                left: 0.1,
                right: 0.1,
                top: 0.0,
                bottom: 0.0,
            },
            aspect: Aspect {
                preset: 3,
                ..Default::default()
            },
        };
        // 200×100 裁掉左右各 10% → 160×100；1:1 画布高度补到 160。
        let info = geometry_info(&g, (200, 100), (200, 100));
        assert_eq!(info[..4], [20, 0, 160, 100]);
        assert_eq!(info[4..], [160, 160]);
    }

    #[test]
    fn lut_registry_roundtrip() {
        let cube = "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        let lut = Lut::parse(cube).expect("LUT 应当能解析");
        let id = LUT_SEQ.fetch_add(1, Ordering::Relaxed);
        luts().lock().unwrap().insert(id, lut);
        assert!(luts().lock().unwrap().get(&id).unwrap().label().contains("2"));
        luts().lock().unwrap().remove(&id);
        assert!(luts().lock().unwrap().get(&id).is_none());
    }
}
