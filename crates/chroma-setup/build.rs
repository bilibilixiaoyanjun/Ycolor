//! 把软件本体与 FFmpeg 压缩成一个内嵌载荷，交给安装程序解包。
//!
//! 载荷格式（小端）：
//!   u16 名称长度 | 名称 | u64 原始长度 | u64 压缩长度 | deflate 数据
//!
//! 构建顺序：先 `cargo build --release -p chroma-app`，再构建本 crate。
//! 载荷按输入文件的修改时间缓存，未变化时不会重复压缩。

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::SystemTime;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let payload = out.join("payload.bin");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");

    let entries: [(&str, PathBuf); 4] = [
        // 安装后的可执行文件名统一叫 Ycolor.exe（源文件仍由 chroma-app 产出）。
        ("Ycolor.exe", root.join("target/release/chroma-app.exe")),
        ("tools/ffmpeg.exe", root.join("tools/ffmpeg.exe")),
        ("tools/ffprobe.exe", root.join("tools/ffprobe.exe")),
        ("ycolor.ico", root.join("assets/ycolor.ico")),
    ];
    for (_, p) in &entries {
        println!("cargo:rerun-if-changed={}", p.display());
    }

    let newest = entries
        .iter()
        .filter_map(|(_, p)| fs::metadata(p).ok()?.modified().ok())
        .max();
    let cached = fs::metadata(&payload).ok().and_then(|m| m.modified().ok());
    if let (Some(newest), Some(cached)) = (newest, cached) {
        if cached >= newest {
            return;
        }
    }

    let mut buf: Vec<u8> = Vec::new();
    for (name, path) in &entries {
        let data = fs::read(path).unwrap_or_else(|e| {
            panic!(
                "无法读取 {}（{e}）。先执行 `cargo build --release -p chroma-app`。",
                path.display()
            )
        });
        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::new(6));
        enc.write_all(&data).expect("压缩失败");
        let comp = enc.finish().expect("压缩失败");
        buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(comp.len() as u64).to_le_bytes());
        buf.extend_from_slice(&comp);
    }
    fs::write(&payload, buf).expect("写出载荷失败");
    let _ = SystemTime::now();

    // 安装器本身也要带图标。
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_icon(&root, &out);
    }
}

/// 用 MinGW 的 `windres` 把图标与版本信息嵌进安装器；找不到时只警告。
fn embed_icon(root: &std::path::Path, out: &std::path::Path) {
    let ico = root.join("assets/ycolor.ico");
    println!("cargo:rerun-if-changed={}", ico.display());
    if !ico.is_file() {
        println!("cargo:warning=缺少 {}，安装器将没有图标", ico.display());
        return;
    }
    let path = ico.display().to_string().replace('\\', "\\\\");
    let rc = format!(
        "1 ICON \"{path}\"\n\
1 VERSIONINFO\n\
FILEVERSION 0,1,0,0\n\
PRODUCTVERSION 0,1,0,0\n\
FILEOS 0x40004\n\
FILETYPE 0x1\n\
BEGIN\n\
  BLOCK \"StringFileInfo\"\n\
  BEGIN\n\
    BLOCK \"040904b0\"\n\
    BEGIN\n\
      VALUE \"CompanyName\", \"Ycolor\"\n\
      VALUE \"FileDescription\", \"Ycolor Setup\"\n\
      VALUE \"FileVersion\", \"0.1.0\"\n\
      VALUE \"ProductName\", \"Ycolor\"\n\
      VALUE \"ProductVersion\", \"0.1.0\"\n\
    END\n\
  END\n\
  BLOCK \"VarFileInfo\"\n\
  BEGIN\n\
    VALUE \"Translation\", 0x409, 1200\n\
  END\n\
END\n"
    );
    let rc_path = out.join("ycolor-setup.rc");
    let obj = out.join("ycolor-setup-res.o");
    std::fs::write(&rc_path, rc).unwrap();
    match std::process::Command::new("windres")
        .args(["-O", "coff", "-i"])
        .arg(&rc_path)
        .arg("-o")
        .arg(&obj)
        .status()
    {
        Ok(s) if s.success() => println!("cargo:rustc-link-arg={}", obj.display()),
        Ok(s) => println!("cargo:warning=windres 退出码 {s}，安装器将没有图标"),
        Err(e) => println!("cargo:warning=未找到 windres（{e}），安装器将没有图标"),
    }
}
