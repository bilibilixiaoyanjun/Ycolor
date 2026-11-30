//! 把 `assets/ycolor.ico` 嵌进可执行文件，让资源管理器/任务管理器显示 Ycolor 图标。
//!
//! 用 MinGW 的 `windres` 编译资源；找不到时只警告、不影响构建。

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    embed_icon(Path::new(env!("CARGO_MANIFEST_DIR")), &out);
}

fn embed_icon(manifest: &Path, out: &Path) {
    let ico = manifest.join("../../assets/ycolor.ico");
    println!("cargo:rerun-if-changed={}", ico.display());
    if !ico.is_file() {
        println!("cargo:warning=缺少 {}，可执行文件将没有图标", ico.display());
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
      VALUE \"FileDescription\", \"Ycolor Video Editor\"\n\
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
    let rc_path = out.join("ycolor.rc");
    let obj = out.join("ycolor-res.o");
    std::fs::write(&rc_path, rc).unwrap();
    match Command::new("windres")
        .args(["-O", "coff", "-i"])
        .arg(&rc_path)
        .arg("-o")
        .arg(&obj)
        .status()
    {
        Ok(s) if s.success() => println!("cargo:rustc-link-arg={}", obj.display()),
        Ok(s) => println!("cargo:warning=windres 退出码 {s}，可执行文件将没有图标"),
        Err(e) => println!("cargo:warning=未找到 windres（{e}），可执行文件将没有图标"),
    }
}
