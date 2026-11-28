# Chroma 剪辑

Windows 桌面剪辑应用：多轨时间轴 + 调色（操作对标剪映，色彩对标达芬奇），Rust 实现，预览与导出共用同一套色彩管线。

## 依赖

1. **Rust**（stable，windows-gnu 目标）
   ```
   rustup default stable-x86_64-pc-windows-gnu
   ```
   gnu 目标需要 gcc 作为链接器，可用 WinLibs（`winget install BrechtSanders.WinLibs.POSIX.UCRT`）。

2. **FFmpeg**（未随仓库分发，需自行放入）
   把完整构建的 `ffmpeg.exe`、`ffprobe.exe` 放到 `tools/` 目录，或设置环境变量 `CHROMA_FFMPEG_DIR` 指向它们所在目录。
   需要有 `libx264`、`libx265`、`prores_ks` 编码器与 `ffprobe`。

## 构建与测试

```
cargo build -p chroma-app --release
cargo test --workspace --release
```

产物：`target/release/chroma-app.exe`。分发时把 `tools/` 一起带上，程序按「exe 同级 `tools/`」查找 FFmpeg。

## 目录

| 路径 | 说明 |
| --- | --- |
| `crates/chroma-media` | FFmpeg 命令行封装：探测、流式解码、导出 |
| `crates/chroma-color` | 色彩管线：基础校正、LUT、蒙版、几何 |
| `crates/chroma-gpu` | wgpu 预览着色器 |
| `crates/chroma-app` | egui 桌面外壳与时间轴交互 |
| `android/` | Android 壳工程（`jniLibs` 内已带预编译 so） |
| `vendor/opencolorio-rs-ops` | 本地 patch 依赖，勿删 |

## 素材与工程数据

导入的素材与工程文件放在 `%APPDATA%\Chroma\projects\`，不随仓库同步。
