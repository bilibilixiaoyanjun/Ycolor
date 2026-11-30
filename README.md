# Ycolor

Windows 桌面剪辑 + 调色应用：多轨时间轴、GPU 预览、面向视频的完整导出规格。Rust 实现，预览与导出共用同一套色彩管线。

仓库：<https://github.com/bilibilixiaoyanjun/Ycolor>

## 功能概览

- **剪辑**：多视频轨 + 多音频轨、分割/拖动/吸附、变速（慢放/升格）、淡入淡出、不透明度、缩放与偏移。
- **调色**：白平衡、曝光、对比度、高光/阴影/白/黑、鲜艳度/饱和度、曲线、HSL、三向色轮、纹理/清晰度/去朦胧、锐化/降噪、颗粒、暗角、局部蒙版、3D/1D LUT、OCIO 色彩管理。
- **预览**：GPU（wgpu）实时调色，重特效时自动降低播放分辨率保证流畅；暂停后补全分辨率帧。
- **导出**：4:2:0 8/10 位、4:2:2 10 位、4:4:4 10 位，H.264 / H.265 / ProRes 422 HQ，Rec.709 / Display P3 / Rec.2020，限制/全范围；支持硬件编码（NVENC / QSV / AMF）。
- **一键安装包**：`YcolorSetup.exe` 内嵌软件与 FFmpeg，可选择安装位置与项目文件位置，自动创建桌面/开始菜单快捷方式。

## 安装

发行版直接运行 `YcolorSetup.exe`：

1. 选择安装位置的**上级目录**，安装器会在其中创建 `Ycolor` 文件夹；
2. 选择项目文件位置（默认 `文档\Ycolor Projects`）；
3. 安装完成后自动创建快捷方式，可勾选立即启动。

安装目录内包含 `Ycolor.exe`、`ycolor.ico`、`tools\ffmpeg.exe`、`tools\ffprobe.exe` 和 `paths.json`。

## 从源码构建

1. **Rust**（stable，windows-gnu 目标）
   ```
   rustup default stable-x86_64-pc-windows-gnu
   ```
   gnu 目标需要 gcc 作为链接器，可用 WinLibs（`winget install BrechtSanders.WinLibs.POSIX.UCRT`）。

2. **FFmpeg**（未随仓库分发）
   把完整构建的 `ffmpeg.exe`、`ffprobe.exe` 放到 `tools/` 目录，或设置环境变量 `CHROMA_FFMPEG_DIR` 指向它们所在目录。
   需要 `libx264`、`libx265`、`prores_ks` 编码器与 `ffprobe`。

3. 构建：
   ```
   cargo build -p chroma-app --release        # 产物 target/release/chroma-app.exe
   cargo build -p chroma-setup --release      # 一键安装包（内嵌上一步的 exe 与 tools/）
   cargo test --workspace --release
   ```

   安装包依赖 `windres`（MinGW 工具链自带）把 `assets/ycolor.ico` 嵌进 exe；没有时只警告。
   图标可重新生成：`cargo run --release -p chroma-app --example make_icon`。

## 目录

| 路径 | 说明 |
| --- | --- |
| `crates/chroma-media` | FFmpeg 封装：探测、流式解码、导出、工程模型 |
| `crates/chroma-color` | 色彩管线：基础校正、曲线、LUT、蒙版、几何、OCIO |
| `crates/chroma-gpu` | wgpu 预览/导出着色器（含多趟空间效果与细节处理） |
| `crates/chroma-app` | egui 桌面外壳、时间轴与播放器 |
| `crates/chroma-setup` | 一键安装程序（内嵌 app + FFmpeg） |
| `crates/chroma-ui` | 调色面板 schema（桌面与 Android 共用） |
| `assets/` | Ycolor 图标（png / ico）与生成器 |
| `android/` | Android 壳工程（`jniLibs` 内已带预编译 so） |
| `vendor/opencolorio-rs-ops` | 本地 patch 依赖，勿删 |

## 工程数据

- 默认项目文件放在 `%APPDATA%\Chroma\projects\`（目录名沿用旧品牌，避免已有工程丢失）。
- 安装版通过程序同级的 `paths.json` 指定项目目录，也可用环境变量 `CHROMA_PROJECTS_DIR` 覆盖。
- 预设素材库位于 `%APPDATA%\Chroma\presets\`。
