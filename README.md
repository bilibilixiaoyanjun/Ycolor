# Ycolor

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

Windows 桌面剪辑 + 调色应用：多轨时间轴、GPU 预览、面向视频的完整导出规格。Rust 实现，预览与导出共用同一套色彩管线。

仓库：<https://github.com/bilibilixiaoyanjun/Ycolor>

## 功能概览

- **剪辑**：多视频轨 + 多音频轨、分割/拖动/吸附、变速（慢放/升格）、淡入淡出、不透明度、缩放与偏移。
- **调色**：节点式调色（片段内多节点串联、可停用/排序/复制、节点级蒙版与跟踪）、白平衡、曝光、对比度、高光/阴影/白/黑、鲜艳度/饱和度、曲线、HSL、三向色轮、纹理/清晰度/去朦胧、锐化/降噪、颗粒、暗角、局部蒙版、3D/1D LUT、OCIO 色彩管理。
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
   把完整构建的 `ffmpeg.exe`、`ffprobe.exe` 放到 `tools/` 目录，或设置环境变量 `YCOLOR_FFMPEG_DIR` 指向它们所在目录。
   需要 `libx264`、`libx265`、`prores_ks` 编码器与 `ffprobe`。

3. 构建：
   ```
   cargo build -p ycolor-app --release        # 产物 target/release/ycolor-app.exe
   cargo build -p ycolor-setup --release      # 一键安装包（内嵌上一步的 exe 与 tools/）
   cargo test --workspace --release
   ```

   安装包依赖 `windres`（MinGW 工具链自带）把 `assets/ycolor.ico` 嵌进 exe；没有时只警告。
   图标可重新生成：`cargo run --release -p ycolor-app --example make_icon`。

## 目录

| 路径 | 说明 |
| --- | --- |
| `crates/ycolor-media` | FFmpeg 封装：探测、流式解码、导出、工程模型 |
| `crates/ycolor-color` | 色彩管线：基础校正、曲线、LUT、蒙版、几何、OCIO |
| `crates/ycolor-gpu` | wgpu 预览/导出着色器（含多趟空间效果与细节处理） |
| `crates/ycolor-app` | egui 桌面外壳、时间轴与播放器 |
| `crates/ycolor-setup` | 一键安装程序（内嵌 app + FFmpeg） |
| `crates/ycolor-ui` | 调色面板 schema（桌面与 Android 共用） |
| `assets/` | Ycolor 图标（png / ico）与生成器 |
| `android/` | Android 壳工程（`jniLibs` 内已带预编译 so） |
| `vendor/opencolorio-rs-ops` | 本地 patch 依赖，勿删 |

## 工程数据

- 默认项目文件放在 `%APPDATA%\Ycolor\projects\`；首次启动会自动把旧版 `%APPDATA%\Chroma` 的内容复制过来，旧目录保留做兜底。
- 安装版通过程序同级的 `paths.json` 指定项目目录，也可用环境变量 `YCOLOR_PROJECTS_DIR` 覆盖。
- 预设素材库位于 `%APPDATA%\Ycolor\presets\`。
- 工程文件后缀为 `.ycolor`，仍可直接打开旧版的 `.chroma` 工程。

## 许可证

本项目以 [GNU General Public License v3.0](LICENSE) 发布。

- 可以自由使用、修改和分发；分发修改版时必须同样以 GPL-3.0 开源。
- 本项目不提供任何担保，详见 [LICENSE](LICENSE) 原文。

### 第三方组件

- **FFmpeg**：不随仓库分发，需按上文自行下载；FFmpeg 本身遵循 LGPL/GPL，分发时请同时遵守其许可条款。
- **Rust 依赖**：各自遵循 MIT / Apache-2.0 等许可，完整清单见 `Cargo.lock` 与各依赖仓库。
