# 贡献指南

感谢你愿意为 Ycolor 贡献代码。提交前请先读一遍下面的约定。

## 开发环境

- Rust stable，`windows-gnu` 目标（见 README「从源码构建」）。
- 链接器：WinLibs（`winget install BrechtSanders.WinLibs.POSIX.UCRT`）。
- FFmpeg：自行准备 `ffmpeg.exe` / `ffprobe.exe` 放到 `tools/`，或设置环境变量 `YCOLOR_FFMPEG_DIR`。

## 构建与测试

```
cargo check -p ycolor-app --release
cargo test --workspace --release
cargo build -p ycolor-app --release
```

- 提交前至少跑一遍 `cargo test --workspace --release`。
- 改动 UI 时请附截图；改导出或调色时说明验证用的素材与参数。
- 不要提交 `target/`、`*.exe`、`*.apk` 或 `tools/` 下的 FFmpeg（已在 `.gitignore` 中排除）。

## 代码约定

- 界面文案与注释使用中文。
- 保持「预览与导出共用同一套色彩管线」的架构：新增效果要同时考虑预览、导出与 Android 端。
- 不做与当前改动无关的重构。

## 提交与 PR

1. Fork 仓库并从 `main` 建分支。
2. 提交信息用一句话说明改了什么、为什么改。
3. PR 描述里写清复现步骤、预期行为与实际行为；修复类 PR 尽量附最小复现。
4. 一次 PR 只做一件事，便于审查。

## 许可证

本项目以 GPL-3.0 发布。提交贡献即表示你同意该贡献以 GPL-3.0 授权。
