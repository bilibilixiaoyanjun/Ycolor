//! ycolor-color —— 与平台无关的调色内核。
//!
//! 设计目标：把 Lightroom 的调色语义拆成一条可复现的管线，
//! 同一份参数在 CPU（本 crate）与 GPU（WGSL）上得到一致结果。
//!
//! 管线顺序（与 Lr 的处理顺序对齐）：
//!   线性化 → 白平衡 → 曝光 → 对比度/高光/阴影/白色/黑色
//!   → 纹理/清晰度/去朦胧（空间）→ 色调曲线 → HSL/鲜艳度/饱和度
//!   → 颜色分级（三向）→ 降噪/锐化 → 颗粒/暗角 → 输出传递函数
//!
//! 所有参数沿用 Lr 的滑块取值范围与方向语义，便于用户迁移预设。

pub mod color;
pub mod curves;
pub mod geometry;
pub mod image;
pub mod lut;
pub mod mask;
pub mod ocio;
pub mod ops;
pub mod params;
pub mod pipeline;
pub mod preset;
pub mod spatial;

pub use geometry::{Aspect, Crop, Geometry};
pub use image::{Image, Transfer};
pub use lut::Lut;
pub use ocio::{ColorPipeline, ColorSettings};
pub use params::*;
pub use pipeline::{apply, apply_at, apply_at_quality, Quality};

/// 版本号写进工程/预设文件，方便以后做迁移。
pub const FORMAT_VERSION: u32 = 1;
