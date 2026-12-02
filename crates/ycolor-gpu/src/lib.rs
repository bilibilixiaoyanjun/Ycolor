//! wgpu 渲染后端。
//!
//! 与 `ycolor-color` 的 CPU 参考实现共享同一份参数模型（`GradeParams`），
//! 逐像素链路放在 WGSL 里，目标是与 CPU 结果在浮点误差内一致。
//!
//! 当前覆盖：白平衡（CPU 预乘）、曝光、对比度、高光/阴影/白/黑、
//! 鲜艳度/饱和度、曲线、HSL、颜色分级、颗粒、暗角、胶片 LUT，
//! 空间类中的纹理/清晰度/去朦胧，以及细节类的降噪/锐化，
//! 后两者都是多趟模糊链路（见 `run_spatial`），与 CPU 管线同序同参数。

use ycolor_color::color::wb_gains;
use ycolor_color::curves::CurveSet;
use ycolor_color::lut::Lut;
use ycolor_color::mask::Mask;
use ycolor_color::{ops, GradeParams, Image};

/// shader 中 `struct P` 的逐字节镜像：104 个 f32 = 416 字节。
const UNIFORM_FLOATS: usize = 104;
/// 输入色域矩阵在 uniform 里的起始下标（乘 3 行 vec4）。
const MATRIX_BASE: usize = 84;
const LUT_N: usize = 4096;
const LUT_CHANNELS: usize = 4;

/// 单帧最多在 GPU 上叠加的局部蒙版数（与 shader 里 MAX_LOCALS 一致）。
const MAX_GPU_LOCALS: usize = 8;
/// 画笔蒙版的 dab 总数上限；超过就回退 CPU 渲染。
const MAX_GPU_DABS: usize = 64;
/// 每个局部蒙版占用的 vec4 数（与 shader 里 LOCAL_VECS 一致）。
const LOCAL_VECS: usize = 6;
/// locals 缓冲的 vec4 总数：1 个头 + 蒙版槽 + dab。
const LOCALS_VECS: usize = 1 + MAX_GPU_LOCALS * LOCAL_VECS + MAX_GPU_DABS;

/// 空间类效果每条模糊链的趟数（与 CPU `spatial::blur` 的半径序列一致）。
const BLUR_PASSES: usize = 6;
/// 模糊链的种类数：纹理 / 清晰度 / 去朦胧 / 色度 cb / 色度 cr / 锐化。
const SPATIAL_KINDS: usize = 6;
/// 去朦胧直方图的箱数（与 shader 里 HIST_BINS 一致）。
const HIST_BINS: usize = 16384;
/// 模糊参数 uniform 每个 dynamic offset 槽的字节数（必须 256 对齐）。
const BLUR_SLOT: u32 = 256;

fn bgl_uniform(binding: u32, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_uniform_sized(binding: u32, dynamic: bool, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn bgl_texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_storage_texture(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub struct Gpu {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// 视频预览专用：8bit 输出管线 + 按尺寸复用的纹理/缓冲。
    pipeline8: wgpu::ComputePipeline,
    layout8: wgpu::BindGroupLayout,
    /// 空间类（纹理/清晰度/去朦胧）与细节类（降噪/锐化）多趟链路。
    pipeline_head: wgpu::ComputePipeline,
    layout_head: wgpu::BindGroupLayout,
    pipeline_blur: wgpu::ComputePipeline,
    layout_blur: wgpu::BindGroupLayout,
    pipeline_texture: wgpu::ComputePipeline,
    pipeline_clarity: wgpu::ComputePipeline,
    pipeline_dehaze: wgpu::ComputePipeline,
    pipeline_dark: wgpu::ComputePipeline,
    layout_apply: wgpu::BindGroupLayout,
    pipeline_mid: wgpu::ComputePipeline,
    pipeline_denoise_luma: wgpu::ComputePipeline,
    pipeline_make_cb: wgpu::ComputePipeline,
    pipeline_make_cr: wgpu::ComputePipeline,
    pipeline_chroma: wgpu::ComputePipeline,
    pipeline_sharpen: wgpu::ComputePipeline,
    pipeline_hist_clear: wgpu::ComputePipeline,
    pipeline_hist_count: wgpu::ComputePipeline,
    pipeline_resolve: wgpu::ComputePipeline,
    layout_hist: wgpu::BindGroupLayout,
    pipeline_tail: wgpu::ComputePipeline,
    pipeline_tail8: wgpu::ComputePipeline,
    pipeline_tail_fx: wgpu::ComputePipeline,
    pipeline_tail_fx8: wgpu::ComputePipeline,
    /// 预览监视：伪色映射（dst → fc）与示波器缩小回读（dst → scope）。
    pipeline_fc: wgpu::ComputePipeline,
    pipeline_down: wgpu::ComputePipeline,
    layout_monitor: wgpu::BindGroupLayout,
    preview: std::sync::Mutex<Option<PreviewSlot>>,
}

/// 多趟链路的工作纹理与平面，按尺寸复用（预览）或一次性创建（导出）。
struct SpatialRes {
    size: (u32, u32),
    /// 4 块线性工作纹理的视图（纹理本身由绑定组持有）。
    work_read: [wgpu::TextureView; 4],
    work_write: [wgpu::TextureView; 4],
    /// 6 块单通道平面：0/1 亮度（交替），2/3 模糊乒乓，4/5 色度降噪专用。
    plane_read: [wgpu::TextureView; 6],
    plane_write: [wgpu::TextureView; 6],
    /// 去朦胧的大气光（单个 f32，直方图解算后写入）。
    atm: wgpu::Buffer,
    /// 6 类模糊链 × 6 趟的参数槽，走 dynamic offset。
    blurp: wgpu::Buffer,
    head: wgpu::BindGroup,
    /// 6 种模糊纹理对：P0→P2、P1→P2、P2→P3、P3→P2、P4→P5、P5→P4。
    blur: [wgpu::BindGroup; 6],
    hist_clear: wgpu::BindGroup,
    hist_resolve: wgpu::BindGroup,
    /// 按亮度平面下标（0/1）预先建好的直方图计数绑定组。
    hist_count: [wgpu::BindGroup; 2],
}

/// 本帧是否启用了空间类效果（这三项要走多趟链路）。
fn spatial_active(p: &GradeParams) -> bool {
    let b = &p.basic;
    b.texture != 0.0 || b.clarity != 0.0 || b.dehaze != 0.0
}

/// 本帧是否启用了细节类效果（降噪/锐化）。
fn detail_active(p: &GradeParams) -> bool {
    let d = &p.detail;
    d.noise_luminance > 0.0 || d.noise_color > 0.0 || d.sharpen_amount > 0.0
}

/// 空间类或细节类任一启用，都要走多趟链路。
fn chain_active(p: &GradeParams) -> bool {
    spatial_active(p) || detail_active(p)
}

/// 与 CPU `spatial::blur` 一致：六趟半径 r,r,0.66r,0.66r,0.44r,0.44r（各自四舍五入）。
fn blur_radii_from(r: f32) -> [f32; BLUR_PASSES] {
    let a = r.round().max(1.0);
    let b = (r * 0.66).round().max(1.0);
    let c = (r * 0.44).round().max(1.0);
    [a, a, b, b, c, c]
}

/// 空间类效果的半径随画面短边缩放（与 CPU `spatial::enhance` 一致）。
fn blur_radii(short: f32, scale: f32, floor: f32) -> [f32; BLUR_PASSES] {
    blur_radii_from((short * scale).max(floor))
}

/// 示波器采样尺寸：长边不超过 320，保持画面比例。
fn scope_dims(w: u32, h: u32) -> (u32, u32) {
    let long = w.max(h).max(1);
    if long <= 320 {
        return (w.max(1), h.max(1));
    }
    let s = 320.0 / long as f32;
    (
        ((w as f32 * s).round() as u32).max(1),
        ((h as f32 * s).round() as u32).max(1),
    )
}

/// 视频预览的一帧资源缓存，避免每帧重新创建纹理和缓冲。
struct PreviewSlot {
    size: (u32, u32),
    src: wgpu::Texture,
    dst: std::sync::Arc<wgpu::Texture>,
    readback: wgpu::Buffer,
    uniform: wgpu::Buffer,
    lut: wgpu::Buffer,
    /// 本帧生效的局部蒙版（逐帧重写，播放中读时间窗）。
    locals: wgpu::Buffer,
    /// 胶片 LUT 颜色表；容量只增不减，换更大的 LUT 时才重建。
    cube: wgpu::Buffer,
    cube_entries: usize,
    /// 上一次上传的 LUT 编号；播放中不变，省掉每帧重传整张表。
    last_lut: Option<u64>,
    bind: wgpu::BindGroup,
    /// 伪色显示纹理：`dst` 保持真实画面，伪色只写这一块，直方图/示波器不受影响。
    fc: std::sync::Arc<wgpu::Texture>,
    fc_bind: wgpu::BindGroup,
    /// 示波器采样（长边约 320）的纹理、回读缓冲与绑定组。
    scope_tex: std::sync::Arc<wgpu::Texture>,
    scope_bind: wgpu::BindGroup,
    scope_readback: wgpu::Buffer,
    scope_padded: u32,
    scope_size: (u32, u32),
    /// 上一次示波器回读的映射请求：还在飞行中就不提交新任务，避免卡住播放。
    scope_pending: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    /// 回读时每行的字节数（按 256 对齐）。
    padded: u32,
    /// RGB8 → RGBA8 的暂存缓冲，逐帧复用，避免每帧重新分配几百 MB 的临时内存。
    rgba: Vec<u8>,
    /// 上一次上传的调色参数：参数没变就不重算 LUT、不重写 uniform。
    /// 播放时参数通常整段不变，这一份缓存省掉每帧的 LUT 构建。
    last_params: Option<GradeParams>,
    /// 上一次上传的输入色彩空间矩阵（随参数缓存一起判断要不要重写 uniform）。
    last_matrix: Option<[[f32; 3]; 3]>,
    /// 多趟链路（空间类/细节类）的资源；第一次用到时才创建。
    spatial: Option<Box<SpatialRes>>,
}

impl Gpu {
    /// 初始化适配器与设备；没有可用适配器时返回错误（调用方可据此跳过）。
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "没有可用的 wgpu 适配器".to_string())?;

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ycolor-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::default(),
            },
            None,
        ))
        .map_err(|e| format!("创建 wgpu 设备失败: {e}"))?;

        Self::from_device(
            std::sync::Arc::new(device),
            std::sync::Arc::new(queue),
        )
    }

    /// 在已有的 `wgpu::Device` 上建管线。与 egui 共用同一个设备时用这个：
    /// 调色结果可以直接留在显存里交给 egui 采样，省掉每帧回读。
    pub fn from_device(
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
    ) -> Result<Self, String> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grade.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("grade.wgsl").into()),
        });

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grade-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 胶片 LUT 颜色表。
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grade-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("grade"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        // 预览快路径：输出 Rgba8Unorm（shader 里做 sRGB 编码），只需 2MB 回读。
        let layout8 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grade-bgl-rgba8"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 胶片 LUT 颜色表。
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout8 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grade-layout-rgba8"),
            bind_group_layouts: &[&layout8],
            push_constant_ranges: &[],
        });
        let pipeline8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("grade-rgba8"),
            layout: Some(&pipeline_layout8),
            module: &shader,
            entry_point: "main_rgba8",
            compilation_options: Default::default(),
            cache: None,
        });

        // ---- 空间类多趟链路 ----
        let layout_head = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spatial-bgl-head"),
            entries: &[
                bgl_uniform(0, false),
                bgl_texture(2),
                bgl_storage_texture(7, wgpu::TextureFormat::Rgba32Float),
                bgl_storage_texture(8, wgpu::TextureFormat::R32Float),
            ],
        });
        let layout_blur = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spatial-bgl-blur"),
            entries: &[
                bgl_texture(9),
                bgl_storage_texture(8, wgpu::TextureFormat::R32Float),
                bgl_uniform_sized(12, true, 16),
            ],
        });
        let layout_apply = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spatial-bgl-apply"),
            entries: &[
                bgl_uniform(0, false),
                // 曲线 LUT：中段调色（stage_mid）要用。
                bgl_storage(1, true),
                bgl_texture(2),
                bgl_storage_texture(7, wgpu::TextureFormat::Rgba32Float),
                bgl_storage_texture(8, wgpu::TextureFormat::R32Float),
                bgl_texture(9),
                bgl_texture(14),
                // 去朦胧的大气光，由直方图解算后写入。
                bgl_storage(11, false),
            ],
        });
        let layout_hist = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spatial-bgl-hist"),
            entries: &[
                // hist_count 用 in_bounds 取宽高。
                bgl_uniform(0, false),
                bgl_texture(9),
                bgl_storage(10, false),
                bgl_storage(11, false),
            ],
        });

        let make_pipeline =
            |label: &'static str, layout: &wgpu::BindGroupLayout, entry: &'static str| {
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[layout],
                    push_constant_ranges: &[],
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: entry,
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
        let pipeline_head = make_pipeline("spatial-head", &layout_head, "stage_head");
        let pipeline_blur = make_pipeline("spatial-blur", &layout_blur, "blur");
        let pipeline_texture = make_pipeline("spatial-texture", &layout_apply, "apply_texture");
        let pipeline_clarity = make_pipeline("spatial-clarity", &layout_apply, "apply_clarity");
        let pipeline_dehaze = make_pipeline("spatial-dehaze", &layout_apply, "apply_dehaze");
        let pipeline_dark = make_pipeline("spatial-dark", &layout_apply, "make_dark");
        // 细节（降噪/锐化）：前段调色落盘 + 三条模糊链的收尾。
        let pipeline_mid = make_pipeline("detail-mid", &layout_apply, "stage_mid");
        let pipeline_denoise_luma =
            make_pipeline("detail-denoise-luma", &layout_apply, "apply_denoise_luma");
        let pipeline_make_cb = make_pipeline("detail-make-cb", &layout_apply, "make_cb");
        let pipeline_make_cr = make_pipeline("detail-make-cr", &layout_apply, "make_cr");
        let pipeline_chroma = make_pipeline("detail-chroma", &layout_apply, "apply_chroma");
        let pipeline_sharpen = make_pipeline("detail-sharpen", &layout_apply, "apply_sharpen");
        let pipeline_hist_clear = make_pipeline("spatial-hist-clear", &layout_hist, "hist_clear");
        let pipeline_hist_count = make_pipeline("spatial-hist-count", &layout_hist, "hist_count");
        let pipeline_resolve = make_pipeline("spatial-resolve", &layout_hist, "resolve_atm");
        // 收尾沿用原有的 0/1/2/3(4)/5/6 布局，只是输入换成工作纹理。
        let pipeline_tail = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spatial-tail"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "stage_tail",
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_tail8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spatial-tail8"),
            layout: Some(&pipeline_layout8),
            module: &shader,
            entry_point: "stage_tail8",
            compilation_options: Default::default(),
            cache: None,
        });
        // 细节生效时，末段只做颗粒/暗角/蒙版/LUT（中段调色已经落盘）。
        let pipeline_tail_fx = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("detail-tail"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "stage_tail_fx",
            compilation_options: Default::default(),
            cache: None,
        });
        let pipeline_tail_fx8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("detail-tail8"),
            layout: Some(&pipeline_layout8),
            module: &shader,
            entry_point: "stage_tail_fx8",
            compilation_options: Default::default(),
            cache: None,
        });

        // ---- 预览监视：伪色映射 + 示波器缩小回读 ----
        let monitor_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("monitor.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("monitor.wgsl").into()),
        });
        let layout_monitor = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("monitor-bgl"),
            entries: &[
                bgl_texture(0),
                bgl_storage_texture(1, wgpu::TextureFormat::Rgba8Unorm),
            ],
        });
        let pipeline_layout_monitor =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("monitor-layout"),
                bind_group_layouts: &[&layout_monitor],
                push_constant_ranges: &[],
            });
        let make_monitor =
            |label: &'static str, entry: &'static str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout_monitor),
                    module: &monitor_shader,
                    entry_point: entry,
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
        let pipeline_fc = make_monitor("monitor-false-color", "false_color_map");
        let pipeline_down = make_monitor("monitor-downsample", "downsample");

        Ok(Self {
            device,
            queue,
            pipeline,
            layout,
            pipeline8,
            layout8,
            pipeline_head,
            layout_head,
            pipeline_blur,
            layout_blur,
            pipeline_texture,
            pipeline_clarity,
            pipeline_dehaze,
            pipeline_dark,
            layout_apply,
            pipeline_mid,
            pipeline_denoise_luma,
            pipeline_make_cb,
            pipeline_make_cr,
            pipeline_chroma,
            pipeline_sharpen,
            pipeline_hist_clear,
            pipeline_hist_count,
            pipeline_resolve,
            layout_hist,
            pipeline_tail,
            pipeline_tail8,
            pipeline_tail_fx,
            pipeline_tail_fx8,
            pipeline_fc,
            pipeline_down,
            layout_monitor,
            preview: std::sync::Mutex::new(None),
        })
    }

    /// 建立一套空间类效果用的工作纹理/平面与固定绑定组。
    fn create_spatial(
        &self,
        src: &wgpu::Texture,
        uniform: &wgpu::Buffer,
        w: u32,
        h: u32,
    ) -> SpatialRes {
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let work: [wgpu::Texture; 4] = std::array::from_fn(|_| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("spatial-work"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        });
        let plane: [wgpu::Texture; 6] = std::array::from_fn(|_| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("spatial-plane"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        });
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let work_read: [wgpu::TextureView; 4] = std::array::from_fn(|i| view(&work[i]));
        let work_write: [wgpu::TextureView; 4] = std::array::from_fn(|i| view(&work[i]));
        let plane_read: [wgpu::TextureView; 6] = std::array::from_fn(|i| view(&plane[i]));
        let plane_write: [wgpu::TextureView; 6] = std::array::from_fn(|i| view(&plane[i]));

        let hist = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial-hist"),
            size: (HIST_BINS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let atm = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial-atm"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blurp = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spatial-blurp"),
            size: (SPATIAL_KINDS * BLUR_PASSES) as u64 * BLUR_SLOT as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let head = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spatial-head"),
            layout: &self.layout_head,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view(src)),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&work_write[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&plane_write[0]),
                },
            ],
        });

        // 6 个纹理对：亮度两条链的入口 + 乒乓 + 色度降噪的 4↔5。
        let pairs = [(0usize, 2usize), (1, 2), (2, 3), (3, 2), (4, 5), (5, 4)];
        let blur: [wgpu::BindGroup; 6] = std::array::from_fn(|i| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spatial-blur"),
                layout: &self.layout_blur,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&plane_read[pairs[i].0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&plane_write[pairs[i].1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        // 只暴露一个 16 字节槽，才能用 dynamic offset 逐趟切换参数。
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &blurp,
                            offset: 0,
                            size: wgpu::BufferSize::new(16),
                        }),
                    },
                ],
            })
        });

        let hist_bind = |luma: usize| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spatial-hist"),
                layout: &self.layout_hist,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&plane_read[luma]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: hist.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: atm.as_entire_binding(),
                    },
                ],
            })
        };
        let hist_clear = hist_bind(0);
        let hist_resolve = hist_bind(0);
        let hist_count = [hist_bind(0), hist_bind(1)];

        SpatialRes {
            size: (w, h),
            work_read,
            work_write,
            plane_read,
            plane_write,
            atm,
            blurp,
            head,
            blur,
            hist_clear,
            hist_resolve,
            hist_count,
        }
    }

    /// 应用级绑定组：读工作纹理/亮度平面，写工作纹理/亮度平面。
    fn spatial_apply(
        &self,
        res: &SpatialRes,
        uniform: &wgpu::Buffer,
        lut: &wgpu::Buffer,
        in_work: usize,
        base: usize,
        blur: usize,
        out_work: usize,
        out_plane: usize,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spatial-apply"),
            layout: &self.layout_apply,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lut.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&res.work_read[in_work]),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&res.work_write[out_work]),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&res.plane_write[out_plane]),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&res.plane_read[base]),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&res.plane_read[blur]),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: res.atm.as_entire_binding(),
                },
            ],
        })
    }

    /// 六趟可分离盒式模糊：从 `src_plane` 出发。
    /// 亮度链（0/1 入口）结果落在 P3；色度链起点 4 落回 P4，起点 5 落回 P5。
    fn blur_chain(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        res: &SpatialRes,
        kind: usize,
        src_plane: usize,
        gx: u32,
        gy: u32,
    ) {
        pass.set_pipeline(&self.pipeline_blur);
        let mut pair = match src_plane {
            0 => 0,
            1 => 1,
            4 => 4,
            _ => 5,
        };
        for i in 0..BLUR_PASSES {
            let offset = ((kind * BLUR_PASSES + i) as u32) * BLUR_SLOT;
            pass.set_bind_group(0, &res.blur[pair], &[offset]);
            pass.dispatch_workgroups(gx, gy, 1);
            pair = match pair {
                0 | 1 => 2,
                2 => 3,
                3 => 2,
                4 => 5,
                _ => 4,
            };
        }
    }

    /// 执行完整的多趟链路：head → 纹理/清晰度/去朦胧 →（有细节时）中段调色 →
    /// 降噪/锐化 → tail。
    #[allow(clippy::too_many_arguments)]
    fn run_spatial(
        &self,
        res: &SpatialRes,
        uniform: &wgpu::Buffer,
        lut: &wgpu::Buffer,
        locals: &wgpu::Buffer,
        cube: &wgpu::Buffer,
        p: &GradeParams,
        out8: Option<&wgpu::Texture>,
        out32: Option<&wgpu::Texture>,
    ) {
        let (w, h) = res.size;
        let short = w.min(h) as f32;
        let dp = &p.detail;
        // 色度降噪的模糊半径与 CPU 一致：1.0 + 强度 × 3。
        let chroma_r = 1.0 + (dp.noise_color / 100.0) * 3.0;
        let radii = [
            blur_radii(short, 0.0016, 1.0),
            blur_radii(short, 0.012, 2.0),
            blur_radii(short, 0.02, 3.0),
            blur_radii_from(chroma_r),
            blur_radii_from(chroma_r),
            blur_radii_from(dp.sharpen_radius.max(0.5)),
        ];
        // 每趟参数占一个 256B 对齐的槽，供 dynamic offset 逐趟取用。
        for (kind, list) in radii.iter().enumerate() {
            for (i, r) in list.iter().enumerate() {
                let slot = ((kind * BLUR_PASSES + i) as u64) * BLUR_SLOT as u64;
                let vals = [*r, w as f32, h as f32, if i % 2 == 1 { 1.0 } else { 0.0 }];
                self.queue
                    .write_buffer(&res.blurp, slot, bytemuck::cast_slice(&vals));
            }
        }

        let gx = w.div_ceil(8);
        let gy = h.div_ceil(8);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spatial"),
        });
        let mut cur_work = 0usize;
        let mut cur_luma = 0usize;
        let t = p.basic.texture != 0.0;
        let c = p.basic.clarity != 0.0;
        let d = p.basic.dehaze != 0.0;
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spatial"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_head);
            pass.set_bind_group(0, &res.head, &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            if t {
                self.blur_chain(&mut pass, res, 0, 0, gx, gy);
                let bg = self.spatial_apply(res, uniform, lut, 0, 0, 3, 1, 1);
                pass.set_pipeline(&self.pipeline_texture);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                cur_work = 1;
                cur_luma = 1;
            }
            if c {
                self.blur_chain(&mut pass, res, 1, cur_luma, gx, gy);
                let (ow, ol) = if t { (2, 0) } else { (1, 1) };
                let bg = self.spatial_apply(res, uniform, lut, cur_work, cur_luma, 3, ow, ol);
                pass.set_pipeline(&self.pipeline_clarity);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                cur_work = ow;
                cur_luma = ol;
            }
            if d {
                let dark = 1 - cur_luma;
                // 暗通道写进空闲的亮度平面，模糊后落在 P1。
                let bg = self.spatial_apply(
                    res,
                    uniform,
                    lut,
                    cur_work,
                    1 - dark,
                    2,
                    (cur_work + 1) % 4,
                    dark,
                );
                pass.set_pipeline(&self.pipeline_dark);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                self.blur_chain(&mut pass, res, 2, dark, gx, gy);

                pass.set_pipeline(&self.pipeline_hist_clear);
                pass.set_bind_group(0, &res.hist_clear, &[]);
                pass.dispatch_workgroups((HIST_BINS / 64) as u32, 1, 1);
                pass.set_pipeline(&self.pipeline_hist_count);
                pass.set_bind_group(0, &res.hist_count[cur_luma], &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                pass.set_pipeline(&self.pipeline_resolve);
                pass.set_bind_group(0, &res.hist_resolve, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                let bg = self.spatial_apply(res, uniform, lut, cur_work, cur_luma, 3, 3, 1 - cur_luma);
                pass.set_pipeline(&self.pipeline_dehaze);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                cur_work = 3;
            }

            let denoise_luma = dp.noise_luminance > 0.0;
            let denoise_color = dp.noise_color > 0.0;
            let sharpen = dp.sharpen_amount > 0.0;
            let detail = denoise_luma || denoise_color || sharpen;
            if detail {
                // 中段调色（鲜艳度/饱和度/曲线/HSL/分级）先落盘，
                // 细节插在它之后、颗粒/暗角之前——与 CPU 管线同序。
                let mid_work = (cur_work + 1) % 4;
                let mid_plane = 1 - cur_luma;
                let bg =
                    self.spatial_apply(res, uniform, lut, cur_work, cur_luma, 2, mid_work, mid_plane);
                pass.set_pipeline(&self.pipeline_mid);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
                cur_work = mid_work;
                cur_luma = mid_plane;

                if denoise_luma {
                    let ow = (cur_work + 1) % 4;
                    let ol = 1 - cur_luma;
                    let bg = self.spatial_apply(res, uniform, lut, cur_work, cur_luma, 2, ow, ol);
                    pass.set_pipeline(&self.pipeline_denoise_luma);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(gx, gy, 1);
                    cur_work = ow;
                    cur_luma = ol;
                }

                if denoise_color {
                    let scratch = (cur_work + 1) % 4;
                    // cb 写进 P4，走 4↔5 的模糊链，结果仍落回 P4；
                    // cr 写进空闲的亮度平面，走 0/1→2→3 的链，结果落在 P3。
                    // 两条链的乒乓平面互不重叠，不会互相覆盖。
                    let bg = self.spatial_apply(res, uniform, lut, cur_work, cur_luma, 2, scratch, 4);
                    pass.set_pipeline(&self.pipeline_make_cb);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(gx, gy, 1);

                    let cr_plane = 1 - cur_luma;
                    let bg =
                        self.spatial_apply(res, uniform, lut, cur_work, cur_luma, 2, scratch, cr_plane);
                    pass.set_pipeline(&self.pipeline_make_cr);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(gx, gy, 1);

                    self.blur_chain(&mut pass, res, 3, 4, gx, gy);
                    self.blur_chain(&mut pass, res, 4, cr_plane, gx, gy);

                    let ow = (cur_work + 1) % 4;
                    let ol = 1 - cur_luma;
                    let bg = self.spatial_apply(res, uniform, lut, cur_work, 4, 3, ow, ol);
                    pass.set_pipeline(&self.pipeline_chroma);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(gx, gy, 1);
                    cur_work = ow;
                    cur_luma = ol;
                }

                if sharpen {
                    // 亮度平面六趟模糊后落在 P3，USM 从 P3 取模糊值。
                    self.blur_chain(&mut pass, res, 5, cur_luma, gx, gy);
                    let ow = (cur_work + 1) % 4;
                    let bg = self.spatial_apply(
                        res,
                        uniform,
                        lut,
                        cur_work,
                        cur_luma,
                        3,
                        ow,
                        1 - cur_luma,
                    );
                    pass.set_pipeline(&self.pipeline_sharpen);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(gx, gy, 1);
                    cur_work = ow;
                }
            }

            // 收尾：后半段调色 + 局部蒙版 + LUT（细节生效时中段已落盘，只做颗粒/暗角）。
            let (tail8, tail32) = if detail {
                (&self.pipeline_tail_fx8, &self.pipeline_tail_fx)
            } else {
                (&self.pipeline_tail8, &self.pipeline_tail)
            };
            let src_view = &res.work_read[cur_work];
            if let Some(dst) = out8 {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("spatial-tail8"),
                    layout: &self.layout8,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: lut.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(src_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(
                                &dst.create_view(&wgpu::TextureViewDescriptor::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: locals.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: cube.as_entire_binding(),
                        },
                    ],
                });
                pass.set_pipeline(tail8);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            } else if let Some(dst) = out32 {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("spatial-tail"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: lut.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(src_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                &dst.create_view(&wgpu::TextureViewDescriptor::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: locals.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: cube.as_entire_binding(),
                        },
                    ],
                });
                pass.set_pipeline(tail32);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// 在 GPU 上应用调色参数，返回线性光 RGB 结果。
    pub fn grade(&self, img: &Image, p: &GradeParams) -> Result<Image, String> {
        let (w, h) = (img.width, img.height);
        if w == 0 || h == 0 {
            return Ok(Image::new(w, h));
        }

        let uniform = pack_uniforms(p, w, h, None, None);
        let lut = build_lut(p);

        // 白平衡增益由 shader 应用（打包在 uniform 里），这里只做 RGBA 展开。
        let mut pixels = vec![0f32; w * h * 4];
        for (i, px) in img.data.iter().enumerate() {
            let o = i * 4;
            pixels[o] = px[0];
            pixels[o + 1] = px[1];
            pixels[o + 2] = px[2];
            pixels[o + 3] = 1.0;
        }

        let extent = wgpu::Extent3d {
            width: w as u32,
            height: h as u32,
            depth_or_array_layers: 1,
        };

        let src = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("grade-src"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&pixels),
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some((w * 16) as u32),
                rows_per_image: Some(h as u32),
            },
            extent,
        );

        let dst = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("grade-dst"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade-uniform"),
            size: (UNIFORM_FLOATS * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform_buf, 0, bytemuck::cast_slice(&uniform));

        let lut_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade-lut"),
            size: (lut.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&lut_buf, 0, bytemuck::cast_slice(&lut));

        // 这条链路不处理局部蒙版（调用方只在没有蒙版时才走 GPU），
        // 但仍要绑一块合法的 locals 缓冲：头部计数为 0，shader 直接跳过。
        let locals_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade-locals"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // 这条链路的 LUT 仍在 CPU 侧叠加，shader 里只需绑一块合法占位缓冲。
        let cube_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade-cube"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // copy_texture_to_buffer 要求每行按 256 字节对齐。
        let unpadded = (w * 16) as u32;
        let padded = unpadded.div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grade-readback"),
            size: (padded as usize * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("grade-encoder"),
            });
        if chain_active(p) {
            // 纹理/清晰度/去朦胧/降噪/锐化：多趟链路自己提交，结果仍写在 dst 里。
            let res = self.create_spatial(&src, &uniform_buf, w as u32, h as u32);
            self.run_spatial(
                &res,
                &uniform_buf,
                &lut_buf,
                &locals_buf,
                &cube_buf,
                p,
                None,
                Some(&dst),
            );
        } else {
            let src_view = src.create_view(&wgpu::TextureViewDescriptor::default());
            let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grade-bg"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&dst_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: locals_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: cube_buf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("grade-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(w.div_ceil(8) as u32, h.div_ceil(8) as u32, 1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &dst,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &readback,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h as u32),
                },
            },
            extent,
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("读回通道断开: {e}"))?
            .map_err(|e| format!("读回映射失败: {e}"))?;

        let mut out = Image::new(w, h);
        {
            let mapped = slice.get_mapped_range();
            let floats: &[f32] = bytemuck::cast_slice(&mapped);
            for y in 0..h {
                let row = y * (padded as usize / 4);
                for x in 0..w {
                    let o = row + x * 4;
                    out.data[y * w + x] = [floats[o], floats[o + 1], floats[o + 2]];
                }
            }
        }
        readback.unmap();
        Ok(out)
    }

    /// 视频预览专用：直接吃 8bit RGB 帧，返回可直接上屏的 RGBA8（sRGB）。
    ///
    /// 和 [`Self::grade`] 的区别：纹理/缓冲按尺寸复用、进出都是 8bit，
    /// 540p 下单帧只要几毫秒，够 60fps 播放。
    pub fn grade_preview(
        &self,
        rgb8: &[u8],
        w: usize,
        h: usize,
        p: &GradeParams,
        time: Option<f64>,
        lut: Option<&Lut>,
        matrix: Option<&[[f32; 3]; 3]>,
    ) -> Result<Vec<u8>, String> {
        self.encode_preview(rgb8, w, h, p, time, lut, matrix)?;
        self.read_preview(w, h)
    }

    /// 视频预览快路径：调色结果留在显存里，返回可以直接采样的纹理。
    ///
    /// 与 [`Self::grade_preview`] 相比少一段回读 CPU 的往返，播放时每帧省几毫秒。
    /// `matrix` 是输入色彩空间的 OCIO 等价矩阵（默认 sRGB 传 `None`）。
    /// `false_color` 为真时返回伪色纹理（全分辨率、逐帧生效），原纹理不受影响。
    pub fn grade_preview_texture(
        &self,
        rgb8: &[u8],
        w: usize,
        h: usize,
        p: &GradeParams,
        time: Option<f64>,
        lut: Option<&Lut>,
        matrix: Option<&[[f32; 3]; 3]>,
        false_color: bool,
    ) -> Result<std::sync::Arc<wgpu::Texture>, String> {
        let tex = self.encode_preview(rgb8, w, h, p, time, lut, matrix)?;
        if false_color {
            self.false_color_texture()
        } else {
            Ok(tex)
        }
    }

    /// 把调色结果映射成伪色，返回显示纹理；`dst` 保持真实画面。
    pub fn false_color_texture(&self) -> Result<std::sync::Arc<wgpu::Texture>, String> {
        let mut slot = self
            .preview
            .lock()
            .map_err(|_| "预览资源锁被污染".to_string())?;
        let s = slot.as_mut().ok_or_else(|| "预览纹理还没创建".to_string())?;
        let (w, h) = s.size;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview-fc-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("preview-fc-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_fc);
            pass.set_bind_group(0, &s.fc_bind, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(s.fc.clone())
    }

    /// 示波器采样：把预览纹理缩到长边 320 再回读，返回 (RGBA8, 宽, 高)。
    ///
    /// 回读量只有整帧的几十分之一，而且**不阻塞**：这一帧提交映射、下一帧取结果，
    /// 播放中示波器只落后一帧，却不卡在 `poll(Wait)` 上拖低播放帧率。
    /// 返回值是上一帧的采样；还没就绪时返回 `None`（调用方沿用上一次的示波器画面）。
    pub fn read_preview_scaled(
        &self,
        w: usize,
        h: usize,
    ) -> Result<Option<(Vec<u8>, usize, usize)>, String> {
        let mut slot = self
            .preview
            .lock()
            .map_err(|_| "预览资源锁被污染".to_string())?;
        let s = slot.as_mut().ok_or_else(|| "预览纹理还没创建".to_string())?;
        if s.size != (w as u32, h as u32) {
            return Err("预览纹理尺寸不匹配".to_string());
        }
        let (sw, sh) = s.scope_size;
        let slice = s.scope_readback.slice(..);

        // 先把上一帧的结果收掉；还在飞行中就这一帧跳过，不提交新任务。
        if let Some(pending) = s.scope_pending.take() {
            let _ = self.device.poll(wgpu::Maintain::Poll);
            match pending.try_recv() {
                Ok(Ok(())) => {
                    let mut out = Vec::with_capacity((sw * sh * 4) as usize);
                    {
                        let mapped = slice.get_mapped_range();
                        let row = (sw * 4) as usize;
                        if s.scope_padded as usize == row {
                            out.extend_from_slice(&mapped[..row * sh as usize]);
                        } else {
                            for y in 0..sh as usize {
                                let off = y * s.scope_padded as usize;
                                out.extend_from_slice(&mapped[off..off + row]);
                            }
                        }
                    }
                    s.scope_readback.unmap();
                    return Ok(Some((out, sw as usize, sh as usize)));
                }
                Ok(Err(_)) => {
                    // 映射失败：缓冲已由 wgpu 解映射，下次重新请求即可。
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    s.scope_pending = Some(pending);
                    return Ok(None);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {}
            }
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview-scope-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("preview-scope-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_down);
            pass.set_bind_group(0, &s.scope_bind, &[]);
            pass.dispatch_workgroups(sw.div_ceil(8), sh.div_ceil(8), 1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &s.scope_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &s.scope_readback,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(s.scope_padded),
                    rows_per_image: Some(sh),
                },
            },
            wgpu::Extent3d {
                width: sw,
                height: sh,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        s.scope_pending = Some(rx);
        let _ = self.device.poll(wgpu::Maintain::Poll);
        Ok(None)
    }

    /// 把预览纹理拷回 CPU（暂停时算直方图用）。
    ///
    /// 播放中不要调用：`poll(Wait)` 会停下来等 GPU 跑完。
    pub fn read_preview(&self, w: usize, h: usize) -> Result<Vec<u8>, String> {
        let mut slot = self
            .preview
            .lock()
            .map_err(|_| "预览资源锁被污染".to_string())?;
        let s = slot.as_mut().ok_or_else(|| "预览纹理还没创建".to_string())?;
        if s.size != (w as u32, h as u32) {
            return Err("预览纹理尺寸不匹配".to_string());
        }
        let extent = wgpu::Extent3d {
            width: w as u32,
            height: h as u32,
            depth_or_array_layers: 1,
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview-readback-encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &s.dst,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &s.readback,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(s.padded),
                    rows_per_image: Some(h as u32),
                },
            },
            extent,
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = s.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("读回通道断开: {e}"))?
            .map_err(|e| format!("读回映射失败: {e}"))?;

        let mut out = Vec::with_capacity(w * h * 4);
        {
            let mapped = slice.get_mapped_range();
            let row = w * 4;
            if s.padded as usize == row {
                // 行宽本来就对齐（1280 / 1920 等常见宽度）：一次整块拷贝最省。
                out.extend_from_slice(&mapped[..row * h]);
            } else {
                for y in 0..h {
                    let off = y * s.padded as usize;
                    out.extend_from_slice(&mapped[off..off + row]);
                }
            }
        }
        s.readback.unmap();
        Ok(out)
    }

    /// 上传一帧 8bit RGB、写参数、跑调色 pass；结果留在 `dst` 纹理里。
    fn encode_preview(
        &self,
        rgb8: &[u8],
        w: usize,
        h: usize,
        p: &GradeParams,
        time: Option<f64>,
        lut: Option<&Lut>,
        matrix: Option<&[[f32; 3]; 3]>,
    ) -> Result<std::sync::Arc<wgpu::Texture>, String> {
        let need = w * h * 3;
        if w == 0 || h == 0 || rgb8.len() < need {
            return Err("预览帧数据不完整".to_string());
        }
        let (wu, hu) = (w as u32, h as u32);
        let extent = wgpu::Extent3d {
            width: wu,
            height: hu,
            depth_or_array_layers: 1,
        };

        let mut slot = self
            .preview
            .lock()
            .map_err(|_| "预览资源锁被污染".to_string())?;
        if slot.as_ref().map(|s| s.size) != Some((wu, hu)) {
            *slot = Some(self.create_preview_slot(wu, hu));
        }
        let s = slot.as_mut().unwrap();

        // RGB8 → RGBA8：保留 sRGB 原值，解码放在 shader 里做。
        // 复用同一份缓冲并按 4 像素展开写，避免逐像素扩展时的向量扩容与边界检查。
        let rgba = &mut s.rgba;
        let out_len = w * h * 4;
        rgba.clear();
        rgba.resize(out_len, 255);
        let groups = need / 12;
        for (src, dst) in rgb8[..groups * 12]
            .chunks_exact(12)
            .zip(rgba.chunks_exact_mut(16))
        {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[4] = src[3];
            dst[5] = src[4];
            dst[6] = src[5];
            dst[8] = src[6];
            dst[9] = src[7];
            dst[10] = src[8];
            dst[12] = src[9];
            dst[13] = src[10];
            dst[14] = src[11];
        }
        // 结尾不足 4 像素的零头单独补一遍。
        for (i, src) in rgb8[groups * 12..need].chunks_exact(3).enumerate() {
            let o = (groups * 4 + i) * 4;
            rgba[o] = src[0];
            rgba[o + 1] = src[1];
            rgba[o + 2] = src[2];
        }
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &s.src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba.as_slice(),
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some((w * 4) as u32),
                rows_per_image: Some(hu),
            },
            extent,
        );

        // 参数或 LUT 换过才重写 uniform / 曲线表 / 胶片 LUT 表；
        // 播放中这些通常整段不变，这里一次都不跑。
        let lut_rev = lut.map(|l| l.revision);
        let lut_changed = s.last_lut != lut_rev;
        let matrix_changed = s.last_matrix.as_ref() != matrix;
        if s.last_params.as_ref() != Some(p) || lut_changed || matrix_changed {
            let mut uni = pack_uniforms(p, w, h, lut.map(|l| (l, p.lut.strength)), matrix);
            // FLAG_SRGB_IN：告诉 shader 输入是 8bit sRGB 原值。
            uni[34] += 8.0;
            self.queue
                .write_buffer(&s.uniform, 0, bytemuck::cast_slice(&uni));
            let curve = build_lut(p);
            self.queue
                .write_buffer(&s.lut, 0, bytemuck::cast_slice(&curve));
            s.last_params = Some(p.clone());
            s.last_matrix = matrix.copied();
        }
        if lut_changed {
            if let Some(l) = lut {
                // 颜色表按 vec4 存储；容量不够（换更大的 LUT）才重建缓冲与绑定组。
                if s.cube_entries < l.table.len() {
                    s.cube = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("preview-cube"),
                        size: (l.table.len() * 16) as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    s.cube_entries = l.table.len();
                    s.bind = self.preview_bind(&s.uniform, &s.lut, &s.cube, &s.src, &s.dst, &s.locals);
                }
                let cube = pack_cube(l);
                self.queue
                    .write_buffer(&s.cube, 0, bytemuck::cast_slice(&cube));
            }
            s.last_lut = lut_rev;
        }

        // 局部蒙版按时间窗生效，逐帧重写（1.8KB，开销可忽略）。
        let locals = pack_locals(p, time);
        self.queue
            .write_buffer(&s.locals, 0, bytemuck::cast_slice(&locals));

        // 空间类与细节类走多趟链路；其余参数仍在同一趟 shader 里完成。
        if chain_active(p) {
            if s.spatial.as_ref().map(|r| r.size) != Some((wu, hu)) {
                let res = self.create_spatial(&s.src, &s.uniform, wu, hu);
                s.spatial = Some(Box::new(res));
            }
            let res = s.spatial.as_ref().unwrap();
            self.run_spatial(
                res,
                &s.uniform,
                &s.lut,
                &s.locals,
                &s.cube,
                p,
                Some(s.dst.as_ref()),
                None,
            );
            return Ok(s.dst.clone());
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("preview-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("preview-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline8);
            pass.set_bind_group(0, &s.bind, &[]);
            pass.dispatch_workgroups(wu.div_ceil(8), hu.div_ceil(8), 1);
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(s.dst.clone())
    }

    fn create_preview_slot(&self, w: u32, h: u32) -> PreviewSlot {
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let src = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview-src"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let dst = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview-dst"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            // TEXTURE_BINDING：快路径直接把这块纹理交给 egui 采样，不回读。
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            // shader 写进来的是 sRGB 原值；egui 采样时按 sRGB 纹理解开，
            // 才能和它自己的贴图走同一条颜色链路（否则会二次提亮、看起来过曝）。
            view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
        });
        let padded = (w * 4).div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview-readback"),
            size: padded as u64 * h as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview-uniform"),
            size: (UNIFORM_FLOATS * 4) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lut = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview-lut"),
            size: (LUT_N * LUT_CHANNELS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let locals = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview-locals"),
            size: (LOCALS_VECS * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // 先用一块空表占位；载入 LUT 时按需扩容。
        let cube = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview-cube"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = self.preview_bind(&uniform, &lut, &cube, &src, &dst, &locals);
        // 伪色显示纹理：原 dst 保持真实画面，伪色只写这一块。
        let fc = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview-fc"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
        });
        // 示波器采样纹理：长边缩到 320，回读量只有整帧的几十分之一。
        let (sw, sh) = scope_dims(w, h);
        let scope_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preview-scope"),
            size: wgpu::Extent3d {
                width: sw,
                height: sh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let scope_padded = (sw * 4).div_ceil(256) * 256;
        let scope_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview-scope-readback"),
            size: scope_padded as u64 * sh as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let fc_bind = self.monitor_bind(&dst, &fc);
        let scope_bind = self.monitor_bind(&dst, &scope_tex);
        PreviewSlot {
            size: (w, h),
            src,
            dst: std::sync::Arc::new(dst),
            readback,
            uniform,
            lut,
            locals,
            cube,
            cube_entries: 1,
            last_lut: None,
            bind,
            fc: std::sync::Arc::new(fc),
            fc_bind,
            scope_tex: std::sync::Arc::new(scope_tex),
            scope_bind,
            scope_readback,
            scope_padded,
            scope_size: (sw, sh),
            scope_pending: None,
            padded,
            rgba: Vec::new(),
            last_params: None,
            last_matrix: None,
            spatial: None,
        }
    }

    /// 伪色 / 缩小回读共用的绑定组：源纹理 → 目标纹理。
    fn monitor_bind(&self, src: &wgpu::Texture, dst: &wgpu::Texture) -> wgpu::BindGroup {
        let src_view = src.create_view(&wgpu::TextureViewDescriptor::default());
        let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("monitor-bg"),
            layout: &self.layout_monitor,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
            ],
        })
    }

    /// 建预览用的绑定组。LUT 表扩容后需要连同新缓冲一起重建。
    fn preview_bind(
        &self,
        uniform: &wgpu::Buffer,
        lut: &wgpu::Buffer,
        cube: &wgpu::Buffer,
        src: &wgpu::Texture,
        dst: &wgpu::Texture,
        locals: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let src_view = src.create_view(&wgpu::TextureViewDescriptor::default());
        let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("preview-bg"),
            layout: &self.layout8,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lut.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: locals.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: cube.as_entire_binding(),
                },
            ],
        })
    }
}

/// 工程里的局部蒙版能否完全交给 GPU 计算。
///
/// 线性 / 径向 / 画笔蒙版都能在 shader 里逐像素求权重；
/// 栅格蒙版和含空间类修正（纹理/清晰度/去朦胧/锐化）的蒙版仍需 CPU。
pub fn locals_supported(p: &GradeParams) -> bool {
    let mut used = 0usize;
    let mut dabs = 0usize;
    for adj in &p.local {
        if adj.correction.is_identity() {
            continue;
        }
        let c = &adj.correction;
        if c.texture != 0.0 || c.clarity != 0.0 || c.dehaze != 0.0 || c.sharpness != 0.0 {
            return false;
        }
        match &adj.mask {
            Mask::Linear { .. } | Mask::Radial { .. } => {}
            Mask::Brush { dabs: list, .. } => dabs += list.len(),
            Mask::Raster { .. } => return false,
        }
        used += 1;
    }
    used <= MAX_GPU_LOCALS && dabs <= MAX_GPU_DABS
}

/// 把本帧生效的局部蒙版打包进 locals 缓冲（vec4 对齐，布局见 grade.wgsl）。
///
/// 时间窗会随播放推进变化，所以这里按帧重算，不做参数缓存。
fn pack_locals(p: &GradeParams, time: Option<f64>) -> Vec<f32> {
    let mut data = vec![0f32; LOCALS_VECS * 4];
    let mut n = 0usize;
    let mut dab_at = 1 + MAX_GPU_LOCALS * LOCAL_VECS;
    for adj in &p.local {
        if adj.correction.is_identity() || !adj.active_at(time) || n >= MAX_GPU_LOCALS {
            continue;
        }
        let base = (1 + n * LOCAL_VECS) * 4;
        let c = &adj.correction;
        let (kind, invert, p1, p2) = match &adj.mask {
            Mask::Linear {
                x0,
                y0,
                x1,
                y1,
                invert,
            } => (0, *invert, [*x0, *y0, *x1, *y1], [0.0f32; 4]),
            Mask::Radial {
                cx,
                cy,
                rx,
                ry,
                angle_deg,
                feather,
                invert,
            } => (
                1,
                *invert,
                [*cx, *cy, *rx, *ry],
                [-angle_deg.to_radians(), *feather, 0.0, 0.0],
            ),
            Mask::Brush { dabs, invert } => {
                let start = dab_at - (1 + MAX_GPU_LOCALS * LOCAL_VECS);
                for (i, d) in dabs.iter().enumerate() {
                    let o = (dab_at + i) * 4;
                    if o + 4 > data.len() {
                        break;
                    }
                    data[o] = d.x;
                    data[o + 1] = d.y;
                    data[o + 2] = d.radius;
                    // 负值表示橡皮擦，shader 里据此改走乘法衰减。
                    data[o + 3] = if d.erase { -d.flow } else { d.flow };
                }
                dab_at += dabs.len();
                (
                    2,
                    *invert,
                    [0.0; 4],
                    [start as f32, dabs.len() as f32, 0.0, 0.0],
                )
            }
            Mask::Raster { .. } => continue,
        };
        let g = ops::correction_wb_gains(c);
        data[base] = kind as f32;
        data[base + 1] = if invert { 1.0 } else { 0.0 };
        data[base + 4..base + 8].copy_from_slice(&p1);
        data[base + 8..base + 12].copy_from_slice(&p2);
        data[base + 12] = g[0];
        data[base + 13] = g[1];
        data[base + 14] = g[2];
        data[base + 15] = c.exposure;
        data[base + 16] = c.contrast;
        data[base + 17] = c.highlights;
        data[base + 18] = c.shadows;
        data[base + 19] = c.whites;
        data[base + 20] = c.blacks;
        data[base + 21] = c.saturation;
        n += 1;
    }
    data[0] = n as f32;
    data
}

/// 把参数打包成 `struct P` 的 96 个 f32。
fn pack_uniforms(
    p: &GradeParams,
    w: usize,
    h: usize,
    lut: Option<(&Lut, f32)>,
    matrix: Option<&[[f32; 3]; 3]>,
) -> [f32; UNIFORM_FLOATS] {
    let b = &p.basic;
    let fx = &p.effects;
    let mut v = [0f32; UNIFORM_FLOATS];
    v[0] = b.temp;
    v[1] = b.tint;
    v[2] = b.exposure;
    v[3] = b.contrast;
    v[4] = b.highlights;
    v[5] = b.shadows;
    v[6] = b.whites;
    v[7] = b.blacks;
    v[8] = b.texture;
    v[9] = b.clarity;
    v[10] = b.dehaze;
    v[11] = b.vibrance;
    v[12] = b.saturation;
    v[13] = fx.grain_amount;
    v[14] = fx.grain_size;
    v[15] = fx.grain_roughness;
    v[16] = fx.vignette_amount / 100.0;
    v[17] = fx.vignette_midpoint;
    v[18] = fx.vignette_feather / 100.0;
    v[19] = fx.vignette_highlights / 100.0;

    let wheels = [&p.grading.shadows, &p.grading.midtones, &p.grading.highlights];
    for (i, wh) in wheels.iter().enumerate() {
        let o = 20 + i * 4;
        v[o] = wh.hue;
        v[o + 1] = wh.saturation;
        v[o + 2] = wh.luminance;
    }

    let mut flags = 0u32;
    if !p.curve.is_identity() {
        flags |= 4;
    }
    if !p.hsl.is_identity() {
        flags |= 1;
    }
    if !p.grading.is_identity() {
        flags |= 2;
    }
    // 胶片 LUT：尺寸/类型/强度与输入域；颜色表单独走 storage 缓冲。
    if let Some((l, strength)) = lut {
        v[40] = l.size as f32;
        v[41] = match l.kind {
            ycolor_color::lut::LutKind::OneDim => 1.0,
            ycolor_color::lut::LutKind::ThreeDim => 2.0,
        };
        v[42] = (strength / 100.0).clamp(0.0, 1.0);
        v[44..47].copy_from_slice(&l.domain_min);
        v[48..51].copy_from_slice(&l.domain_max);
        flags |= 16;
    }
    v[32] = p.grading.blending;
    v[33] = p.grading.balance;
    v[34] = flags as f32;
    v[35] = w as f32;
    v[36] = h as f32;
    v[37] = p.grading.global.hue;
    v[38] = p.grading.global.saturation;
    v[39] = p.grading.global.luminance;

    // 白平衡增益借用三个色轮的 padding 位，shader 在线性空间里相乘。
    let gains = wb_gains(b.temp, b.tint);
    v[23] = gains[0];
    v[27] = gains[1];
    v[31] = gains[2];

    for (i, band) in p.hsl.bands().iter().enumerate() {
        let o = 52 + i * 4;
        v[o] = band.hue;
        v[o + 1] = band.saturation;
        v[o + 2] = band.luminance;
    }

    // 输入色彩空间矩阵：非默认输入（P3 等）时由 OCIO 探测得到，
    // shader 在解完 sRGB 之后立刻乘上去，与 CPU 的 OCIO 解码一致。
    if let Some(m) = matrix {
        for row in 0..3 {
            let o = MATRIX_BASE + row * 4;
            v[o..o + 3].copy_from_slice(&m[row]);
        }
        v[34] += 32.0;
    }

    // 细节类参数（锐化 / 降噪），排在矩阵之后。
    let d = &p.detail;
    v[96] = d.sharpen_amount;
    v[97] = d.sharpen_radius;
    v[98] = d.sharpen_detail;
    v[99] = d.sharpen_masking;
    v[100] = d.noise_luminance;
    v[101] = d.noise_color;

    v
}

/// 把 LUT 颜色表打包成 shader 的 `vec4` 数组（16 字节一项，w 留空）。
fn pack_cube(l: &Lut) -> Vec<f32> {
    let mut data = vec![0f32; l.table.len() * 4];
    for (i, rgb) in l.table.iter().enumerate() {
        let o = i * 4;
        data[o] = rgb[0];
        data[o + 1] = rgb[1];
        data[o + 2] = rgb[2];
    }
    data
}

/// 4 通道 × 4096 采样的曲线 LUT（第 4 通道留空，仅占位对齐）。
fn build_lut(p: &GradeParams) -> Vec<f32> {
    let curves = CurveSet::build(&p.curve);
    let mut lut = vec![0f32; LUT_N * LUT_CHANNELS];
    for ch in 0..3 {
        for i in 0..LUT_N {
            let x = i as f32 / (LUT_N - 1) as f32;
            lut[ch * LUT_N + i] = curves.eval(x, ch);
        }
    }
    lut
}
