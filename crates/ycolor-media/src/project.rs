//! 视频工程模型：多轨时间轴，片段按绝对起点摆放，同轨不重叠。
//!
//! 工程文件是双端互通的载体（Windows / Android 共用同一份 JSON），
//! 因此只保存相对稳定的字段：素材路径、入点/出点、轨道与起点、输出规格与调色参数。

use ycolor_color::GradeParams;
use serde::{Deserialize, Serialize};

/// 默认视频轨数量（V1 在最下方）。
pub const DEFAULT_VIDEO_TRACKS: usize = 2;
/// 视频轨数量上限。
pub const MAX_VIDEO_TRACKS: usize = 8;
/// 默认音频轨数量（A1 / A2）。
pub const DEFAULT_AUDIO_TRACKS: usize = 2;
/// 音频轨数量上限。
pub const MAX_AUDIO_TRACKS: usize = 8;

/// 兼容旧代码：视频轨上限。
pub const MAX_TRACKS: usize = MAX_VIDEO_TRACKS;
/// 兼容旧代码：默认音频轨数量。
pub const AUDIO_TRACKS: usize = DEFAULT_AUDIO_TRACKS;

/// 轨道类型。当前实现使用 Video / Audio，其余类型为文字/贴纸/调整层预留。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackKind {
    #[default]
    Video,
    Audio,
    Text,
    Sticker,
    Adjustment,
}

impl TrackKind {
    pub fn is_video(self) -> bool {
        self == Self::Video
    }

    pub fn is_audio(self) -> bool {
        self == Self::Audio
    }
}

/// 时间轴上的一条轨道。
///
/// `clips[].track` 仍是「同类型轨道内的序号」：视频轨 0 = V1，音频轨 0 = A1。
/// 这样旧工程不需要重映射；显示行号由 [`Project::row_of`] 统一换算。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Track {
    pub id: u64,
    pub kind: TrackKind,
    pub name: String,
    pub muted: bool,
    pub hidden: bool,
    pub locked: bool,
}

impl Default for Track {
    fn default() -> Self {
        Self {
            id: 0,
            kind: TrackKind::Video,
            name: String::new(),
            muted: false,
            hidden: false,
            locked: false,
        }
    }
}

/// 默认轨道表：音频轨在前、视频轨在后。
fn default_tracks() -> Vec<Track> {
    let mut tracks = Vec::with_capacity(DEFAULT_AUDIO_TRACKS + DEFAULT_VIDEO_TRACKS);
    for i in 0..DEFAULT_AUDIO_TRACKS {
        tracks.push(Track {
            id: i as u64 + 1,
            kind: TrackKind::Audio,
            name: format!("A{}", i + 1),
            ..Default::default()
        });
    }
    for i in 0..DEFAULT_VIDEO_TRACKS {
        tracks.push(Track {
            id: (DEFAULT_AUDIO_TRACKS + i) as u64 + 1,
            kind: TrackKind::Video,
            name: format!("V{}", i + 1),
            ..Default::default()
        });
    }
    tracks
}

/// 片段类型：视频轨上的画面片段，或音频轨上的纯音频片段。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MediaKind {
    #[default]
    Video,
    Audio,
}

impl MediaKind {
    /// 是否为视频素材。
    pub fn is_video(self) -> bool {
        self == Self::Video
    }

    /// 是否为纯音频素材。
    pub fn is_audio(self) -> bool {
        self == Self::Audio
    }
}

/// 时间轴上的一个片段。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Clip {
    /// 片段唯一 id（工程内稳定；复制/粘贴时重新分配）。
    pub id: u64,
    /// 素材路径。Android 端可存 content:// 或应用内的相对路径。
    pub path: String,
    /// 音视频联动组 id：同组片段一起移动/删除（为后续分离音频预留）。
    pub linked_group: Option<u64>,
    /// 入点（秒）。
    pub in_s: f64,
    /// 出点（秒）。
    pub out_s: f64,
    /// 素材本身的完整时长（秒），用于限制出点上限。
    pub src_duration: f64,
    /// 素材原始宽高与帧率，用于展示与默认输出规格。
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub has_audio: bool,
    /// 同类型轨道内的序号（视频 0 = V1 最下方；音频 0 = A1）。
    pub track: usize,
    /// 在时间轴上的绝对起点（秒）。
    pub start_s: f64,
    /// 片段类型（视频 / 音频）。
    pub kind: MediaKind,
    /// 播放速度倍数：1.0 原速，0.25 慢放，4.0 快放。
    pub speed: f64,
    /// 画面缩放：1.0 为适配画布，0.2–4.0。
    pub scale: f64,
    /// 横向拉伸系数：在 `scale` 基础上再单独放大/压缩 X 轴，1.0 为不变。
    pub scale_x: f64,
    /// 纵向拉伸系数：在 `scale` 基础上再单独放大/压缩 Y 轴，1.0 为不变。
    pub scale_y: f64,
    /// 画面水平偏移（相对画布宽度的比例，正值向右）。
    pub offset_x: f64,
    /// 画面垂直偏移（相对画布高度的比例，正值向下）。
    pub offset_y: f64,
    /// 音量倍数：0.0–2.0，1.0 原音量。
    pub volume: f32,
    /// 是否静音。
    pub muted: bool,
    /// 画面不透明度：0.0 全透明，1.0 不透明。
    pub opacity: f32,
    /// 淡入时长（秒，按时间轴时间计）；0 表示不淡入。
    pub fade_in_s: f64,
    /// 淡出时长（秒，按时间轴时间计）；0 表示不淡出。
    pub fade_out_s: f64,
    /// 片段自己的局部蒙版（时间按片段内秒数算），跟随片段移动/裁剪。
    ///
    /// 为空时沿用工程级蒙版（`Project::params.local`），旧工程行为不变。
    pub local: Vec<ycolor_color::LocalAdjustment>,
    /// 只取素材的第几个声道（0 起）；`None` 表示整条音轨（默认立体声混缩）。
    ///
    /// 分离音频时每个声道生成一条音频片段，各自带一个声道序号。
    pub channel: Option<u32>,
    /// 旧版单级片段调色。打开工程时会迁移成 `nodes` 里的第一个节点，
    /// 新代码只从节点链读取调色参数（保留字段是为了兼容旧工程 JSON）。
    pub grade: GradeParams,
    /// 调色节点链：按数组顺序串联，全部节点应用完再套工程级调色。
    ///
    /// 每个节点都有自己的参数、开关与蒙版；恒等或停用的节点会被跳过。
    pub nodes: Vec<GradeNode>,
}

impl Default for Clip {
    fn default() -> Self {
        Self {
            id: 0,
            path: String::new(),
            linked_group: None,
            in_s: 0.0,
            out_s: 0.0,
            src_duration: 0.0,
            width: 0,
            height: 0,
            fps: 0.0,
            has_audio: false,
            track: 0,
            start_s: 0.0,
            kind: MediaKind::Video,
            speed: 1.0,
            scale: 1.0,
            scale_x: 1.0,
            scale_y: 1.0,
            offset_x: 0.0,
            offset_y: 0.0,
            volume: 1.0,
            muted: false,
            opacity: 1.0,
            fade_in_s: 0.0,
            fade_out_s: 0.0,
            local: Vec::new(),
            channel: None,
            grade: GradeParams::default(),
            nodes: Vec::new(),
        }
    }
}

impl Clip {
    /// 是否为视频轨上的画面片段。
    pub fn is_video(&self) -> bool {
        self.kind == MediaKind::Video
    }

    /// 是否为独立音频片段。
    pub fn is_audio(&self) -> bool {
        self.kind == MediaKind::Audio
    }

    /// 素材区间（秒），不受播放速度影响。
    pub fn source_span(&self) -> f64 {
        (self.out_s - self.in_s).max(0.0)
    }

    /// 片段在时间轴上占用的时长：素材区间按速度折算。
    pub fn duration(&self) -> f64 {
        self.source_span() / self.speed.clamp(0.05, 16.0)
    }

    /// 片段内相对时间换算到素材时间。
    pub fn source_time(&self, local: f64) -> f64 {
        self.in_s + local.max(0.0) * self.speed.clamp(0.05, 16.0)
    }

    /// 片段在时间轴上的结束时间（秒）。
    pub fn end_s(&self) -> f64 {
        self.start_s + self.duration()
    }

    /// 画面在 X / Y 方向的最终缩放：等比缩放 × 单轴拉伸。
    ///
    /// `scale` 负责整体缩放（预览里的四角手柄和滚轮改的就是它），
    /// `scale_x` / `scale_y` 在此基础上单独拉伸某个轴，用于「非等比缩放」。
    pub fn scale_xy(&self) -> (f64, f64) {
        let base = self.scale.clamp(0.1, 4.0);
        (
            base * self.scale_x.clamp(0.1, 4.0),
            base * self.scale_y.clamp(0.1, 4.0),
        )
    }

    /// 片段级调色的有效参数；恒等时返回 `None`。
    ///
    /// 几何、LUT、色彩管理属于工程级，这里清零，避免两级重复应用；
    /// 片段自己的蒙版跟着片段走，时间换算成片段内秒数。
    pub fn clip_grade_at(&self, time: Option<f64>) -> Option<(GradeParams, Option<f64>)> {
        if self.grade == GradeParams::default() {
            return None;
        }
        let mut g = self.grade.clone();
        g.geometry = Default::default();
        g.lut = Default::default();
        g.color = Default::default();
        g.local = self.local.clone();
        // 旧版单级调色也支持蒙版跟踪。
        let local_time = time.map(|t| (t - self.start_s).max(0.0));
        g.resolve_mask_tracks(local_time);
        Some((g, local_time))
    }

    /// 片段的有效调色链：旧版单级调色（若还在）在前，节点按数组顺序在后。
    ///
    /// 返回值里每个元素都是一整趟调色，预览与导出按同样顺序执行。
    pub fn grade_passes(&self, time: Option<f64>) -> Vec<(GradeParams, Option<f64>)> {
        let mut out = Vec::new();
        if let Some(p) = self.clip_grade_at(time) {
            out.push(p);
        }
        for node in &self.nodes {
            if let Some(p) = node.params_at(self.start_s, time) {
                out.push(p);
            }
        }
        out
    }

    /// 是否有任何会产生渲染的节点（用于预览决定是否走多趟路径）。
    pub fn has_grade_passes(&self) -> bool {
        self.grade != GradeParams::default()
            || self.nodes.iter().any(|n| n.is_active())
    }

    /// 素材文件名（不含目录），用于时间轴显示。
    pub fn display_name(&self) -> String {
        std::path::Path::new(&self.path)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| self.path.clone())
    }

    /// 片段内相对时间处的淡入淡出系数（0–1）。
    ///
    /// 淡入淡出按时间轴时间计算，和变速后的片段时长一致，
    /// 这样预览与导出不需要再按素材时间换算一次。
    pub fn fade_gain(&self, local: f64) -> f32 {
        let dur = self.duration();
        if dur <= 0.0 {
            return 1.0;
        }
        let local = local.clamp(0.0, dur);
        let mut gain = 1.0_f32;
        let fade_in = self.fade_in_s.clamp(0.0, dur);
        let fade_out = self.fade_out_s.clamp(0.0, dur);
        if fade_in > 1e-6 && local < fade_in {
            gain *= (local / fade_in) as f32;
        }
        if fade_out > 1e-6 {
            let start = dur - fade_out;
            if local > start {
                gain *= ((dur - local) / fade_out).max(0.0) as f32;
            }
        }
        gain.clamp(0.0, 1.0)
    }

    /// 片段内相对时间处的有效不透明度：基础不透明度 × 淡入淡出系数。
    pub fn opacity_at(&self, local: f64) -> f32 {
        (self.opacity.clamp(0.0, 1.0) * self.fade_gain(local)).clamp(0.0, 1.0)
    }
}

/// 时间轴上的一段可见区间。
///
/// 按所有片段的起止边界切分，每段内覆盖它的最上层片段不变；
/// `clip` 为 `None` 表示这一段没有任何画面（导出时补黑场与静音）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisibleSegment {
    pub clip: Option<usize>,
    pub start: f64,
    pub end: f64,
}

/// 导出用的区段：区段内参与合成的所有视频层（从下到上）。
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSegment {
    pub start: f64,
    pub end: f64,
    pub layers: Vec<usize>,
}

/// 时间 `t` 处参与画面合成的一层。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveLayer {
    pub clip: usize,
    pub local: f64,
    /// 显示行号（越大越靠上）。
    pub row: usize,
}

/// 时间轴上的一段文字（字幕 / 标题 / 花字），预览与导出都会烧进画面。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextItem {
    pub id: u64,
    /// 文字内容，`\n` 换行。
    pub text: String,
    /// 生效区间（项目时间轴秒数）。
    pub start_s: f64,
    pub end_s: f64,
    /// 文字块中心的画面归一化坐标（0–1）。
    pub x: f64,
    pub y: f64,
    /// 字号占画面短边的比例（0.02–0.3）。
    pub size: f64,
    pub color: [u8; 4],
    /// 描边宽度（相对字号的比例），0 表示不描边。
    pub outline: f64,
    pub outline_color: [u8; 4],
    /// 背景条不透明度（0 = 不画背景）。
    pub background: f64,
    /// 背景条颜色（RGBA），透明度取 `background`。
    pub background_color: [u8; 4],
    /// 背景条横向内边距（相对字号的比例），决定底色宽度。
    pub bg_pad_x: f64,
    /// 背景条纵向内边距（相对字号的比例），决定底色高度。
    pub bg_pad_y: f64,
    /// 0 左 / 1 中 / 2 右。
    pub align: u8,
    /// 字幕层号：越大越靠上，导出时后画，覆盖下层。
    pub track: usize,
    /// 字体标识，见 [`TEXT_FONTS`]；空串或未知值用默认字体。
    pub font: String,
    pub enabled: bool,
}

impl Default for TextItem {
    fn default() -> Self {
        Self {
            id: 0,
            text: "字幕".to_string(),
            start_s: 0.0,
            end_s: 3.0,
            x: 0.5,
            y: 0.86,
            size: 0.075,
            color: [255, 255, 255, 255],
            outline: 0.08,
            outline_color: [0, 0, 0, 255],
            background: 0.0,
            background_color: [0, 0, 0, 255],
            bg_pad_x: 0.25,
            bg_pad_y: 0.12,
            align: 1,
            track: 0,
            font: String::new(),
            enabled: true,
        }
    }
}

/// 字幕最多分几层。时间轴高度有限，层数太多会把轨道区挤没。
pub const MAX_TEXT_TRACKS: usize = 8;

/// 可选字体：(标识, 显示名, 候选文件)。标识写进工程文件，改了会影响旧工程。
pub const TEXT_FONTS: &[(&str, &str, &[&str])] = &[
    ("hei", "黑体", &["simhei.ttf", "msyh.ttc", "simsun.ttc"]),
    ("deng", "等线", &["Deng.ttf", "deng.ttf", "simhei.ttf"]),
    ("kai", "楷体", &["simkai.ttf", "simhei.ttf"]),
    ("song", "宋体", &["simsun.ttc", "simhei.ttf"]),
    ("yahei", "雅黑", &["msyh.ttc", "msyhbd.ttc", "simhei.ttf"]),
];

impl TextItem {
    /// 该文字在 `t` 时刻是否生效。
    pub fn active_at(&self, t: f64) -> bool {
        if !self.enabled {
            return false;
        }
        t + 1e-6 >= self.start_s && t <= self.end_s.max(self.start_s) + 1e-6
    }

    /// 时长（秒）。
    pub fn duration(&self) -> f64 {
        (self.end_s - self.start_s).max(0.0)
    }
}

/// 一个调色节点：参数容器，按 [`Clip::nodes`] 的顺序串联渲染。
///
/// 节点只承载「创作」类参数（basic / hsl / curve / grading / detail / effects / local），
/// 几何、LUT 与色彩管理仍由工程级统一负责，避免每个节点重复裁切和色彩解码。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GradeNode {
    pub id: u64,
    /// 显示名，重命名只影响界面。
    pub name: String,
    /// 停用后整趟跳过，便于对比前后效果。
    pub enabled: bool,
    pub grade: GradeParams,
}

impl Default for GradeNode {
    fn default() -> Self {
        Self {
            id: 0,
            name: "节点".to_string(),
            enabled: true,
            grade: GradeParams::default(),
        }
    }
}

impl GradeNode {
    /// 该节点是否会产生一趟渲染：停用或参数恒等时跳过。
    pub fn is_active(&self) -> bool {
        self.enabled && self.grade != GradeParams::default()
    }

    /// 节点渲染参数：清零工程级字段，蒙版时间换算成片段内秒数。
    pub fn params_at(
        &self,
        clip_start: f64,
        time: Option<f64>,
    ) -> Option<(GradeParams, Option<f64>)> {
        if !self.is_active() {
            return None;
        }
        let mut g = self.grade.clone();
        g.geometry = Default::default();
        g.lut = Default::default();
        g.color = Default::default();
        // 跟踪路径按片段内时间解析成当前帧的蒙版形状。
        let local_time = time.map(|t| (t - clip_start).max(0.0));
        g.resolve_mask_tracks(local_time);
        Some((g, local_time))
    }
}

/// 工程。
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub version: u32,
    /// 输出规格（偶数）。导入首个片段时按素材自动设置。
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// 显式轨道表（音频轨在前、视频轨在后）。
    pub tracks: Vec<Track>,
    pub clips: Vec<Clip>,
    /// 文字 / 字幕层（按时间烧进画面）。
    pub texts: Vec<TextItem>,
    /// 片段 id 分配游标。
    pub next_clip_id: u64,
    /// 文字 id 分配游标。
    pub next_text_id: u64,
    /// 轨道 id 分配游标。
    pub next_track_id: u64,
    /// 调色节点 id 分配游标。
    pub next_node_id: u64,
    pub params: GradeParams,
}

impl Default for Project {
    fn default() -> Self {
        let tracks = default_tracks();
        Self {
            version: 4,
            width: 1280,
            height: 720,
            fps: 30.0,
            next_track_id: tracks.len() as u64 + 1,
            next_node_id: 1,
            tracks,
            clips: Vec::new(),
            texts: Vec::new(),
            next_clip_id: 1,
            next_text_id: 1,
            params: GradeParams::default(),
        }
    }
}

impl Project {
    /// 时间轴总时长：所有片段结束时间的最大值。
    pub fn total_duration(&self) -> f64 {
        self.clips
            .iter()
            .map(|c| c.end_s())
            .fold(0.0f64, f64::max)
    }

    /// 时间轴上的有效帧率。
    ///
    /// 每个片段按「源帧率 × 变速倍率」折算：120fps 素材慢放 0.25× 之后，
    /// 时间轴上每帧只前进 1/30 秒，按 30fps 输出就完整保留了运动信息；
    /// 继续按 120fps 导出只是把同一画面重复写 4 遍（体积和时间都翻 4 倍）。
    /// 多个片段取最大值，封顶 120fps；没有可用片段时退回工程帧率。
    pub fn effective_fps(&self) -> f64 {
        let mut best = 0.0f64;
        for c in &self.clips {
            if c.fps <= 0.0 {
                continue;
            }
            let eff = (c.fps * c.speed.clamp(0.05, 8.0)).clamp(1.0, 120.0);
            best = best.max(eff);
        }
        if best > 0.0 {
            best
        } else {
            self.fps.clamp(1.0, 120.0)
        }
    }

    /// 视频轨道数量。
    pub fn video_track_count(&self) -> usize {
        self.tracks.iter().filter(|t| t.kind.is_video()).count()
    }

    /// 音频轨道数量。
    pub fn audio_track_count(&self) -> usize {
        self.tracks.iter().filter(|t| t.kind.is_audio()).count()
    }

    /// 视频轨道数量（兼容旧调用名）。
    pub fn track_count(&self) -> usize {
        self.video_track_count()
    }

    /// 视频行数：实际轨道 + 顶部一条空行（拖新轨用），不超过上限。
    pub fn video_rows(&self) -> usize {
        (self.video_track_count() + 1).min(MAX_VIDEO_TRACKS)
    }

    /// 时间轴总行数：音频轨在下、视频轨在上。
    pub fn timeline_rows(&self) -> usize {
        self.audio_track_count() + self.video_rows()
    }

    /// 片段轨道序号换算成显示行号（从底往上）。
    pub fn row_of(&self, kind: MediaKind, track: usize) -> usize {
        if kind == MediaKind::Audio {
            track
        } else {
            self.audio_track_count() + track
        }
    }

    /// 显示行号换算成（片段类型，同类型轨道序号）；顶部空行返回 None。
    pub fn track_at_row(&self, row: usize) -> Option<(MediaKind, usize)> {
        let audio = self.audio_track_count();
        if row < audio {
            return Some((MediaKind::Audio, row));
        }
        let track = row - audio;
        (track < self.video_track_count()).then_some((MediaKind::Video, track))
    }

    /// 按类型与序号取轨道。
    pub fn track_of(&self, kind: MediaKind, track: usize) -> Option<&Track> {
        self.tracks
            .iter()
            .filter(|t| match kind {
                MediaKind::Audio => t.kind.is_audio(),
                MediaKind::Video => t.kind.is_video(),
            })
            .nth(track)
    }

    /// 按类型与序号取可变轨道（静音/隐藏/锁定开关用）。
    pub fn track_mut(&mut self, kind: MediaKind, track: usize) -> Option<&mut Track> {
        self.tracks
            .iter_mut()
            .filter(|t| match kind {
                MediaKind::Audio => t.kind.is_audio(),
                MediaKind::Video => t.kind.is_video(),
            })
            .nth(track)
    }

    /// 轨道是否锁定（锁定后不能拖动、裁剪或删除片段）。
    pub fn track_locked(&self, kind: MediaKind, track: usize) -> bool {
        self.track_of(kind, track).map(|t| t.locked).unwrap_or(false)
    }

    /// 片段所在轨道是否锁定。
    pub fn clip_locked(&self, index: usize) -> bool {
        self.clips
            .get(index)
            .map(|c| self.track_locked(c.kind, c.track))
            .unwrap_or(false)
    }

    /// 轨道是否隐藏（隐藏的视频轨不参与画面合成）。
    pub fn track_hidden(&self, kind: MediaKind, track: usize) -> bool {
        self.track_of(kind, track)
            .map(|t| t.hidden)
            .unwrap_or(false)
    }

    /// 轨道是否静音（静音的音频轨不参与混音）。
    pub fn track_muted(&self, kind: MediaKind, track: usize) -> bool {
        self.track_of(kind, track).map(|t| t.muted).unwrap_or(false)
    }

    /// 时间 `t` 处所有可见的视频图层，按显示行从下到上排序。
    pub fn active_layers_at(&self, t: f64) -> Vec<ActiveLayer> {
        let mut out = Vec::new();
        for (i, clip) in self.clips.iter().enumerate() {
            if !clip.is_video() || self.track_hidden(MediaKind::Video, clip.track) {
                continue;
            }
            let dur = clip.duration();
            if dur <= 0.0 {
                continue;
            }
            if t + 1e-9 >= clip.start_s && t < clip.start_s + dur {
                out.push(ActiveLayer {
                    clip: i,
                    local: (t - clip.start_s).clamp(0.0, dur),
                    row: self.row_of(MediaKind::Video, clip.track),
                });
            }
        }
        out.sort_by_key(|layer| layer.row);
        out
    }

    /// 时间 `t` 处看得见的视频片段：覆盖它的最上层（行号最大）视频片段。
    ///
    /// 返回（片段下标，片段内相对时间）。
    pub fn top_clip_at(&self, t: f64) -> Option<(usize, f64)> {
        self.active_layers_at(t)
            .last()
            .map(|layer| (layer.clip, layer.local))
    }

    /// 时间 `t` 处覆盖的所有音频片段（含视频片段自带的声音）。
    ///
    /// 返回（片段下标，片段内相对时间）。音频轨片段用于独立混音，
    /// 视频片段的音轨仍由顶层的视频片段负责。
    pub fn audio_clips_at(&self, t: f64) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        for (i, clip) in self.clips.iter().enumerate() {
            if !clip.is_audio()
                || !clip.has_audio
                || clip.muted
                || self.track_muted(MediaKind::Audio, clip.track)
            {
                continue;
            }
            let dur = clip.duration();
            if dur <= 0.0 {
                continue;
            }
            if t + 1e-9 >= clip.start_s && t < clip.start_s + dur {
                out.push((i, (t - clip.start_s).clamp(0.0, dur)));
            }
        }
        out
    }

    /// 片段在时间轴上的起始时间。
    pub fn clip_start(&self, index: usize) -> f64 {
        self.clips.get(index).map(|c| c.start_s).unwrap_or(0.0)
    }

    /// 片段在时间轴上的结束时间。
    pub fn clip_end(&self, index: usize) -> f64 {
        self.clips
            .get(index)
            .map(|c| c.end_s())
            .unwrap_or(0.0)
    }

    /// 铺满时间轴的导出区段：每个区段带上从下到上的全部视频层。
    ///
    /// 边界取所有可见视频片段的起止帧；同一区段内图层集合不变，
    /// 导出可以直接按层合成，而不是只取最上层。
    pub fn layer_segments(&self) -> Vec<LayerSegment> {
        let fps = self.fps.clamp(1.0, 240.0);
        let mut frames: Vec<i64> = Vec::with_capacity(self.clips.len() * 2 + 2);
        frames.push(0);
        for clip in &self.clips {
            if clip.is_video()
                && !self.track_hidden(MediaKind::Video, clip.track)
                && clip.duration() > 0.0
            {
                frames.push(frame_index(clip.start_s, fps));
                frames.push(frame_index(clip.end_s(), fps));
            }
        }
        frames.sort_unstable();
        frames.dedup();

        let mut out = Vec::new();
        for pair in frames.windows(2) {
            let (f0, f1) = (pair[0], pair[1]);
            if f1 <= f0 {
                continue;
            }
            let (start, end) = (f0 as f64 / fps, f1 as f64 / fps);
            let layers = self
                .active_layers_at((start + end) * 0.5)
                .into_iter()
                .map(|l| l.clip)
                .collect();
            out.push(LayerSegment { start, end, layers });
        }
        out
    }

    /// 铺满时间轴的可见区段（含空隙），只保留最上层片段。
    ///
    /// 边界统一吸附到项目帧，避免长时间轴因浮点累加出现半帧空隙。
    pub fn visible_segments(&self) -> Vec<VisibleSegment> {
        let fps = self.fps.clamp(1.0, 240.0);
        let mut frames: Vec<i64> = Vec::with_capacity(self.clips.len() * 2 + 2);
        frames.push(0);
        for clip in &self.clips {
            if clip.duration() > 0.0 {
                frames.push(frame_index(clip.start_s, fps));
                frames.push(frame_index(clip.end_s(), fps));
            }
        }
        frames.sort_unstable();
        frames.dedup();

        let mut out = Vec::new();
        for pair in frames.windows(2) {
            let (f0, f1) = (pair[0], pair[1]);
            if f1 <= f0 {
                continue;
            }
            let (start, end) = (f0 as f64 / fps, f1 as f64 / fps);
            let clip = self.top_clip_at((start + end) / 2.0).map(|(i, _)| i);
            out.push(VisibleSegment { clip, start, end });
        }
        out
    }

    /// 迁移旧工程并归一化轨道表。
    pub fn migrate(&mut self) {
        if self.version < 2 {
            let mut acc = 0.0;
            for clip in &mut self.clips {
                clip.track = 0;
                clip.start_s = acc;
                acc += clip.duration();
            }
            self.version = 2;
        }
        self.ensure_layout();
        self.version = 3;
    }

    /// 归一化轨道表并补齐片段/轨道 id。
    ///
    /// - v2 及更早工程没有 `tracks`，这里按片段实际用到的轨道数生成；
    /// - 轨道顺序统一为「音频在前、视频在后」，与时间轴显示一致；
    /// - 为旧片段分配稳定 id，避免复制/分割后 id 冲突。
    pub fn ensure_layout(&mut self) {
        let needed_audio = self
            .clips
            .iter()
            .filter(|c| c.is_audio())
            .map(|c| c.track + 1)
            .max()
            .unwrap_or(DEFAULT_AUDIO_TRACKS)
            .max(DEFAULT_AUDIO_TRACKS)
            .min(MAX_AUDIO_TRACKS);
        let needed_video = self
            .clips
            .iter()
            .filter(|c| c.is_video())
            .map(|c| c.track + 1)
            .max()
            .unwrap_or(DEFAULT_VIDEO_TRACKS)
            .max(DEFAULT_VIDEO_TRACKS)
            .min(MAX_VIDEO_TRACKS);

        let mut audio: Vec<Track> = self
            .tracks
            .iter()
            .filter(|t| t.kind.is_audio())
            .cloned()
            .collect();
        let mut video: Vec<Track> = self
            .tracks
            .iter()
            .filter(|t| t.kind.is_video())
            .cloned()
            .collect();
        audio.truncate(MAX_AUDIO_TRACKS);
        video.truncate(MAX_VIDEO_TRACKS);
        while audio.len() < needed_audio {
            audio.push(Track {
                kind: TrackKind::Audio,
                ..Default::default()
            });
        }
        while video.len() < needed_video {
            video.push(Track {
                kind: TrackKind::Video,
                ..Default::default()
            });
        }
        // 片段轨道号超限时收回最后一条轨道，避免出现无法显示的片段。
        for clip in &mut self.clips {
            let max = if clip.is_audio() { audio.len() } else { video.len() };
            if max > 0 && clip.track >= max {
                clip.track = max - 1;
            }
        }
        self.tracks = audio;
        self.tracks.extend(video);

        // 轨道 id / 名称。
        let mut next_track = 1;
        let (mut audio_i, mut video_i) = (0usize, 0usize);
        for track in &mut self.tracks {
            if track.id == 0 {
                track.id = next_track;
            }
            next_track = next_track.max(track.id + 1);
            if track.kind.is_audio() {
                audio_i += 1;
                if track.name.trim().is_empty() {
                    track.name = format!("A{audio_i}");
                }
            } else {
                video_i += 1;
                if track.name.trim().is_empty() {
                    track.name = format!("V{video_i}");
                }
            }
        }
        self.next_track_id = self.next_track_id.max(next_track);

        // 片段 id。
        let mut next_clip = self.next_clip_id.max(1);
        for clip in &mut self.clips {
            if clip.id == 0 {
                clip.id = next_clip;
                next_clip += 1;
            }
            next_clip = next_clip.max(clip.id + 1);
        }
        self.next_clip_id = next_clip;
    }

    /// 分配一个新的片段 id，跳过工程里已占用的值。
    pub fn alloc_clip_id(&mut self) -> u64 {
        let mut id = self.next_clip_id.max(1);
        while self.clips.iter().any(|c| c.id == id) {
            id += 1;
        }
        self.next_clip_id = id + 1;
        id
    }

    /// 分配一个未被占用的文字 id。
    pub fn alloc_text_id(&mut self) -> u64 {
        let mut id = self.next_text_id.max(1);
        while self.texts.iter().any(|t| t.id == id) {
            id += 1;
        }
        self.next_text_id = id + 1;
        id
    }

    /// 分配一个未被占用的调色节点 id。
    pub fn alloc_node_id(&mut self) -> u64 {
        let mut id = self.next_node_id.max(1);
        while self
            .clips
            .iter()
            .any(|c| c.nodes.iter().any(|n| n.id == id))
        {
            id += 1;
        }
        self.next_node_id = id + 1;
        id
    }

    /// 把旧版的单级「片段调色」迁移成节点链的第一个节点（幂等）。
    ///
    /// 节点化之后预览与导出只走 `Clip::nodes` 一条路径；旧工程的
    /// `Clip::grade` 与 `Clip::local` 在这里并入首节点，渲染结果不变。
    pub fn migrate_grade_nodes(&mut self) {
        let mut next = self.next_node_id.max(1);
        for clip in &mut self.clips {
            if clip.grade == GradeParams::default() {
                continue;
            }
            let mut grade = std::mem::take(&mut clip.grade);
            grade.geometry = Default::default();
            grade.lut = Default::default();
            grade.color = Default::default();
            if !clip.local.is_empty() {
                // 旧片段蒙版本来就只作用于这一段，并进迁移后的节点。
                grade.local = std::mem::take(&mut clip.local);
            }
            let node = GradeNode {
                id: next,
                name: "片段调色".to_string(),
                enabled: true,
                grade,
            };
            next += 1;
            clip.nodes.insert(0, node);
        }
        self.next_node_id = next;
    }

    /// 字幕层数（至少 1；没有字幕时也算 1 层，方便放置第一条）。
    pub fn text_track_count(&self) -> usize {
        self.texts
            .iter()
            .map(|t| t.track + 1)
            .max()
            .unwrap_or(1)
            .clamp(1, MAX_TEXT_TRACKS)
    }

    /// 新增一条空轨道，返回同类型轨道序号。
    pub fn add_track(&mut self, kind: TrackKind) -> Option<usize> {
        let audio = self.audio_track_count();
        let video = self.video_track_count();
        let id = self.next_track_id.max(1);
        match kind {
            TrackKind::Audio if audio < MAX_AUDIO_TRACKS => {
                self.tracks.insert(
                    audio,
                    Track {
                        id,
                        kind: TrackKind::Audio,
                        name: format!("A{}", audio + 1),
                        ..Default::default()
                    },
                );
                self.next_track_id = id + 1;
                Some(audio)
            }
            TrackKind::Video if video < MAX_VIDEO_TRACKS => {
                self.tracks.push(Track {
                    id,
                    kind: TrackKind::Video,
                    name: format!("V{}", video + 1),
                    ..Default::default()
                });
                self.next_track_id = id + 1;
                Some(video)
            }
            _ => None,
        }
    }

    /// 删除最后一条空的同类轨道；轨道上有片段或已是最后一条时拒绝。
    pub fn remove_last_empty_track(&mut self, kind: TrackKind) -> Result<usize, String> {
        let count = if kind.is_audio() {
            self.audio_track_count()
        } else {
            self.video_track_count()
        };
        if count <= 1 {
            return Err("至少保留一条轨道".to_string());
        }
        let last = count - 1;
        let occupied = self.clips.iter().any(|c| {
            let same_kind = if kind.is_audio() {
                c.is_audio()
            } else {
                c.is_video()
            };
            same_kind && c.track == last
        });
        if occupied {
            return Err("最后一条轨道上还有片段，先移走再删除".to_string());
        }
        let pos = self
            .tracks
            .iter()
            .rposition(|t| {
                if kind.is_audio() {
                    t.kind.is_audio()
                } else {
                    t.kind.is_video()
                }
            })
            .ok_or_else(|| "找不到可删除的轨道".to_string())?;
        self.tracks.remove(pos);
        Ok(last)
    }

    /// 在时间轴时间 `t` 处分割最上层片段（优先视频轨，其次音频轨），
    /// 成功时返回右半段的下标。
    ///
    /// 切点离片段边界不足 `MIN_CLIP_SECONDS` 时拒绝，避免产生碎屑片段。
    pub fn split_at(&mut self, t: f64) -> Result<usize, String> {
        let target = self.top_clip_at(t).or_else(|| {
            let mut best: Option<(usize, f64, usize)> = None;
            for (i, clip) in self.clips.iter().enumerate() {
                if !clip.is_audio() {
                    continue;
                }
                let dur = clip.duration();
                if dur <= 0.0 {
                    continue;
                }
                if t + 1e-9 >= clip.start_s && t < clip.start_s + dur {
                    let local = (t - clip.start_s).clamp(0.0, dur);
                    if best.map_or(true, |(_, _, track)| clip.track >= track) {
                        best = Some((i, local, clip.track));
                    }
                }
            }
            best.map(|(i, local, _)| (i, local))
        });
        let Some((index, local)) = target else {
            return Err("播放头不在任何片段上".to_string());
        };
        if self.clip_locked(index) {
            return Err("轨道已锁定，先解锁再分割".to_string());
        }
        let dur = self.clips[index].duration();
        // 切点吸附到项目帧边界，分割后的右半段从整帧开始。
        let fps = self.fps.clamp(1.0, 240.0);
        let cut_global = snap_to_frame(self.clips[index].start_s + local, fps);
        let local = (cut_global - self.clips[index].start_s).clamp(0.0, dur);
        if local < MIN_CLIP_SECONDS || dur - local < MIN_CLIP_SECONDS {
            return Err("切点太靠近片段边界，播放头挪一点再分割".to_string());
        }
        // 联动组（视频 + 分离出来的各声道音频）一起切，画面与声音不会错位。
        let mut targets: Vec<(usize, f64)> = Vec::new();
        if let Some(g) = self.clips[index].linked_group {
            for (i, c) in self.clips.iter().enumerate() {
                if c.linked_group != Some(g) {
                    continue;
                }
                let d = c.duration();
                if d <= 0.0 {
                    continue;
                }
                let l = (cut_global - c.start_s).clamp(0.0, d);
                if l < MIN_CLIP_SECONDS || d - l < MIN_CLIP_SECONDS {
                    continue;
                }
                targets.push((i, l));
            }
        }
        if !targets.iter().any(|(i, _)| *i == index) {
            targets.push((index, local));
        }
        // 目标片段右半段的 id：插入顺序会改变下标，最后按 id 找回来最稳。
        let target_right_id = self.alloc_clip_id();
        // 右半段自成一组：左段留着原组号，右段（视频 + 各声道音频）共用一个新组号。
        // 若沿用原组号，同一组的时间范围会跨过切点，删除其中一段会把另一段一起删掉。
        let right_group = self
            .clips
            .iter()
            .filter_map(|c| c.linked_group)
            .max()
            .unwrap_or(0)
            + 1;
        let mut plan: Vec<(usize, u64, f64)> = targets
            .iter()
            .map(|(i, l)| {
                let id = if *i == index {
                    target_right_id
                } else {
                    self.alloc_clip_id()
                };
                (*i, id, *l)
            })
            .collect();
        // 从后往前切：前面的下标不会被插入打乱。
        plan.sort_by(|a, b| b.0.cmp(&a.0));
        for (i, id, l) in plan {
            // 项目时间换算成素材时间，快放/慢放片段下刀位置才不会错。
            let cut = self.clips[i].source_time(l);
            let mut right = self.clips[i].clone();
            right.id = id;
            right.in_s = cut;
            right.start_s = cut_global;
            // 原本就是独立片段（没有联动组）的，右半段也保持独立。
            right.linked_group = self.clips[i].linked_group.map(|_| right_group);
            // 片段级蒙版的时间是「片段内秒数」：右半段整体左移切点位置，
            // 落在切点之前的区间直接关掉（否则会跑到右半段的开头重复生效）。
            for adj in &mut right.local {
                let (s, e) = (adj.start, adj.end);
                if e > s {
                    if e <= l {
                        adj.enabled = false;
                        continue;
                    }
                    adj.start = (s - l).max(0.0);
                    adj.end = (e - l).max(adj.start);
                } else if s >= l {
                    adj.start = s - l;
                } else {
                    adj.start = 0.0;
                }
            }
            self.clips[i].out_s = cut;
            self.clips.insert(i + 1, right);
        }
        self.clips
            .iter()
            .position(|c| c.id == target_right_id)
            .ok_or_else(|| "分割失败：找不到右半段".to_string())
    }

    /// 与片段 `index` 联动的所有片段（同一 `linked_group`，含自己）。
    pub fn linked_indices(&self, index: usize) -> Vec<usize> {
        let Some(c) = self.clips.get(index) else {
            return Vec::new();
        };
        match c.linked_group {
            Some(g) => self
                .clips
                .iter()
                .enumerate()
                .filter(|(_, c)| c.linked_group == Some(g))
                .map(|(i, _)| i)
                .collect(),
            None => vec![index],
        }
    }

    /// 修正旧工程里「一段素材分割后左右两半仍共用联动组」的数据。
    ///
    /// 早期版本分割时给右半段沿用了原组号，导致同一组跨过切点，
    /// 删除其中一段会把另一段一起删掉。这里按「组号 + 起止时间」重新聚类，
    /// 一段一个组；本来就是正常组的数据原样不动，返回是否改动过。
    pub fn normalize_linked_groups(&mut self) -> bool {
        use std::collections::HashMap;
        // 每组内出现过几种不同的时间范围。都只有一种就是正常数据。
        let mut spans: HashMap<u64, (u64, u64)> = HashMap::new();
        let mut dirty = false;
        for c in &self.clips {
            let Some(g) = c.linked_group else { continue };
            let key = (
                (c.start_s * 1000.0).round().max(0.0) as u64,
                (c.end_s() * 1000.0).round().max(0.0) as u64,
            );
            match spans.get(&g) {
                Some(prev) if *prev != key => dirty = true,
                Some(_) => {}
                None => {
                    spans.insert(g, key);
                }
            }
        }
        if !dirty {
            return false;
        }
        let mut next = self
            .clips
            .iter()
            .filter_map(|c| c.linked_group)
            .max()
            .unwrap_or(0)
            + 1;
        let mut map: HashMap<(u64, u64, u64), u64> = HashMap::new();
        for c in &mut self.clips {
            let Some(g) = c.linked_group else { continue };
            let key = (
                g,
                (c.start_s * 1000.0).round().max(0.0) as u64,
                (c.end_s() * 1000.0).round().max(0.0) as u64,
            );
            let ng = *map.entry(key).or_insert_with(|| {
                let v = next;
                next += 1;
                v
            });
            c.linked_group = Some(ng);
        }
        true
    }

    /// 找一条在 `[start, end)` 内没有片段占用的音频轨；都占满了就新开一条。
    pub fn free_audio_track(&mut self, start: f64, end: f64) -> usize {
        let count = self.audio_track_count();
        for t in 0..count {
            let busy = self.clips.iter().any(|c| {
                c.is_audio()
                    && c.track == t
                    && c.start_s < end - 1e-6
                    && c.end_s() > start + 1e-6
            });
            if !busy {
                return t;
            }
        }
        self.add_track(TrackKind::Audio);
        self.audio_track_count().saturating_sub(1)
    }
}

/// 秒换算成整帧序号。
pub fn frame_index(seconds: f64, fps: f64) -> i64 {
    if !seconds.is_finite() {
        return 0;
    }
    (seconds * fps.clamp(1.0, 240.0)).round() as i64
}

/// 把秒值吸附到最近的帧边界。
pub fn snap_to_frame(seconds: f64, fps: f64) -> f64 {
    let fps = fps.clamp(1.0, 240.0);
    frame_index(seconds, fps) as f64 / fps
}

/// 片段的最短时长（秒）：分割与裁剪都不允许比它更短。
pub const MIN_CLIP_SECONDS: f64 = 0.05;

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(in_s: f64, out_s: f64) -> Clip {
        Clip {
            id: 1,
            path: "a.mp4".into(),
            linked_group: None,
            in_s,
            out_s,
            src_duration: out_s.max(in_s),
            width: 1920,
            height: 1080,
            fps: 30.0,
            has_audio: true,
            track: 0,
            start_s: 0.0,
            kind: MediaKind::Video,
            speed: 1.0,
            scale: 1.0,
            scale_x: 1.0,
            scale_y: 1.0,
            offset_x: 0.0,
            offset_y: 0.0,
            volume: 1.0,
            muted: false,
            opacity: 1.0,
            fade_in_s: 0.0,
            fade_out_s: 0.0,
            local: Vec::new(),
            channel: None,
            grade: GradeParams::default(),
            nodes: Vec::new(),
        }
    }

    fn placed(track: usize, start_s: f64, in_s: f64, out_s: f64) -> Clip {
        Clip {
            track,
            start_s,
            ..clip(in_s, out_s)
        }
    }

    #[test]
    fn total_and_top_clip() {
        let p = Project {
            clips: vec![placed(0, 0.0, 1.0, 3.0), placed(0, 3.0, 0.0, 5.0)],
            ..Default::default()
        };
        assert!((p.total_duration() - 8.0).abs() < 1e-9);
        assert_eq!(p.top_clip_at(0.0), Some((0, 0.0)));
        assert_eq!(p.top_clip_at(2.5), None);
        assert_eq!(p.top_clip_at(3.5), Some((1, 0.5)));
        assert_eq!(p.top_clip_at(8.0), None);
        assert!((p.clip_start(1) - 3.0).abs() < 1e-9);
        assert!((p.clip_end(1) - 8.0).abs() < 1e-9);
    }

    #[test]
    fn upper_track_wins_and_gaps_are_visible() {
        let p = Project {
            clips: vec![
                placed(0, 0.0, 0.0, 4.0),
                placed(1, 1.0, 2.0, 3.0),
                placed(0, 6.0, 0.0, 2.0),
            ],
            ..Default::default()
        };
        assert_eq!(p.top_clip_at(1.5), Some((1, 0.5)));
        assert_eq!(p.top_clip_at(5.0), None);
        assert!((p.total_duration() - 8.0).abs() < 1e-9);
        assert_eq!(p.track_count(), 2);
        assert_eq!(p.video_rows(), 3);
        assert_eq!(p.timeline_rows(), AUDIO_TRACKS + 3);

        let segs = p.visible_segments();
        assert_eq!(segs.len(), 5);
        assert_eq!(segs[0], VisibleSegment { clip: Some(0), start: 0.0, end: 1.0 });
        assert_eq!(segs[1], VisibleSegment { clip: Some(1), start: 1.0, end: 2.0 });
        assert_eq!(segs[2], VisibleSegment { clip: Some(0), start: 2.0, end: 4.0 });
        assert_eq!(segs[3], VisibleSegment { clip: None, start: 4.0, end: 6.0 });
        assert_eq!(segs[4], VisibleSegment { clip: Some(2), start: 6.0, end: 8.0 });
    }

    #[test]
    fn split_keeps_source_range_and_rejects_edges() {
        let mut p = Project {
            clips: vec![clip(1.0, 5.0)],
            ..Default::default()
        };
        // 全局 2.0s = 片段内 2.0s = 素材 3.0s 处下刀。
        let right = p.split_at(2.0).unwrap();
        assert_eq!(right, 1);
        assert_eq!(p.clips.len(), 2);
        assert!((p.clips[0].in_s - 1.0).abs() < 1e-9);
        assert!((p.clips[0].out_s - 3.0).abs() < 1e-9);
        assert!((p.clips[0].start_s - 0.0).abs() < 1e-9);
        assert!((p.clips[1].in_s - 3.0).abs() < 1e-9);
        assert!((p.clips[1].out_s - 5.0).abs() < 1e-9);
        assert!((p.clips[1].start_s - 2.0).abs() < 1e-9);
        assert_eq!(p.clips[1].track, 0);
        assert!((p.total_duration() - 4.0).abs() < 1e-9);

        let mut p = Project {
            clips: vec![clip(0.0, 2.0)],
            ..Default::default()
        };
        assert!(p.split_at(0.01).is_err());
        assert!(p.split_at(1.99).is_err());
        assert!(p.split_at(9.0).is_err());
        assert_eq!(p.clips.len(), 1);
    }

    #[test]
    fn split_follows_topmost_track() {
        let mut p = Project {
            clips: vec![placed(0, 0.0, 0.0, 4.0), placed(1, 1.0, 0.0, 4.0)],
            ..Default::default()
        };
        let right = p.split_at(2.0).unwrap();
        assert_eq!(right, 2);
        assert_eq!(p.clips[right].track, 1);
        assert!((p.clips[right].start_s - 2.0).abs() < 1e-9);
        // 顶层片段从 1.0s 起，全局 2.0s 相对它是 1.0s，素材 1.0s 处下刀。
        assert!((p.clips[0].out_s - 4.0).abs() < 1e-9);
        assert!((p.clips[1].out_s - 1.0).abs() < 1e-9);
    }

    #[test]
    fn migrate_old_project_to_v1_layout() {
        let mut p: Project = serde_json::from_str(
            "{\"version\":1,\"clips\":[{\"path\":\"a.mp4\",\"in_s\":0.0,\"out_s\":2.0},\
             {\"path\":\"b.mp4\",\"in_s\":1.0,\"out_s\":4.0}]}",
        )
        .unwrap();
        p.migrate();
        assert_eq!(p.version, 3);
        assert!((p.clips[0].start_s - 0.0).abs() < 1e-9);
        assert!((p.clips[1].start_s - 2.0).abs() < 1e-9);
        assert_eq!(p.clips[1].track, 0);
        assert!((p.total_duration() - 5.0).abs() < 1e-9);
        // 再次 migrate 不会重复挪动。
        p.migrate();
        assert!((p.clips[1].start_s - 2.0).abs() < 1e-9);
    }

    #[test]
    fn dynamic_tracks_add_and_remove() {
        let mut p = Project::default();
        assert_eq!(p.audio_track_count(), DEFAULT_AUDIO_TRACKS);
        assert_eq!(p.video_track_count(), DEFAULT_VIDEO_TRACKS);

        let video = p.add_track(TrackKind::Video).unwrap();
        assert_eq!(video, DEFAULT_VIDEO_TRACKS);
        assert_eq!(p.video_track_count(), DEFAULT_VIDEO_TRACKS + 1);
        p.clips.push(placed(video, 0.0, 0.0, 1.0));
        assert!(p.remove_last_empty_track(TrackKind::Video).is_err());

        p.clips.clear();
        assert!(p.remove_last_empty_track(TrackKind::Video).is_ok());
        assert_eq!(p.video_track_count(), DEFAULT_VIDEO_TRACKS);

        let audio = p.add_track(TrackKind::Audio).unwrap();
        assert_eq!(audio, DEFAULT_AUDIO_TRACKS);
        assert_eq!(p.audio_track_count(), DEFAULT_AUDIO_TRACKS + 1);
        assert_eq!(p.row_of(MediaKind::Video, 0), DEFAULT_AUDIO_TRACKS + 1);
    }

    #[test]
    fn active_layers_are_sorted_and_hidden_tracks_are_skipped() {
        let mut p = Project {
            clips: vec![placed(0, 0.0, 0.0, 4.0), placed(1, 1.0, 2.0, 3.0)],
            ..Default::default()
        };
        let layers = p.active_layers_at(1.5);
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[0].clip, 0);
        assert_eq!(layers[1].clip, 1);
        assert_eq!(p.top_clip_at(1.5), Some((1, 0.5)));

        // 隐藏 V2 后只应看到 V1。
        let last_video = p.tracks.iter_mut().rev().find(|t| t.kind.is_video()).unwrap();
        last_video.hidden = true;
        assert_eq!(p.active_layers_at(1.5).len(), 1);
        assert_eq!(p.top_clip_at(1.5), Some((0, 1.5)));
    }

    #[test]
    fn layer_segments_include_lower_tracks() {
        let mut p = Project {
            clips: vec![placed(0, 0.0, 0.0, 2.0), placed(1, 0.5, 0.0, 1.0)],
            ..Default::default()
        };
        let mid = p
            .layer_segments()
            .into_iter()
            .find(|s| s.start <= 0.5 && s.end >= 1.5)
            .unwrap();
        assert_eq!(mid.layers, vec![0, 1]);

        let last_video = p.tracks.iter_mut().rev().find(|t| t.kind.is_video()).unwrap();
        last_video.hidden = true;
        let mid = p
            .layer_segments()
            .into_iter()
            .find(|s| s.start <= 0.5 && s.end >= 1.5)
            .unwrap();
        assert_eq!(mid.layers, vec![0]);
    }

    #[test]
    fn split_snaps_to_project_frames() {
        let mut p = Project {
            fps: 30.0,
            clips: vec![clip(0.0, 4.0)],
            ..Default::default()
        };
        let right = p.split_at(2.017).unwrap();
        // 2.017s 落在第 61 帧（2.0333s），切点吸附到整帧。
        let expect = 61.0 / 30.0;
        assert!((p.clips[right].start_s - expect).abs() < 1e-9);
        assert!((p.clips[0].out_s - expect).abs() < 1e-9);
        assert_eq!(p.clips[0].id, 1);
        assert_ne!(p.clips[right].id, p.clips[0].id);
    }

    #[test]
    fn v2_project_gets_tracks_and_ids() {
        let mut p: Project = serde_json::from_str(
            "{\"version\":2,\"fps\":30,\"clips\":[{\"path\":\"a.mp4\",\"in_s\":0.0,\
             \"out_s\":2.0,\"track\":0,\"start_s\":0.0,\"kind\":\"Video\"}]}",
        )
        .unwrap();
        // 旧工程没有 tracks 字段，serde 会用默认轨道表兜底。
        assert_eq!(p.version, 2);
        p.migrate();
        assert_eq!(p.version, 3);
        assert_eq!(p.audio_track_count(), DEFAULT_AUDIO_TRACKS);
        assert_eq!(p.video_track_count(), DEFAULT_VIDEO_TRACKS);
        assert_ne!(p.clips[0].id, 0);
        assert!(!p.tracks.is_empty());
    }

    #[test]
    fn sequential_placement_has_no_frame_drift() {
        // 3600 个 0.5s 片段 = 30 分钟；每次落点都吸附到帧，累计误差应为 0 帧。
        let fps = 30.0;
        let mut acc = 0.0;
        for _ in 0..3600 {
            acc = snap_to_frame(acc, fps) + 0.5;
        }
        assert_eq!(frame_index(acc, fps), 54_000);
    }

    #[test]
    fn fade_gain_envelope_and_opacity() {
        let mut c = clip(0.0, 4.0);
        c.fade_in_s = 1.0;
        c.fade_out_s = 2.0;
        assert!((c.fade_gain(0.0) - 0.0).abs() < 1e-6);
        assert!((c.fade_gain(0.5) - 0.5).abs() < 1e-6);
        assert!((c.fade_gain(1.0) - 1.0).abs() < 1e-6);
        assert!((c.fade_gain(2.5) - 0.75).abs() < 1e-6);
        assert!((c.fade_gain(4.0) - 0.0).abs() < 1e-6);

        c.opacity = 0.5;
        assert!((c.opacity_at(1.0) - 0.5).abs() < 1e-6);
        assert!((c.opacity_at(0.0) - 0.0).abs() < 1e-6);

        // 变速后淡入淡出仍按时间轴时长计算。
        let mut fast = clip(0.0, 4.0);
        fast.speed = 2.0;
        fast.fade_in_s = 1.0;
        assert!((fast.duration() - 2.0).abs() < 1e-9);
        assert!((fast.fade_gain(0.5) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn locked_track_rejects_split_and_reports_lock() {
        let mut p = Project {
            clips: vec![clip(0.0, 4.0)],
            ..Default::default()
        };
        let audio = p.audio_track_count();
        assert!(!p.clip_locked(0));
        p.tracks[audio].locked = true;
        assert!(p.clip_locked(0));
        assert!(p.split_at(2.0).is_err());

        p.tracks[audio].hidden = true;
        p.tracks[audio].muted = true;
        assert!(p.track_hidden(MediaKind::Video, 0));
        assert!(p.track_muted(MediaKind::Video, 0));
        let track = p.track_mut(MediaKind::Video, 0).unwrap();
        track.locked = false;
        assert!(!p.clip_locked(0));
    }

    #[test]
    fn serde_roundtrip_and_forward_compat() {
        let p = Project {
            clips: vec![placed(2, 1.5, 0.0, 2.0)],
            ..Default::default()
        };
        let s = serde_json::to_string(&p).unwrap();
        let back: Project = serde_json::from_str(&s).unwrap();
        assert_eq!(back.clips.len(), 1);
        assert_eq!(back.clips[0].track, 2);
        assert!((back.clips[0].start_s - 1.5).abs() < 1e-9);
        assert_eq!(back.version, 4);
        assert_eq!(back.tracks.len(), p.tracks.len());

        // 缺字段的旧工程也要能读：全部走默认值。
        let old: Project = serde_json::from_str("{\"clips\":[]}").unwrap();
        assert_eq!(old.fps, 30.0);
        assert_eq!(old.clips.len(), 0);
    }

    /// 新增的 X/Y 缩放与片段级调色：旧工程读到默认值，恒等调色不额外跑一遍。
    #[test]
    fn scale_xy_and_clip_grade_defaults() {
        let old: Clip = serde_json::from_str("{}").unwrap();
        assert_eq!(old.scale_xy(), (1.0, 1.0));
        assert!(old.clip_grade_at(Some(3.0)).is_none());

        let mut c = Clip::default();
        c.scale = 2.0;
        c.scale_x = 1.5;
        c.scale_y = 0.5;
        assert_eq!(c.scale_xy(), (3.0, 1.0));

        c.grade.basic.exposure = 0.5;
        let (g, t) = c.clip_grade_at(Some(3.0)).expect("非恒等调色要生效");
        assert_eq!(g.basic.exposure, 0.5);
        assert_eq!(t, Some(3.0));
        assert!(
            g.geometry.is_identity() && g.lut.is_identity(),
            "几何与 LUT 归工程级，片段级必须清零"
        );
    }

    /// 旧工程的单级片段调色要迁移成第一个节点，且迁移是幂等的。
    #[test]
    fn migrate_grade_turns_legacy_grade_into_node() {
        let mut clip = placed(0, 0.0, 0.0, 2.0);
        clip.grade.basic.exposure = 1.0;
        clip.grade.geometry.aspect.preset = 1;
        clip.local.push(ycolor_color::LocalAdjustment::default());
        let mut p = Project {
            clips: vec![clip],
            ..Default::default()
        };

        p.migrate_grade_nodes();

        let c = &p.clips[0];
        assert_eq!(c.grade, GradeParams::default(), "旧字段迁移后要清空");
        assert!(c.local.is_empty(), "旧蒙版并进节点");
        assert_eq!(c.nodes.len(), 1);
        let n = &c.nodes[0];
        assert!(n.enabled);
        assert_eq!(n.grade.basic.exposure, 1.0);
        assert!(n.grade.geometry.is_identity(), "几何归工程级");
        assert_eq!(n.grade.local.len(), 1);

        // 再跑一次不应重复添加，也不应继续消耗 id。
        let next = p.next_node_id;
        p.migrate_grade_nodes();
        assert_eq!(p.clips[0].nodes.len(), 1);
        assert_eq!(p.next_node_id, next);
    }

    /// 节点链按数组顺序生效：停用或恒等的节点会被跳过。
    #[test]
    fn grade_passes_follow_node_order() {
        let mut clip = placed(0, 0.0, 0.0, 4.0);
        let mut first = GradeNode::default();
        first.id = 1;
        first.grade.basic.exposure = 0.1;
        let mut disabled = GradeNode::default();
        disabled.id = 2;
        disabled.enabled = false;
        disabled.grade.basic.exposure = 0.2;
        let mut third = GradeNode::default();
        third.id = 3;
        third.grade.basic.exposure = 0.3;
        clip.nodes = vec![first, disabled, third];

        let passes = clip.grade_passes(None);
        assert_eq!(passes.len(), 2, "停用节点不产生渲染");
        assert_eq!(passes[0].0.basic.exposure, 0.1);
        assert_eq!(passes[1].0.basic.exposure, 0.3);
        assert!(clip.has_grade_passes());

        // 空 JSON 读出来的片段没有任何节点，行为与旧版一致。
        let old: Clip = serde_json::from_str("{}").unwrap();
        assert!(old.nodes.is_empty());
        assert!(!old.has_grade_passes());
    }

    /// 节点蒙版的跟踪路径要按片段内时间解析成当前帧的蒙版形状。
    #[test]
    fn node_mask_track_shifts_at_time() {
        let mut clip = placed(0, 0.0, 0.0, 4.0);
        let mut node = GradeNode::default();
        node.id = 1;
        node.grade.local.push(ycolor_color::LocalAdjustment {
            mask: ycolor_color::mask::Mask::Radial {
                cx: 0.5,
                cy: 0.5,
                rx: 0.2,
                ry: 0.2,
                angle_deg: 0.0,
                feather: 0.5,
                invert: false,
            },
            track: Some(ycolor_color::params::MaskTrack {
                points: vec![
                    ycolor_color::params::TrackPoint {
                        t: 0.0,
                        dx: 0.0,
                        dy: 0.0,
                    },
                    ycolor_color::params::TrackPoint {
                        t: 2.0,
                        dx: 0.2,
                        dy: 0.0,
                    },
                ],
            }),
            ..Default::default()
        });
        clip.nodes.push(node);

        let passes = clip.grade_passes(Some(1.0));
        assert_eq!(passes.len(), 1);
        match &passes[0].0.local[0].mask {
            ycolor_color::mask::Mask::Radial { cx, .. } => {
                assert!((cx - 0.6).abs() < 1e-6, "1 秒处应插值到 0.6，实际 {cx}");
            }
            _ => panic!("蒙版类型应保持不变"),
        }
    }

    /// 导出帧率要按「源帧率 × 变速倍率」折算，慢放素材不能按源帧率重复导出。
    #[test]
    fn effective_fps_accounts_for_speed() {
        let mut p = Project::default();
        p.fps = 119.88;
        let mut slow = Clip::default();
        slow.fps = 119.88;
        slow.speed = 0.25;
        p.clips.push(slow);
        let fps = p.effective_fps();
        assert!((fps - 29.97).abs() < 0.1, "慢放 120fps 应为 30fps，实际 {fps}");

        // 多片段取最大值：正常速度的 60fps 片段不能被慢放片段拉低。
        let mut normal = Clip::default();
        normal.fps = 60.0;
        p.clips.push(normal);
        assert!((p.effective_fps() - 60.0).abs() < 1e-6);
    }

    /// 分割后左右两段必须各自成组：否则同组跨过切点，删除一段会连带删掉另一段。
    #[test]
    fn split_separates_linked_groups() {
        let mut video = placed(0, 0.0, 0.0, 4.0);
        video.linked_group = Some(1);
        let mut audio = placed(0, 0.0, 0.0, 4.0);
        audio.kind = MediaKind::Audio;
        audio.linked_group = Some(1);
        audio.channel = Some(0);
        let mut p = Project {
            clips: vec![video, audio],
            ..Default::default()
        };

        p.split_at(2.0).expect("应当能分割");

        assert_eq!(p.clips.len(), 4, "视频与音频各切一刀");
        // 左段（起点 0）仍是第 1 组，右段（起点 2）必须换到新组。
        for c in &p.clips {
            if c.start_s < 1.0 {
                assert_eq!(c.linked_group, Some(1), "左段应保留原组");
            } else {
                assert!(c.linked_group.is_some(), "右段仍要联动");
                assert_ne!(c.linked_group, Some(1), "右段不能留在原来的组里");
            }
        }

        // 左段视频的联动范围只应包含左视频 + 左音频，不能跨到右段。
        let left_video = p
            .clips
            .iter()
            .position(|c| c.is_video() && c.start_s < 1.0)
            .unwrap();
        let left_audio = p
            .clips
            .iter()
            .position(|c| c.is_audio() && c.start_s < 1.0)
            .unwrap();
        let linked = p.linked_indices(left_video);
        assert_eq!(linked.len(), 2, "左段只有视频和音频两条，实际 {linked:?}");
        assert!(linked.contains(&left_video) && linked.contains(&left_audio));
    }

    /// 旧工程里分割出的两段共用组号：打开时要按时间拆开，正常数据保持不动。
    #[test]
    fn normalize_splits_stale_linked_groups() {        let mut left_v = placed(0, 0.0, 0.0, 2.0);
        left_v.linked_group = Some(1);
        let mut left_a = placed(0, 0.0, 0.0, 2.0);
        left_a.kind = MediaKind::Audio;
        left_a.linked_group = Some(1);
        let mut right_v = placed(0, 2.0, 2.0, 4.0);
        right_v.linked_group = Some(1);
        let mut right_a = placed(0, 2.0, 2.0, 4.0);
        right_a.kind = MediaKind::Audio;
        right_a.linked_group = Some(1);
        let mut p = Project {
            clips: vec![left_v, left_a, right_v, right_a],
            ..Default::default()
        };

        assert!(p.normalize_linked_groups(), "跨切点的旧组应当被拆开");
        let g: Vec<Option<u64>> = p.clips.iter().map(|c| c.linked_group).collect();
        assert_eq!(g[0], g[1], "左段视频与音频仍同组");
        assert_eq!(g[2], g[3], "右段视频与音频仍同组");
        assert_ne!(g[0], g[2], "左右两段必须分开");

        // 已经是规范数据时不再改动。
        assert!(!p.normalize_linked_groups());
    }

    /// 字幕层数与旧工程字段缺省：老工程没有 track/font/底色字段，要落回默认值。
    #[test]
    fn text_tracks_and_old_fields_default() {
        let mut p = Project::default();
        assert_eq!(p.text_track_count(), 1, "没有字幕时也算一层");
        let id = p.alloc_text_id();
        p.texts.push(TextItem {
            id,
            track: 2,
            ..Default::default()
        });
        assert_eq!(p.text_track_count(), 3);

        let old: TextItem = serde_json::from_str("{\"id\":7,\"text\":\"a\"}").unwrap();
        assert_eq!(old.track, 0);
        assert_eq!(old.font, "");
        assert_eq!(old.background_color, [0, 0, 0, 255]);
        assert!(old.bg_pad_x > 0.0 && old.bg_pad_y > 0.0);
    }
}
