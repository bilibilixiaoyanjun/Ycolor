//! 视频工程模型：多轨时间轴，片段按绝对起点摆放，同轨不重叠。
//!
//! 工程文件是双端互通的载体（Windows / Android 共用同一份 JSON），
//! 因此只保存相对稳定的字段：素材路径、入点/出点、轨道与起点、输出规格与调色参数。

use chroma_color::GradeParams;
use serde::{Deserialize, Serialize};

/// 时间轴最多支持 4 条视频轨（V1 在最下方）。
pub const MAX_TRACKS: usize = 4;

/// 时间轴上的一个片段。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Clip {
    /// 素材路径。Android 端可存 content:// 或应用内的相对路径。
    pub path: String,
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
    /// 轨道号（0 = V1 最下方）。
    pub track: usize,
    /// 在时间轴上的绝对起点（秒）。
    pub start_s: f64,
}

impl Clip {
    pub fn duration(&self) -> f64 {
        (self.out_s - self.in_s).max(0.0)
    }

    /// 片段在时间轴上的结束时间（秒）。
    pub fn end_s(&self) -> f64 {
        self.start_s + self.duration()
    }

    /// 素材文件名（不含目录），用于时间轴显示。
    pub fn display_name(&self) -> String {
        std::path::Path::new(&self.path)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| self.path.clone())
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

/// 工程。
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub version: u32,
    /// 输出规格（偶数）。导入首个片段时按素材自动设置。
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub clips: Vec<Clip>,
    pub params: GradeParams,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            version: 2,
            width: 1280,
            height: 720,
            fps: 30.0,
            clips: Vec::new(),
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

    /// 已在使用的轨道数（至少 1）。
    pub fn track_count(&self) -> usize {
        self.clips
            .iter()
            .map(|c| c.track + 1)
            .max()
            .unwrap_or(1)
            .clamp(1, MAX_TRACKS)
    }

    /// 时间轴 UI 需要显示的行数：至少 2 行，并在最上层轨道之上留一行空轨，
    /// 方便把片段向上拖到新轨道（最多 4 行）。
    pub fn timeline_rows(&self) -> usize {
        (self.track_count() + 1).clamp(2, MAX_TRACKS)
    }

    /// 时间 `t` 处看得见的片段：覆盖它的最上层（track 最大）片段。
    ///
    /// 返回（片段下标，片段内相对时间）。
    pub fn top_clip_at(&self, t: f64) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64, usize)> = None;
        for (i, clip) in self.clips.iter().enumerate() {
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

    /// 铺满时间轴的可见区段（含空隙），导出按这些区段逐段编码。
    pub fn visible_segments(&self) -> Vec<VisibleSegment> {
        let mut bounds: Vec<f64> = Vec::with_capacity(self.clips.len() * 2 + 2);
        bounds.push(0.0);
        for clip in &self.clips {
            if clip.duration() > 0.0 {
                bounds.push(clip.start_s.max(0.0));
                bounds.push(clip.end_s());
            }
        }
        bounds.retain(|t| t.is_finite());
        bounds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        bounds.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

        let mut out = Vec::new();
        for pair in bounds.windows(2) {
            let (start, end) = (pair[0], pair[1]);
            if end - start <= 1e-6 {
                continue;
            }
            let clip = self.top_clip_at((start + end) / 2.0).map(|(i, _)| i);
            out.push(VisibleSegment { clip, start, end });
        }
        out
    }

    /// 把 V1 旧工程（单轨顺序拼接）迁移成绝对起点：按原顺序首尾相接、全部落在 V1。
    pub fn migrate(&mut self) {
        if self.version >= 2 {
            return;
        }
        let mut acc = 0.0;
        for clip in &mut self.clips {
            clip.track = 0;
            clip.start_s = acc;
            acc += clip.duration();
        }
        self.version = 2;
    }

    /// 在时间轴时间 `t` 处分割最上层片段，成功时返回右半段的下标。
    ///
    /// 切点离片段边界不足 `MIN_CLIP_SECONDS` 时拒绝，避免产生碎屑片段。
    pub fn split_at(&mut self, t: f64) -> Result<usize, String> {
        let Some((index, local)) = self.top_clip_at(t) else {
            return Err("播放头不在任何片段上".to_string());
        };
        let dur = self.clips[index].duration();
        if local < MIN_CLIP_SECONDS || dur - local < MIN_CLIP_SECONDS {
            return Err("切点太靠近片段边界，播放头挪一点再分割".to_string());
        }
        let cut = self.clips[index].in_s + local;
        let mut right = self.clips[index].clone();
        right.in_s = cut;
        right.start_s = self.clips[index].start_s + local;
        self.clips[index].out_s = cut;
        self.clips.insert(index + 1, right);
        Ok(index + 1)
    }
}

/// 片段的最短时长（秒）：分割与裁剪都不允许比它更短。
pub const MIN_CLIP_SECONDS: f64 = 0.05;

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(in_s: f64, out_s: f64) -> Clip {
        Clip {
            path: "a.mp4".into(),
            in_s,
            out_s,
            src_duration: out_s.max(in_s),
            width: 1920,
            height: 1080,
            fps: 30.0,
            has_audio: true,
            track: 0,
            start_s: 0.0,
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
        assert_eq!(p.timeline_rows(), 3);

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
        assert_eq!(p.version, 2);
        assert!((p.clips[0].start_s - 0.0).abs() < 1e-9);
        assert!((p.clips[1].start_s - 2.0).abs() < 1e-9);
        assert_eq!(p.clips[1].track, 0);
        assert!((p.total_duration() - 5.0).abs() < 1e-9);
        // 再次 migrate 不会重复挪动。
        p.migrate();
        assert!((p.clips[1].start_s - 2.0).abs() < 1e-9);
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

        // 缺字段的旧工程也要能读：全部走默认值。
        let old: Project = serde_json::from_str("{\"clips\":[]}").unwrap();
        assert_eq!(old.fps, 30.0);
        assert_eq!(old.clips.len(), 0);
    }
}
