//! `.cube` LUT 的解析与套用。
//!
//! 支持 1D 与 3D LUT（都是 Adobe Cube 文本格式），在 sRGB 编码空间做查找，
//! 再按强度与原始画面混合。混合也在编码空间做，强度 0 时严格等于原图。

use std::sync::atomic::{AtomicU64, Ordering};

use crate::color::{linear_to_srgb, srgb_to_linear};
use crate::image::Image;

/// 每次解析出新的 LUT 就取一个新编号，供 GPU 预览判断表数据是否换过，
/// 避免播放时每帧把整张 LUT 重新传到显存。
static LUT_REVISION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutKind {
    OneDim,
    ThreeDim,
}

/// 解析后的 LUT 表。
#[derive(Clone, Debug)]
pub struct Lut {
    pub kind: LutKind,
    /// 1D 为表长，3D 为每个轴的格点数。
    pub size: usize,
    /// 输入域（.cube 的 DOMAIN_MIN/MAX），通常就是 0–1。
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// 颜色表：3D 时按「红最快」顺序，1D 时为 ramp 上各点的输出 RGB。
    pub table: Vec<[f32; 3]>,
    /// 本次解析的编号，见 [`LUT_REVISION`]。
    pub revision: u64,
}

impl Lut {
    pub fn label(&self) -> String {
        match self.kind {
            LutKind::OneDim => format!("1D · {} 点", self.size),
            LutKind::ThreeDim => format!("3D · {}³", self.size),
        }
    }

    /// 解析 .cube 文本。
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut kind = None;
        let mut size = 0usize;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut table: Vec<[f32; 3]> = Vec::new();

        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let upper = line.to_ascii_uppercase();
            if upper.starts_with("TITLE") {
                continue;
            }
            if let Some(rest) = upper.strip_prefix("LUT_3D_SIZE") {
                kind = Some(LutKind::ThreeDim);
                size = rest
                    .trim()
                    .parse()
                    .map_err(|_| "LUT_3D_SIZE 数值无效".to_string())?;
                continue;
            }
            if let Some(rest) = upper.strip_prefix("LUT_1D_SIZE") {
                kind = Some(LutKind::OneDim);
                size = rest
                    .trim()
                    .parse()
                    .map_err(|_| "LUT_1D_SIZE 数值无效".to_string())?;
                continue;
            }
            if upper.starts_with("DOMAIN_MIN") || upper.starts_with("DOMAIN_MAX") {
                let vals: Vec<f32> = upper
                    .split_whitespace()
                    .skip(1)
                    .filter_map(|t| t.parse().ok())
                    .collect();
                if vals.len() == 3 {
                    if upper.starts_with("DOMAIN_MIN") {
                        domain_min = [vals[0], vals[1], vals[2]];
                    } else {
                        domain_max = [vals[0], vals[1], vals[2]];
                    }
                }
                continue;
            }
            // 其它行视为数据行（3 个浮点数）。
            let vals: Vec<f32> = line
                .split_whitespace()
                .filter_map(|t| t.parse().ok())
                .collect();
            if vals.len() >= 3 {
                table.push([vals[0], vals[1], vals[2]]);
            }
        }

        let kind = kind.ok_or_else(|| "文件里没有 LUT_3D_SIZE / LUT_1D_SIZE".to_string())?;
        if !(2..=129).contains(&size) {
            return Err(format!("LUT 尺寸不合法：{size}"));
        }
        let need = match kind {
            LutKind::ThreeDim => size * size * size,
            LutKind::OneDim => size,
        };
        if table.len() < need {
            return Err(format!(
                "LUT 数据不完整：需要 {need} 行，实际 {} 行",
                table.len()
            ));
        }
        table.truncate(need);

        for a in 0..3 {
            if domain_max[a] - domain_min[a] < 1e-6 {
                domain_min[a] = 0.0;
                domain_max[a] = 1.0;
            }
        }

        Ok(Self {
            kind,
            size,
            domain_min,
            domain_max,
            table,
            revision: LUT_REVISION.fetch_add(1, Ordering::Relaxed),
        })
    }

    /// 归一化输入（应用 DOMAIN）。
    fn norm(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let t = (rgb[c] - self.domain_min[c]) / (self.domain_max[c] - self.domain_min[c]);
            out[c] = t.clamp(0.0, 1.0);
        }
        out
    }

    /// 查表；输入输出都在 0–1 编码空间。
    pub fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        let t = self.norm(rgb);
        match self.kind {
            LutKind::OneDim => self.sample_1d(t),
            LutKind::ThreeDim => self.sample_3d(t),
        }
    }

    fn sample_1d(&self, t: [f32; 3]) -> [f32; 3] {
        let n = self.size - 1;
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let f = t[c] * n as f32;
            let i = f.floor() as usize;
            let i = i.min(n.saturating_sub(1));
            let frac = f - i as f32;
            let a = self.table[i][c];
            let b = self.table[(i + 1).min(n)][c];
            out[c] = a + (b - a) * frac;
        }
        out
    }

    fn sample_3d(&self, t: [f32; 3]) -> [f32; 3] {
        let n = self.size;
        let nm1 = (n - 1) as f32;
        let mut base = [0usize; 3];
        let mut frac = [0.0f32; 3];
        for c in 0..3 {
            let f = t[c] * nm1;
            let i = (f.floor() as usize).min(n - 1);
            base[c] = i;
            frac[c] = f - i as f32;
        }
        let at = |r: usize, g: usize, b: usize| -> [f32; 3] {
            let r = r.min(n - 1);
            let g = g.min(n - 1);
            let b = b.min(n - 1);
            self.table[r + g * n + b * n * n]
        };
        let (r0, g0, b0) = (base[0], base[1], base[2]);
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let c000 = at(r0, g0, b0)[c];
            let c100 = at(r0 + 1, g0, b0)[c];
            let c010 = at(r0, g0 + 1, b0)[c];
            let c110 = at(r0 + 1, g0 + 1, b0)[c];
            let c001 = at(r0, g0, b0 + 1)[c];
            let c101 = at(r0 + 1, g0, b0 + 1)[c];
            let c011 = at(r0, g0 + 1, b0 + 1)[c];
            let c111 = at(r0 + 1, g0 + 1, b0 + 1)[c];

            let c00 = c000 + (c100 - c000) * frac[0];
            let c10 = c010 + (c110 - c010) * frac[0];
            let c01 = c001 + (c101 - c001) * frac[0];
            let c11 = c011 + (c111 - c011) * frac[0];
            let c0 = c00 + (c10 - c00) * frac[1];
            let c1 = c01 + (c11 - c01) * frac[1];
            out[c] = c0 + (c1 - c0) * frac[2];
        }
        out
    }
}

/// 把 LUT 套到图像上；`strength` 为 0–100。
///
/// 按行并行：4K 一帧 33³ 查表串行要 0.5s，是导出里最贵的一步。
pub fn apply(img: &mut Image, lut: &Lut, strength: f32) {
    let k = (strength / 100.0).clamp(0.0, 1.0);
    if k <= 0.0 {
        return;
    }
    let w = img.width.max(1);
    crate::pipeline::par_rows(&mut img.data, w, |_, row| {
        for px in row.iter_mut() {
            let enc = [
                linear_to_srgb(px[0]),
                linear_to_srgb(px[1]),
                linear_to_srgb(px[2]),
            ];
            let lut_rgb = lut.sample(enc);
            let mut mixed = [0.0f32; 3];
            for c in 0..3 {
                mixed[c] = enc[c] + (lut_rgb[c] - enc[c]) * k;
            }
            *px = [
                srgb_to_linear(mixed[0]),
                srgb_to_linear(mixed[1]),
                srgb_to_linear(mixed[2]),
            ];
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 构造一个恒等 3D LUT（r 最快）。
    fn identity_cube() -> String {
        let mut s = String::from("TITLE \"identity\"\nLUT_3D_SIZE 2\n");
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    s.push_str(&format!("{r} {g} {b}\n"));
                }
            }
        }
        s
    }

    #[test]
    fn parse_identity_and_sample() {
        let lut = Lut::parse(&identity_cube()).expect("解析失败");
        assert_eq!(lut.kind, LutKind::ThreeDim);
        assert_eq!(lut.size, 2);
        let out = lut.sample([0.25, 0.5, 0.75]);
        assert!((out[0] - 0.25).abs() < 1e-4);
        assert!((out[1] - 0.5).abs() < 1e-4);
        assert!((out[2] - 0.75).abs() < 1e-4);
    }

    #[test]
    fn one_dim_lifts_red() {
        let text = "LUT_1D_SIZE 2\n0 0 0\n1 1 1\n0.5 0 0\n";
        // 2 点表只需要 2 行，多余的会被截断；这里验证解析与差分。
        let lut = Lut::parse("LUT_1D_SIZE 2\n0 0 0\n1 0.8 0.8\n").expect("解析失败");
        assert_eq!(lut.kind, LutKind::OneDim);
        let out = lut.sample([0.5, 0.5, 0.5]);
        assert!((out[1] - 0.4).abs() < 1e-4);
        assert!(Lut::parse(text).is_ok());
    }

    #[test]
    fn apply_strength_zero_is_identity() {
        let mut img = Image::filled(2, 2, [0.2, 0.4, 0.6]);
        let lut = Lut::parse("LUT_1D_SIZE 2\n1 0 0\n1 0 0\n").unwrap();
        apply(&mut img, &lut, 0.0);
        assert_eq!(img.data[0], [0.2, 0.4, 0.6]);
        apply(&mut img, &lut, 100.0);
        assert!(img.data[0][0] > 0.9);
    }
}
