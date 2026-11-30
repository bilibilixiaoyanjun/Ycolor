//! 色调曲线：参数曲线 + 点曲线。
//!
//! 两种曲线都在「编码后的显示值」上工作（与 Lr 的曲线面板一致），
//! 而不是线性光，否则中间调的斜率会与 Lr 对不上。

use crate::mask::smoothstep;
use crate::params::CurveParams;

/// 单调三次 Hermite 插值（Fritsch–Carlson），保证曲线不越界翻转。
pub struct PointCurve {
    xs: Vec<f32>,
    ys: Vec<f32>,
    ms: Vec<f32>,
    identity: bool,
}

impl PointCurve {
    pub fn identity() -> Self {
        Self {
            xs: vec![],
            ys: vec![],
            ms: vec![],
            identity: true,
        }
    }

    pub fn new(points: &[[f32; 2]]) -> Self {
        if points.is_empty() {
            return Self::identity();
        }
        let mut pts: Vec<[f32; 2]> = points
            .iter()
            .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)])
            .collect();
        pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        // 不额外插入 (0,0)/(1,1) 端点：Lr 的单通道曲线经常从非零点起步
        // （例如 Blue 的 (6,0)-(255,238)），硬插锚点会造出一段零斜率，
        // 把整条曲线压塌成偏黄。范围外的取值由 eval 的首尾钳制处理。
        // 去重（同一 x 只保留后一个）。
        let mut uniq: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
        for p in pts {
            if let Some(last) = uniq.last_mut() {
                if (last[0] - p[0]).abs() < 1e-6 {
                    *last = p;
                    continue;
                }
            }
            uniq.push(p);
        }
        let n = uniq.len();
        if n < 2 {
            return Self::identity();
        }
        let is_identity = uniq
            .iter()
            .all(|p| (p[0] - p[1]).abs() < 1e-6);
        if is_identity {
            return Self::identity();
        }

        let xs: Vec<f32> = uniq.iter().map(|p| p[0]).collect();
        let ys: Vec<f32> = uniq.iter().map(|p| p[1]).collect();
        let mut delta = vec![0.0f32; n - 1];
        for i in 0..n - 1 {
            delta[i] = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]).max(1e-6);
        }
        let mut ms = vec![0.0f32; n];
        ms[0] = delta[0];
        ms[n - 1] = delta[n - 2];
        for i in 1..n - 1 {
            if delta[i - 1] * delta[i] <= 0.0 {
                ms[i] = 0.0;
            } else {
                ms[i] = (delta[i - 1] + delta[i]) * 0.5;
            }
        }
        // 限制斜率以满足单调性。
        for i in 0..n - 1 {
            if delta[i].abs() < 1e-9 {
                ms[i] = 0.0;
                ms[i + 1] = 0.0;
                continue;
            }
            let a = ms[i] / delta[i];
            let b = ms[i + 1] / delta[i];
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                ms[i] = t * a * delta[i];
                ms[i + 1] = t * b * delta[i];
            }
        }
        Self {
            xs,
            ys,
            ms,
            identity: false,
        }
    }

    pub fn is_identity(&self) -> bool {
        self.identity
    }

    pub fn eval(&self, x: f32) -> f32 {
        if self.identity {
            return x;
        }
        let x = x.clamp(0.0, 1.0);
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }
        // 二分定位区间。
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.xs[mid] <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let h = self.xs[hi] - self.xs[lo];
        let t = (x - self.xs[lo]) / h.max(1e-9);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let y = h00 * self.ys[lo]
            + h10 * h * self.ms[lo]
            + h01 * self.ys[hi]
            + h11 * h * self.ms[hi];
        y.clamp(0.0, 1.0)
    }
}

/// 参数曲线：四段区域增益。
pub struct ParametricCurve {
    shadow_split: f32,
    mid_split: f32,
    high_split: f32,
    amounts: [f32; 4],
    identity: bool,
}

impl ParametricCurve {
    pub fn new(p: &CurveParams) -> Self {
        let a = [
            p.highlight / 100.0,
            p.light / 100.0,
            p.dark / 100.0,
            p.shadow / 100.0,
        ];
        Self {
            shadow_split: (p.shadow_split / 100.0).clamp(0.01, 0.98),
            mid_split: (p.mid_split / 100.0).clamp(0.02, 0.99),
            high_split: (p.highlight_split / 100.0).clamp(0.03, 0.995),
            amounts: a,
            identity: !p.has_parametric(),
        }
    }

    fn weights(&self, x: f32) -> [f32; 4] {
        // 三个分界点把 [0,1] 切成四段，用重叠三角权重做平滑过渡。
        let k1 = self.shadow_split;
        let k2 = self.mid_split.max(k1 + 0.01);
        let k3 = self.high_split.max(k2 + 0.01);
        // 区间 0: [0,k1]  1: [k1,k2]  2: [k2,k3]  3: [k3,1]
        let w0 = 1.0 - smoothstep(0.0, k1.max(1e-3), x);
        let w1 = smoothstep(0.0, k1.max(1e-3), x) * (1.0 - smoothstep(k1, k2, x));
        let w2 = smoothstep(k1, k2, x) * (1.0 - smoothstep(k2, k3, x));
        let w3 = smoothstep(k2, k3, x);
        [w0, w1, w2, w3]
    }

    pub fn eval(&self, x: f32) -> f32 {
        if self.identity {
            return x;
        }
        let x = x.clamp(0.0, 1.0);
        let w = self.weights(x);
        let mut delta = 0.0;
        for i in 0..4 {
            // 每段内用抛物线形状，端点处影响归零。
            delta += self.amounts[i] * w[i] * 0.25;
        }
        (x + delta).clamp(0.0, 1.0)
    }
}

/// 完整曲线组：参数曲线 → 主 RGB 点曲线 → 单通道点曲线。
///
/// 逐像素求值改为 1024 项查表：点曲线原本每像素每通道都要二分查找，
/// 1080p 一帧三个通道合计上千万次比较，是曲线环节的主要开销。
pub struct CurveSet {
    lut: [[f32; CURVE_LUT_N]; 3],
    identity: bool,
}

const CURVE_LUT_N: usize = 1024;

impl CurveSet {
    pub fn build(p: &CurveParams) -> Self {
        let identity = p.is_identity();
        let mut table = Self {
            lut: [[0.0; CURVE_LUT_N]; 3],
            identity,
        };
        if identity {
            return table;
        }
        let param = ParametricCurve::new(p);
        let rgb = PointCurve::new(&p.point_rgb);
        let r = PointCurve::new(&p.point_red);
        let g = PointCurve::new(&p.point_green);
        let b = PointCurve::new(&p.point_blue);
        for ch in 0..3 {
            for i in 0..CURVE_LUT_N {
                let x = i as f32 / (CURVE_LUT_N - 1) as f32;
                let x = param.eval(x);
                let x = rgb.eval(x);
                table.lut[ch][i] = match ch {
                    0 => r.eval(x),
                    1 => g.eval(x),
                    _ => b.eval(x),
                };
            }
        }
        table
    }

    pub fn is_identity(&self) -> bool {
        self.identity
    }

    /// v 为编码空间 [0,1]；ch = 0/1/2 对应 R/G/B。
    pub fn eval(&self, v: f32, ch: usize) -> f32 {
        if self.identity {
            return v;
        }
        let x = v.clamp(0.0, 1.0) * (CURVE_LUT_N - 1) as f32;
        let i = x as usize;
        let f = x - i as f32;
        let table = &self.lut[ch.min(2)];
        if i + 1 >= CURVE_LUT_N {
            return table[CURVE_LUT_N - 1];
        }
        table[i] + (table[i + 1] - table[i]) * f
    }
}
