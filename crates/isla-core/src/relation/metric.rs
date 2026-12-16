//! Learned continuous geometric predicates (`Halfspace`, `DiagBall`, and paired `IsoBall`
//! baseline) with strict `Propose != Validate` prequential evidence gating.
//!
//! Diagonal metric weights `m_j >= 0` are learned via convex projected online AdaGrad on
//! `logit(x) = sign * (b - sum_{j in active} (q_j * x_j^2 + l_j * x_j))` (`q_j >= 0`),
//! which is algebraically identical to `sign * (rho^2 - (x - c)^T diag(m) (x - c))` with
//! `m_j = q_j` and `c_j = -l_j / (2 q_j)`.

use super::evidence::{HypId, Perm, PrequentialTest, REL_GAIN};
use serde::{Deserialize, Serialize};

const MAX_BUF: usize = 240;
const MIN_PROPOSE_BUF: usize = 160;
const MAX_GEO_SHADOWS: usize = 4;
const GEO_MIN_N: u32 = 40;
const GEO_MAX_AGE: u32 = 320;
const ADAGRAD_LR: f64 = 0.25;
const L2_REG: f64 = 1e-4;

fn sigmoid(z: f64) -> f64 {
    let c = z.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-c).exp())
}

fn brier(p: f64, y: f64) -> f64 {
    let e = y - p;
    e * e
}

/// Kind of learned continuous geometric predicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GeoPredKind {
    Halfspace,
    DiagBall,
    IsoBall,
}

/// Private convex-reparameterized continuous geometric predicate hypothesis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeoPredicate {
    pub id: HypId,
    pub version: u32,
    pub kind: GeoPredKind,
    pub perm: Perm,
    pub active_dims: Vec<usize>,
    pub sign: f64,
    /// Linear weights `w_j` (`Halfspace`) or `-2 * m_j * c_j` (`DiagBall`/`IsoBall`).
    pub lin: Vec<f64>,
    /// Non-negative diagonal metric weights `q_j = m_j >= 0` (`DiagBall`) or shared `q[0]` (`IsoBall`).
    pub quad: Vec<f64>,
    pub bias: f64,
    pub g2_lin: Vec<f64>,
    pub g2_quad: Vec<f64>,
    pub g2_bias: f64,
}

impl GeoPredicate {
    pub fn predict_prob(&self, x: &[f64]) -> f64 {
        let logit = match self.kind {
            GeoPredKind::Halfspace => {
                let mut acc = self.bias;
                for (&j, &wj) in self.active_dims.iter().zip(self.lin.iter()) {
                    acc += wj * x.get(j).copied().unwrap_or(0.0);
                }
                acc
            }
            GeoPredKind::DiagBall => {
                let mut qsum = 0.0;
                for (k, &j) in self.active_dims.iter().enumerate() {
                    let xj = x.get(j).copied().unwrap_or(0.0);
                    qsum += self.quad[k] * xj * xj + self.lin[k] * xj;
                }
                self.sign * (self.bias - qsum)
            }
            GeoPredKind::IsoBall => {
                let q = self.quad.first().copied().unwrap_or(0.0);
                let mut qsum = 0.0;
                for (k, &j) in self.active_dims.iter().enumerate() {
                    let xj = x.get(j).copied().unwrap_or(0.0);
                    qsum += q * xj * xj + self.lin[k] * xj;
                }
                self.sign * (self.bias - qsum)
            }
        };
        sigmoid(logit)
    }

    pub fn predict_bit(&self, x: &[f64]) -> u8 {
        u8::from(self.predict_prob(x) >= 0.5)
    }

    /// Post-prediction isolated projected AdaGrad step (zero cross-hypothesis coupling).
    pub fn update(&mut self, x: &[f64], y: f64) {
        let p = self.predict_prob(x);
        let err = y - p;
        match self.kind {
            GeoPredKind::Halfspace => {
                for (k, &j) in self.active_dims.iter().enumerate() {
                    let xj = x.get(j).copied().unwrap_or(0.0);
                    let g = err * xj - L2_REG * self.lin[k];
                    self.g2_lin[k] += g * g;
                    self.lin[k] += ADAGRAD_LR * g / (self.g2_lin[k] + 1.0).sqrt();
                }
                self.g2_bias += err * err;
                self.bias += ADAGRAD_LR * err / (self.g2_bias + 1.0).sqrt();
            }
            GeoPredKind::DiagBall => {
                let g = self.sign * err;
                for (k, &j) in self.active_dims.iter().enumerate() {
                    let xj = x.get(j).copied().unwrap_or(0.0);
                    let gq = -g * xj * xj - L2_REG * self.quad[k];
                    let gl = -g * xj - L2_REG * self.lin[k];
                    self.g2_quad[k] += gq * gq;
                    self.g2_lin[k] += gl * gl;
                    self.quad[k] =
                        (self.quad[k] + ADAGRAD_LR * gq / (self.g2_quad[k] + 1.0).sqrt()).max(0.0);
                    self.lin[k] += ADAGRAD_LR * gl / (self.g2_lin[k] + 1.0).sqrt();
                }
                self.g2_bias += g * g;
                self.bias += ADAGRAD_LR * g / (self.g2_bias + 1.0).sqrt();
            }
            GeoPredKind::IsoBall => {
                let g = self.sign * err;
                let mut sq_sum = 0.0;
                for (k, &j) in self.active_dims.iter().enumerate() {
                    let xj = x.get(j).copied().unwrap_or(0.0);
                    sq_sum += xj * xj;
                    let gl = -g * xj - L2_REG * self.lin[k];
                    self.g2_lin[k] += gl * gl;
                    self.lin[k] += ADAGRAD_LR * gl / (self.g2_lin[k] + 1.0).sqrt();
                }
                let gq = -g * sq_sum - L2_REG * self.quad[0];
                self.g2_quad[0] += gq * gq;
                self.quad[0] =
                    (self.quad[0] + ADAGRAD_LR * gq / (self.g2_quad[0] + 1.0).sqrt()).max(0.0);
                self.g2_bias += g * g;
                self.bias += ADAGRAD_LR * g / (self.g2_bias + 1.0).sqrt();
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GeoShadow {
    pred: GeoPredicate,
    base_n: u64,
    base_sum: f64,
    vs_base: PrequentialTest,
    vs_main: PrequentialTest,
}

impl GeoShadow {
    fn new(pred: GeoPredicate) -> Self {
        Self {
            pred,
            base_n: 0,
            base_sum: 0.0,
            vs_base: PrequentialTest::default(),
            vs_main: PrequentialTest::default(),
        }
    }

    fn base_prob(&self) -> f64 {
        (self.base_sum + 1.0) / (self.base_n as f64 + 2.0)
    }
}

/// Manages residual-driven nomination and strictly prospective validation of continuous
/// geometric predicates (`Halfspace` & `DiagBall`, or paired `IsoBall` baseline).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeoPredicatePool {
    dim: usize,
    isotropic_only: bool,
    active: Option<GeoPredicate>,
    shadows: Vec<GeoShadow>,
    buf: Vec<(Vec<f64>, f64)>,
    buf_pos: usize,
    tick: u64,
    base_n: u64,
    base_sum: f64,
    main_brier_ema: f64,
    pub promoted_count: u64,
}

impl GeoPredicatePool {
    pub fn new(dim: usize, isotropic_only: bool) -> Self {
        Self {
            dim,
            isotropic_only,
            active: None,
            shadows: Vec::new(),
            buf: Vec::new(),
            buf_pos: 0,
            tick: 0,
            base_n: 0,
            base_sum: 0.0,
            main_brier_ema: 0.25,
            promoted_count: 0,
        }
    }

    pub fn predict_prob(&self, x: &[f64]) -> f64 {
        if let Some(p) = &self.active {
            p.predict_prob(x)
        } else {
            (self.base_sum + 1.0) / (self.base_n as f64 + 2.0)
        }
    }

    pub fn active_kind(&self) -> Option<GeoPredKind> {
        self.active.as_ref().map(|p| p.kind)
    }

    pub fn active_perm(&self) -> Perm {
        self.active.as_ref().map_or(Perm::Think, |p| p.perm)
    }

    /// Prequential observe: returns pre-update probability, scores & updates shadows,
    /// promotes validated predicates, and updates active predicate & proposal buffer.
    pub fn observe(&mut self, x: &[f64], y: f64, next_id: &mut u32) -> f64 {
        self.tick = self.tick.saturating_add(1);
        let main_p = self.predict_prob(x);
        let main_loss = brier(main_p, y);
        self.main_brier_ema = 0.97 * self.main_brier_ema + 0.03 * main_loss;

        let mut winner: Option<usize> = None;
        let mut best_gain = 0.0f64;
        for (i, sh) in self.shadows.iter_mut().enumerate() {
            let cp = sh.pred.predict_prob(x);
            let bp = sh.base_prob();
            let cl = brier(cp, y);
            let bl = brier(bp, y);
            sh.vs_base.record(cl, bl);
            sh.vs_main.record(cl, main_loss);
            sh.pred.update(x, y);
            sh.base_n += 1;
            sh.base_sum += y;
            if sh.vs_base.wins(GEO_MIN_N, REL_GAIN) && sh.vs_main.wins(GEO_MIN_N, REL_GAIN) {
                let g = sh.vs_main.rel_reduction();
                if g > best_gain {
                    best_gain = g;
                    winner = Some(i);
                }
            }
        }

        if let Some(idx) = winner {
            let mut chosen = self.shadows.remove(idx).pred;
            chosen.perm = Perm::Predict;
            self.active = Some(chosen);
            self.shadows.clear();
            self.promoted_count = self.promoted_count.saturating_add(1);
        } else {
            self.shadows.retain(|sh| {
                sh.vs_base.n < GEO_MAX_AGE
                    && !(sh.vs_base.clearly_loses(80) || sh.vs_main.clearly_loses(80))
            });
        }

        if let Some(act) = &mut self.active {
            act.update(x, y);
        }
        self.base_n += 1;
        self.base_sum += y;

        let xv = x[..self.dim.min(x.len())].to_vec();
        if self.buf.len() < MAX_BUF {
            self.buf.push((xv, y));
        } else {
            self.buf[self.buf_pos] = (xv, y);
            self.buf_pos = (self.buf_pos + 1) % MAX_BUF;
        }

        if self.tick.is_multiple_of(80)
            && self.buf.len() >= MIN_PROPOSE_BUF
            && self.shadows.len() < MAX_GEO_SHADOWS
            && (self.active.is_none() || self.main_brier_ema > 0.08)
        {
            self.propose_candidates(next_id);
        }
        main_p
    }

    fn propose_candidates(&mut self, next_id: &mut u32) {
        let d = self.dim;
        if d == 0 {
            return;
        }
        let (mut m1, mut m0, mut n1, mut n0) = (vec![0.0; d], vec![0.0; d], 0.0, 0.0);
        for (x, y) in &self.buf {
            if *y >= 0.5 {
                n1 += 1.0;
                for j in 0..d {
                    m1[j] += x[j];
                }
            } else {
                n0 += 1.0;
                for j in 0..d {
                    m0[j] += x[j];
                }
            }
        }
        if n1 < 30.0 || n0 < 30.0 {
            return;
        }
        for j in 0..d {
            m1[j] /= n1;
            m0[j] /= n0;
        }
        let (mut v1, mut v0) = (vec![0.0; d], vec![0.0; d]);
        for (x, y) in &self.buf {
            if *y >= 0.5 {
                for j in 0..d {
                    let e = x[j] - m1[j];
                    v1[j] += e * e;
                }
            } else {
                for j in 0..d {
                    let e = x[j] - m0[j];
                    v0[j] += e * e;
                }
            }
        }
        for j in 0..d {
            v1[j] = (v1[j] / (n1 - 1.0)).max(1e-4);
            v0[j] = (v0[j] / (n0 - 1.0)).max(1e-4);
        }

        if self.isotropic_only {
            if !self
                .shadows
                .iter()
                .any(|s| s.pred.kind == GeoPredKind::IsoBall)
            {
                let iso = self.build_iso_ball(&m1, &m0, &v1, &v0, next_id);
                self.shadows.push(GeoShadow::new(iso));
            }
            return;
        }

        if self.shadows.len() < MAX_GEO_SHADOWS
            && !self
                .shadows
                .iter()
                .any(|s| s.pred.kind == GeoPredKind::Halfspace)
        {
            let hs = build_halfspace(d, &m1, &m0, &v1, &v0, n1, n0, next_id);
            self.shadows.push(GeoShadow::new(hs));
        }
        if self.shadows.len() < MAX_GEO_SHADOWS
            && !self
                .shadows
                .iter()
                .any(|s| s.pred.kind == GeoPredKind::DiagBall)
        {
            let db = self.build_diag_ball(&m1, &m0, &v1, &v0, next_id);
            self.shadows.push(GeoShadow::new(db));
        }
    }

    fn build_diag_ball(
        &self,
        m1: &[f64],
        m0: &[f64],
        v1: &[f64],
        v0: &[f64],
        next_id: &mut u32,
    ) -> GeoPredicate {
        let d = self.dim;
        let in_scores: Vec<f64> = (0..d).map(|j| (v0[j] / v1[j]).ln()).collect();
        let out_scores: Vec<f64> = (0..d).map(|j| (v1[j] / v0[j]).ln()).collect();
        let max_in = in_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let max_out = out_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (sign, scores, m_in, v_in) = if max_in >= max_out {
            (1.0, &in_scores, m1, v1)
        } else {
            (-1.0, &out_scores, m0, v0)
        };
        let mut active: Vec<usize> = (0..d).filter(|&j| scores[j] >= 0.45).collect();
        if active.is_empty() {
            let mut order: Vec<usize> = (0..d).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            active = order.into_iter().take(2.min(d)).collect();
            active.sort_unstable();
        }
        let k = active.len();
        let quad: Vec<f64> = active
            .iter()
            .map(|&j| 1.0 / (2.0 * v_in[j] + 0.2))
            .collect();
        let lin: Vec<f64> = active
            .iter()
            .enumerate()
            .map(|(i, &j)| -2.0 * quad[i] * m_in[j])
            .collect();
        let bias = self.midpoint_quad_bias(&active, &quad, &lin, false);
        *next_id += 1;
        GeoPredicate {
            id: HypId(*next_id),
            version: 1,
            kind: GeoPredKind::DiagBall,
            perm: Perm::Think,
            active_dims: active,
            sign,
            lin,
            quad,
            bias,
            g2_lin: vec![0.0; k],
            g2_quad: vec![0.0; k],
            g2_bias: 0.0,
        }
    }

    fn build_iso_ball(
        &self,
        m1: &[f64],
        m0: &[f64],
        v1: &[f64],
        v0: &[f64],
        next_id: &mut u32,
    ) -> GeoPredicate {
        let d = self.dim;
        let sum_v1: f64 = v1.iter().sum();
        let sum_v0: f64 = v0.iter().sum();
        let (sign, m_in, v_mean) = if sum_v0 >= sum_v1 {
            (1.0, m1, sum_v1 / d as f64)
        } else {
            (-1.0, m0, sum_v0 / d as f64)
        };
        let active: Vec<usize> = (0..d).collect();
        let q = 1.0 / (2.0 * v_mean + 0.2);
        let lin: Vec<f64> = (0..d).map(|j| -2.0 * q * m_in[j]).collect();
        let bias = self.midpoint_quad_bias(&active, &[q], &lin, true);
        *next_id += 1;
        GeoPredicate {
            id: HypId(*next_id),
            version: 1,
            kind: GeoPredKind::IsoBall,
            perm: Perm::Think,
            active_dims: active,
            sign,
            lin,
            quad: vec![q],
            bias,
            g2_lin: vec![0.0; d],
            g2_quad: vec![0.0; 1],
            g2_bias: 0.0,
        }
    }

    fn midpoint_quad_bias(&self, active: &[usize], quad: &[f64], lin: &[f64], iso: bool) -> f64 {
        let (mut s1, mut n1, mut s0, mut n0) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (x, y) in &self.buf {
            let mut val = 0.0;
            for (i, &j) in active.iter().enumerate() {
                let q = if iso { quad[0] } else { quad[i] };
                val += q * x[j] * x[j] + lin[i] * x[j];
            }
            if *y >= 0.5 {
                s1 += val;
                n1 += 1.0;
            } else {
                s0 += val;
                n0 += 1.0;
            }
        }
        0.5 * (s1 / n1.max(1.0) + s0 / n0.max(1.0))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_halfspace(
    d: usize,
    m1: &[f64],
    m0: &[f64],
    v1: &[f64],
    v0: &[f64],
    n1: f64,
    n0: f64,
    next_id: &mut u32,
) -> GeoPredicate {
    let ts: Vec<f64> = (0..d)
        .map(|j| (m1[j] - m0[j]).abs() / (v1[j] / n1 + v0[j] / n0 + 1e-6).sqrt())
        .collect();
    let mut active: Vec<usize> = (0..d).filter(|&j| ts[j] >= 2.2).collect();
    if active.is_empty() {
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| ts[b].total_cmp(&ts[a]));
        active = order.into_iter().take(2.min(d)).collect();
        active.sort_unstable();
    }
    let k = active.len();
    let lin: Vec<f64> = active
        .iter()
        .map(|&j| (m1[j] - m0[j]) / (0.5 * (v1[j] + v0[j]) + 0.1))
        .collect();
    let bias: f64 = -0.5
        * active
            .iter()
            .enumerate()
            .map(|(i, &j)| lin[i] * (m1[j] + m0[j]))
            .sum::<f64>();
    *next_id += 1;
    GeoPredicate {
        id: HypId(*next_id),
        version: 1,
        kind: GeoPredKind::Halfspace,
        perm: Perm::Think,
        active_dims: active,
        sign: 1.0,
        lin,
        quad: Vec::new(),
        bias,
        g2_lin: vec![0.0; k],
        g2_quad: Vec::new(),
        g2_bias: 0.0,
    }
}
