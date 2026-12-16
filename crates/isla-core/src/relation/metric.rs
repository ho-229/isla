//! Learned continuous geometric predicates (`Halfspace`, `DiagBall`, and paired `IsoBall`
//! baseline) over unified workspace `z_t = [cont_t, latches_t]` with strict
//! `Propose != Validate` prequential gating, single-update-per-sample promotion,
//! action-conditioned reward-driven buffers, and maturity parameter locking.

use super::evidence::{HypId, Perm, PrequentialTest, REL_GAIN};
use serde::{Deserialize, Serialize};

const MAX_BUF: usize = 240;
const MIN_PROPOSE_BUF: usize = 120;
const MIN_CLASS_BUF: f64 = 28.0;
const MAX_GEO_SHADOWS: usize = 4;
const GEO_MIN_N: u32 = 40;
const GEO_MAX_AGE: u32 = 320;
const ADAGRAD_LR: f64 = 0.25;
const L2_REG: f64 = 1e-4;
const LOCK_MIN_POST: u64 = 240;
const LOCK_MAX_BRIER: f64 = 0.08;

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
    pub source_action: Option<u16>,
    pub active_dims: Vec<usize>,
    pub sign: f64,
    pub lin: Vec<f64>,
    pub quad: Vec<f64>,
    pub bias: f64,
    pub g2_lin: Vec<f64>,
    pub g2_quad: Vec<f64>,
    pub g2_bias: f64,
    pub update_count: u64,
    pub post_promote_updates: u64,
    pub brier_ema: f64,
    pub locked: bool,
}

impl GeoPredicate {
    pub fn predict_prob(&self, z: &[f64]) -> f64 {
        let logit = match self.kind {
            GeoPredKind::Halfspace => {
                let mut acc = self.bias;
                for (&j, &wj) in self.active_dims.iter().zip(self.lin.iter()) {
                    acc += wj * z.get(j).copied().unwrap_or(0.0);
                }
                acc
            }
            GeoPredKind::DiagBall => {
                let mut qsum = 0.0;
                for (k, &j) in self.active_dims.iter().enumerate() {
                    let xj = z.get(j).copied().unwrap_or(0.0);
                    qsum += self.quad[k] * xj * xj + self.lin[k] * xj;
                }
                self.sign * (self.bias - qsum)
            }
            GeoPredKind::IsoBall => {
                let q = self.quad.first().copied().unwrap_or(0.0);
                let mut qsum = 0.0;
                for (k, &j) in self.active_dims.iter().enumerate() {
                    let xj = z.get(j).copied().unwrap_or(0.0);
                    qsum += q * xj * xj + self.lin[k] * xj;
                }
                self.sign * (self.bias - qsum)
            }
        };
        sigmoid(logit)
    }

    pub fn predict_bit(&self, z: &[f64]) -> u8 {
        u8::from(self.predict_prob(z) >= 0.5)
    }

    /// Post-prediction isolated projected AdaGrad step (skipped once mature & locked).
    pub fn update(&mut self, z: &[f64], y: f64) {
        if self.locked {
            return;
        }
        let p = self.predict_prob(z);
        let err = y - p;
        let loss = err * err;
        self.brier_ema = 0.97 * self.brier_ema + 0.03 * loss;
        match self.kind {
            GeoPredKind::Halfspace => {
                for (k, &j) in self.active_dims.iter().enumerate() {
                    let xj = z.get(j).copied().unwrap_or(0.0);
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
                    let xj = z.get(j).copied().unwrap_or(0.0);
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
                    let xj = z.get(j).copied().unwrap_or(0.0);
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
        self.update_count = self.update_count.saturating_add(1);
        if self.perm != Perm::Think {
            self.post_promote_updates = self.post_promote_updates.saturating_add(1);
            if self.post_promote_updates >= LOCK_MIN_POST && self.brier_ema < LOCK_MAX_BRIER {
                self.locked = true;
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

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SampleRing {
    items: Vec<(Vec<f64>, f64)>,
    pos: usize,
    brier_ema: f64,
}

impl SampleRing {
    fn new() -> Self {
        Self {
            items: Vec::new(),
            pos: 0,
            brier_ema: 0.25,
        }
    }

    fn push(&mut self, z: &[f64], dim: usize, y: f64, loss: f64) {
        self.brier_ema = 0.97 * self.brier_ema + 0.03 * loss;
        let zv = z[..dim.min(z.len())].to_vec();
        if self.items.len() < MAX_BUF {
            self.items.push((zv, y));
        } else {
            self.items[self.pos] = (zv, y);
            self.pos = (self.pos + 1) % MAX_BUF;
        }
    }

    fn clear(&mut self) {
        self.items.clear();
        self.pos = 0;
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn class_stats(&self, d: usize) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)> {
        let (mut m1, mut m0, mut n1, mut n0) = (vec![0.0; d], vec![0.0; d], 0.0, 0.0);
        for (x, y) in &self.items {
            if x.len() < d {
                continue;
            }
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
        if n1 < MIN_CLASS_BUF || n0 < MIN_CLASS_BUF {
            return None;
        }
        for j in 0..d {
            m1[j] /= n1;
            m0[j] /= n0;
        }
        let (mut v1, mut v0) = (vec![0.0; d], vec![0.0; d]);
        for (x, y) in &self.items {
            if x.len() < d {
                continue;
            }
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
        Some((m1, m0, v1, v0, n1, n0))
    }

    fn midpoint_quad_bias(
        &self,
        d: usize,
        active: &[usize],
        quad: &[f64],
        lin: &[f64],
        iso: bool,
    ) -> f64 {
        let (mut s1, mut n1, mut s0, mut n0) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (x, y) in &self.items {
            if x.len() < d {
                continue;
            }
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

/// Manages residual-driven nomination and strictly prospective validation of continuous
/// geometric predicates over unified workspace `z_t = [cont_t, latches_t]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeoPredicatePool {
    dim: usize,
    isotropic_only: bool,
    active: Option<GeoPredicate>,
    shadows: Vec<GeoShadow>,
    rings: Vec<SampleRing>,
    tick: u64,
    base_n: u64,
    base_sum: f64,
    pub promoted_count: u64,
}

impl GeoPredicatePool {
    pub fn new(dim: usize, num_actions: usize, isotropic_only: bool) -> Self {
        let slots = num_actions.max(1);
        Self {
            dim,
            isotropic_only,
            active: None,
            shadows: Vec::new(),
            rings: (0..slots).map(|_| SampleRing::new()).collect(),
            tick: 0,
            base_n: 0,
            base_sum: 0.0,
            promoted_count: 0,
        }
    }

    /// Expands workspace dimension when a new continuous latch promotes (clears stale buffers/shadows).
    pub fn expand_dim(&mut self, new_dim: usize) {
        if new_dim == self.dim {
            return;
        }
        self.dim = new_dim;
        if let Some(p) = &mut self.active {
            p.locked = false;
        }
        self.shadows.clear();
        for r in &mut self.rings {
            r.clear();
        }
    }

    pub fn predict_prob(&self, z: &[f64]) -> f64 {
        if let Some(p) = &self.active {
            p.predict_prob(z)
        } else {
            (self.base_sum + 1.0) / (self.base_n as f64 + 2.0)
        }
    }

    pub fn active_bit(&self, z: &[f64]) -> Option<u8> {
        self.active.as_ref().map(|p| p.predict_bit(z))
    }

    pub fn active_kind(&self) -> Option<GeoPredKind> {
        self.active.as_ref().map(|p| p.kind)
    }

    pub fn active_perm(&self) -> Perm {
        self.active.as_ref().map_or(Perm::Think, |p| p.perm)
    }

    pub fn active_update_count(&self) -> u64 {
        self.active.as_ref().map_or(0, |p| p.update_count)
    }

    /// Prequential observe for either direct binary classification (`act = None`) or
    /// action-conditioned reward residuals (`act = Some(a)`). Enforces strictly one update
    /// per hypothesis per real sample (no secondary update on the promotion tick!).
    pub fn observe(
        &mut self,
        z: &[f64],
        act: Option<u16>,
        y: f64,
        next_id: &mut u32,
    ) -> (f64, bool) {
        self.tick = self.tick.saturating_add(1);
        let ring_idx = act.map_or(0, usize::from).min(self.rings.len() - 1);
        let main_p =
            if act.is_none() || self.active.as_ref().is_some_and(|p| p.source_action == act) {
                self.predict_prob(z)
            } else {
                (self.base_sum + 1.0) / (self.base_n as f64 + 2.0)
            };
        let main_loss = brier(main_p, y);

        let mut winner: Option<usize> = None;
        let mut best_gain = 0.0f64;
        for (i, sh) in self.shadows.iter_mut().enumerate() {
            if sh.pred.source_action != act {
                continue;
            }
            let cp = sh.pred.predict_prob(z);
            let bp = sh.base_prob();
            let cl = brier(cp, y);
            let bl = brier(bp, y);
            sh.vs_base.record(cl, bl);
            sh.vs_main.record(cl, main_loss);
            sh.pred.update(z, y);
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

        let mut promoted = false;
        if let Some(idx) = winner {
            let mut chosen = self.shadows.remove(idx).pred;
            chosen.perm = Perm::Predict;
            chosen.version = self.active.as_ref().map_or(1, |p| p.version + 1);
            // Single-update invariant: `chosen` already updated on `(z, y)` inside the shadow loop!
            self.active = Some(chosen);
            self.shadows.clear();
            self.promoted_count = self.promoted_count.saturating_add(1);
            promoted = true;
        } else {
            self.shadows.retain(|sh| {
                sh.vs_base.n < GEO_MAX_AGE
                    && !(sh.vs_base.clearly_loses(80) || sh.vs_main.clearly_loses(80))
            });
            if let Some(active) = &mut self.active
                && active.source_action == act
            {
                active.update(z, y);
            }
        }

        self.base_n += 1;
        self.base_sum += y;
        self.rings[ring_idx].push(z, self.dim, y, main_loss);

        let need_new = self.active.is_none()
            || (self
                .active
                .as_ref()
                .is_some_and(|p| !p.locked && p.source_action == act)
                && self.rings[ring_idx].brier_ema > 0.08);
        if self.tick.is_multiple_of(40)
            && self.rings[ring_idx].len() >= MIN_PROPOSE_BUF
            && self.shadows.len() < MAX_GEO_SHADOWS
            && need_new
        {
            self.propose_from_ring(ring_idx, act, next_id);
        }
        (main_p, promoted)
    }

    fn propose_from_ring(
        &mut self,
        ring_idx: usize,
        source_action: Option<u16>,
        next_id: &mut u32,
    ) {
        let d = self.dim;
        if d == 0 {
            return;
        }
        let Some((m1, m0, v1, v0, n1, n0)) = self.rings[ring_idx].class_stats(d) else {
            return;
        };

        if self.isotropic_only {
            if !self.shadows.iter().any(|s| {
                s.pred.kind == GeoPredKind::IsoBall && s.pred.source_action == source_action
            }) {
                let iso = self.build_iso_ball(ring_idx, source_action, &m1, &m0, &v1, &v0, next_id);
                self.shadows.push(GeoShadow::new(iso));
            }
            return;
        }

        if self.shadows.len() < MAX_GEO_SHADOWS
            && !self.shadows.iter().any(|s| {
                s.pred.kind == GeoPredKind::Halfspace && s.pred.source_action == source_action
            })
        {
            let hs = build_halfspace(d, source_action, &m1, &m0, &v1, &v0, n1, n0, next_id);
            self.shadows.push(GeoShadow::new(hs));
        }
        if self.shadows.len() < MAX_GEO_SHADOWS
            && !self.shadows.iter().any(|s| {
                s.pred.kind == GeoPredKind::DiagBall && s.pred.source_action == source_action
            })
        {
            let db = self.build_diag_ball(ring_idx, source_action, &m1, &m0, &v1, &v0, next_id);
            self.shadows.push(GeoShadow::new(db));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_diag_ball(
        &self,
        ring_idx: usize,
        source_action: Option<u16>,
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
        let bias = self.rings[ring_idx].midpoint_quad_bias(d, &active, &quad, &lin, false);
        *next_id += 1;
        GeoPredicate {
            id: HypId(*next_id),
            version: 1,
            kind: GeoPredKind::DiagBall,
            perm: Perm::Think,
            source_action,
            active_dims: active,
            sign,
            lin,
            quad,
            bias,
            g2_lin: vec![0.0; k],
            g2_quad: vec![0.0; k],
            g2_bias: 0.0,
            update_count: 0,
            post_promote_updates: 0,
            brier_ema: 0.25,
            locked: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_iso_ball(
        &self,
        ring_idx: usize,
        source_action: Option<u16>,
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
        let bias = self.rings[ring_idx].midpoint_quad_bias(d, &active, &[q], &lin, true);
        *next_id += 1;
        GeoPredicate {
            id: HypId(*next_id),
            version: 1,
            kind: GeoPredKind::IsoBall,
            perm: Perm::Think,
            source_action,
            active_dims: active,
            sign,
            lin,
            quad: vec![q],
            bias,
            g2_lin: vec![0.0; d],
            g2_quad: vec![0.0; 1],
            g2_bias: 0.0,
            update_count: 0,
            post_promote_updates: 0,
            brier_ema: 0.25,
            locked: false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_halfspace(
    d: usize,
    source_action: Option<u16>,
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
        source_action,
        active_dims: active,
        sign: 1.0,
        lin,
        quad: Vec::new(),
        bias,
        g2_lin: vec![0.0; k],
        g2_quad: Vec::new(),
        g2_bias: 0.0,
        update_count: 0,
        post_promote_updates: 0,
        brier_ema: 0.25,
        locked: false,
    }
}
