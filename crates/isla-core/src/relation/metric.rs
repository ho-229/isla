//! Learned continuous geometric predicates (`Halfspace`, `DiagBall`, and paired `IsoBall`
//! baseline) and per-mode sample ring buffers over unified workspace `z_t = [cont_t, latches_t]`.

use super::affine::RlsAffine;
use super::evidence::{DimKey, HypId, Perm};
use serde::{Deserialize, Serialize};

pub(crate) const MAX_HALF_BUF: usize = 120;
pub(crate) const MIN_PROPOSE_BUF: usize = 96;
pub(crate) const MIN_CLASS_BUF: f64 = 14.0;
const ADAGRAD_LR: f64 = 0.25;
const L2_REG: f64 = 1e-4;
const FREEZE_FAST_POST: u64 = 60;
const FREEZE_FAST_BRIER: f64 = 0.055;
const FREEZE_SLOW_POST: u64 = 180;
const FREEZE_SLOW_BRIER: f64 = 0.08;

fn sigmoid(z: f64) -> f64 {
    let c = z.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-c).exp())
}

pub(crate) fn brier(p: f64, y: f64) -> f64 {
    let e = y - p;
    e * e
}

/// Kind of learned continuous geometric predicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GeoPredKind {
    Halfspace,
    DiagBall,
    IsoBall,
    /// Unified low-rank quadratic continuous relation `D(z) = sum_i lambda_i (w_i^T z - c_i)^2 <= r`
    /// covering relational bands (`k = 1`), rotated ellipsoids, and multi-condition contact manifolds
    /// (`k <= 3`). Parameters are packed cleanly into `quad` (`lambda_i`, len `k`) and `lin`
    /// (`[w_i (len m), c_i]` repeated `k` times).
    SubspaceQuad,
}

/// Private convex-reparameterized continuous geometric predicate hypothesis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeoPredicate {
    pub id: HypId,
    pub family_id: HypId,
    pub version: u32,
    pub parent: Option<HypId>,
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
    /// Resolve semantic coordinate keys (`pred_keys`) against the live workspace `live_keys`.
    /// Returns `None` if any required latch coordinate is currently dormant/absent.
    pub fn resolve_dims(
        &self,
        pred_keys: &[DimKey],
        live_keys: &[DimKey],
        z_len: usize,
    ) -> Option<Vec<usize>> {
        if pred_keys.is_empty() {
            if self.active_dims.iter().all(|&j| j < z_len) {
                return Some(self.active_dims.clone());
            }
            return None;
        }
        let mut cols = Vec::with_capacity(pred_keys.len());
        for &dk in pred_keys {
            let pos = live_keys.iter().position(|&k| k == dk)?;
            if pos >= z_len {
                return None;
            }
            cols.push(pos);
        }
        Some(cols)
    }

    /// Number of quadratic subspace axes (`k`) for `SubspaceQuad` (0 for other kinds).
    pub fn subspace_rank(&self) -> usize {
        if self.kind == GeoPredKind::SubspaceQuad {
            self.quad.len()
        } else {
            0
        }
    }

    /// Inspect row `i` (`(&w_i, c_i, lambda_i)`) of a `SubspaceQuad` relation.
    pub fn subspace_row(&self, i: usize) -> Option<(&[f64], f64, f64)> {
        if self.kind != GeoPredKind::SubspaceQuad || i >= self.quad.len() {
            return None;
        }
        let m = self.active_dims.len();
        let stride = m + 1;
        let off = i * stride;
        if off + stride > self.lin.len() {
            return None;
        }
        Some((&self.lin[off..off + m], self.lin[off + m], self.quad[i]))
    }

    fn subspace_dist_cols(&self, z: &[f64], cols: &[usize]) -> f64 {
        let m = cols.len();
        let stride = m + 1;
        let mut d_val = 0.0;
        for (r, &lam) in self.quad.iter().enumerate() {
            let off = r * stride;
            if off + stride > self.lin.len() {
                break;
            }
            let mut proj = -self.lin[off + m];
            for (j, &col) in cols.iter().enumerate() {
                proj += self.lin[off + j] * z.get(col).copied().unwrap_or(0.0);
            }
            d_val += lam * proj * proj;
        }
        d_val.max(0.0)
    }

    fn distance_cols(&self, z: &[f64], cols: &[usize]) -> Option<f64> {
        match self.kind {
            GeoPredKind::Halfspace => None,
            GeoPredKind::SubspaceQuad => Some(self.subspace_dist_cols(z, cols)),
            GeoPredKind::DiagBall => {
                let mut acc = 0.0;
                for (k, &j) in cols.iter().enumerate() {
                    let q = self.quad.get(k).copied().unwrap_or(0.0);
                    let l = self.lin.get(k).copied().unwrap_or(0.0);
                    let xj = z.get(j).copied().unwrap_or(0.0);
                    if q > 1e-12 {
                        let c = -l / (2.0 * q);
                        acc += q * (xj - c) * (xj - c);
                    }
                }
                Some(acc.max(0.0))
            }
            GeoPredKind::IsoBall => {
                let q = self.quad.first().copied().unwrap_or(0.0);
                if q <= 1e-12 {
                    return Some(0.0);
                }
                let mut acc = 0.0;
                for (k, &j) in cols.iter().enumerate() {
                    let l = self.lin.get(k).copied().unwrap_or(0.0);
                    let xj = z.get(j).copied().unwrap_or(0.0);
                    let c = -l / (2.0 * q);
                    acc += q * (xj - c) * (xj - c);
                }
                Some(acc.max(0.0))
            }
        }
    }

    /// Continuous relational distance `D(z) >= 0` for quadratic predicates (`None` for `Halfspace`).
    pub fn distance(&self, z: &[f64]) -> Option<f64> {
        self.distance_cols(z, &self.active_dims)
    }

    /// Semantically keyed continuous relational distance `D(z) >= 0`.
    pub fn distance_keyed(
        &self,
        z: &[f64],
        pred_keys: &[DimKey],
        live_keys: &[DimKey],
    ) -> Option<f64> {
        let cols = self.resolve_dims(pred_keys, live_keys, z.len())?;
        self.distance_cols(z, &cols)
    }

    fn margin_cols(&self, z: &[f64], cols: &[usize]) -> f64 {
        match self.kind {
            GeoPredKind::Halfspace => {
                let mut score = self.bias;
                let mut n2 = 0.0;
                for (&j, &wj) in cols.iter().zip(self.lin.iter()) {
                    score += wj * z.get(j).copied().unwrap_or(0.0);
                    n2 += wj * wj;
                }
                (-score / n2.sqrt().max(1e-12)).max(0.0)
            }
            GeoPredKind::SubspaceQuad => {
                let d = self.subspace_dist_cols(z, cols).sqrt();
                let r = self.bias.max(0.0).sqrt();
                if self.sign >= 0.0 {
                    (d - r).max(0.0)
                } else {
                    (r - d).max(0.0)
                }
            }
            GeoPredKind::DiagBall => {
                let mut acc = 0.0;
                let mut c_off = 0.0;
                for (k, &j) in cols.iter().enumerate() {
                    let q = self.quad.get(k).copied().unwrap_or(0.0);
                    let l = self.lin.get(k).copied().unwrap_or(0.0);
                    let xj = z.get(j).copied().unwrap_or(0.0);
                    if q > 1e-12 {
                        let c = -l / (2.0 * q);
                        acc += q * (xj - c) * (xj - c);
                        c_off += l * l / (4.0 * q);
                    }
                }
                let d = acc.max(0.0).sqrt();
                let r = (self.bias + c_off).max(0.0).sqrt();
                if self.sign >= 0.0 {
                    (d - r).max(0.0)
                } else {
                    (r - d).max(0.0)
                }
            }
            GeoPredKind::IsoBall => {
                let q = self.quad.first().copied().unwrap_or(0.0);
                if q <= 1e-12 {
                    return 0.0;
                }
                let mut acc = 0.0;
                let mut c_off = 0.0;
                for (k, &j) in cols.iter().enumerate() {
                    let l = self.lin.get(k).copied().unwrap_or(0.0);
                    let xj = z.get(j).copied().unwrap_or(0.0);
                    let c = -l / (2.0 * q);
                    acc += q * (xj - c) * (xj - c);
                    c_off += l * l / (4.0 * q);
                }
                let d = acc.max(0.0).sqrt();
                let r = (self.bias + c_off).max(0.0).sqrt();
                if self.sign >= 0.0 {
                    (d - r).max(0.0)
                } else {
                    (r - d).max(0.0)
                }
            }
        }
    }

    /// Semantically keyed signed boundary margin (`0.0` inside positive region, positive linear
    /// Euclidean distance outside boundary for `Halfspace`, `SubspaceQuad`, `DiagBall`, `IsoBall`).
    pub fn margin_keyed(
        &self,
        z: &[f64],
        pred_keys: &[DimKey],
        live_keys: &[DimKey],
    ) -> Option<f64> {
        let cols = self.resolve_dims(pred_keys, live_keys, z.len())?;
        Some(self.margin_cols(z, &cols))
    }

    fn predict_prob_cols(&self, z: &[f64], cols: &[usize]) -> f64 {
        let logit = match self.kind {
            GeoPredKind::Halfspace => {
                let mut acc = self.bias;
                for (&j, &wj) in cols.iter().zip(self.lin.iter()) {
                    acc += wj * z.get(j).copied().unwrap_or(0.0);
                }
                acc
            }
            GeoPredKind::DiagBall => {
                let mut qsum = 0.0;
                for (k, &j) in cols.iter().enumerate() {
                    let xj = z.get(j).copied().unwrap_or(0.0);
                    qsum += self.quad[k] * xj * xj + self.lin[k] * xj;
                }
                self.sign * (self.bias - qsum)
            }
            GeoPredKind::IsoBall => {
                let q = self.quad.first().copied().unwrap_or(0.0);
                let mut qsum = 0.0;
                for (k, &j) in cols.iter().enumerate() {
                    let xj = z.get(j).copied().unwrap_or(0.0);
                    qsum += q * xj * xj + self.lin[k] * xj;
                }
                self.sign * (self.bias - qsum)
            }
            GeoPredKind::SubspaceQuad => {
                let d_val = self.subspace_dist_cols(z, cols);
                self.sign * (self.bias - d_val)
            }
        };
        sigmoid(logit)
    }

    pub fn predict_prob(&self, z: &[f64]) -> f64 {
        self.predict_prob_cols(z, &self.active_dims)
    }

    pub fn predict_prob_keyed(
        &self,
        z: &[f64],
        pred_keys: &[DimKey],
        live_keys: &[DimKey],
    ) -> Option<f64> {
        let cols = self.resolve_dims(pred_keys, live_keys, z.len())?;
        Some(self.predict_prob_cols(z, &cols))
    }

    /// Calibrate `bias` on an empirical `(pos, neg)` sample pair (preserving real class ratio)
    /// to maximize F1 score for rare localized regimes; returns the achieved F1 score.
    pub(crate) fn refine_threshold_f1(
        &mut self,
        pos: &[Vec<f64>],
        neg: &[Vec<f64>],
        d: usize,
    ) -> f64 {
        match self.kind {
            GeoPredKind::Halfspace => {
                let eval = |xs: &[Vec<f64>]| -> Vec<f64> {
                    xs.iter()
                        .filter(|x| x.len() >= d)
                        .map(|x| {
                            -self
                                .active_dims
                                .iter()
                                .enumerate()
                                .map(|(i, &j)| self.lin[i] * x[j])
                                .sum::<f64>()
                        })
                        .collect()
                };
                let (tau, f1) = optimal_f1_threshold(&eval(pos), &eval(neg));
                self.bias = tau;
                f1
            }
            GeoPredKind::SubspaceQuad => {
                let eval = |xs: &[Vec<f64>]| -> Vec<f64> {
                    xs.iter()
                        .filter(|x| x.len() >= d)
                        .map(|x| self.subspace_dist_cols(x, &self.active_dims))
                        .collect()
                };
                if self.sign >= 0.0 {
                    let (tau, f1) = optimal_f1_threshold(&eval(pos), &eval(neg));
                    self.bias = tau;
                    f1
                } else {
                    let eval_neg = |xs: &[Vec<f64>]| -> Vec<f64> {
                        xs.iter()
                            .filter(|x| x.len() >= d)
                            .map(|x| -self.subspace_dist_cols(x, &self.active_dims))
                            .collect()
                    };
                    let (tau, f1) = optimal_f1_threshold(&eval_neg(pos), &eval_neg(neg));
                    self.bias = -tau;
                    f1
                }
            }
            GeoPredKind::DiagBall => {
                let eval = |xs: &[Vec<f64>]| -> Vec<f64> {
                    xs.iter()
                        .filter(|x| x.len() >= d)
                        .map(|x| {
                            let mut qsum = 0.0;
                            for (k, &j) in self.active_dims.iter().enumerate() {
                                qsum += self.quad[k] * x[j] * x[j] + self.lin[k] * x[j];
                            }
                            if self.sign >= 0.0 { qsum } else { -qsum }
                        })
                        .collect()
                };
                let (tau, f1) = optimal_f1_threshold(&eval(pos), &eval(neg));
                self.bias = if self.sign >= 0.0 { tau } else { -tau };
                f1
            }
            GeoPredKind::IsoBall => 0.5,
        }
    }

    pub fn predict_bit(&self, z: &[f64]) -> u8 {
        u8::from(self.predict_prob(z) >= 0.5)
    }

    pub fn predict_bit_keyed(
        &self,
        z: &[f64],
        pred_keys: &[DimKey],
        live_keys: &[DimKey],
    ) -> Option<u8> {
        self.predict_prob_keyed(z, pred_keys, live_keys)
            .map(|p| u8::from(p >= 0.5))
    }

    /// Derive a mutable child version (`v + 1`) from an immutable parent without modifying the parent.
    pub fn derive_child(&self, new_id: HypId, source_action: Option<u16>, flip_sign: bool) -> Self {
        let mut child = self.clone();
        child.id = new_id;
        child.family_id = self.family_id;
        child.version = self.version.saturating_add(1);
        child.parent = Some(self.id);
        child.perm = Perm::Think;
        child.source_action = source_action;
        if flip_sign {
            match child.kind {
                GeoPredKind::Halfspace => {
                    for w in &mut child.lin {
                        *w = -*w;
                    }
                    child.bias = -child.bias;
                }
                GeoPredKind::DiagBall | GeoPredKind::IsoBall | GeoPredKind::SubspaceQuad => {
                    child.sign = -child.sign;
                }
            }
        }
        child.g2_lin.fill(0.0);
        child.g2_quad.fill(0.0);
        child.g2_bias = 0.0;
        child.update_count = 0;
        child.post_promote_updates = 0;
        child.brier_ema = 0.25;
        child.locked = false;
        child
    }

    /// Post-prediction isolated projected AdaGrad step (skipped once version-immutable).
    pub fn update(&mut self, z: &[f64], y: f64, allow_freeze: bool) {
        let cols = self.active_dims.clone();
        self.update_cols(z, &cols, y, allow_freeze);
    }

    /// Semantically keyed AdaGrad step; no-op if locked or if any required latch is dormant.
    pub fn update_keyed(
        &mut self,
        z: &[f64],
        pred_keys: &[DimKey],
        live_keys: &[DimKey],
        y: f64,
        allow_freeze: bool,
    ) {
        if self.locked {
            return;
        }
        let Some(cols) = self.resolve_dims(pred_keys, live_keys, z.len()) else {
            return;
        };
        self.update_cols(z, &cols, y, allow_freeze);
    }

    fn update_cols(&mut self, z: &[f64], cols: &[usize], y: f64, allow_freeze: bool) {
        if self.locked {
            return;
        }
        let p = self.predict_prob_cols(z, cols);
        let err = y - p;
        let loss = err * err;
        self.brier_ema = 0.97 * self.brier_ema + 0.03 * loss;
        match self.kind {
            GeoPredKind::Halfspace => {
                for (k, &j) in cols.iter().enumerate() {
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
                for (k, &j) in cols.iter().enumerate() {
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
                for (k, &j) in cols.iter().enumerate() {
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
            GeoPredKind::SubspaceQuad => {
                let g = self.sign * err;
                let lr = 0.5 * ADAGRAD_LR;
                let m = cols.len();
                let stride = m + 1;
                for r in 0..self.quad.len() {
                    let off = r * stride;
                    if off + stride > self.lin.len() {
                        break;
                    }
                    let mut u = -self.lin[off + m];
                    for (j, &col) in cols.iter().enumerate() {
                        u += self.lin[off + j] * z.get(col).copied().unwrap_or(0.0);
                    }
                    let lam = self.quad[r];
                    let gq = -g * u * u - L2_REG * lam;
                    let gc = 2.0 * g * lam * u;
                    self.g2_quad[r] += gq * gq;
                    self.g2_lin[r] += gc * gc;
                    self.quad[r] = (lam + lr * gq / (self.g2_quad[r] + 1.0).sqrt()).max(0.0);
                    self.lin[off + m] += lr * gc / (self.g2_lin[r] + 1.0).sqrt();
                }
                self.g2_bias += g * g;
                self.bias += lr * g / (self.g2_bias + 1.0).sqrt();
            }
        }
        self.update_count = self.update_count.saturating_add(1);
        if self.perm != Perm::Think {
            self.post_promote_updates = self.post_promote_updates.saturating_add(1);
            let mature = (self.post_promote_updates >= FREEZE_FAST_POST
                && self.brier_ema < FREEZE_FAST_BRIER)
                || (self.post_promote_updates >= FREEZE_SLOW_POST
                    && self.brier_ema < FREEZE_SLOW_BRIER);
            if allow_freeze && mature {
                self.locked = true;
            }
        }
    }
}

/// Class-balanced per-(mode, action) sliding sample ring (`120` positive + `120` negative FIFO)
/// used strictly for offline proposal (`Propose != Validate`). Prevents high on-policy accuracy
/// from evicting minority-class failure examples needed to refine continuous boundaries.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct SampleRing {
    pos: Vec<Vec<f64>>,
    pos_idx: usize,
    neg: Vec<Vec<f64>>,
    neg_idx: usize,
    pub(crate) brier_ema: f64,
}

impl SampleRing {
    pub(crate) fn new() -> Self {
        Self {
            pos: Vec::new(),
            pos_idx: 0,
            neg: Vec::new(),
            neg_idx: 0,
            brier_ema: 0.25,
        }
    }

    pub(crate) fn from_labeled(pos: Vec<Vec<f64>>, neg: Vec<Vec<f64>>) -> Self {
        Self {
            pos,
            pos_idx: 0,
            neg,
            neg_idx: 0,
            brier_ema: 0.25,
        }
    }

    pub(crate) fn push(&mut self, z: &[f64], dim: usize, y: f64, loss: f64) {
        self.brier_ema = 0.97 * self.brier_ema + 0.03 * loss;
        let zv = z[..dim.min(z.len())].to_vec();
        if y >= 0.5 {
            if self.pos.len() < MAX_HALF_BUF {
                self.pos.push(zv);
            } else {
                self.pos[self.pos_idx] = zv;
                self.pos_idx = (self.pos_idx + 1) % MAX_HALF_BUF;
            }
        } else if self.neg.len() < MAX_HALF_BUF {
            self.neg.push(zv);
        } else {
            self.neg[self.neg_idx] = zv;
            self.neg_idx = (self.neg_idx + 1) % MAX_HALF_BUF;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.pos.clear();
        self.pos_idx = 0;
        self.neg.clear();
        self.neg_idx = 0;
        self.brier_ema = 0.25;
    }

    pub(crate) fn len(&self) -> usize {
        self.pos.len() + self.neg.len()
    }

    /// Fraction of ring samples on which two predicates output the same bit.
    pub(crate) fn agreement_rate(
        &self,
        a: &GeoPredicate,
        a_keys: &[DimKey],
        b: &GeoPredicate,
        b_keys: &[DimKey],
        live_keys: &[DimKey],
    ) -> Option<f64> {
        let total = self.len();
        if total < 24 {
            return None;
        }
        let mut same = 0usize;
        let mut valid = 0usize;
        for x in self.pos.iter().chain(self.neg.iter()) {
            let ba = a.predict_bit_keyed(x, a_keys, live_keys)?;
            let bb = b.predict_bit_keyed(x, b_keys, live_keys)?;
            valid += 1;
            if ba == bb {
                same += 1;
            }
        }
        if valid < 24 {
            return None;
        }
        Some(same as f64 / valid as f64)
    }

    /// Offline proposal-time refinement of a derived child predicate on past buffered samples ONLY
    /// (called strictly before prospective validation begins at `n = 0`).
    ///
    /// For a `Halfspace` child, preserves the parent's exact unit subspace direction while
    /// re-centering its threshold analytically to the ring's class midpoint before fine-tuning,
    /// avoiding slow AdaGrad bias drift when the parent's mature weights have large norm.
    pub(crate) fn prefit_child(
        &self,
        child: &mut GeoPredicate,
        child_keys: &[DimKey],
        live_keys: &[DimKey],
        passes: usize,
    ) {
        let saved_updates = child.update_count;
        let recenter_hs = |pred: &mut GeoPredicate, scale: f64| {
            let eval_neg_dots = |xs: &[Vec<f64>]| -> Vec<f64> {
                xs.iter()
                    .filter_map(|x| {
                        let cols = pred.resolve_dims(child_keys, live_keys, x.len())?;
                        let dot: f64 = cols
                            .iter()
                            .zip(pred.lin.iter())
                            .map(|(&j, &wj)| wj * x.get(j).copied().unwrap_or(0.0))
                            .sum();
                        Some(-dot)
                    })
                    .collect()
            };
            let p_dots = eval_neg_dots(&self.pos);
            let n_dots = eval_neg_dots(&self.neg);
            if p_dots.len() >= 4 && n_dots.len() >= 4 {
                pred.bias = optimal_threshold(&p_dots, &n_dots).0;
                if scale != 1.0 {
                    for w in &mut pred.lin {
                        *w *= scale;
                    }
                    pred.bias *= scale;
                }
            }
        };
        if child.kind == GeoPredKind::Halfspace && !child.lin.is_empty() {
            let norm = child.lin.iter().map(|w| w * w).sum::<f64>().sqrt();
            if norm > 1e-6 {
                for w in &mut child.lin {
                    *w /= norm;
                }
                recenter_hs(child, 2.0);
            }
        }
        for _ in 0..passes {
            let m = self.pos.len().max(self.neg.len());
            for i in 0..m {
                if let Some(xp) = self.pos.get(i) {
                    child.update_keyed(xp, child_keys, live_keys, 1.0, false);
                }
                if let Some(xn) = self.neg.get(i) {
                    child.update_keyed(xn, child_keys, live_keys, 0.0, false);
                }
            }
        }
        if child.kind == GeoPredKind::Halfspace && !child.lin.is_empty() {
            recenter_hs(child, 1.0);
        }
        child.update_count = saved_updates;
        child.post_promote_updates = 0;
        child.brier_ema = 0.25;
        child.g2_lin.fill(0.0);
        child.g2_quad.fill(0.0);
        child.g2_bias = 0.0;
    }

    /// Check whether a predicate correlates positively or negatively with `y` on this ring.
    pub(crate) fn needs_polarity_flip(
        &self,
        pred: &GeoPredicate,
        pred_keys: &[DimKey],
        live_keys: &[DimKey],
    ) -> bool {
        let (mut s1, mut n1, mut s0, mut n0) = (0.0, 0.0, 0.0, 0.0);
        for x in &self.pos {
            let Some(bit) = pred.predict_bit_keyed(x, pred_keys, live_keys) else {
                continue;
            };
            if bit == 1 {
                s1 += 1.0;
                n1 += 1.0;
            } else {
                s0 += 1.0;
                n0 += 1.0;
            }
        }
        for x in &self.neg {
            let Some(bit) = pred.predict_bit_keyed(x, pred_keys, live_keys) else {
                continue;
            };
            if bit == 1 {
                n1 += 1.0;
            } else {
                n0 += 1.0;
            }
        }
        n1 >= 4.0 && n0 >= 4.0 && (s1 / n1) < (s0 / n0)
    }

    pub(crate) fn class_stats(
        &self,
        d: usize,
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)> {
        self.class_stats_min(d, MIN_CLASS_BUF)
    }

    pub(crate) fn class_stats_min(
        &self,
        d: usize,
        min_n: f64,
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64)> {
        let (mut m1, mut m0, mut n1, mut n0) = (vec![0.0; d], vec![0.0; d], 0.0, 0.0);
        for x in &self.pos {
            if x.len() < d {
                continue;
            }
            n1 += 1.0;
            for j in 0..d {
                m1[j] += x[j];
            }
        }
        for x in &self.neg {
            if x.len() < d {
                continue;
            }
            n0 += 1.0;
            for j in 0..d {
                m0[j] += x[j];
            }
        }
        if n1 < min_n || n0 < min_n {
            return None;
        }
        for j in 0..d {
            m1[j] /= n1;
            m0[j] /= n0;
        }
        let (mut v1, mut v0) = (vec![0.0; d], vec![0.0; d]);
        for x in &self.pos {
            if x.len() < d {
                continue;
            }
            for j in 0..d {
                let e = x[j] - m1[j];
                v1[j] += e * e;
            }
        }
        for x in &self.neg {
            if x.len() < d {
                continue;
            }
            for j in 0..d {
                let e = x[j] - m0[j];
                v0[j] += e * e;
            }
        }
        for j in 0..d {
            v1[j] = (v1[j] / (n1 - 1.0)).max(1e-4);
            v0[j] = (v0[j] / (n0 - 1.0)).max(1e-4);
        }
        Some((m1, m0, v1, v0, n1, n0))
    }

    pub(crate) fn optimal_halfspace_bias(&self, d: usize, active: &[usize], lin: &[f64]) -> f64 {
        let neg_dots = |xs: &[Vec<f64>]| -> Vec<f64> {
            xs.iter()
                .filter(|x| x.len() >= d)
                .map(|x| {
                    -active
                        .iter()
                        .enumerate()
                        .map(|(i, &j)| lin[i] * x[j])
                        .sum::<f64>()
                })
                .collect()
        };
        optimal_threshold(&neg_dots(&self.pos), &neg_dots(&self.neg)).0
    }

    pub(crate) fn calibrate_halfspace_f1(&self, pred: &mut GeoPredicate, d: usize) {
        let _ = pred.refine_threshold_f1(&self.pos, &self.neg, d);
        if let Some((m1, _, _, _, _, _)) = self.class_stats(d) {
            let mean_pos_score: f64 = pred.bias
                + pred
                    .active_dims
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| pred.lin[i] * m1[j])
                    .sum::<f64>();
            if mean_pos_score > 1e-6 && mean_pos_score < 2.5 {
                let sharp = (3.0 / mean_pos_score.max(0.15)).clamp(1.0, 12.0);
                for w in &mut pred.lin {
                    *w *= sharp;
                }
                pred.bias *= sharp;
            }
        }
    }

    pub(crate) fn class_covariances(
        &self,
        m1: &[f64],
        m0: &[f64],
        d: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        (class_cov(&self.pos, m1, d), class_cov(&self.neg, m0, d))
    }

    pub(crate) fn eval_subspace_dists(
        &self,
        d: usize,
        active: &[usize],
        chosen: &[(Vec<f64>, f64, f64)],
        sign: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let eval_dist = |xs: &[Vec<f64>]| -> Vec<f64> {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                if x.len() < d {
                    continue;
                }
                let mut acc = 0.0;
                for (u, c, lam) in chosen {
                    let mut proj = -*c;
                    for &j in active {
                        proj += u[j] * x[j];
                    }
                    acc += *lam * proj * proj;
                }
                out.push(acc);
            }
            out
        };
        if sign > 0.0 {
            (eval_dist(&self.pos), eval_dist(&self.neg))
        } else {
            (eval_dist(&self.neg), eval_dist(&self.pos))
        }
    }

    pub(crate) fn midpoint_quad_bias(
        &self,
        d: usize,
        active: &[usize],
        quad: &[f64],
        lin: &[f64],
        iso: bool,
    ) -> f64 {
        let eval = |xs: &[Vec<f64>]| -> f64 {
            let (mut s, mut n) = (0.0, 0.0);
            for x in xs {
                if x.len() < d {
                    continue;
                }
                let mut val = 0.0;
                for (i, &j) in active.iter().enumerate() {
                    let q = if iso { quad[0] } else { quad[i] };
                    val += q * x[j] * x[j] + lin[i] * x[j];
                }
                s += val;
                n += 1.0;
            }
            if n > 0.0 { s / n } else { 0.0 }
        };
        0.5 * (eval(&self.pos) + eval(&self.neg))
    }

    pub(crate) fn optimal_quad_bias(
        &self,
        d: usize,
        active: &[usize],
        quad: &[f64],
        lin: &[f64],
        iso: bool,
        sign: f64,
    ) -> f64 {
        let eval = |xs: &[Vec<f64>]| -> Vec<f64> {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                if x.len() < d {
                    continue;
                }
                let mut val = 0.0;
                for (i, &j) in active.iter().enumerate() {
                    let q = if iso { quad[0] } else { quad[i] };
                    val += q * x[j] * x[j] + lin[i] * x[j];
                }
                out.push(val);
            }
            out
        };
        let (in_vals, out_vals) = if sign >= 0.0 {
            (eval(&self.pos), eval(&self.neg))
        } else {
            (eval(&self.neg), eval(&self.pos))
        };
        optimal_threshold(&in_vals, &out_vals).0
    }

    pub(crate) fn fit_ridge_linear(&self, d: usize, ridge: f64) -> RlsAffine {
        let mut rls = RlsAffine::new(d, 1, ridge);
        let pairs = self.pos.len().max(self.neg.len());
        for idx in 0..pairs {
            if let Some(x) = self.pos.get(idx)
                && x.len() >= d
            {
                rls.update(&x[..d], &[1.0]);
            }
            if let Some(x) = self.neg.get(idx)
                && x.len() >= d
            {
                rls.update(&x[..d], &[0.0]);
            }
        }
        rls
    }

    pub(crate) fn ridge_subset_cv_mse(&self, d: usize, dims: &[usize], ridge: f64) -> f64 {
        let k = dims.len();
        let mut sub = vec![0.0; k];
        let pairs = self.pos.len().max(self.neg.len());
        let (mut sq, mut cnt) = (0.0, 0usize);
        for fold in 0..2usize {
            let mut rls = RlsAffine::new(k, 1, ridge);
            for idx in 0..pairs {
                if idx % 2 == fold {
                    continue;
                }
                if let Some(x) = self.pos.get(idx)
                    && x.len() >= d
                {
                    for (i, &j) in dims.iter().enumerate() {
                        sub[i] = x[j];
                    }
                    rls.update(&sub, &[1.0]);
                }
                if let Some(x) = self.neg.get(idx)
                    && x.len() >= d
                {
                    for (i, &j) in dims.iter().enumerate() {
                        sub[i] = x[j];
                    }
                    rls.update(&sub, &[0.0]);
                }
            }
            for (idx, x) in self.pos.iter().enumerate() {
                if idx % 2 == fold && x.len() >= d {
                    for (i, &j) in dims.iter().enumerate() {
                        sub[i] = x[j];
                    }
                    let p = rls.predict(&sub)[0].clamp(0.0, 1.0);
                    sq += (1.0 - p) * (1.0 - p);
                    cnt += 1;
                }
            }
            for (idx, x) in self.neg.iter().enumerate() {
                if idx % 2 == fold && x.len() >= d {
                    for (i, &j) in dims.iter().enumerate() {
                        sub[i] = x[j];
                    }
                    let p = rls.predict(&sub)[0].clamp(0.0, 1.0);
                    sq += p * p;
                    cnt += 1;
                }
            }
        }
        if cnt > 0 { sq / (cnt as f64) } else { 0.25 }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_halfspace(
    ring: &SampleRing,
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
    let t_crit = 2.2 + 0.30 * (d.max(1) as f64).ln();
    let mut active: Vec<usize> = (0..d).filter(|&j| ts[j] >= t_crit).collect();
    let mut rls_fit: Option<RlsAffine> = None;
    // Multivariate suppressor recovery: when at least one dimension separates classes marginally,
    // check via 2-fold CV ridge fit on the buffered ring whether adding correlated suppressor dims
    // (zero marginal gap, e.g. `a + b` paired with `b` for `a > b`) cuts held-out MSE by >= 25%.
    if !active.is_empty() && active.len() < d && d <= 12 && n1 >= 8.0 && n0 >= 8.0 {
        let rls_all = ring.fit_ridge_linear(d, 0.25);
        let contrib: Vec<f64> = (0..d)
            .map(|j| rls_all.col_weight_norm(j) * (0.5 * (v1[j] + v0[j])).sqrt())
            .collect();
        let max_c = active.iter().map(|&j| contrib[j]).fold(0.0f64, f64::max);
        let mut cand_dims = active.clone();
        for (j, &c) in contrib.iter().enumerate() {
            if !cand_dims.contains(&j) && max_c > 0.0 && c >= 0.30 * max_c && c >= 0.15 {
                cand_dims.push(j);
            }
        }
        if cand_dims.len() > active.len() {
            cand_dims.sort_unstable();
            let mse_marg = ring.ridge_subset_cv_mse(d, &active, 0.25);
            let mse_ext = ring.ridge_subset_cv_mse(d, &cand_dims, 0.25);
            if mse_marg > 0.02 && mse_ext <= 0.75 * mse_marg {
                active = cand_dims;
                rls_fit = Some(rls_all);
            }
        }
    }
    if active.is_empty() {
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| ts[b].total_cmp(&ts[a]));
        active = order.into_iter().take(2.min(d)).collect();
        active.sort_unstable();
    }
    let k = active.len();
    let (lin, bias) = if let Some(ref rls) = rls_fit {
        let lin: Vec<f64> = active.iter().map(|&j| 4.0 * rls.w[j]).collect();
        let bias = ring.optimal_halfspace_bias(d, &active, &lin);
        (lin, bias)
    } else {
        let lin: Vec<f64> = active
            .iter()
            .map(|&j| (m1[j] - m0[j]) / (0.5 * (v1[j] + v0[j]) + 1e-4))
            .collect();
        let bias = ring.optimal_halfspace_bias(d, &active, &lin);
        (lin, bias)
    };
    *next_id += 1;
    let id = HypId(*next_id);
    GeoPredicate {
        id,
        family_id: id,
        version: 1,
        parent: None,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_diag_ball(
    ring: &SampleRing,
    d: usize,
    source_action: Option<u16>,
    m1: &[f64],
    m0: &[f64],
    v1: &[f64],
    v0: &[f64],
    next_id: &mut u32,
) -> GeoPredicate {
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
    let (quad, lin, bias) = if k >= 2 {
        // In >= 2D, outer-shell squared distance grows superlinearly with radius, so sparse
        // interiors require class-balanced `optimal_quad_bias` rather than arithmetic midpoint.
        let mut quad: Vec<f64> = active
            .iter()
            .map(|&j| 1.0 / (2.0 * v_in[j] + 0.05 * (v0[j] + v1[j]) + 1e-6))
            .collect();
        let mut lin: Vec<f64> = active
            .iter()
            .enumerate()
            .map(|(i, &j)| -2.0 * quad[i] * m_in[j])
            .collect();
        let mut bias = ring.optimal_quad_bias(d, &active, &quad, &lin, false, sign);
        let mut c_off = 0.0;
        for (i, &j) in active.iter().enumerate() {
            c_off += quad[i] * m_in[j] * m_in[j];
        }
        let radius = (bias + c_off).max(0.20);
        let sharp = (3.0 / radius).clamp(0.8, 4.0);
        for q in &mut quad {
            *q *= sharp;
        }
        for l in &mut lin {
            *l *= sharp;
        }
        bias *= sharp;
        (quad, lin, bias)
    } else {
        let quad: Vec<f64> = active
            .iter()
            .map(|&j| 1.0 / (2.0 * v_in[j] + 0.2))
            .collect();
        let lin: Vec<f64> = active
            .iter()
            .enumerate()
            .map(|(i, &j)| -2.0 * quad[i] * m_in[j])
            .collect();
        let bias = ring.midpoint_quad_bias(d, &active, &quad, &lin, false);
        (quad, lin, bias)
    };
    *next_id += 1;
    let id = HypId(*next_id);
    GeoPredicate {
        id,
        family_id: id,
        version: 1,
        parent: None,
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
pub(crate) fn build_iso_ball(
    ring: &SampleRing,
    d: usize,
    source_action: Option<u16>,
    m1: &[f64],
    m0: &[f64],
    v1: &[f64],
    v0: &[f64],
    next_id: &mut u32,
) -> GeoPredicate {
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
    let bias = ring.optimal_quad_bias(d, &active, &[q], &lin, true, sign);
    *next_id += 1;
    let id = HypId(*next_id);
    GeoPredicate {
        id,
        family_id: id,
        version: 1,
        parent: None,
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

/// Find the threshold `tau` maximizing class-balanced accuracy (`in_vals <= tau` vs `out_vals > tau`)
/// with a slight specificity tie-breaker so sparse interior regions avoid loose false-positive shells.
/// Returns `(tau, best_balanced_accuracy)`.
pub(crate) fn optimal_threshold(in_vals: &[f64], out_vals: &[f64]) -> (f64, f64) {
    if in_vals.is_empty() || out_vals.is_empty() {
        return (0.0, 0.5);
    }
    let mut ins = in_vals.to_vec();
    let mut outs = out_vals.to_vec();
    ins.sort_by(f64::total_cmp);
    outs.sort_by(f64::total_cmp);
    let mut all = Vec::with_capacity(ins.len() + outs.len());
    all.extend_from_slice(&ins);
    all.extend_from_slice(&outs);
    all.sort_by(f64::total_cmp);

    let ni = ins.len() as f64;
    let no = outs.len() as f64;
    let mut best_tau = 0.5 * (ins[ins.len() / 2] + outs[outs.len() / 2]);
    let mut best_score = -1.0f64;
    let mut best_ba = 0.5f64;
    let mut prev = all[0];
    for &cur in all.iter().skip(1) {
        if (cur - prev).abs() <= 1e-12 {
            prev = cur;
            continue;
        }
        let tau = 0.5 * (prev + cur);
        let tp = ins.partition_point(|&v| v <= tau) as f64;
        let fp = outs.partition_point(|&v| v <= tau) as f64;
        let tpr = tp / ni;
        let tnr = 1.0 - fp / no;
        let ba = 0.5 * (tpr + tnr);
        let score = ba + 0.02 * tnr;
        if score > best_score {
            best_score = score;
            best_ba = ba;
            best_tau = tau;
        }
        prev = cur;
    }
    (best_tau, best_ba)
}

/// Find the threshold `tau` maximizing empirical F1 score (`in_vals <= tau` vs `out_vals > tau`)
/// on the actual imbalanced class counts, with a slight precision tie-breaker so rare spatial
/// contact regimes stay pure instead of admitting wide free-space shells.
pub(crate) fn optimal_f1_threshold(in_vals: &[f64], out_vals: &[f64]) -> (f64, f64) {
    if in_vals.is_empty() || out_vals.is_empty() {
        return (0.0, 0.0);
    }
    let mut ins = in_vals.to_vec();
    let mut outs = out_vals.to_vec();
    ins.sort_by(f64::total_cmp);
    outs.sort_by(f64::total_cmp);
    let mut all = Vec::with_capacity(ins.len() + outs.len());
    all.extend_from_slice(&ins);
    all.extend_from_slice(&outs);
    all.sort_by(f64::total_cmp);

    let ni = ins.len() as f64;
    let mut best_tau = ins[ins.len() / 2];
    let mut best_score = -1.0f64;
    let mut best_f1 = 0.0f64;
    let mut prev = all[0];
    for &cur in all.iter().skip(1) {
        if (cur - prev).abs() <= 1e-12 {
            prev = cur;
            continue;
        }
        let tau = 0.5 * (prev + cur);
        let tp = ins.partition_point(|&v| v <= tau) as f64;
        if tp < 2.0 {
            prev = cur;
            continue;
        }
        let fp = outs.partition_point(|&v| v <= tau) as f64;
        let denom = 2.0 * tp + fp + (ni - tp);
        let f1 = if denom > 0.0 { 2.0 * tp / denom } else { 0.0 };
        let prec = tp / (tp + fp).max(1.0);
        let score = f1 + 0.03 * prec;
        if score > best_score {
            best_score = score;
            best_f1 = f1;
            best_tau = tau;
        }
        prev = cur;
    }
    (best_tau, best_f1)
}

/// Deterministic cyclic Jacobi eigendecomposition of an `n x n` real symmetric matrix.
/// Returns `(eigenvalues, eigenvectors_as_columns)` sorted ascending by eigenvalue.
fn jacobi_eigen_sym(mat: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut a = mat.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..24 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= 1e-12 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-11 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let vals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let vecs: Vec<Vec<f64>> = order
        .iter()
        .map(|&col| (0..n).map(|row| v[row * n + col]).collect())
        .collect();
    (vals, vecs)
}

fn class_cov(xs: &[Vec<f64>], mean: &[f64], d: usize) -> Vec<f64> {
    let mut cov = vec![0.0; d * d];
    let mut cnt = 0.0f64;
    for x in xs {
        if x.len() < d {
            continue;
        }
        cnt += 1.0;
        for i in 0..d {
            let di = x[i] - mean[i];
            for j in i..d {
                cov[i * d + j] += di * (x[j] - mean[j]);
            }
        }
    }
    let denom = (cnt - 1.0).max(1.0);
    for i in 0..d {
        for j in i..d {
            let v = cov[i * d + j] / denom;
            cov[i * d + j] = v;
            cov[j * d + i] = v;
        }
    }
    cov
}

/// Propose a unified low-rank quadratic continuous relation `SubspaceQuad`
/// (`D(z) = sum_i lambda_i (w_i^T z - c_i)^2 <= r`) via generalized min-variance subspace
/// extraction on class-balanced covariance (`min_w (w^T Sigma_tight w) / (w^T Sigma_bal w)`).
///
/// When `require_oblique` is true (used in binary `ConceptLibrary` alongside `DiagBall`), only
/// proposes if an oblique/coupled direction genuinely improves tightness over axis-aligned dims.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_subspace_quad(
    ring: &SampleRing,
    d: usize,
    source_action: Option<u16>,
    m1: &[f64],
    m0: &[f64],
    v1: &[f64],
    v0: &[f64],
    require_oblique: bool,
    max_rank: usize,
    next_id: &mut u32,
) -> Option<GeoPredicate> {
    if d < 2 || d > 16 {
        return None;
    }
    let (mut c1, mut c0) = ring.class_covariances(m1, m0, d);
    // 50/50 class-balanced total covariance (invariant to 4% vs 50% positive class rate).
    let mut c_bal = vec![0.0; d * d];
    let mut trace = 0.0f64;
    for i in 0..d {
        let dm_i = m1[i] - m0[i];
        for j in 0..d {
            let dm_j = m1[j] - m0[j];
            c_bal[i * d + j] = 0.5 * (c1[i * d + j] + c0[i * d + j]) + 0.25 * dm_i * dm_j;
        }
        trace += c_bal[i * d + i].max(0.0);
    }
    let reg = (1e-4 * (trace / d as f64)).max(1e-6);
    // Add identical isotropic regularization to numerator and denominator so constant/uninformative
    // dimensions sit at generalized eigenvalue `reg / reg = 1.0` instead of spurious `0.0`.
    for i in 0..d {
        c_bal[i * d + i] += reg;
        c1[i * d + i] += reg;
        c0[i * d + i] += reg;
    }
    let (bal_vals, bal_vecs) = jacobi_eigen_sym(&c_bal, d);
    // Whitening matrix W = Sigma_bal^{-1/2}
    let mut whiten = vec![0.0; d * d];
    for r in 0..d {
        let inv_s = 1.0 / bal_vals[r].max(reg).sqrt();
        for i in 0..d {
            for j in 0..d {
                whiten[i * d + j] += inv_s * bal_vecs[r][i] * bal_vecs[r][j];
            }
        }
    }

    let solve_for = |cov_t: &[f64]| -> (Vec<f64>, Vec<Vec<f64>>) {
        let mut tmp = vec![0.0; d * d];
        for i in 0..d {
            for k in 0..d {
                let wik = whiten[i * d + k];
                if wik.abs() <= 1e-15 {
                    continue;
                }
                for j in 0..d {
                    tmp[i * d + j] += wik * cov_t[k * d + j];
                }
            }
        }
        let mut m = vec![0.0; d * d];
        for i in 0..d {
            for j in i..d {
                let mut acc = 0.0;
                for k in 0..d {
                    acc += tmp[i * d + k] * whiten[k * d + j];
                }
                m[i * d + j] = acc;
                m[j * d + i] = acc;
            }
        }
        jacobi_eigen_sym(&m, d)
    };

    let (ev1, evec1) = solve_for(&c1);
    let (ev0, evec0) = solve_for(&c0);
    let (sign, eig_vals, eig_vecs, m_tight, cov_tight) = if ev1[0] <= ev0[0] {
        (1.0, ev1, evec1, m1, &c1)
    } else {
        (-1.0, ev0, evec0, m0, &c0)
    };
    if eig_vals[0] >= 0.65 {
        return None;
    }

    // Check whether an oblique/coupled direction genuinely beats single-axis tightening.
    let mut min_axis_gamma = f64::INFINITY;
    for j in 0..d {
        let vt = if sign > 0.0 { v1[j] } else { v0[j] };
        let vb = c_bal[j * d + j].max(reg);
        min_axis_gamma = min_axis_gamma.min(vt / vb);
    }
    let mut cands: Vec<(Vec<f64>, f64, f64, usize, f64, f64)> = Vec::new();
    for r in 0..max_rank.min(d) {
        if eig_vals[r] >= 0.60 {
            break;
        }
        // Map whitened eigenvector back to original coordinate space: u = W * v
        let mut u = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                u[i] += whiten[i * d + j] * eig_vecs[r][j];
            }
        }
        let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            continue;
        }
        for ui in &mut u {
            *ui /= norm;
        }
        let sds: Vec<f64> = (0..d).map(|j| c_bal[j * d + j].max(reg).sqrt()).collect();
        let max_contrib = u
            .iter()
            .zip(sds.iter())
            .map(|(ui, si)| ui.abs() * si)
            .fold(0.0f64, f64::max);
        let mut nnz = 0usize;
        for (ui, si) in u.iter_mut().zip(sds.iter()) {
            if ui.abs() * si < 0.16 * max_contrib {
                *ui = 0.0;
            } else {
                nnz += 1;
            }
        }
        let norm2 = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm2 <= 1e-12 {
            continue;
        }
        for ui in &mut u {
            *ui /= norm2;
        }
        let mut var_t = 0.0;
        let mut var_b = 0.0;
        for i in 0..d {
            if u[i] == 0.0 {
                continue;
            }
            for j in 0..d {
                if u[j] == 0.0 {
                    continue;
                }
                var_t += u[i] * cov_tight[i * d + j] * u[j];
                var_b += u[i] * c_bal[i * d + j] * u[j];
            }
        }
        let center: f64 = u.iter().zip(m_tight.iter()).map(|(a, b)| a * b).sum();
        let lam = 1.0 / (var_t.max(0.01 * var_b.max(1e-6)) + 1e-6);
        let gamma_u = var_t / var_b.max(reg);
        cands.push((u, center, lam, nnz, eig_vals[r], gamma_u));
    }
    if cands.is_empty() {
        return None;
    }

    // Parsimonious greedy rank selection on class-balanced separation accuracy:
    // pick the best rank-1 eigenvector first, then add extra ranks only if they
    // genuinely improve balanced accuracy over the lower-rank subspace.
    let all_dims: Vec<usize> = (0..d).collect();
    let has_genuinely_oblique = cands
        .iter()
        .any(|(_, _, _, nnz, _, gu)| *nnz >= 2 && *gu < 0.85 * min_axis_gamma);
    if require_oblique && !has_genuinely_oblique && eig_vals[0] >= 0.75 * min_axis_gamma {
        return None;
    }
    let mut best_first: Option<(usize, f64)> = None;
    for (idx, (u, c, lam, nnz, _, gu)) in cands.iter().enumerate() {
        if require_oblique && has_genuinely_oblique && (*nnz < 2 || *gu >= 0.85 * min_axis_gamma) {
            continue;
        }
        let single = [(u.clone(), *c, *lam)];
        let (in_v, out_v) = ring.eval_subspace_dists(d, &all_dims, &single, sign);
        let ba = optimal_threshold(&in_v, &out_v).1;
        if best_first.is_none_or(|(_, b)| ba > b + 1e-9) {
            best_first = Some((idx, ba));
        }
    }
    let (first_idx, mut cur_ba) = best_first?;
    let mut used = vec![false; cands.len()];
    used[first_idx] = true;
    let mut chosen: Vec<(Vec<f64>, f64, f64)> = vec![(
        cands[first_idx].0.clone(),
        cands[first_idx].1,
        cands[first_idx].2,
    )];
    let mut has_oblique = cands[first_idx].3 >= 2 && cands[first_idx].5 < 0.85 * min_axis_gamma;
    loop {
        let mut best_add: Option<(usize, f64)> = None;
        for (idx, (u, c, lam, _, ev, _)) in cands.iter().enumerate() {
            if used[idx] || *ev >= 0.45 {
                continue;
            }
            let mut trial = chosen.clone();
            trial.push((u.clone(), *c, *lam));
            let (in_v, out_v) = ring.eval_subspace_dists(d, &all_dims, &trial, sign);
            let ba = optimal_threshold(&in_v, &out_v).1;
            if best_add.is_none_or(|(_, b)| ba > b + 1e-9) {
                best_add = Some((idx, ba));
            }
        }
        let Some((add_idx, trial_ba)) = best_add else {
            break;
        };
        let err_prev = (1.0 - cur_ba).max(0.0);
        let err_next = (1.0 - trial_ba).max(0.0);
        let improves = trial_ba >= cur_ba + 0.03
            || (err_prev > 0.01 && err_next <= 0.55 * err_prev && trial_ba >= cur_ba + 0.015);
        if !improves {
            break;
        }
        used[add_idx] = true;
        cur_ba = trial_ba;
        chosen.push((cands[add_idx].0.clone(), cands[add_idx].1, cands[add_idx].2));
        if cands[add_idx].3 >= 2 && cands[add_idx].5 < 0.85 * min_axis_gamma {
            has_oblique = true;
        }
    }
    if require_oblique && !has_oblique && eig_vals[0] >= 0.75 * min_axis_gamma {
        return None;
    }

    // Keep only coordinate dimensions actually referenced by at least one subspace vector.
    let active: Vec<usize> = (0..d)
        .filter(|&j| chosen.iter().any(|(u, _, _)| u[j] != 0.0))
        .collect();
    if active.is_empty() {
        return None;
    }
    let m = active.len();
    let (in_vals, out_vals) = ring.eval_subspace_dists(d, &active, &chosen, sign);
    let (tau, bal_acc) = optimal_threshold(&in_vals, &out_vals);
    if bal_acc < 0.62 {
        return None;
    }
    let mut in_sorted = in_vals;
    in_sorted.sort_by(f64::total_cmp);
    let p50_in = in_sorted[in_sorted.len() / 2];
    let margin = (tau - p50_in).max(0.20 * tau.max(0.15));
    let sharp = (2.8 / margin).clamp(0.35, 8.0);

    let k = chosen.len();
    let mut lin = Vec::with_capacity(k * (m + 1));
    let mut quad = Vec::with_capacity(k);
    for (u, c, lam) in chosen {
        for &j in &active {
            lin.push(u[j]);
        }
        lin.push(c);
        quad.push(lam * sharp);
    }
    let bias = tau * sharp;

    *next_id += 1;
    let id = HypId(*next_id);
    Some(GeoPredicate {
        id,
        family_id: id,
        version: 1,
        parent: None,
        kind: GeoPredKind::SubspaceQuad,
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
    })
}
