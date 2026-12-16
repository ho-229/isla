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
                GeoPredKind::DiagBall | GeoPredKind::IsoBall => {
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
        if child.kind == GeoPredKind::Halfspace && !child.lin.is_empty() {
            let norm = child.lin.iter().map(|w| w * w).sum::<f64>().sqrt();
            if norm > 1e-6 {
                for w in &mut child.lin {
                    *w /= norm;
                }
                let (mut s1, mut n1, mut s0, mut n0) = (0.0, 0.0, 0.0, 0.0);
                for x in &self.pos {
                    if let Some(cols) = child.resolve_dims(child_keys, live_keys, x.len()) {
                        let dot: f64 = cols
                            .iter()
                            .zip(child.lin.iter())
                            .map(|(&j, &wj)| wj * x.get(j).copied().unwrap_or(0.0))
                            .sum();
                        s1 += dot;
                        n1 += 1.0;
                    }
                }
                for x in &self.neg {
                    if let Some(cols) = child.resolve_dims(child_keys, live_keys, x.len()) {
                        let dot: f64 = cols
                            .iter()
                            .zip(child.lin.iter())
                            .map(|(&j, &wj)| wj * x.get(j).copied().unwrap_or(0.0))
                            .sum();
                        s0 += dot;
                        n0 += 1.0;
                    }
                }
                if n1 >= 4.0 && n0 >= 4.0 {
                    let mid = 0.5 * (s1 / n1 + s0 / n0);
                    child.bias = -mid;
                    for w in &mut child.lin {
                        *w *= 2.0;
                    }
                    child.bias *= 2.0;
                }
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
        if n1 < MIN_CLASS_BUF || n0 < MIN_CLASS_BUF {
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

    pub(crate) fn midpoint_quad_bias(
        &self,
        d: usize,
        active: &[usize],
        quad: &[f64],
        lin: &[f64],
        iso: bool,
    ) -> f64 {
        let (mut s1, mut n1, mut s0, mut n0) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for x in &self.pos {
            if x.len() < d {
                continue;
            }
            let mut val = 0.0;
            for (i, &j) in active.iter().enumerate() {
                let q = if iso { quad[0] } else { quad[i] };
                val += q * x[j] * x[j] + lin[i] * x[j];
            }
            s1 += val;
            n1 += 1.0;
        }
        for x in &self.neg {
            if x.len() < d {
                continue;
            }
            let mut val = 0.0;
            for (i, &j) in active.iter().enumerate() {
                let q = if iso { quad[0] } else { quad[i] };
                val += q * x[j] * x[j] + lin[i] * x[j];
            }
            s0 += val;
            n0 += 1.0;
        }
        0.5 * (s1 / n1.max(1.0) + s0 / n0.max(1.0))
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
        let bias = 4.0 * (rls.w[d] - 0.5);
        (lin, bias)
    } else {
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
    let bias = ring.midpoint_quad_bias(d, &active, &[q], &lin, true);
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
