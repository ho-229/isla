//! Isolated Recursive Least Squares (RLS) affine relations and gated continuous latches.
//!
//! Each `RlsAffine` owns strictly private parameters `(w, p_mat)` with zero cross-hypothesis
//! gradient coupling, enabling exact out-of-range extrapolation, read-only composition,
//! and localized revocation.

use super::evidence::HypId;
use serde::{Deserialize, Serialize};

/// Input source read by a gated recurrent state node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateInput {
    /// Raw continuous observation channel `cont_obs[idx]`.
    Raw(usize),
    /// Previous-tick raw continuous observation channel `prev_cont[idx]` (`0.0` at episode start).
    PrevRaw(usize),
    /// Previous-tick value of an existing active state node (stable `HypId`, compositional).
    PrevState(HypId),
    /// Constant unit impulse `1.0` (enables trigger counting / elapsed-event tracking).
    Unit,
    /// Categorical efference copy of the previous executed action (`one_hot(prev_act)` of width
    /// `num_actions`, all zeros when `prev_act.is_none()`).
    PrevAct,
}

/// Update trigger gating when a recurrent state node writes its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateTrigger {
    /// Update when discrete observation channel `disc[idx] == polarity`.
    Disc { idx: usize, polarity: u8 },
    /// Unconditional every-step update (shift register / temporal lag / step integration).
    EveryStep,
}

impl StateTrigger {
    pub fn matches(self, disc: &[u8]) -> bool {
        match self {
            Self::Disc { idx, polarity } => disc.get(idx).copied().unwrap_or(0) == polarity,
            Self::EveryStep => true,
        }
    }
}

/// Update operator executed when the state node's trigger condition holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateMode {
    /// Overwrite: `s_t = u_t` when triggered, else `s_{t-1}` (recovers Latch & Shift chains).
    Assign,
    /// Integration: `s_t = s_{t-1} + u_t` when triggered, else `s_{t-1}`.
    Accumulate,
}

/// Unified gated linear recurrent state node specification (subsumes overwrite latches and
/// multi-column categorical efference-copy shift registers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StateSpec {
    pub trigger: StateTrigger,
    pub input: StateInput,
    pub mode: StateMode,
}

impl StateSpec {
    pub fn latch(disc_idx: usize, polarity: u8, cont_idx: usize) -> Self {
        Self {
            trigger: StateTrigger::Disc {
                idx: disc_idx,
                polarity,
            },
            input: StateInput::Raw(cont_idx),
            mode: StateMode::Assign,
        }
    }

    pub fn every_step(input: StateInput, mode: StateMode) -> Self {
        Self {
            trigger: StateTrigger::EveryStep,
            input,
            mode,
        }
    }

    pub fn matches(&self, disc: &[u8]) -> bool {
        self.trigger.matches(disc)
    }

    /// Synchronous state transition writing into `out` (length == node column width), reading
    /// `cur_val`, raw `cont`, `prev_cont`, `disc`, `prev_act`, and pre-tick active values
    /// `(prev_ids, prev_ranges, prev_vals)`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_step_vec(
        &self,
        cur_val: &[f64],
        cont: &[f64],
        prev_cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        prev_ids: &[HypId],
        prev_ranges: &[std::ops::Range<usize>],
        prev_vals: &[f64],
    ) -> Vec<f64> {
        let w = cur_val.len().max(1);
        if !self.matches(disc) {
            return cur_val.to_vec();
        }
        let u: Vec<f64> = match self.input {
            StateInput::Raw(j) => vec![cont.get(j).copied().unwrap_or(0.0)],
            StateInput::PrevRaw(j) => vec![
                prev_cont
                    .get(j)
                    .copied()
                    .unwrap_or_else(|| cont.get(j).copied().unwrap_or(0.0)),
            ],
            StateInput::PrevState(src_id) => prev_ids
                .iter()
                .position(|&id| id == src_id)
                .and_then(|idx| prev_ranges.get(idx))
                .and_then(|r| prev_vals.get(r.clone()))
                .map_or_else(|| vec![0.0; w], <[f64]>::to_vec),
            StateInput::Unit => vec![1.0],
            StateInput::PrevAct => {
                let mut v = vec![0.0; w];
                if let Some(a) = prev_act {
                    let ai = usize::from(a);
                    if ai < w {
                        v[ai] = 1.0;
                    }
                }
                v
            }
        };
        match self.mode {
            StateMode::Assign => u,
            StateMode::Accumulate => cur_val
                .iter()
                .zip(u.iter())
                .map(|(&c, &du)| (c + du).clamp(-1e6, 1e6))
                .collect(),
        }
    }

    /// Canonical simplicity rank for tie-breaking equally accurate candidates (lower is simpler).
    pub fn mdl_rank(&self) -> u8 {
        match (self.mode, self.input) {
            (StateMode::Assign, StateInput::Raw(_) | StateInput::PrevRaw(_)) => 0,
            (StateMode::Assign, StateInput::PrevAct) => 0,
            (StateMode::Accumulate, StateInput::Raw(_) | StateInput::PrevRaw(_)) => 1,
            (StateMode::Accumulate, StateInput::Unit) => 2,
            (StateMode::Assign, StateInput::PrevState(_)) => 3,
            (StateMode::Accumulate, StateInput::PrevState(_)) => 4,
            (StateMode::Accumulate, StateInput::PrevAct) => 4,
            (StateMode::Assign, StateInput::Unit) => 5,
        }
    }

    pub fn depends_on_state(&self, id: HypId) -> bool {
        matches!(self.input, StateInput::PrevState(src) if src == id)
    }
}

/// Private ridge-regularized online Recursive Least Squares affine relation:
/// `y_hat = W * z + b` where `z ∈ R^{in_dim}`, `y_hat ∈ R^{out_dim}`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RlsAffine {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `(out_dim) x (in_dim + 1)`, bias in the last column.
    pub w: Vec<f64>,
    /// Symmetric inverse-covariance `(in_dim + 1) x (in_dim + 1)`.
    pub p_mat: Vec<f64>,
    pub n: u64,
    pub sum_y: Vec<f64>,
}

impl RlsAffine {
    pub fn new(in_dim: usize, out_dim: usize, ridge: f64) -> Self {
        let p = in_dim + 1;
        let mut p_mat = vec![0.0; p * p];
        let inv = 1.0 / ridge.max(1e-6);
        for i in 0..p {
            p_mat[i * p + i] = inv;
        }
        Self {
            in_dim,
            out_dim,
            w: vec![0.0; out_dim * p],
            p_mat,
            n: 0,
            sum_y: vec![0.0; out_dim],
        }
    }

    /// Read-only prequential prediction on `z` (length `in_dim`).
    pub fn predict(&self, z: &[f64]) -> Vec<f64> {
        let p = self.in_dim + 1;
        if self.n < (p as u64) + 2 {
            let denom = (self.n.max(1)) as f64;
            return self.sum_y.iter().map(|&s| s / denom).collect();
        }
        let mut out = vec![0.0; self.out_dim];
        for (o, val) in out.iter_mut().enumerate() {
            let row = &self.w[o * p..(o + 1) * p];
            let mut acc = row[self.in_dim];
            for (j, &zj) in z.iter().take(self.in_dim).enumerate() {
                acc += row[j] * zj;
            }
            *val = acc;
        }
        out
    }

    /// Strictly post-prediction Sherman-Morrison RLS update on `(z, target)`.
    pub fn update(&mut self, z: &[f64], target: &[f64]) {
        let p = self.in_dim + 1;
        let mut phi = vec![0.0; p];
        for (j, &zj) in z.iter().take(self.in_dim).enumerate() {
            phi[j] = zj;
        }
        phi[self.in_dim] = 1.0;

        let mut p_phi = vec![0.0; p];
        for i in 0..p {
            let mut s = 0.0;
            let row = &self.p_mat[i * p..(i + 1) * p];
            for j in 0..p {
                s += row[j] * phi[j];
            }
            p_phi[i] = s;
        }
        let mut denom = 1.0;
        for i in 0..p {
            denom += phi[i] * p_phi[i];
        }
        if !denom.is_finite() || denom <= 1e-12 {
            return;
        }
        let k: Vec<f64> = p_phi.iter().map(|&v| v / denom).collect();

        for (o, &yt) in target.iter().take(self.out_dim).enumerate() {
            let row = &mut self.w[o * p..(o + 1) * p];
            let mut pred = 0.0;
            for j in 0..p {
                pred += row[j] * phi[j];
            }
            let err = yt - pred;
            for j in 0..p {
                row[j] += k[j] * err;
            }
            self.sum_y[o] += yt;
        }

        for i in 0..p {
            let ki = k[i];
            for j in 0..p {
                self.p_mat[i * p + j] -= ki * p_phi[j];
            }
        }
        for i in 0..p {
            for j in (i + 1)..p {
                let avg = 0.5 * (self.p_mat[i * p + j] + self.p_mat[j * p + i]);
                self.p_mat[i * p + j] = avg;
                self.p_mat[j * p + i] = avg;
            }
            if self.p_mat[i * p + i] < 1e-12 {
                self.p_mat[i * p + i] = 1e-12;
            }
        }
        self.n = self.n.saturating_add(1);
    }

    /// Maximum absolute weight magnitude on input column `col < in_dim` across outputs.
    pub fn col_weight_norm(&self, col: usize) -> f64 {
        if col >= self.in_dim {
            return 0.0;
        }
        let p = self.in_dim + 1;
        let mut best = 0.0f64;
        for o in 0..self.out_dim {
            best = best.max(self.w[o * p + col].abs());
        }
        best
    }

    /// Exact Schur-complement column deletion (`drop_j < in_dim`):
    /// computes the exact RLS weights and inverse-covariance for the remaining columns
    /// `(X_{\setminus j}^T X_{\setminus j} + \lambda I)^{-1}` without retraining.
    pub fn drop_col(&self, drop_j: usize) -> Self {
        assert!(drop_j < self.in_dim, "drop_col index out of bounds");
        let old_p = self.in_dim + 1;
        let new_in = self.in_dim - 1;
        let new_p = new_in + 1;
        let keep: Vec<usize> = (0..old_p).filter(|&i| i != drop_j).collect();
        let p_bb = self.p_mat[drop_j * old_p + drop_j].max(1e-12);
        let mut new_w = vec![0.0; self.out_dim * new_p];
        for o in 0..self.out_dim {
            let wb = self.w[o * old_p + drop_j];
            for (ni, &oi) in keep.iter().enumerate() {
                let p_ib = self.p_mat[oi * old_p + drop_j];
                new_w[o * new_p + ni] = self.w[o * old_p + oi] - (wb / p_bb) * p_ib;
            }
        }
        let mut new_p_mat = vec![0.0; new_p * new_p];
        for (ni, &oi) in keep.iter().enumerate() {
            let p_ib = self.p_mat[oi * old_p + drop_j];
            for (nj, &oj) in keep.iter().enumerate() {
                let p_bj = self.p_mat[drop_j * old_p + oj];
                new_p_mat[ni * new_p + nj] = self.p_mat[oi * old_p + oj] - (p_ib * p_bj) / p_bb;
            }
        }
        for i in 0..new_p {
            for j in (i + 1)..new_p {
                let avg = 0.5 * (new_p_mat[i * new_p + j] + new_p_mat[j * new_p + i]);
                new_p_mat[i * new_p + j] = avg;
                new_p_mat[j * new_p + i] = avg;
            }
            if new_p_mat[i * new_p + i] < 1e-12 {
                new_p_mat[i * new_p + i] = 1e-12;
            }
        }
        Self {
            in_dim: new_in,
            out_dim: self.out_dim,
            w: new_w,
            p_mat: new_p_mat,
            n: self.n,
            sum_y: self.sum_y.clone(),
        }
    }
}

/// Simple constant running-mean continuous vector baseline (matched-age reference).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MeanVecBaseline {
    pub n: u64,
    pub sum: Vec<f64>,
}

impl MeanVecBaseline {
    pub fn new(out_dim: usize) -> Self {
        Self {
            n: 0,
            sum: vec![0.0; out_dim],
        }
    }

    pub fn predict(&self) -> Vec<f64> {
        let d = self.n.max(1) as f64;
        self.sum.iter().map(|&s| s / d).collect()
    }

    pub fn update(&mut self, y: &[f64]) {
        self.n = self.n.saturating_add(1);
        for (s, &yt) in self.sum.iter_mut().zip(y.iter()) {
            *s += yt;
        }
    }
}

/// Squared L2 error between predicted and true vectors (mean per output dimension).
pub fn vec_mse(pred: &[f64], target: &[f64]) -> f64 {
    let d = pred.len().min(target.len()).max(1);
    let sum: f64 = pred
        .iter()
        .zip(target.iter())
        .map(|(a, b)| {
            let e = a - b;
            e * e
        })
        .sum();
    sum / (d as f64)
}
