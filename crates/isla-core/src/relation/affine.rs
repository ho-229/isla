//! Isolated Recursive Least Squares (RLS) affine relations and gated continuous latches.
//!
//! Each `RlsAffine` owns strictly private parameters `(w, p_mat)` with zero cross-hypothesis
//! gradient coupling, enabling exact out-of-range extrapolation, read-only composition,
//! and localized revocation.

use serde::{Deserialize, Serialize};

/// Specification of a gated continuous working-memory latch.
///
/// When `disc_obs[disc_idx] == polarity`, copies `cont_obs[cont_idx]` into the slot
/// and holds it across silent/distractor steps until the next trigger or episode reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatchSpec {
    pub disc_idx: usize,
    pub polarity: u8,
    pub cont_idx: usize,
}

impl LatchSpec {
    pub fn matches(&self, disc: &[u8]) -> bool {
        disc.get(self.disc_idx).copied().unwrap_or(0) == self.polarity
    }

    pub fn extract(&self, cont: &[f64]) -> f64 {
        cont.get(self.cont_idx).copied().unwrap_or(0.0)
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
#[derive(Clone, Debug, Serialize, Deserialize)]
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
