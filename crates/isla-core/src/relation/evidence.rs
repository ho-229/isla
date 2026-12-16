//! Scale-invariant prequential evidence testing, hypothesis identity/versioning,
//! permissions, and localized scale-normalized surprise monitoring.

use serde::{Deserialize, Serialize};

/// Minimum prospective observations required before a shadow hypothesis can promote.
pub const MIN_PROSP_N: u32 = 32;
/// Studentized paired lower-confidence-bound z-threshold (two-sided p < 1e-3).
pub const Z_CRIT: f64 = 3.29;
/// Minimum relative cumulative loss reduction (`sum_cand / sum_base <= 1 - REL_GAIN`).
pub const REL_GAIN: f64 = 0.15;

/// Stable monotonic identifier for an addressable relational hypothesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HypId(pub u32);

/// Explicit dependency on a specific version of another hypothesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dep {
    pub id: HypId,
    pub version: u32,
}

/// Three-tier epistemic & behavioral permission levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Perm {
    Think,
    Predict,
    Act,
}

/// Strictly one-step-ahead (prequential) paired loss comparator.
///
/// Compares a candidate predictor against a baseline on identical prospective steps
/// (`d_t = base_loss_t - cand_loss_t`), enforcing scale-invariant acceptance via
/// studentized t-LCB and relative cumulative loss reduction.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PrequentialTest {
    pub n: u32,
    pub mean_d: f64,
    pub m2_d: f64,
    pub sum_cand: f64,
    pub sum_base: f64,
}

impl PrequentialTest {
    pub fn record(&mut self, cand_loss: f64, base_loss: f64) {
        let cl = cand_loss.max(0.0);
        let bl = base_loss.max(0.0);
        let d = bl - cl;
        self.n = self.n.saturating_add(1);
        let delta = d - self.mean_d;
        self.mean_d += delta / f64::from(self.n);
        let delta2 = d - self.mean_d;
        self.m2_d += delta * delta2;
        self.sum_cand += cl;
        self.sum_base += bl;
    }

    pub fn t_stat(&self) -> f64 {
        if self.n < 2 {
            return 0.0;
        }
        let nf = f64::from(self.n);
        let var = (self.m2_d / (nf - 1.0)).max(0.0);
        let se = (var / nf).sqrt();
        if se <= 1e-12 {
            if self.mean_d > 1e-9 { 100.0 } else { 0.0 }
        } else {
            self.mean_d / se
        }
    }

    pub fn rel_reduction(&self) -> f64 {
        if self.sum_base <= 1e-9 {
            return 0.0;
        }
        (self.sum_base - self.sum_cand) / self.sum_base
    }

    /// True iff candidate achieves statistically significant, scale-invariant loss reduction.
    pub fn wins(&self, min_n: u32, rel_gain: f64) -> bool {
        self.wins_scaled(min_n, rel_gain, 1e-4)
    }

    /// Scale-aware variant enforcing `sum_base > min_base_per_step * n`.
    pub fn wins_scaled(&self, min_n: u32, rel_gain: f64, min_base_per_step: f64) -> bool {
        self.n >= min_n
            && self.sum_base > min_base_per_step * f64::from(self.n)
            && self.mean_d > 1e-4
            && self.t_stat() >= Z_CRIT
            && self.rel_reduction() >= rel_gain
    }

    /// True iff candidate is clearly failing relative to baseline after enough samples.
    pub fn clearly_loses(&self, min_n: u32) -> bool {
        self.n >= min_n && (self.mean_d <= 0.0 || self.t_stat() < 0.5)
    }
}

/// Running scalar target variance tracker (for scale normalization).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ScalarScale {
    pub n: u64,
    pub mean: f64,
    pub m2: f64,
}

impl ScalarScale {
    pub fn update(&mut self, y: f64) {
        self.n = self.n.saturating_add(1);
        let d = y - self.mean;
        self.mean += d / (self.n as f64);
        self.m2 += d * (y - self.mean);
    }

    pub fn var(&self) -> f64 {
        if self.n < 2 {
            1.0
        } else {
            (self.m2 / ((self.n - 1) as f64)).max(1e-6)
        }
    }
}

/// Per-hypothesis localized prequential contradiction detector.
///
/// Tracks healthy baseline MSE and triggers localized revocation on persistent
/// high-magnitude residual spikes without disturbing unrelated hypotheses.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurpriseMonitor {
    pub n_healthy: u32,
    pub healthy_mse: f64,
    pub cusum: f64,
    pub revocations: u32,
}

impl Default for SurpriseMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl SurpriseMonitor {
    pub fn new() -> Self {
        Self {
            n_healthy: 0,
            healthy_mse: 0.0,
            cusum: 0.0,
            revocations: 0,
        }
    }

    pub fn reset_after_revoke(&mut self) {
        self.n_healthy = 0;
        self.healthy_mse = 0.0;
        self.cusum = 0.0;
        self.revocations = self.revocations.saturating_add(1);
    }

    /// Update with prequential squared error `err_sq` and global target scale `scale_var`.
    /// Returns `true` iff persistent contradiction triggers localized revocation.
    pub fn observe(&mut self, err_sq: f64, scale_var: f64) -> bool {
        let floor = 0.01 * scale_var.max(1e-4) + 1e-4;
        if self.n_healthy < 20 {
            self.n_healthy += 1;
            let a = 1.0 / f64::from(self.n_healthy);
            self.healthy_mse = (1.0 - a) * self.healthy_mse + a * err_sq;
            return false;
        }
        let ref_mse = self.healthy_mse.max(floor);
        if err_sq > 6.0 * ref_mse {
            let excess = (err_sq / ref_mse).min(20.0) - 3.0;
            self.cusum = (self.cusum + excess.max(1.0)).min(100.0);
        } else {
            self.healthy_mse = 0.96 * self.healthy_mse + 0.04 * err_sq;
            self.cusum = (self.cusum - 1.5).max(0.0);
        }
        self.cusum >= 12.0
    }
}

/// Exponentially weighted per-(state, action) outcome statistics with visit-gated decay.
///
/// Decay occurs ONLY when `(q, a)` is actually executed, preventing on-policy
/// dominance of another action from erasing counterfactual evidence about `a`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ActionOutcomeStats {
    pub n_total: u64,
    pub n_eff: f64,
    pub mean: f64,
    pub var: f64,
}

impl ActionOutcomeStats {
    pub const GAMMA: f64 = 0.97;

    pub fn update(&mut self, y: f64) {
        self.n_total = self.n_total.saturating_add(1);
        let n_prev = self.n_eff * Self::GAMMA;
        let n_new = n_prev + 1.0;
        let d = y - self.mean;
        let mean_new = self.mean + d / n_new;
        let d2 = y - mean_new;
        self.var = (self.var * n_prev + d * d2) / n_new;
        self.mean = mean_new;
        self.n_eff = n_new;
    }

    pub fn se(&self) -> f64 {
        if self.n_eff <= 1.0 {
            1.0
        } else {
            (self.var.max(1e-4) / self.n_eff).sqrt()
        }
    }
}

/// Three-state interventional equivalence classification between two discrete modes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum EquivState {
    Distinguishable { action: u16, gap: f64 },
    Unknown { probe_state: u8, probe_action: u16 },
    TentativelyEquivalent,
}

/// Validated or shadow action-permutation symmetry hypothesis between two modes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SymmetryHyp {
    pub id: HypId,
    pub state_a: u8,
    pub state_b: u8,
    /// `perm[a]` gives the aligned action in `state_a` corresponding to action `a` in `state_b`.
    pub perm: Vec<u16>,
    /// Matched-age action-agnostic marginal mean baseline in `state_b`.
    pub base_n: u64,
    pub base_sum: f64,
    pub vs_marginal: PrequentialTest,
    pub vs_identity: PrequentialTest,
    pub perm_tier: Perm,
}
