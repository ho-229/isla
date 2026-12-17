//! Scale-invariant prequential evidence testing, hypothesis identity/versioning,
//! permissions, localized surprise monitoring, and two-track (fast discounted +
//! slow unbounded stationary) outcome statistics for four-state equivalence.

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

/// Semantically stable continuous workspace coordinate identifier.
/// Prevents silent dimension-index drift when active latches hibernate or rotate slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DimKey {
    Raw(usize),
    Latch(HypId),
    /// Column `k` of a multi-column state node (e.g. categorical `PrevAct` efference copy).
    LatchCol(HypId, u16),
}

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
/// Enforces true scale-invariant acceptance (no absolute `mean_d` floor) via studentized
/// t-LCB and relative cumulative loss reduction.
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

    pub fn se(&self) -> f64 {
        if self.n < 2 {
            return f64::INFINITY;
        }
        let nf = f64::from(self.n);
        let var = (self.m2_d / (nf - 1.0)).max(0.0);
        (var / nf).sqrt()
    }

    pub fn ucb_rel(&self, z: f64, min_base_per_step: f64) -> f64 {
        if self.n < 2 {
            return f64::INFINITY;
        }
        let nf = f64::from(self.n);
        let denom = (self.sum_base / nf).max(min_base_per_step).max(1e-30);
        (self.mean_d + z * self.se()) / denom
    }

    pub fn t_stat(&self) -> f64 {
        if self.n < 2 {
            return 0.0;
        }
        let nf = f64::from(self.n);
        let var = (self.m2_d / (nf - 1.0)).max(0.0);
        let se = (var / nf).sqrt();
        let tiny = 1e-12 * (self.sum_base / nf).max(1e-30);
        if se <= tiny {
            if self.mean_d > tiny { 100.0 } else { 0.0 }
        } else {
            self.mean_d / se
        }
    }

    pub fn rel_reduction(&self) -> f64 {
        if self.sum_base <= 1e-30 {
            return 0.0;
        }
        (self.sum_base - self.sum_cand) / self.sum_base
    }

    /// Binary-scale convenience wrapper (`min_base_per_step = 1e-4` on `[0, 1]` Brier loss).
    pub fn wins(&self, min_n: u32, rel_gain: f64) -> bool {
        self.wins_scaled(min_n, rel_gain, 1e-4)
    }

    /// Truly scale-invariant win check (`min_base_per_step` scales with target variance).
    pub fn wins_scaled(&self, min_n: u32, rel_gain: f64, min_base_per_step: f64) -> bool {
        self.wins_z(min_n, rel_gain, Z_CRIT, min_base_per_step)
    }

    /// Scale-invariant win check with explicit studentized z-threshold (e.g. Bonferroni adjustment
    /// across multiple coexisting library concepts).
    pub fn wins_z(&self, min_n: u32, rel_gain: f64, z_crit: f64, min_base_per_step: f64) -> bool {
        self.n >= min_n
            && self.sum_base > min_base_per_step * f64::from(self.n)
            && self.mean_d > 0.0
            && self.t_stat() >= z_crit
            && self.rel_reduction() >= rel_gain
    }

    /// True iff candidate is clearly failing relative to baseline after enough samples.
    pub fn clearly_loses(&self, min_n: u32) -> bool {
        self.n >= min_n && (self.mean_d <= 0.0 || self.t_stat() < 0.5)
    }
}

/// Running scalar target variance tracker with both cumulative Welford variance (scale
/// stabilization) and discounted recent variance (`GAMMA = 0.95`) so scale shifts do not create
/// stale-variance `live_err_norm` illusions.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ScalarScale {
    pub n: u64,
    pub mean: f64,
    pub m2: f64,
    #[serde(default)]
    pub recent_n_eff: f64,
    #[serde(default)]
    pub recent_mean: f64,
    #[serde(default)]
    pub recent_var: f64,
}

impl ScalarScale {
    const RECENT_GAMMA: f64 = 0.95;

    pub fn update(&mut self, y: f64) {
        self.n = self.n.saturating_add(1);
        let d = y - self.mean;
        self.mean += d / (self.n as f64);
        self.m2 += d * (y - self.mean);

        let np = self.recent_n_eff * Self::RECENT_GAMMA;
        let nn = np + 1.0;
        let dr = y - self.recent_mean;
        let mean_new = self.recent_mean + dr / nn;
        let dr2 = y - mean_new;
        self.recent_var = ((self.recent_var * np + dr * dr2) / nn).max(0.0);
        self.recent_mean = mean_new;
        self.recent_n_eff = nn;
    }

    pub fn var(&self) -> f64 {
        if self.n < 2 {
            1.0
        } else {
            (self.m2 / ((self.n - 1) as f64)).max(1e-30)
        }
    }

    pub fn recent_var(&self) -> f64 {
        if self.recent_n_eff < 2.0 {
            self.var()
        } else {
            self.recent_var.max(1e-30)
        }
    }
}

/// Multi-output target variance tracker matching `vec_mse` (mean variance across output dims).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VectorScale {
    #[serde(default)]
    dims: Vec<ScalarScale>,
}

impl VectorScale {
    pub fn update_vec(&mut self, tgt: &[f64]) {
        if self.dims.len() < tgt.len() {
            self.dims.resize(tgt.len(), ScalarScale::default());
        }
        for (sc, &y) in self.dims.iter_mut().zip(tgt.iter()) {
            sc.update(y);
        }
    }

    pub fn var(&self) -> f64 {
        if self.dims.is_empty() {
            1.0
        } else {
            let sum: f64 = self.dims.iter().map(ScalarScale::var).sum();
            (sum / (self.dims.len() as f64)).max(1e-30)
        }
    }

    pub fn recent_var(&self) -> f64 {
        if self.dims.is_empty() {
            1.0
        } else {
            let sum: f64 = self.dims.iter().map(ScalarScale::recent_var).sum();
            (sum / (self.dims.len() as f64)).max(1e-30)
        }
    }
}

/// Per-hypothesis localized prequential contradiction detector.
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

    pub fn reset_cusum(&mut self) {
        self.cusum = 0.0;
    }

    /// Scale-normalized contradiction detector (`floor` scales linearly with `scale_var`).
    /// Uses Winsorized warmup plus asymmetric downward healing so early transient learning
    /// spikes cannot permanently blind contradiction detection once the model becomes accurate.
    pub fn observe(&mut self, err_sq: f64, scale_var: f64) -> bool {
        let floor = 1e-4 * scale_var.max(1e-24);
        if self.n_healthy < 20 {
            self.n_healthy += 1;
            let a = 1.0 / f64::from(self.n_healthy);
            self.healthy_mse = (1.0 - a) * self.healthy_mse + a * err_sq;
            return false;
        }
        let ref_mse = self.healthy_mse.max(floor);
        if err_sq > 6.0 * ref_mse {
            if self.cusum == 0.0 {
                // Winsorized tail update on isolated spikes (`cusum == 0`): learns stationary
                // heavy-tail noise (e.g. 15% action failures) without ever blinding `ref_mse`
                // on sudden regime shifts (`12 * ref_mse` cap).
                self.healthy_mse = 0.96 * self.healthy_mse + 0.04 * err_sq.min(12.0 * ref_mse);
            }
            let excess = ((err_sq / ref_mse) - 3.0).clamp(1.0, 4.0);
            self.cusum = (self.cusum + excess).min(40.0);
        } else {
            if err_sq < self.healthy_mse {
                // Gentle asymmetric downward healing: forget obsolete high early errors while
                // keeping stationary stochastic noise baselines stable.
                self.healthy_mse = 0.94 * self.healthy_mse + 0.06 * err_sq;
            } else {
                self.healthy_mse = 0.96 * self.healthy_mse + 0.04 * err_sq;
            }
            self.cusum = (self.cusum - 2.5).max(0.0);
        }
        self.cusum >= 16.0
    }

    /// Bounded-increment localized contradiction detector for binary `[0, 1]` Brier loss:
    /// resists isolated boundary noise points (per-step increment capped at `max_inc`) while
    /// revoking fast on action swaps and regime relocations.
    pub fn observe_binary_capped(&mut self, err_sq: f64, max_inc: f64) -> bool {
        if self.n_healthy < 20 {
            self.n_healthy += 1;
            let a = 1.0 / f64::from(self.n_healthy);
            self.healthy_mse = (1.0 - a) * self.healthy_mse + a * err_sq;
            return false;
        }
        let ref_mse = self.healthy_mse.max(0.01);
        if err_sq > 6.0 * ref_mse {
            let excess = ((err_sq / ref_mse) - 3.0).clamp(1.0, max_inc);
            self.cusum = (self.cusum + excess).min(40.0);
        } else {
            self.healthy_mse = 0.96 * self.healthy_mse + 0.04 * err_sq;
            self.cusum = (self.cusum - 1.5).max(0.0);
        }
        self.cusum >= 12.0
    }

    pub fn observe_binary(&mut self, err_sq: f64) -> bool {
        self.observe_binary_capped(err_sq, 4.0)
    }
}

/// Two-track per-(state, context, action) outcome statistics with visit-gated decay:
/// - **Fast discounted track** (`GAMMA = 0.97`): tracks regime shifts & sharp differences.
/// - **Slow unbounded stationary track** (`n_long`, `mean_long`, `m2_long`): tightens
///   equivalence confidence bounds even under high stochastic noise; resets cleanly when
///   fast track detects a genuine regime shift (`|mean_fast - mean_long| > 3*se + 0.15`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ActionOutcomeStats {
    pub n_total: u64,
    pub n_eff: f64,
    pub mean: f64,
    pub var: f64,
    pub n_long: u64,
    pub mean_long: f64,
    pub m2_long: f64,
    pub shift_cusum: f64,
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

        // Persistent CUSUM shift detection before accumulating into the stationary slow track.
        if self.n_eff >= 10.0 && self.n_long >= 16 {
            let z = (self.mean - self.mean_long).abs() / (self.se() + 0.02);
            self.shift_cusum = (self.shift_cusum + z - 2.2).max(0.0);
            if self.shift_cusum >= 10.0 {
                self.n_long = self.n_eff.round().max(1.0) as u64;
                self.mean_long = self.mean;
                self.m2_long = self.var.max(0.0) * (self.n_long.saturating_sub(1) as f64);
                self.shift_cusum = 0.0;
                return;
            }
        }
        self.n_long = self.n_long.saturating_add(1);
        let dl = y - self.mean_long;
        self.mean_long += dl / (self.n_long as f64);
        self.m2_long += dl * (y - self.mean_long);
    }

    pub fn reset_slow_track(&mut self) {
        self.n_long = 0;
        self.mean_long = 0.0;
        self.m2_long = 0.0;
        self.shift_cusum = 0.0;
    }

    /// Pool another state's statistics into `self` upon certified hard quotient collapse
    /// (weighted fast track + exact Chan parallel Welford merge on the stationary slow track).
    pub fn merge_from(&mut self, other: &Self) {
        if other.n_total == 0 {
            return;
        }
        self.n_total = self.n_total.saturating_add(other.n_total);
        let w1 = self.n_eff.max(0.0);
        let w2 = other.n_eff.max(0.0);
        if w1 + w2 > 1e-12 {
            let mean_new = (w1 * self.mean + w2 * other.mean) / (w1 + w2);
            let v1 = self.var + (self.mean - mean_new).powi(2);
            let v2 = other.var + (other.mean - mean_new).powi(2);
            self.var = ((w1 * v1 + w2 * v2) / (w1 + w2)).max(0.0);
            self.mean = mean_new;
            self.n_eff = (w1 + w2).min(1.0 / (1.0 - Self::GAMMA));
        }
        if other.n_long > 0 {
            if self.n_long == 0 {
                self.n_long = other.n_long;
                self.mean_long = other.mean_long;
                self.m2_long = other.m2_long;
            } else {
                let na = self.n_long as f64;
                let nb = other.n_long as f64;
                let n_tot = na + nb;
                let delta = other.mean_long - self.mean_long;
                self.mean_long += delta * (nb / n_tot);
                self.m2_long += other.m2_long + delta * delta * (na * nb / n_tot);
                self.n_long = self.n_long.saturating_add(other.n_long);
            }
        }
        self.shift_cusum = 0.0;
    }

    pub fn se(&self) -> f64 {
        if self.n_eff <= 1.0 {
            1.0
        } else {
            (self.var.max(1e-4) / self.n_eff).sqrt()
        }
    }

    pub fn se_long(&self) -> f64 {
        if self.n_long < 2 {
            1.0
        } else {
            let nf = self.n_long as f64;
            let v = (self.m2_long / (nf - 1.0)).max(1e-4);
            (v / nf).sqrt()
        }
    }

    /// Read-only pooled mean for `SharedTentative` knowledge sharing without state destruction.
    pub fn pooled_mean(&self, other: &Self) -> f64 {
        let w1 = self.n_eff.max(0.0);
        let w2 = other.n_eff.max(0.0);
        if w1 + w2 <= 1e-9 {
            0.5
        } else {
            (w1 * self.mean + w2 * other.mean) / (w1 + w2)
        }
    }
}

/// Four-state interventional equivalence classification between two discrete modes:
/// separates read-only sharing (`SharedTentative`) from state destruction (`VerifiedEquivalent`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum EquivState {
    Distinguishable { action: u16, gap: f64 },
    Unknown { probe_state: u8, probe_action: u16 },
    SharedTentative,
    VerifiedEquivalent,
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
    #[serde(default)]
    pub recent_adv: ActionOutcomeStats,
    #[serde(default)]
    pub recent_marg_adv: ActionOutcomeStats,
    #[serde(default)]
    pub revoked: bool,
    pub perm_tier: Perm,
}
