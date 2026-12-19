//! Acyclic leaf statistics & linear RLS module for `UnifiedDynAgent`:
//! - `KahanSum`: Neumaier compensated summation for exact long-horizon energy conservation (`< 1e-12`).
//! - `LinRls`: strictly linear online RLS head (zero quadratic `Prod`).
//! - `BlockStat`: exact single-rate exponential-forgetting blocked Welford statistics + Cornish-Fisher.
//! - `TwoArmStat`: self-normalized propensity-weighted two-arm disagreement evidence with Kish
//!   effective sample sizes and bottleneck-capped Welch-Satterthwaite Cornish-Fisher calibration.

use serde::{Deserialize, Serialize};

use super::{SignedSrc, Src};

const BLOCK_RHO: f64 = 0.92;
const ARM_RHO: f64 = 0.90;
const RLS_MAX_DIAG: f64 = 500.0;
pub(super) const IPW_MIN_PROB: f64 = 0.02;

/// Configuration for the Stage 12.2+ unified dynamical learner.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedDynConfig {
    pub obs_dim: usize,
    pub act_dim: usize,
    pub seed: u64,
    pub substeps: usize,
    pub max_units: usize,
    pub max_active_units: usize,
    pub gamma: f64,
    pub surplus_ema: f64,
    pub surplus_deadzone: f64,
    pub activate_min_gain: f64,
    pub activate_t_stat: f64,
    pub activate_eval_blocks: u64,
    pub energy_decay: f64,
    pub maint_cost: f64,
    pub init_energy: f64,
    pub trophic_share: f64,
    pub mutate_interval: u64,
    pub grace_steps: u64,
    pub nomination_candidates: usize,
    pub enable_gating: bool,
    pub enable_trophic_credit: bool,
    pub shuffle_trophic_recipient: bool,
    pub enable_evolution: bool,
    pub enable_residual_nomination: bool,
    pub shuffle_nomination_residual: bool,
    pub enable_second_order_nomination: bool,
    pub shuffle_second_order_time: bool,
    pub graded_conductance: bool,
    pub fixed_alpha_one: bool,
    pub enable_dormant_retention: bool,
    pub enable_action_value: bool,
    pub enable_predictive_survival: bool,
    pub enable_predictive_baseline: bool,
    pub enable_active_probe: bool,
    pub enable_adaptive_rls: bool,
    pub enable_adaptive_alpha: bool,
    pub readout_lambda: f64,
    pub alpha_pool: Vec<f64>,
    pub observe_outcome: bool,
}

impl UnifiedDynConfig {
    pub fn new(obs_dim: usize, act_dim: usize, seed: u64) -> Self {
        Self {
            obs_dim,
            act_dim,
            seed,
            substeps: 2,
            max_units: 48,
            max_active_units: 8,
            gamma: 0.80,
            surplus_ema: 0.015,
            surplus_deadzone: 0.002,
            activate_min_gain: 0.0015,
            activate_t_stat: 3.65,
            activate_eval_blocks: 8,
            energy_decay: 0.002,
            maint_cost: 0.0008,
            init_energy: 0.45,
            trophic_share: 0.45,
            mutate_interval: 12,
            grace_steps: 320,
            nomination_candidates: 16,
            enable_gating: true,
            enable_trophic_credit: true,
            shuffle_trophic_recipient: false,
            enable_evolution: true,
            enable_residual_nomination: true,
            shuffle_nomination_residual: false,
            enable_second_order_nomination: true,
            shuffle_second_order_time: false,
            graded_conductance: false,
            fixed_alpha_one: false,
            enable_dormant_retention: true,
            enable_action_value: true,
            enable_predictive_survival: true,
            enable_predictive_baseline: true,
            enable_active_probe: false,
            enable_adaptive_rls: false,
            enable_adaptive_alpha: false,
            readout_lambda: 0.9992,
            alpha_pool: vec![1.0, 0.5, 0.25, 0.125],
            observe_outcome: false,
        }
    }
}

/// Public read-only snapshot of one living unit in `UnifiedDynAgent`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedUnitInfo {
    pub id: u64,
    pub j: SignedSrc,
    pub k: SignedSrc,
    pub l: SignedSrc,
    pub alpha: f64,
    pub state: f64,
    pub c: f64,
    pub energy: f64,
    pub surplus_ema: f64,
    pub act_gain_mean: f64,
    pub swap_gain_mean: f64,
    pub swap_cand_blocks: u64,
    pub swap_inc_blocks: u64,
    pub swap_cand_raw_n: u64,
    pub swap_cand_eff: f64,
    pub pred_gain_mean: f64,
    pub in_bg_baseline: bool,
    pub direct_gain_total: f64,
    pub trophic_in_total: f64,
    pub proven: bool,
    pub age: u64,
}

/// Public read-only summary statistics including full-trajectory white-noise peak tracking.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedDynStats {
    pub step: u64,
    pub unit_count: usize,
    pub active_unit_count: usize,
    pub bg_unit_count: usize,
    pub proven_dormant_count: usize,
    pub max_c_now: f64,
    pub max_c_seen: f64,
    pub active_steps_total: u64,
    pub ext_surplus_ema: f64,
    pub ext_act_surplus_ema: f64,
    pub ext_injected_total: f64,
    pub energy_gained_total: f64,
    pub pass_buf_total: f64,
    pub evicted_pass_buf_total: f64,
    pub mutations_total: u64,
    pub evictions_total: u64,
    pub swaps_total: u64,
    pub nomination_ops_total: u64,
}

/// Neumaier compensated summation preventing floating-point drift across tens of thousands of steps.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(super) struct KahanSum {
    sum: f64,
    comp: f64,
}

impl KahanSum {
    #[inline]
    pub(super) fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    pub(super) fn total(self) -> f64 {
        self.sum + self.comp
    }
}

/// Strictly linear online RLS head over `[Bias, x_{id_1}, ..., x_{id_k}]` (ZERO quadratic `Prod`)
/// with optional steady-state-gain local meta-plasticity (`beta = ln(1 - lambda)`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct LinRls {
    dim: usize,
    ridge: f64,
    w: Vec<f64>,
    p: Vec<f64>,
    h: Vec<f64>,
    beta: f64,
    e2_ema: f64,
    n: u64,
}

impl LinRls {
    pub(super) fn new(dim: usize, ridge: f64) -> Self {
        let mut p = vec![0.0; dim * dim];
        let diag = 1.0 / ridge;
        for i in 0..dim {
            p[i * dim + i] = diag;
        }
        Self {
            dim,
            ridge,
            w: vec![0.0; dim],
            p,
            h: vec![0.0; dim],
            beta: -4.5, // initial effective forgetting rate ~0.0111 (lambda ~0.9889)
            e2_ema: 0.0,
            n: 0,
        }
    }

    pub(super) fn rebuild_preserving(
        &self,
        old_ids: &[u64],
        new_ids: &[u64],
        warm_weights: &[(u64, f64)],
    ) -> Self {
        let mut next = Self::new(1 + new_ids.len(), self.ridge);
        if !self.w.is_empty() && !next.w.is_empty() {
            next.w[0] = self.w[0];
            next.h[0] = self.h[0];
        }
        for (ni, &nid) in new_ids.iter().enumerate() {
            if let Some(oi) = old_ids.iter().position(|&oid| oid == nid) {
                next.w[1 + ni] = self.w[1 + oi];
                next.h[1 + ni] = self.h[1 + oi];
                next.p[(1 + ni) * next.dim + (1 + ni)] =
                    (1.0 / self.ridge).min(self.p[(1 + oi) * self.dim + (1 + oi)] * 4.0);
            } else if let Some(&(_, w0)) = warm_weights.iter().find(|(id, _)| *id == nid) {
                next.w[1 + ni] = w0.clamp(-1e6, 1e6);
            }
        }
        next.beta = self.beta;
        next.e2_ema = self.e2_ema;
        next.n = self.n;
        next
    }

    #[inline]
    pub(super) fn eff_lambda(&self) -> f64 {
        (1.0 - self.beta.exp()).clamp(0.92, 0.9995)
    }

    /// Copy ONLY plasticity state `(p, h, beta, e2_ema)` from `other` (requires identical `dim`),
    /// preserving `self.w` bit-for-bit so step-1 predictions are unchanged.
    pub(super) fn copy_plasticity_from(&mut self, other: &Self) {
        if self.dim == other.dim {
            self.p.clone_from(&other.p);
            self.h.clone_from(&other.h);
            self.beta = other.beta;
            self.e2_ema = other.e2_ema;
        }
    }

    /// Copy ONLY `(p, beta)` from `other`, preserving `w`, `h`, and `e2_ema`.
    pub(super) fn copy_p_and_beta_from(&mut self, other: &Self) {
        if self.dim == other.dim {
            self.p.clone_from(&other.p);
            self.beta = other.beta;
        }
    }

    /// Copy ONLY covariance precision `p` from `other`, preserving `w`, `h`, `beta`, and `e2_ema`.
    pub(super) fn copy_p_only_from(&mut self, other: &Self) {
        if self.dim == other.dim {
            self.p.clone_from(&other.p);
        }
    }

    /// Copy ONLY log-forgetting rate `beta` from `other`, preserving `w`, `p`, `h`, and `e2_ema`.
    pub(super) fn copy_beta_only_from(&mut self, other: &Self) {
        if self.dim == other.dim {
            self.beta = other.beta;
        }
    }

    /// Copy ONLY weights `w` from `other` (requires identical `dim`), preserving `self`'s plasticity.
    pub(super) fn copy_weights_from(&mut self, other: &Self) {
        if self.dim == other.dim {
            self.w.clone_from(&other.w);
        }
    }

    #[inline]
    pub(super) fn predict(&self, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for (wi, &xi) in self.w.iter().zip(x.iter()) {
            s += wi * xi;
        }
        s
    }

    #[inline]
    pub(super) fn weight(&self, idx: usize) -> f64 {
        self.w[idx]
    }

    pub(super) fn update(&mut self, x: &[f64], target: f64, lambda: f64) {
        self.update_with_mode(x, target, lambda, false);
    }

    pub(super) fn update_with_mode(
        &mut self,
        x: &[f64],
        target: f64,
        base_lambda: f64,
        adaptive: bool,
    ) {
        let d = self.dim;
        if d == 0 || x.len() != d {
            return;
        }
        let err = target - self.predict(x);
        if adaptive {
            let mut x_dot_h = 0.0;
            for i in 0..d {
                x_dot_h += x[i] * self.h[i];
            }
            if self.n >= 8 && self.e2_ema > 1e-18 {
                // Local O(d) steady-state-gain directional error-autocorrelation heuristic
                // (approximates d(w)/d(beta) in the steady-state P ~ (1-lambda) C^-1 limit;
                // NOT exact transient d(P)/d(beta) differentiation).
                // Positive on correlated regime flips (speed up); negative on i.i.d. noise (cool down).
                let align = (err * x_dot_h / self.e2_ema).clamp(-3.0, 3.0);
                self.beta = (self.beta + 0.25 * align).clamp(-6.2, -2.5);
            }
            self.e2_ema = if self.n == 0 {
                err * err
            } else {
                0.95 * self.e2_ema + 0.05 * err * err
            };
        }
        let eff_lambda = if adaptive {
            self.eff_lambda()
        } else {
            base_lambda
        };

        let mut px = vec![0.0; d];
        for i in 0..d {
            let row = i * d;
            let mut sum = 0.0;
            for j in 0..d {
                sum += self.p[row + j] * x[j];
            }
            px[i] = sum;
        }
        let mut xpx = 0.0;
        for i in 0..d {
            xpx += x[i] * px[i];
        }
        let denom = eff_lambda + xpx;
        if denom <= 1e-12 || !denom.is_finite() {
            return;
        }
        let inv_denom = 1.0 / denom;
        if adaptive {
            let mut x_dot_h = 0.0;
            for i in 0..d {
                x_dot_h += x[i] * self.h[i];
            }
            let dh_err = err - x_dot_h;
            for i in 0..d {
                self.h[i] = (self.h[i] + px[i] * inv_denom * dh_err).clamp(-1e6, 1e6);
            }
        }
        for i in 0..d {
            self.w[i] = (self.w[i] + px[i] * inv_denom * err).clamp(-1e6, 1e6);
        }
        let inv_lam = 1.0 / eff_lambda;
        for i in 0..d {
            let row = i * d;
            let pxi = px[i] * inv_denom;
            for j in i..d {
                let v = (self.p[row + j] - pxi * px[j]) * inv_lam;
                self.p[row + j] = v;
                self.p[j * d + i] = v;
            }
        }
        let mut max_diag = 0.0f64;
        for i in 0..d {
            max_diag = max_diag.max(self.p[i * d + i]);
        }
        if max_diag > RLS_MAX_DIAG {
            let s = RLS_MAX_DIAG / max_diag;
            for v in &mut self.p {
                *v *= s;
            }
        }
        self.n += 1;
    }
}

/// First-order Cornish-Fisher finite-`df` critical value for Student-t.
#[inline]
pub(super) fn cornish_fisher_t(z: f64, df: f64) -> f64 {
    let nu = df.max(1.0);
    z * (1.0 + (z * z + 1.0) / (4.0 * nu))
}

/// Exact exponential-forgetting blocked prospective Welford statistics for one unit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct BlockStat {
    eval_n: u64,
    blk_sum: f64,
    blk_cnt: u64,
    blk_ticks: u64,
    w1: f64,
    w2: f64,
    mean: f64,
    m2: f64,
}

impl BlockStat {
    pub(super) fn new() -> Self {
        Self {
            eval_n: 0,
            blk_sum: 0.0,
            blk_cnt: 0,
            blk_ticks: 0,
            w1: 0.0,
            w2: 0.0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    pub(super) fn observe(&mut self, gain: f64, count_sample: bool) {
        self.blk_ticks += 1;
        if !count_sample {
            return;
        }
        self.blk_sum += gain;
        self.blk_cnt += 1;
        if self.blk_cnt >= 6 && self.blk_ticks >= 32 {
            let bmean = self.blk_sum / (self.blk_cnt as f64);
            self.eval_n += 1;
            self.w1 = BLOCK_RHO * self.w1 + 1.0;
            self.w2 = BLOCK_RHO * BLOCK_RHO * self.w2 + 1.0;
            let d = bmean - self.mean;
            self.mean += d / self.w1;
            let d2 = bmean - self.mean;
            self.m2 = (BLOCK_RHO * self.m2 + d * d2).max(0.0);
            self.blk_sum = 0.0;
            self.blk_cnt = 0;
            self.blk_ticks = 0;
        }
    }

    pub(super) fn t_stat(&self) -> f64 {
        if self.eval_n < 2 || self.w1 <= 1.0 || self.w2 <= 0.0 {
            return 0.0;
        }
        let denom = self.w1 - self.w2 / self.w1;
        if denom <= 1e-12 {
            return 0.0;
        }
        let var = (self.m2 / denom).max(0.0);
        let n_eff = (self.w1 * self.w1) / self.w2;
        let se = (var / n_eff).sqrt();
        if se <= 1e-12 {
            if self.mean > 1e-6 { 10.0 } else { 0.0 }
        } else {
            self.mean / se
        }
    }

    #[inline]
    pub(super) fn blocks(&self) -> u64 {
        self.eval_n
    }

    #[inline]
    pub(super) fn gain_mean(&self) -> f64 {
        self.mean
    }

    #[inline]
    pub(super) fn eff_df(&self) -> f64 {
        if self.w2 <= 0.0 {
            1.0
        } else {
            ((self.w1 * self.w1) / self.w2 - 1.0).max(1.0)
        }
    }
}

/// Time-decorrelated propensity-weighted Welford accumulator for one arm on disagreement states.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct WeightedArmStat {
    blocks: u64,
    raw_n: u64,
    blk_wy: f64,
    blk_w: f64,
    blk_n: u64,
    blk_ticks: u64,
    sum_w: f64,
    sum_w2: f64,
    mean: f64,
    m2: f64,
}

impl WeightedArmStat {
    fn new() -> Self {
        Self {
            blocks: 0,
            raw_n: 0,
            blk_wy: 0.0,
            blk_w: 0.0,
            blk_n: 0,
            blk_ticks: 0,
            sum_w: 0.0,
            sum_w2: 0.0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    fn tick(&mut self, sample: Option<(f64, f64)>) {
        self.blk_ticks += 1;
        if let Some((w, y)) = sample {
            self.blk_wy += w * y;
            self.blk_w += w;
            self.blk_n += 1;
            self.raw_n += 1;
        }
        if self.blk_n >= 1 && self.blk_ticks >= 32 && self.blk_w > 1e-12 {
            let wb = self.blk_w;
            let yb = self.blk_wy / wb;
            self.blocks += 1;
            self.sum_w = ARM_RHO * self.sum_w + wb;
            self.sum_w2 = ARM_RHO * ARM_RHO * self.sum_w2 + wb * wb;
            let d = yb - self.mean;
            self.mean += (wb / self.sum_w) * d;
            let d2 = yb - self.mean;
            self.m2 = (ARM_RHO * self.m2 + wb * d * d2).max(0.0);
            self.blk_wy = 0.0;
            self.blk_w = 0.0;
            self.blk_n = 0;
            self.blk_ticks = 0;
        }
    }

    #[inline]
    fn n_eff(&self) -> f64 {
        if self.blocks < 2 || self.sum_w2 <= 1e-12 {
            0.0
        } else {
            (self.sum_w * self.sum_w) / self.sum_w2
        }
    }

    fn se_sq(&self, var_prior: f64) -> Option<f64> {
        if self.blocks < 2 || self.sum_w <= 1e-12 || self.sum_w2 <= 1e-12 {
            return None;
        }
        let denom = self.sum_w - self.sum_w2 / self.sum_w;
        if denom <= 1e-12 {
            return None;
        }
        let ne = (self.sum_w * self.sum_w) / self.sum_w2;
        if ne < 1.5 {
            return None;
        }
        // Scale-free empirical null-variance floor regularizer (`var_prior / mean_blk_n`):
        // dampens zero-variance coin-flip streaks on sparse 1-sample blocks while remaining
        // reward-scale invariant (empirical regularizer, not a universal distribution-free bound).
        let mean_blk_n = ((self.raw_n as f64) / (self.blocks as f64)).max(1.0);
        let eff_prior = (var_prior / mean_blk_n).max(1e-18);
        let var = (self.m2 / denom).max(eff_prior);
        Some(var / ne)
    }
}

/// Self-normalized propensity-weighted bilateral disagreement evidence (`cand` vs `inc`).
///
/// Key properties:
/// - Shift-invariant on the disagreement region: an unmodeled additive background shift
///   shifts `cand` and `inc` equally, cancelling out of `cand.mean - inc.mean`.
/// - Zero-support safety: when either arm has `0` (or insufficient) actual executions on
///   disagreement states, `se_diff()` is `None` (`Unknown`, `t_stat = 0.0`) — preventing
///   one-sided IPW tail hallucinations.
/// - Propensity-deconfounded: weights every execution by `1 / mu_t(a_t | h_t)` under strict
///   pre-execution full-policy positivity (`min_a mu_t(a | h_t) >= p_min`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct TwoArmStat {
    cand: WeightedArmStat,
    inc: WeightedArmStat,
    obs_ticks: u64,
    dis_ema: f64,
}

impl TwoArmStat {
    pub(super) fn new() -> Self {
        Self {
            cand: WeightedArmStat::new(),
            inc: WeightedArmStat::new(),
            obs_ticks: 0,
            dis_ema: 0.0,
        }
    }

    /// Observe one step under verified full-policy positivity (`w_exec = 1 / mu_t(a_t)`).
    /// `dis_weight` is in `[0, 1]` (`0` when agreeing, `1` for distinct decisive actions,
    /// `(act_dim - 1) / act_dim` when one policy is a uniform tie).
    /// `which_cand`: `Some(true)` if `a_t` follows `pi_cand`, `Some(false)` if `a_t` follows `pi_inc`.
    pub(super) fn observe(
        &mut self,
        dis_weight: f64,
        which_cand: Option<bool>,
        w_exec: f64,
        y_res: f64,
        count_sample: bool,
    ) {
        let disagree = dis_weight > 0.0;
        if count_sample {
            self.obs_ticks += 1;
            let lr = (1.0 / (self.obs_ticks as f64)).max(0.005);
            self.dis_ema += lr * (dis_weight - self.dis_ema);
        }
        let (sc, si) = if count_sample && disagree {
            match which_cand {
                Some(true) => (Some((w_exec, y_res)), None),
                Some(false) => (None, Some((w_exec, y_res))),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        self.cand.tick(sc);
        self.inc.tick(si);
    }

    #[inline]
    pub(super) fn cand_blocks(&self) -> u64 {
        self.cand.blocks
    }

    #[inline]
    pub(super) fn inc_blocks(&self) -> u64 {
        self.inc.blocks
    }

    #[inline]
    pub(super) fn min_arm_blocks(&self) -> u64 {
        self.cand.blocks.min(self.inc.blocks)
    }

    #[inline]
    pub(super) fn cand_eff(&self) -> f64 {
        self.cand.n_eff()
    }

    #[inline]
    pub(super) fn min_arm_eff(&self) -> f64 {
        self.cand.n_eff().min(self.inc.n_eff())
    }

    #[inline]
    pub(super) fn cand_raw_n(&self) -> u64 {
        self.cand.raw_n
    }

    #[inline]
    pub(super) fn diff_mean(&self) -> f64 {
        if self.cand.blocks == 0 || self.inc.blocks == 0 {
            0.0
        } else {
            self.cand.mean - self.inc.mean
        }
    }

    #[inline]
    pub(super) fn total_gain(&self) -> f64 {
        self.dis_ema * self.diff_mean()
    }

    pub(super) fn t_stat_with_prior(&self, var_prior: f64) -> f64 {
        let (Some(vc), Some(vi)) = (self.cand.se_sq(var_prior), self.inc.se_sq(var_prior)) else {
            return 0.0;
        };
        let se = (vc + vi).sqrt();
        if se <= 1e-12 {
            0.0
        } else {
            (self.cand.mean - self.inc.mean) / se
        }
    }

    pub(super) fn eff_df_with_prior(&self, var_prior: f64) -> f64 {
        let (Some(vc), Some(vi)) = (self.cand.se_sq(var_prior), self.inc.se_sq(var_prior)) else {
            return 1.0;
        };
        let nc = (self.cand.n_eff() - 1.0).max(1.0);
        let ni = (self.inc.n_eff() - 1.0).max(1.0);
        let num = (vc + vi) * (vc + vi);
        let den = (vc * vc) / nc + (vi * vi) / ni;
        let ws = if den > 1e-18 { num / den } else { 1.0 };
        ws.min(nc.min(ni)).max(1.0)
    }

    /// Validated superiority with bilateral experience coverage, empirical-Bayes variance
    /// regularization, and bottleneck-capped Cornish-Fisher calibration.
    pub(super) fn passes_with_prior(
        &self,
        min_arm_blocks: u64,
        min_arm_eff: f64,
        min_gain: f64,
        z_crit: f64,
        var_prior: f64,
    ) -> bool {
        if self.min_arm_blocks() < min_arm_blocks || self.min_arm_eff() < min_arm_eff {
            return false;
        }
        if self.total_gain() <= min_gain {
            return false;
        }
        self.t_stat_with_prior(var_prior)
            >= cornish_fisher_t(z_crit, self.eff_df_with_prior(var_prior))
    }

    /// True when the challenger arm already has sufficient evidence showing it is worse.
    pub(super) fn is_refuted_with_prior(&self, var_prior: f64) -> bool {
        self.min_arm_blocks() >= 3
            && self.min_arm_eff() >= 2.5
            && self.t_stat_with_prior(var_prior) <= -2.0
    }

    /// True when challenger arm coverage is still below target and not yet refuted.
    pub(super) fn needs_probe_with_prior(&self, var_prior: f64) -> bool {
        self.cand.n_eff() < 6.0 && !self.is_refuted_with_prior(var_prior)
    }
}

#[inline]
pub(super) fn greedy_argmax(qs: &[f64]) -> Option<usize> {
    if qs.is_empty() {
        return None;
    }
    let mut best_a = 0usize;
    let mut best_q = qs[0];
    let mut min_q = qs[0];
    for (a, &q) in qs.iter().enumerate().skip(1) {
        if q > best_q {
            best_q = q;
            best_a = a;
        }
        if q < min_q {
            min_q = q;
        }
    }
    if (best_q - min_q).abs() <= 1e-9 {
        None
    } else {
        Some(best_a)
    }
}

#[inline]
pub(super) fn policy_prob(pi: Option<usize>, act: usize, act_dim: usize) -> f64 {
    match pi {
        Some(a) => {
            if a == act {
                1.0
            } else {
                0.0
            }
        }
        None => {
            if act_dim > 0 {
                1.0 / (act_dim as f64)
            } else {
                0.0
            }
        }
    }
}

/// Strictly pre-execution positivity check over the exact action support of the two compared policies.
#[inline]
pub(super) fn pair_positivity(
    pi_cand: Option<usize>,
    pi_inc: Option<usize>,
    probs: &[f64],
) -> bool {
    match (pi_cand, pi_inc) {
        (Some(ac), Some(ai)) if ac != ai => probs[ac] >= IPW_MIN_PROB && probs[ai] >= IPW_MIN_PROB,
        (Some(_), None) | (None, Some(_)) => probs.iter().all(|&p| p >= IPW_MIN_PROB),
        _ => true,
    }
}

/// Returns `(disagreement_weight in [0, 1], which_arm)` where `Some(true)` means executed action
/// followed `pi_cand` on a disagreement branch and `Some(false)` means it followed `pi_inc`.
#[inline]
pub(super) fn disagreement_arms(
    pi_cand: Option<usize>,
    pi_inc: Option<usize>,
    act: usize,
    act_dim: usize,
) -> (f64, Option<bool>) {
    match (pi_cand, pi_inc) {
        (Some(ac), Some(ai)) if ac != ai => {
            let w = if act == ac {
                Some(true)
            } else if act == ai {
                Some(false)
            } else {
                None
            };
            (1.0, w)
        }
        (Some(ac), None) if act_dim >= 2 => {
            let dw = ((act_dim - 1) as f64) / (act_dim as f64);
            let w = if act == ac { Some(true) } else { Some(false) };
            (dw, w)
        }
        (None, Some(ai)) if act_dim >= 2 => {
            let dw = ((act_dim - 1) as f64) / (act_dim as f64);
            let w = if act == ai { Some(false) } else { Some(true) };
            (dw, w)
        }
        _ => (0.0, None),
    }
}

/// Internal state of one dynamical unit in `UnifiedDynAgent`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct UniUnit {
    pub(super) id: u64,
    pub(super) j: SignedSrc,
    pub(super) k: SignedSrc,
    pub(super) l: SignedSrc,
    pub(super) alpha: f64,
    pub(super) fixed_seed: bool,
    pub(super) x_mean: f64,
    pub(super) x_var: f64,
    pub(super) w_trial: Vec<f64>,
    pub(super) w_n: Vec<u64>,
    pub(super) u_trial: Vec<f64>,
    pub(super) c: f64,
    pub(super) stat: BlockStat,
    pub(super) act_stat: TwoArmStat,
    pub(super) act_surplus_ema: f64,
    pub(super) swap_target: Option<u64>,
    pub(super) w_swap: Vec<f64>,
    pub(super) w_swap_n: Vec<u64>,
    pub(super) swap_stat: TwoArmStat,
    pub(super) surplus_ema: f64,
    pub(super) energy: f64,
    pub(super) pass_buf: f64,
    pub(super) direct_gain_total: f64,
    pub(super) trophic_in_total: f64,
    pub(super) proven: bool,
    pub(super) last_active_step: u64,
    pub(super) age: u64,
}

impl UniUnit {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        id: u64,
        j: SignedSrc,
        k: SignedSrc,
        l: SignedSrc,
        alpha: f64,
        act_dim: usize,
        init_e: f64,
        fixed_seed: bool,
    ) -> Self {
        Self {
            id,
            j,
            k,
            l,
            alpha: alpha.clamp(0.0, 1.0),
            fixed_seed,
            x_mean: 0.0,
            x_var: 0.0,
            w_trial: vec![0.0; act_dim],
            w_n: vec![0; act_dim],
            u_trial: vec![0.0; act_dim],
            c: if fixed_seed { 1.0 } else { 0.0 },
            stat: BlockStat::new(),
            act_stat: TwoArmStat::new(),
            act_surplus_ema: 0.0,
            swap_target: None,
            w_swap: vec![0.0; act_dim],
            w_swap_n: vec![0; act_dim],
            swap_stat: TwoArmStat::new(),
            surplus_ema: 0.0,
            energy: init_e,
            pass_buf: 0.0,
            direct_gain_total: 0.0,
            trophic_in_total: 0.0,
            proven: fixed_seed,
            last_active_step: 0,
            age: 0,
        }
    }

    pub(super) fn distinct_unit_parents(&self, units: &[UniUnit]) -> Vec<u64> {
        let mut out = Vec::new();
        for s in [self.j.src, self.k.src, self.l.src] {
            if let Src::Unit(pid) = s
                && pid != self.id
                && units.iter().any(|u| u.id == pid)
                && !out.contains(&pid)
            {
                out.push(pid);
            }
        }
        out
    }
}
