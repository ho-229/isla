//! Acyclic leaf statistics & fixed-origin linear RLS module for `UnifiedDynAgent`:
//! - `KahanSum`: Neumaier compensated summation for exact long-horizon energy conservation (`< 1e-12`).
//! - `LinRls`: strictly linear online RLS head in fixed raw coordinates (zero quadratic `Prod`,
//!   zero cross-action coordinate drift) with optional local steady-state-gain meta-plasticity.
//! - `BlockStat`: exact single-rate exponential-forgetting blocked Welford statistics + Cornish-Fisher.
//! - `WeightedArmStat` & `TwoArmStat`: shared propensity-weighted bilateral disagreement evidence
//!   used by both `UnifiedDynAgent` and `TakeoverController`.

use serde::{Deserialize, Serialize};

use super::{SignedSrc, Src};

pub(super) const LIN_RIDGE: f64 = 0.04;
pub(super) const BLOCK_RHO: f64 = 0.92;
pub(super) const CAND_BLOCK_RHO: f64 = 0.985;
const ARM_RHO: f64 = 0.90;
pub(super) const RLS_MAX_DIAG: f64 = 1e6;

pub(super) use super::unified_rls::LinRls;
pub(super) const IPW_MIN_PROB: f64 = 0.02;

/// Multi-step internal imagination mode for `RolloutView`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RolloutMode {
    /// Self-fed graph stepping: feeds predicted next observation back into `advance_runtime`.
    #[default]
    ObsFed,
    /// Latent linear transition: advances active unit states via `state_core[act]` directly.
    Latent,
    /// Online real-experience multi-step arbiter selecting between `ObsFed` and `Latent`.
    Auto,
}

/// Deployment rule over the unified quadratic compositional gain curve
/// `G(lambda) = 2 * lambda * E[eD] - lambda^2 * E[D^2]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompositePolicy {
    /// Binary full-amplitude gate (`lambda in {0, 1}`): deploys only when `G(1) > 0` passes.
    BinaryFull,
    /// Non-negative continuous influence (`lambda >= 0`): scales positive chains, withdraws (`0`) on reversal/null.
    NonNegContinuous,
    /// Signed prospective continuous influence (`lambda in [-4, 4]`): requires prospective `G(lambda) > 0`.
    SignedContinuous,
    /// Combined: directional existence `G'(0)` + shrinkage `lambda_hat` + prospective `G(lambda)` validation.
    Combined,
    /// Epistemic calibration competition: requires strict statistical confirmation against `Zero`,
    /// then selects the best prospective external MSE candidate among `Raw`, `SignOnly`, `Continuous`.
    #[default]
    Compete,
    /// Risk-minimizing rational action competition: `Zero`, `Raw (+1)`, `SignOnly (±1)`, and
    /// Empirical-Bayes shrunk `Continuous` compete symmetrically on unbiased prospective external
    /// MSE with NO artificial 3.5-sigma privilege for `Zero`. Never grants structural credit.
    Decision,
}

/// Winning scaling candidate selected by `CompositePolicy`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompositeWinner {
    #[default]
    Zero,
    Raw,
    SignOnly,
    Continuous,
}

/// Read-only audit snapshot of one `(obs_channel, second_action)` 2-step compositional
/// `G(lambda) = 2 * lambda * A - lambda^2 * B` interval head `[G_lo, G_hi]`.
/// Explicitly separates epistemic certification (`certified`, lower bound > 0), refutation
/// (`refuted`, upper bound < 0), and rational action selection (`decision_winner`, `decision_lambda`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CompositeCreditSnap {
    pub n_obs: u64,
    pub lambda_hat: f64,
    pub dir_pos_t: f64,
    pub dir_neg_t: f64,
    pub dir_pos_passed: bool,
    pub dir_neg_passed: bool,
    pub full_mse_mean: f64,
    pub full_mse_hi: f64,
    pub full_passed: bool,
    pub sign_mse_mean: f64,
    pub sign_passed: bool,
    pub cal_mse_mean: f64,
    pub cal_mse_hi: f64,
    pub cal_passed: bool,
    pub certified: bool,
    pub refuted: bool,
    pub winner: CompositeWinner,
    pub effective_lambda: f64,
    pub decision_winner: CompositeWinner,
    pub decision_lambda: f64,
}

/// Dormant memory learning-geometry policy `M_u = (mu_0, P_0)` for previously proven
/// inactive units (`c == 0 && proven`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DormantMode {
    /// Disabled (default): bit-identical to Stage 13.4.
    #[default]
    Off,
    /// Rank-1 scalar `G(lambda)` along consolidated usage direction `v_hat` (`eta = 1`).
    Rank1G,
    /// Trace-matched per-action isotropic fast re-learning (`P_0 = c_0 I_A`, `eta = 0`).
    Isotropic,
    /// Trace-matched cross-action anisotropic covariance prior (`eta = 0.5`, `kappa = A`).
    Anisotropic,
    /// Experience-shaped `(gamma_0, eta, c_struct)` across unannounced silent returns.
    MetaLearned,
}

/// Read-only snapshot of dormant memory geometry and meta-plasticity state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DormantMetaSnap {
    pub gamma0: f64,
    pub eta: f64,
    pub aperture: f64,
    pub min_inc_gamma: f64,
    pub active_dormant_id: Option<u64>,
    pub active_dormant_gate: f64,
    pub tracked_dormant_units: usize,
    pub certified_returns: u64,
}

/// Experimental causal-intervention overrides (strictly `false` in normal execution).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeOverrides {
    pub shuffle_trophic_recipient: bool,
    pub shuffle_nomination_residual: bool,
    pub shuffle_second_order_time: bool,
    #[serde(default)]
    pub shuffle_dormant_prior: bool,
    /// Paired Option-A control (`EPS_DIM = 2 * ACTIVATE_MIN_GAIN`) vs Option-B baseline (`1 * ACTIVATE_MIN_GAIN`).
    #[serde(default)]
    pub double_contract_eps: bool,
}

/// Honest classification of a committed whole-organization structural transition `S -> S'`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrgCommitKind {
    /// Free-slot expansion (`|added| > 0, |dropped| == 0`).
    Expansion,
    /// Full-capacity swap (`|added| > 0, |dropped| > 0`): may overcome nonzero residual risk.
    CapacityDisplacement,
    /// Contraction (`|added| == 0, |dropped| > 0`) with zero residual unidentified risk (`<= 1e-9`).
    EpistemicContraction,
    /// Contraction (`|added| == 0, |dropped| > 0`) where observed gain overcame nonzero residual risk.
    RiskOvercomeContraction,
}

/// Source path that initiated an external active membership (`ext_active_ids`) commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExtTransitionSource {
    /// Manual initial fixed-seed insertion (`add_unit(..., fixed_seed = true)`).
    FixedSeedInit,
    /// Single-column free-slot promotion (`apply_membership_updates`).
    FreeSlotJoin,
    /// Unified whole-organization transition (`OrgProposal`: Expansion / Swap / Contraction).
    OrgShadow(OrgCommitKind),
    /// Starved-cone pool eviction removing an externally active unit (`evict_cone`).
    ConeEviction,
}

/// Provenance of the initial dormant-template weights seeded upon entering `ext_active_ids`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TemplateSeedSource {
    /// Preserved a previously consolidated non-zero dormant template (`w_mem`).
    ExistingConsolidated,
    /// Seeded directly from the installed `r_core` column weights at entry.
    InstalledReadout,
    /// Installed `r_core` column was near-zero; fell back to `u.w_trial` (`FreeSlotJoin` parity).
    TrialFallback,
    /// Unit entered with zero installed weight and no prior non-zero template.
    ZeroUnseeded,
}

/// Unified audit entry emitted by the single `commit_ext_membership_transition` commit path
/// whenever `ext_active_ids` changes (`!added.is_empty() || !dropped.is_empty()`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtMembershipCommit {
    pub step: u64,
    pub source: ExtTransitionSource,
    pub added: Vec<u64>,
    pub dropped: Vec<u64>,
    pub template_seeds: Vec<(u64, TemplateSeedSource)>,
    pub certified_dormant_returns: Vec<u64>,
}

/// Read-only audit snapshot of the most recent committed `OrgProposal(S -> S')`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrgCommitAudit {
    pub step: u64,
    pub kind: OrgCommitKind,
    pub added: Vec<u64>,
    pub dropped: Vec<u64>,
    pub by_reward_pred: bool,
    pub by_obs_pred: bool,
    pub by_action_value: bool,
    /// Mean across actions of Schur-optimal drop loss restricted to the old basis `S`.
    pub schur_opt_r: f64,
    /// Mean across actions of actual deployed perturbation restricted to the old basis `S`
    /// (`(w_deploy|_S - w_old)^T Sigma_{S,a} (w_deploy|_S - w_old)`). Equals full perturbation
    /// for pure contractions and unexecuted actions (`w_added == 0`).
    pub deployed_pert_old_r: f64,
    /// Mean across actions of full deployed function perturbation over the joint basis `S U S'`
    /// (including newly added columns `A = S' \ S` on actions where `A` carries nonzero weight).
    pub deployed_pert_full_r: f64,
    /// Per-action `(schur_opt_old, deployed_pert_old, deployed_pert_full)` for reward heads.
    #[serde(default)]
    pub action_pert_r: Vec<(f64, f64, f64)>,
    pub schur_opt_obs: f64,
    pub deployed_pert_old_obs: f64,
    pub deployed_pert_full_obs: f64,
    pub residual_r_risk: f64,
    pub residual_obs_risk_max: f64,
}

/// Read-only per-head quadratic functional perturbation decomposition `(d_opt, d_deploy_old)`
/// restricted to the old basis `S` under that head's own empirical second-moment matrix `Sigma_a`
/// (intercept included, dropped columns zeroed). Equals full perturbation when no new columns
/// are added or on unexecuted actions (`w_added == 0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeadPerturbationAudit {
    pub action: usize,
    pub obs_channel: Option<usize>,
    pub schur_opt: f64,
    pub deployed_pert_old: f64,
    pub extra_deploy_penalty: f64,
}

/// Opt-in reward readout geometry (`RewardReadout` single owner).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionEffectMode {
    /// Original per-action `LinRls` heads (`f3d5687` bit-exact baseline).
    #[default]
    Off,
    /// Single-owner BD orthogonal learning with K1 strictly action-local 1D origin RLS `kappa_a`.
    BdK1LocalOrigin,
    /// Single-owner BD orthogonal learning with K2 executed-action overlap-synced origin `kappa_a`
    /// (falls back to K1 when uncovered/missing/invalid; NEVER touches unexecuted action's `kappa`).
    BdK2OverlapOrigin,
}

/// Configuration for the Stage 13.0+ unified 4-pillar dynamical learner.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedDynConfig {
    pub obs_dim: usize,
    pub act_dim: usize,
    pub seed: u64,
    pub substeps: usize,
    pub max_units: usize,
    pub max_active_units: usize,
    /// Discount factor (`0.0` disables the optional TD continuation head completely).
    pub gamma: f64,
    /// Enable shared next-observation vector prediction head `obs_core[act][dim]`.
    pub predict_obs: bool,
    pub observe_outcome: bool,
    /// Fraction of unit energy passed upstream to parents (`0.0` disables trophic backflow).
    pub trophic_share: f64,
    pub mutate_interval: u64,
    pub grace_steps: u64,
    pub enable_gating: bool,
    pub enable_evolution: bool,
    pub enable_residual_nomination: bool,
    pub enable_second_order_nomination: bool,
    pub enable_dormant_retention: bool,
    pub enable_action_value: bool,
    pub enable_predictive_survival: bool,
    pub enable_predictive_baseline: bool,
    pub enable_adaptive_rls: bool,
    pub enable_adaptive_alpha: bool,
    /// Opt-in Stage 13.4 directional forgetting in `LinRls` (default `false`): forgets strictly
    /// along the excited direction `x_t` with fixed-coordinate prior cap `diag(P) <= 1 / ridge`.
    /// Exact zero-drift invariance holds on the `P`-orthogonal subspace (`P x_t` orthogonal);
    /// under covariant `obs_scale` expansions `diag(P)` rescales with coordinates and contracts
    /// back smoothly via standard RLS (`tilde_lam = 1`).
    #[serde(default)]
    pub enable_directional_forgetting: bool,
    /// Enable grounded-target generalized innovation discovery (`i -> innov_j`) when `predict_obs = true`.
    #[serde(default)]
    pub enable_latent_discovery: bool,
    /// Deployment policy over real-experience 2-step compositional credit `G(lambda)`.
    #[serde(default)]
    pub composite_policy: CompositePolicy,
    /// Opt-in Stage 13.5 dormant memory geometry `M_u = (mu_0, P_0)` (default `DormantMode::Off`).
    #[serde(default)]
    pub dormant_mode: DormantMode,
    /// Opt-in Stage 13.7+: disable whole-organization incumbent calibration (`inc_gamma`), unifying
    /// credit evaluation and active execution onto raw fixed-origin `r_core` (`GL(d)` exact).
    #[serde(default)]
    pub disable_incumbent_calibration: bool,
    /// Opt-in Stage 13.7/13.8: unified symmetric prequential whole-organization shadow transitions
    /// (`OrgProposal: S -> S'`, joint pair expansion `S U {u1, u2}` and redundant contraction `S \ D`;
    /// full-capacity swaps `|S'| == |S|` run unconditionally through the same `OrgProposal` path).
    #[serde(default)]
    pub enable_org_shadow: bool,
    /// Opt-in reward readout geometry (`Off` preserves `f3d5687` bit-exact baseline).
    #[serde(default)]
    pub action_effect_mode: ActionEffectMode,
    pub readout_lambda: f64,
    pub alpha_pool: Vec<f64>,
    #[serde(default)]
    pub probes: ProbeOverrides,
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
            gamma: 0.0,
            predict_obs: false,
            observe_outcome: false,
            trophic_share: 0.45,
            mutate_interval: 12,
            grace_steps: 320,
            enable_gating: true,
            enable_evolution: true,
            enable_residual_nomination: true,
            enable_second_order_nomination: true,
            enable_dormant_retention: true,
            enable_action_value: true,
            enable_predictive_survival: true,
            enable_predictive_baseline: true,
            enable_adaptive_rls: false,
            enable_adaptive_alpha: false,
            enable_directional_forgetting: false,
            enable_latent_discovery: true,
            composite_policy: CompositePolicy::Compete,
            dormant_mode: DormantMode::Off,
            disable_incumbent_calibration: false,
            enable_org_shadow: false,
            action_effect_mode: ActionEffectMode::Off,
            readout_lambda: 0.9992,
            alpha_pool: vec![1.0, 0.5, 0.25, 0.125],
            probes: ProbeOverrides::default(),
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
    pub x_mean: f64,
    pub c: f64,
    pub energy: f64,
    pub surplus_ema: f64,
    pub act_gain_mean: f64,
    pub swap_gain_mean: f64,
    pub pred_gain_mean: f64,
    pub in_bg_baseline: bool,
    pub direct_gain_total: f64,
    pub trophic_in_total: f64,
    pub proven: bool,
    pub act_proven: bool,
    pub ext_grounded: bool,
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
    pub dormant_evals_total: u64,
    pub org_add_commits: u64,
    pub org_drop_commits: u64,
    pub capacity_displacements_total: u64,
    pub epistemic_contractions_total: u64,
    pub risk_overcome_contractions_total: u64,
    pub ext_free_joins_total: u64,
    pub ext_cone_evicts_total: u64,
    pub last_org_commit: Option<OrgCommitAudit>,
    pub step_ext_transitions: Vec<ExtMembershipCommit>,
    pub prefer_latent_rollout: bool,
    pub arbiter_adv_ema: f64,
    pub arbiter_n: u64,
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
    pub(super) fn add_kahan(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.comp);
    }

    #[inline]
    pub(super) fn sub_kahan(&mut self, other: Self) {
        self.add(-other.sum);
        self.add(-other.comp);
    }

    #[inline]
    pub(super) fn total(self) -> f64 {
        self.sum + self.comp
    }

    /// Exact sub-ULP residual `(f_i - kept) - passed` when splitting `f_i` into `kept + passed`.
    #[inline]
    pub(super) fn split_residual(self, f_i: f64, kept: f64) -> f64 {
        ((f_i - kept) - self.sum) - self.comp
    }
}

/// Per-candidate inverse-covariance tracker for exact Frisch-Waugh-Lovell (FWL) orthogonalization
/// of inactive candidate units against the active core subspace `phi = [1, c_1 x_1, ...]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ProjCov {
    dim: usize,
    ridge: f64,
    p: Vec<f64>,
}

impl ProjCov {
    pub(super) fn new(dim: usize, ridge: f64) -> Self {
        let mut p = vec![0.0; dim * dim];
        let diag = 1.0 / ridge;
        for i in 0..dim {
            p[i * dim + i] = diag;
        }
        Self { dim, ridge, p }
    }

    pub(super) fn scale_column(&mut self, col: usize, factor: f64) {
        let d = self.dim;
        if col >= d || !factor.is_finite() || factor <= 0.0 {
            return;
        }
        for j in 0..d {
            self.p[col * d + j] *= factor;
        }
        for i in 0..d {
            self.p[i * d + col] *= factor;
        }
    }

    /// Update inverse covariance `P` with `phi` and return the RLS gain vector
    /// `k = P phi / (lam + phi^T P phi)` for this projection.
    pub(super) fn step_gain(&mut self, phi: &[f64], lambda: f64) -> Vec<f64> {
        let d = self.dim;
        if phi.len() != d || d == 0 {
            return vec![0.0; d];
        }
        let lam = lambda.clamp(0.9, 0.9999);
        let mut px = vec![0.0; d];
        for i in 0..d {
            let mut s = 0.0;
            let row = i * d;
            for j in 0..d {
                s += self.p[row + j] * phi[j];
            }
            px[i] = s;
        }
        let mut xpx = 0.0;
        for i in 0..d {
            xpx += phi[i] * px[i];
        }
        let denom = lam + xpx.max(0.0);
        if denom <= 1e-12 || !denom.is_finite() {
            return vec![0.0; d];
        }
        let mut k = vec![0.0; d];
        for i in 0..d {
            k[i] = px[i] / denom;
        }
        let inv_lam = 1.0 / lam;
        let mut max_diag = 0.0f64;
        for i in 0..d {
            let row = i * d;
            for j in 0..d {
                self.p[row + j] = (self.p[row + j] - k[i] * px[j]) * inv_lam;
            }
            let dv = self.p[row + i];
            if !dv.is_finite() || dv < 0.0 {
                *self = Self::new(d, self.ridge);
                return k;
            }
            if dv > max_diag {
                max_diag = dv;
            }
        }
        if max_diag > RLS_MAX_DIAG {
            let sc = RLS_MAX_DIAG / max_diag;
            for v in &mut self.p {
                *v *= sc;
            }
        }
        k
    }
}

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
    #[serde(default)]
    blk_target: u64,
    #[serde(default)]
    blk_w2_real: f64,
    #[serde(default)]
    blk_w2_floor: f64,
    #[serde(default)]
    w2_ema_real: f64,
    #[serde(default)]
    w2_ema_floor: f64,
    #[serde(default)]
    ess_n: f64,
    #[serde(default)]
    ess_w2_real: f64,
    #[serde(default)]
    ess_w2_floor: f64,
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
            blk_target: 32,
            blk_w2_real: 0.0,
            blk_w2_floor: 0.0,
            w2_ema_real: 1.0,
            w2_ema_floor: 1.0,
            ess_n: 0.0,
            ess_w2_real: 0.0,
            ess_w2_floor: 0.0,
            w1: 0.0,
            w2: 0.0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    pub(super) fn observe(&mut self, gain: f64, count_sample: bool) {
        self.observe_with_rho(gain, count_sample, BLOCK_RHO);
    }

    pub(super) fn observe_with_rho(&mut self, gain: f64, count_sample: bool, rho: f64) {
        self.blk_ticks += 1;
        if !count_sample {
            return;
        }
        self.blk_sum += gain;
        self.blk_cnt += 1;
        if self.blk_cnt >= 6 && self.blk_ticks >= 32 {
            let bmean = self.blk_sum / (self.blk_cnt as f64);
            self.eval_n += 1;
            self.w1 = rho * self.w1 + 1.0;
            self.w2 = rho * rho * self.w2 + 1.0;
            let d = bmean - self.mean;
            self.mean += d / self.w1;
            let d2 = bmean - self.mean;
            self.m2 = (rho * self.m2 + d * d2).max(0.0);
            self.blk_sum = 0.0;
            self.blk_cnt = 0;
            self.blk_ticks = 0;
        }
    }

    /// Unclamped Horvitz-Thompson block update with:
    /// 1) Strictly `F_{block_start}`-precommitted fixed block size `blk_target` computed BEFORE
    ///    updating `w2_ema` with the current window (zero step-2 leakage & zero stopping-time bias),
    /// 2) Exact joint second moment `w2_real = w_0(a_0)^2 * E[w_1^2 | F_{t+1}]` floored at the
    ///    sum level by `w2_floor = E[w_0^2 | F_t] * E[w_1^2 | F_{t+1}]` for exact harmonic Kish ESS.
    pub(super) fn observe_ipw(
        &mut self,
        weighted_gain: f64,
        w2_real: f64,
        w2_floor: f64,
        count_sample: bool,
        rho: f64,
    ) {
        if !w2_real.is_finite() || !w2_floor.is_finite() {
            return;
        }
        let wr = w2_real.clamp(0.0, 1e6);
        let wf = w2_floor.clamp(1.0, 1e6);
        // Strictly pre-commit `blk_target` from STRICTLY PAST `w2_ema` BEFORE ingesting `(wr, wf)`!
        // Uses 16-ESS blocks (same ~224 total Kish ESS at 14 blocks, with higher `eff_df` and
        // sharper temporal resolution than 8x32 blocks).
        if count_sample && weighted_gain.is_finite() && self.blk_cnt == 0 {
            let prior_w2 = self.w2_ema_real.max(self.w2_ema_floor).max(1.0);
            self.blk_target = (16.0 * prior_w2).ceil().clamp(16.0, 2048.0) as u64;
        }
        self.w2_ema_real = 0.95 * self.w2_ema_real + 0.05 * wr;
        self.w2_ema_floor = (0.95 * self.w2_ema_floor + 0.05 * wf).max(1.0);
        if !count_sample || !weighted_gain.is_finite() {
            return;
        }
        self.blk_ticks += 1;
        self.blk_sum += weighted_gain;
        self.blk_cnt += 1;
        self.blk_w2_real += wr;
        self.blk_w2_floor += wf;
        if self.blk_cnt >= self.blk_target {
            let bn = self.blk_cnt as f64;
            let bmean = self.blk_sum / bn;
            self.eval_n += 1;
            self.ess_n = rho * self.ess_n + bn;
            self.ess_w2_real = rho * self.ess_w2_real + self.blk_w2_real;
            self.ess_w2_floor = rho * self.ess_w2_floor + self.blk_w2_floor;
            self.w1 = rho * self.w1 + 1.0;
            self.w2 = rho * rho * self.w2 + 1.0;
            let d = bmean - self.mean;
            self.mean += d / self.w1;
            let d2 = bmean - self.mean;
            self.m2 = (rho * self.m2 + d * d2).max(0.0);
            self.blk_sum = 0.0;
            self.blk_cnt = 0;
            self.blk_ticks = 0;
            self.blk_w2_real = 0.0;
            self.blk_w2_floor = 0.0;
        }
    }

    #[inline]
    pub(super) fn ess_blocks(&self) -> f64 {
        let w2_eff = self.ess_w2_real.max(self.ess_w2_floor);
        if w2_eff <= 1e-12 {
            0.0
        } else {
            (self.ess_n * self.ess_n) / (16.0 * w2_eff)
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn current_blk_target(&self) -> u64 {
        self.blk_target
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn mean_w2_real(&self) -> f64 {
        if self.ess_n <= 1e-12 {
            self.w2_ema_real
        } else {
            self.ess_w2_real / self.ess_n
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
            if self.mean > 1e-6 {
                10.0
            } else if self.mean < -1e-6 {
                -10.0
            } else {
                0.0
            }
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

/// Exact interval-valued prospective evidence `[G_lo, G_hi]` backed by two `BlockStat`s:
/// - Certification strictly tests the LOWER bound `lo > +min_gain`;
/// - Refutation strictly tests the UPPER bound `hi < -min_loss`;
/// - An interval straddling zero (`lo <= 0 <= hi`, e.g. from missing exploration coverage)
///   remains honestly UNKNOWN without ever certifying OR falsely refuting valid structure.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct IntervalStat {
    pub(super) lo: BlockStat,
    pub(super) hi: BlockStat,
}

impl IntervalStat {
    pub(super) fn new() -> Self {
        Self {
            lo: BlockStat::new(),
            hi: BlockStat::new(),
        }
    }

    pub(super) fn observe(
        &mut self,
        val_lo: f64,
        val_hi: f64,
        w2_real: f64,
        w2_floor: f64,
        count_sample: bool,
        rho: f64,
    ) {
        self.lo
            .observe_ipw(val_lo, w2_real, w2_floor, count_sample, rho);
        self.hi
            .observe_ipw(val_hi, w2_real, w2_floor, count_sample, rho);
    }

    pub(super) fn certifies_positive(
        &self,
        min_blocks: u64,
        min_ess: f64,
        min_gain: f64,
        z_crit: f64,
    ) -> bool {
        let ess = self.lo.ess_blocks();
        let df = self.lo.eff_df().min((ess - 1.0).max(1.0));
        self.lo.blocks() >= min_blocks
            && ess >= min_ess
            && self.lo.gain_mean() > min_gain
            && self.lo.t_stat() >= cornish_fisher_t(z_crit, df)
    }

    pub(super) fn refutes_negative(
        &self,
        min_blocks: u64,
        min_ess: f64,
        min_loss: f64,
        z_crit: f64,
    ) -> bool {
        let ess = self.hi.ess_blocks();
        let df = self.hi.eff_df().min((ess - 1.0).max(1.0));
        self.hi.blocks() >= min_blocks
            && ess >= min_ess
            && self.hi.gain_mean() < -min_loss
            && self.hi.t_stat() <= -cornish_fisher_t(z_crit, df)
    }
}

/// Shared time-decorrelated propensity-weighted Welford accumulator for one arm.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct WeightedArmStat {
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
    pub(super) fn new() -> Self {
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

    pub(super) fn tick(&mut self, sample: Option<(f64, f64)>) {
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
    pub(super) fn blocks(&self) -> u64 {
        self.blocks
    }

    #[inline]
    pub(super) fn mean(&self) -> f64 {
        self.mean
    }

    #[inline]
    pub(super) fn n_eff(&self) -> f64 {
        if self.blocks < 2 || self.sum_w2 <= 1e-12 {
            0.0
        } else {
            (self.sum_w * self.sum_w) / self.sum_w2
        }
    }

    pub(super) fn se_sq(&self, var_prior: f64) -> Option<f64> {
        if self.blocks < 2 || self.sum_w <= 1e-12 || self.sum_w2 <= 1e-12 {
            return None;
        }
        let denom = self.sum_w - self.sum_w2 / self.sum_w;
        if denom <= 1e-12 {
            return None;
        }
        let ne = self.n_eff();
        if ne < 1.5 {
            return None;
        }
        let mean_blk_n = ((self.raw_n as f64) / (self.blocks as f64)).max(1.0);
        let eff_prior = (var_prior / mean_blk_n).max(0.0);
        let var = (self.m2 / denom).max(eff_prior);
        Some(var / ne)
    }
}

/// Self-normalized propensity-weighted bilateral disagreement evidence (`cand` vs `inc`).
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
    pub(super) fn min_arm_blocks(&self) -> u64 {
        self.cand.blocks().min(self.inc.blocks())
    }

    #[inline]
    pub(super) fn min_arm_eff(&self) -> f64 {
        self.cand.n_eff().min(self.inc.n_eff())
    }

    #[inline]
    pub(super) fn diff_mean(&self) -> f64 {
        if self.cand.blocks() == 0 || self.inc.blocks() == 0 {
            0.0
        } else {
            self.cand.mean() - self.inc.mean()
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
        if se <= 0.0 || !se.is_finite() {
            0.0
        } else {
            (self.cand.mean() - self.inc.mean()) / se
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
        let ws = if den > 0.0 && num.is_finite() {
            num / den
        } else {
            1.0
        };
        ws.min(nc.min(ni)).max(1.0)
    }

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
    let scale = best_q.abs().max(min_q.abs());
    if (best_q - min_q).abs() <= 1e-12 * scale {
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

#[inline]
pub(super) fn pair_positivity(
    pi_cand: Option<usize>,
    pi_inc: Option<usize>,
    probs: &[f64],
) -> bool {
    match (pi_cand, pi_inc) {
        (Some(ac), Some(ai)) if ac != ai => probs[ac] >= IPW_MIN_PROB && probs[ai] >= IPW_MIN_PROB,
        // Agreement or tie steps only update `p_disagree` when every arm has positivity;
        // otherwise low exploration censors disagreement steps while still feeding `dw = 0`
        // agreement steps, creating severe selection bias that erodes `total_gain`.
        _ => probs.iter().all(|&p| p >= IPW_MIN_PROB),
    }
}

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

/// Per-target 1D per-action RLS trial tracker auditing an inactive unit `i` predicting an
/// externally-grounded active unit `j`'s generalized external innovation `innov_j(t+1)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct StateTrial {
    pub(super) target_id: u64,
    pub(super) w: Vec<f64>,
    pub(super) sxx: Vec<f64>,
    pub(super) n: Vec<u64>,
    pub(super) stat: BlockStat,
    pub(super) refutations: u32,
    pub(super) cooldown_until: u64,
}

impl StateTrial {
    pub(super) fn new(target_id: u64, act_dim: usize) -> Self {
        Self {
            target_id,
            w: vec![0.0; act_dim],
            sxx: vec![0.0; act_dim],
            n: vec![0; act_dim],
            stat: BlockStat::new(),
            refutations: 0,
            cooldown_until: 0,
        }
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
    /// Inverse covariance accumulated only on samples used to update this unit's q_proj.
    pub(super) phi_proj: ProjCov,
    pub(super) q_proj: Vec<f64>,
    pub(super) x_perp_var: f64,
    pub(super) w_trial: Vec<f64>,
    #[serde(default)]
    pub(super) w_mem: Vec<f64>,
    #[serde(default)]
    pub(super) g_r_fast_ema: f64,
    pub(super) w_sxx: Vec<f64>,
    pub(super) w_n: Vec<u64>,
    pub(super) u_trial: Vec<f64>,
    pub(super) w_obs_trial: Vec<Vec<f64>>,
    pub(super) c: f64,
    pub(super) stat: BlockStat,
    /// Per-channel prospective observation stats (allocated only when `predict_obs = true`),
    /// evaluated symmetrically with multiplicity-corrected threshold `sqrt(z^2 + 2 ln D)`.
    pub(super) obs_stat: Vec<BlockStat>,
    pub(super) act_stat: TwoArmStat,
    pub(super) act_surplus_ema: f64,
    /// Strictly post-evaluation running mean & variance of generalized innovation `(x_{t+1} - rho*x_t)/(1-rho)`.
    pub(super) innov_mean: f64,
    pub(super) innov_var: f64,
    pub(super) innov_n: u64,
    /// Prospective 1D per-action RLS predictors from this unit onto externally-grounded active targets.
    pub(super) state_trials: Vec<StateTrial>,
    pub(super) surplus_ema: f64,
    pub(super) energy: f64,
    pub(super) pass_buf: f64,
    pub(super) direct_gain_total: f64,
    pub(super) trophic_in_total: f64,
    pub(super) proven: bool,
    pub(super) act_proven: bool,
    pub(super) last_active_step: u64,
    pub(super) age: u64,
}

impl UniUnit {
    /// Swapping a column and evicting its dependencies must respect the same action evidence.
    pub(super) fn action_protected(&self) -> bool {
        self.fixed_seed || self.act_proven
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        id: u64,
        j: SignedSrc,
        k: SignedSrc,
        l: SignedSrc,
        alpha: f64,
        act_dim: usize,
        obs_dim: usize,
        active_dim: usize,
        predict_obs: bool,
        use_td: bool,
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
            phi_proj: ProjCov::new(1 + active_dim, LIN_RIDGE),
            q_proj: vec![0.0; 1 + active_dim],
            x_perp_var: 0.0,
            w_trial: vec![0.0; act_dim],
            w_mem: vec![0.0; act_dim],
            g_r_fast_ema: 0.0,
            w_sxx: vec![0.0; act_dim],
            w_n: vec![0; act_dim],
            u_trial: if use_td {
                vec![0.0; act_dim]
            } else {
                Vec::new()
            },
            w_obs_trial: if predict_obs {
                vec![vec![0.0; obs_dim]; act_dim]
            } else {
                Vec::new()
            },
            c: if fixed_seed { 1.0 } else { 0.0 },
            stat: BlockStat::new(),
            obs_stat: if predict_obs {
                (0..obs_dim).map(|_| BlockStat::new()).collect()
            } else {
                Vec::new()
            },
            act_stat: TwoArmStat::new(),
            act_surplus_ema: 0.0,
            innov_mean: 0.0,
            innov_var: 0.0,
            innov_n: 0,
            state_trials: Vec::new(),
            surplus_ema: 0.0,
            energy: init_e,
            pass_buf: 0.0,
            direct_gain_total: 0.0,
            trophic_in_total: 0.0,
            proven: fixed_seed,
            act_proven: false,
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
