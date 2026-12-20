//! Stage 13.1 unified 4-pillar equation-level dynamical learner (`UnifiedDynAgent`):
//! 1. State evolution: single bounded gated bilinear equation (`K` micro-ticks) + sensitivity `v`,
//!    with a monotonic power-of-two observation envelope `obs_scale` (never shrinking, read-only
//!    during frozen execution and internal rollouts).
//! 2. Unified fixed-origin future prediction: strictly linear `LinRls` heads (zero cross-action
//!    coordinate drift) for reward `r_core`, opt-in TD `u_core` (`gamma > 0`), and next-observation
//!    vectors `obs_core` (`predict_obs = true`), scored by pre-observation dimensionless variance
//!    reduction `0.25 * Delta_L / S_{k, t-1}`.
//! 3. Finite-resource structural evolution: ring-rotation-invariant dimensionless Pearson nomination,
//!    conserved Kahan trophic energy flow, persistent behavioral protection (`act_proven`),
//!    contemporaneous deployable predictive swap (`M - j + i` vs `M` on unprotected slots),
//!    and intercept-preserving atomic cone eviction.
//! 4. Real experience vs. compile-time read-only internal rollout (`RolloutView<'_>`): shares the
//!    exact same state evolution and prediction heads while explicitly returning `Option<Vec<f64>>`
//!    for `pred_obs` and structurally forbidding self-crediting.

mod evo;
mod latent;
mod rollout;
mod shadow;

use serde::{Deserialize, Serialize};

use super::unified_nom::{HIST_LEN, HistFrame, eval_signed, lookup_state};
use super::unified_stats::{
    BLOCK_RHO, BlockStat, CAND_BLOCK_RHO, IPW_MIN_PROB, KahanSum, LinRls, ProjCov, TwoArmStat,
    UniUnit, cornish_fisher_t, disagreement_arms, greedy_argmax, pair_positivity, policy_prob,
};
pub use super::unified_stats::{
    CompositeCreditSnap, CompositePolicy, CompositeWinner, ProbeOverrides, RolloutMode,
    UnifiedDynConfig, UnifiedDynStats, UnifiedUnitInfo,
};
use super::{SignedSrc, Src};
use latent::{ArbiterTicket, CompositeTicket, CompositeUsageHead, TRIAL_RLS_LAMBDA};
pub use rollout::{RolloutStep, RolloutView};
use shadow::ShadowCohort;

const LIN_RIDGE: f64 = 0.04;
const AUX_LAMBDA: f64 = 0.9985;
const SURPLUS_EMA: f64 = 0.015;
const SURPLUS_DEADZONE: f64 = 0.002;
const ACTIVATE_MIN_GAIN: f64 = 0.0015;
const ACTIVATE_T_STAT: f64 = 3.65;
const ACTIVATE_EVAL_BLOCKS: u64 = 8;
const ENERGY_DECAY: f64 = 0.002;
const MAINT_COST: f64 = 0.0008;
const INIT_ENERGY: f64 = 0.45;
const NOMINATION_CANDIDATES: usize = 16;
const MIN_JOIN_BLOCKS: u64 = 8;
const MIN_JOIN_EFF: f64 = 6.0;
const MIN_SWAP_BLOCKS: u64 = 6;
const MIN_SWAP_EFF: f64 = 5.0;
const MAX_BG_UNITS: usize = 4;
const MIN_X_VAR: f64 = 1e-12;
const CANON_VAR: f64 = 0.25;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct UnifiedModel {
    cfg: UnifiedDynConfig,
    units: Vec<UniUnit>,
    active_ids: Vec<u64>,
    bg_ids: Vec<u64>,
    retained_roots: Vec<u64>,
    /// Monotonic power-of-two per-channel sensory envelope (starts at 1.0, doubles only on `learn=true`).
    obs_scale: Vec<f64>,
    /// Shared inverse covariance of active features `phi` for exact Frisch-Waugh-Lovell trial projection.
    phi_proj: ProjCov,
    r_core: Vec<LinRls>,
    u_core: Vec<LinRls>,
    v_state: LinRls,
    obs_core: Vec<Vec<LinRls>>,
    /// Linear next-active-state transition heads `state_core[act][j]` predicting `x_{j, t+1}`.
    state_core: Vec<Vec<LinRls>>,
    obs_base: Vec<Vec<f64>>,
    /// Per-usage-mode `(obs_channel, second_action)` 2-step compositional credit heads `G(lambda)`.
    composite_heads: Vec<Vec<CompositeUsageHead>>,
    /// Empirical observed `[min, max]` per sensory channel (updated strictly post-evaluation when `learn=true`).
    #[serde(default)]
    obs_bounds: Vec<Option<(f64, f64)>>,
    /// Incremented whenever `active_ids` changes or `obs_scale` expands (invalidates stale tickets).
    active_epoch: u64,
    /// Online real-experience multi-step rollout arbiter (`ObsFed` vs `Latent`).
    arbiter_adv_ema: f64,
    arbiter_n: u64,
    v_bg: LinRls,
    base_r: Vec<f64>,
    act_n: Vec<u64>,
    /// Strictly pre-observation running target variances `S_{k, t-1}` and current residual variances
    /// `R_{d, t-1}` for dimensionless credit (updated strictly AFTER evaluation).
    r_var_ema: f64,
    r_var_n: u64,
    obs_var_ema: Vec<f64>,
    obs_var_n: Vec<u64>,
    obs_res_ema: Vec<f64>,
    next_unit_id: u64,
    step: u64,
    ext_surplus_ema: f64,
    ext_act_surplus_ema: f64,
    l_full_ema: f64,
    l_full_bg_ema: f64,
    l_obs_ema: f64,
    has_seen_ipw: bool,
    ext_injected_total: KahanSum,
    energy_gained_total: KahanSum,
    evicted_pass_buf_total: KahanSum,
    max_c_seen: f64,
    active_steps_total: u64,
    mutations_total: u64,
    evictions_total: u64,
    swaps_total: u64,
    nomination_ops_total: u64,
    rr_cursor: usize,
    obs_cursor: usize,
    rng: u64,
    #[serde(default)]
    shadow_cohort: Option<ShadowCohort>,
    #[serde(default)]
    shadow_evals_total: u64,
    #[serde(default)]
    shadow_candidates_tested: u64,
    #[serde(default)]
    shadow_wins_total: u64,
    #[serde(default)]
    shadow_rr_cursor: usize,
}

/// Lightweight fast dynamical runtime state cloned for read-only internal rollouts (`RolloutView`).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct DynRuntime {
    states: Vec<(u64, f64)>,
    v_states: Vec<(u64, f64)>,
    last_gates: Vec<(u64, f64)>,
    last_substep_states: Vec<Vec<(u64, f64)>>,
    last_obs: Vec<f64>,
    last_prev_act: Option<usize>,
    last_outcome: f64,
}

impl UnifiedModel {
    fn linear_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(1 + self.active_ids.len());
        phi.push(1.0);
        for &aid in &self.active_ids {
            if let Some(u) = self.units.iter().find(|x| x.id == aid) {
                phi.push(u.c * lookup_state(states, aid));
            } else {
                phi.push(0.0);
            }
        }
        phi
    }

    fn query_reward_from(&self, states: &[(u64, f64)], act: usize) -> f64 {
        let Some(head) = self.r_core.get(act) else {
            return 0.0;
        };
        let phi = self.linear_features(states);
        head.predict(&phi)
    }

    fn query_q_values_from(&self, states: &[(u64, f64)]) -> Vec<f64> {
        let phi = self.linear_features(states);
        let gamma = self.cfg.gamma;
        let use_td = gamma > 0.0 && self.u_core.len() == self.cfg.act_dim;
        (0..self.cfg.act_dim)
            .map(|a| {
                let r = self.r_core[a].predict(&phi);
                if use_td {
                    r + gamma * self.u_core[a].predict(&phi)
                } else {
                    r
                }
            })
            .collect()
    }

    fn query_next_obs_from(&self, states: &[(u64, f64)], act: usize) -> Option<Vec<f64>> {
        let heads = self.obs_core.get(act)?;
        let phi = self.linear_features(states);
        Some(heads.iter().map(|h| h.predict(&phi)).collect())
    }
}

fn advance_runtime(
    model: &UnifiedModel,
    rt: &mut DynRuntime,
    obs: &[f64],
    prev_act: Option<usize>,
    outcome: f64,
    gate_override: Option<&[(u64, f64)]>,
) -> Vec<(u64, f64)> {
    let substeps = model.cfg.substeps.max(1);
    let mut substep_snaps = Vec::with_capacity(substeps);
    let mut last_gates = Vec::with_capacity(model.units.len());
    let mut direct_carry: Vec<(u64, f64)> = model.units.iter().map(|u| (u.id, 1.0)).collect();
    let scales = &model.obs_scale;

    for _ in 0..substeps {
        let old_states = rt.states.clone();
        let old_v_states = rt.v_states.clone();
        substep_snaps.push(old_states.clone());
        let mut new_states = Vec::with_capacity(model.units.len());
        let mut new_v_states = Vec::with_capacity(model.units.len());
        last_gates.clear();

        for (ui, u) in model.units.iter().enumerate() {
            let x_old = lookup_state(&old_states, u.id);
            let v_old = lookup_state(&old_v_states, u.id);
            let vj = eval_signed(u.j, obs, scales, prev_act, outcome, &old_states);
            let vk = eval_signed(u.k, obs, scales, prev_act, outcome, &old_states);
            let g_gate = if let Some(ov) = gate_override
                && let Some((_, g)) = ov.iter().find(|(uid, _)| *uid == u.id)
            {
                g.clamp(0.0, 1.0)
            } else if !model.cfg.enable_gating || u.l == SignedSrc::ONE {
                1.0
            } else {
                let vl = eval_signed(u.l, obs, scales, prev_act, outcome, &old_states);
                (0.5 * (1.0 + vl)).clamp(0.0, 1.0)
            };
            let rate = (u.alpha * g_gate).clamp(0.0, 1.0);
            direct_carry[ui].1 *= 1.0 - rate;
            let x_new = (x_old + rate * (vj * vk - x_old)).clamp(-1.0, 1.0);
            let v_new = (v_old + rate * (x_old - v_old)).clamp(-1.0, 1.0);
            new_states.push((u.id, x_new));
            new_v_states.push((u.id, v_new));
            last_gates.push((u.id, g_gate));
        }
        rt.states = new_states;
        rt.v_states = new_v_states;
    }

    rt.last_gates = last_gates;
    rt.last_substep_states = substep_snaps;
    rt.last_obs.clear();
    rt.last_obs.extend_from_slice(obs);
    rt.last_prev_act = prev_act;
    rt.last_outcome = outcome;
    direct_carry
}

/// Unified 4-pillar equation-level dynamical agent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedDynAgent {
    model: UnifiedModel,
    rt: DynRuntime,
    hist: Vec<HistFrame>,
    hist_pos: usize,
    arbiter_ticket: Option<ArbiterTicket>,
    composite_ticket: Option<CompositeTicket>,
}

impl UnifiedDynAgent {
    pub fn new(cfg: UnifiedDynConfig) -> Self {
        let act_dim = cfg.act_dim;
        let obs_dim = cfg.obs_dim;
        let use_td = cfg.gamma > 0.0;
        let pred_obs = cfg.predict_obs && obs_dim > 0;
        let rng = cfg.seed ^ 0x517c_c1b7_2722_0a95;
        Self {
            model: UnifiedModel {
                cfg,
                units: Vec::new(),
                active_ids: Vec::new(),
                bg_ids: Vec::new(),
                retained_roots: Vec::new(),
                obs_scale: vec![1.0; obs_dim],
                phi_proj: ProjCov::new(1, LIN_RIDGE),
                r_core: (0..act_dim).map(|_| LinRls::new(1, LIN_RIDGE)).collect(),
                u_core: if use_td {
                    (0..act_dim).map(|_| LinRls::new(1, 0.08)).collect()
                } else {
                    Vec::new()
                },
                v_state: LinRls::new(1, 0.08),
                obs_core: if pred_obs {
                    (0..act_dim)
                        .map(|_| (0..obs_dim).map(|_| LinRls::new(1, LIN_RIDGE)).collect())
                        .collect()
                } else {
                    Vec::new()
                },
                state_core: if pred_obs {
                    vec![Vec::new(); act_dim]
                } else {
                    Vec::new()
                },
                obs_base: if pred_obs {
                    vec![vec![0.0; obs_dim]; act_dim]
                } else {
                    Vec::new()
                },
                composite_heads: if pred_obs {
                    (0..obs_dim)
                        .map(|_| (0..act_dim).map(|_| CompositeUsageHead::new()).collect())
                        .collect()
                } else {
                    Vec::new()
                },
                obs_bounds: vec![None; obs_dim],
                active_epoch: 0,
                arbiter_adv_ema: 0.0,
                arbiter_n: 0,
                v_bg: LinRls::new(1, 0.08),
                base_r: vec![0.0; act_dim],
                act_n: vec![0; act_dim],
                r_var_ema: 0.0,
                r_var_n: 0,
                obs_var_ema: vec![0.0; obs_dim],
                obs_var_n: vec![0; obs_dim],
                obs_res_ema: vec![0.0; obs_dim],
                next_unit_id: 1,
                step: 0,
                ext_surplus_ema: 0.0,
                ext_act_surplus_ema: 0.0,
                l_full_ema: 0.0,
                l_full_bg_ema: 0.0,
                l_obs_ema: 0.0,
                has_seen_ipw: false,
                ext_injected_total: KahanSum::default(),
                energy_gained_total: KahanSum::default(),
                evicted_pass_buf_total: KahanSum::default(),
                max_c_seen: 0.0,
                active_steps_total: 0,
                mutations_total: 0,
                evictions_total: 0,
                swaps_total: 0,
                nomination_ops_total: 0,
                rr_cursor: 0,
                obs_cursor: 0,
                rng,
                shadow_cohort: None,
                shadow_evals_total: 0,
                shadow_candidates_tested: 0,
                shadow_wins_total: 0,
                shadow_rr_cursor: 0,
            },
            rt: DynRuntime {
                states: Vec::new(),
                v_states: Vec::new(),
                last_gates: Vec::new(),
                last_substep_states: Vec::new(),
                last_obs: vec![0.0; obs_dim],
                last_prev_act: None,
                last_outcome: 0.0,
            },
            hist: Vec::with_capacity(HIST_LEN),
            hist_pos: 0,
            arbiter_ticket: None,
            composite_ticket: None,
        }
    }

    pub fn config(&self) -> &UnifiedDynConfig {
        &self.model.cfg
    }

    pub fn obs_scales(&self) -> &[f64] {
        &self.model.obs_scale
    }

    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&self.model)
    }

    pub fn reset_episode(&mut self) {
        for (_, v) in &mut self.rt.states {
            *v = 0.0;
        }
        for (_, v) in &mut self.rt.v_states {
            *v = 0.0;
        }
        self.rt.last_gates.clear();
        self.rt.last_substep_states.clear();
        for v in &mut self.rt.last_obs {
            *v = 0.0;
        }
        self.rt.last_prev_act = None;
        self.rt.last_outcome = 0.0;
        self.arbiter_ticket = None;
        self.composite_ticket = None;
    }

    pub fn add_unit(
        &mut self,
        j: SignedSrc,
        k: SignedSrc,
        l: SignedSrc,
        alpha: f64,
        active: bool,
    ) -> u64 {
        let id = self.model.next_unit_id;
        self.model.next_unit_id += 1;
        let l_eff = if self.model.cfg.enable_gating {
            l
        } else {
            SignedSrc::ONE
        };
        let use_td = self.model.cfg.gamma > 0.0;
        let pred_obs = self.model.cfg.predict_obs && self.model.cfg.obs_dim > 0;
        self.model.units.push(UniUnit::new(
            id,
            j,
            k,
            l_eff,
            alpha,
            self.model.cfg.act_dim,
            self.model.cfg.obs_dim,
            self.model.active_ids.len(),
            pred_obs,
            use_td,
            INIT_ENERGY,
            active,
        ));
        self.rt.states.push((id, 0.0));
        self.rt.v_states.push((id, 0.0));
        if active {
            self.sync_active_core();
        }
        id
    }

    pub fn set_unit_state(&mut self, id: u64, value: f64) {
        if let Some((_, v)) = self.rt.states.iter_mut().find(|(uid, _)| *uid == id) {
            *v = value.clamp(-1.0, 1.0);
        }
    }

    pub fn unit_state(&self, id: u64) -> Option<f64> {
        self.rt
            .states
            .iter()
            .find(|(uid, _)| *uid == id)
            .map(|(_, v)| *v)
    }

    pub fn unit_alpha(&self, id: u64) -> Option<f64> {
        self.model
            .units
            .iter()
            .find(|u| u.id == id)
            .map(|u| u.alpha)
    }

    pub fn set_unit_alpha(&mut self, id: u64, alpha: f64) {
        if let Some(u) = self.model.units.iter_mut().find(|u| u.id == id) {
            u.alpha = alpha.clamp(0.0, 1.0);
        }
    }

    pub fn set_retained_roots(&mut self, roots: &[u64]) {
        let mut next: Vec<u64> = roots
            .iter()
            .copied()
            .filter(|id| self.model.units.iter().any(|u| u.id == *id))
            .collect();
        next.sort_unstable();
        next.dedup();
        self.model.retained_roots = next;
    }

    pub(crate) fn retained_roots(&self) -> &[u64] {
        &self.model.retained_roots
    }

    pub(crate) fn retained_cone(&self) -> Vec<u64> {
        if self.model.retained_roots.is_empty() {
            Vec::new()
        } else {
            self.ancestor_cone(&self.model.retained_roots)
        }
    }

    pub fn readout_lambdas(&self) -> Vec<f64> {
        let base_lam = self.model.cfg.readout_lambda.clamp(0.5, 0.9999);
        self.model
            .r_core
            .iter()
            .map(|r| {
                if self.model.cfg.enable_adaptive_rls {
                    r.eff_lambda()
                } else {
                    base_lam
                }
            })
            .collect()
    }

    pub fn step_observe(&mut self, obs: &[f64], prev_act: Option<usize>) {
        let _ = advance_runtime(&self.model, &mut self.rt, obs, prev_act, 0.0, None);
    }

    /// Monotonically expand power-of-two `obs_scale[d]` ONLY when `learn = true` and `|obs[d]| > s_d`.
    /// Applies exact linear covariant column rescaling `(w, h, P)` to pure linear `Obs(d)` active
    /// units; nonlinear/gated units cannot be linearly rescaled and adapt organically.
    fn maybe_expand_obs_scale(&mut self, obs: &[f64]) -> bool {
        let obs_dim = self.model.obs_scale.len().min(obs.len());
        let mut expanded = false;
        for (d, &val) in obs.iter().take(obs_dim).enumerate() {
            if !val.is_finite() {
                continue;
            }
            let old_s = self.model.obs_scale[d];
            let mut new_s = old_s;
            while val.abs() > new_s && new_s < 1e12 {
                new_s *= 2.0;
            }
            if new_s <= old_s {
                continue;
            }
            expanded = true;
            let factor = new_s / old_s;
            self.model.obs_scale[d] = new_s;
            let inv_f = 1.0 / factor;
            let inv_f2 = inv_f * inv_f;
            let mut scaled_active_cols = Vec::new();
            for u in &mut self.model.units {
                let is_pure_linear_d = matches!(u.j.src, Src::Obs(idx) if idx == d)
                    && u.k == SignedSrc::ONE
                    && u.l == SignedSrc::ONE;
                if !is_pure_linear_d {
                    continue;
                }
                u.x_mean *= inv_f;
                u.x_var *= inv_f2;
                u.x_perp_var *= inv_f2;
                for q in &mut u.q_proj {
                    *q *= inv_f;
                }
                for w in &mut u.w_trial {
                    *w = (*w * factor).clamp(-1e6, 1e6);
                }
                for w in &mut u.w_swap {
                    *w = (*w * factor).clamp(-1e6, 1e6);
                }
                for row in &mut u.w_obs_trial {
                    for w in row {
                        *w = (*w * factor).clamp(-1e6, 1e6);
                    }
                }
                for row in &mut u.w_obs_swap {
                    for w in row {
                        *w = (*w * factor).clamp(-1e6, 1e6);
                    }
                }
                if let Some((_, st)) = self.rt.states.iter_mut().find(|(id, _)| *id == u.id) {
                    *st = (*st * inv_f).clamp(-1.0, 1.0);
                }
                if let Some((_, vst)) = self.rt.v_states.iter_mut().find(|(id, _)| *id == u.id) {
                    *vst = (*vst * inv_f).clamp(-1.0, 1.0);
                }
                if let Some(ap) = self.model.active_ids.iter().position(|&aid| aid == u.id) {
                    let col = 1 + ap;
                    scaled_active_cols.push((ap, col));
                    for r in &mut self.model.r_core {
                        r.scale_column(col, factor);
                    }
                    for u_h in &mut self.model.u_core {
                        u_h.scale_column(col, factor);
                    }
                    if self.model.cfg.gamma > 0.0 {
                        self.model.v_state.scale_column(col, factor);
                    }
                    for row in &mut self.model.obs_core {
                        for h in row {
                            h.scale_column(col, factor);
                        }
                    }
                }
                if let Some(bp) = self.model.bg_ids.iter().position(|&bid| bid == u.id) {
                    self.model.v_bg.scale_column(1 + bp, factor);
                }
            }
            for (ap, col) in scaled_active_cols {
                self.model.scale_state_core_column(ap, col, factor);
                self.model.phi_proj.scale_column(col, factor);
                for u in &mut self.model.units {
                    if let Some(q) = u.q_proj.get_mut(col) {
                        *q = (*q * factor).clamp(-1e4, 1e4);
                    }
                }
            }
        }
        if expanded {
            self.model.reset_multistep_trackers();
            self.model.shadow_cohort = None;
            self.arbiter_ticket = None;
            self.composite_ticket = None;
        }
        expanded
    }

    /// Fixed-origin linear basis `[1.0, c_1 * x_1, ..., c_m * x_m]` (ZERO cross-action drift!).
    fn linear_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        self.model.linear_features(states)
    }

    /// Fixed-origin background control-variate basis `[1.0, x_{b_1}, ..., x_{b_k}]`.
    fn bg_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(1 + self.model.bg_ids.len());
        phi.push(1.0);
        for &bid in &self.model.bg_ids {
            if self.model.units.iter().any(|x| x.id == bid) {
                phi.push(lookup_state(states, bid));
            } else {
                phi.push(0.0);
            }
        }
        phi
    }

    fn bg_delta_from(&self, phi_bg: &[f64]) -> f64 {
        if !self.model.cfg.enable_predictive_baseline
            || !self.model.has_seen_ipw
            || self.model.bg_ids.is_empty()
        {
            return 0.0;
        }
        self.model.v_bg.predict(phi_bg)
    }

    pub(super) fn unit_means_for(&self, ids: &[u64]) -> Vec<f64> {
        ids.iter()
            .map(|&id| {
                self.model
                    .units
                    .iter()
                    .find(|u| u.id == id)
                    .map_or(0.0, |u| u.x_mean)
            })
            .collect()
    }

    fn sync_bg_baseline(&mut self, pred_valid_inactive: &[bool]) {
        if !self.model.cfg.enable_predictive_baseline || !self.model.has_seen_ipw {
            if !self.model.bg_ids.is_empty() {
                self.model.bg_ids.clear();
                self.model.v_bg = LinRls::new(1, 0.08);
            }
            return;
        }
        let mut desired: Vec<(u64, f64)> = self
            .model
            .units
            .iter()
            .enumerate()
            .filter(|&(idx, u)| {
                u.c == 0.0
                    && !self.model.active_ids.contains(&u.id)
                    && pred_valid_inactive.get(idx).copied().unwrap_or(false)
            })
            .map(|(_, u)| (u.id, u.stat.gain_mean()))
            .collect();
        if desired.len() > MAX_BG_UNITS {
            desired.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            desired.truncate(MAX_BG_UNITS);
        }
        let mut new_bg: Vec<u64> = desired.into_iter().map(|(id, _)| id).collect();
        new_bg.sort_unstable();
        if new_bg != self.model.bg_ids {
            let old_means = self.unit_means_for(&self.model.bg_ids);
            self.model.v_bg =
                self.model
                    .v_bg
                    .rebuild_preserving(&self.model.bg_ids, &old_means, &new_bg, &[]);
            self.model.bg_ids = new_bg;
        }
    }

    #[inline]
    pub(super) fn arm_var_prior(&self) -> f64 {
        self.model.l_full_bg_ema.max(1e-12)
    }

    #[inline]
    pub(super) fn act_min_gain(&self, s_r: Option<f64>) -> f64 {
        0.003 * s_r.unwrap_or(CANON_VAR).sqrt()
    }

    fn sync_active_core(&mut self) {
        let old_means = self.unit_means_for(&self.model.active_ids);
        self.sync_active_core_with_old_means(&old_means, &[], &[], &[]);
    }

    fn validate_action_probs<'a>(
        &mut self,
        action_probs: Option<&'a [f64]>,
        act: usize,
    ) -> (Option<&'a [f64]>, Option<f64>) {
        let act_dim = self.model.cfg.act_dim;
        let valid_probs: Option<&'a [f64]> = if self.model.cfg.enable_action_value
            && act_dim >= 2
            && let Some(ps) = action_probs
            && ps.len() == act_dim
            && ps.iter().all(|&p| p.is_finite() && p >= 0.0)
            && (ps.iter().sum::<f64>() - 1.0).abs() <= 1e-4
        {
            self.model.has_seen_ipw = true;
            Some(ps)
        } else {
            None
        };
        let full_ipw_mu = valid_probs.and_then(|ps| {
            if ps.iter().all(|&p| p >= IPW_MIN_PROB) {
                Some(ps[act])
            } else {
                None
            }
        });
        (valid_probs, full_ipw_mu)
    }

    fn push_nomination_frame(
        &mut self,
        obs: Vec<f64>,
        prev_act: Option<usize>,
        outcome: f64,
        substep_states: Vec<Vec<(u64, f64)>>,
        act: usize,
        err_r_bg: f64,
        err_obs: &[f64],
    ) {
        if substep_states.is_empty() {
            return;
        }
        let mut err_vec = Vec::with_capacity(1 + err_obs.len());
        err_vec.push(err_r_bg);
        err_vec.extend_from_slice(err_obs);
        let frame = HistFrame {
            obs,
            prev_act,
            outcome,
            substep_states,
            act,
            err_vec,
        };
        if self.hist.len() < HIST_LEN {
            self.hist.push(frame);
        } else {
            let p = self.hist_pos;
            self.hist[p] = frame;
            self.hist_pos = (p + 1) % HIST_LEN;
        }
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn leave_one_active_out(
        &self,
        states_before: &[(u64, f64)],
        phi_before: &[f64],
        q_full: &[f64],
        r_pred: f64,
        obs_preds: &[f64],
        pred_obs_on: bool,
        act: usize,
        use_td: bool,
        gamma: f64,
    ) -> (
        Vec<Vec<f64>>,
        Vec<f64>,
        Vec<Vec<f64>>,
        Vec<bool>,
        Vec<(u64, f64, bool)>,
    ) {
        let act_dim = self.model.cfg.act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let n_active = self.model.active_ids.len();
        let refit_loo = self.model.cfg.probes.p1_refit_loo;
        let mut q_minus_active: Vec<Vec<f64>> = Vec::with_capacity(n_active);
        let mut r_minus_active: Vec<f64> = Vec::with_capacity(n_active);
        let mut obs_minus_active: Vec<Vec<f64>> = Vec::with_capacity(n_active);
        let mut active_protected: Vec<bool> = Vec::with_capacity(n_active);
        let mut active_nonfixed: Vec<(u64, f64, bool)> = Vec::new();
        for (ap, &aid) in self.model.active_ids.iter().enumerate() {
            let (xc, c_b, fixed, act_prot, ag) =
                self.model.units.iter().find(|u| u.id == aid).map_or(
                    (0.0, 0.0, true, true, 0.0),
                    |u| {
                        (
                            lookup_state(states_before, u.id) - u.x_mean,
                            u.c,
                            u.fixed_seed,
                            u.fixed_seed || u.act_proven,
                            u.act_stat.total_gain(),
                        )
                    },
                );
            let (qm, rm, om) = if refit_loo && c_b > 0.0 {
                let qm = (0..act_dim)
                    .map(|a| {
                        let r_m = self.model.r_core[a].predict_without(1 + ap, phi_before);
                        let u_m = if use_td {
                            self.model.u_core[a].predict_without(1 + ap, phi_before)
                        } else {
                            0.0
                        };
                        r_m + gamma * u_m
                    })
                    .collect();
                let rm = self.model.r_core[act].predict_without(1 + ap, phi_before);
                let om = if pred_obs_on {
                    (0..obs_dim)
                        .map(|d| self.model.obs_core[act][d].predict_without(1 + ap, phi_before))
                        .collect()
                } else {
                    Vec::new()
                };
                (qm, rm, om)
            } else {
                let qm = (0..act_dim)
                    .map(|a| {
                        let wr = self.model.r_core[a].weight(1 + ap);
                        let wu = if use_td {
                            self.model.u_core[a].weight(1 + ap)
                        } else {
                            0.0
                        };
                        q_full[a] - c_b * (wr + gamma * wu) * xc
                    })
                    .collect();
                let rm = r_pred - c_b * self.model.r_core[act].weight(1 + ap) * xc;
                let om = if pred_obs_on {
                    (0..obs_dim)
                        .map(|d| obs_preds[d] - c_b * self.model.obs_core[act][d].weight(1 + ap) * xc)
                        .collect()
                } else {
                    Vec::new()
                };
                (qm, rm, om)
            };
            q_minus_active.push(qm);
            r_minus_active.push(rm);
            obs_minus_active.push(om);
            active_protected.push(act_prot);
            if !fixed {
                active_nonfixed.push((aid, ag, act_prot));
            }
        }
        active_nonfixed.sort_by(|a, b| {
            a.2.cmp(&b.2)
                .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.0.cmp(&b.0))
        });
        (
            q_minus_active,
            r_minus_active,
            obs_minus_active,
            active_protected,
            active_nonfixed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn adaptive_alpha_grad(
        r_core_act: &LinRls,
        obs_core_act: Option<&[LinRls]>,
        l_full_bg_ema: f64,
        ap: usize,
        c_before: f64,
        sens: f64,
        err_r_bg: f64,
        s_r_pre: Option<f64>,
        err_obs: &[f64],
        s_obs_pre: &[Option<f64>],
        active_obs_var_cnt: usize,
        inv_obs_var_cnt: f64,
    ) -> f64 {
        let mut grad_sum = 0.0;
        if let Some(sr) = s_r_pre {
            let wr = r_core_act.weight(1 + ap);
            grad_sum += err_r_bg * c_before * wr * sens / l_full_bg_ema.max(sr * 1e-6);
        }
        if let Some(obs_heads) = obs_core_act
            && active_obs_var_cnt > 0
        {
            for (d, &eo) in err_obs.iter().enumerate() {
                let Some(so) = s_obs_pre[d] else {
                    continue;
                };
                let wo = obs_heads[d].weight(1 + ap);
                grad_sum += (eo * c_before * wo * sens / so) * inv_obs_var_cnt;
            }
        }
        grad_sum.clamp(-2.0, 2.0)
    }

    fn update_unit_post_stats(
        u: &mut UniUnit,
        x_raw: f64,
        x_perp: f64,
        k_proj: &[f64],
        is_free_inactive: bool,
    ) {
        u.age += 1;
        let bm = (1.0 / (u.age as f64)).max(0.005);
        let dx = x_raw - u.x_mean;
        u.x_mean += bm * dx;
        u.x_var = ((1.0 - bm) * u.x_var + bm * dx * (x_raw - u.x_mean)).max(0.0);
        if is_free_inactive {
            for (q, &k) in u.q_proj.iter_mut().zip(k_proj.iter()) {
                *q = (*q + x_perp * k).clamp(-1e4, 1e4);
            }
            u.x_perp_var = ((1.0 - bm) * u.x_perp_var + bm * x_perp * x_perp).max(0.0);
        } else {
            u.x_perp_var = u.x_var;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_readouts_and_variances(
        &mut self,
        act: usize,
        reward: f64,
        next_obs: &[f64],
        terminal: bool,
        pred_obs_on: bool,
        phi_before: &[f64],
        phi_bg: &[f64],
        r_pred: f64,
        l_base_raw: f64,
        err_obs: &[f64],
        err_ob_raw: &[f64],
        use_td: bool,
        v_next_obs: f64,
        u_target: f64,
    ) {
        let obs_dim = self.model.cfg.obs_dim;
        let had_prev_act = self.model.act_n[act] > 0;
        self.model.act_n[act] += 1;
        let base_lr = (1.0 / (self.model.act_n[act] as f64)).max(0.01);
        self.model.base_r[act] += base_lr * (reward - self.model.base_r[act]);
        if had_prev_act {
            self.model.r_var_n += 1;
            let rv_lr = (1.0 / (self.model.r_var_n as f64)).max(0.01);
            self.model.r_var_ema = (1.0 - rv_lr) * self.model.r_var_ema + rv_lr * l_base_raw;
        }

        let base_lam = self.model.cfg.readout_lambda.clamp(0.5, 0.9999);
        self.model.r_core[act].update_with_mode(
            phi_before,
            reward,
            base_lam,
            self.model.cfg.enable_adaptive_rls,
        );
        if pred_obs_on {
            for (d, &yo) in next_obs.iter().take(obs_dim).enumerate() {
                self.model.obs_base[act][d] += base_lr * (yo - self.model.obs_base[act][d]);
                if had_prev_act {
                    self.model.obs_var_n[d] += 1;
                    let ov_lr = (1.0 / (self.model.obs_var_n[d] as f64)).max(0.01);
                    let eob2 = err_ob_raw[d] * err_ob_raw[d];
                    let eor2 = err_obs[d] * err_obs[d];
                    self.model.obs_var_ema[d] =
                        (1.0 - ov_lr) * self.model.obs_var_ema[d] + ov_lr * eob2;
                    self.model.obs_res_ema[d] =
                        (1.0 - ov_lr) * self.model.obs_res_ema[d] + ov_lr * eor2;
                }
                if yo.is_finite() {
                    self.model.obs_bounds[d] = Some(match self.model.obs_bounds[d] {
                        Some((lo, hi)) => (lo.min(yo), hi.max(yo)),
                        None => (yo, yo),
                    });
                }
                self.model.obs_core[act][d].update_with_mode(
                    phi_before,
                    yo,
                    base_lam,
                    self.model.cfg.enable_adaptive_rls,
                );
            }
            if let Some(state_heads) = self.model.state_core.get_mut(act) {
                for (&aid, sh) in self.model.active_ids.iter().zip(state_heads.iter_mut()) {
                    let next_x = lookup_state(&self.rt.states, aid);
                    sh.update_with_mode(
                        phi_before,
                        next_x,
                        base_lam,
                        self.model.cfg.enable_adaptive_rls,
                    );
                }
            }
        }
        if self.model.cfg.enable_predictive_baseline
            && self.model.has_seen_ipw
            && !self.model.bg_ids.is_empty()
        {
            self.model.v_bg.update(phi_bg, reward - r_pred, AUX_LAMBDA);
        }
        if use_td {
            if !terminal {
                self.model
                    .v_state
                    .update(phi_before, v_next_obs, AUX_LAMBDA);
                self.model.u_core[act].update(phi_before, u_target, AUX_LAMBDA);
            } else {
                self.model.u_core[act].update(phi_before, 0.0, AUX_LAMBDA);
            }
        }
    }

    pub fn query_reward(&self, act: usize) -> f64 {
        self.model.query_reward_from(&self.rt.states, act)
    }

    pub fn query_q_values(&self) -> Vec<f64> {
        self.model.query_q_values_from(&self.rt.states)
    }

    pub fn query_next_obs(&self, act: usize) -> Option<Vec<f64>> {
        self.model.query_next_obs_from(&self.rt.states, act)
    }

    pub fn query_action(&self) -> Option<usize> {
        greedy_argmax(&self.query_q_values())
    }

    pub fn query_action_policy(&self, base_eps: f64) -> (Vec<f64>, bool) {
        let act_dim = self.model.cfg.act_dim;
        if act_dim == 0 {
            return (Vec::new(), false);
        }
        let eps = base_eps.clamp(0.0, 1.0);
        let q_full = self.query_q_values();
        let base_p = eps / (act_dim as f64);
        let probs = match greedy_argmax(&q_full) {
            Some(g) => (0..act_dim)
                .map(|a| if a == g { (1.0 - eps) + base_p } else { base_p })
                .collect(),
            None => vec![1.0 / (act_dim as f64); act_dim],
        };
        (probs, false)
    }

    pub fn step_transition(
        &mut self,
        act: usize,
        reward: f64,
        next_obs: &[f64],
        terminal: bool,
        learn: bool,
    ) {
        self.step_transition_with_policy(act, None, reward, next_obs, terminal, learn);
    }

    pub fn step_transition_with_prob(
        &mut self,
        act: usize,
        exec_prob: Option<f64>,
        reward: f64,
        next_obs: &[f64],
        terminal: bool,
        learn: bool,
    ) {
        let act_dim = self.model.cfg.act_dim;
        if act_dim == 2
            && act < 2
            && let Some(mu) = exec_prob
            && (0.0..=1.0).contains(&mu)
        {
            let mut probs = [1.0 - mu, 1.0 - mu];
            probs[act] = mu;
            self.step_transition_with_policy(act, Some(&probs), reward, next_obs, terminal, learn);
        } else {
            self.step_transition_with_policy(act, None, reward, next_obs, terminal, learn);
        }
    }

    pub fn step_transition_with_policy(
        &mut self,
        act: usize,
        action_probs: Option<&[f64]>,
        reward: f64,
        next_obs: &[f64],
        terminal: bool,
        learn: bool,
    ) {
        let act_dim = self.model.cfg.act_dim;
        if act >= act_dim {
            return;
        }
        let outcome = if self.model.cfg.observe_outcome {
            reward.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if !learn {
            if terminal {
                self.reset_episode();
            } else {
                let _ = advance_runtime(
                    &self.model,
                    &mut self.rt,
                    next_obs,
                    Some(act),
                    outcome,
                    None,
                );
            }
            self.arbiter_ticket = None;
            self.composite_ticket = None;
            return;
        }

        // Expand monotonic power-of-two observation envelope on tick 0 if initial obs exceeded 1.0
        if self.model.step == 0 && !self.rt.last_obs.is_empty() {
            let init_obs = self.rt.last_obs.clone();
            self.maybe_expand_obs_scale(&init_obs);
        }

        // 1. Snapshot pre-transition state & fixed-origin predictions across all active heads.
        let mut states_before = self.rt.states.clone();
        let mut v_states_before = self.rt.v_states.clone();
        let substep_snaps_before = self.rt.last_substep_states.clone();
        let obs_before_scaled: Vec<f64> = self
            .rt
            .last_obs
            .iter()
            .enumerate()
            .map(|(d, &v)| {
                let sc = self.model.obs_scale.get(d).copied().unwrap_or(1.0).max(1.0);
                (v / sc).clamp(-1.0, 1.0)
            })
            .collect();
        let prev_act_before = self.rt.last_prev_act;
        let outcome_before = self.rt.last_outcome;
        let mut phi_before = self.linear_features(&states_before);
        let gamma = self.model.cfg.gamma;
        let use_td = gamma > 0.0 && self.model.u_core.len() == act_dim;
        let obs_dim = self.model.cfg.obs_dim;
        let pred_obs_on = !terminal
            && self.model.cfg.predict_obs
            && !self.model.obs_core.is_empty()
            && next_obs.len() >= obs_dim;

        // Strictly pre-observation target variance estimates `S_{k, t-1}` (updated ONLY AFTER crediting!).
        let s_r_pre: Option<f64> = if self.model.r_var_n >= 2 && self.model.r_var_ema > 1e-16 {
            Some(self.model.r_var_ema)
        } else {
            None
        };
        let s_obs_pre: Vec<Option<f64>> = (0..obs_dim)
            .map(|d| {
                if pred_obs_on && self.model.obs_var_n[d] >= 2 && self.model.obs_var_ema[d] > 1e-16
                {
                    Some(self.model.obs_var_ema[d])
                } else {
                    None
                }
            })
            .collect();
        // Pre-observation residual variance `R_{d, t-1}` for incremental marginal `g_o_pot`:
        // identical to `S_{d, t-1}` on white noise (zero active units), while allowing 2nd-order
        // physical terms (e.g. hidden velocity on smooth position) to pass `ACTIVATE_MIN_GAIN`.
        let s_obs_res_pre: Vec<Option<f64>> = (0..obs_dim)
            .map(|d| {
                let so = s_obs_pre[d]?;
                let res = self.model.obs_res_ema[d];
                if res > 0.0 {
                    Some(res.clamp(1e-4 * so, so))
                } else {
                    Some(so)
                }
            })
            .collect();
        let active_obs_var_cnt = s_obs_pre.iter().filter(|x| x.is_some()).count();
        let inv_obs_var_cnt = if active_obs_var_cnt > 0 {
            1.0 / (active_obs_var_cnt as f64)
        } else {
            0.0
        };

        let r_preds: Vec<f64> = (0..act_dim)
            .map(|a| self.model.r_core[a].predict(&phi_before))
            .collect();
        let u_preds: Vec<f64> = if use_td {
            (0..act_dim)
                .map(|a| self.model.u_core[a].predict(&phi_before))
                .collect()
        } else {
            vec![0.0; act_dim]
        };
        let q_full: Vec<f64> = (0..act_dim)
            .map(|a| r_preds[a] + if use_td { gamma * u_preds[a] } else { 0.0 })
            .collect();
        let r_pred = r_preds[act];
        let u_pred = u_preds[act];
        let v_base_pred = if use_td {
            self.model.v_state.predict(&phi_before)
        } else {
            0.0
        };
        let obs_preds: Vec<f64> = if pred_obs_on {
            self.model.obs_core[act]
                .iter()
                .map(|h| h.predict(&phi_before))
                .collect()
        } else {
            Vec::new()
        };
        let b_state = if act_dim > 0 {
            r_preds.iter().sum::<f64>() / (act_dim as f64)
        } else {
            0.0
        };
        let phi_bg = self.bg_features(&states_before);
        let bg_delta = self.bg_delta_from(&phi_bg);
        let b_state_bg = b_state + bg_delta;
        let pi_full = greedy_argmax(&q_full);

        let (valid_probs, full_ipw_mu) = self.validate_action_probs(action_probs, act);

        // 2. Advance online multi-step rollout arbiter & 2-step compositional `G(lambda)` audit
        //    BEFORE updating model weights, then advance fast dynamics to next state.
        if pred_obs_on {
            self.step_rollout_arbiter(act, next_obs, true);
            self.step_composite_audit(
                &states_before,
                act,
                next_obs,
                &s_obs_pre,
                action_probs,
                true,
            );
        }
        if !terminal && self.maybe_expand_obs_scale(next_obs) {
            states_before = self.rt.states.clone();
            v_states_before = self.rt.v_states.clone();
            phi_before = self.linear_features(&states_before);
        }
        let mut direct_carry = Vec::new();
        let (v_next_obs, u_target) = if terminal {
            self.reset_episode();
            (0.0, 0.0)
        } else {
            direct_carry = advance_runtime(
                &self.model,
                &mut self.rt,
                next_obs,
                Some(act),
                outcome,
                None,
            );
            if use_td {
                let qs_next = self.query_q_values();
                let v_next = qs_next
                    .into_iter()
                    .fold(f64::NEG_INFINITY, f64::max)
                    .clamp(-10.0, 10.0);
                (v_next, v_next - v_base_pred)
            } else {
                (0.0, 0.0)
            }
        };

        // 3. Organism-level dimensionless prediction surplus (`0.25 * Delta_L / S_{k, t-1}`).
        let err_r = reward - r_pred;
        let err_r_bg = reward - (r_pred + bg_delta);
        let l_full_raw = err_r * err_r;
        let l_full_bg_raw = err_r_bg * err_r_bg;
        let err_base = reward - self.model.base_r[act];
        let l_base_raw = err_base * err_base;

        let (l_r_norm, l_r_base_norm) = if let Some(sr) = s_r_pre {
            (CANON_VAR * l_full_raw / sr, CANON_VAR * l_base_raw / sr)
        } else {
            (0.0, 0.0)
        };
        let l_r_bg_norm = if let Some(sr) = s_r_pre {
            CANON_VAR * l_full_bg_raw / sr
        } else {
            0.0
        };

        let mut err_obs = Vec::new();
        let mut err_ob_raw = Vec::new();
        let mut l_obs_norm = 0.0;
        let mut l_obs_base_norm = 0.0;
        let mut l_obs_raw_mean = 0.0;
        if pred_obs_on {
            err_obs.reserve(obs_dim);
            err_ob_raw.reserve(obs_dim);
            let inv_d = 1.0 / (obs_dim as f64);
            for d in 0..obs_dim {
                let eo = next_obs[d] - obs_preds[d];
                let eob = next_obs[d] - self.model.obs_base[act][d];
                err_obs.push(eo);
                err_ob_raw.push(eob);
                l_obs_raw_mean += eo * eo * inv_d;
                if let Some(so) = s_obs_pre[d] {
                    l_obs_norm += CANON_VAR * (eo * eo / so) * inv_obs_var_cnt;
                    l_obs_base_norm += CANON_VAR * (eob * eob / so) * inv_obs_var_cnt;
                }
            }
        }
        let s_ext_step = (l_r_base_norm - l_r_norm) + (l_obs_base_norm - l_obs_norm);
        self.model.ext_surplus_ema =
            (1.0 - SURPLUS_EMA) * self.model.ext_surplus_ema + SURPLUS_EMA * s_ext_step;
        self.model.l_full_ema =
            (1.0 - SURPLUS_EMA) * self.model.l_full_ema + SURPLUS_EMA * (l_r_norm + l_obs_norm);
        self.model.l_full_bg_ema =
            (1.0 - SURPLUS_EMA) * self.model.l_full_bg_ema + SURPLUS_EMA * l_full_bg_raw;
        if pred_obs_on {
            self.model.l_obs_ema =
                (1.0 - SURPLUS_EMA) * self.model.l_obs_ema + SURPLUS_EMA * l_obs_raw_mean;
        }
        if let Some(mu) = full_ipw_mu {
            let s_act_org = (policy_prob(pi_full, act, act_dim) - 1.0 / (act_dim as f64)) / mu
                * (reward - b_state_bg);
            let s_act_norm = if let Some(sr) = s_r_pre {
                0.5 * s_act_org / sr.sqrt()
            } else {
                s_act_org
            };
            self.model.ext_act_surplus_ema =
                (1.0 - SURPLUS_EMA) * self.model.ext_act_surplus_ema + SURPLUS_EMA * s_act_norm;
        }

        let mastery_silence = valid_probs.is_some_and(|ps| {
            ps.iter().copied().fold(0.0f64, f64::max) > 0.99 && (l_r_bg_norm + l_obs_norm) <= 0.01
        });

        // Record scaled experience frame for ring-rotation-invariant nomination.
        self.push_nomination_frame(
            obs_before_scaled,
            prev_act_before,
            outcome_before,
            substep_snaps_before,
            act,
            err_r_bg,
            &err_obs,
        );

        // Precompute exact zero-mean leave-one-active-out Q, r, & obs predictions.
        let n_active = self.model.active_ids.len();
        let cap = self.model.cfg.max_active_units.max(1);
        let core_full = n_active >= cap;
        let (q_minus_active, r_minus_active, obs_minus_active, active_protected, active_nonfixed) =
            self.leave_one_active_out(
                &states_before,
                &phi_before,
                &q_full,
                r_pred,
                &obs_preds,
                pred_obs_on,
                act,
                use_td,
                gamma,
            );

        let refit_loo = self.model.cfg.probes.p1_refit_loo;
        let joint_share = !refit_loo && self.model.cfg.probes.p1_joint_share;
        let (z_r_sum, z_o_sum) = if joint_share {
            let mut zrs = 0.0;
            let mut zos = if pred_obs_on {
                vec![0.0; obs_dim]
            } else {
                Vec::new()
            };
            for (ap, &aid) in self.model.active_ids.iter().enumerate() {
                let Some(u) = self.model.units.iter().find(|x| x.id == aid) else {
                    continue;
                };
                let xc_a = lookup_state(&states_before, aid) - u.x_mean;
                zrs += u.c * self.model.r_core[act].weight(1 + ap) * xc_a;
                if pred_obs_on {
                    for (d, zos_d) in zos.iter_mut().enumerate().take(obs_dim) {
                        *zos_d += u.c * self.model.obs_core[act][d].weight(1 + ap) * xc_a;
                    }
                }
            }
            (zrs, zos)
        } else {
            (0.0, Vec::new())
        };
        let mut deferred_drops: Vec<(usize, u64, f64)> = Vec::new();

        // 4. Unified prospective evaluation for ALL units (dimensionless pred + IPW + deployable swaps).
        let g2 = gamma * gamma;
        let cur_step = self.model.step;
        let act_gated_full = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let var_prior = self.arm_var_prior();
        let min_act_gain = self.act_min_gain(s_r_pre);

        // Precompute shared FWL RLS projection gain vector on `phi_before` (depends ONLY on pre-transition
        // active state, strictly causal and shared across all inactive units in O(m^2)).
        let k_proj = self.model.phi_proj.step_gain(&phi_before, 0.995);

        let mut step_actual_g = vec![0.0; self.model.units.len()];
        let mut step_act_g = vec![0.0; self.model.units.len()];
        let mut pred_valid_inactive = vec![false; self.model.units.len()];
        let mut unit_mastery_flags = vec![false; self.model.units.len()];
        let mut step_max_c = 0.0f64;
        let mut core_dirty = false;
        let mut newly_activated_warm: Vec<(u64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>)> =
            Vec::new();
        let mut best_act_swap: Option<(u64, u64, f64, Vec<f64>, f64)> = None;
        let mut best_pred_swap: Option<(u64, u64, f64, Vec<f64>, Vec<Vec<f64>>, f64)> = None;

        // Precompute exact FWL orthogonalized features for all units, then audit generalized
        // innovations `i -> innov_j` strictly onto externally-grounded active targets.
        let mut x_perp_by_unit = Vec::with_capacity(self.model.units.len());
        for u in &mut self.model.units {
            let x_raw = lookup_state(&states_before, u.id);
            let xc = x_raw - u.x_mean;
            let in_active_or_bg =
                self.model.active_ids.contains(&u.id) || self.model.bg_ids.contains(&u.id);
            if u.q_proj.len() != phi_before.len() {
                u.q_proj = vec![0.0; phi_before.len()];
                if !u.q_proj.is_empty() {
                    u.q_proj[0] = u.x_mean;
                }
            }
            let x_perp = if in_active_or_bg {
                xc
            } else {
                let mut proj = 0.0;
                for (&q, &p) in u.q_proj.iter().zip(phi_before.iter()) {
                    proj += q * p;
                }
                x_raw - proj
            };
            x_perp_by_unit.push(x_perp);
        }
        let (state_promo, state_stay) = if !terminal && pred_obs_on {
            self.audit_grounded_innovations(&states_before, &direct_carry, &x_perp_by_unit, act)
        } else {
            (
                vec![false; self.model.units.len()],
                vec![false; self.model.units.len()],
            )
        };

        for (idx, u) in self.model.units.iter_mut().enumerate() {
            let x_raw = lookup_state(&states_before, u.id);
            let xc = x_raw - u.x_mean;
            let c_before = u.c;
            let active_pos = self.model.active_ids.iter().position(|&aid| aid == u.id);
            let bg_pos = self.model.bg_ids.iter().position(|&bid| bid == u.id);
            let x_perp = x_perp_by_unit[idx];

            let (
                g_r_pot,
                g_u_pot,
                g_o_pot,
                g_r_act,
                g_u_act,
                g_o_act,
                count_sample,
                unit_mastery,
                active_contrib,
                obs_ch_g,
            ) = if let Some(ap) = active_pos {
                let wr = self.model.r_core[act].weight(1 + ap);
                let wu = if use_td {
                    self.model.u_core[act].weight(1 + ap)
                } else {
                    0.0
                };
                let zr = wr * xc;
                let zu = wu * xc;
                let e_mr = reward - (r_pred + bg_delta - c_before * zr);
                let e_mu = u_target - (u_pred - c_before * zu);
                let (grp, gra, l_mr_norm, rel_zr) = if refit_loo {
                    let e_mr_rf = reward - (r_minus_active[ap] + bg_delta);
                    let dz = q_full
                        .iter()
                        .zip(q_minus_active[ap].iter())
                        .map(|(qf, qm)| (qf - qm).abs())
                        .fold((r_pred - r_minus_active[ap]).abs(), f64::max);
                    if let Some(sr) = s_r_pre {
                        let gp =
                            CANON_VAR * (e_mr_rf * e_mr_rf - err_r_bg * err_r_bg) / sr;
                        (
                            gp.clamp(-1.0, 1.0),
                            gp.clamp(-1.0, 1.0),
                            CANON_VAR * e_mr_rf * e_mr_rf / sr,
                            dz / sr.sqrt(),
                        )
                    } else {
                        (0.0, 0.0, 0.0, dz / CANON_VAR.sqrt())
                    }
                } else if joint_share {
                    if let Some(sr) = s_r_pre {
                        let gp = CANON_VAR * (zr * (2.0 * err_r_bg + z_r_sum)) / sr;
                        (
                            gp.clamp(-1.0, 1.0),
                            gp.clamp(-1.0, 1.0),
                            CANON_VAR * e_mr * e_mr / sr,
                            zr.abs() / sr.sqrt(),
                        )
                    } else {
                        (0.0, 0.0, 0.0, zr.abs() / CANON_VAR.sqrt())
                    }
                } else if let Some(sr) = s_r_pre {
                    let gp = CANON_VAR * (e_mr * e_mr - (e_mr - zr).powi(2)) / sr;
                    let ga = CANON_VAR * (e_mr * e_mr - (e_mr - c_before * zr).powi(2)) / sr;
                    (
                        gp.clamp(-1.0, 1.0),
                        ga.clamp(-1.0, 1.0),
                        CANON_VAR * e_mr * e_mr / sr,
                        zr.abs() / sr.sqrt(),
                    )
                } else {
                    (0.0, 0.0, 0.0, zr.abs() / CANON_VAR.sqrt())
                };
                let gup = if use_td {
                    (e_mu * e_mu - (e_mu - zu).powi(2)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let gua = if use_td {
                    (e_mu * e_mu - (e_mu - c_before * zu).powi(2)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let mut gop = 0.0;
                let mut goa = 0.0;
                let mut max_rel_zo = 0.0f64;
                let mut l_mo_norm = 0.0;
                let mut obs_ch_g = Vec::new();
                if pred_obs_on && active_obs_var_cnt > 0 {
                    obs_ch_g.reserve(obs_dim);
                    for d in 0..obs_dim {
                        let Some(so) = s_obs_pre[d] else {
                            obs_ch_g.push(None);
                            continue;
                        };
                        let s_res = s_obs_res_pre[d].unwrap_or(so);
                        let (gd, goa_d, e_mo_d, dz_o) = if refit_loo {
                            let e_mo_rf = next_obs[d] - obs_minus_active[ap][d];
                            let eo = err_obs[d];
                            let dl = e_mo_rf * e_mo_rf - eo * eo;
                            (
                                (CANON_VAR * dl / s_res).clamp(-1.0, 1.0),
                                CANON_VAR * (dl / so) * inv_obs_var_cnt,
                                e_mo_rf,
                                (obs_preds[d] - obs_minus_active[ap][d]).abs(),
                            )
                        } else if joint_share {
                            let wo = self.model.obs_core[act][d].weight(1 + ap);
                            let zo = wo * xc;
                            let eo = err_obs[d];
                            let dl = zo * (2.0 * eo + z_o_sum[d]);
                            let e_mo = next_obs[d] - (obs_preds[d] - c_before * zo);
                            (
                                (CANON_VAR * dl / s_res).clamp(-1.0, 1.0),
                                CANON_VAR * (dl / so) * inv_obs_var_cnt,
                                e_mo,
                                zo.abs(),
                            )
                        } else {
                            let wo = self.model.obs_core[act][d].weight(1 + ap);
                            let zo = wo * xc;
                            let e_mo = next_obs[d] - (obs_preds[d] - c_before * zo);
                            (
                                (CANON_VAR * (e_mo * e_mo - (e_mo - zo).powi(2)) / s_res)
                                    .clamp(-1.0, 1.0),
                                CANON_VAR
                                    * ((e_mo * e_mo - (e_mo - c_before * zo).powi(2)) / so)
                                    * inv_obs_var_cnt,
                                e_mo,
                                zo.abs(),
                            )
                        };
                        max_rel_zo = max_rel_zo.max(dz_o / so.sqrt());
                        l_mo_norm += CANON_VAR * (e_mo_d * e_mo_d / so) * inv_obs_var_cnt;
                        obs_ch_g.push(Some(gd));
                        gop += gd * inv_obs_var_cnt;
                        goa += goa_d;
                    }
                    gop = gop.clamp(-1.0, 1.0);
                    goa = goa.clamp(-1.0, 1.0);
                }
                let ac = rel_zr > 0.04 || zu.abs() > 0.02 || max_rel_zo > 0.04;
                let um = mastery_silence && u.proven && ac;
                let valid = !um
                    && (l_mr_norm > 1e-4
                        || (use_td && e_mu * e_mu > 1e-4)
                        || l_mo_norm > 1e-4
                        || !ac);

                let pi_minus = greedy_argmax(&q_minus_active[ap]);
                if let Some(ps) = valid_probs
                    && pair_positivity(pi_full, pi_minus, ps)
                {
                    let (dw, which) = disagreement_arms(pi_full, pi_minus, act, act_dim);
                    u.act_stat
                        .observe(dw, which, 1.0 / ps[act], reward - b_state_bg, true);
                }
                if let Some(mu) = full_ipw_mu {
                    let ga = (policy_prob(pi_full, act, act_dim)
                        - policy_prob(pi_minus, act, act_dim))
                        / mu
                        * (reward - b_state_bg);
                    step_act_g[idx] = if let Some(sr) = s_r_pre {
                        0.5 * ga / sr.sqrt()
                    } else {
                        ga
                    };
                }
                (grp, gup, gop, gra, gua, goa, valid, um, ac, obs_ch_g)
            } else {
                let zr = u.w_trial[act] * x_perp;
                let zu = if use_td { u.u_trial[act] * x_perp } else { 0.0 };
                let e_u = u_target - u_pred;
                let self_bg_term = if let Some(bp) = bg_pos {
                    self.model.v_bg.weight(1 + bp) * xc
                } else {
                    0.0
                };
                let e_pred_ref = if bg_pos.is_some() {
                    reward - (r_pred + bg_delta - self_bg_term)
                } else {
                    err_r_bg
                };
                let grp = if let Some(sr) = s_r_pre {
                    let pred_term = if bg_pos.is_some() { self_bg_term } else { zr };
                    let g = CANON_VAR
                        * (e_pred_ref * e_pred_ref - (e_pred_ref - pred_term).powi(2))
                        / sr;
                    g.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let gup = if use_td {
                    (e_u * e_u - (e_u - zu).powi(2)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let mut gop = 0.0;
                let mut obs_ch_g = Vec::new();
                if pred_obs_on && active_obs_var_cnt > 0 && u.w_obs_trial.len() == act_dim {
                    obs_ch_g.reserve(obs_dim);
                    for (d, &eo) in err_obs.iter().enumerate() {
                        let Some(s_res) = s_obs_res_pre[d] else {
                            obs_ch_g.push(None);
                            continue;
                        };
                        let zo = u.w_obs_trial[act][d] * x_perp;
                        let gd =
                            (CANON_VAR * (eo * eo - (eo - zo).powi(2)) / s_res).clamp(-1.0, 1.0);
                        obs_ch_g.push(Some(gd));
                        gop += gd * inv_obs_var_cnt;
                    }
                    gop = gop.clamp(-1.0, 1.0);
                }
                let valid = (bg_pos.is_some() || u.w_n[act] >= 16)
                    && (s_r_pre.is_some()
                        || (use_td && e_u * e_u > 1e-4)
                        || active_obs_var_cnt > 0);

                // Bilateral behavioral join (when free) OR deployable swap `M - j + i` (when full).
                if !core_full {
                    u.swap_target = None;
                    if let Some(ps) = valid_probs {
                        let q_join: Vec<f64> = (0..act_dim)
                            .map(|a| {
                                let tu = if use_td { gamma * u.u_trial[a] } else { 0.0 };
                                q_full[a] + (u.w_trial[a] + tu) * x_perp
                            })
                            .collect();
                        let pi_join = greedy_argmax(&q_join);
                        if pair_positivity(pi_join, pi_full, ps) {
                            let (dw, which) = disagreement_arms(pi_join, pi_full, act, act_dim);
                            u.act_stat.observe(
                                dw,
                                which,
                                1.0 / ps[act],
                                reward - b_state_bg,
                                u.w_n[act] >= 16,
                            );
                        }
                    }
                } else if !active_nonfixed.is_empty() {
                    let need_new_target = match u.swap_target {
                        None => true,
                        Some(tid) => {
                            let entry = active_nonfixed.iter().find(|(id, _, _)| *id == tid);
                            match entry {
                                None => true,
                                Some(&(_, _, target_prot)) => {
                                    active_nonfixed.len() > 1
                                        && ((valid_probs.is_some()
                                            && u.swap_stat.min_arm_blocks() >= 8
                                            && u.swap_stat.total_gain() <= min_act_gain)
                                            || (!target_prot
                                                && u.pred_swap_stat.blocks() >= 8
                                                && u.pred_swap_stat.gain_mean()
                                                    <= ACTIVATE_MIN_GAIN))
                                }
                            }
                        }
                    };
                    if need_new_target {
                        let next_tid = if let Some(old_tid) = u.swap_target
                            && let Some(pos) =
                                active_nonfixed.iter().position(|(id, _, _)| *id == old_tid)
                        {
                            active_nonfixed[(pos + 1) % active_nonfixed.len()].0
                        } else {
                            active_nonfixed[0].0
                        };
                        u.swap_target = Some(next_tid);
                        u.swap_stat = TwoArmStat::new();
                        u.pred_swap_stat = super::unified_stats::BlockStat::new();
                        for w in &mut u.w_swap {
                            *w = 0.0;
                        }
                        for s in &mut u.w_swap_sxx {
                            *s = 0.0;
                        }
                        for row in &mut u.w_obs_swap {
                            for w in row {
                                *w = 0.0;
                            }
                        }
                        for n in &mut u.w_swap_n {
                            *n = 0;
                        }
                    }
                    if let Some(tid) = u.swap_target
                        && let Some(ap_j) = self.model.active_ids.iter().position(|&aid| aid == tid)
                    {
                        let target_prot = active_protected[ap_j];
                        let mut pair_ok = false;
                        if let Some(ps) = valid_probs {
                            let q_swap: Vec<f64> = (0..act_dim)
                                .map(|a| q_minus_active[ap_j][a] + u.w_swap[a] * xc)
                                .collect();
                            let pi_swap = greedy_argmax(&q_swap);
                            pair_ok = pair_positivity(pi_swap, pi_full, ps);
                            if pair_ok {
                                let (dw, which) = disagreement_arms(pi_swap, pi_full, act, act_dim);
                                u.swap_stat.observe(
                                    dw,
                                    which,
                                    1.0 / ps[act],
                                    reward - b_state_bg,
                                    u.w_swap_n[act] >= 16,
                                );
                            }
                        }

                        // Deployable predictive swap `M - j + i` vs `M` on unprotected incumbents ONLY
                        let bg_other = bg_delta - self_bg_term;
                        let e_mj = reward - (r_minus_active[ap_j] + bg_other);
                        let zs = u.w_swap[act] * xc;
                        if !target_prot {
                            let mut g_sw = 0.0;
                            if let Some(sr) = s_r_pre {
                                let e_cand_r = e_mj - zs;
                                g_sw +=
                                    CANON_VAR * (err_r_bg * err_r_bg - e_cand_r * e_cand_r) / sr;
                            }
                            if pred_obs_on
                                && active_obs_var_cnt > 0
                                && u.w_obs_swap.len() == act_dim
                            {
                                for d in 0..obs_dim {
                                    let Some(so) = s_obs_pre[d] else {
                                        continue;
                                    };
                                    let e_mj_o = next_obs[d] - obs_minus_active[ap_j][d];
                                    let e_cand_o = e_mj_o - u.w_obs_swap[act][d] * xc;
                                    g_sw += CANON_VAR
                                        * ((err_obs[d] * err_obs[d] - e_cand_o * e_cand_o) / so)
                                        * inv_obs_var_cnt;
                                }
                            }
                            // Strictly unbiased sample inclusion: NEVER filter swap evaluation by
                            // the incumbent's current-step loss (`Propose != Validate` covers sampling).
                            let sw_valid = u.w_swap_n[act] >= 16
                                && (s_r_pre.is_some() || active_obs_var_cnt > 0);
                            u.pred_swap_stat.observe(g_sw.clamp(-1.0, 1.0), sw_valid);
                        }

                        // Post-evaluation exact per-action 1D RLS update of leave-j-out swap weights
                        u.w_swap_sxx[act] = TRIAL_RLS_LAMBDA * u.w_swap_sxx[act] + xc * xc;
                        let lr_swap = 1.0 / (u.w_swap_sxx[act] + 8.0 * u.x_var.max(1e-4));
                        u.w_swap[act] =
                            (u.w_swap[act] + lr_swap * (e_mj - zs) * xc).clamp(-1e6, 1e6);
                        if pred_obs_on && u.w_obs_swap.len() == act_dim {
                            for d in 0..obs_dim {
                                let e_mj_o = next_obs[d] - obs_minus_active[ap_j][d];
                                let zso = u.w_obs_swap[act][d] * xc;
                                u.w_obs_swap[act][d] = (u.w_obs_swap[act][d]
                                    + lr_swap * (e_mj_o - zso) * xc)
                                    .clamp(-1e6, 1e6);
                            }
                        }
                        u.w_swap_n[act] += 1;

                        if !u.fixed_seed && u.x_var >= MIN_X_VAR {
                            if pair_ok
                                && u.swap_stat.passes_with_prior(
                                    MIN_SWAP_BLOCKS,
                                    MIN_SWAP_EFF,
                                    min_act_gain,
                                    ACTIVATE_T_STAT,
                                    var_prior,
                                )
                            {
                                let gm = u.swap_stat.total_gain();
                                if best_act_swap.as_ref().is_none_or(|b| gm > b.2) {
                                    best_act_swap =
                                        Some((u.id, tid, gm, u.w_swap.clone(), u.x_mean));
                                }
                            } else if !target_prot {
                                let t_sw = u.pred_swap_stat.t_stat();
                                let crit_sw =
                                    cornish_fisher_t(ACTIVATE_T_STAT, u.pred_swap_stat.eff_df());
                                if u.pred_swap_stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                                    && u.pred_swap_stat.gain_mean() > ACTIVATE_MIN_GAIN
                                    && t_sw >= crit_sw
                                {
                                    let gm = u.pred_swap_stat.gain_mean();
                                    if best_pred_swap.as_ref().is_none_or(|b| gm > b.2) {
                                        best_pred_swap = Some((
                                            u.id,
                                            tid,
                                            gm,
                                            u.w_swap.clone(),
                                            u.w_obs_swap.clone(),
                                            u.x_mean,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }

                // Exact per-action 1D forgetting-factor RLS FWL trial updates (post-evaluation)
                u.w_sxx[act] = TRIAL_RLS_LAMBDA * u.w_sxx[act] + x_perp * x_perp;
                let lr_rls = 1.0 / (u.w_sxx[act] + 8.0 * u.x_perp_var.max(1e-4));
                u.w_trial[act] =
                    (u.w_trial[act] + lr_rls * (err_r_bg - zr) * x_perp).clamp(-1e6, 1e6);
                if use_td {
                    u.u_trial[act] =
                        (u.u_trial[act] + lr_rls * (e_u - zu) * x_perp).clamp(-1e6, 1e6);
                }
                if pred_obs_on && u.w_obs_trial.len() == act_dim {
                    for (d, &eo) in err_obs.iter().enumerate() {
                        let zo = u.w_obs_trial[act][d] * x_perp;
                        u.w_obs_trial[act][d] =
                            (u.w_obs_trial[act][d] + lr_rls * (eo - zo) * x_perp).clamp(-1e6, 1e6);
                    }
                }
                u.w_n[act] += 1;
                (grp, gup, gop, 0.0, 0.0, 0.0, valid, false, false, obs_ch_g)
            };

            unit_mastery_flags[idx] = unit_mastery;
            step_actual_g[idx] = g_r_act + g_o_act + 0.25 * g2 * g_u_act;
            let stat_rho = if c_before > 0.0 {
                BLOCK_RHO
            } else {
                CAND_BLOCK_RHO
            };
            u.stat.observe_with_rho(
                g_r_pot + g_o_pot + 0.25 * g2 * g_u_pot,
                count_sample,
                stat_rho,
            );
            let obs_rho = if c_before > 0.0 { 0.96 } else { CAND_BLOCK_RHO };
            if u.obs_stat.len() == obs_ch_g.len() {
                for (st_d, &g_opt) in u.obs_stat.iter_mut().zip(obs_ch_g.iter()) {
                    if let Some(gd) = g_opt {
                        st_d.observe_with_rho(gd, count_sample, obs_rho);
                    }
                }
            }

            let t_pred = u.stat.t_stat();
            let min_t_pred = cornish_fisher_t(ACTIVATE_T_STAT, u.stat.eff_df());
            // Symmetric multiplicity-corrected per-channel sensory check (`sqrt(z^2 + 2 ln D)`):
            // zero single-channel privilege, zero cross-channel distractor dilution, exact FWER bound.
            let z_obs_multi = if u.obs_stat.len() > 1 {
                (ACTIVATE_T_STAT * ACTIVATE_T_STAT + 2.0 * (u.obs_stat.len() as f64).ln()).sqrt()
            } else {
                ACTIVATE_T_STAT
            };
            let obs_ch_passed = u.obs_stat.iter().any(|st_d| {
                st_d.blocks() >= ACTIVATE_EVAL_BLOCKS
                    && st_d.gain_mean() > ACTIVATE_MIN_GAIN
                    && st_d.t_stat() >= cornish_fisher_t(z_obs_multi, st_d.eff_df())
            });
            let obs_ch_stay = u
                .obs_stat
                .iter()
                .any(|st_d| st_d.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN && st_d.t_stat() >= 1.5);
            // Dimensionless condition-number guard (`VIF <= 100`, strictly scale-invariant):
            // permits genuine derivative/contrast pairs (`p_t` vs `m_t`, `p` vs `p^2`) while
            // blocking near-degenerate 3rd-copy collinear blowups in closed-loop rollouts.
            let perp_ok = active_pos.is_some()
                || bg_pos.is_some()
                || u.x_perp_var >= 0.01 * u.x_var.max(MIN_X_VAR);
            let pred_passed = u.x_var >= MIN_X_VAR
                && perp_ok
                && ((u.stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                    && u.stat.gain_mean() > ACTIVATE_MIN_GAIN
                    && t_pred >= min_t_pred)
                    || obs_ch_passed);
            if c_before == 0.0 && pred_passed {
                pred_valid_inactive[idx] = true;
            }

            // Persistent behavioral protection: earned via validated action evidence; survives
            // missing IPW / dropped exploration (since `act_stat` freezes when positivity fails),
            // and revokes cleanly when fresh experience destroys action/predictive contribution.
            let act_evidence_holds = active_contrib
                && u.x_var >= MIN_X_VAR
                && u.act_stat.min_arm_blocks() >= 2
                && u.act_stat.total_gain() > 0.5 * min_act_gain
                && u.act_stat.t_stat_with_prior(var_prior) >= 1.5;
            if c_before > 0.0 && !u.fixed_seed {
                let pred_can_revoke = !refit_loo || valid_probs.is_none() || full_ipw_mu.is_some();
                if u.act_stat
                    .passes_with_prior(4, 3.0, min_act_gain, 2.5, var_prior)
                {
                    u.act_proven = true;
                } else if (!unit_mastery && !act_evidence_holds)
                    || (pred_can_revoke
                        && u.stat.blocks() >= 2
                        && u.stat.gain_mean() < -ACTIVATE_MIN_GAIN)
                {
                    u.act_proven = false;
                }
            } else if c_before == 0.0 {
                u.act_proven = false;
            }

            if !u.fixed_seed {
                let act_stay =
                    c_before > 0.0 && (act_evidence_holds || (unit_mastery && u.act_proven));
                let act_join = valid_probs.is_some()
                    && c_before == 0.0
                    && !core_full
                    && u.x_var >= MIN_X_VAR
                    && perp_ok
                    && u.stat.gain_mean() >= -ACTIVATE_MIN_GAIN
                    && u.act_stat.passes_with_prior(
                        MIN_JOIN_BLOCKS,
                        MIN_JOIN_EFF,
                        min_act_gain,
                        ACTIVATE_T_STAT,
                        var_prior,
                    );
                let refit_grace = refit_loo
                    && c_before > 0.0
                    && u.stat.blocks() < 12
                    && u.obs_stat.iter().all(|s| s.blocks() < 12);
                let stay_active = (c_before > 0.0
                    && u.x_var >= MIN_X_VAR
                    && ((u.stat.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN && t_pred >= 1.5)
                        || obs_ch_stay))
                    || act_stay
                    || unit_mastery
                    || state_stay[idx]
                    || refit_grace;
                // Under full capacity, replacements go strictly through validated deployable swaps
                // (`best_act_swap` or unprotected `best_pred_swap`), never unaligned historical gain.
                let ext_join = !core_full && (pred_passed || act_join);
                let latent_join = !core_full && c_before == 0.0 && state_promo[idx];
                let can_activate = ext_join || latent_join;
                if refit_loo && c_before > 0.0 && !can_activate && !stay_active {
                    // Defer active drops to enforce at-most-1 sequential drop per step (prevents
                    // simultaneous double-drop of redundant true copies).
                    let obs_best = u
                        .obs_stat
                        .iter()
                        .map(BlockStat::gain_mean)
                        .fold(u.stat.gain_mean(), f64::max);
                    deferred_drops.push((idx, u.id, obs_best));
                    u.c = 1.0;
                } else {
                    u.c = if !can_activate && !stay_active {
                        0.0
                    } else {
                        1.0
                    };
                }
                if c_before == 0.0 && u.c > 0.0 {
                    if ext_join {
                        u.ext_grounded = true;
                    } else if latent_join {
                        u.ext_grounded = false;
                    }
                    if act_join {
                        u.act_proven = true;
                    }
                } else if u.c > 0.0 && pred_passed {
                    u.ext_grounded = true;
                }
                if u.c == 0.0 {
                    u.act_proven = false;
                    u.ext_grounded = false;
                }
                if (c_before == 0.0) != (u.c == 0.0) {
                    core_dirty = true;
                    if c_before == 0.0 && u.c > 0.0 && (act_gated_full || pred_obs_on) {
                        let qp = if bg_pos.is_some() {
                            vec![u.x_mean]
                        } else {
                            u.q_proj.clone()
                        };
                        newly_activated_warm.push((
                            u.id,
                            u.w_trial.clone(),
                            u.u_trial.clone(),
                            u.w_obs_trial.clone(),
                            qp,
                        ));
                    }
                }
            }

            if u.c > step_max_c {
                step_max_c = u.c;
            }
            if u.c > 0.0 {
                u.last_active_step = cur_step;
            }

            if self.model.cfg.enable_adaptive_alpha
                && let Some(ap) = active_pos
            {
                let v_raw = lookup_state(&v_states_before, u.id);
                let grad = Self::adaptive_alpha_grad(
                    &self.model.r_core[act],
                    if pred_obs_on {
                        Some(&self.model.obs_core[act])
                    } else {
                        None
                    },
                    self.model.l_full_bg_ema,
                    ap,
                    c_before,
                    x_raw - v_raw,
                    err_r_bg,
                    s_r_pre,
                    &err_obs,
                    &s_obs_pre,
                    active_obs_var_cnt,
                    inv_obs_var_cnt,
                );
                if grad != 0.0 {
                    let log_a = (u.alpha.max(0.002).ln() + 0.005 * grad).clamp(0.002f64.ln(), 0.0);
                    u.alpha = log_a.exp();
                }
            }

            // Update running centering, FWL projection, & variances strictly post-evaluation!
            Self::update_unit_post_stats(
                u,
                x_raw,
                x_perp,
                &k_proj,
                active_pos.is_none() && bg_pos.is_none(),
            );
        }

        // Sequential symmetry-breaking active drop for Probe P1 (`p1_refit_loo`):
        // deactivate at most ONE unit (lowest gain, tie-break newest id) and refresh surviving
        // active peers' LOO stats so a non-redundant twin is never killed by stale collinear EMA.
        if refit_loo && !deferred_drops.is_empty() {
            deferred_drops.sort_by(|a, b| {
                a.2.partial_cmp(&b.2)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.1.cmp(&a.1))
            });
            let (drop_idx, drop_id, _) = deferred_drops[0];
            if let Some(du) = self.model.units.get_mut(drop_idx)
                && du.id == drop_id
            {
                du.c = 0.0;
                du.act_proven = false;
                du.ext_grounded = false;
                core_dirty = true;
            }
            for u in &mut self.model.units {
                if u.c > 0.0 && u.id != drop_id {
                    u.stat = BlockStat::new();
                    for st in &mut u.obs_stat {
                        *st = BlockStat::new();
                    }
                }
            }
            step_max_c = self
                .model
                .units
                .iter()
                .map(|u| u.c)
                .fold(0.0f64, f64::max);
        }

        // Evaluate & advance bounded matched-experience shadow cohort BEFORE `M(S)` updates!
        let shadow_dec = if self.model.cfg.probes.p2_shadow_slots > 0 {
            self.step_shadow_competitors(
                &states_before,
                act,
                reward,
                next_obs,
                pred_obs_on,
                err_r_bg,
                &err_obs,
                s_r_pre,
                &s_obs_res_pre,
                active_obs_var_cnt,
                inv_obs_var_cnt,
                bg_delta,
                b_state_bg,
                valid_probs,
                min_act_gain,
                var_prior,
            )
        } else {
            None
        };

        // 5. Update strictly linear fixed-origin RLS heads & post-evaluation target variances `S_{k, t}`.
        self.update_readouts_and_variances(
            act,
            reward,
            next_obs,
            terminal,
            pred_obs_on,
            &phi_before,
            &phi_bg,
            r_pred,
            l_base_raw,
            &err_obs,
            &err_ob_raw,
            use_td,
            v_next_obs,
            u_target,
        );

        // Apply validated deployable replacement (`ShadowDecision` or `M - j + i` / free-slot sync).
        if let Some(dec) = shadow_dec {
            self.apply_shadow_decision(dec, &mut step_max_c);
        } else {
            self.apply_membership_updates(
                cur_step,
                &mut step_max_c,
                best_act_swap,
                best_pred_swap,
                core_dirty,
                newly_activated_warm,
            );
        }
        self.sync_bg_baseline(&pred_valid_inactive);
        if pred_obs_on {
            self.maybe_spawn_arbiter_ticket();
        }

        if step_max_c > self.model.max_c_seen {
            self.model.max_c_seen = step_max_c;
        }
        if step_max_c > 0.0 {
            self.model.active_steps_total += 1;
        }

        // 6. Conserved organism-level energy flow + tight active-cone maintenance.
        self.update_economy(
            &step_actual_g,
            &step_act_g,
            &pred_valid_inactive,
            &unit_mastery_flags,
            full_ipw_mu.is_some(),
            mastery_silence,
        );

        // 7. Slow local structural evolution (with residual-guided nomination & atomic cone GC).
        self.model.step += 1;
        if self.model.cfg.enable_evolution
            && self.model.cfg.mutate_interval > 0
            && self
                .model
                .step
                .is_multiple_of(self.model.cfg.mutate_interval)
        {
            self.evolve_step();
        }
    }
}
