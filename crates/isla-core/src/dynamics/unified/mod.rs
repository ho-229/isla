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

mod dormant;
mod evo;
mod latent;
mod rollout;

use serde::{Deserialize, Serialize};

use super::unified_nom::{HIST_LEN, HistFrame, eval_signed, lookup_state};
use super::unified_stats::{
    BLOCK_RHO, CAND_BLOCK_RHO, IPW_MIN_PROB, KahanSum, LIN_RIDGE, LinRls, TwoArmStat, UniUnit,
    cornish_fisher_t, disagreement_arms, greedy_argmax, pair_positivity, policy_prob,
};
pub use super::unified_stats::{
    CompositeCreditSnap, CompositePolicy, CompositeWinner, DormantMetaSnap, DormantMode,
    ProbeOverrides, RolloutMode, UnifiedDynConfig, UnifiedDynStats, UnifiedUnitInfo,
};
use super::{SignedSrc, Src};
use dormant::{DormantMemoryState, DormantQueryRef};
use latent::{ArbiterTicket, CompositeTicket, CompositeUsageHead, TRIAL_RLS_LAMBDA};
pub use rollout::{RolloutStep, RolloutView};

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
    /// Externally grounded active basis `G_0` (strictly used by `r_core`, `u_core`, `v_state`,
    /// `obs_core`, `q_proj`, `phi_proj`, and `dormant`). Internal `state_promo` units NEVER enter `G_0`.
    ext_active_ids: Vec<u64>,
    /// Full active unit set `G_0 U L` (basis of internal `state_core`, `len <= max_active_units`).
    active_ids: Vec<u64>,
    bg_ids: Vec<u64>,
    retained_roots: Vec<u64>,
    /// Monotonic power-of-two per-channel sensory envelope (starts at 1.0, doubles only on `learn=true`).
    obs_scale: Vec<f64>,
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
    rng: u64,
    #[serde(default)]
    dormant: DormantMemoryState,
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
    pub(super) fn features_for(&self, basis: &[u64], states: &[(u64, f64)]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(1 + basis.len());
        phi.push(1.0);
        for &aid in basis {
            phi.push(lookup_state(states, aid));
        }
        phi
    }

    pub(super) fn linear_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        self.features_for(&self.ext_active_ids, states)
    }

    pub(super) fn state_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        self.features_for(&self.active_ids, states)
    }

    pub(super) fn linear_obs_scale(&self, uid: u64) -> f64 {
        let mut cur = uid;
        for _ in 0..16 {
            let Some(u) = self.units.iter().find(|x| x.id == cur) else {
                return 1.0;
            };
            if u.l != SignedSrc::ONE {
                return 1.0;
            }
            match (u.j.src, u.k.src) {
                (Src::Obs(d), Src::ConstOne) | (Src::ConstOne, Src::Obs(d)) => {
                    return self.obs_scale.get(d).copied().unwrap_or(1.0).max(1.0);
                }
                (Src::Unit(pid), Src::ConstOne) | (Src::ConstOne, Src::Unit(pid)) => {
                    cur = pid;
                }
                _ => return 1.0,
            }
        }
        1.0
    }

    #[inline]
    pub(super) fn dormant_query_ref(&self) -> DormantQueryRef<'_> {
        DormantQueryRef {
            mode: self.cfg.dormant_mode,
            act_dim: self.cfg.act_dim,
            gamma: self.cfg.gamma,
            units: &self.units,
            active_ids: &self.ext_active_ids,
            r_core: &self.r_core,
            u_core: &self.u_core,
        }
    }

    pub(super) fn query_reward_from_ex(
        &self,
        states: &[(u64, f64)],
        act: usize,
        allow_dormant: bool,
    ) -> f64 {
        let Some(head) = self.r_core.get(act) else {
            return 0.0;
        };
        if self.cfg.dormant_mode == DormantMode::Off {
            head.predict_basis(&self.ext_active_ids, states)
        } else {
            let phi = self.linear_features(states);
            let qref = self.dormant_query_ref();
            if allow_dormant {
                let (r_inc, d_dorm) = self
                    .dormant
                    .query_calibrated_reward_parts(&qref, states, &phi, act);
                r_inc + d_dorm
            } else {
                self.dormant.query_incumbent_only_reward(&qref, &phi, act)
            }
        }
    }

    fn query_reward_from(&self, states: &[(u64, f64)], act: usize) -> f64 {
        self.query_reward_from_ex(states, act, true)
    }

    pub(super) fn query_q_values_from_ex(
        &self,
        states: &[(u64, f64)],
        allow_dormant: bool,
    ) -> Vec<f64> {
        if self.cfg.dormant_mode != DormantMode::Off {
            let phi = self.linear_features(states);
            let qref = self.dormant_query_ref();
            return if allow_dormant {
                self.dormant.query_calibrated_q(&qref, states, &phi)
            } else {
                self.dormant.query_incumbent_only_q(&qref, &phi)
            };
        }
        let gamma = self.cfg.gamma;
        let use_td = gamma > 0.0 && self.u_core.len() == self.cfg.act_dim;
        (0..self.cfg.act_dim)
            .map(|a| {
                let r = self.r_core[a].predict_basis(&self.ext_active_ids, states);
                if use_td {
                    r + gamma * self.u_core[a].predict_basis(&self.ext_active_ids, states)
                } else {
                    r
                }
            })
            .collect()
    }

    fn query_q_values_from(&self, states: &[(u64, f64)]) -> Vec<f64> {
        self.query_q_values_from_ex(states, true)
    }

    fn query_next_obs_from(&self, states: &[(u64, f64)], act: usize) -> Option<Vec<f64>> {
        let heads = self.obs_core.get(act)?;
        Some(
            heads
                .iter()
                .map(|h| h.predict_basis(&self.ext_active_ids, states))
                .collect(),
        )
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
                ext_active_ids: Vec::new(),
                active_ids: Vec::new(),
                bg_ids: Vec::new(),
                retained_roots: Vec::new(),
                obs_scale: vec![1.0; obs_dim],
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
                rng,
                dormant: DormantMemoryState::default(),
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
            self.model.ext_active_ids.len(),
            pred_obs,
            use_td,
            INIT_ENERGY,
            active,
        ));
        if !active {
            let ext_scales: Vec<f64> = self
                .model
                .ext_active_ids
                .iter()
                .map(|&aid| self.model.linear_obs_scale(aid))
                .collect();
            if let Some(nu) = self.model.units.last_mut() {
                for (ni, &sc) in ext_scales.iter().enumerate() {
                    if sc > 1.0 {
                        nu.phi_proj.scale_column(1 + ni, sc);
                    }
                }
            }
        }
        self.rt.states.push((id, 0.0));
        self.rt.v_states.push((id, 0.0));
        if active {
            let mut next_ext = self.model.ext_active_ids.clone();
            next_ext.push(id);
            let old_ext_means = self.unit_means_for(&self.model.ext_active_ids);
            let old_act_means = self.unit_means_for(&self.model.active_ids);
            self.sync_active_core_with_old_means(
                &old_ext_means,
                &old_act_means,
                &next_ext,
                &[],
                &[],
                &[],
            );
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

    #[inline]
    pub(super) fn arm_var_prior(&self) -> f64 {
        self.model.l_full_bg_ema.max(1e-12)
    }

    #[inline]
    pub(super) fn act_min_gain(&self, s_r: Option<f64>) -> f64 {
        0.003 * s_r.unwrap_or(CANON_VAR).sqrt()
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

    #[allow(clippy::too_many_arguments)]
    fn update_readouts_and_variances(
        &mut self,
        act: usize,
        reward: f64,
        next_obs: &[f64],
        terminal: bool,
        pred_obs_on: bool,
        phi_before: &[f64],
        phi_state_before: &[f64],
        phi_bg: &[f64],
        r_pred: f64,
        d_dorm_act: f64,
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
        let dir_f = self.model.cfg.enable_directional_forgetting;
        self.model.r_core[act].update_with_mode_ex(
            phi_before,
            reward - d_dorm_act,
            base_lam,
            self.model.cfg.enable_adaptive_rls,
            dir_f,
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
                self.model.obs_core[act][d].update_with_mode_ex(
                    phi_before,
                    yo,
                    base_lam,
                    self.model.cfg.enable_adaptive_rls,
                    dir_f,
                );
            }
            if let Some(state_heads) = self.model.state_core.get_mut(act) {
                for (&aid, sh) in self.model.active_ids.iter().zip(state_heads.iter_mut()) {
                    let next_x = lookup_state(&self.rt.states, aid);
                    sh.update_with_mode_ex(
                        phi_state_before,
                        next_x,
                        base_lam,
                        self.model.cfg.enable_adaptive_rls,
                        dir_f,
                    );
                }
            }
        }
        if self.model.cfg.enable_predictive_baseline
            && self.model.has_seen_ipw
            && !self.model.bg_ids.is_empty()
        {
            self.model
                .v_bg
                .update_dir(phi_bg, reward - r_pred, AUX_LAMBDA, dir_f);
        }
        if use_td {
            if !terminal {
                self.model
                    .v_state
                    .update_dir(phi_before, v_next_obs, AUX_LAMBDA, dir_f);
                self.model.u_core[act].update_dir(phi_before, u_target, AUX_LAMBDA, dir_f);
            } else {
                self.model.u_core[act].update_dir(phi_before, 0.0, AUX_LAMBDA, dir_f);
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
        let mut phi_state_before = self.model.state_features(&states_before);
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
        let mut phi_bg = self.bg_features(&states_before);
        let bg_delta = self.bg_delta_from(&phi_bg);
        let b_state_bg = b_state + bg_delta;
        let pi_full = greedy_argmax(&q_full);

        let d_dorm_act = if self.model.cfg.dormant_mode == DormantMode::Off {
            0.0
        } else {
            let qref = self.model.dormant_query_ref();
            self.model
                .dormant
                .query_calibrated_reward_parts(&qref, &states_before, &phi_before, act)
                .1
        };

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
            phi_state_before = self.model.state_features(&states_before);
            phi_bg = self.bg_features(&states_before);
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
                &q_full,
                r_pred,
                &obs_preds,
                pred_obs_on,
                act,
                use_td,
                gamma,
            );

        // 4. Unified prospective evaluation for ALL units (dimensionless pred + IPW + deployable swaps).
        let g2 = gamma * gamma;
        let cur_step = self.model.step;
        let act_gated_full = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let var_prior = self.arm_var_prior();
        let min_act_gain = self.act_min_gain(s_r_pre);

        let mut step_actual_g = vec![0.0; self.model.units.len()];
        let mut step_act_g = vec![0.0; self.model.units.len()];
        let mut pred_valid_inactive = vec![false; self.model.units.len()];
        let mut r_valid_bg = vec![false; self.model.units.len()];
        let mut unit_mastery_flags = vec![false; self.model.units.len()];
        let mut step_max_c = 0.0f64;
        let mut core_dirty = false;
        let mut desired_ext: Vec<u64> = Vec::new();
        let mut warm_r: Vec<(u64, Vec<f64>, Vec<f64>)> = Vec::new();
        let mut warm_u: Vec<(u64, Vec<f64>, Vec<f64>)> = Vec::new();
        let mut warm_obs: Vec<(u64, usize, Vec<f64>, Vec<f64>)> = Vec::new();
        let mut best_act_swap: Option<(u64, u64, f64, Vec<f64>, Vec<f64>)> = None;
        let mut best_pred_swap: Option<(
            u64,
            u64,
            f64,
            Option<Vec<f64>>,
            Vec<f64>,
            Vec<(usize, Vec<f64>, Vec<f64>)>,
        )> = None;

        // Precompute exact FWL orthogonalized features against `ext_active_ids` (`G_0`) for ALL
        // units outside `G_0` (NEVER skipping `bg_ids`!), then audit generalized innovations
        // strictly onto `G_0` targets.
        let mut x_perp_by_unit = Vec::with_capacity(self.model.units.len());
        let mut x_dorm_by_unit = if self.model.cfg.dormant_mode != DormantMode::Off {
            Vec::with_capacity(self.model.units.len())
        } else {
            Vec::new()
        };
        for u in &mut self.model.units {
            let x_raw = lookup_state(&states_before, u.id);
            let xc = x_raw - u.x_mean;
            let in_ext = self.model.ext_active_ids.contains(&u.id);
            if u.q_proj.len() != phi_before.len() {
                u.q_proj = vec![0.0; phi_before.len()];
                if !u.q_proj.is_empty() {
                    u.q_proj[0] = u.x_mean;
                }
            }
            let x_perp = if in_ext || phi_before.len() <= 1 {
                xc
            } else {
                let mut proj = 0.0;
                for (&q, &p) in u.q_proj.iter().zip(phi_before.iter()) {
                    proj += q * p;
                }
                x_raw - proj
            };
            x_perp_by_unit.push(x_perp);
            if self.model.cfg.dormant_mode != DormantMode::Off {
                x_dorm_by_unit.push(DormantMemoryState::unit_x_zero_origin(
                    u,
                    &states_before,
                    &phi_before,
                ));
            }
        }
        let (state_promo, state_stay) = if !terminal && pred_obs_on {
            self.audit_grounded_innovations(&states_before, &direct_carry, &x_perp_by_unit, act)
        } else {
            (
                vec![false; self.model.units.len()],
                vec![false; self.model.units.len()],
            )
        };

        const PERP_VAR_RATIO: f64 = 1e-3;
        let ext_active_snap = self.model.ext_active_ids.clone();
        let ext_x_info: Vec<(f64, f64, f64)> = ext_active_snap
            .iter()
            .map(|&aid| {
                self.model
                    .units
                    .iter()
                    .find(|x| x.id == aid)
                    .map_or((0.0, 0.0, 0.0), |au| {
                        (lookup_state(&states_before, aid), au.x_mean, au.x_var)
                    })
            })
            .collect();
        for (idx, u) in self.model.units.iter_mut().enumerate() {
            let x_raw = lookup_state(&states_before, u.id);
            let xc = x_raw - u.x_mean;
            let c_before = u.c;
            let ext_pos = ext_active_snap.iter().position(|&aid| aid == u.id);
            let active_pos = self.model.active_ids.iter().position(|&aid| aid == u.id);
            let bg_pos = self.model.bg_ids.iter().position(|&bid| bid == u.id);
            let x_perp = x_perp_by_unit[idx];

            let (
                g_r_pot,
                g_u_pot,
                g_r_act,
                g_u_act,
                g_o_act,
                count_r,
                count_obs,
                unit_mastery,
                active_contrib,
                obs_ch_g,
            ) = if let Some(ep) = ext_pos {
                let ap_union = active_pos.unwrap_or(0);
                let wr = self.model.r_core[act].weight(1 + ep);
                let wu = if use_td {
                    self.model.u_core[act].weight(1 + ep)
                } else {
                    0.0
                };
                let zr = wr * xc;
                let zu = wu * xc;
                let e_mr = reward - (r_pred + bg_delta - c_before * zr);
                let e_mu = u_target - (u_pred - c_before * zu);
                let (grp, gra, l_mr_norm) = if let Some(sr) = s_r_pre {
                    let gp = CANON_VAR * (e_mr * e_mr - (e_mr - zr).powi(2)) / sr;
                    let ga = CANON_VAR * (e_mr * e_mr - (e_mr - c_before * zr).powi(2)) / sr;
                    (
                        gp.clamp(-1.0, 1.0),
                        ga.clamp(-1.0, 1.0),
                        CANON_VAR * e_mr * e_mr / sr,
                    )
                } else {
                    (0.0, 0.0, 0.0)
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
                        let wo = self.model.obs_core[act][d].weight(1 + ep);
                        let zo = wo * xc;
                        max_rel_zo = max_rel_zo.max(zo.abs() / so.sqrt());
                        let e_mo = next_obs[d] - (obs_preds[d] - c_before * zo);
                        l_mo_norm += CANON_VAR * (e_mo * e_mo / so) * inv_obs_var_cnt;
                        let gd = (CANON_VAR * (e_mo * e_mo - (e_mo - zo).powi(2)) / s_res)
                            .clamp(-1.0, 1.0);
                        obs_ch_g.push(Some(gd));
                        goa += CANON_VAR
                            * ((e_mo * e_mo - (e_mo - c_before * zo).powi(2)) / so)
                            * inv_obs_var_cnt;
                    }
                    goa = goa.clamp(-1.0, 1.0);
                }
                let rel_zr = zr.abs() / s_r_pre.unwrap_or(CANON_VAR).sqrt();
                let ac = rel_zr > 0.04 || zu.abs() > 0.02 || max_rel_zo > 0.04;
                let um = mastery_silence && u.proven && ac;
                let valid_r = !um && (l_mr_norm > 1e-4 || (use_td && e_mu * e_mu > 1e-4) || !ac);
                let valid_o = !um && (l_mo_norm > 1e-4 || !ac);

                let pi_minus = greedy_argmax(&q_minus_active[ap_union]);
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
                (grp, gup, gra, gua, goa, valid_r, valid_o, um, ac, obs_ch_g)
            } else {
                let zr = u.w_trial[act] * x_perp;
                let zu = if use_td { u.u_trial[act] * x_perp } else { 0.0 };
                let e_u = u_target - u_pred;
                let self_bg_term = if let Some(bp) = bg_pos {
                    self.model.v_bg.weight(1 + bp) * xc
                } else {
                    0.0
                };
                // Any unit outside `ext_active_ids` evaluates `R`-direction trials strictly on
                // actual `r_core` residual `err_r` (never hidden behind `v_bg`!).
                let e_pred_ref = err_r;
                let grp = if let Some(sr) = s_r_pre {
                    let g = CANON_VAR * (e_pred_ref * e_pred_ref - (e_pred_ref - zr).powi(2)) / sr;
                    g.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let gup = if use_td {
                    (e_u * e_u - (e_u - zu).powi(2)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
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
                    }
                }
                let valid_r =
                    u.w_n[act] >= 16 && (s_r_pre.is_some() || (use_td && e_u * e_u > 1e-4));
                let valid_o = u.w_n[act] >= 16 && active_obs_var_cnt > 0;
                let can_ext_join = !core_full || c_before > 0.0;

                // Bilateral behavioral join (when free or already occupying a latent slot) OR swap.
                if can_ext_join {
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
                        u.swap_r_gain_ema = 0.0;
                        u.swap_obs_gain_ema.fill(0.0);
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
                        let victim_ep = ext_active_snap.iter().position(|&aid| aid == tid);
                        let victim_in_ext = victim_ep.is_some();
                        let (x_swap, surv_perp_var, surv_perp_ok) = if let Some(ep_j) = victim_ep {
                            let (vx_raw, vx_mean, vx_var) = ext_x_info[ep_j];
                            let q_j = u.q_proj.get(1 + ep_j).copied().unwrap_or(0.0);
                            let xs = x_perp + q_j * (vx_raw - vx_mean);
                            let spv = u.x_perp_var + q_j * q_j * vx_var;
                            let sp_ok = ext_active_snap.len() <= 1
                                || spv >= PERP_VAR_RATIO * u.x_var.max(MIN_X_VAR);
                            (xs, spv, sp_ok)
                        } else {
                            let sp_ok = ext_active_snap.is_empty()
                                || u.x_perp_var >= PERP_VAR_RATIO * u.x_var.max(MIN_X_VAR);
                            (x_perp, u.x_perp_var, sp_ok)
                        };
                        let mut pair_ok = false;
                        if let Some(ps) = valid_probs {
                            let q_swap: Vec<f64> = if victim_in_ext {
                                (0..act_dim)
                                    .map(|a| q_minus_active[ap_j][a] + u.w_swap[a] * x_swap)
                                    .collect()
                            } else {
                                (0..act_dim)
                                    .map(|a| q_full[a] + u.w_trial[a] * x_perp)
                                    .collect()
                            };
                            let pi_swap = greedy_argmax(&q_swap);
                            pair_ok = pair_positivity(pi_swap, pi_full, ps);
                            let r_ready = if victim_in_ext {
                                u.w_swap_n[act] >= 16
                            } else {
                                u.w_n[act] >= 16
                            };
                            if pair_ok {
                                let (dw, which) = disagreement_arms(pi_swap, pi_full, act, act_dim);
                                u.swap_stat.observe(
                                    dw,
                                    which,
                                    1.0 / ps[act],
                                    reward - b_state_bg,
                                    r_ready,
                                );
                            }
                        }

                        // Deployable predictive swap `M - j + i` vs `M` on unprotected incumbents ONLY
                        let bg_other = bg_delta - self_bg_term;
                        let e_mj = reward - (r_minus_active[ap_j] + bg_other);
                        let zs = u.w_swap[act] * x_swap;
                        if !target_prot {
                            let mut g_sw = 0.0;
                            let sw_ready = if victim_in_ext {
                                u.w_swap_n[act] >= 16
                            } else {
                                u.w_n[act] >= 16
                            };
                            if let Some(sr) = s_r_pre {
                                let (e_inc_r, e_cand_r, e_ref_r) = if victim_in_ext {
                                    (reward - (r_pred + bg_other), e_mj - zs, e_mj)
                                } else {
                                    (e_pred_ref, e_pred_ref - zr, e_pred_ref)
                                };
                                g_sw += CANON_VAR * (e_inc_r * e_inc_r - e_cand_r * e_cand_r) / sr;
                                let gu_r = (CANON_VAR * (e_ref_r * e_ref_r - e_cand_r * e_cand_r)
                                    / sr)
                                    .clamp(-1.0, 1.0);
                                if sw_ready {
                                    u.swap_r_gain_ema = 0.96 * u.swap_r_gain_ema + 0.04 * gu_r;
                                }
                            }
                            if pred_obs_on
                                && active_obs_var_cnt > 0
                                && u.w_obs_swap.len() == act_dim
                            {
                                for d in 0..obs_dim {
                                    let Some(so) = s_obs_pre[d] else {
                                        continue;
                                    };
                                    let (e_cand_o, e_ref_o) = if victim_in_ext {
                                        let e_mj_o = next_obs[d] - obs_minus_active[ap_j][d];
                                        (e_mj_o - u.w_obs_swap[act][d] * x_swap, e_mj_o)
                                    } else {
                                        (err_obs[d] - u.w_obs_trial[act][d] * x_perp, err_obs[d])
                                    };
                                    g_sw += CANON_VAR
                                        * ((err_obs[d] * err_obs[d] - e_cand_o * e_cand_o) / so)
                                        * inv_obs_var_cnt;
                                    let gu_o = (CANON_VAR
                                        * ((e_ref_o * e_ref_o - e_cand_o * e_cand_o) / so))
                                        .clamp(-1.0, 1.0);
                                    if sw_ready && d < u.swap_obs_gain_ema.len() {
                                        u.swap_obs_gain_ema[d] =
                                            0.96 * u.swap_obs_gain_ema[d] + 0.04 * gu_o;
                                    }
                                }
                            }
                            let sw_valid =
                                sw_ready && (s_r_pre.is_some() || active_obs_var_cnt > 0);
                            u.pred_swap_stat.observe(g_sw.clamp(-1.0, 1.0), sw_valid);
                        }

                        // Post-evaluation exact per-action 1D RLS update of leave-j-out swap weights
                        // strictly in the same coordinate `x_swap` deployed by `rebuild_preserving`!
                        u.w_swap_sxx[act] = TRIAL_RLS_LAMBDA * u.w_swap_sxx[act] + x_swap * x_swap;
                        let lr_swap = 1.0
                            / (u.w_swap_sxx[act]
                                + 8.0 * surv_perp_var.max(1e-4 * u.x_var.max(MIN_X_VAR)));
                        if victim_in_ext {
                            u.w_swap[act] =
                                (u.w_swap[act] + lr_swap * (e_mj - zs) * x_swap).clamp(-1e6, 1e6);
                            if pred_obs_on && u.w_obs_swap.len() == act_dim {
                                for d in 0..obs_dim {
                                    let e_mj_o = next_obs[d] - obs_minus_active[ap_j][d];
                                    let zso = u.w_obs_swap[act][d] * x_swap;
                                    u.w_obs_swap[act][d] = (u.w_obs_swap[act][d]
                                        + lr_swap * (e_mj_o - zso) * x_swap)
                                        .clamp(-1e6, 1e6);
                                }
                            }
                        }
                        u.w_swap_n[act] += 1;

                        if !u.fixed_seed && u.x_var >= MIN_X_VAR && surv_perp_ok {
                            let swap_qp = if ext_active_snap.is_empty() {
                                vec![u.x_mean]
                            } else {
                                u.q_proj.clone()
                            };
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
                                    let w_r = if victim_in_ext {
                                        u.w_swap.clone()
                                    } else {
                                        u.w_trial.clone()
                                    };
                                    best_act_swap = Some((u.id, tid, gm, w_r, swap_qp));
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
                                        let join_r = s_r_pre.is_some()
                                            && (u.swap_r_gain_ema > ACTIVATE_MIN_GAIN
                                                || (!pred_obs_on && u.swap_r_gain_ema > 0.0));
                                        let w_r_opt = if join_r {
                                            if victim_in_ext {
                                                Some(u.w_swap.clone())
                                            } else {
                                                Some(u.w_trial.clone())
                                            }
                                        } else {
                                            None
                                        };
                                        let mut obs_list = Vec::new();
                                        if pred_obs_on {
                                            for d in 0..obs_dim {
                                                if u.swap_obs_gain_ema
                                                    .get(d)
                                                    .copied()
                                                    .unwrap_or(0.0)
                                                    > ACTIVATE_MIN_GAIN
                                                {
                                                    let w_o: Vec<f64> = if victim_in_ext {
                                                        (0..act_dim)
                                                            .map(|a| u.w_obs_swap[a][d])
                                                            .collect()
                                                    } else {
                                                        (0..act_dim)
                                                            .map(|a| u.w_obs_trial[a][d])
                                                            .collect()
                                                    };
                                                    obs_list.push((d, w_o, swap_qp.clone()));
                                                }
                                            }
                                        }
                                        if w_r_opt.is_some() || !obs_list.is_empty() {
                                            best_pred_swap =
                                                Some((u.id, tid, gm, w_r_opt, swap_qp, obs_list));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Exact per-action 1D forgetting-factor RLS FWL trial updates (post-evaluation)
                u.w_sxx[act] = TRIAL_RLS_LAMBDA * u.w_sxx[act] + x_perp * x_perp;
                let lr_rls =
                    1.0 / (u.w_sxx[act] + 8.0 * u.x_perp_var.max(1e-4 * u.x_var.max(MIN_X_VAR)));
                u.w_trial[act] =
                    (u.w_trial[act] + lr_rls * (e_pred_ref - zr) * x_perp).clamp(-1e6, 1e6);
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
                let rel_zr = zr.abs() / s_r_pre.unwrap_or(CANON_VAR).sqrt();
                let tc = rel_zr > 0.04 || zu.abs() > 0.02;
                (
                    grp, gup, 0.0, 0.0, 0.0, valid_r, valid_o, false, tc, obs_ch_g,
                )
            };

            unit_mastery_flags[idx] = unit_mastery;
            step_actual_g[idx] = g_r_act + g_o_act + 0.25 * g2 * g_u_act;
            let stat_rho = if ext_pos.is_some() {
                BLOCK_RHO
            } else {
                CAND_BLOCK_RHO
            };
            // Pure R+TD stat (NEVER blended with sensory channels!).
            u.stat
                .observe_with_rho(g_r_pot + 0.25 * g2 * g_u_pot, count_r, stat_rho);
            let obs_rho = if ext_pos.is_some() {
                0.96
            } else {
                CAND_BLOCK_RHO
            };
            if u.obs_stat.len() == obs_ch_g.len() {
                for (st_d, &g_opt) in u.obs_stat.iter_mut().zip(obs_ch_g.iter()) {
                    if let Some(gd) = g_opt {
                        st_d.observe_with_rho(gd, count_obs, obs_rho);
                    }
                }
            }

            let t_pred = u.stat.t_stat();
            let min_t_pred = cornish_fisher_t(ACTIVATE_T_STAT, u.stat.eff_df());
            let z_obs_multi = if u.obs_stat.len() > 1 {
                (ACTIVATE_T_STAT * ACTIVATE_T_STAT + 2.0 * (u.obs_stat.len() as f64).ln()).sqrt()
            } else {
                ACTIVATE_T_STAT
            };
            // NEVER bypass FWL orthogonality for `bg_ids`!
            let perp_ok = ext_pos.is_some()
                || ext_active_snap.is_empty()
                || u.x_perp_var >= PERP_VAR_RATIO * u.x_var.max(MIN_X_VAR);
            let r_passed = u.x_var >= MIN_X_VAR
                && perp_ok
                && u.stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                && u.stat.gain_mean() > ACTIVATE_MIN_GAIN
                && t_pred >= min_t_pred;
            let obs_ch_passed_vec: Vec<bool> = u
                .obs_stat
                .iter()
                .map(|st_d| {
                    u.x_var >= MIN_X_VAR
                        && perp_ok
                        && st_d.blocks() >= ACTIVATE_EVAL_BLOCKS
                        && st_d.gain_mean() > ACTIVATE_MIN_GAIN
                        && st_d.t_stat() >= cornish_fisher_t(z_obs_multi, st_d.eff_df())
                })
                .collect();
            let obs_ch_passed = obs_ch_passed_vec.iter().any(|&b| b);
            let obs_ch_stay = u
                .obs_stat
                .iter()
                .any(|st_d| st_d.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN && st_d.t_stat() >= 1.5);
            let pred_passed = r_passed || obs_ch_passed;
            if ext_pos.is_none() && r_passed {
                r_valid_bg[idx] = true;
            }
            if c_before == 0.0 && pred_passed {
                pred_valid_inactive[idx] = true;
            }

            let act_evidence_holds = u.x_var >= MIN_X_VAR
                && u.act_stat.min_arm_blocks() >= 2
                && u.act_stat.total_gain() > 0.5 * min_act_gain
                && u.act_stat.t_stat_with_prior(var_prior) >= 1.5;
            if ext_pos.is_some() && !u.fixed_seed {
                if u.act_stat
                    .passes_with_prior(4, 3.0, min_act_gain, 2.5, var_prior)
                {
                    u.act_proven = true;
                } else if (!unit_mastery && !act_evidence_holds)
                    || (u.stat.blocks() >= 2 && u.stat.gain_mean() < -ACTIVATE_MIN_GAIN)
                {
                    u.act_proven = false;
                }
            } else if ext_pos.is_none() {
                u.act_proven = false;
            }

            let can_ext_join = !core_full || c_before > 0.0;
            if u.fixed_seed {
                desired_ext.push(u.id);
            } else {
                let act_stay =
                    ext_pos.is_some() && (act_evidence_holds || (unit_mastery && u.act_proven));
                let act_join = valid_probs.is_some()
                    && ext_pos.is_none()
                    && can_ext_join
                    && active_contrib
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
                let stay_ext = (ext_pos.is_some()
                    && u.x_var >= MIN_X_VAR
                    && ((u.stat.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN && t_pred >= 1.5)
                        || obs_ch_stay))
                    || act_stay
                    || unit_mastery;
                let ext_join = ext_pos.is_none() && can_ext_join && (pred_passed || act_join);
                let wants_ext = stay_ext || ext_join;
                let wants_latent = !wants_ext
                    && ((c_before == 0.0 && !core_full && state_promo[idx])
                        || (c_before > 0.0 && ext_pos.is_none() && state_stay[idx]));
                u.c = if wants_ext || wants_latent { 1.0 } else { 0.0 };

                if wants_ext {
                    desired_ext.push(u.id);
                    if act_join {
                        u.act_proven = true;
                    }
                }
                if !wants_ext {
                    u.act_proven = false;
                    if ext_pos.is_some() {
                        u.act_stat = TwoArmStat::new();
                        if self.model.cfg.dormant_mode != DormantMode::Off {
                            u.w_trial.fill(0.0);
                            u.w_sxx.fill(0.0);
                            u.w_swap.fill(0.0);
                            u.w_swap_sxx.fill(0.0);
                            u.stat = super::unified_stats::BlockStat::new();
                        }
                    }
                }
                if (c_before == 0.0) != (u.c == 0.0) || (ext_pos.is_some() != wants_ext) {
                    core_dirty = true;
                    // Strictly directional warm-start on `ext_active_ids` entry:
                    // ONLY hand off weights on the exact target(s) the unit statistically passed!
                    if ext_pos.is_none() && wants_ext && (act_gated_full || pred_obs_on) {
                        let qp = if ext_active_snap.is_empty() {
                            vec![u.x_mean]
                        } else {
                            u.q_proj.clone()
                        };
                        if r_passed || act_join {
                            warm_r.push((u.id, u.w_trial.clone(), qp.clone()));
                            if use_td {
                                warm_u.push((u.id, u.u_trial.clone(), qp.clone()));
                            }
                        }
                        if pred_obs_on && u.w_obs_trial.len() == act_dim {
                            for (d, &passed_d) in obs_ch_passed_vec.iter().enumerate() {
                                if passed_d {
                                    let w_o: Vec<f64> =
                                        (0..act_dim).map(|a| u.w_obs_trial[a][d]).collect();
                                    warm_obs.push((u.id, d, w_o, qp.clone()));
                                }
                            }
                        }
                    }
                }
            }

            if let Some(ep) = ext_pos {
                let currently_valid = (u.stat.blocks() >= 4
                    && u.stat.gain_mean() > ACTIVATE_MIN_GAIN
                    && t_pred >= 2.5)
                    || u.act_proven
                    || unit_mastery
                    || u.fixed_seed;
                DormantMemoryState::update_active_consolidation(
                    u,
                    &self.model.r_core,
                    ep,
                    g_r_act,
                    currently_valid,
                );
            }

            if u.c > step_max_c {
                step_max_c = u.c;
            }
            if u.c > 0.0 {
                u.last_active_step = cur_step;
            }

            if self.model.cfg.enable_adaptive_alpha
                && let Some(ep) = ext_pos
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
                    ep,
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

            // Update running centering, FWL projection against `ext_active_ids`, & variances strictly post-eval!
            Self::update_unit_post_stats(
                u,
                x_raw,
                x_perp,
                &phi_before,
                ext_pos.is_none() && phi_before.len() > 1,
            );
        }

        // 4b. Update Stage 13.5 dormant memory geometry & fast prequential calibration (strictly on `ext_active_ids`).
        if self.model.cfg.dormant_mode != DormantMode::Off {
            self.model.dormant.step_update(
                self.model.cfg.dormant_mode,
                self.model.cfg.probes.shuffle_dormant_prior,
                act_dim,
                cur_step,
                &self.model.ext_active_ids,
                &desired_ext,
                &self.model.r_core,
                &mut self.model.units,
                &phi_before,
                &x_dorm_by_unit,
                act,
                reward,
                d_dorm_act,
                s_r_pre,
            );
        }

        // 5. Update strictly linear fixed-origin RLS heads & post-evaluation target variances `S_{k, t}`.
        self.update_readouts_and_variances(
            act,
            reward,
            next_obs,
            terminal,
            pred_obs_on,
            &phi_before,
            &phi_state_before,
            &phi_bg,
            r_pred,
            d_dorm_act,
            l_base_raw,
            &err_obs,
            &err_ob_raw,
            use_td,
            v_next_obs,
            u_target,
        );

        // Apply validated deployable replacement `M - j + i` or free-slot sync.
        self.apply_membership_updates(
            cur_step,
            &mut step_max_c,
            best_act_swap,
            best_pred_swap,
            core_dirty,
            desired_ext,
            warm_r,
            warm_u,
            warm_obs,
        );
        self.sync_bg_baseline(&r_valid_bg);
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
