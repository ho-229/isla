//! Stage 13.0 unified 4-pillar equation-level dynamical learner (`UnifiedDynAgent`):
//! 1. State evolution: single bounded gated bilinear equation (`K` micro-ticks) + sensitivity `v`.
//! 2. Unified future prediction: fixed-origin strictly linear `LinRls` heads (zero cross-action
//!    coordinate drift) for immediate reward `r_core`, optional TD continuation `u_core` (`gamma > 0`),
//!    and optional next-observation vector prediction `obs_core` (`predict_obs = true`).
//! 3. Finite-resource structural evolution: `Propose != Validate` residual/2nd-order nomination,
//!    conserved Kahan trophic energy flow, dormant retention, and atomic cone eviction.
//! 4. Real experience vs. compile-time read-only internal rollout (`RolloutView<'_>`): shares the
//!    exact same state evolution and prediction heads while structurally forbidding self-crediting.

mod evo;

use serde::{Deserialize, Serialize};

use super::unified_nom::{HIST_LEN, HistFrame, eval_signed, lookup_state};
use super::unified_stats::{
    IPW_MIN_PROB, KahanSum, LinRls, TwoArmStat, UniUnit, cornish_fisher_t, disagreement_arms,
    greedy_argmax, pair_positivity, policy_prob,
};
pub use super::unified_stats::{
    ProbeOverrides, UnifiedDynConfig, UnifiedDynStats, UnifiedUnitInfo,
};
use super::{SignedSrc, Src};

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

#[derive(Clone, Debug, Serialize, Deserialize)]
struct UnifiedModel {
    cfg: UnifiedDynConfig,
    units: Vec<UniUnit>,
    active_ids: Vec<u64>,
    bg_ids: Vec<u64>,
    retained_roots: Vec<u64>,
    r_core: Vec<LinRls>,
    u_core: Vec<LinRls>,
    v_state: LinRls,
    obs_core: Vec<Vec<LinRls>>,
    obs_base: Vec<Vec<f64>>,
    v_bg: LinRls,
    base_r: Vec<f64>,
    act_n: Vec<u64>,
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

/// Output of one strictly read-only imagined step inside `RolloutView`.
#[derive(Clone, Debug, PartialEq)]
pub struct RolloutStep {
    pub pred_obs: Vec<f64>,
    pub pred_reward: f64,
    pub pred_q: Vec<f64>,
}

/// Compile-time read-only internal rollout handle sharing the exact same state evolution equation
/// and prediction heads as real execution while structurally forbidding any learning, crediting,
/// or mutation to the live `UnifiedDynAgent`.
pub struct RolloutView<'a> {
    agent: &'a UnifiedDynAgent,
    rt: DynRuntime,
}

impl<'a> RolloutView<'a> {
    /// Predict future observation, reward, and Q-values for candidate action `act`, then advance
    /// ONLY the private rollout runtime using the model's own predicted next observation.
    pub fn step(&mut self, act: usize) -> RolloutStep {
        let pred_q = self.agent.query_q_values_from(&self.rt.states);
        let pred_reward = self.agent.query_reward_from(&self.rt.states, act);
        let pred_obs = self
            .agent
            .query_next_obs_from(&self.rt.states, act)
            .unwrap_or_else(|| self.rt.last_obs.clone());
        let outcome = if self.agent.model.cfg.observe_outcome {
            pred_reward.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let _ = advance_runtime(
            &self.agent.model,
            &mut self.rt,
            &pred_obs,
            Some(act),
            outcome,
            None,
        );
        RolloutStep {
            pred_obs,
            pred_reward,
            pred_q,
        }
    }

    /// Strictly read-only step using an externally supplied observation (e.g., open-loop probe).
    pub fn step_with_obs(&mut self, act: usize, next_obs: &[f64]) -> RolloutStep {
        let pred_q = self.agent.query_q_values_from(&self.rt.states);
        let pred_reward = self.agent.query_reward_from(&self.rt.states, act);
        let pred_obs = self
            .agent
            .query_next_obs_from(&self.rt.states, act)
            .unwrap_or_else(|| next_obs.to_vec());
        let outcome = if self.agent.model.cfg.observe_outcome {
            pred_reward.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let _ = advance_runtime(
            &self.agent.model,
            &mut self.rt,
            next_obs,
            Some(act),
            outcome,
            None,
        );
        RolloutStep {
            pred_obs,
            pred_reward,
            pred_q,
        }
    }

    pub fn query_q_values(&self) -> Vec<f64> {
        self.agent.query_q_values_from(&self.rt.states)
    }

    pub fn query_next_obs(&self, act: usize) -> Option<Vec<f64>> {
        self.agent.query_next_obs_from(&self.rt.states, act)
    }

    pub fn unit_state(&self, id: u64) -> Option<f64> {
        self.rt
            .states
            .iter()
            .find(|(uid, _)| *uid == id)
            .map(|(_, v)| *v)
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

    for _ in 0..substeps {
        let old_states = rt.states.clone();
        let old_v_states = rt.v_states.clone();
        substep_snaps.push(old_states.clone());
        let mut new_states = Vec::with_capacity(model.units.len());
        let mut new_v_states = Vec::with_capacity(model.units.len());
        last_gates.clear();

        for u in &model.units {
            let x_old = lookup_state(&old_states, u.id);
            let v_old = lookup_state(&old_v_states, u.id);
            let vj = eval_signed(u.j, obs, prev_act, outcome, &old_states);
            let vk = eval_signed(u.k, obs, prev_act, outcome, &old_states);
            let g_gate = if let Some(ov) = gate_override
                && let Some((_, g)) = ov.iter().find(|(uid, _)| *uid == u.id)
            {
                g.clamp(0.0, 1.0)
            } else if !model.cfg.enable_gating || u.l == SignedSrc::ONE {
                1.0
            } else {
                let vl = eval_signed(u.l, obs, prev_act, outcome, &old_states);
                (0.5 * (1.0 + vl)).clamp(0.0, 1.0)
            };
            let rate = (u.alpha * g_gate).clamp(0.0, 1.0);
            let x_new = (x_old + rate * (vj * vk - x_old)).clamp(-1.0, 1.0);
            let v_new = (v_old + rate * (x_old - v_old)).clamp(-1.0, 1.0);
            new_states.push((u.id, x_new));
            new_v_states.push((u.id, v_new));
            last_gates.push((u.id, g_gate));
        }
        rt.states = new_states;
        rt.v_states = new_v_states;
    }

    rt.last_gates = last_gates.clone();
    rt.last_substep_states = substep_snaps;
    rt.last_obs.clear();
    rt.last_obs.extend_from_slice(obs);
    rt.last_prev_act = prev_act;
    rt.last_outcome = outcome;
    last_gates
}

/// Unified 4-pillar equation-level dynamical agent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedDynAgent {
    model: UnifiedModel,
    rt: DynRuntime,
    hist: Vec<HistFrame>,
    hist_pos: usize,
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
                obs_base: if pred_obs {
                    vec![vec![0.0; obs_dim]; act_dim]
                } else {
                    Vec::new()
                },
                v_bg: LinRls::new(1, 0.08),
                base_r: vec![0.0; act_dim],
                act_n: vec![0; act_dim],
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
        }
    }

    pub fn config(&self) -> &UnifiedDynConfig {
        &self.model.cfg
    }

    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&self.model)
    }

    /// Start a strictly read-only multi-step internal rollout from the current dynamical state.
    pub fn start_rollout(&self) -> RolloutView<'_> {
        RolloutView {
            agent: self,
            rt: self.rt.clone(),
        }
    }

    /// Execute a multi-step imagined action sequence purely via `&self` (zero mutation/credit).
    pub fn rollout_plan(&self, actions: &[usize]) -> Vec<RolloutStep> {
        let mut rv = self.start_rollout();
        actions.iter().map(|&a| rv.step(a)).collect()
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

    pub fn retained_roots(&self) -> &[u64] {
        &self.model.retained_roots
    }

    pub fn retained_cone(&self) -> Vec<u64> {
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

    // --- Experimental causal-intervention helpers (readout plasticity swaps) ---

    pub fn swap_readout_plasticity_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_plasticity_from(src);
        }
    }

    pub fn swap_readout_p_and_beta_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_p_and_beta_from(src);
        }
    }

    pub fn swap_readout_p_only_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_p_only_from(src);
        }
    }

    pub fn swap_readout_beta_only_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_beta_only_from(src);
        }
    }

    pub fn copy_readout_weights_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_weights_from(src);
        }
    }

    pub fn units(&self) -> Vec<UnifiedUnitInfo> {
        self.model
            .units
            .iter()
            .map(|u| UnifiedUnitInfo {
                id: u.id,
                j: u.j,
                k: u.k,
                l: u.l,
                alpha: u.alpha,
                state: lookup_state(&self.rt.states, u.id),
                c: u.c,
                energy: u.energy,
                surplus_ema: u.surplus_ema,
                act_gain_mean: u.act_stat.total_gain(),
                swap_gain_mean: u.swap_stat.total_gain(),
                pred_gain_mean: u.stat.gain_mean(),
                in_bg_baseline: self.model.bg_ids.contains(&u.id),
                direct_gain_total: u.direct_gain_total,
                trophic_in_total: u.trophic_in_total,
                proven: u.proven,
                age: u.age,
            })
            .collect()
    }

    pub fn stats(&self) -> UnifiedDynStats {
        let mut active_unit_count = 0usize;
        let mut proven_dormant_count = 0usize;
        let mut max_c_now = 0.0f64;
        let mut pass_buf_total = 0.0;
        for u in &self.model.units {
            if u.c > 0.0 {
                active_unit_count += 1;
            } else if u.proven {
                proven_dormant_count += 1;
            }
            if u.c > max_c_now {
                max_c_now = u.c;
            }
            pass_buf_total += u.pass_buf;
        }
        UnifiedDynStats {
            step: self.model.step,
            unit_count: self.model.units.len(),
            active_unit_count,
            bg_unit_count: self.model.bg_ids.len(),
            proven_dormant_count,
            max_c_now,
            max_c_seen: self.model.max_c_seen,
            active_steps_total: self.model.active_steps_total,
            ext_surplus_ema: self.model.ext_surplus_ema,
            ext_act_surplus_ema: self.model.ext_act_surplus_ema,
            ext_injected_total: self.model.ext_injected_total.total(),
            energy_gained_total: self.model.energy_gained_total.total(),
            pass_buf_total,
            evicted_pass_buf_total: self.model.evicted_pass_buf_total.total(),
            mutations_total: self.model.mutations_total,
            evictions_total: self.model.evictions_total,
            swaps_total: self.model.swaps_total,
            nomination_ops_total: self.model.nomination_ops_total,
        }
    }

    pub fn active_set_consistent(&self) -> bool {
        let cap = self.model.cfg.max_active_units.max(1);
        if self.model.active_ids.len() > cap {
            return false;
        }
        let mut live: Vec<u64> = self
            .model
            .units
            .iter()
            .filter(|u| u.c > 0.0)
            .map(|u| u.id)
            .collect();
        live.sort_unstable();
        live == self.model.active_ids
    }

    pub fn dangling_ref_count(&self) -> usize {
        let mut count = 0usize;
        for u in &self.model.units {
            for s in [u.j.src, u.k.src, u.l.src] {
                if let Src::Unit(pid) = s
                    && !self.model.units.iter().any(|x| x.id == pid)
                {
                    count += 1;
                }
            }
        }
        count
    }

    pub fn conservation_error(&self) -> f64 {
        let st = self.stats();
        (st.energy_gained_total + st.pass_buf_total + st.evicted_pass_buf_total
            - st.ext_injected_total)
            .abs()
    }

    pub fn step_observe(&mut self, obs: &[f64], prev_act: Option<usize>) {
        let _ = advance_runtime(&self.model, &mut self.rt, obs, prev_act, 0.0, None);
    }

    pub fn step_observe_with_gate_override(
        &mut self,
        obs: &[f64],
        prev_act: Option<usize>,
        gate_override: Option<&[(u64, f64)]>,
    ) -> Vec<(u64, f64)> {
        advance_runtime(&self.model, &mut self.rt, obs, prev_act, 0.0, gate_override)
    }

    /// Fixed-origin linear basis `[1.0, c_1 * x_1, ..., c_m * x_m]` (ZERO cross-action drift!).
    fn linear_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(1 + self.model.active_ids.len());
        phi.push(1.0);
        for &aid in &self.model.active_ids {
            if let Some(u) = self.model.units.iter().find(|x| x.id == aid) {
                phi.push(u.c * lookup_state(states, aid));
            } else {
                phi.push(0.0);
            }
        }
        phi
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

    fn unit_means_for(&self, ids: &[u64]) -> Vec<f64> {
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
    fn arm_var_prior(&self) -> f64 {
        self.model.l_full_bg_ema.max(1e-6)
    }

    fn sync_active_core(&mut self) {
        self.sync_active_core_warm(&[], &[], &[]);
    }

    fn sync_active_core_warm(
        &mut self,
        warm_r: &[(u64, Vec<f64>, f64)],
        warm_u: &[(u64, Vec<f64>, f64)],
        warm_obs: &[(u64, Vec<Vec<f64>>, f64)],
    ) {
        let use_act_rank = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let var_prior = self.arm_var_prior();
        let mut desired: Vec<(u64, f64, f64)> = self
            .model
            .units
            .iter()
            .filter(|u| u.c > 0.0)
            .map(|u| {
                let pred = if u.fixed_seed {
                    1e9
                } else {
                    u.stat.gain_mean()
                };
                let act_v = if u.fixed_seed {
                    1e9
                } else if use_act_rank
                    && u.act_stat.passes_with_prior(
                        MIN_JOIN_BLOCKS,
                        MIN_JOIN_EFF,
                        ACTIVATE_MIN_GAIN,
                        ACTIVATE_T_STAT,
                        var_prior,
                    )
                {
                    u.act_stat.total_gain()
                } else {
                    0.0
                };
                (u.id, act_v, pred)
            })
            .collect();
        let cap = self.model.cfg.max_active_units.max(1);
        if desired.len() > cap {
            desired.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| a.0.cmp(&b.0))
            });
            desired.truncate(cap);
        }
        let mut new_ids: Vec<u64> = desired.into_iter().map(|(id, _, _)| id).collect();
        new_ids.sort_unstable();
        for u in &mut self.model.units {
            if u.c > 0.0 && !new_ids.contains(&u.id) {
                u.c = 0.0;
            }
        }
        if !self.model.bg_ids.is_empty()
            && self.model.bg_ids.iter().any(|bid| new_ids.contains(bid))
        {
            let old_bg_means = self.unit_means_for(&self.model.bg_ids);
            let kept_bg: Vec<u64> = self
                .model
                .bg_ids
                .iter()
                .copied()
                .filter(|bid| !new_ids.contains(bid))
                .collect();
            self.model.v_bg = self.model.v_bg.rebuild_preserving(
                &self.model.bg_ids,
                &old_bg_means,
                &kept_bg,
                &[],
            );
            self.model.bg_ids = kept_bg;
        }
        if new_ids == self.model.active_ids {
            return;
        }
        let old_means = self.unit_means_for(&self.model.active_ids);
        let old_ids = &self.model.active_ids;
        for (a, r) in self.model.r_core.iter_mut().enumerate() {
            let wa: Vec<(u64, f64, f64)> = warm_r
                .iter()
                .filter_map(|(id, ws, mu)| ws.get(a).copied().map(|w| (*id, w, *mu)))
                .collect();
            *r = r.rebuild_preserving(old_ids, &old_means, &new_ids, &wa);
        }
        for (a, u) in self.model.u_core.iter_mut().enumerate() {
            let wa: Vec<(u64, f64, f64)> = warm_u
                .iter()
                .filter_map(|(id, ws, mu)| ws.get(a).copied().map(|w| (*id, w, *mu)))
                .collect();
            *u = u.rebuild_preserving(old_ids, &old_means, &new_ids, &wa);
        }
        if self.model.cfg.gamma > 0.0 {
            self.model.v_state =
                self.model
                    .v_state
                    .rebuild_preserving(old_ids, &old_means, &new_ids, &[]);
        }
        for (a, heads_a) in self.model.obs_core.iter_mut().enumerate() {
            for (d, h) in heads_a.iter_mut().enumerate() {
                let wa: Vec<(u64, f64, f64)> = warm_obs
                    .iter()
                    .filter_map(|(id, wmat, mu)| {
                        wmat.get(a)
                            .and_then(|row| row.get(d))
                            .copied()
                            .map(|w| (*id, w, *mu))
                    })
                    .collect();
                *h = h.rebuild_preserving(old_ids, &old_means, &new_ids, &wa);
            }
        }
        self.model.active_ids = new_ids;
    }

    fn query_reward_from(&self, states: &[(u64, f64)], act: usize) -> f64 {
        let Some(head) = self.model.r_core.get(act) else {
            return 0.0;
        };
        let phi = self.linear_features(states);
        head.predict(&phi)
    }

    fn query_q_values_from(&self, states: &[(u64, f64)]) -> Vec<f64> {
        let phi = self.linear_features(states);
        let gamma = self.model.cfg.gamma;
        let use_td = gamma > 0.0 && self.model.u_core.len() == self.model.cfg.act_dim;
        (0..self.model.cfg.act_dim)
            .map(|a| {
                let r = self.model.r_core[a].predict(&phi);
                if use_td {
                    r + gamma * self.model.u_core[a].predict(&phi)
                } else {
                    r
                }
            })
            .collect()
    }

    fn query_next_obs_from(&self, states: &[(u64, f64)], act: usize) -> Option<Vec<f64>> {
        let heads = self.model.obs_core.get(act)?;
        let phi = self.linear_features(states);
        Some(heads.iter().map(|h| h.predict(&phi)).collect())
    }

    /// Read-only immediate reward prediction (`&self`, zero mutation).
    pub fn query_reward(&self, act: usize) -> f64 {
        self.query_reward_from(&self.rt.states, act)
    }

    /// Read-only Q-value query (`&self`, zero mutation).
    pub fn query_q_values(&self) -> Vec<f64> {
        self.query_q_values_from(&self.rt.states)
    }

    /// Read-only next-observation vector prediction (`&self`, zero mutation; `Some` iff `predict_obs`).
    pub fn query_next_obs(&self, act: usize) -> Option<Vec<f64>> {
        self.query_next_obs_from(&self.rt.states, act)
    }

    /// Read-only greedy action query (`&self`, returns `None` on tie).
    pub fn query_action(&self) -> Option<usize> {
        greedy_argmax(&self.query_q_values())
    }

    /// Read-only `base_eps`-greedy behavior policy distribution (`&self`, zero mutation).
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
            return;
        }

        // 1. Snapshot pre-transition state & fixed-origin predictions across all active heads.
        let states_before = self.rt.states.clone();
        let v_states_before = self.rt.v_states.clone();
        let substep_snaps_before = self.rt.last_substep_states.clone();
        let obs_before = self.rt.last_obs.clone();
        let prev_act_before = self.rt.last_prev_act;
        let outcome_before = self.rt.last_outcome;
        let phi_before = self.linear_features(&states_before);
        let gamma = self.model.cfg.gamma;
        let use_td = gamma > 0.0 && self.model.u_core.len() == act_dim;
        let pred_obs_on = !terminal
            && self.model.cfg.predict_obs
            && !self.model.obs_core.is_empty()
            && next_obs.len() >= self.model.cfg.obs_dim;
        let obs_dim = self.model.cfg.obs_dim;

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

        let valid_probs: Option<&[f64]> = if self.model.cfg.enable_action_value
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
        let full_ipw_mu: Option<f64> = valid_probs.and_then(|ps| {
            if ps.iter().all(|&p| p >= IPW_MIN_PROB) {
                Some(ps[act])
            } else {
                None
            }
        });

        // 2. Advance fast dynamics to next state (optional TD continuation target).
        let (v_next_obs, u_target) = if terminal {
            self.reset_episode();
            (0.0, 0.0)
        } else {
            let _ = advance_runtime(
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

        // 3. Organism-level reward + next-observation prediction surplus & realized IPW surplus.
        let err_r = reward - r_pred;
        let err_r_bg = reward - (r_pred + bg_delta);
        let l_full = err_r * err_r;
        let l_full_bg = err_r_bg * err_r_bg;
        let err_base = reward - self.model.base_r[act];
        let l_base = err_base * err_base;

        let mut err_obs = Vec::new();
        let mut l_obs_full = 0.0;
        let mut l_obs_base = 0.0;
        if pred_obs_on {
            err_obs.reserve(obs_dim);
            let inv_d = 1.0 / (obs_dim as f64);
            for d in 0..obs_dim {
                let eo = next_obs[d] - obs_preds[d];
                let eob = next_obs[d] - self.model.obs_base[act][d];
                err_obs.push(eo);
                l_obs_full += eo * eo * inv_d;
                l_obs_base += eob * eob * inv_d;
            }
        }
        let s_ext_step = (l_base - l_full) + (l_obs_base - l_obs_full);
        self.model.ext_surplus_ema =
            (1.0 - SURPLUS_EMA) * self.model.ext_surplus_ema + SURPLUS_EMA * s_ext_step;
        self.model.l_full_ema =
            (1.0 - SURPLUS_EMA) * self.model.l_full_ema + SURPLUS_EMA * (l_full + l_obs_full);
        self.model.l_full_bg_ema =
            (1.0 - SURPLUS_EMA) * self.model.l_full_bg_ema + SURPLUS_EMA * l_full_bg;
        if pred_obs_on {
            self.model.l_obs_ema =
                (1.0 - SURPLUS_EMA) * self.model.l_obs_ema + SURPLUS_EMA * l_obs_full;
        }
        if let Some(mu) = full_ipw_mu {
            let s_act_org = (policy_prob(pi_full, act, act_dim) - 1.0 / (act_dim as f64)) / mu
                * (reward - b_state_bg);
            self.model.ext_act_surplus_ema =
                (1.0 - SURPLUS_EMA) * self.model.ext_act_surplus_ema + SURPLUS_EMA * s_act_org;
        }

        let mastery_silence = valid_probs.is_some_and(|ps| {
            ps.iter().copied().fold(0.0f64, f64::max) > 0.99 && (l_full_bg + l_obs_full) <= 0.01
        });

        // Record experience frame for `Propose != Validate` nomination (reward + sensory residuals).
        if !substep_snaps_before.is_empty() {
            let mut err_vec = Vec::with_capacity(1 + err_obs.len());
            err_vec.push(err_r_bg);
            err_vec.extend_from_slice(&err_obs);
            let frame = HistFrame {
                obs: obs_before,
                prev_act: prev_act_before,
                outcome: outcome_before,
                substep_states: substep_snaps_before,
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

        // Precompute exact zero-mean leave-one-active-out Q & r predictions (fixed-origin safe!).
        let n_active = self.model.active_ids.len();
        let cap = self.model.cfg.max_active_units.max(1);
        let core_full = n_active >= cap;
        let mut q_minus_active: Vec<Vec<f64>> = Vec::with_capacity(n_active);
        let mut r_minus_active: Vec<f64> = Vec::with_capacity(n_active);
        let mut active_nonfixed: Vec<(u64, f64)> = Vec::new();
        for (ap, &aid) in self.model.active_ids.iter().enumerate() {
            let (xc, c_b, fixed, ag) =
                self.model
                    .units
                    .iter()
                    .find(|u| u.id == aid)
                    .map_or((0.0, 0.0, true, 0.0), |u| {
                        (
                            lookup_state(&states_before, u.id) - u.x_mean,
                            u.c,
                            u.fixed_seed,
                            u.act_stat.total_gain(),
                        )
                    });
            let qm: Vec<f64> = (0..act_dim)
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
            q_minus_active.push(qm);
            r_minus_active.push(rm);
            if !fixed {
                active_nonfixed.push((aid, ag));
            }
        }
        active_nonfixed.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        // 4. Unified prospective evaluation for ALL units (reward + obs + bilateral IPW).
        let g2 = gamma * gamma;
        let cur_step = self.model.step;
        let act_gated_full = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let var_prior = self.arm_var_prior();
        let gain_cap = (l_base + l_obs_base).max(0.25);

        let mut step_actual_g = vec![0.0; self.model.units.len()];
        let mut step_act_g = vec![0.0; self.model.units.len()];
        let mut pred_valid_inactive = vec![false; self.model.units.len()];
        let mut unit_mastery_flags = vec![false; self.model.units.len()];
        let mut step_max_c = 0.0f64;
        let mut core_dirty = false;
        let mut newly_activated_warm: Vec<(u64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>, f64)> =
            Vec::new();
        let mut best_swap: Option<(u64, u64, f64, Vec<f64>, f64)> = None;

        for (idx, u) in self.model.units.iter_mut().enumerate() {
            let x_raw = lookup_state(&states_before, u.id);
            let xc = x_raw - u.x_mean;
            let c_before = u.c;
            let active_pos = self.model.active_ids.iter().position(|&aid| aid == u.id);
            let bg_pos = self.model.bg_ids.iter().position(|&bid| bid == u.id);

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
                let grp = (e_mr * e_mr - (e_mr - zr).powi(2)).clamp(-1.0, gain_cap);
                let gup = if use_td {
                    (e_mu * e_mu - (e_mu - zu).powi(2)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let gra = (e_mr * e_mr - (e_mr - c_before * zr).powi(2)).clamp(-1.0, gain_cap);
                let gua = if use_td {
                    (e_mu * e_mu - (e_mu - c_before * zu).powi(2)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let mut gop = 0.0;
                let mut goa = 0.0;
                let mut max_zo = 0.0f64;
                let mut l_mo = 0.0;
                if pred_obs_on {
                    let inv_d = 1.0 / (obs_dim as f64);
                    for d in 0..obs_dim {
                        let wo = self.model.obs_core[act][d].weight(1 + ap);
                        let zo = wo * xc;
                        max_zo = max_zo.max(zo.abs());
                        let e_mo = next_obs[d] - (obs_preds[d] - c_before * zo);
                        l_mo += e_mo * e_mo * inv_d;
                        gop += (e_mo * e_mo - (e_mo - zo).powi(2)) * inv_d;
                        goa += (e_mo * e_mo - (e_mo - c_before * zo).powi(2)) * inv_d;
                    }
                    gop = gop.clamp(-1.0, gain_cap);
                    goa = goa.clamp(-1.0, gain_cap);
                }
                let ac = zr.abs() > 0.02 || zu.abs() > 0.02 || max_zo > 0.02;
                let um = mastery_silence && u.proven && ac;
                let valid = !um
                    && (e_mr * e_mr > 1e-4 || (use_td && e_mu * e_mu > 1e-4) || l_mo > 1e-4 || !ac);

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
                    step_act_g[idx] = ga;
                }
                (grp, gup, gop, gra, gua, goa, valid, um, ac)
            } else {
                let zr = u.w_trial[act] * xc;
                let zu = if use_td { u.u_trial[act] * xc } else { 0.0 };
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
                let grp = if bg_pos.is_some() {
                    (e_pred_ref * e_pred_ref - (e_pred_ref - self_bg_term).powi(2)).clamp(-1.0, 1.0)
                } else {
                    (e_pred_ref * e_pred_ref - (e_pred_ref - zr).powi(2)).clamp(-1.0, 1.0)
                };
                let gup = if use_td {
                    (e_u * e_u - (e_u - zu).powi(2)).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let mut gop = 0.0;
                if pred_obs_on && u.w_obs_trial.len() == act_dim {
                    let inv_d = 1.0 / (obs_dim as f64);
                    for (d, &eo) in err_obs.iter().enumerate() {
                        let zo = u.w_obs_trial[act][d] * xc;
                        gop += (eo * eo - (eo - zo).powi(2)) * inv_d;
                    }
                    gop = gop.clamp(-1.0, gain_cap);
                }
                let valid = (bg_pos.is_some() || u.w_n[act] >= 16)
                    && (e_pred_ref * e_pred_ref > 1e-4
                        || (use_td && e_u * e_u > 1e-4)
                        || l_obs_full > 1e-4);

                if let Some(ps) = valid_probs {
                    if !core_full {
                        u.swap_target = None;
                        let q_join: Vec<f64> = (0..act_dim)
                            .map(|a| {
                                let tu = if use_td { gamma * u.u_trial[a] } else { 0.0 };
                                q_full[a] + (u.w_trial[a] + tu) * xc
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
                    } else if !active_nonfixed.is_empty() {
                        let need_new_target = match u.swap_target {
                            None => true,
                            Some(tid) => {
                                !active_nonfixed.iter().any(|(id, _)| *id == tid)
                                    || (active_nonfixed.len() > 1
                                        && u.swap_stat.min_arm_blocks() >= 8
                                        && u.swap_stat.total_gain() <= ACTIVATE_MIN_GAIN)
                            }
                        };
                        if need_new_target {
                            let next_tid = if let Some(old_tid) = u.swap_target
                                && let Some(pos) =
                                    active_nonfixed.iter().position(|(id, _)| *id == old_tid)
                            {
                                active_nonfixed[(pos + 1) % active_nonfixed.len()].0
                            } else {
                                active_nonfixed[0].0
                            };
                            u.swap_target = Some(next_tid);
                            u.swap_stat = TwoArmStat::new();
                            for w in &mut u.w_swap {
                                *w = 0.0;
                            }
                            for n in &mut u.w_swap_n {
                                *n = 0;
                            }
                        }
                        if let Some(tid) = u.swap_target
                            && let Some(ap_j) =
                                self.model.active_ids.iter().position(|&aid| aid == tid)
                        {
                            let q_swap: Vec<f64> = (0..act_dim)
                                .map(|a| q_minus_active[ap_j][a] + u.w_swap[a] * xc)
                                .collect();
                            let pi_swap = greedy_argmax(&q_swap);
                            let pair_ok = pair_positivity(pi_swap, pi_full, ps);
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
                            let bg_other = bg_delta - self_bg_term;
                            let e_mj = reward - (r_minus_active[ap_j] + bg_other);
                            let zs = u.w_swap[act] * xc;
                            let lr = 0.06 / (1.0 + xc * xc);
                            u.w_swap[act] =
                                (u.w_swap[act] * 0.9995 + lr * (e_mj - zs) * xc).clamp(-5.0, 5.0);
                            u.w_swap_n[act] += 1;

                            if !u.fixed_seed
                                && pair_ok
                                && u.x_var >= 1e-4
                                && u.swap_stat.passes_with_prior(
                                    MIN_SWAP_BLOCKS,
                                    MIN_SWAP_EFF,
                                    ACTIVATE_MIN_GAIN,
                                    ACTIVATE_T_STAT,
                                    var_prior,
                                )
                            {
                                let gm = u.swap_stat.total_gain();
                                if best_swap.as_ref().is_none_or(|b| gm > b.2) {
                                    best_swap = Some((u.id, tid, gm, u.w_swap.clone(), u.x_mean));
                                }
                            }
                        }
                    }
                }

                // Local 1D scalar trial updates (strictly post-evaluation, zero matrix inversion)
                let lr = 0.06 / (1.0 + xc * xc);
                u.w_trial[act] =
                    (u.w_trial[act] * 0.9995 + lr * (err_r_bg - zr) * xc).clamp(-5.0, 5.0);
                if use_td {
                    u.u_trial[act] =
                        (u.u_trial[act] * 0.999 + lr * (e_u - zu) * xc).clamp(-5.0, 5.0);
                }
                if pred_obs_on && u.w_obs_trial.len() == act_dim {
                    for (d, &eo) in err_obs.iter().enumerate() {
                        let zo = u.w_obs_trial[act][d] * xc;
                        u.w_obs_trial[act][d] =
                            (u.w_obs_trial[act][d] * 0.9995 + lr * (eo - zo) * xc).clamp(-5.0, 5.0);
                    }
                }
                u.w_n[act] += 1;
                (grp, gup, gop, 0.0, 0.0, 0.0, valid, false, false)
            };

            unit_mastery_flags[idx] = unit_mastery;
            step_actual_g[idx] = g_r_act + g_o_act + 0.25 * g2 * g_u_act;
            u.stat
                .observe(g_r_pot + g_o_pot + 0.25 * g2 * g_u_pot, count_sample);

            let t_pred = u.stat.t_stat();
            let min_t_pred = cornish_fisher_t(ACTIVATE_T_STAT, u.stat.eff_df());
            let pred_passed = u.x_var >= 1e-4
                && u.stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                && u.stat.gain_mean() > ACTIVATE_MIN_GAIN
                && t_pred >= min_t_pred;
            if c_before == 0.0 && pred_passed {
                pred_valid_inactive[idx] = true;
            }

            if !u.fixed_seed {
                let act_stay = full_ipw_mu.is_some()
                    && c_before > 0.0
                    && active_contrib
                    && u.x_var >= 1e-4
                    && u.act_stat.min_arm_blocks() >= 2
                    && u.act_stat.total_gain() > 0.5 * ACTIVATE_MIN_GAIN
                    && u.act_stat.t_stat_with_prior(var_prior) >= 1.5;
                let act_join = valid_probs.is_some()
                    && c_before == 0.0
                    && !core_full
                    && u.x_var >= 1e-4
                    && u.stat.gain_mean() >= -ACTIVATE_MIN_GAIN
                    && u.act_stat.passes_with_prior(
                        MIN_JOIN_BLOCKS,
                        MIN_JOIN_EFF,
                        ACTIVATE_MIN_GAIN,
                        ACTIVATE_T_STAT,
                        var_prior,
                    );
                let stay_active = (c_before > 0.0
                    && u.x_var >= 1e-4
                    && u.stat.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN
                    && t_pred >= 1.5)
                    || act_stay
                    || unit_mastery;
                let can_activate = if act_gated_full && core_full {
                    false
                } else {
                    pred_passed || act_join
                };
                u.c = if !can_activate && !stay_active {
                    0.0
                } else {
                    1.0
                };
                if (c_before == 0.0) != (u.c == 0.0) {
                    core_dirty = true;
                    if c_before == 0.0 && u.c > 0.0 && (act_gated_full || pred_obs_on) {
                        newly_activated_warm.push((
                            u.id,
                            u.w_trial.clone(),
                            u.u_trial.clone(),
                            u.w_obs_trial.clone(),
                            u.x_mean,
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
                let err_scale = self.model.l_full_bg_ema + self.model.l_obs_ema;
                if err_scale > 1e-18 {
                    let v_raw = lookup_state(&v_states_before, u.id);
                    let sens = x_raw - v_raw;
                    let wr = self.model.r_core[act].weight(1 + ap);
                    let mut num = err_r_bg * c_before * wr * sens;
                    if pred_obs_on {
                        let inv_d = 1.0 / (obs_dim as f64);
                        for (d, &eo) in err_obs.iter().enumerate() {
                            let wo = self.model.obs_core[act][d].weight(1 + ap);
                            num += eo * c_before * wo * sens * inv_d;
                        }
                    }
                    let grad = (num / err_scale).clamp(-2.0, 2.0);
                    let log_a = (u.alpha.max(0.002).ln() + 0.005 * grad).clamp(0.002f64.ln(), 0.0);
                    u.alpha = log_a.exp();
                }
            }

            // Update running centering & variance strictly post-evaluation (for diagnostics & marginal credit only!)
            u.age += 1;
            let bm = (1.0 / (u.age as f64)).max(0.005);
            let dx = x_raw - u.x_mean;
            u.x_mean += bm * dx;
            u.x_var = ((1.0 - bm) * u.x_var + bm * dx * (x_raw - u.x_mean)).max(0.0);
        }

        // 5. Update strictly linear fixed-origin RLS heads (ONLY for executed `act`; zero backprop).
        self.model.act_n[act] += 1;
        let base_lr = (1.0 / (self.model.act_n[act] as f64)).max(0.01);
        self.model.base_r[act] += base_lr * (reward - self.model.base_r[act]);
        let base_lam = self.model.cfg.readout_lambda.clamp(0.5, 0.9999);
        self.model.r_core[act].update_with_mode(
            &phi_before,
            reward,
            base_lam,
            self.model.cfg.enable_adaptive_rls,
        );
        if pred_obs_on {
            for (d, &yo) in next_obs.iter().take(obs_dim).enumerate() {
                self.model.obs_base[act][d] += base_lr * (yo - self.model.obs_base[act][d]);
                self.model.obs_core[act][d].update_with_mode(
                    &phi_before,
                    yo,
                    base_lam,
                    self.model.cfg.enable_adaptive_rls,
                );
            }
        }
        if self.model.cfg.enable_predictive_baseline
            && self.model.has_seen_ipw
            && !self.model.bg_ids.is_empty()
        {
            self.model.v_bg.update(&phi_bg, reward - r_pred, AUX_LAMBDA);
        }
        if use_td {
            if !terminal {
                self.model
                    .v_state
                    .update(&phi_before, v_next_obs, AUX_LAMBDA);
                self.model.u_core[act].update(&phi_before, u_target, AUX_LAMBDA);
            } else {
                self.model.u_core[act].update(&phi_before, 0.0, AUX_LAMBDA);
            }
        }

        // Apply validated deployable replacement `M - j + i` or free-slot sync with exact intercept shift.
        if let Some((cand_id, victim_id, _, w_swap_warm, cand_mu)) = best_swap {
            if let Some(vu) = self.model.units.iter_mut().find(|u| u.id == victim_id) {
                vu.c = 0.0;
                vu.swap_target = None;
                vu.swap_stat = TwoArmStat::new();
            }
            if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == cand_id) {
                cu.c = 1.0;
                cu.last_active_step = cur_step;
                cu.act_stat = cu.swap_stat.clone();
                cu.swap_target = None;
                cu.swap_stat = TwoArmStat::new();
                if cu.c > step_max_c {
                    step_max_c = cu.c;
                }
            }
            self.model.swaps_total += 1;
            self.sync_active_core_warm(&[(cand_id, w_swap_warm, cand_mu)], &[], &[]);
        } else if core_dirty {
            let wr: Vec<(u64, Vec<f64>, f64)> = newly_activated_warm
                .iter()
                .map(|(id, w, _, _, mu)| (*id, w.clone(), *mu))
                .collect();
            let wu: Vec<(u64, Vec<f64>, f64)> = newly_activated_warm
                .iter()
                .map(|(id, _, u, _, mu)| (*id, u.clone(), *mu))
                .collect();
            let wo: Vec<(u64, Vec<Vec<f64>>, f64)> = newly_activated_warm
                .into_iter()
                .map(|(id, _, _, o, mu)| (id, o, mu))
                .collect();
            self.sync_active_core_warm(&wr, &wu, &wo);
        }
        self.sync_bg_baseline(&pred_valid_inactive);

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::save_bytes;

    #[test]
    fn fixed_origin_prevents_cross_action_coordinate_drift() {
        let mut cfg = UnifiedDynConfig::new(1, 2, 13001);
        cfg.substeps = 1;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        // Balanced training of both actions on y = 0.5 + 0.4 * x
        let xs = [-1.0, -0.5, 0.0, 0.5, 1.0];
        for rep in 0..40usize {
            for &x in &xs {
                for act in 0..2usize {
                    let y = 0.5 + 0.4 * x;
                    let nx = xs[(rep + act) % xs.len()];
                    ag.step_observe(&[x], None);
                    ag.step_transition(act, y, &[nx], false, true);
                }
            }
        }
        ag.step_observe(&[0.0], None);
        let q0_before = ag.query_reward(0);
        assert!((q0_before - 0.5).abs() < 1e-3, "q0_before={q0_before}");

        // Train ONLY action 1 at x = 1.0 for 160 steps (never touching action 0!)
        for _ in 0..160 {
            ag.step_observe(&[1.0], None);
            ag.step_transition(1, 0.9, &[1.0], false, true);
        }
        ag.step_observe(&[0.0], None);
        let q0_after = ag.query_reward(0);
        assert_eq!(
            q0_before.to_bits(),
            q0_after.to_bits(),
            "action 0 prediction drifted from {q0_before} to {q0_after}"
        );
    }

    #[test]
    fn rollout_view_is_strictly_readonly_and_exact_on_linear_inertia() {
        let mut cfg = UnifiedDynConfig::new(2, 2, 13002);
        cfg.substeps = 1;
        cfg.predict_obs = true;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut p = 0.0f64;
        let mut v = 0.0f64;
        let mut rng = 13002u64 * 1009 + 1;
        ag.step_observe(&[p, v], None);
        for _ in 0..4_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let act = (rng & 1) as usize;
            let u = if act == 1 { 1.0 } else { -1.0 };
            v = 0.8 * v + 0.2 * u;
            p = 0.7 * p + 0.3 * v;
            ag.step_transition(act, 0.0, &[p, v], false, true);
        }
        let snap_full = save_bytes(&ag).unwrap();
        let snap_model = ag.model_bytes().unwrap();
        let plan = [1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1];
        let steps = ag.rollout_plan(&plan);
        assert_eq!(snap_full, save_bytes(&ag).unwrap());
        assert_eq!(snap_model, ag.model_bytes().unwrap());

        let mut tp = p;
        let mut tv = v;
        let mut sq = 0.0;
        for (&a, st) in plan.iter().zip(steps.iter()) {
            let u = if a == 1 { 1.0 } else { -1.0 };
            tv = 0.8 * tv + 0.2 * u;
            tp = 0.7 * tp + 0.3 * tv;
            sq += (st.pred_obs[0] - tp).powi(2) + (st.pred_obs[1] - tv).powi(2);
        }
        let rmse = (sq / (2.0 * plan.len() as f64)).sqrt();
        assert!(rmse < 1e-4, "16-step rollout rmse={rmse}");
    }
}
