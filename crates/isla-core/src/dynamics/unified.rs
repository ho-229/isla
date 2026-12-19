//! Stage 12.2–12.7 unified equation-level dynamical learner (`UnifiedDynAgent`):
//! Single bounded gated bilinear equation (`K = 2` micro-ticks), strictly linear active `LinRls`,
//! `O(1)` local scalar trial evaluators, exact blocked Welford + `TwoArmStat` bilateral evidence,
//! `Propose != Validate` 128-step nomination, conserved Kahan energy flow, opt-in local readout /
//! unit-timescale meta-plasticity, and revocable capacity-paying structural retention.

use serde::{Deserialize, Serialize};

use super::unified_nom::{
    HIST_LEN, HistFrame, NomView, canonical_tuple, coprime_obs_step, eval_signed, lookup_state,
    next_f64, next_u64, next_usize, pick_by_residual_unified, propose_second_order_single,
};
use super::unified_stats::{
    IPW_MIN_PROB, KahanSum, LinRls, TwoArmStat, UniUnit, cornish_fisher_t, disagreement_arms,
    greedy_argmax, pair_positivity, policy_prob,
};
pub use super::unified_stats::{UnifiedDynConfig, UnifiedDynStats, UnifiedUnitInfo};
use super::{SignedSrc, Src};

const ALPHAS: [f64; 4] = [1.0, 0.5, 0.25, 0.125];
const LIN_RIDGE: f64 = 0.04;
const AUX_LAMBDA: f64 = 0.9985;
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
    v_bg: LinRls,
    base_r: Vec<f64>,
    act_n: Vec<u64>,
    next_unit_id: u64,
    step: u64,
    ext_surplus_ema: f64,
    ext_act_surplus_ema: f64,
    l_full_ema: f64,
    l_full_bg_ema: f64,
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

#[derive(Clone, Debug, Serialize, Deserialize)]
struct UnifiedRuntime {
    states: Vec<(u64, f64)>,
    v_states: Vec<(u64, f64)>,
    last_gates: Vec<(u64, f64)>,
    last_substep_states: Vec<Vec<(u64, f64)>>,
    last_obs: Vec<f64>,
    last_prev_act: Option<usize>,
    last_outcome: f64,
    hist: Vec<HistFrame>,
    hist_pos: usize,
}

/// Stage 12.2/12.3 minimal unified equation-level dynamical agent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedDynAgent {
    model: UnifiedModel,
    rt: UnifiedRuntime,
}

impl UnifiedDynAgent {
    pub fn new(cfg: UnifiedDynConfig) -> Self {
        let act_dim = cfg.act_dim;
        let obs_dim = cfg.obs_dim;
        let rng = cfg.seed ^ 0x517c_c1b7_2722_0a95;
        Self {
            model: UnifiedModel {
                cfg,
                units: Vec::new(),
                active_ids: Vec::new(),
                bg_ids: Vec::new(),
                retained_roots: Vec::new(),
                r_core: (0..act_dim).map(|_| LinRls::new(1, LIN_RIDGE)).collect(),
                u_core: (0..act_dim).map(|_| LinRls::new(1, 0.08)).collect(),
                v_state: LinRls::new(1, 0.08),
                v_bg: LinRls::new(1, 0.08),
                base_r: vec![0.0; act_dim],
                act_n: vec![0; act_dim],
                next_unit_id: 1,
                step: 0,
                ext_surplus_ema: 0.0,
                ext_act_surplus_ema: 0.0,
                l_full_ema: 0.0,
                l_full_bg_ema: 0.0,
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
            rt: UnifiedRuntime {
                states: Vec::new(),
                v_states: Vec::new(),
                last_gates: Vec::new(),
                last_substep_states: Vec::new(),
                last_obs: vec![0.0; obs_dim],
                last_prev_act: None,
                last_outcome: 0.0,
                hist: Vec::with_capacity(HIST_LEN),
                hist_pos: 0,
            },
        }
    }

    pub fn config(&self) -> &UnifiedDynConfig {
        &self.model.cfg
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
    }

    /// Directly insert a unit (`active = true` starts with `c = 1.0`,
    /// `active = false` starts silent at `c = 0.0` for prospective validation tests).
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
        self.model.units.push(UniUnit::new(
            id,
            j,
            k,
            l_eff,
            alpha,
            self.model.cfg.act_dim,
            self.model.cfg.init_energy,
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

    pub fn unit_v_state(&self, id: u64) -> Option<f64> {
        self.rt
            .v_states
            .iter()
            .find(|(uid, _)| *uid == id)
            .map(|(_, v)| *v)
    }

    pub fn set_unit_v_state(&mut self, id: u64, value: f64) {
        if let Some((_, v)) = self.rt.v_states.iter_mut().find(|(uid, _)| *uid == id) {
            *v = value.clamp(-1.0, 1.0);
        }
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

    /// Set revocable structural retention roots (default empty). Retained roots and their
    /// upstream `ancestor_cone` are exempt from eviction while continuing to consume finite
    /// `max_units` capacity with zero free energy, conductance, or action authority.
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

    /// Copy ONLY readout plasticity state `(P, h, beta, e2_ema)` from `other`, preserving
    /// readout weights `w` bit-for-bit so step-1 predictions and greedy actions are identical.
    pub fn swap_readout_plasticity_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_plasticity_from(src);
        }
    }

    /// Copy ONLY `(P, beta)` from `other` (preserving `w`, `h`, and `e2_ema`).
    pub fn swap_readout_p_and_beta_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_p_and_beta_from(src);
        }
    }

    /// Copy ONLY covariance matrix `P` from `other` (preserving `w`, `h`, `beta`, and `e2_ema`).
    pub fn swap_readout_p_only_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_p_only_from(src);
        }
    }

    /// Copy ONLY log-forgetting rate `beta` from `other` (preserving `w`, `P`, `h`, and `e2_ema`).
    pub fn swap_readout_beta_only_from(&mut self, other: &Self) {
        for (dst, src) in self.model.r_core.iter_mut().zip(other.model.r_core.iter()) {
            dst.copy_beta_only_from(src);
        }
    }

    /// Copy ONLY readout weights `w` from `other`, preserving `self`'s plasticity state.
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
                swap_cand_blocks: u.swap_stat.cand_blocks(),
                swap_inc_blocks: u.swap_stat.inc_blocks(),
                swap_cand_raw_n: u.swap_stat.cand_raw_n(),
                swap_cand_eff: u.swap_stat.cand_eff(),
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

    /// Hard invariant (Stage 12.3 P0): `{u.id | u.c > 0} == active_ids` and `active_ids.len() <= max_active_units`.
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
        let _ = self.advance(obs, prev_act, 0.0, None);
    }

    pub fn step_observe_with_gate_override(
        &mut self,
        obs: &[f64],
        prev_act: Option<usize>,
        gate_override: Option<&[(u64, f64)]>,
    ) -> Vec<(u64, f64)> {
        self.advance(obs, prev_act, 0.0, gate_override)
    }

    fn advance(
        &mut self,
        obs: &[f64],
        prev_act: Option<usize>,
        outcome: f64,
        gate_override: Option<&[(u64, f64)]>,
    ) -> Vec<(u64, f64)> {
        let substeps = self.model.cfg.substeps.max(1);
        let mut substep_snaps = Vec::with_capacity(substeps);
        let mut last_gates = Vec::with_capacity(self.model.units.len());

        for _ in 0..substeps {
            let old_states = self.rt.states.clone();
            let old_v_states = self.rt.v_states.clone();
            substep_snaps.push(old_states.clone());
            let mut new_states = Vec::with_capacity(self.model.units.len());
            let mut new_v_states = Vec::with_capacity(self.model.units.len());
            last_gates.clear();

            for u in &self.model.units {
                let x_old = lookup_state(&old_states, u.id);
                let v_old = lookup_state(&old_v_states, u.id);
                let vj = eval_signed(u.j, obs, prev_act, outcome, &old_states);
                let vk = eval_signed(u.k, obs, prev_act, outcome, &old_states);
                let g_gate = if let Some(ov) = gate_override
                    && let Some((_, g)) = ov.iter().find(|(uid, _)| *uid == u.id)
                {
                    g.clamp(0.0, 1.0)
                } else if !self.model.cfg.enable_gating || u.l == SignedSrc::ONE {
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
            self.rt.states = new_states;
            self.rt.v_states = new_v_states;
        }

        self.rt.last_gates = last_gates.clone();
        self.rt.last_substep_states = substep_snaps;
        self.rt.last_obs.clear();
        self.rt.last_obs.extend_from_slice(obs);
        self.rt.last_prev_act = prev_act;
        self.rt.last_outcome = outcome;
        last_gates
    }

    fn linear_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(1 + self.model.active_ids.len());
        phi.push(1.0);
        for &aid in &self.model.active_ids {
            if let Some(u) = self.model.units.iter().find(|x| x.id == aid) {
                let xc = lookup_state(states, aid) - u.x_mean;
                phi.push(u.c * xc);
            } else {
                phi.push(0.0);
            }
        }
        phi
    }

    fn bg_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(1 + self.model.bg_ids.len());
        phi.push(1.0);
        for &bid in &self.model.bg_ids {
            if let Some(u) = self.model.units.iter().find(|x| x.id == bid) {
                phi.push(lookup_state(states, bid) - u.x_mean);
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
        let mut s = 0.0;
        for (i, &xi) in phi_bg.iter().enumerate().skip(1) {
            s += self.model.v_bg.weight(i) * xi;
        }
        s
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
            self.model.v_bg = self
                .model
                .v_bg
                .rebuild_preserving(&self.model.bg_ids, &new_bg, &[]);
            self.model.bg_ids = new_bg;
        }
    }

    #[inline]
    fn arm_var_prior(&self) -> f64 {
        self.model.l_full_bg_ema.max(1e-6)
    }

    fn sync_active_core(&mut self) {
        self.sync_active_core_warm(&[], &[]);
    }

    fn sync_active_core_warm(&mut self, warm_r: &[(u64, Vec<f64>)], warm_u: &[(u64, Vec<f64>)]) {
        let use_act_rank = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let min_gain = self.model.cfg.activate_min_gain;
        let min_t = self.model.cfg.activate_t_stat;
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
                        min_gain,
                        min_t,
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
        // P0 fix: ALWAYS clear excess units dropped by active cap BEFORE checking early return!
        for u in &mut self.model.units {
            if u.c > 0.0 && !new_ids.contains(&u.id) {
                u.c = 0.0;
            }
        }
        if !self.model.bg_ids.is_empty()
            && self.model.bg_ids.iter().any(|bid| new_ids.contains(bid))
        {
            let kept_bg: Vec<u64> = self
                .model
                .bg_ids
                .iter()
                .copied()
                .filter(|bid| !new_ids.contains(bid))
                .collect();
            self.model.v_bg = self
                .model
                .v_bg
                .rebuild_preserving(&self.model.bg_ids, &kept_bg, &[]);
            self.model.bg_ids = kept_bg;
        }
        if new_ids == self.model.active_ids {
            return;
        }
        let old_ids = &self.model.active_ids;
        for (a, r) in self.model.r_core.iter_mut().enumerate() {
            let wa: Vec<(u64, f64)> = warm_r
                .iter()
                .filter_map(|(id, ws)| ws.get(a).copied().map(|w| (*id, w)))
                .collect();
            *r = r.rebuild_preserving(old_ids, &new_ids, &wa);
        }
        for (a, u) in self.model.u_core.iter_mut().enumerate() {
            let wa: Vec<(u64, f64)> = warm_u
                .iter()
                .filter_map(|(id, ws)| ws.get(a).copied().map(|w| (*id, w)))
                .collect();
            *u = u.rebuild_preserving(old_ids, &new_ids, &wa);
        }
        self.model.v_state = self
            .model
            .v_state
            .rebuild_preserving(old_ids, &new_ids, &[]);
        self.model.active_ids = new_ids;
    }

    /// Read-only Q-value query (`&self`, zero mutation).
    pub fn query_q_values(&self) -> Vec<f64> {
        let phi = self.linear_features(&self.rt.states);
        let gamma = self.model.cfg.gamma;
        (0..self.model.cfg.act_dim)
            .map(|a| {
                self.model.r_core[a].predict(&phi) + gamma * self.model.u_core[a].predict(&phi)
            })
            .collect()
    }

    /// Read-only greedy action query (`&self`, returns `None` on tie).
    pub fn query_action(&self) -> Option<usize> {
        greedy_argmax(&self.query_q_values())
    }

    /// Read-only behavior policy distribution (`&self`, zero mutation) combining `base_eps`-greedy
    /// control with optional bounded coverage-driven epistemic probing (`enable_active_probe`).
    /// Returns `(action_probs, probe_active)` where `action_probs` sums to `1.0` and can be passed
    /// directly to `step_transition_with_policy`.
    pub fn query_action_policy(&self, base_eps: f64) -> (Vec<f64>, bool) {
        let act_dim = self.model.cfg.act_dim;
        if act_dim == 0 {
            return (Vec::new(), false);
        }
        let eps = base_eps.clamp(0.0, 1.0);
        let phi = self.linear_features(&self.rt.states);
        let gamma = self.model.cfg.gamma;
        let q_full: Vec<f64> = (0..act_dim)
            .map(|a| {
                self.model.r_core[a].predict(&phi) + gamma * self.model.u_core[a].predict(&phi)
            })
            .collect();
        let pi_full = greedy_argmax(&q_full);
        let base_p = eps / (act_dim as f64);
        let mut probs: Vec<f64> = match pi_full {
            Some(g) => (0..act_dim)
                .map(|a| if a == g { (1.0 - eps) + base_p } else { base_p })
                .collect(),
            None => vec![1.0 / (act_dim as f64); act_dim],
        };
        let Some(g) = pi_full else {
            return (probs, false);
        };
        if !self.model.cfg.enable_active_probe || act_dim < 2 || self.model.active_ids.is_empty() {
            return (probs, false);
        }

        let cap = self.model.cfg.max_active_units.max(1);
        let core_full = self.model.active_ids.len() >= cap;
        let mut q_minus_active: Vec<Vec<f64>> = Vec::with_capacity(self.model.active_ids.len());
        for (ap, &aid) in self.model.active_ids.iter().enumerate() {
            let (xc, c_b) = self
                .model
                .units
                .iter()
                .find(|u| u.id == aid)
                .map_or((0.0, 0.0), |u| {
                    (lookup_state(&self.rt.states, u.id) - u.x_mean, u.c)
                });
            q_minus_active.push(
                (0..act_dim)
                    .map(|a| {
                        let wr = self.model.r_core[a].weight(1 + ap);
                        let wu = self.model.u_core[a].weight(1 + ap);
                        q_full[a] - c_b * (wr + gamma * wu) * xc
                    })
                    .collect(),
            );
        }

        let var_prior = self.arm_var_prior();
        let surprised = self.model.l_full_bg_ema > 0.02;
        let mut best_margin = 0.08f64;
        let mut probe_act: Option<usize> = None;
        for u in &self.model.units {
            if u.c > 0.0 || u.x_var < 1e-4 {
                continue;
            }
            let plausible =
                (u.stat.blocks() >= 2 && u.stat.t_stat() >= 2.0) || surprised || u.proven;
            if !plausible {
                continue;
            }
            let xc = lookup_state(&self.rt.states, u.id) - u.x_mean;
            if core_full {
                if !u.swap_stat.needs_probe_with_prior(var_prior)
                    || !u.w_swap_n.iter().any(|&n| n >= 16)
                {
                    continue;
                }
                let Some(tid) = u.swap_target else {
                    continue;
                };
                let Some(ap_j) = self.model.active_ids.iter().position(|&aid| aid == tid) else {
                    continue;
                };
                let q_swap: Vec<f64> = (0..act_dim)
                    .map(|a| q_minus_active[ap_j][a] + u.w_swap[a] * xc)
                    .collect();
                if let Some(ac) = greedy_argmax(&q_swap)
                    && ac != g
                {
                    let margin = q_swap[ac] - q_swap[g];
                    if margin > best_margin {
                        best_margin = margin;
                        probe_act = Some(ac);
                    }
                }
            } else {
                if !u.act_stat.needs_probe_with_prior(var_prior) || !u.w_n.iter().any(|&n| n >= 16)
                {
                    continue;
                }
                let q_join: Vec<f64> = (0..act_dim)
                    .map(|a| q_full[a] + (u.w_trial[a] + gamma * u.u_trial[a]) * xc)
                    .collect();
                if let Some(ac) = greedy_argmax(&q_join)
                    && ac != g
                {
                    let margin = q_join[ac] - q_join[g];
                    if margin > best_margin {
                        best_margin = margin;
                        probe_act = Some(ac);
                    }
                }
            }
        }

        if let Some(ac) = probe_act {
            let target_p = 0.25;
            if probs[ac] < target_p {
                let delta = target_p - probs[ac];
                if probs[g] - delta >= IPW_MIN_PROB {
                    probs[ac] += delta;
                    probs[g] -= delta;
                    return (probs, true);
                }
            }
        }
        (probs, false)
    }

    /// Complete one transition `(act, reward, next_obs, terminal, learn)` without explicit propensity.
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

    /// Complete one transition with explicit scalar execution probability `exec_prob = mu_t(act | h_t)`.
    /// For binary action spaces (`act_dim == 2`), uniquely reconstructs the full pre-execution policy
    /// distribution `[p0, p1]`. For `act_dim >= 3`, scalar `exec_prob` cannot certify positivity of
    /// unchosen actions, so callers should use `step_transition_with_policy` directly.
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

    /// Complete one transition with the full pre-execution behavior policy distribution `action_probs`.
    /// Pre-execution positivity is checked on the full distribution (or the exact two-policy support),
    /// never conditioned on which action happened to be drawn.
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
                let _ = self.advance(next_obs, Some(act), outcome, None);
            }
            return;
        }

        // 1. Snapshot pre-transition state & strictly linear active predictions across all actions.
        let states_before = self.rt.states.clone();
        let v_states_before = self.rt.v_states.clone();
        let substep_snaps_before = self.rt.last_substep_states.clone();
        let obs_before = self.rt.last_obs.clone();
        let prev_act_before = self.rt.last_prev_act;
        let outcome_before = self.rt.last_outcome;
        let phi_before = self.linear_features(&states_before);
        let gamma = self.model.cfg.gamma;
        let r_preds: Vec<f64> = (0..act_dim)
            .map(|a| self.model.r_core[a].predict(&phi_before))
            .collect();
        let u_preds: Vec<f64> = (0..act_dim)
            .map(|a| self.model.u_core[a].predict(&phi_before))
            .collect();
        let q_full: Vec<f64> = (0..act_dim)
            .map(|a| r_preds[a] + gamma * u_preds[a])
            .collect();
        let r_pred = r_preds[act];
        let u_pred = u_preds[act];
        let v_base_pred = self.model.v_state.predict(&phi_before);
        let b_state = if act_dim > 0 {
            r_preds.iter().sum::<f64>() / (act_dim as f64)
        } else {
            0.0
        };
        let phi_bg = self.bg_features(&states_before);
        let bg_delta = self.bg_delta_from(&phi_bg);
        let b_state_bg = b_state + bg_delta;
        let pi_full = greedy_argmax(&q_full);

        // Strict pre-execution full-policy validation (NEVER conditioned on drawn `act`).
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

        // 2. Advance fast dynamics to next state and compute action-centered continuation excess.
        let (v_next_obs, u_target) = if terminal {
            self.reset_episode();
            (0.0, 0.0)
        } else {
            let _ = self.advance(next_obs, Some(act), outcome, None);
            let qs_next = self.query_q_values();
            let v_next = qs_next
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max)
                .clamp(-10.0, 10.0);
            (v_next, v_next - v_base_pred)
        };

        // 3. Organism-level immediate prediction surplus + realized IPW behavioral surplus.
        let err_r = reward - r_pred;
        let err_r_bg = reward - (r_pred + bg_delta);
        let l_full = err_r * err_r;
        let l_full_bg = err_r_bg * err_r_bg;
        let err_base = reward - self.model.base_r[act];
        let l_base = err_base * err_base;
        let s_ext_step = l_base - l_full;
        let alpha_s = self.model.cfg.surplus_ema;
        self.model.ext_surplus_ema =
            (1.0 - alpha_s) * self.model.ext_surplus_ema + alpha_s * s_ext_step;
        self.model.l_full_ema = (1.0 - alpha_s) * self.model.l_full_ema + alpha_s * l_full;
        self.model.l_full_bg_ema = (1.0 - alpha_s) * self.model.l_full_bg_ema + alpha_s * l_full_bg;
        if let Some(mu) = full_ipw_mu {
            let s_act_org = (policy_prob(pi_full, act, act_dim) - 1.0 / (act_dim as f64)) / mu
                * (reward - b_state_bg);
            self.model.ext_act_surplus_ema =
                (1.0 - alpha_s) * self.model.ext_act_surplus_ema + alpha_s * s_act_org;
        }

        // Zero-error, zero-counterfactual mastery silence (deterministic policy max_p > 0.99).
        let mastery_silence = valid_probs.is_some_and(|ps| {
            ps.iter().copied().fold(0.0f64, f64::max) > 0.99 && l_full_bg <= 0.01
        });

        // Record local experience frame for strictly separated `Propose != Validate` nomination.
        if !substep_snaps_before.is_empty() {
            let frame = HistFrame {
                obs: obs_before,
                prev_act: prev_act_before,
                outcome: outcome_before,
                substep_states: substep_snaps_before,
                act,
                err_r: err_r_bg,
            };
            if self.rt.hist.len() < HIST_LEN {
                self.rt.hist.push(frame);
            } else {
                let p = self.rt.hist_pos;
                self.rt.hist[p] = frame;
                self.rt.hist_pos = (p + 1) % HIST_LEN;
            }
        }

        // Precompute exact leave-one-active-out Q & r predictions so inactive units can evaluate
        // deployable replacement `M - j + i` vs `M` in O(1).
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
                    let wu = self.model.u_core[a].weight(1 + ap);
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

        // 4. Unified prospective evaluation for ALL units (`G^pred` + bilateral `TwoArmStat`).
        let dz = self.model.cfg.surplus_deadzone;
        let g2 = gamma * gamma;
        let min_blocks = self.model.cfg.activate_eval_blocks;
        let min_gain = self.model.cfg.activate_min_gain;
        let min_t = self.model.cfg.activate_t_stat;
        let graded = self.model.cfg.graded_conductance;
        let cur_step = self.model.step;
        let act_gated_full = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let var_prior = self.arm_var_prior();

        let mut step_actual_g = vec![0.0; self.model.units.len()];
        let mut step_act_g = vec![0.0; self.model.units.len()];
        let mut pred_valid_inactive = vec![false; self.model.units.len()];
        let mut unit_mastery_flags = vec![false; self.model.units.len()];
        let mut step_max_c = 0.0f64;
        let mut core_dirty = false;
        let mut newly_activated_warm: Vec<(u64, Vec<f64>, Vec<f64>)> = Vec::new();
        let mut best_swap: Option<(u64, u64, f64, Vec<f64>)> = None;

        for (idx, u) in self.model.units.iter_mut().enumerate() {
            let x_raw = lookup_state(&states_before, u.id);
            let xc = x_raw - u.x_mean;
            let c_before = u.c;
            let active_pos = self.model.active_ids.iter().position(|&aid| aid == u.id);
            let bg_pos = self.model.bg_ids.iter().position(|&bid| bid == u.id);

            let (g_r_pot, g_u_pot, g_r_act, g_u_act, count_sample, unit_mastery, active_contrib) =
                if let Some(ap) = active_pos {
                    let wr = self.model.r_core[act].weight(1 + ap);
                    let wu = self.model.u_core[act].weight(1 + ap);
                    let zr = wr * xc;
                    let zu = wu * xc;
                    let e_mr = reward - (r_pred + bg_delta - c_before * zr);
                    let e_mu = u_target - (u_pred - c_before * zu);
                    let grp = (e_mr * e_mr - (e_mr - zr).powi(2)).clamp(-1.0, l_base.max(0.25));
                    let gup = (e_mu * e_mu - (e_mu - zu).powi(2)).clamp(-1.0, 1.0);
                    let gra = (e_mr * e_mr - (e_mr - c_before * zr).powi(2))
                        .clamp(-1.0, l_base.max(0.25));
                    let gua = (e_mu * e_mu - (e_mu - c_before * zu).powi(2)).clamp(-1.0, 1.0);
                    let ac = zr.abs() > 0.02 || zu.abs() > 0.02;
                    let um = mastery_silence && u.proven && ac;
                    let valid = !um && (e_mr * e_mr > 1e-4 || e_mu * e_mu > 1e-4 || !ac);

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
                    (grp, gup, gra, gua, valid, um, ac)
                } else {
                    let zr = u.w_trial[act] * xc;
                    let zu = u.u_trial[act] * xc;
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
                        (e_pred_ref * e_pred_ref - (e_pred_ref - self_bg_term).powi(2))
                            .clamp(-1.0, 1.0)
                    } else {
                        (e_pred_ref * e_pred_ref - (e_pred_ref - zr).powi(2)).clamp(-1.0, 1.0)
                    };
                    let gup = (e_u * e_u - (e_u - zu).powi(2)).clamp(-1.0, 1.0);
                    let valid = (bg_pos.is_some() || u.w_n[act] >= 16)
                        && (e_pred_ref * e_pred_ref > 1e-4 || e_u * e_u > 1e-4);

                    // Bilateral behavioral evaluation for inactive unit (Join when free, Swap M-j+i when full).
                    if let Some(ps) = valid_probs {
                        if !core_full {
                            u.swap_target = None;
                            let q_join: Vec<f64> = (0..act_dim)
                                .map(|a| q_full[a] + (u.w_trial[a] + gamma * u.u_trial[a]) * xc)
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
                                            && u.swap_stat.total_gain() <= min_gain)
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
                                    let (dw, which) =
                                        disagreement_arms(pi_swap, pi_full, act, act_dim);
                                    u.swap_stat.observe(
                                        dw,
                                        which,
                                        1.0 / ps[act],
                                        reward - b_state_bg,
                                        u.w_swap_n[act] >= 16,
                                    );
                                }

                                // Post-evaluation update of standalone leave-j-out swap weights using
                                // predictive control variate (excluding self so deploy == validate).
                                let bg_other = bg_delta - self_bg_term;
                                let e_mj = reward - (r_minus_active[ap_j] + bg_other);
                                let zs = u.w_swap[act] * xc;
                                let lr = 0.06 / (1.0 + xc * xc);
                                u.w_swap[act] = (u.w_swap[act] * 0.9995 + lr * (e_mj - zs) * xc)
                                    .clamp(-5.0, 5.0);
                                u.w_swap_n[act] += 1;

                                if !u.fixed_seed
                                    && pair_ok
                                    && u.x_var >= 1e-4
                                    && u.swap_stat.passes_with_prior(
                                        MIN_SWAP_BLOCKS,
                                        MIN_SWAP_EFF,
                                        min_gain,
                                        min_t,
                                        var_prior,
                                    )
                                {
                                    let gm = u.swap_stat.total_gain();
                                    if best_swap.as_ref().is_none_or(|b| gm > b.2) {
                                        best_swap = Some((u.id, tid, gm, u.w_swap.clone()));
                                    }
                                }
                            }
                        }
                    }

                    // Local 1D scalar trial weight update (strictly post-evaluation, zero matrix inversion)
                    let lr = 0.06 / (1.0 + xc * xc);
                    u.w_trial[act] =
                        (u.w_trial[act] * 0.9995 + lr * (err_r_bg - zr) * xc).clamp(-5.0, 5.0);
                    u.u_trial[act] =
                        (u.u_trial[act] * 0.999 + lr * (e_u - zu) * xc).clamp(-5.0, 5.0);
                    u.w_n[act] += 1;
                    (grp, gup, 0.0, 0.0, valid, false, false)
                };

            unit_mastery_flags[idx] = unit_mastery;
            step_actual_g[idx] = g_r_act + 0.25 * g2 * g_u_act;
            u.stat.observe(g_r_pot + 0.25 * g2 * g_u_pot, count_sample);

            let t_pred = u.stat.t_stat();
            let min_t_pred = cornish_fisher_t(min_t, u.stat.eff_df());
            let pred_passed = u.x_var >= 1e-4
                && u.stat.blocks() >= min_blocks
                && u.stat.gain_mean() > min_gain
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
                    && u.act_stat.total_gain() > 0.5 * min_gain
                    && u.act_stat.t_stat_with_prior(var_prior) >= 1.5;
                let act_join = valid_probs.is_some()
                    && c_before == 0.0
                    && !core_full
                    && u.x_var >= 1e-4
                    && u.stat.gain_mean() >= -min_gain
                    && u.act_stat.passes_with_prior(
                        MIN_JOIN_BLOCKS,
                        MIN_JOIN_EFF,
                        min_gain,
                        min_t,
                        var_prior,
                    );
                let stay_active = (c_before > 0.0
                    && u.x_var >= 1e-4
                    && u.stat.gain_mean() > 0.5 * min_gain
                    && t_pred >= 1.5)
                    || act_stay
                    || unit_mastery;
                // When execution slots are FULL under IPW action-value mode, inactive units enter
                // ONLY via validated deployable replacement (`M - j + i`), never raw `G^pred`.
                let can_activate = if act_gated_full && core_full {
                    false
                } else {
                    pred_passed || act_join
                };
                let target_c = if !can_activate && !stay_active {
                    0.0
                } else if graded {
                    ((t_pred - if stay_active { 1.5 } else { min_t_pred } + 0.5) / 2.5)
                        .clamp(0.0, 1.0)
                } else {
                    1.0
                };
                if graded {
                    let rate_c = if target_c == 0.0 { 0.06 } else { 0.04 };
                    u.c = (u.c + rate_c * (target_c - u.c)).clamp(0.0, 1.0);
                    if u.c < 1e-4 && target_c == 0.0 {
                        u.c = 0.0;
                    }
                } else {
                    u.c = target_c;
                }
                if (c_before == 0.0) != (u.c == 0.0) {
                    core_dirty = true;
                    if c_before == 0.0 && u.c > 0.0 && act_gated_full {
                        newly_activated_warm.push((u.id, u.w_trial.clone(), u.u_trial.clone()));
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
                && !self.model.cfg.fixed_alpha_one
                && let Some(ap) = active_pos
                && self.model.l_full_bg_ema > 1e-18
            {
                let v_raw = lookup_state(&v_states_before, u.id);
                let wr = self.model.r_core[act].weight(1 + ap);
                let sens = x_raw - v_raw;
                let grad =
                    (err_r_bg * c_before * wr * sens / self.model.l_full_bg_ema).clamp(-2.0, 2.0);
                let log_a = (u.alpha.max(0.002).ln() + 0.005 * grad).clamp(0.002f64.ln(), 0.0);
                u.alpha = log_a.exp();
            }

            // Update running centering & variance strictly post-evaluation
            u.age += 1;
            let bm = (1.0 / (u.age as f64)).max(0.005);
            let dx = x_raw - u.x_mean;
            u.x_mean += bm * dx;
            u.x_var = ((1.0 - bm) * u.x_var + bm * dx * (x_raw - u.x_mean)).max(0.0);
        }

        // 5. Update strictly linear active RLS heads (ONLY for executed `act`; zero backprop)
        //    and the strictly action-blind predictive control variate `v_bg`.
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
        if self.model.cfg.enable_predictive_baseline
            && self.model.has_seen_ipw
            && !self.model.bg_ids.is_empty()
        {
            self.model.v_bg.update(&phi_bg, reward - r_pred, AUX_LAMBDA);
        }
        if !terminal {
            self.model
                .v_state
                .update(&phi_before, v_next_obs, AUX_LAMBDA);
            self.model.u_core[act].update(&phi_before, u_target, AUX_LAMBDA);
        } else {
            self.model.u_core[act].update(&phi_before, 0.0, AUX_LAMBDA);
        }

        // Apply validated deployable replacement `M - j + i` (with warm-start weights) or free-slot sync.
        if let Some((cand_id, victim_id, _, w_swap_warm)) = best_swap {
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
            self.sync_active_core_warm(&[(cand_id, w_swap_warm)], &[]);
        } else if core_dirty {
            let wr: Vec<(u64, Vec<f64>)> = newly_activated_warm
                .iter()
                .map(|(id, w, _)| (*id, w.clone()))
                .collect();
            let wu: Vec<(u64, Vec<f64>)> = newly_activated_warm
                .into_iter()
                .map(|(id, _, u)| (id, u))
                .collect();
            self.sync_active_core_warm(&wr, &wu);
        }
        self.sync_bg_baseline(&pred_valid_inactive);

        if step_max_c > self.model.max_c_seen {
            self.model.max_c_seen = step_max_c;
        }
        if step_max_c > 0.0 {
            self.model.active_steps_total += 1;
        }

        // 6. Conserved organism-level predictive + behavioral surplus + tight active-cone maintenance.
        self.update_economy(
            &step_actual_g,
            &step_act_g,
            &pred_valid_inactive,
            &unit_mastery_flags,
            full_ipw_mu.is_some(),
            mastery_silence,
            dz,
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

    fn ancestor_cone(&self, roots: &[u64]) -> Vec<u64> {
        let mut cone: Vec<u64> = roots.to_vec();
        loop {
            let mut added = false;
            let cur_len = cone.len();
            for ci in 0..cur_len {
                let uid = cone[ci];
                let Some(u) = self.model.units.iter().find(|x| x.id == uid) else {
                    continue;
                };
                for s in [u.j.src, u.k.src, u.l.src] {
                    if let Src::Unit(pid) = s
                        && !cone.contains(&pid)
                        && self.model.units.iter().any(|x| x.id == pid)
                    {
                        cone.push(pid);
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }
        cone
    }

    #[allow(clippy::too_many_arguments)]
    fn update_economy(
        &mut self,
        step_actual_g: &[f64],
        step_act_g: &[f64],
        pred_valid_inactive: &[bool],
        unit_mastery_flags: &[bool],
        has_ipw: bool,
        mastery_silence: bool,
        dz: f64,
    ) {
        let alpha_s = self.model.cfg.surplus_ema;
        let n = self.model.units.len();
        let mut raw_pred = vec![0.0; n];
        let mut sum_pred = 0.0;
        let mut raw_act = vec![0.0; n];
        let mut sum_act = 0.0;
        let mut raw_inact_pred = vec![0.0; n];
        let mut sum_inact_pred = 0.0;
        let pred_surv_on = self.model.cfg.enable_predictive_survival && self.model.has_seen_ipw;

        for (idx, u) in self.model.units.iter_mut().enumerate() {
            u.surplus_ema = (1.0 - alpha_s) * u.surplus_ema + alpha_s * step_actual_g[idx];
            if has_ipw {
                u.act_surplus_ema = (1.0 - alpha_s) * u.act_surplus_ema + alpha_s * step_act_g[idx];
            }
            if u.c > 0.0 {
                let pos = (u.surplus_ema - dz).max(0.0);
                raw_pred[idx] = pos;
                sum_pred += pos;
                if has_ipw && self.model.cfg.enable_action_value {
                    let apos = 0.25 * (u.act_surplus_ema - dz).max(0.0);
                    raw_act[idx] = apos;
                    sum_act += apos;
                }
            } else if pred_surv_on && pred_valid_inactive[idx] {
                let ipos = 0.25 * (u.stat.gain_mean() - dz).max(0.0);
                raw_inact_pred[idx] = ipos;
                sum_inact_pred += ipos;
            }
        }

        let ext_pred_cap = (self.model.ext_surplus_ema - dz).max(0.0);
        let scale_pred = if sum_pred > ext_pred_cap && sum_pred > 1e-12 {
            ext_pred_cap / sum_pred
        } else {
            1.0
        };
        let ext_act_cap = if has_ipw && self.model.cfg.enable_action_value {
            0.25 * (self.model.ext_act_surplus_ema - dz).max(0.0)
        } else {
            0.0
        };
        let scale_act = if sum_act > ext_act_cap && sum_act > 1e-12 {
            ext_act_cap / sum_act
        } else {
            1.0
        };
        let inact_pred_cap = if pred_surv_on {
            0.25 * (self.model.l_full_ema - dz).max(0.0)
        } else {
            0.0
        };
        let scale_inact = if sum_inact_pred > inact_pred_cap && sum_inact_pred > 1e-12 {
            inact_pred_cap / sum_inact_pred
        } else {
            1.0
        };

        let mut g_inj = vec![0.0; n];
        let mut step_injected = 0.0;
        for i in 0..n {
            g_inj[i] =
                raw_pred[i] * scale_pred + raw_act[i] * scale_act + raw_inact_pred[i] * scale_inact;
            step_injected += g_inj[i];
        }
        self.model.ext_injected_total.add(step_injected);

        let beta = if self.model.cfg.enable_trophic_credit {
            self.model.cfg.trophic_share.clamp(0.0, 0.9)
        } else {
            0.0
        };
        let mut kept = vec![0.0; n];
        let mut next_pass = vec![0.0; n];
        let mut trophic_in = vec![0.0; n];

        for i in 0..n {
            let f_i = g_inj[i] + self.model.units[i].pass_buf;
            if f_i <= 0.0 {
                continue;
            }
            let parents = if beta > 0.0 {
                self.model.units[i].distinct_unit_parents(&self.model.units)
            } else {
                Vec::new()
            };
            if parents.is_empty() {
                kept[i] = f_i;
            } else {
                kept[i] = (1.0 - beta) * f_i;
                let share = (beta * f_i) / (parents.len() as f64);
                if self.model.cfg.shuffle_trophic_recipient && n > 1 {
                    let src_id = self.model.units[i].id;
                    for pid in parents {
                        let cands: Vec<usize> = (0..n)
                            .filter(|&k| k != i && self.model.units[k].id != pid)
                            .collect();
                        let ridx = if !cands.is_empty() {
                            let mut h = self.model.cfg.seed
                                ^ src_id.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                ^ pid.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                            cands[(next_u64(&mut h) as usize) % cands.len()]
                        } else {
                            (i + 1) % n
                        };
                        next_pass[ridx] += share;
                        trophic_in[ridx] += share;
                    }
                } else {
                    for pid in parents {
                        if let Some(pidx) = self.model.units.iter().position(|u| u.id == pid) {
                            next_pass[pidx] += share;
                            trophic_in[pidx] += share;
                        }
                    }
                }
            }
        }

        // Tight active-cone maintenance pause: ONLY active contributing mastery units + their
        // upstream computational ancestors receive maintenance pause under `mastery_silence`.
        // Unrelated dormant `c == 0` units MUST still pay normal metabolic decay/maintenance.
        let mastery_cone: Vec<u64> = if mastery_silence {
            let roots: Vec<u64> = self
                .model
                .units
                .iter()
                .enumerate()
                .filter(|&(idx, _)| unit_mastery_flags.get(idx).copied().unwrap_or(false))
                .map(|(_, u)| u.id)
                .collect();
            self.ancestor_cone(&roots)
        } else {
            Vec::new()
        };

        let decay = 1.0 - self.model.cfg.energy_decay;
        let maint = self.model.cfg.maint_cost;
        let cur_step = self.model.step;
        for i in 0..n {
            let u = &mut self.model.units[i];
            let harm = if u.c > 0.0 {
                let h_pred = (-u.surplus_ema - dz).max(0.0);
                let h_act = if has_ipw && self.model.cfg.enable_action_value {
                    0.25 * (-u.act_surplus_ema - dz).max(0.0)
                } else {
                    0.0
                };
                h_pred + h_act
            } else {
                0.0
            };
            u.pass_buf = next_pass[i];
            u.direct_gain_total += g_inj[i];
            u.trophic_in_total += trophic_in[i];
            if trophic_in[i] > 0.0 {
                u.last_active_step = cur_step;
            }
            if u.direct_gain_total + u.trophic_in_total > 1.0 {
                u.proven = true;
            }
            self.model.energy_gained_total.add(kept[i]);
            let pause_tax = mastery_silence && mastery_cone.contains(&u.id) && harm == 0.0;
            let eff_decay = if pause_tax { 1.0 } else { decay };
            let eff_maint = if pause_tax { 0.0 } else { maint };
            u.energy = (u.energy * eff_decay + kept[i] - harm - eff_maint).clamp(0.0, 10.0);
        }
    }

    fn dependent_cone(&self, root_id: u64) -> Vec<u64> {
        let mut cone = vec![root_id];
        loop {
            let mut added = false;
            for u in &self.model.units {
                if cone.contains(&u.id) {
                    continue;
                }
                let refs_cone = [u.j.src, u.k.src, u.l.src]
                    .into_iter()
                    .any(|s| matches!(s, Src::Unit(pid) if cone.contains(&pid)));
                if refs_cone {
                    cone.push(u.id);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        cone
    }

    fn evict_cone(&mut self, cone: &[u64]) {
        let mut active_removed = false;
        let mut i = 0usize;
        while i < self.model.units.len() {
            if cone.contains(&self.model.units[i].id) {
                let u = self.model.units.remove(i);
                self.model.evicted_pass_buf_total.add(u.pass_buf);
                if u.c > 0.0 {
                    active_removed = true;
                }
                self.model.evictions_total += 1;
            } else {
                i += 1;
            }
        }
        self.rt.states.retain(|(uid, _)| !cone.contains(uid));
        self.rt.v_states.retain(|(uid, _)| !cone.contains(uid));
        self.model.retained_roots.retain(|id| !cone.contains(id));
        for u in &mut self.model.units {
            if let Some(tid) = u.swap_target
                && cone.contains(&tid)
            {
                u.swap_target = None;
                u.swap_stat = TwoArmStat::new();
            }
        }
        if !self.model.bg_ids.is_empty() && self.model.bg_ids.iter().any(|bid| cone.contains(bid)) {
            let kept_bg: Vec<u64> = self
                .model
                .bg_ids
                .iter()
                .copied()
                .filter(|bid| !cone.contains(bid))
                .collect();
            self.model.v_bg = self
                .model
                .v_bg
                .rebuild_preserving(&self.model.bg_ids, &kept_bg, &[]);
            self.model.bg_ids = kept_bg;
        }
        if active_removed {
            self.sync_active_core();
        }
    }

    fn evolve_step(&mut self) {
        if self.model.cfg.max_units == 0 {
            return;
        }
        if self.model.units.len() >= self.model.cfg.max_units {
            let grace = self.model.cfg.grace_steps;
            let hard_grace = grace.saturating_mul(3);
            let init_e = self.model.cfg.init_energy;
            let retain_dormant = self.model.cfg.enable_dormant_retention;
            let dormant_cap = (self.model.cfg.max_units / 6).max(2);
            let dormant_count = self
                .model
                .units
                .iter()
                .filter(|u| u.c == 0.0 && u.proven)
                .count();

            let retained = self.retained_cone();
            let is_promising = |u: &UniUnit| -> bool {
                u.c == 0.0 && u.age < hard_grace && u.stat.blocks() >= 2 && u.stat.t_stat() > 1.6
            };
            let is_dead_const =
                |u: &UniUnit| -> bool { u.c == 0.0 && !u.proven && u.age >= 64 && u.x_var < 1e-6 };

            let victim = self
                .model
                .units
                .iter()
                .filter(|u| {
                    !u.fixed_seed
                        && u.c == 0.0
                        && !retained.contains(&u.id)
                        && (is_dead_const(u) || (u.age >= grace && !is_promising(u)))
                })
                .filter_map(|u| {
                    let cone = self.dependent_cone(u.id);
                    if !retained.is_empty() && cone.iter().any(|cid| retained.contains(cid)) {
                        return None;
                    }
                    let mut has_active_desc = false;
                    let mut proven_in_cone = usize::from(u.proven);
                    for &cid in &cone {
                        if cid == u.id {
                            continue;
                        }
                        let Some(c) = self.model.units.iter().find(|x| x.id == cid) else {
                            continue;
                        };
                        if c.fixed_seed
                            || (!is_dead_const(c) && c.age < grace)
                            || is_promising(c)
                            || (c.c == 0.0 && c.energy > init_e)
                        {
                            return None;
                        }
                        if c.c > 0.0 {
                            has_active_desc = true;
                        }
                        if c.proven {
                            proven_in_cone += 1;
                        }
                    }
                    if retain_dormant
                        && proven_in_cone > 0
                        && !has_active_desc
                        && dormant_count <= dormant_cap
                    {
                        return None;
                    }
                    let eligible = if is_dead_const(u) && !has_active_desc {
                        true
                    } else if has_active_desc {
                        u.energy <= 0.01
                    } else {
                        u.energy <= init_e
                    };
                    if eligible {
                        Some((u, cone, proven_in_cone))
                    } else {
                        None
                    }
                })
                .min_by(|(a, cone_a, pa), (b, cone_b, pb)| {
                    let key =
                        |u: &UniUnit, cone: &[u64], proven_n: usize| -> (u8, usize, f64, u64) {
                            if is_dead_const(u) {
                                return (0, cone.len(), 0.0, u.id);
                            }
                            if u.trophic_in_total > 0.05 && u.energy > 0.05 {
                                return (2, proven_n, u.energy, u.id);
                            }
                            if retain_dormant && proven_n > 0 {
                                return (2, proven_n, u.energy, u.last_active_step);
                            }
                            (1, cone.len(), 0.0, u.id)
                        };
                    let ka = key(a, cone_a, *pa);
                    let kb = key(b, cone_b, *pb);
                    ka.0.cmp(&kb.0)
                        .then_with(|| ka.1.cmp(&kb.1))
                        .then_with(|| ka.2.partial_cmp(&kb.2).unwrap_or(std::cmp::Ordering::Equal))
                        .then_with(|| ka.3.cmp(&kb.3))
                })
                .map(|(_, cone, _)| cone);
            let Some(vcone) = victim else {
                return;
            };
            self.evict_cone(&vcone);
        }

        let living_units: Vec<(u64, f64)> =
            self.model.units.iter().map(|u| (u.id, u.x_var)).collect();
        let existing_keys: Vec<(SignedSrc, SignedSrc, SignedSrc, u64)> = self
            .model
            .units
            .iter()
            .map(|u| canonical_tuple(u.j, u.k, u.l, u.alpha))
            .collect();
        let obs_cursor = self.model.obs_cursor;
        let view = NomView {
            obs_dim: self.model.cfg.obs_dim,
            obs_cursor,
            act_dim: self.model.cfg.act_dim,
            enable_gating: self.model.cfg.enable_gating,
            shuffle_residual: self.model.cfg.shuffle_nomination_residual,
            enable_second_order: self.model.cfg.enable_second_order_nomination,
            shuffle_s2_time: self.model.cfg.shuffle_second_order_time,
            hist: &self.rt.hist,
            hist_pos: self.rt.hist_pos,
            living_units: &living_units,
            existing_keys: &existing_keys,
        };

        let run_mode_b = self.model.cfg.enable_residual_nomination
            && self.model.cfg.enable_second_order_nomination
            && self.model.mutations_total % 3 == 1;
        let mode_b_cand = if run_mode_b {
            let res = propose_second_order_single(
                &view,
                &mut self.model.rr_cursor,
                &mut self.model.rng,
                &mut self.model.nomination_ops_total,
            );
            let step = coprime_obs_step(self.model.cfg.obs_dim);
            if step > 0 {
                self.model.obs_cursor = (self.model.obs_cursor + step) % self.model.cfg.obs_dim;
            }
            res
        } else {
            None
        };

        let chosen = if let Some(c) = mode_b_cand {
            c
        } else {
            let n_cands = if self.model.cfg.enable_residual_nomination {
                self.model.cfg.nomination_candidates.max(1)
            } else {
                1
            };
            let mut cands: Vec<(SignedSrc, SignedSrc, SignedSrc, f64)> =
                Vec::with_capacity(n_cands);
            for _ in 0..(n_cands * 4) {
                if cands.len() >= n_cands {
                    break;
                }
                let (j, k, l, alpha) = self.sample_mutant();
                let l_eff = if self.model.cfg.enable_gating {
                    l
                } else {
                    SignedSrc::ONE
                };
                let key = canonical_tuple(j, k, l_eff, alpha);
                if !existing_keys.contains(&key)
                    && cands
                        .iter()
                        .all(|&(cj, ck, cl, ca)| canonical_tuple(cj, ck, cl, ca) != key)
                {
                    cands.push((j, k, l_eff, alpha));
                }
            }
            if cands.is_empty() {
                return;
            }
            if self.model.cfg.enable_residual_nomination && self.rt.hist.len() >= 24 {
                let obs_cursor_a = if self.model.cfg.obs_dim > 6 {
                    (self.model.obs_cursor
                        + (self.model.mutations_total as usize % self.model.cfg.obs_dim))
                        % self.model.cfg.obs_dim
                } else {
                    0
                };
                let view_a = NomView {
                    obs_dim: self.model.cfg.obs_dim,
                    obs_cursor: obs_cursor_a,
                    act_dim: self.model.cfg.act_dim,
                    enable_gating: self.model.cfg.enable_gating,
                    shuffle_residual: self.model.cfg.shuffle_nomination_residual,
                    enable_second_order: self.model.cfg.enable_second_order_nomination,
                    shuffle_s2_time: self.model.cfg.shuffle_second_order_time,
                    hist: &self.rt.hist,
                    hist_pos: self.rt.hist_pos,
                    living_units: &living_units,
                    existing_keys: &existing_keys,
                };
                pick_by_residual_unified(
                    &view_a,
                    &cands,
                    &mut self.model.rng,
                    &mut self.model.nomination_ops_total,
                )
            } else {
                cands[0]
            }
        };

        let id = self.model.next_unit_id;
        self.model.next_unit_id += 1;
        self.model.units.push(UniUnit::new(
            id,
            chosen.0,
            chosen.1,
            chosen.2,
            chosen.3,
            self.model.cfg.act_dim,
            self.model.cfg.init_energy,
            false,
        ));
        self.rt.states.push((id, 0.0));
        self.rt.v_states.push((id, 0.0));
        self.model.mutations_total += 1;
    }

    fn sample_alpha(&mut self) -> f64 {
        if self.model.cfg.fixed_alpha_one {
            1.0
        } else if !self.model.cfg.alpha_pool.is_empty() {
            let idx = next_usize(&mut self.model.rng, self.model.cfg.alpha_pool.len());
            self.model.cfg.alpha_pool[idx].clamp(1e-4, 1.0)
        } else {
            ALPHAS[next_usize(&mut self.model.rng, ALPHAS.len())]
        }
    }

    fn sample_external_src(&mut self, allow_neg: bool) -> SignedSrc {
        let obs_dim = self.model.cfg.obs_dim;
        let inputs = obs_dim + usize::from(self.model.cfg.observe_outcome);
        let act_dim = self.model.cfg.act_dim;
        let use_obs = inputs > 0 && (act_dim == 0 || next_f64(&mut self.model.rng) < 0.80);
        let src = if use_obs {
            let i = next_usize(&mut self.model.rng, inputs);
            if i == obs_dim {
                Src::Outcome
            } else {
                Src::Obs(i)
            }
        } else if act_dim > 0 {
            Src::Act(next_usize(&mut self.model.rng, act_dim))
        } else {
            Src::ConstOne
        };
        let neg = allow_neg && next_f64(&mut self.model.rng) < 0.5;
        SignedSrc::new(src, neg)
    }

    fn sample_any_src(&mut self, allow_neg: bool) -> SignedSrc {
        let n = self.model.units.len();
        if n > 0 && next_f64(&mut self.model.rng) < 0.55 {
            let id = self.model.units[next_usize(&mut self.model.rng, n)].id;
            let neg = allow_neg && next_f64(&mut self.model.rng) < 0.5;
            SignedSrc::new(Src::Unit(id), neg)
        } else {
            self.sample_external_src(allow_neg)
        }
    }

    fn sample_mutant(&mut self) -> (SignedSrc, SignedSrc, SignedSrc, f64) {
        let n = self.model.units.len();
        let roll = next_f64(&mut self.model.rng);
        let alpha = self.sample_alpha();
        if n == 0 || roll < 0.20 {
            let j = if n == 0 || next_f64(&mut self.model.rng) < 0.65 {
                self.sample_external_src(false)
            } else {
                self.sample_any_src(false)
            };
            return (j, SignedSrc::ONE, SignedSrc::ONE, alpha);
        }
        if self.model.cfg.enable_gating && roll < 0.42 {
            let j = if next_f64(&mut self.model.rng) < 0.75 {
                self.sample_external_src(false)
            } else {
                self.sample_any_src(false)
            };
            let l = self.sample_any_src(true);
            return (j, SignedSrc::ONE, l, alpha);
        }
        let j = self.sample_any_src(false);
        let k = self.sample_any_src(false);
        (j, k, SignedSrc::ONE, alpha)
    }
}
