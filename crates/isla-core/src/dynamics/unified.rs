//! Stage 12.2 unified equation-level dynamical learner (`UnifiedDynAgent`):
//! 1. Single universal bounded gated bilinear equation with `K = 2` internal micro-ticks per
//!    environment step (moving all multiplication, gating, lag, and 2-step subtraction inside
//!    the graph — zero quadratic `Prod(a, b)` readout privilege).
//! 2. Strictly LINEAR readout (`Q(x, a) = R_hat(x, a) + gamma * U_hat(x, a)`): compact linear-only
//!    `LinRls` over currently active units (`c_i > 0`, `<= max_active_units`, zero `Prod(a, b)`)
//!    paired with O(1) local scalar prospective evaluators for inactive units (`c_i == 0`, zero
//!    `TrialProbe` partner tables, zero `DyadProbe`, zero global probe wiping on core updates).
//! 3. Exact separation of potential gain `g_i(1)` (with matched 1D bias cancellation for
//!    strictly prospective activation) from actual pre-update contribution `g_i(c_i)` for
//!    conserved trophic energy flow (`3-term conservation < 1e-11`, zero-dangling atomic cone GC).
//! 4. Strictly separated `Propose != Validate` residual-guided candidate nomination over a
//!    128-step local sensory/residual ring buffer, exact single-rate exponential-forgetting
//!    blocked Welford validation with active hysteresis, natural dormant retention of quiet
//!    formerly-proven structures (enabling same-`UnitId` re-awakening without a separate
//!    `DormantBank`), optional `Src::Outcome`, and full-trajectory white-noise peak tracking.

use serde::{Deserialize, Serialize};

use super::unified_nom::{
    HIST_LEN, HistFrame, NomView, canonical_tuple, eval_signed, lookup_state, next_f64, next_u64,
    next_usize, pick_by_residual_unified, propose_second_order_single,
};
use super::{SignedSrc, Src};

const ALPHAS: [f64; 4] = [1.0, 0.5, 0.25, 0.125];
const BLOCK_RHO: f64 = 0.92;
const LIN_RIDGE: f64 = 0.04;
const LIN_LAMBDA: f64 = 0.9992;
const AUX_LAMBDA: f64 = 0.9985;
const RLS_MAX_DIAG: f64 = 500.0;

/// Strictly linear online RLS head over `[Bias, x_{id_1}, ..., x_{id_k}]` (ZERO quadratic `Prod`).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct LinRls {
    dim: usize,
    ridge: f64,
    w: Vec<f64>,
    p: Vec<f64>,
    n: u64,
}

impl LinRls {
    fn new(dim: usize, ridge: f64) -> Self {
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
            n: 0,
        }
    }

    fn rebuild_preserving(
        &self,
        old_ids: &[u64],
        new_ids: &[u64],
        warm_weights: &[(u64, f64)],
    ) -> Self {
        let mut next = Self::new(1 + new_ids.len(), self.ridge);
        if !self.w.is_empty() && !next.w.is_empty() {
            next.w[0] = self.w[0];
        }
        for (ni, &nid) in new_ids.iter().enumerate() {
            if let Some(oi) = old_ids.iter().position(|&oid| oid == nid) {
                next.w[1 + ni] = self.w[1 + oi];
                next.p[(1 + ni) * next.dim + (1 + ni)] =
                    (1.0 / self.ridge).min(self.p[(1 + oi) * self.dim + (1 + oi)] * 4.0);
            } else if let Some(&(_, w0)) = warm_weights.iter().find(|(id, _)| *id == nid) {
                next.w[1 + ni] = w0.clamp(-25.0, 25.0);
            }
        }
        next.n = self.n;
        next
    }

    #[inline]
    fn predict(&self, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for (wi, &xi) in self.w.iter().zip(x.iter()) {
            s += wi * xi;
        }
        s
    }

    #[inline]
    fn weight(&self, idx: usize) -> f64 {
        self.w[idx]
    }

    fn update(&mut self, x: &[f64], target: f64, lambda: f64) {
        let d = self.dim;
        if d == 0 || x.len() != d {
            return;
        }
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
        let denom = lambda + xpx;
        if denom <= 1e-12 || !denom.is_finite() {
            return;
        }
        let err = target - self.predict(x);
        let inv_denom = 1.0 / denom;
        for i in 0..d {
            self.w[i] = (self.w[i] + px[i] * inv_denom * err).clamp(-25.0, 25.0);
        }
        let inv_lam = 1.0 / lambda;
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

/// Configuration for the Stage 12.2 unified dynamical learner.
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
            observe_outcome: false,
        }
    }
}

/// Exact exponential-forgetting blocked prospective Welford statistics for one unit.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct BlockStat {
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
    fn new() -> Self {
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

    fn observe(&mut self, gain: f64, count_sample: bool) {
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

    fn t_stat(&self) -> f64 {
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
    fn blocks(&self) -> u64 {
        self.eval_n
    }

    #[inline]
    fn gain_mean(&self) -> f64 {
        self.mean
    }

    #[inline]
    fn eff_df(&self) -> f64 {
        if self.w2 <= 0.0 {
            0.0
        } else {
            ((self.w1 * self.w1) / self.w2 - 1.0).max(1.0)
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct UniUnit {
    id: u64,
    j: SignedSrc,
    k: SignedSrc,
    l: SignedSrc,
    alpha: f64,
    fixed_seed: bool,
    x_mean: f64,
    x_var: f64,
    // O(1) local scalar prospective heads for inactive units (`c == 0`)
    w_trial: Vec<f64>,
    w_n: Vec<u64>,
    u_trial: Vec<f64>,
    // Unified conductance `c in [0, 1]` and prospective blocked Welford stats
    c: f64,
    stat: BlockStat,
    // IPW behavioral action-value stats & deployable replacement (`M - j + i` vs `M`)
    act_stat: BlockStat,
    act_surplus_ema: f64,
    swap_target: Option<u64>,
    w_swap: Vec<f64>,
    w_swap_n: Vec<u64>,
    swap_stat: BlockStat,
    // Exact pre-update actual-contribution surplus & trophic economy
    surplus_ema: f64,
    energy: f64,
    pass_buf: f64,
    direct_gain_total: f64,
    trophic_in_total: f64,
    proven: bool,
    last_active_step: u64,
    age: u64,
}

impl UniUnit {
    fn new(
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
            act_stat: BlockStat::new(),
            act_surplus_ema: 0.0,
            swap_target: None,
            w_swap: vec![0.0; act_dim],
            w_swap_n: vec![0; act_dim],
            swap_stat: BlockStat::new(),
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

    fn canonical_key(&self) -> (SignedSrc, SignedSrc, SignedSrc, u64) {
        canonical_tuple(self.j, self.k, self.l, self.alpha)
    }

    fn distinct_unit_parents(&self, units: &[UniUnit]) -> Vec<u64> {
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
    pub pred_gain_mean: f64,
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

#[derive(Clone, Debug, Serialize, Deserialize)]
struct UnifiedModel {
    cfg: UnifiedDynConfig,
    units: Vec<UniUnit>,
    active_ids: Vec<u64>,
    r_core: Vec<LinRls>,
    u_core: Vec<LinRls>,
    v_state: LinRls,
    base_r: Vec<f64>,
    act_n: Vec<u64>,
    next_unit_id: u64,
    step: u64,
    ext_surplus_ema: f64,
    ext_act_surplus_ema: f64,
    l_full_ema: f64,
    has_seen_ipw: bool,
    ext_injected_total: f64,
    energy_gained_total: f64,
    evicted_pass_buf_total: f64,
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
                r_core: (0..act_dim).map(|_| LinRls::new(1, LIN_RIDGE)).collect(),
                u_core: (0..act_dim).map(|_| LinRls::new(1, 0.08)).collect(),
                v_state: LinRls::new(1, 0.08),
                base_r: vec![0.0; act_dim],
                act_n: vec![0; act_dim],
                next_unit_id: 1,
                step: 0,
                ext_surplus_ema: 0.0,
                ext_act_surplus_ema: 0.0,
                l_full_ema: 0.0,
                has_seen_ipw: false,
                ext_injected_total: 0.0,
                energy_gained_total: 0.0,
                evicted_pass_buf_total: 0.0,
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
                act_gain_mean: u.act_stat.gain_mean(),
                pred_gain_mean: u.stat.gain_mean(),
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
            proven_dormant_count,
            max_c_now,
            max_c_seen: self.model.max_c_seen,
            active_steps_total: self.model.active_steps_total,
            ext_surplus_ema: self.model.ext_surplus_ema,
            ext_act_surplus_ema: self.model.ext_act_surplus_ema,
            ext_injected_total: self.model.ext_injected_total,
            energy_gained_total: self.model.energy_gained_total,
            pass_buf_total,
            evicted_pass_buf_total: self.model.evicted_pass_buf_total,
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
            substep_snaps.push(old_states.clone());
            let mut new_states = Vec::with_capacity(self.model.units.len());
            last_gates.clear();

            for u in &self.model.units {
                let x_old = lookup_state(&old_states, u.id);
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
                new_states.push((u.id, x_new));
                last_gates.push((u.id, g_gate));
            }
            self.rt.states = new_states;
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

    fn sync_active_core(&mut self) {
        self.sync_active_core_warm(&[], &[]);
    }

    fn sync_active_core_warm(&mut self, warm_r: &[(u64, Vec<f64>)], warm_u: &[(u64, Vec<f64>)]) {
        let use_act_rank = self.model.cfg.enable_action_value && self.model.has_seen_ipw;
        let min_blocks = self.model.cfg.activate_eval_blocks;
        let min_gain = self.model.cfg.activate_min_gain;
        let min_t = self.model.cfg.activate_t_stat;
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
                } else if use_act_rank {
                    let df = u.act_stat.eff_df();
                    let min_t_eff = min_t * (1.0 + (min_t * min_t + 1.0) / (4.0 * df));
                    if u.act_stat.blocks() >= min_blocks
                        && u.act_stat.gain_mean() > min_gain
                        && u.act_stat.t_stat() >= min_t_eff
                    {
                        u.act_stat.gain_mean()
                    } else {
                        0.0
                    }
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
        let qs = self.query_q_values();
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

    /// Complete one transition `(act, reward, next_obs, terminal, learn)` without explicit propensity.
    pub fn step_transition(
        &mut self,
        act: usize,
        reward: f64,
        next_obs: &[f64],
        terminal: bool,
        learn: bool,
    ) {
        self.step_transition_with_prob(act, None, reward, next_obs, terminal, learn);
    }

    /// Complete one transition with explicit true execution probability `exec_prob = mu_t(act | h_t)`.
    /// When `exec_prob` is in `[0.02, 0.98]`, enables unbiased IPW behavioral action-value estimation
    /// and deployable replacement testing (`M - j + i` vs `M`); outside that range IPW stays `Unknown`.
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
        let pi_full = greedy_argmax(&q_full);

        // Valid symmetric propensity window `[0.02, 0.98]` for exact unbiased IPW.
        let ipw_mu = if self.model.cfg.enable_action_value
            && act_dim >= 2
            && let Some(mu) = exec_prob
            && (0.02..=0.98).contains(&mu)
        {
            self.model.has_seen_ipw = true;
            Some(mu)
        } else {
            None
        };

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
        let l_full = err_r * err_r;
        let err_base = reward - self.model.base_r[act];
        let l_base = err_base * err_base;
        let s_ext_step = l_base - l_full;
        let alpha_s = self.model.cfg.surplus_ema;
        self.model.ext_surplus_ema =
            (1.0 - alpha_s) * self.model.ext_surplus_ema + alpha_s * s_ext_step;
        self.model.l_full_ema = (1.0 - alpha_s) * self.model.l_full_ema + alpha_s * l_full;
        if let Some(mu) = ipw_mu {
            let s_act_org = (policy_prob(pi_full, act, act_dim) - 1.0 / (act_dim as f64)) / mu
                * (reward - b_state);
            self.model.ext_act_surplus_ema =
                (1.0 - alpha_s) * self.model.ext_act_surplus_ema + alpha_s * s_act_org;
        }

        // Zero-error, zero-counterfactual mastery silence (eps = 0% deterministic success).
        let mastery_silence = self.model.cfg.enable_action_value
            && exec_prob.is_some_and(|p| p > 0.98)
            && l_full <= 0.01;

        // Record local experience frame for strictly separated `Propose != Validate` nomination.
        if !substep_snaps_before.is_empty() {
            let frame = HistFrame {
                obs: obs_before,
                prev_act: prev_act_before,
                outcome: outcome_before,
                substep_states: substep_snaps_before,
                act,
                err_r,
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
                            u.act_stat.gain_mean(),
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

        // 4. Unified prospective evaluation for ALL units (`G^pred` + IPW `G^act` / `M - j + i`).
        let dz = self.model.cfg.surplus_deadzone;
        let g2 = gamma * gamma;
        let min_blocks = self.model.cfg.activate_eval_blocks;
        let min_gain = self.model.cfg.activate_min_gain;
        let min_t = self.model.cfg.activate_t_stat;
        let graded = self.model.cfg.graded_conductance;
        let cur_step = self.model.step;
        let act_gated_full = self.model.cfg.enable_action_value && self.model.has_seen_ipw;

        let mut step_actual_g = vec![0.0; self.model.units.len()];
        let mut step_act_g = vec![0.0; self.model.units.len()];
        let mut pred_valid_inactive = vec![false; self.model.units.len()];
        let mut step_max_c = 0.0f64;
        let mut core_dirty = false;
        let mut newly_activated_warm: Vec<(u64, Vec<f64>, Vec<f64>)> = Vec::new();
        let mut best_swap: Option<(u64, u64, f64, Vec<f64>)> = None;

        for (idx, u) in self.model.units.iter_mut().enumerate() {
            let x_raw = lookup_state(&states_before, u.id);
            let xc = x_raw - u.x_mean;
            let c_before = u.c;
            let active_pos = self.model.active_ids.iter().position(|&aid| aid == u.id);

            let (g_r_pot, g_u_pot, g_r_act, g_u_act, count_sample, unit_mastery) = if let Some(ap) =
                active_pos
            {
                let wr = self.model.r_core[act].weight(1 + ap);
                let wu = self.model.u_core[act].weight(1 + ap);
                let zr = wr * xc;
                let zu = wu * xc;
                let e_mr = reward - (r_pred - c_before * zr);
                let e_mu = u_target - (u_pred - c_before * zu);
                let grp = (e_mr * e_mr - (e_mr - zr).powi(2)).clamp(-1.0, l_base.max(0.25));
                let gup = (e_mu * e_mu - (e_mu - zu).powi(2)).clamp(-1.0, 1.0);
                let gra =
                    (e_mr * e_mr - (e_mr - c_before * zr).powi(2)).clamp(-1.0, l_base.max(0.25));
                let gua = (e_mu * e_mu - (e_mu - c_before * zu).powi(2)).clamp(-1.0, 1.0);
                let active_contrib = zr.abs() > 0.02 || zu.abs() > 0.02;
                let um = mastery_silence && u.proven && active_contrib;
                let valid = !um && (e_mr * e_mr > 1e-4 || e_mu * e_mu > 1e-4 || !active_contrib);

                if let Some(mu) = ipw_mu {
                    let pi_minus = greedy_argmax(&q_minus_active[ap]);
                    let ga = (policy_prob(pi_full, act, act_dim)
                        - policy_prob(pi_minus, act, act_dim))
                        / mu
                        * (reward - b_state);
                    u.act_stat.observe(ga, true);
                    step_act_g[idx] = ga;
                }
                (grp, gup, gra, gua, valid, um)
            } else {
                let zr = u.w_trial[act] * xc;
                let zu = u.u_trial[act] * xc;
                let e_u = u_target - u_pred;
                let grp = (err_r * err_r - (err_r - zr).powi(2)).clamp(-1.0, 1.0);
                let gup = (e_u * e_u - (e_u - zu).powi(2)).clamp(-1.0, 1.0);
                let valid = u.w_n[act] >= 16 && (err_r * err_r > 1e-4 || e_u * e_u > 1e-4);

                // IPW behavioral evaluation for inactive unit (Join when free, Swap M-j+i when full).
                if let Some(mu) = ipw_mu {
                    if !core_full {
                        u.swap_target = None;
                        let q_join: Vec<f64> = (0..act_dim)
                            .map(|a| q_full[a] + (u.w_trial[a] + gamma * u.u_trial[a]) * xc)
                            .collect();
                        let pi_join = greedy_argmax(&q_join);
                        let gj = (policy_prob(pi_join, act, act_dim)
                            - policy_prob(pi_full, act, act_dim))
                            / mu
                            * (reward - b_state);
                        u.act_stat.observe(gj, u.w_n[act] >= 16);
                    } else if !active_nonfixed.is_empty() {
                        let need_new_target = match u.swap_target {
                            None => true,
                            Some(tid) => {
                                !active_nonfixed.iter().any(|(id, _)| *id == tid)
                                    || (active_nonfixed.len() > 1
                                        && u.swap_stat.blocks() >= 16
                                        && u.swap_stat.gain_mean() <= min_gain)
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
                            u.swap_stat = BlockStat::new();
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
                            let gs = (policy_prob(pi_swap, act, act_dim)
                                - policy_prob(pi_full, act, act_dim))
                                / mu
                                * (reward - b_state);
                            u.swap_stat.observe(gs, u.w_swap_n[act] >= 16);

                            // Post-evaluation update of standalone leave-j-out swap weights.
                            let e_mj = reward - r_minus_active[ap_j];
                            let zs = u.w_swap[act] * xc;
                            let lr = 0.06 / (1.0 + xc * xc);
                            u.w_swap[act] =
                                (u.w_swap[act] * 0.9995 + lr * (e_mj - zs) * xc).clamp(-5.0, 5.0);
                            u.w_swap_n[act] += 1;

                            let df_s = u.swap_stat.eff_df();
                            let min_t_s = min_t * (1.0 + (min_t * min_t + 1.0) / (4.0 * df_s));
                            if !u.fixed_seed
                                && u.x_var >= 1e-4
                                && u.swap_stat.blocks() >= min_blocks
                                && u.swap_stat.gain_mean() > min_gain
                                && u.swap_stat.t_stat() >= min_t_s
                            {
                                let gm = u.swap_stat.gain_mean();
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
                    (u.w_trial[act] * 0.9995 + lr * (err_r - zr) * xc).clamp(-5.0, 5.0);
                u.u_trial[act] = (u.u_trial[act] * 0.999 + lr * (e_u - zu) * xc).clamp(-5.0, 5.0);
                u.w_n[act] += 1;
                (grp, gup, 0.0, 0.0, valid, false)
            };

            step_actual_g[idx] = g_r_act + 0.25 * g2 * g_u_act;
            u.stat.observe(g_r_pot + 0.25 * g2 * g_u_pot, count_sample);

            let t_pred = u.stat.t_stat();
            let df_pred = u.stat.eff_df();
            let min_t_pred = min_t * (1.0 + (min_t * min_t + 1.0) / (4.0 * df_pred));
            let pred_passed = u.x_var >= 1e-4
                && u.stat.blocks() >= min_blocks
                && u.stat.gain_mean() > min_gain
                && t_pred >= min_t_pred;
            if c_before == 0.0 && pred_passed {
                pred_valid_inactive[idx] = true;
            }

            if !u.fixed_seed {
                let act_stay = ipw_mu.is_some()
                    && c_before > 0.0
                    && u.x_var >= 1e-4
                    && u.stat.gain_mean() >= -min_gain
                    && u.act_stat.gain_mean() > 0.5 * min_gain
                    && u.act_stat.t_stat() >= 1.5;
                let act_join = ipw_mu.is_some()
                    && c_before == 0.0
                    && !core_full
                    && u.x_var >= 1e-4
                    && u.stat.gain_mean() >= -min_gain
                    && u.act_stat.blocks() >= min_blocks
                    && u.act_stat.gain_mean() > min_gain
                    && u.act_stat.t_stat()
                        >= min_t * (1.0 + (min_t * min_t + 1.0) / (4.0 * u.act_stat.eff_df()));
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

            // Update running centering & variance strictly post-evaluation
            u.age += 1;
            let bm = (1.0 / (u.age as f64)).max(0.005);
            let dx = x_raw - u.x_mean;
            u.x_mean += bm * dx;
            u.x_var = ((1.0 - bm) * u.x_var + bm * dx * (x_raw - u.x_mean)).max(0.0);
        }

        // 5. Update strictly linear active RLS heads (ONLY for executed `act`; zero backprop).
        self.model.act_n[act] += 1;
        let base_lr = (1.0 / (self.model.act_n[act] as f64)).max(0.01);
        self.model.base_r[act] += base_lr * (reward - self.model.base_r[act]);
        self.model.r_core[act].update(&phi_before, reward, LIN_LAMBDA);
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
                vu.swap_stat = BlockStat::new();
            }
            if let Some(cu) = self.model.units.iter_mut().find(|u| u.id == cand_id) {
                cu.c = 1.0;
                cu.last_active_step = cur_step;
                cu.act_stat = cu.swap_stat.clone();
                cu.swap_target = None;
                cu.swap_stat = BlockStat::new();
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

        if step_max_c > self.model.max_c_seen {
            self.model.max_c_seen = step_max_c;
        }
        if step_max_c > 0.0 {
            self.model.active_steps_total += 1;
        }

        // 6. Conserved organism-level predictive + behavioral surplus + evidence-gated maintenance.
        self.update_economy(
            &step_actual_g,
            &step_act_g,
            &pred_valid_inactive,
            ipw_mu.is_some(),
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

    fn update_economy(
        &mut self,
        step_actual_g: &[f64],
        step_act_g: &[f64],
        pred_valid_inactive: &[bool],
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
        self.model.ext_injected_total += step_injected;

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
            self.model.energy_gained_total += kept[i];
            // Evidence-gated maintenance: under zero-error, zero-counterfactual mastery silence,
            // do not starve proven structures simply because control eliminated error variance.
            let pause_tax = mastery_silence && u.proven && harm == 0.0;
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
                self.model.evicted_pass_buf_total += u.pass_buf;
                if u.c > 0.0 {
                    active_removed = true;
                }
                self.model.evictions_total += 1;
            } else {
                i += 1;
            }
        }
        self.rt.states.retain(|(uid, _)| !cone.contains(uid));
        for u in &mut self.model.units {
            if let Some(tid) = u.swap_target
                && cone.contains(&tid)
            {
                u.swap_target = None;
                u.swap_stat = BlockStat::new();
            }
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
                        && (is_dead_const(u) || (u.age >= grace && !is_promising(u)))
                })
                .filter_map(|u| {
                    let cone = self.dependent_cone(u.id);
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
            .map(UniUnit::canonical_key)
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

        let mode_b_cand = if self.model.cfg.enable_residual_nomination
            && self.model.cfg.enable_second_order_nomination
            && self.model.mutations_total % 3 == 1
        {
            propose_second_order_single(
                &view,
                &mut self.model.rr_cursor,
                &mut self.model.rng,
                &mut self.model.nomination_ops_total,
            )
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
                let view_a = NomView {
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
        if self.model.cfg.obs_dim > 6 {
            self.model.obs_cursor = (self.model.obs_cursor + 6) % self.model.cfg.obs_dim;
        }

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
        self.model.mutations_total += 1;
    }

    fn sample_alpha(&mut self) -> f64 {
        if self.model.cfg.fixed_alpha_one {
            1.0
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

#[inline]
fn greedy_argmax(qs: &[f64]) -> Option<usize> {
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
fn policy_prob(pi: Option<usize>, act: usize, act_dim: usize) -> f64 {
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
