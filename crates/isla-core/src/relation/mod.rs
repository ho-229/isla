//! Stage 7.1: Unified revocable relational hypotheses (`RelationAgent`).
//!
//! Unites gated continuous latches (`LatchSpec`), learned diagonal-metric geometric predicates
//! (`GeoPredicatePool` over unified workspace `z_t = [cont_t, latches_t]`), isolated private
//! continuous affine relations (`RlsAffine`), signed vector-residual & binary hidden-mode
//! discovery (`ModeGraph` over `[disc_t, geo_bits, one_hot(prev_act)]`), single-update-per-sample
//! promotion, truly scale-invariant prequential evidence (`PrequentialTest`), localized
//! revocation (`SurpriseMonitor`), four-state interventional equivalence separating read-only
//! knowledge sharing (`SharedTentative`) from state destruction (`VerifiedEquivalent`),
//! action-permutation symmetry discovery (`SymmetryHyp`), and verified 2-step `PlanGate`s.

pub mod affine;
pub mod evidence;
pub mod metric;
pub mod mode_graph;

use affine::{LatchSpec, MeanVecBaseline, RlsAffine, vec_mse};
use evidence::{
    ActionOutcomeStats, Dep, EquivState, HypId, MIN_PROSP_N, Perm, PrequentialTest, REL_GAIN,
    ScalarScale, SurpriseMonitor, SymmetryHyp,
};
use metric::{GeoPredKind, GeoPredicatePool};
use mode_graph::ModeGraph;
use serde::{Deserialize, Serialize};

use crate::expr::next_u32;

const MAX_LATCHES: usize = 4;
const MAX_LATCH_SHADOWS: usize = 18;
const MAX_MODE_SHADOWS: usize = 12;
const SHADOW_MAX_AGE: u32 = 360;
const SHADOW_FAIL_AGE: u32 = 48;
const N_COV: f64 = 8.0;
const N_ACT_MIN: f64 = 4.0;
const DIST_MARGIN: f64 = 0.15;
const EQ_TOST_TOL: f64 = 0.20;
const SYM_TOL: f64 = 0.15;
const RLS_RIDGE: f64 = 0.05;
const INIT_LOSS_GAMMA: f64 = 0.94;

/// Configuration for `RelationAgent`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RelationConfig {
    pub cont_dim: usize,
    pub disc_dim: usize,
    pub num_actions: usize,
    pub out_dim: usize,
    pub binary_target: bool,
    pub enable_latch: bool,
    pub enable_modes: bool,
    pub enable_bisim: bool,
    pub enable_geo_predicates: bool,
    pub scalar_surprise_only: bool,
    pub scalar_surprise_zero_center: bool,
    pub isotropic_metric_only: bool,
    pub max_states: usize,
    pub seed: u64,
}

impl RelationConfig {
    pub fn continuous(
        cont_dim: usize,
        disc_dim: usize,
        num_actions: usize,
        out_dim: usize,
        seed: u64,
    ) -> Self {
        Self {
            cont_dim,
            disc_dim,
            num_actions,
            out_dim: out_dim.max(1),
            binary_target: false,
            enable_latch: cont_dim > 0 && disc_dim > 0,
            enable_modes: disc_dim > 0 || num_actions > 0,
            enable_bisim: true,
            enable_geo_predicates: false,
            scalar_surprise_only: false,
            scalar_surprise_zero_center: false,
            isotropic_metric_only: false,
            max_states: 6,
            seed,
        }
    }

    pub fn binary(cont_dim: usize, disc_dim: usize, num_actions: usize, seed: u64) -> Self {
        Self {
            cont_dim,
            disc_dim,
            num_actions,
            out_dim: 1,
            binary_target: true,
            enable_latch: cont_dim > 0 && disc_dim > 0,
            enable_modes: disc_dim > 0 || num_actions > 0,
            enable_bisim: true,
            enable_geo_predicates: cont_dim > 0,
            scalar_surprise_only: false,
            scalar_surprise_zero_center: false,
            isotropic_metric_only: false,
            max_states: 6,
            seed,
        }
    }
}

/// Output of `query`, `step_frozen`, and `observe`.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationPred {
    pub values: Vec<f64>,
    pub mode: u8,
    pub perm: Perm,
}

/// Diagnostic telemetry snapshot for `RelationAgent`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RelationStats {
    pub n_modes: usize,
    pub max_modes_seen: usize,
    pub latched_slots: usize,
    pub promoted_relations: u64,
    pub promoted_predicates: u64,
    pub revocations: u64,
    pub bisim_merged: u64,
    pub pruned_unreachable: u64,
    pub unknown_blocks: u64,
    pub shared_pairs: usize,
    pub validated_symmetries: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LatchHyp {
    id: HypId,
    version: u32,
    spec: LatchSpec,
    perm: Perm,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ModeSlot {
    id: HypId,
    version: u32,
    deps: Vec<Dep>,
    perm: Perm,
    mean_base: MeanVecBaseline,
    affine: RlsAffine,
    act_affines: Vec<RlsAffine>,
    act_means: Vec<MeanVecBaseline>,
    affine_vs_mean: PrequentialTest,
    /// Per-(geo_ctx, action) two-track outcome statistics (`len = n_ctx`, inner `len = num_actions.max(1)`).
    ctx_outcomes: Vec<Vec<ActionOutcomeStats>>,
    surprise: SurpriseMonitor,
}

impl ModeSlot {
    fn new(
        id: HypId,
        in_dim: usize,
        out_dim: usize,
        num_actions: usize,
        n_ctx: usize,
        deps: Vec<Dep>,
    ) -> Self {
        let act_n = num_actions.max(1);
        let ctx_n = n_ctx.max(1);
        Self {
            id,
            version: 1,
            deps,
            perm: Perm::Think,
            mean_base: MeanVecBaseline::new(out_dim),
            affine: RlsAffine::new(in_dim, out_dim, RLS_RIDGE),
            act_affines: (0..num_actions)
                .map(|_| RlsAffine::new(in_dim, out_dim, RLS_RIDGE))
                .collect(),
            act_means: (0..num_actions)
                .map(|_| MeanVecBaseline::new(out_dim))
                .collect(),
            affine_vs_mean: PrequentialTest::default(),
            ctx_outcomes: vec![vec![ActionOutcomeStats::default(); act_n]; ctx_n],
            surprise: SurpriseMonitor::new(),
        }
    }

    fn reset_continuous(&mut self, in_dim: usize, out_dim: usize, num_actions: usize) {
        self.version = self.version.saturating_add(1);
        self.perm = Perm::Think;
        self.mean_base = MeanVecBaseline::new(out_dim);
        self.affine = RlsAffine::new(in_dim, out_dim, RLS_RIDGE);
        self.act_affines = (0..num_actions)
            .map(|_| RlsAffine::new(in_dim, out_dim, RLS_RIDGE))
            .collect();
        self.act_means = (0..num_actions)
            .map(|_| MeanVecBaseline::new(out_dim))
            .collect();
        self.affine_vs_mean = PrequentialTest::default();
    }

    fn reset_ctx_outcomes(&mut self, n_ctx: usize, num_actions: usize) {
        let act_n = num_actions.max(1);
        self.ctx_outcomes = vec![vec![ActionOutcomeStats::default(); act_n]; n_ctx.max(1)];
    }

    /// Strict `Think` gate: `Perm::Think` never exposes unvalidated affine weights externally.
    fn predict_cont(&self, z: &[f64], act: Option<u16>, allow_affine: bool) -> Vec<f64> {
        let can_use = allow_affine && self.perm != Perm::Think;
        if let Some(a) = act
            && let Some(af) = self.act_affines.get(a as usize)
        {
            return if can_use {
                af.predict(z)
            } else {
                self.act_means[a as usize].predict()
            };
        }
        if can_use {
            self.affine.predict(z)
        } else {
            self.mean_base.predict()
        }
    }

    fn outcome(&self, ctx: usize, act: Option<u16>) -> &ActionOutcomeStats {
        let c = ctx.min(self.ctx_outcomes.len() - 1);
        let a = act
            .map_or(0, usize::from)
            .min(self.ctx_outcomes[c].len() - 1);
        &self.ctx_outcomes[c][a]
    }

    fn outcome_mut(&mut self, ctx: usize, act: Option<u16>) -> &mut ActionOutcomeStats {
        let c = ctx.min(self.ctx_outcomes.len() - 1);
        let a = act
            .map_or(0, usize::from)
            .min(self.ctx_outcomes[c].len() - 1);
        &mut self.ctx_outcomes[c][a]
    }

    fn predict_bin(&self, ctx: usize, act: Option<u16>) -> f64 {
        let st = self.outcome(ctx, act);
        if st.n_eff < 1.0 {
            0.5
        } else {
            st.mean.clamp(0.0, 1.0)
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LatchShadow {
    spec: LatchSpec,
    deps: Vec<Dep>,
    /// Length `ns * act_slots`, indexed by `q * act_slots + a_idx`.
    cand: Vec<RlsAffine>,
    base: Vec<RlsAffine>,
    act_slots: usize,
    vs_base: PrequentialTest,
    vs_main: PrequentialTest,
    val: f64,
    has_val: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ModeShadow {
    graph: ModeGraph,
    deps: Vec<Dep>,
    slots: Vec<ModeSlot>,
    base_slots: Vec<ModeSlot>,
    vs_main: PrequentialTest,
    vs_base: PrequentialTest,
    cur_q: u8,
    base_q: u8,
    age: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PrevCtrl {
    q: u8,
    z: Vec<f64>,
    geo_ctx: usize,
    shadow_vals: Vec<(LatchSpec, f64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PlanGate {
    prep: u16,
    goal: u16,
    stats: ActionOutcomeStats,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RelationModel {
    cfg: RelationConfig,
    next_id: u32,
    tick: u64,
    query_ticks: u64,
    rng: u64,
    graph: ModeGraph,
    slots: Vec<ModeSlot>,
    init_q: u8,
    init_loss: Vec<f64>,
    init_cal_eps: u32,
    init_locked: bool,
    has_episodes: bool,
    latches: Vec<LatchHyp>,
    geo: GeoPredicatePool,
    scale: ScalarScale,
    latch_shadows: Vec<LatchShadow>,
    mode_shadows: Vec<ModeShadow>,
    recent_rejected: Vec<ModeGraph>,
    symmetries: Vec<SymmetryHyp>,
    plan_gates: Vec<PlanGate>,
    struct_cooldown: u32,
    stats: RelationStats,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RelationRuntime {
    cur_q: u8,
    latch_vals: Vec<f64>,
    init_probes: Vec<(u8, f64, u32)>,
    probe_valid: bool,
    prev_ctrl: Option<PrevCtrl>,
    active_plan: Option<(u16, u16, bool)>,
    prev_prev_act: Option<u16>,
}

/// Unified Stage 7.1 relational hypothesis agent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RelationAgent {
    model: RelationModel,
    rt: RelationRuntime,
}

fn build_trans_u(
    disc: &[u8],
    disc_dim: usize,
    geo_bit: Option<u8>,
    prev_act: Option<u16>,
    num_actions: usize,
) -> Vec<u8> {
    let g_len = usize::from(geo_bit.is_some());
    let mut u = vec![0u8; disc_dim + g_len + num_actions];
    for (i, &b) in disc.iter().take(disc_dim).enumerate() {
        u[i] = u8::from(b != 0);
    }
    if let Some(gb) = geo_bit {
        u[disc_dim] = gb;
    }
    if let Some(a) = prev_act
        && (a as usize) < num_actions
    {
        u[disc_dim + g_len + a as usize] = 1;
    }
    u
}

fn build_cont_z(cont: &[f64], cont_dim: usize, latch_vals: &[f64]) -> Vec<f64> {
    let mut z = Vec::with_capacity(cont_dim + latch_vals.len());
    for i in 0..cont_dim {
        z.push(cont.get(i).copied().unwrap_or(0.0));
    }
    z.extend_from_slice(latch_vals);
    z
}

fn permutations_non_id(n: usize) -> Vec<Vec<u16>> {
    if !(2..=4).contains(&n) {
        return Vec::new();
    }
    let mut cur: Vec<u16> = (0..n as u16).collect();
    let id = cur.clone();
    let mut out = Vec::new();
    fn heap(k: usize, arr: &mut [u16], id: &[u16], out: &mut Vec<Vec<u16>>) {
        if k == 1 {
            if arr != id {
                out.push(arr.to_vec());
            }
            return;
        }
        heap(k - 1, arr, id, out);
        for i in 0..(k - 1) {
            if k.is_multiple_of(2) {
                arr.swap(i, k - 1);
            } else {
                arr.swap(0, k - 1);
            }
            heap(k - 1, arr, id, out);
        }
    }
    heap(n, &mut cur, &id, &mut out);
    out
}

impl RelationAgent {
    pub fn new(cfg: RelationConfig) -> Self {
        let mut next_id = 1u32;
        let slot0 = ModeSlot::new(
            HypId(next_id),
            cfg.cont_dim,
            cfg.out_dim,
            cfg.num_actions,
            1,
            Vec::new(),
        );
        next_id += 1;
        let geo = GeoPredicatePool::new(cfg.cont_dim, cfg.num_actions, cfg.isotropic_metric_only);
        let seed = cfg.seed.max(1);
        let model = RelationModel {
            cfg,
            next_id,
            tick: 0,
            query_ticks: 0,
            rng: seed ^ 0x9e37_79b9_7f4a_7c15,
            graph: ModeGraph::single(),
            slots: vec![slot0],
            init_q: 0,
            init_loss: vec![0.0],
            init_cal_eps: 0,
            init_locked: false,
            has_episodes: false,
            latches: Vec::new(),
            geo,
            scale: ScalarScale::default(),
            latch_shadows: Vec::new(),
            mode_shadows: Vec::new(),
            recent_rejected: Vec::new(),
            symmetries: Vec::new(),
            plan_gates: Vec::new(),
            struct_cooldown: 0,
            stats: RelationStats {
                n_modes: 1,
                max_modes_seen: 1,
                ..RelationStats::default()
            },
        };
        let rt = RelationRuntime {
            cur_q: 0,
            latch_vals: Vec::new(),
            init_probes: Vec::new(),
            probe_valid: false,
            prev_ctrl: None,
            active_plan: None,
            prev_prev_act: None,
        };
        Self { model, rt }
    }

    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&self.model)
    }

    pub fn n_modes(&self) -> usize {
        self.model.graph.len()
    }

    pub fn init_mode(&self) -> u8 {
        self.model.init_q
    }

    pub fn latched_slots(&self) -> usize {
        self.model.latches.len()
    }

    pub fn active_geo_kind(&self) -> Option<GeoPredKind> {
        self.model.geo.active_kind()
    }

    pub fn active_geo_update_count(&self) -> u64 {
        self.model.geo.active_update_count()
    }

    pub fn mode_affine_updates(&self, q: usize) -> u64 {
        self.model.slots.get(q).map_or(0, |s| s.affine.n)
    }

    pub fn plan_gate_count(&self, prep: u16, goal: u16) -> u64 {
        self.model
            .plan_gates
            .iter()
            .find(|g| g.prep == prep && g.goal == goal)
            .map_or(0, |g| g.stats.n_total)
    }

    pub fn active_plan(&self) -> Option<(u16, u16, bool)> {
        self.rt.active_plan
    }

    pub fn stats(&self) -> RelationStats {
        let mut s = self.model.stats.clone();
        s.n_modes = self.model.graph.len();
        s.latched_slots = self.model.latches.len();
        s.promoted_predicates = self.model.geo.promoted_count;
        s.validated_symmetries = self
            .model
            .symmetries
            .iter()
            .filter(|h| h.perm_tier != Perm::Think)
            .count();
        let ns = self.model.graph.len();
        let mut shared = 0usize;
        for i in 0..ns {
            for j in (i + 1)..ns {
                if self.classify_pair(i, j) == EquivState::SharedTentative {
                    shared += 1;
                }
            }
        }
        s.shared_pairs = shared;
        s
    }

    pub fn validated_symmetries(&self) -> Vec<SymmetryHyp> {
        self.model
            .symmetries
            .iter()
            .filter(|h| h.perm_tier != Perm::Think)
            .cloned()
            .collect()
    }

    pub fn reset_runtime(&mut self) {
        self.rt.cur_q = self.model.init_q.min((self.model.graph.len() - 1) as u8);
        self.rt.latch_vals = vec![0.0; self.model.latches.len()];
        self.rt.init_probes.clear();
        self.rt.probe_valid = false;
        self.rt.prev_ctrl = None;
        self.rt.active_plan = None;
        self.rt.prev_prev_act = None;
    }

    pub fn reset_episode(&mut self) {
        self.model.has_episodes = true;
        if !self.model.init_locked
            && self.rt.probe_valid
            && self.rt.init_probes.len() == self.model.graph.len()
        {
            let mut updated = false;
            for (s, &(_, sum_l, cnt)) in self.rt.init_probes.iter().enumerate() {
                if cnt > 0 {
                    let avg = sum_l / f64::from(cnt);
                    self.model.init_loss[s] =
                        INIT_LOSS_GAMMA * self.model.init_loss[s] + (1.0 - INIT_LOSS_GAMMA) * avg;
                    updated = true;
                }
            }
            if updated {
                self.model.init_cal_eps = self.model.init_cal_eps.saturating_add(1);
                let mut order: Vec<usize> = (0..self.model.init_loss.len()).collect();
                order.sort_by(|&a, &b| self.model.init_loss[a].total_cmp(&self.model.init_loss[b]));
                self.model.init_q = order[0] as u8;
                if self.model.init_cal_eps >= 35
                    && order.len() >= 2
                    && self.model.init_loss[order[1]] > 0.05
                    && self.model.init_loss[order[0]] < 0.15 * self.model.init_loss[order[1]]
                {
                    self.model.init_locked = true;
                }
            }
        }
        let ns = self.model.graph.len();
        self.rt.cur_q = self.model.init_q.min((ns - 1) as u8);
        self.rt.latch_vals = vec![0.0; self.model.latches.len()];
        for ls in &mut self.model.latch_shadows {
            ls.val = 0.0;
            ls.has_val = false;
        }
        for sh in &mut self.model.mode_shadows {
            sh.cur_q = self.model.init_q.min((sh.graph.len() - 1) as u8);
            sh.base_q = self.rt.cur_q;
        }
        self.rt.init_probes = (0..ns as u8).map(|s| (s, 0.0, 0)).collect();
        self.rt.probe_valid = ns >= 2 && !self.model.init_locked;
        self.rt.prev_ctrl = None;
        self.rt.active_plan = None;
        self.rt.prev_prev_act = None;
    }

    fn next_latches_ro(&self, cont: &[f64], disc: &[u8]) -> Vec<f64> {
        let mut lvals = self.rt.latch_vals.clone();
        for (i, lh) in self.model.latches.iter().enumerate() {
            if lh.spec.matches(disc) {
                lvals[i] = lh.spec.extract(cont);
            }
        }
        lvals
    }

    fn advance_runtime_latches(&mut self, cont: &[f64], disc: &[u8]) {
        for (i, lh) in self.model.latches.iter().enumerate() {
            if lh.spec.matches(disc) {
                self.rt.latch_vals[i] = lh.spec.extract(cont);
            }
        }
    }

    fn advance_shadow_latches(&mut self, cont: &[f64], disc: &[u8]) {
        for ls in &mut self.model.latch_shadows {
            if ls.spec.matches(disc) {
                ls.val = ls.spec.extract(cont);
                ls.has_val = true;
            }
        }
    }

    /// Strictly read-only prediction, identical to `clone().step_frozen(...)`.
    pub fn query(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        query_act: Option<u16>,
    ) -> RelationPred {
        let lvals = self.next_latches_ro(cont, disc);
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &lvals);
        let gbit = self.model.geo.active_bit(&z);
        let u = build_trans_u(
            disc,
            self.model.cfg.disc_dim,
            gbit,
            prev_act,
            self.model.cfg.num_actions,
        );
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        let nq = if advance_mode {
            self.model.graph.step(self.rt.cur_q, &u)
        } else {
            self.rt.cur_q
        };
        self.predict_at(nq, &z, gbit.unwrap_or(0) as usize, query_act)
    }

    /// Frozen step advancing runtime mode & latch cursors ONLY (`model_bytes()` invariant).
    pub fn step_frozen(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        query_act: Option<u16>,
    ) -> RelationPred {
        self.advance_runtime_latches(cont, disc);
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &self.rt.latch_vals);
        let gbit = self.model.geo.active_bit(&z);
        let u = build_trans_u(
            disc,
            self.model.cfg.disc_dim,
            gbit,
            prev_act,
            self.model.cfg.num_actions,
        );
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        if advance_mode {
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &u);
        }
        self.predict_at(self.rt.cur_q, &z, gbit.unwrap_or(0) as usize, query_act)
    }

    /// Strictly read-only greedy/planned action query using continuous inputs, latches,
    /// learned geometric predicates, and hidden modes (`== clone().select_action_frozen(...)`).
    pub fn query_action(&self, cont: &[f64], disc: &[u8], prev_act: Option<u16>) -> Option<u16> {
        let lvals = self.next_latches_ro(cont, disc);
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &lvals);
        let gbit = self.model.geo.active_bit(&z);
        let u = build_trans_u(
            disc,
            self.model.cfg.disc_dim,
            gbit,
            prev_act,
            self.model.cfg.num_actions,
        );
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        let nq = if advance_mode {
            self.model.graph.step(self.rt.cur_q, &u)
        } else {
            self.rt.cur_q
        };
        self.select_action_at(nq, disc, gbit).map(|(a, _)| a)
    }

    /// Frozen action selection advancing runtime cursors ONLY (`model_bytes()` invariant).
    pub fn select_action_frozen(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Option<u16> {
        self.advance_runtime_latches(cont, disc);
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &self.rt.latch_vals);
        let gbit = self.model.geo.active_bit(&z);
        let u = build_trans_u(
            disc,
            self.model.cfg.disc_dim,
            gbit,
            prev_act,
            self.model.cfg.num_actions,
        );
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        if advance_mode {
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &u);
        }
        self.select_action_at(self.rt.cur_q, disc, gbit)
            .map(|(a, _)| a)
    }

    /// Read-only pooled binary outcome estimate honoring `SharedTentative` sharing.
    fn shared_bin_prob(&self, q: usize, ctx: usize, act: Option<u16>) -> f64 {
        let own = self.model.slots[q].outcome(ctx, act);
        let mut w_sum = own.n_eff.max(0.0);
        let mut val_sum = w_sum * own.mean;
        let ns = self.model.slots.len();
        for other in 0..ns {
            if other != q && self.classify_pair(q, other) == EquivState::SharedTentative {
                let ost = self.model.slots[other].outcome(ctx, act);
                let ow = ost.n_eff.max(0.0);
                w_sum += ow;
                val_sum += ow * ost.mean;
            }
        }
        if w_sum < 1.0 {
            0.5
        } else {
            (val_sum / w_sum).clamp(0.0, 1.0)
        }
    }

    fn best_direct_action(&self, q: u8, ctx: usize) -> Option<u16> {
        let na = self.model.cfg.num_actions;
        if na == 0 {
            return None;
        }
        let mut best: Option<(u16, f64)> = None;
        for a in 0..na {
            let st = self.model.slots[q as usize].outcome(ctx, Some(a as u16));
            if st.n_eff < N_ACT_MIN {
                continue;
            }
            let p = self.shared_bin_prob(q as usize, ctx, Some(a as u16));
            if best.is_none_or(|(_, bp)| p > bp + 1e-6) {
                best = Some((a as u16, p));
            }
        }
        best.filter(|(_, p)| *p >= 0.55).map(|(a, _)| a)
    }

    /// Unified action selector: Priority 1 direct `Perm::Act` action; Priority 2 read-only
    /// 2-step `ModeGraph` subgoal plan `(prep -> goal)` gated by `PlanGate`.
    fn select_action_at(
        &self,
        q: u8,
        disc: &[u8],
        gbit: Option<u8>,
    ) -> Option<(u16, Option<(u16, u16)>)> {
        let ctx = gbit.unwrap_or(0) as usize;
        if let Some(a) = self.best_direct_action(q, ctx) {
            return Some((a, None));
        }
        let na = self.model.cfg.num_actions;
        if na < 2 || self.model.graph.len() < 2 {
            return None;
        }
        let mut best_plan: Option<(u16, u16, f64)> = None;
        for prep in 0..na as u16 {
            let u = build_trans_u(disc, self.model.cfg.disc_dim, gbit, Some(prep), na);
            let nq = self.model.graph.step(q, &u);
            if nq == q {
                continue;
            }
            let Some(goal) = self.best_direct_action(nq, ctx) else {
                continue;
            };
            let gate_ok = self
                .model
                .plan_gates
                .iter()
                .find(|g| g.prep == prep && g.goal == goal)
                .is_none_or(|g| g.stats.n_eff < 6.0 || g.stats.mean >= 0.45);
            if !gate_ok {
                continue;
            }
            let score = self.shared_bin_prob(nq as usize, ctx, Some(goal));
            if best_plan.is_none_or(|(_, _, bs)| score > bs + 1e-6) {
                best_plan = Some((prep, goal, score));
            }
        }
        best_plan.map(|(p, g, _)| (p, Some((p, g))))
    }

    fn predict_at(&self, q: u8, z: &[f64], ctx: usize, query_act: Option<u16>) -> RelationPred {
        let cfg = &self.model.cfg;
        if cfg.binary_target {
            if cfg.num_actions == 0 && cfg.cont_dim > 0 && cfg.enable_geo_predicates {
                return RelationPred {
                    values: vec![self.model.geo.predict_prob(z)],
                    mode: q,
                    perm: self.model.geo.active_perm(),
                };
            }
            let p = self.shared_bin_prob(q as usize, ctx, query_act);
            let st = self.model.slots[q as usize].outcome(ctx, query_act);
            let perm = if st.n_eff >= N_COV {
                if cfg.num_actions > 0 && p >= 0.55 {
                    Perm::Act
                } else {
                    Perm::Predict
                }
            } else {
                Perm::Think
            };
            return RelationPred {
                values: vec![p],
                mode: q,
                perm,
            };
        }
        let slot = &self.model.slots[q as usize];
        let vals = slot.predict_cont(z, query_act, true);
        RelationPred {
            values: vals,
            mode: q,
            perm: slot.perm,
        }
    }

    /// Online observation step across continuous, binary, and silent (`target = None`) steps.
    pub fn observe(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        act_for_target: Option<u16>,
        target: Option<&[f64]>,
        learn: bool,
    ) -> RelationPred {
        self.advance_runtime_latches(cont, disc);
        if learn {
            self.advance_shadow_latches(cont, disc);
        }
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &self.rt.latch_vals);
        let gbit = self.model.geo.active_bit(&z);
        let cfg_na = self.model.cfg.num_actions;
        let u = build_trans_u(disc, self.model.cfg.disc_dim, gbit, prev_act, cfg_na);
        let advance_mode = prev_act.is_some() || cfg_na == 0 || self.model.cfg.disc_dim > 0;
        if advance_mode {
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &u);
            for (pq, _, _) in &mut self.rt.init_probes {
                *pq = self.model.graph.step(*pq, &u);
            }
            for sh in &mut self.model.mode_shadows {
                sh.cur_q = sh.graph.step(sh.cur_q, &u);
                sh.base_q = self.model.graph.step(sh.base_q, &u);
            }
        }
        let ctx = gbit.unwrap_or(0) as usize;
        let pred = self.predict_at(self.rt.cur_q, &z, ctx, act_for_target);
        if !learn {
            return pred;
        }
        let Some(tgt) = target else {
            return pred;
        };
        if cfg_na > 0 && prev_act.is_none() && act_for_target.is_none() {
            return pred;
        }
        self.model.tick = self.model.tick.saturating_add(1);
        self.model.query_ticks = self.model.query_ticks.saturating_add(1);
        if self.model.struct_cooldown > 0 {
            self.model.struct_cooldown -= 1;
        }

        if self.model.cfg.binary_target {
            let y = tgt.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let svals: Vec<_> = self
                .model
                .latch_shadows
                .iter()
                .map(|ls| (ls.spec, ls.val))
                .collect();
            self.learn_binary_step(&z, ctx, &svals, act_for_target, y);
        } else {
            self.learn_continuous_step(&z, act_for_target, tgt);
        }
        pred
    }

    /// Unified closed-loop control step with continuous workspace, learned geometric predicates,
    /// strict `prev_act` action receipts, and verified 2-step `active_plan` transitions.
    pub fn step_control(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        reward: f64,
        exp_pct: u32,
        learn: bool,
    ) -> u16 {
        let na = self.model.cfg.num_actions.max(1);
        if let (Some(prev), Some(a)) = (self.rt.prev_ctrl.take(), prev_act) {
            if learn {
                self.model.tick = self.model.tick.saturating_add(1);
                self.model.query_ticks = self.model.query_ticks.saturating_add(1);
                if self.model.struct_cooldown > 0 {
                    self.model.struct_cooldown -= 1;
                }
                let r = reward.clamp(0.0, 1.0);
                self.learn_binary_step(&prev.z, prev.geo_ctx, &prev.shadow_vals, Some(a), r);
                // Strictly verify executed action receipts before advancing or crediting PlanGate.
                self.rt.active_plan = match self.rt.active_plan {
                    Some((prep, goal, true))
                        if a == goal && self.rt.prev_prev_act == Some(prep) =>
                    {
                        self.update_plan_gate(prep, goal, r);
                        None
                    }
                    Some((prep, goal, false)) if a == prep => Some((prep, goal, true)),
                    _ => None,
                };
            } else {
                self.rt.active_plan = None;
            }
            self.rt.prev_prev_act = Some(a);
        } else {
            self.rt.active_plan = None;
            self.rt.prev_prev_act = None;
        }

        self.advance_runtime_latches(cont, disc);
        if learn {
            self.advance_shadow_latches(cont, disc);
        }
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &self.rt.latch_vals);
        let gbit = self.model.geo.active_bit(&z);
        let u = build_trans_u(
            disc,
            self.model.cfg.disc_dim,
            gbit,
            prev_act,
            self.model.cfg.num_actions,
        );
        let advance_mode = prev_act.is_some() || self.model.cfg.disc_dim > 0;
        if advance_mode {
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &u);
            for (pq, _, _) in &mut self.rt.init_probes {
                *pq = self.model.graph.step(*pq, &u);
            }
            for sh in &mut self.model.mode_shadows {
                sh.cur_q = sh.graph.step(sh.cur_q, &u);
                sh.base_q = self.model.graph.step(sh.base_q, &u);
            }
        }
        let geo_ctx = gbit.unwrap_or(0) as usize;
        let shadow_vals: Vec<_> = self
            .model
            .latch_shadows
            .iter()
            .map(|ls| (ls.spec, ls.val))
            .collect();
        self.rt.prev_ctrl = Some(PrevCtrl {
            q: self.rt.cur_q,
            z,
            geo_ctx,
            shadow_vals,
        });

        let explore = learn && (next_u32(&mut self.model.rng) % 100) < exp_pct;
        if !explore && let Some((act, plan_opt)) = self.select_action_at(self.rt.cur_q, disc, gbit)
        {
            if self.rt.active_plan.is_none()
                && let Some((p, g)) = plan_opt
            {
                self.rt.active_plan = Some((p, g, false));
            }
            return act;
        }
        self.rt.active_plan = None;
        if learn {
            (next_u32(&mut self.model.rng) as usize % na) as u16
        } else {
            0
        }
    }

    fn update_plan_gate(&mut self, prep: u16, goal: u16, reward: f64) {
        if let Some(g) = self
            .model
            .plan_gates
            .iter_mut()
            .find(|g| g.prep == prep && g.goal == goal)
        {
            g.stats.update(reward);
        } else {
            let mut stats = ActionOutcomeStats::default();
            stats.update(reward);
            self.model.plan_gates.push(PlanGate { prep, goal, stats });
        }
    }

    fn learn_continuous_step(&mut self, z: &[f64], act: Option<u16>, tgt: &[f64]) {
        if let Some(&y0) = tgt.first() {
            self.model.scale.update(y0);
        }
        let scale_var = self.model.scale.var();
        let min_base = 0.005 * scale_var.max(1e-24);
        let q = self.rt.cur_q as usize;
        let main_pred = self.model.slots[q].predict_cont(z, act, true);
        let main_loss = vec_mse(&main_pred, tgt);
        let scalar_surp = if self.model.cfg.scalar_surprise_zero_center {
            let zeros = vec![0.0; tgt.len()];
            vec_mse(&zeros, tgt).sqrt()
        } else {
            main_loss.sqrt()
        };

        if self.rt.probe_valid && self.rt.init_probes.len() == self.model.slots.len() {
            for (pq, sum_l, cnt) in &mut self.rt.init_probes {
                let p = self.model.slots[*pq as usize].predict_cont(z, act, true);
                *sum_l += vec_mse(&p, tgt);
                *cnt += 1;
            }
        }

        // Single-update-per-sample: track whether a shadow already updated & promoted into live slots.
        let mut promoted_this_step = false;
        if self.model.cfg.enable_latch
            && self.model.cfg.cont_dim > 0
            && self.model.cfg.disc_dim > 0
            && act.is_none()
        {
            let svals: Vec<_> = self
                .model
                .latch_shadows
                .iter()
                .map(|ls| (ls.spec, ls.val))
                .collect();
            if self.update_latch_shadows(z, q, &svals, None, tgt, main_loss, min_base) {
                promoted_this_step = true;
            }
        }

        if !promoted_this_step
            && self.model.cfg.enable_modes
            && self.model.struct_cooldown == 0
            && self.update_mode_shadows_cont(z, act, tgt, main_loss, scalar_surp, min_base)
        {
            promoted_this_step = true;
        }

        if !promoted_this_step {
            let q_now = self.rt.cur_q as usize;
            let revoked = if self.model.slots[q_now].perm != Perm::Think {
                let pre_now = self.model.slots[q_now].predict_cont(z, act, true);
                let err_now = vec_mse(&pre_now, tgt);
                self.model.slots[q_now].surprise.observe(err_now, scale_var)
            } else {
                false
            };
            if revoked {
                let in_dim = self.model.cfg.cont_dim + self.model.latches.len();
                let out_dim = self.model.cfg.out_dim;
                let na = self.model.cfg.num_actions;
                self.model.slots[q_now].reset_continuous(in_dim, out_dim, na);
                self.model.slots[q_now].surprise.reset_after_revoke();
                self.model.stats.revocations = self.model.stats.revocations.saturating_add(1);
                self.purge_stale_shadows();
                self.model.mode_shadows.clear();
                self.model.struct_cooldown = 40;
            }

            let slot = &mut self.model.slots[q_now];
            if let Some(a) = act
                && let Some(af) = slot.act_affines.get_mut(a as usize)
            {
                let mp = slot.act_means[a as usize].predict();
                let ap = af.predict(z);
                slot.affine_vs_mean
                    .record(vec_mse(&ap, tgt), vec_mse(&mp, tgt));
                slot.act_means[a as usize].update(tgt);
                af.update(z, tgt);
                if slot.perm == Perm::Think
                    && slot
                        .affine_vs_mean
                        .wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
                {
                    slot.perm = Perm::Predict;
                    self.model.stats.promoted_relations += 1;
                }
            } else {
                let mp = slot.mean_base.predict();
                let ap = slot.affine.predict(z);
                slot.affine_vs_mean
                    .record(vec_mse(&ap, tgt), vec_mse(&mp, tgt));
                slot.mean_base.update(tgt);
                slot.affine.update(z, tgt);
                if slot.perm == Perm::Think
                    && slot
                        .affine_vs_mean
                        .wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
                {
                    slot.perm = Perm::Predict;
                    self.model.stats.promoted_relations += 1;
                }
            }
        }

        // Nomination scheduling runs even on promotion ticks so fresh search never stalls.
        if self.model.cfg.enable_latch
            && self.model.cfg.cont_dim > 0
            && self.model.cfg.disc_dim > 0
            && act.is_none()
            && self.model.latches.len() < MAX_LATCHES
            && self.model.latch_shadows.len() < MAX_LATCH_SHADOWS
            && (self.model.latch_shadows.is_empty() || self.model.query_ticks.is_multiple_of(8))
        {
            self.nominate_latch_shadows();
        }
        if self.model.cfg.enable_modes
            && self.model.struct_cooldown == 0
            && self.model.query_ticks >= 16
            && self.model.mode_shadows.len() < MAX_MODE_SHADOWS
            && (self.model.mode_shadows.is_empty() || self.model.query_ticks.is_multiple_of(6))
        {
            self.nominate_mode_shadows();
        }
    }

    fn learn_binary_step(
        &mut self,
        z: &[f64],
        ctx: usize,
        shadow_vals: &[(LatchSpec, f64)],
        act: Option<u16>,
        y: f64,
    ) {
        let q = self.rt.cur_q as usize;
        let main_p = self.model.slots[q].predict_bin(ctx, act);
        let main_loss = (y - main_p) * (y - main_p);

        if self.rt.probe_valid && self.rt.init_probes.len() == self.model.slots.len() {
            for (pq, sum_l, cnt) in &mut self.rt.init_probes {
                let p = self.model.slots[*pq as usize].predict_bin(ctx, act);
                *sum_l += (y - p) * (y - p);
                *cnt += 1;
            }
        }

        // 1. Continuous latch discovery from binary reward residuals (unified for M4b!).
        let mut latch_promoted = false;
        if self.model.cfg.enable_latch && self.model.cfg.cont_dim > 0 && self.model.cfg.disc_dim > 0
        {
            latch_promoted =
                self.update_latch_shadows(z, q, shadow_vals, act, &[y], main_loss, 1e-4);
        }

        // 2. Geometric predicate discovery over unified workspace `z = [cont, latches]`.
        let mut geo_promoted = false;
        if !latch_promoted
            && self.model.cfg.cont_dim > 0
            && self.model.cfg.enable_geo_predicates
            && z.len() == self.model.cfg.cont_dim + self.model.latches.len()
        {
            let (_, gp) = self.model.geo.observe(z, act, y, &mut self.model.next_id);
            if gp {
                geo_promoted = true;
                let na = self.model.cfg.num_actions;
                for s in &mut self.model.slots {
                    s.reset_ctx_outcomes(2, na);
                }
                self.model.mode_shadows.clear();
                self.model.recent_rejected.clear();
            }
        }

        // 3. Mode shadow discovery using `(ctx, act)` outcome tables (reuses learned `geo`!).
        let mut mode_promoted = false;
        if !latch_promoted
            && !geo_promoted
            && self.model.cfg.enable_modes
            && self.model.struct_cooldown == 0
        {
            mode_promoted = self.update_mode_shadows_bin(ctx, act, y, main_loss);
        }

        // 4. Symmetry updates (prequential, before updating target state's stats).
        if let Some(a) = act
            && !mode_promoted
            && !geo_promoted
        {
            self.update_symmetries(q as u8, ctx, a, y);
        }

        // 5. Visit-gated update ONLY on actually executed `(q, ctx, a)` (single-update invariant!).
        if !mode_promoted && !geo_promoted {
            let q_now = self.rt.cur_q as usize;
            self.model.slots[q_now].outcome_mut(ctx, act).update(y);
        }

        // 6. Quotient minimization (4-state interventional equivalence + Unknown/Shared guard).
        if self.model.tick.is_multiple_of(40) {
            self.try_minimize_quotient();
        }

        // 7. Nominate latch, mode & symmetry shadows on schedule.
        if self.model.cfg.enable_latch
            && self.model.cfg.cont_dim > 0
            && self.model.cfg.disc_dim > 0
            && self.model.latches.len() < MAX_LATCHES
            && self.model.latch_shadows.len() < MAX_LATCH_SHADOWS
            && (self.model.latch_shadows.is_empty() || self.model.tick.is_multiple_of(8))
        {
            self.nominate_latch_shadows();
        }
        if self.model.cfg.enable_modes
            && self.model.struct_cooldown == 0
            && self.model.mode_shadows.len() < MAX_MODE_SHADOWS
            && (self.model.mode_shadows.is_empty() || self.model.tick.is_multiple_of(6))
        {
            self.nominate_mode_shadows();
        }
        if self.model.cfg.num_actions >= 2 && self.model.tick.is_multiple_of(40) {
            self.nominate_symmetries();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_latch_shadows(
        &mut self,
        z: &[f64],
        q: usize,
        shadow_vals: &[(LatchSpec, f64)],
        act: Option<u16>,
        tgt: &[f64],
        main_loss: f64,
        min_base: f64,
    ) -> bool {
        let mut winner: Option<usize> = None;
        let mut best_rel = 0.0;
        let ns = self.model.slots.len();
        let binary = self.model.cfg.binary_target;
        let expected_in = self.model.cfg.cont_dim + self.model.latches.len();
        if z.len() != expected_in {
            return false;
        }
        for (i, ls) in self.model.latch_shadows.iter_mut().enumerate() {
            let a_idx = act.map_or(0, usize::from).min(ls.act_slots - 1);
            let slot_idx = q * ls.act_slots + a_idx;
            if ls.cand.len() != ns * ls.act_slots || slot_idx >= ls.cand.len() {
                continue;
            }
            let sval = shadow_vals
                .iter()
                .find(|(sp, _)| *sp == ls.spec)
                .map_or(ls.val, |(_, v)| *v);
            let mut z_ext = z.to_vec();
            z_ext.push(sval);
            let cp = ls.cand[slot_idx].predict(&z_ext);
            let bp = ls.base[slot_idx].predict(z);
            let (cl, bl) = if binary {
                let y = tgt[0];
                let pc = cp[0].clamp(0.0, 1.0);
                let pb = bp[0].clamp(0.0, 1.0);
                ((y - pc) * (y - pc), (y - pb) * (y - pb))
            } else {
                (vec_mse(&cp, tgt), vec_mse(&bp, tgt))
            };
            ls.vs_base.record(cl, bl);
            ls.vs_main.record(cl, main_loss);
            ls.cand[slot_idx].update(&z_ext, tgt);
            ls.base[slot_idx].update(z, tgt);
            if ls.vs_base.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
                && ls.vs_main.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
            {
                let r = ls.vs_base.rel_reduction();
                if r > best_rel {
                    best_rel = r;
                    winner = Some(i);
                }
            }
        }
        if let Some(idx) = winner {
            let chosen = self.model.latch_shadows.remove(idx);
            self.model.next_id += 1;
            let lid = HypId(self.model.next_id);
            self.model.latches.push(LatchHyp {
                id: lid,
                version: 1,
                spec: chosen.spec,
                perm: Perm::Predict,
            });
            self.rt.latch_vals.push(chosen.val);
            let new_in = self.model.cfg.cont_dim + self.model.latches.len();
            self.model.geo.expand_dim(new_in);
            let out_dim = self.model.cfg.out_dim;
            let na = self.model.cfg.num_actions;
            if !binary {
                for (q_i, s) in self.model.slots.iter_mut().enumerate() {
                    s.reset_continuous(new_in, out_dim, na);
                    s.deps.push(Dep {
                        id: lid,
                        version: 1,
                    });
                    if let Some(af) = chosen.cand.get(q_i * chosen.act_slots) {
                        s.affine = af.clone();
                    }
                    s.perm = Perm::Predict;
                }
            }
            self.model.stats.promoted_relations += 1;
            self.model.latch_shadows.clear();
            self.model.mode_shadows.clear();
            self.model.recent_rejected.clear();
            return true;
        }
        self.model.latch_shadows.retain(|ls| {
            ls.vs_base.n < SHADOW_MAX_AGE && !ls.vs_base.clearly_loses(SHADOW_FAIL_AGE)
        });
        false
    }

    fn nominate_latch_shadows(&mut self) {
        let mut all_specs = Vec::new();
        for d in 0..self.model.cfg.disc_dim {
            for pol in 0..=1u8 {
                for c in 0..self.model.cfg.cont_dim {
                    let sp = LatchSpec {
                        disc_idx: d,
                        polarity: pol,
                        cont_idx: c,
                    };
                    let exists = self.model.latches.iter().any(|l| l.spec == sp)
                        || self.model.latch_shadows.iter().any(|l| l.spec == sp);
                    if !exists {
                        all_specs.push(sp);
                    }
                }
            }
        }
        let in_dim = self.model.cfg.cont_dim + self.model.latches.len();
        let out_dim = self.model.cfg.out_dim;
        let ns = self.model.slots.len();
        let act_slots = if self.model.cfg.binary_target {
            self.model.cfg.num_actions.max(1)
        } else {
            1
        };
        let deps = self.current_deps();
        while !all_specs.is_empty() && self.model.latch_shadows.len() < MAX_LATCH_SHADOWS {
            let pick = (next_u32(&mut self.model.rng) as usize) % all_specs.len();
            let spec = all_specs.swap_remove(pick);
            self.model.latch_shadows.push(LatchShadow {
                spec,
                deps: deps.clone(),
                cand: (0..ns * act_slots)
                    .map(|_| RlsAffine::new(in_dim + 1, out_dim, RLS_RIDGE))
                    .collect(),
                base: (0..ns * act_slots)
                    .map(|_| RlsAffine::new(in_dim, out_dim, RLS_RIDGE))
                    .collect(),
                act_slots,
                vs_base: PrequentialTest::default(),
                vs_main: PrequentialTest::default(),
                val: 0.0,
                has_val: false,
            });
        }
    }

    fn update_mode_shadows_cont(
        &mut self,
        z: &[f64],
        act: Option<u16>,
        tgt: &[f64],
        main_loss: f64,
        scalar_surp: f64,
        min_base: f64,
    ) -> bool {
        let scalar_only =
            self.model.cfg.scalar_surprise_only || self.model.cfg.scalar_surprise_zero_center;
        let scalar_tgt = [scalar_surp];
        let mut winner: Option<usize> = None;
        let mut best_rel = 0.0;

        for (i, sh) in self.model.mode_shadows.iter_mut().enumerate() {
            let cq = sh.cur_q as usize;
            let bq = sh.base_q as usize;
            if scalar_only {
                let cp = sh.slots[cq].predict_cont(&[], act, false);
                let bp = sh.base_slots[bq].predict_cont(&[], act, false);
                let cl = vec_mse(&cp, &scalar_tgt);
                let bl = vec_mse(&bp, &scalar_tgt);
                sh.vs_base.record(cl, bl);
                sh.vs_main.record(cl, bl);
                if let Some(a) = act {
                    sh.slots[cq].act_means[a as usize].update(&scalar_tgt);
                    sh.base_slots[bq].act_means[a as usize].update(&scalar_tgt);
                } else {
                    sh.slots[cq].mean_base.update(&scalar_tgt);
                    sh.base_slots[bq].mean_base.update(&scalar_tgt);
                }
            } else {
                let cp = if let Some(a) = act
                    && let Some(af) = sh.slots[cq].act_affines.get(a as usize)
                {
                    af.predict(z)
                } else {
                    sh.slots[cq].affine.predict(z)
                };
                let bp = if let Some(a) = act
                    && let Some(af) = sh.base_slots[bq].act_affines.get(a as usize)
                {
                    af.predict(z)
                } else {
                    sh.base_slots[bq].affine.predict(z)
                };
                let cl = vec_mse(&cp, tgt);
                let bl = vec_mse(&bp, tgt);
                sh.vs_base.record(cl, bl);
                sh.vs_main.record(cl, main_loss);
                if let Some(a) = act {
                    sh.slots[cq].act_means[a as usize].update(tgt);
                    sh.slots[cq].act_affines[a as usize].update(z, tgt);
                    sh.base_slots[bq].act_means[a as usize].update(tgt);
                    sh.base_slots[bq].act_affines[a as usize].update(z, tgt);
                } else {
                    sh.slots[cq].mean_base.update(tgt);
                    sh.slots[cq].affine.update(z, tgt);
                    sh.base_slots[bq].mean_base.update(tgt);
                    sh.base_slots[bq].affine.update(z, tgt);
                }
            }
            sh.age += 1;
            if sh.vs_base.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
                && sh.vs_main.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
            {
                let r = sh.vs_base.rel_reduction();
                if r > best_rel {
                    best_rel = r;
                    winner = Some(i);
                }
            }
        }
        self.finalize_mode_shadows(winner, scalar_only)
    }

    fn update_mode_shadows_bin(
        &mut self,
        ctx: usize,
        act: Option<u16>,
        y: f64,
        main_loss: f64,
    ) -> bool {
        let mut winner: Option<usize> = None;
        let mut best_rel = 0.0;
        for (i, sh) in self.model.mode_shadows.iter_mut().enumerate() {
            let cq = sh.cur_q as usize;
            let bq = sh.base_q as usize;
            let cp = sh.slots[cq].predict_bin(ctx, act);
            let bp = sh.base_slots[bq].predict_bin(ctx, act);
            let cl = (y - cp) * (y - cp);
            let bl = (y - bp) * (y - bp);
            sh.vs_base.record(cl, bl);
            sh.vs_main.record(cl, main_loss);
            sh.slots[cq].outcome_mut(ctx, act).update(y);
            sh.base_slots[bq].outcome_mut(ctx, act).update(y);
            sh.age += 1;
            if sh.vs_base.wins(MIN_PROSP_N, REL_GAIN) && sh.vs_main.wins(MIN_PROSP_N, REL_GAIN) {
                let r = sh.vs_base.rel_reduction();
                if r > best_rel {
                    best_rel = r;
                    winner = Some(i);
                }
            }
        }
        self.finalize_mode_shadows(winner, false)
    }

    fn finalize_mode_shadows(&mut self, winner: Option<usize>, scalar_topology_only: bool) -> bool {
        if let Some(idx) = winner {
            let chosen = self.model.mode_shadows.remove(idx);
            let new_ns = chosen.graph.len();
            self.model.graph = chosen.graph;
            if scalar_topology_only {
                // Preserve true `cfg.out_dim` continuous predictors rather than overwriting with 1D scalar slots!
                let in_dim = self.model.cfg.cont_dim + self.model.latches.len();
                let out_dim = self.model.cfg.out_dim;
                let na = self.model.cfg.num_actions;
                let n_ctx = if self.model.geo.active_kind().is_some() {
                    2
                } else {
                    1
                };
                let deps = self.current_deps();
                self.model.slots = (0..new_ns)
                    .map(|_| {
                        self.model.next_id += 1;
                        let mut s = ModeSlot::new(
                            HypId(self.model.next_id),
                            in_dim,
                            out_dim,
                            na,
                            n_ctx,
                            deps.clone(),
                        );
                        s.perm = Perm::Predict;
                        s
                    })
                    .collect();
            } else {
                self.model.slots = chosen.slots;
                if !self.model.cfg.binary_target {
                    for s in &mut self.model.slots {
                        s.perm = Perm::Predict;
                    }
                }
            }
            self.rt.cur_q = chosen.cur_q;
            self.model.init_q = self.model.init_q.min((new_ns - 1) as u8);
            self.model.init_loss = vec![0.0; new_ns];
            self.model.init_cal_eps = 0;
            self.model.init_locked = false;
            self.rt.probe_valid = false;
            self.model.mode_shadows.clear();
            self.model.latch_shadows.clear();
            self.model.recent_rejected.clear();
            self.model.symmetries.clear();
            self.model.stats.max_modes_seen = self.model.stats.max_modes_seen.max(new_ns);
            self.model.stats.promoted_relations += 1;
            return true;
        }
        let mut rejected = Vec::new();
        self.model.mode_shadows.retain(|sh| {
            let drop = sh.age >= SHADOW_MAX_AGE
                || sh.vs_base.clearly_loses(SHADOW_FAIL_AGE)
                || sh.vs_main.clearly_loses(SHADOW_FAIL_AGE);
            if drop {
                rejected.push(sh.graph.clone());
            }
            !drop
        });
        for g in rejected {
            if self.model.recent_rejected.len() >= 96 {
                self.model.recent_rejected.remove(0);
            }
            self.model.recent_rejected.push(g);
        }
        false
    }

    fn nominate_mode_shadows(&mut self) {
        let g_len = usize::from(self.model.geo.active_kind().is_some());
        let trans_dim = self.model.cfg.disc_dim + g_len + self.model.cfg.num_actions;
        if trans_dim == 0 {
            return;
        }
        let mut cands = self
            .model
            .graph
            .candidates(trans_dim, self.model.cfg.max_states);
        cands.retain(|(g, _)| {
            !self.model.mode_shadows.iter().any(|s| &s.graph == g)
                && !self.model.recent_rejected.contains(g)
        });
        if cands.is_empty() {
            self.model.recent_rejected.clear();
            return;
        }
        let in_dim = self.model.cfg.cont_dim + self.model.latches.len();
        let scalar_only =
            self.model.cfg.scalar_surprise_only || self.model.cfg.scalar_surprise_zero_center;
        let out_dim = if scalar_only {
            1
        } else {
            self.model.cfg.out_dim
        };
        let na = self.model.cfg.num_actions;
        let n_ctx = if self.model.geo.active_kind().is_some() {
            2
        } else {
            1
        };
        let ns_base = self.model.graph.len();
        let deps = self.current_deps();
        while !cands.is_empty() && self.model.mode_shadows.len() < MAX_MODE_SHADOWS {
            let pick = (next_u32(&mut self.model.rng) as usize) % cands.len();
            let (g, _) = cands.swap_remove(pick);
            let n_new = g.len();
            let slots: Vec<_> = (0..n_new)
                .map(|_| {
                    self.model.next_id += 1;
                    ModeSlot::new(
                        HypId(self.model.next_id),
                        in_dim,
                        out_dim,
                        na,
                        n_ctx,
                        deps.clone(),
                    )
                })
                .collect();
            let base_slots: Vec<_> = (0..ns_base)
                .map(|_| {
                    self.model.next_id += 1;
                    ModeSlot::new(
                        HypId(self.model.next_id),
                        in_dim,
                        out_dim,
                        na,
                        n_ctx,
                        deps.clone(),
                    )
                })
                .collect();
            self.model.mode_shadows.push(ModeShadow {
                graph: g,
                deps: deps.clone(),
                slots,
                base_slots,
                vs_main: PrequentialTest::default(),
                vs_base: PrequentialTest::default(),
                cur_q: self.rt.cur_q.min((n_new - 1) as u8),
                base_q: self.rt.cur_q,
                age: 0,
            });
        }
    }

    /// Four-state interventional equivalence classifier over all `(ctx, action)` cells:
    /// - Enforces BOTH unilateral AND bilateral coverage guards (`Unknown` if any cell `< N_COV`),
    ///   while still catching early sharp contradiction (`n_total >= 4`, `diff >= 0.60`).
    /// - Separates `SharedTentative` (covered & currently indistinguishable -> share readout only)
    ///   from `VerifiedEquivalent` (unbounded stationary TOST `|diff_long| + 3*se_long <= 0.20`
    ///   AND fast agreement -> safe for Moore bisimulation state destruction).
    pub fn classify_pair(&self, q_i: usize, q_j: usize) -> EquivState {
        if q_i == q_j {
            return EquivState::VerifiedEquivalent;
        }
        let n_ctx = self.model.slots[q_i]
            .ctx_outcomes
            .len()
            .min(self.model.slots[q_j].ctx_outcomes.len());
        let na = self.model.cfg.num_actions.max(1);
        let mut uncovered: Option<(u8, u16)> = None;
        let mut all_tost_ok = true;

        for c in 0..n_ctx {
            for a in 0..na {
                let si = &self.model.slots[q_i].ctx_outcomes[c][a];
                let sj = &self.model.slots[q_j].ctx_outcomes[c][a];
                let ci = si.n_eff >= N_COV;
                let cj = sj.n_eff >= N_COV;

                // Early sharp contradiction guard (e.g. 5 wins vs 5 losses before reaching N_COV).
                if si.n_total >= 4 && sj.n_total >= 4 {
                    let early_diff = (si.mean - sj.mean).abs();
                    if early_diff >= 0.60 && (!ci || !cj) {
                        return EquivState::Distinguishable {
                            action: a as u16,
                            gap: early_diff,
                        };
                    }
                }

                if !ci || !cj {
                    if uncovered.is_none() {
                        let target_q = if si.n_eff <= sj.n_eff {
                            q_i as u8
                        } else {
                            q_j as u8
                        };
                        uncovered = Some((target_q, a as u16));
                    }
                    continue;
                }

                // Fast-track & slow-track distinguishability checks.
                let diff_f = (si.mean - sj.mean).abs();
                let se_f = (si.se().powi(2) + sj.se().powi(2)).sqrt();
                if diff_f - 3.0 * se_f >= DIST_MARGIN {
                    return EquivState::Distinguishable {
                        action: a as u16,
                        gap: diff_f,
                    };
                }
                if si.n_long >= 16 && sj.n_long >= 16 {
                    let diff_l = (si.mean_long - sj.mean_long).abs();
                    let se_l = (si.se_long().powi(2) + sj.se_long().powi(2)).sqrt();
                    if diff_l - 3.0 * se_l >= DIST_MARGIN {
                        return EquivState::Distinguishable {
                            action: a as u16,
                            gap: diff_l,
                        };
                    }
                    let tost_ub = diff_l + 3.0 * se_l;
                    if tost_ub > EQ_TOST_TOL || diff_f > 0.25 {
                        all_tost_ok = false;
                    }
                } else {
                    all_tost_ok = false;
                }
            }
        }

        if let Some((probe_state, probe_action)) = uncovered {
            return EquivState::Unknown {
                probe_state,
                probe_action,
            };
        }
        if all_tost_ok {
            EquivState::VerifiedEquivalent
        } else {
            EquivState::SharedTentative
        }
    }

    pub fn distinguishing_probe(&self) -> Option<(u8, u16)> {
        let ns = self.model.graph.len();
        for i in 0..ns {
            for j in (i + 1)..ns {
                if let EquivState::Unknown {
                    probe_state,
                    probe_action,
                } = self.classify_pair(i, j)
                {
                    return Some((probe_state, probe_action));
                }
            }
        }
        None
    }

    fn try_minimize_quotient(&mut self) {
        let ns = self.model.graph.len();
        if ns < 2 {
            return;
        }
        let mut any_unknown = false;
        let mut eq_mat = vec![vec![false; ns]; ns];
        for (i, row) in eq_mat.iter_mut().enumerate() {
            row[i] = true;
            for (j, cell) in row.iter_mut().enumerate().skip(i + 1) {
                match self.classify_pair(i, j) {
                    EquivState::VerifiedEquivalent => *cell = true,
                    EquivState::Unknown { .. } => any_unknown = true,
                    EquivState::Distinguishable { .. } | EquivState::SharedTentative => {}
                }
            }
        }
        if any_unknown {
            self.model.stats.unknown_blocks = self.model.stats.unknown_blocks.saturating_add(1);
        }
        let start = if self.model.has_episodes {
            self.model.init_q
        } else {
            self.rt.cur_q
        };
        let Some((kept, cls, pruned, merged)) =
            self.model
                .graph
                .minimize_with(start, self.model.cfg.enable_bisim, |i, j| {
                    let (a, b) = if i < j { (i, j) } else { (j, i) };
                    eq_mat[a][b]
                })
        else {
            return;
        };
        self.model.graph.0 = kept
            .iter()
            .map(|&r| self.model.graph.0[r].remap(&cls))
            .collect();
        self.model.slots = kept.iter().map(|&r| self.model.slots[r].clone()).collect();
        self.model.init_loss = kept.iter().map(|&r| self.model.init_loss[r]).collect();
        self.model.init_cal_eps = 0;
        self.model.init_locked = false;
        let new_k = self.model.graph.len();
        self.model.init_q = cls
            .get(self.model.init_q as usize)
            .copied()
            .unwrap_or(0)
            .min((new_k - 1) as u8);
        self.rt.cur_q = cls
            .get(self.rt.cur_q as usize)
            .copied()
            .unwrap_or(self.model.init_q)
            .min((new_k - 1) as u8);
        self.rt.probe_valid = false;
        self.model.mode_shadows.clear();
        self.model.recent_rejected.clear();
        self.model.symmetries.clear();
        self.model.stats.pruned_unreachable += pruned as u64;
        self.model.stats.bisim_merged += merged as u64;
    }

    fn nominate_symmetries(&mut self) {
        let ns = self.model.graph.len();
        let na = self.model.cfg.num_actions;
        if ns < 2 || !(2..=4).contains(&na) {
            return;
        }
        let perms = permutations_non_id(na);
        for i in 0..ns {
            for j in (i + 1)..ns {
                if !matches!(self.classify_pair(i, j), EquivState::Distinguishable { .. }) {
                    continue;
                }
                let n_ctx = self.model.slots[i]
                    .ctx_outcomes
                    .len()
                    .min(self.model.slots[j].ctx_outcomes.len());
                let full_cov = (0..n_ctx).all(|c| {
                    (0..na).all(|a| {
                        self.model.slots[i].ctx_outcomes[c][a].n_eff >= N_COV
                            && self.model.slots[j].ctx_outcomes[c][a].n_eff >= N_COV
                    })
                });
                if !full_cov {
                    continue;
                }
                for p in &perms {
                    let exists = self
                        .model
                        .symmetries
                        .iter()
                        .any(|s| s.state_a == i as u8 && s.state_b == j as u8 && s.perm == *p);
                    if exists {
                        continue;
                    }
                    let aligned = (0..n_ctx).all(|c| {
                        (0..na).all(|a| {
                            let vi = self.model.slots[i].ctx_outcomes[c][p[a] as usize].mean;
                            let vj = self.model.slots[j].ctx_outcomes[c][a].mean;
                            (vi - vj).abs() < SYM_TOL
                        })
                    });
                    if aligned {
                        self.model.next_id += 1;
                        self.model.symmetries.push(SymmetryHyp {
                            id: HypId(self.model.next_id),
                            state_a: i as u8,
                            state_b: j as u8,
                            perm: p.clone(),
                            base_n: 0,
                            base_sum: 0.0,
                            vs_marginal: PrequentialTest::default(),
                            vs_identity: PrequentialTest::default(),
                            perm_tier: Perm::Think,
                        });
                    }
                }
            }
        }
    }

    fn update_symmetries(&mut self, q: u8, ctx: usize, act: u16, y: f64) {
        let a_idx = act as usize;
        for sym in &mut self.model.symmetries {
            if sym.state_b != q {
                continue;
            }
            let Some(&mapped) = sym.perm.get(a_idx) else {
                continue;
            };
            let sa = &self.model.slots[sym.state_a as usize];
            let p_sym = sa.predict_bin(ctx, Some(mapped));
            let p_id = sa.predict_bin(ctx, Some(act));
            let p_marg = (sym.base_sum + 1.0) / (sym.base_n as f64 + 2.0);
            let cl = (y - p_sym) * (y - p_sym);
            let ml = (y - p_marg) * (y - p_marg);
            let il = (y - p_id) * (y - p_id);
            sym.vs_marginal.record(cl, ml);
            sym.vs_identity.record(cl, il);
            sym.base_n += 1;
            sym.base_sum += y;
            if sym.perm_tier == Perm::Think
                && sym.vs_marginal.wins(MIN_PROSP_N, REL_GAIN)
                && sym.vs_identity.wins(MIN_PROSP_N, REL_GAIN)
            {
                sym.perm_tier = Perm::Predict;
            } else if sym.perm_tier != Perm::Think
                && cl > 0.35
                && sym.vs_identity.rel_reduction() < 0.2
            {
                sym.perm_tier = Perm::Think;
            }
        }
    }

    fn current_deps(&self) -> Vec<Dep> {
        let mut deps: Vec<Dep> = self
            .model
            .latches
            .iter()
            .map(|l| Dep {
                id: l.id,
                version: l.version,
            })
            .collect();
        for s in &self.model.slots {
            deps.push(Dep {
                id: s.id,
                version: s.version,
            });
        }
        deps
    }

    fn purge_stale_shadows(&mut self) {
        let cur = self.current_deps();
        let valid = |deps: &[Dep]| deps.iter().all(|d| cur.contains(d));
        self.model.latch_shadows.retain(|s| valid(&s.deps));
        self.model.mode_shadows.retain(|s| valid(&s.deps));
    }
}
