//! Stage 8.0: Unified revocable relational hypotheses (`RelationAgent`) with
//! version-immutable multi-concept coexistence (`ConceptLibrary`), per-(mode, concept)
//! use-site authorization (`ConceptBinding`), semantically stable typed transition keys
//! (`TransKey`), structural-change consistency, and passive multi-horizon telemetry.

pub mod affine;
pub mod concept;
pub mod evidence;
pub mod metric;
pub mod mode_graph;
pub mod screen;
pub mod telemetry;
pub mod use_site;

use affine::{LatchSpec, RlsAffine, vec_mse};
use concept::{ConceptInfo, ConceptLibrary, ConceptStepOutcome};
use evidence::{
    ActionOutcomeStats, Dep, EquivState, HypId, MIN_PROSP_N, Perm, PrequentialTest, REL_GAIN,
    ScalarScale, SymmetryHyp, Z_CRIT,
};
use metric::{GeoPredKind, GeoPredicate};
use mode_graph::{ModeGraph, ModeRule, TransInput, TransKey};
use screen::{ModeScreener, OnlineZNorm};
use serde::{Deserialize, Serialize};
use telemetry::{LearningActionKind, LearningTelemetry};
pub use telemetry::{RelationConfig, RelationPred, RelationStats};
use use_site::{
    BinShadowSlot, ModeSlot, N_COV, RLS_RIDGE, classify_pair_slots, nominate_symmetries_for,
    update_symmetries_for,
};

use crate::expr::next_u32;

const MAX_LATCHES: usize = 4;
const MAX_LATCH_SHADOWS: usize = 18;
const MAX_MODE_SHADOWS: usize = 16;
const SHADOW_MAX_AGE: u32 = 360;
const SHADOW_FAIL_AGE: u32 = 48;
const BIN_MODE_WARMUP: u32 = 24;
const BIN_MODE_FAIL_AGE: u32 = 96;
const N_ACT_MIN: f64 = 4.0;
const INIT_LOSS_GAMMA: f64 = 0.94;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LatchHyp {
    id: HypId,
    version: u32,
    spec: LatchSpec,
    perm: Perm,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LatchShadow {
    spec: LatchSpec,
    deps: Vec<Dep>,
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
    bin_slots: Vec<BinShadowSlot>,
    bin_base_slots: Vec<BinShadowSlot>,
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
    concept_bits: Vec<(HypId, u8)>,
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
    concepts: ConceptLibrary,
    znorm: OnlineZNorm,
    screener: ModeScreener,
    scale: ScalarScale,
    latch_shadows: Vec<LatchShadow>,
    mode_shadows: Vec<ModeShadow>,
    recent_rejected: Vec<ModeGraph>,
    symmetries: Vec<SymmetryHyp>,
    plan_gates: Vec<PlanGate>,
    struct_cooldown: u32,
    stats: RelationStats,
    telemetry: LearningTelemetry,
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

/// Unified Stage 8.0 relational hypothesis agent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RelationAgent {
    model: RelationModel,
    rt: RelationRuntime,
}

fn build_cont_z(cont: &[f64], cont_dim: usize, latch_vals: &[f64]) -> Vec<f64> {
    let mut z = Vec::with_capacity(cont_dim + latch_vals.len());
    for i in 0..cont_dim {
        z.push(cont.get(i).copied().unwrap_or(0.0));
    }
    z.extend_from_slice(latch_vals);
    z
}

impl RelationAgent {
    pub fn new(cfg: RelationConfig) -> Self {
        let mut next_id = 1u32;
        let slot0 = ModeSlot::new(
            HypId(next_id),
            cfg.cont_dim,
            cfg.out_dim,
            cfg.num_actions,
            &[],
            Vec::new(),
        );
        next_id += 1;
        let concepts =
            ConceptLibrary::new(cfg.cont_dim, cfg.num_actions, cfg.isotropic_metric_only);
        let znorm = OnlineZNorm::new(cfg.cont_dim);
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
            concepts,
            znorm,
            screener: ModeScreener::default(),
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
            telemetry: LearningTelemetry::default(),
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
        let q = (self.rt.cur_q as usize).min(self.model.slots.len() - 1);
        let cid = self.model.slots[q]
            .active_concept()
            .or_else(|| self.model.slots.iter().find_map(ModeSlot::active_concept));
        cid.and_then(|id| self.model.concepts.get(id).map(|p| p.kind))
    }

    pub fn active_geo_update_count(&self) -> u64 {
        let q = (self.rt.cur_q as usize).min(self.model.slots.len() - 1);
        let cid = self.model.slots[q]
            .active_concept()
            .or_else(|| self.model.slots.iter().find_map(ModeSlot::active_concept));
        cid.and_then(|id| self.model.concepts.get(id).map(|p| p.update_count))
            .unwrap_or(0)
    }

    pub fn concept_infos(&self) -> Vec<ConceptInfo> {
        self.model.concepts.infos()
    }

    pub fn active_concept_of_mode(&self, q: usize) -> Option<HypId> {
        self.model.slots.get(q).and_then(ModeSlot::active_concept)
    }

    pub fn binding_perm(&self, q: usize, cid: HypId) -> Option<Perm> {
        self.model.slots.get(q).and_then(|s| s.binding_perm(cid))
    }

    pub fn mode_rules(&self) -> &[ModeRule] {
        self.model.graph.rules()
    }

    pub fn mode_graph(&self) -> &ModeGraph {
        &self.model.graph
    }

    /// Fork a local shadow copy of this agent with a candidate `ModeGraph` installed
    /// (for paired learning-value probing `V_learning(H, k)` without mutating `self`).
    pub fn fork_with_mode_graph(&self, graph: ModeGraph) -> Self {
        let mut copy = self.clone();
        let ns = graph.len().max(1);
        let in_dim = copy.model.cfg.cont_dim + copy.model.latches.len();
        let out_dim = copy.model.cfg.out_dim;
        let na = copy.model.cfg.num_actions;
        let cids = copy.model.concepts.ids();
        let deps = copy.current_deps();
        copy.model.graph = graph;
        copy.model.slots = (0..ns)
            .map(|_| {
                copy.model.next_id += 1;
                ModeSlot::new(
                    HypId(copy.model.next_id),
                    in_dim,
                    out_dim,
                    na,
                    &cids,
                    deps.clone(),
                )
            })
            .collect();
        copy.model.init_q = 0;
        copy.model.init_loss = vec![0.0; ns];
        copy.model.init_cal_eps = 0;
        copy.model.init_locked = false;
        copy.model.mode_shadows.clear();
        copy.model.latch_shadows.clear();
        copy.model.recent_rejected.clear();
        copy.model.symmetries.clear();
        copy.model.screener.clear();
        copy.model.concepts.resize_modes(ns);
        copy.rt.cur_q = 0;
        copy.rt.init_probes.clear();
        copy.rt.probe_valid = false;
        copy.rt.prev_ctrl = None;
        copy.rt.active_plan = None;
        copy
    }

    pub fn latch_shadow_count(&self) -> usize {
        self.model.latch_shadows.len()
    }

    pub fn init_probe_count(&self) -> usize {
        self.rt.init_probes.len()
    }

    pub fn telemetry(&self) -> &LearningTelemetry {
        &self.model.telemetry
    }

    pub fn export_concepts(&self) -> Vec<GeoPredicate> {
        self.model.concepts.export_predicates()
    }

    /// Import external concepts strictly as frozen `Perm::Think` entries (zero pre-bound action
    /// authority; each concept must earn `Perm::Act` prospectively via `reverify`).
    pub fn import_concepts(&mut self, preds: &[GeoPredicate]) -> Vec<HypId> {
        let added =
            self.model
                .concepts
                .import_predicates(preds, self.model.tick, &mut self.model.next_id);
        let na = self.model.cfg.num_actions;
        for &cid in &added {
            for s in &mut self.model.slots {
                s.ensure_binding(cid, na);
            }
        }
        added
    }

    pub fn mode_affine_updates(&self, q: usize) -> u64 {
        self.model.slots.get(q).map_or(0, ModeSlot::affine_updates)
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
        s.concepts_stored = self.model.concepts.len();
        s.promoted_predicates = self.model.concepts.promoted_count;
        s.concept_evolutions = self.model.telemetry.concept_evolutions;
        s.library_reactivations = self.model.telemetry.library_reactivations;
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
        let any_validated = if self.model.cfg.binary_target {
            self.model
                .slots
                .iter()
                .any(ModeSlot::has_validated_bin_predictor)
        } else {
            self.model.slots.iter().any(|s| s.perm() != Perm::Think)
        };
        if any_validated
            && !self.model.init_locked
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
                if self.model.init_cal_eps >= 8 {
                    self.model.init_q = order[0] as u8;
                }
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
        self.model.screener.reset_cursors(self.model.init_q);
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

    fn trans_input<'a>(
        &self,
        disc: &'a [u8],
        prev_act: Option<u16>,
        concept_bits: &'a [(HypId, u8)],
    ) -> TransInput<'a> {
        TransInput {
            disc,
            disc_dim: self.model.cfg.disc_dim,
            prev_act,
            num_actions: self.model.cfg.num_actions,
            concept_bits,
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
        let cbits = self.model.concepts.eval_bits(&z);
        let tin = self.trans_input(disc, prev_act, &cbits);
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        let nq = if advance_mode {
            self.model.graph.step(self.rt.cur_q, &tin)
        } else {
            self.rt.cur_q
        };
        self.predict_at(nq, &z, &cbits, query_act)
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
        let cbits = self.model.concepts.eval_bits(&z);
        let tin = self.trans_input(disc, prev_act, &cbits);
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        if advance_mode {
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &tin);
        }
        self.predict_at(self.rt.cur_q, &z, &cbits, query_act)
    }

    /// Strictly read-only greedy/planned action query (`== clone().select_action_frozen(...)`).
    pub fn query_action(&self, cont: &[f64], disc: &[u8], prev_act: Option<u16>) -> Option<u16> {
        let lvals = self.next_latches_ro(cont, disc);
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &lvals);
        let cbits = self.model.concepts.eval_bits(&z);
        let tin = self.trans_input(disc, prev_act, &cbits);
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        let nq = if advance_mode {
            self.model.graph.step(self.rt.cur_q, &tin)
        } else {
            self.rt.cur_q
        };
        self.select_action_at(nq, disc, &cbits).map(|(a, _)| a)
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
        let cbits = self.model.concepts.eval_bits(&z);
        let tin = self.trans_input(disc, prev_act, &cbits);
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        if advance_mode {
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &tin);
        }
        self.select_action_at(self.rt.cur_q, disc, &cbits)
            .map(|(a, _)| a)
    }

    /// Read-only pooled binary outcome estimate for action selection (uses validated discrete
    /// `ConceptBinding` or `base_outcomes` with `SharedTentative` pooling; continuous linear
    /// readouts stay strictly at `Perm::Predict` and never bypass concept-gated `Perm::Act`).
    fn shared_bin_prob(&self, q: usize, cbits: &[(HypId, u8)], act: Option<u16>) -> f64 {
        let own = self.model.slots[q].active_outcome(cbits, act);
        let mut w_sum = own.n_eff.max(0.0);
        let mut val_sum = w_sum * own.mean;
        let ns = self.model.slots.len();
        for other in 0..ns {
            if other != q && self.classify_pair(q, other) == EquivState::SharedTentative {
                let ost = self.model.slots[other].active_outcome(cbits, act);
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

    fn best_direct_action(&self, q: u8, cbits: &[(HypId, u8)]) -> Option<u16> {
        let na = self.model.cfg.num_actions;
        if na == 0 {
            return None;
        }
        let slot = &self.model.slots[q as usize];
        let mut best: Option<(u16, f64)> = None;
        for a in 0..na {
            let st = slot.active_outcome(cbits, Some(a as u16));
            if st.n_eff < N_ACT_MIN {
                continue;
            }
            let p = self.shared_bin_prob(q as usize, cbits, Some(a as u16));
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
        cbits: &[(HypId, u8)],
    ) -> Option<(u16, Option<(u16, u16)>)> {
        if let Some(a) = self.best_direct_action(q, cbits) {
            return Some((a, None));
        }
        let na = self.model.cfg.num_actions;
        if na < 2 || self.model.graph.len() < 2 {
            return None;
        }
        let mut best_plan: Option<(u16, u16, f64)> = None;
        for prep in 0..na as u16 {
            let tin = self.trans_input(disc, Some(prep), cbits);
            let nq = self.model.graph.step(q, &tin);
            if nq == q {
                continue;
            }
            let Some(goal) = self.best_direct_action(nq, cbits) else {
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
            let score = self.shared_bin_prob(nq as usize, cbits, Some(goal));
            if best_plan.is_none_or(|(_, _, bs)| score > bs + 1e-6) {
                best_plan = Some((prep, goal, score));
            }
        }
        best_plan.map(|(p, g, _)| (p, Some((p, g))))
    }

    fn predict_at(
        &self,
        q: u8,
        z: &[f64],
        cbits: &[(HypId, u8)],
        query_act: Option<u16>,
    ) -> RelationPred {
        let cfg = &self.model.cfg;
        if cfg.binary_target {
            if cfg.num_actions == 0 && cfg.cont_dim > 0 && cfg.enable_geo_predicates {
                let cid = self.model.slots[q as usize].active_concept();
                let perm = if cid.is_some() {
                    Perm::Predict
                } else {
                    Perm::Think
                };
                return RelationPred {
                    values: vec![self.model.concepts.predict_prob_of(cid, z)],
                    mode: q,
                    perm,
                };
            }
            let slot = &self.model.slots[q as usize];
            if slot.active_concept().is_none() && slot.has_bin_cont_authority() {
                return RelationPred {
                    values: vec![slot.predict_bin_with_z(z, cbits, query_act)],
                    mode: q,
                    perm: Perm::Predict,
                };
            }
            let p = self.shared_bin_prob(q as usize, cbits, query_act);
            let st = slot.active_outcome(cbits, query_act);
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
        RelationPred {
            values: slot.predict_cont(z, query_act, true),
            mode: q,
            perm: slot.perm(),
        }
    }

    /// Observe one real step (prediction, classification, or action-conditioned transition).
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
        let cbits = self.model.concepts.eval_bits(&z);
        let cfg_na = self.model.cfg.num_actions;
        let advance_mode = prev_act.is_some() || cfg_na == 0 || self.model.cfg.disc_dim > 0;
        if advance_mode {
            if learn && self.model.cfg.binary_target && self.model.cfg.enable_modes {
                self.ensure_screener_ready();
            }
            let tin = self.trans_input(disc, prev_act, &cbits);
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &tin);
            if self.rt.probe_valid && self.rt.init_probes.len() == self.model.graph.len() {
                for (pq, _, _) in &mut self.rt.init_probes {
                    *pq = self.model.graph.step(*pq, &tin);
                }
            }
            if learn {
                for sh in &mut self.model.mode_shadows {
                    sh.cur_q = sh.graph.step(sh.cur_q, &tin);
                    sh.base_q = self.model.graph.step(sh.base_q, &tin);
                }
                self.model.screener.step_all(&tin);
            }
        }
        let pred = self.predict_at(self.rt.cur_q, &z, &cbits, act_for_target);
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
            self.learn_binary_step(&z, &cbits, &svals, act_for_target, y);
        } else {
            self.learn_continuous_step(&z, act_for_target, tgt);
        }
        pred
    }

    /// Unified closed-loop control step with version-immutable concept library,
    /// per-use-site bindings, strict `prev_act` action receipts, and verified 2-step `PlanGate`s.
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
                self.learn_binary_step(&prev.z, &prev.concept_bits, &prev.shadow_vals, Some(a), r);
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
        let cbits = self.model.concepts.eval_bits(&z);
        let advance_mode = prev_act.is_some() || self.model.cfg.disc_dim > 0;
        if advance_mode {
            if learn && self.model.cfg.enable_modes {
                self.ensure_screener_ready();
            }
            let tin = self.trans_input(disc, prev_act, &cbits);
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &tin);
            if self.rt.probe_valid && self.rt.init_probes.len() == self.model.graph.len() {
                for (pq, _, _) in &mut self.rt.init_probes {
                    *pq = self.model.graph.step(*pq, &tin);
                }
            }
            if learn {
                for sh in &mut self.model.mode_shadows {
                    sh.cur_q = sh.graph.step(sh.cur_q, &tin);
                    sh.base_q = self.model.graph.step(sh.base_q, &tin);
                }
                self.model.screener.step_all(&tin);
            }
        }
        let shadow_vals: Vec<_> = self
            .model
            .latch_shadows
            .iter()
            .map(|ls| (ls.spec, ls.val))
            .collect();
        self.rt.prev_ctrl = Some(PrevCtrl {
            q: self.rt.cur_q,
            z: z.clone(),
            concept_bits: cbits.clone(),
            shadow_vals,
        });

        let explore = learn && (next_u32(&mut self.model.rng) % 100) < exp_pct;
        if !explore
            && let Some((act, plan_opt)) = self.select_action_at(self.rt.cur_q, disc, &cbits)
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
        self.model.telemetry.observe_step_loss(main_loss);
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
            let in_dim = self.model.cfg.cont_dim + self.model.latches.len();
            let out_dim = self.model.cfg.out_dim;
            let na = self.model.cfg.num_actions;
            let (revoked, promoted) = self.model.slots[q_now]
                .observe_continuous_live(z, act, tgt, scale_var, min_base, in_dim, out_dim, na);
            if revoked {
                self.model.stats.revocations = self.model.stats.revocations.saturating_add(1);
                self.model.telemetry.local_revocations += 1;
                self.model.telemetry.record_event(
                    self.model.tick,
                    LearningActionKind::LocalRevoke,
                    0,
                    main_loss,
                );
                self.purge_stale_shadows();
                self.model.mode_shadows.clear();
                self.model.struct_cooldown = 40;
            }
            if promoted {
                self.model.stats.promoted_relations += 1;
            }
        }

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
        cbits: &[(HypId, u8)],
        shadow_vals: &[(LatchSpec, f64)],
        act: Option<u16>,
        y: f64,
    ) {
        let q = self.rt.cur_q as usize;
        let pure_cls = self.model.cfg.num_actions == 0
            && self.model.cfg.cont_dim > 0
            && self.model.cfg.enable_geo_predicates;
        let main_p = if pure_cls {
            self.model
                .concepts
                .predict_prob_of(self.model.slots[q].active_concept(), z)
        } else {
            self.model.slots[q].predict_bin_with_z(z, cbits, act)
        };
        let base_p = self.model.slots[q].predict_base_bin(act);
        let main_loss = (y - main_p) * (y - main_p);
        let base_loss = (y - base_p) * (y - base_p);
        self.model.telemetry.observe_step_loss(main_loss);
        let z_std = self.model.znorm.normalize(z);
        if self.model.cfg.enable_modes
            && !z_std.is_empty()
            && self.model.graph.len() < self.model.cfg.max_states
        {
            self.model.screener.observe(&z_std, act, y - main_p);
        }

        if self.rt.probe_valid && self.rt.init_probes.len() == self.model.slots.len() {
            for (pq, sum_l, cnt) in &mut self.rt.init_probes {
                let p = self.model.slots[*pq as usize].predict_bin_with_z(z, cbits, act);
                *sum_l += (y - p) * (y - p);
                *cnt += 1;
            }
        }

        let mut latch_promoted = false;
        if self.model.cfg.enable_latch && self.model.cfg.cont_dim > 0 && self.model.cfg.disc_dim > 0
        {
            latch_promoted =
                self.update_latch_shadows(z, q, shadow_vals, act, &[y], main_loss, 1e-4);
        }

        let concept_active_loss = if self.model.slots[q].active_concept().is_some() {
            main_loss
        } else {
            base_loss
        };
        let mut binding_activated = false;
        if !latch_promoted
            && !pure_cls
            && !self.model.concepts.is_empty()
            && (self.model.slots[q].active_concept().is_none()
                || self.model.slots[q].active_brier() > 0.08)
        {
            let n_concepts = self.model.concepts.len().max(1);
            let z_crit = Z_CRIT + 0.35 * (n_concepts as f64).ln().max(0.0);
            let perm = if self.model.cfg.num_actions > 0 {
                Perm::Act
            } else {
                Perm::Predict
            };
            let (win_opt, evals) = self.model.slots[q].step_dormant_reverify(
                cbits,
                act,
                y,
                base_loss,
                concept_active_loss,
                z_crit,
                perm,
            );
            self.model.telemetry.reverify_evals += evals;
            if let Some(win_cid) = win_opt {
                self.model.concepts.touch(win_cid, self.model.tick);
                self.model.concepts.clear_mode_rings(q);
                self.model.telemetry.library_reactivations += 1;
                self.model.telemetry.record_event(
                    self.model.tick,
                    LearningActionKind::LibraryReactivate,
                    evals,
                    main_loss,
                );
                binding_activated = true;
            }
        }

        let mut concept_promoted = false;
        if !latch_promoted
            && !binding_activated
            && self.model.cfg.cont_dim > 0
            && self.model.cfg.enable_geo_predicates
            && z.len() == self.model.cfg.cont_dim + self.model.latches.len()
        {
            let active_cid = self.model.slots[q].active_concept();
            let active_brier = if pure_cls {
                active_cid
                    .and_then(|id| self.model.concepts.get(id).map(|p| p.brier_ema))
                    .unwrap_or(0.25)
            } else {
                self.model.slots[q].active_brier()
            };
            let protected = self.protected_concepts();
            let (outcome, evals, props) = self.model.concepts.observe_for_mode(
                q,
                active_cid,
                main_loss,
                active_brier,
                z,
                act,
                y,
                self.model.cfg.allow_concept_freeze,
                &protected,
                &mut self.model.next_id,
            );
            self.model.telemetry.shadow_evals_geo += evals;
            self.model.telemetry.concept_proposals += props;
            match outcome {
                ConceptStepOutcome::Promoted {
                    id: new_cid,
                    parent,
                    evicted,
                } => {
                    concept_promoted = true;
                    if let Some(ev) = evicted {
                        for s in &mut self.model.slots {
                            s.remove_binding(ev);
                        }
                    }
                    self.on_concept_promoted(q, new_cid, parent, main_loss, evals);
                }
                ConceptStepOutcome::BindExisting(eid) => {
                    concept_promoted = true;
                    let na = self.model.cfg.num_actions;
                    let perm = if na > 0 { Perm::Act } else { Perm::Predict };
                    self.model.slots[q].bind_concept(eid, na, perm);
                }
                ConceptStepOutcome::None => {}
            }
        }

        let mut mode_promoted = false;
        if !latch_promoted
            && !binding_activated
            && !concept_promoted
            && self.model.cfg.enable_modes
            && self.model.struct_cooldown == 0
        {
            mode_promoted = self.update_mode_shadows_bin(z, &z_std, cbits, act, y, main_loss);
        }

        if let Some(a) = act
            && !mode_promoted
            && !concept_promoted
            && !binding_activated
        {
            update_symmetries_for(
                &self.model.slots,
                &mut self.model.symmetries,
                q as u8,
                cbits,
                a,
                y,
                SHADOW_MAX_AGE,
            );
        }

        if !latch_promoted && !binding_activated && !concept_promoted && !mode_promoted {
            let q_now = self.rt.cur_q as usize;
            let na = self.model.cfg.num_actions;
            self.model.slots[q_now].update_base_bin(act, y);
            if !pure_cls && self.model.slots[q_now].observe_active_concept(cbits, act, y) {
                self.model.concepts.clear_mode_rings(q_now);
                self.model.stats.revocations = self.model.stats.revocations.saturating_add(1);
                self.model.telemetry.local_revocations += 1;
                self.model.telemetry.record_event(
                    self.model.tick,
                    LearningActionKind::LocalRevoke,
                    0,
                    main_loss,
                );
            }
            if !pure_cls && !z.is_empty() {
                self.model.slots[q_now].observe_bin_continuous(z, &z_std, act, y, base_loss, na);
            }
        }
        if !z.is_empty() {
            self.model.znorm.update(z);
        }

        if self.model.tick.is_multiple_of(40) {
            self.try_minimize_quotient();
        }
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
        if self.model.tick.is_multiple_of(60) {
            nominate_symmetries_for(
                &self.model.slots,
                self.model.cfg.num_actions,
                if self.model.cfg.binary_target {
                    self.model.cfg.cont_dim
                } else {
                    0
                },
                &mut self.model.symmetries,
                &mut self.model.next_id,
            );
        }
    }

    fn ensure_screener_ready(&mut self) {
        let in_dim = self.model.cfg.cont_dim + self.model.latches.len();
        if in_dim == 0 || self.model.graph.len() >= self.model.cfg.max_states {
            return;
        }
        let keys = self.transition_keys();
        if self
            .model
            .screener
            .needs_rebuild(self.model.graph.len(), in_dim, keys.len())
        {
            self.model.screener.rebuild(
                &self.model.graph,
                &keys,
                self.model.cfg.max_states,
                in_dim,
                self.model.cfg.num_actions,
                self.rt.cur_q,
            );
        }
    }

    fn protected_concepts(&self) -> Vec<HypId> {
        let mut out = Vec::new();
        for s in &self.model.slots {
            if let Some(cid) = s.active_concept()
                && !out.contains(&cid)
            {
                out.push(cid);
            }
        }
        for r in self.model.graph.rules() {
            if r.next0 != r.next1
                && let TransKey::Concept(cid) = r.key
                && !out.contains(&cid)
            {
                out.push(cid);
            }
        }
        out
    }

    fn on_concept_promoted(
        &mut self,
        q: usize,
        new_cid: HypId,
        parent: Option<HypId>,
        loss_before: f64,
        evals: u64,
    ) {
        let na = self.model.cfg.num_actions;
        let perm = if na > 0 { Perm::Act } else { Perm::Predict };
        for s in &mut self.model.slots {
            s.ensure_binding(new_cid, na);
        }
        self.model.slots[q].bind_concept(new_cid, na, perm);
        let is_evolve = parent.is_some();
        self.model.telemetry.concept_promotions += 1;
        if is_evolve {
            self.model.telemetry.concept_evolutions += 1;
        }
        self.model.telemetry.record_event(
            self.model.tick,
            if is_evolve {
                LearningActionKind::ConceptEvolve
            } else {
                LearningActionKind::ConceptPromote
            },
            evals,
            loss_before,
        );
        self.model.mode_shadows.clear();
        self.model.recent_rejected.clear();
        self.model.screener.clear();
    }

    fn current_deps(&self) -> Vec<Dep> {
        let mut d: Vec<Dep> = self
            .model
            .latches
            .iter()
            .map(|l| Dep {
                id: l.id,
                version: l.version,
            })
            .collect();
        for s in &self.model.slots {
            d.push(s.dep());
        }
        d
    }

    fn purge_stale_shadows(&mut self) {
        let live = self.current_deps();
        let ns = self.model.slots.len();
        self.model.latch_shadows.retain(|ls| {
            ls.cand.len() == ns * ls.act_slots && ls.deps.iter().all(|dep| live.contains(dep))
        });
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
        let mut evals = 0u64;
        for (i, ls) in self.model.latch_shadows.iter_mut().enumerate() {
            let a_idx = act.map_or(0, usize::from).min(ls.act_slots - 1);
            let slot_idx = q * ls.act_slots + a_idx;
            if ls.cand.len() != ns * ls.act_slots || slot_idx >= ls.cand.len() {
                continue;
            }
            evals += 1;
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
        self.model.telemetry.shadow_evals_latch += evals;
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
            self.model.concepts.expand_dim(new_in);
            self.model.znorm.resize(new_in);
            let out_dim = self.model.cfg.out_dim;
            let na = self.model.cfg.num_actions;
            let ldeps: Vec<Dep> = self
                .model
                .latches
                .iter()
                .map(|l| Dep {
                    id: l.id,
                    version: l.version,
                })
                .collect();
            if !binary {
                for (q_i, s) in self.model.slots.iter_mut().enumerate() {
                    s.install_affine_after_latch(
                        new_in,
                        out_dim,
                        na,
                        ldeps.clone(),
                        chosen.cand.get(q_i * chosen.act_slots),
                    );
                }
            } else {
                for (q_i, s) in self.model.slots.iter_mut().enumerate() {
                    s.install_bin_affine_after_latch(
                        new_in,
                        na,
                        ldeps.clone(),
                        &chosen.cand,
                        q_i,
                        chosen.act_slots,
                    );
                }
            }
            self.model.stats.promoted_relations += 1;
            self.model.telemetry.record_event(
                self.model.tick,
                LearningActionKind::LatchPromote,
                evals,
                main_loss,
            );
            self.model.latch_shadows.clear();
            self.model.mode_shadows.clear();
            self.model.recent_rejected.clear();
            self.model.screener.clear();
            return true;
        }
        self.model.latch_shadows.retain(|ls| {
            let cells = ns * ls.act_slots;
            let fail_n = ((SHADOW_FAIL_AGE as usize * cells) / 2)
                .clamp(SHADOW_FAIL_AGE as usize, 160) as u32;
            ls.cand.len() == cells
                && ls.vs_base.n < SHADOW_MAX_AGE
                && !ls.vs_base.clearly_loses(fail_n)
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
        let mut evals = 0u64;

        for (i, sh) in self.model.mode_shadows.iter_mut().enumerate() {
            evals += 1;
            let cq = sh.cur_q as usize;
            let bq = sh.base_q as usize;
            if scalar_only {
                let cp = sh.slots[cq].predict_cont(&[], act, false);
                let bp = sh.base_slots[bq].predict_cont(&[], act, false);
                let cl = vec_mse(&cp, &scalar_tgt);
                let bl = vec_mse(&bp, &scalar_tgt);
                sh.vs_base.record(cl, bl);
                sh.vs_main.record(cl, bl);
                sh.slots[cq].update_shadow_mean(act, &scalar_tgt);
                sh.base_slots[bq].update_shadow_mean(act, &scalar_tgt);
            } else {
                let cp = sh.slots[cq].predict_shadow_cont(z, act);
                let bp = sh.base_slots[bq].predict_shadow_cont(z, act);
                let cl = vec_mse(&cp, tgt);
                let bl = vec_mse(&bp, tgt);
                sh.vs_base.record(cl, bl);
                sh.vs_main.record(cl, main_loss);
                sh.slots[cq].update_shadow_cont(z, act, tgt);
                sh.base_slots[bq].update_shadow_cont(z, act, tgt);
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
        self.model.telemetry.shadow_evals_mode += evals;
        self.finalize_mode_shadows(winner, scalar_only, main_loss, evals)
    }

    fn update_mode_shadows_bin(
        &mut self,
        z: &[f64],
        z_std: &[f64],
        cbits: &[(HypId, u8)],
        act: Option<u16>,
        y: f64,
        main_loss: f64,
    ) -> bool {
        let mut winner: Option<usize> = None;
        let mut best_rel = 0.0;
        let mut evals = 0u64;
        for (i, sh) in self.model.mode_shadows.iter_mut().enumerate() {
            evals += 1;
            let cq = sh.cur_q as usize;
            let bq = sh.base_q as usize;
            let cp = sh.bin_slots[cq].predict(z, cbits, act);
            let bp = sh.bin_base_slots[bq].predict(z, cbits, act);
            let cl = (y - cp) * (y - cp);
            let bl = (y - bp) * (y - bp);
            if sh.age >= BIN_MODE_WARMUP {
                sh.vs_base.record(cl, bl);
                sh.vs_main.record(cl, main_loss);
            }
            sh.bin_slots[cq].update(z, z_std, cbits, act, y);
            sh.bin_base_slots[bq].update(z, z_std, cbits, act, y);
            sh.age += 1;
            if sh.vs_base.wins(MIN_PROSP_N, REL_GAIN) && sh.vs_main.wins(MIN_PROSP_N, REL_GAIN) {
                let r = sh.vs_base.rel_reduction();
                if r > best_rel {
                    best_rel = r;
                    winner = Some(i);
                }
            }
        }
        self.model.telemetry.shadow_evals_mode += evals;
        self.finalize_mode_shadows(winner, false, main_loss, evals)
    }

    fn finalize_mode_shadows(
        &mut self,
        winner: Option<usize>,
        scalar_topology_only: bool,
        loss_before: f64,
        evals: u64,
    ) -> bool {
        if let Some(idx) = winner {
            let chosen = self.model.mode_shadows.remove(idx);
            let new_ns = chosen.graph.len();
            self.model.graph = chosen.graph;
            let in_dim = self.model.cfg.cont_dim + self.model.latches.len();
            let out_dim = self.model.cfg.out_dim;
            let na = self.model.cfg.num_actions;
            let cids = self.model.concepts.ids();
            let latch_deps: Vec<Dep> = self
                .model
                .latches
                .iter()
                .map(|l| Dep {
                    id: l.id,
                    version: l.version,
                })
                .collect();

            if self.model.cfg.binary_target {
                let perm = if na > 0 { Perm::Act } else { Perm::Predict };
                self.model.slots = chosen
                    .bin_slots
                    .iter()
                    .map(|bs| {
                        self.model.next_id += 1;
                        ModeSlot::from_bin_shadow(
                            HypId(self.model.next_id),
                            in_dim,
                            out_dim,
                            na,
                            &cids,
                            latch_deps.clone(),
                            bs,
                            perm,
                        )
                    })
                    .collect();
                self.model.concepts.resize_modes(new_ns);
            } else if scalar_topology_only {
                self.model.slots = (0..new_ns)
                    .map(|_| {
                        self.model.next_id += 1;
                        let mut s = ModeSlot::new(
                            HypId(self.model.next_id),
                            in_dim,
                            out_dim,
                            na,
                            &cids,
                            latch_deps.clone(),
                        );
                        s.promote_continuous(latch_deps.clone());
                        s
                    })
                    .collect();
            } else {
                self.model.slots = chosen.slots;
                for s in &mut self.model.slots {
                    s.promote_continuous(latch_deps.clone());
                }
            }
            self.rt.cur_q = chosen.cur_q;
            self.model.init_q = self.model.init_q.min((new_ns - 1) as u8);
            self.model.init_loss = vec![0.0; new_ns];
            self.model.init_cal_eps = 0;
            self.model.init_locked = false;
            self.rt.init_probes.clear();
            self.rt.probe_valid = false;
            self.model.mode_shadows.clear();
            self.model.latch_shadows.clear();
            self.model.recent_rejected.clear();
            self.model.symmetries.clear();
            self.model.screener.clear();
            self.model.stats.max_modes_seen = self.model.stats.max_modes_seen.max(new_ns);
            self.model.stats.promoted_relations += 1;
            self.model.telemetry.record_event(
                self.model.tick,
                LearningActionKind::ModeSplit,
                evals,
                loss_before,
            );
            return true;
        }
        let fail_age = if self.model.cfg.binary_target {
            BIN_MODE_FAIL_AGE
        } else {
            SHADOW_FAIL_AGE
        };
        let mut rejected = Vec::new();
        self.model.mode_shadows.retain(|sh| {
            let drop = sh.age >= SHADOW_MAX_AGE
                || sh.vs_base.clearly_loses(fail_age)
                || sh.vs_main.clearly_loses(fail_age);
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

    fn transition_keys(&self) -> Vec<TransKey> {
        let mut keys = Vec::new();
        for i in 0..self.model.cfg.disc_dim {
            keys.push(TransKey::Disc(i as u8));
        }
        for a in 0..self.model.cfg.num_actions {
            keys.push(TransKey::PrevAct(a as u8));
        }
        for cid in self.protected_concepts() {
            if !keys.contains(&TransKey::Concept(cid)) {
                keys.push(TransKey::Concept(cid));
            }
        }
        keys
    }

    fn nominate_mode_shadows(&mut self) {
        let keys = self.transition_keys();
        if keys.is_empty() {
            return;
        }
        let mut cands = self
            .model
            .graph
            .candidates(&keys, self.model.cfg.max_states);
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
        let cids = self.model.concepts.ids();
        let ns_base = self.model.graph.len();
        let deps = self.current_deps();
        let binary = self.model.cfg.binary_target;

        // Allocate up to 75% of open shadow slots to top residual-covariance screened candidates,
        // reserving at least 25% for uniform random exploration (never monopolizes discovery).
        let mut chosen_graphs = Vec::new();
        let avail = MAX_MODE_SHADOWS.saturating_sub(self.model.mode_shadows.len());
        if binary && self.model.screener.is_ready() && avail > 0 {
            let active_gs: Vec<ModeGraph> = self
                .model
                .mode_shadows
                .iter()
                .map(|s| s.graph.clone())
                .collect();
            let top_cap = (avail * 3).div_ceil(4);
            let screened = self.model.screener.top_candidates(
                &active_gs,
                &self.model.recent_rejected,
                top_cap,
            );
            for g in screened {
                if let Some(pos) = cands.iter().position(|(cg, _)| cg == &g) {
                    cands.swap_remove(pos);
                    chosen_graphs.push(g);
                }
            }
        }
        while !cands.is_empty() && chosen_graphs.len() < avail {
            let pick = (next_u32(&mut self.model.rng) as usize) % cands.len();
            let (g, _) = cands.swap_remove(pick);
            chosen_graphs.push(g);
        }

        for g in chosen_graphs {
            let n_new = g.len();
            let (slots, base_slots, bin_slots, bin_base_slots) = if binary {
                let bs = (0..n_new)
                    .map(|_| BinShadowSlot::new(na, in_dim, &cids))
                    .collect();
                let bbs = (0..ns_base)
                    .map(|_| BinShadowSlot::new(na, in_dim, &cids))
                    .collect();
                (Vec::new(), Vec::new(), bs, bbs)
            } else {
                let s = (0..n_new)
                    .map(|_| {
                        self.model.next_id += 1;
                        ModeSlot::new(
                            HypId(self.model.next_id),
                            in_dim,
                            out_dim,
                            na,
                            &[],
                            deps.clone(),
                        )
                    })
                    .collect();
                let bs = (0..ns_base)
                    .map(|_| {
                        self.model.next_id += 1;
                        ModeSlot::new(
                            HypId(self.model.next_id),
                            in_dim,
                            out_dim,
                            na,
                            &[],
                            deps.clone(),
                        )
                    })
                    .collect();
                (s, bs, Vec::new(), Vec::new())
            };
            self.model.mode_shadows.push(ModeShadow {
                graph: g,
                deps: deps.clone(),
                slots,
                base_slots,
                bin_slots,
                bin_base_slots,
                vs_main: PrequentialTest::default(),
                vs_base: PrequentialTest::default(),
                cur_q: self.rt.cur_q.min((n_new - 1) as u8),
                base_q: self.rt.cur_q,
                age: 0,
            });
        }
    }

    pub fn classify_pair(&self, q_i: usize, q_j: usize) -> EquivState {
        let cont_dim = if self.model.cfg.binary_target {
            self.model.cfg.cont_dim
        } else {
            0
        };
        classify_pair_slots(
            &self.model.slots,
            q_i,
            q_j,
            self.model.cfg.num_actions,
            cont_dim,
        )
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
        self.rt.init_probes.clear();
        self.rt.probe_valid = false;
        self.model.mode_shadows.clear();
        self.model.latch_shadows.clear();
        self.model.recent_rejected.clear();
        self.model.symmetries.clear();
        self.model.screener.clear();
        self.model.concepts.resize_modes(new_k);
        self.model.stats.pruned_unreachable += pruned as u64;
        self.model.stats.bisim_merged += merged as u64;
        self.model.telemetry.record_event(
            self.model.tick,
            LearningActionKind::QuotientMinimize,
            0,
            0.0,
        );
    }
}
