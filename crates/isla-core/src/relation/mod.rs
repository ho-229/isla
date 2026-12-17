//! Stage 9.1: Unified revocable relational hypotheses (`RelationAgent`) uniting Stage 8.2's
//! `H = (D, B, E, R)` reversible lifecycle, Stage 9's exact capacity-replacement validation
//! (`deploy == validate`), compositional recurrent state nodes (`StateSpec`), and Stage 9.1's
//! hard dependency-closure replacement, bounded cooperative `Perm::Think` 2-node compound chains,
//! constructive `dormant` reachability, and simplified UCB + successive-elimination budget.

pub mod affine;
pub mod budget;
pub mod coalition;
pub mod concept;
pub mod evidence;
pub mod init_cal;
pub mod latch;
pub mod metric;
pub mod mode_graph;
pub mod mode_shadow;
pub mod plan;
pub mod screen;
pub mod telemetry;
pub mod use_site;

use affine::vec_mse;
use coalition::{CoalitionTable, update_symmetries_for};
use concept::{ConceptInfo, ConceptLibrary, ConceptStepOutcome};
use evidence::{Dep, DimKey, EquivState, HypId, Perm, SymmetryHyp, VectorScale, Z_CRIT};
use init_cal::{InitModeModel, InitModeRuntime};
use latch::{LatchBank, MAX_LATCH_SHADOWS, MAX_LATCHES, ShadowSnapshot};
use metric::GeoPredicate;
use mode_graph::{ModeGraph, TransInput, TransKey};
use mode_shadow::{MAX_MODE_SHADOWS, ModeShadowPool, WonModeShadow};
use plan::{PlanEvent, PlanGateTable};
use screen::{ModeScreener, OnlineZNorm, SpatialRegimePool};
use serde::{Deserialize, Serialize};
use telemetry::{LearningActionKind, LearningTelemetry};
pub use telemetry::{RelationConfig, RelationPred, RelationStats};
use use_site::{ModeSlot, N_COV, classify_pair_slots, nominate_symmetries_for};

use crate::expr::next_u32;

const SHADOW_MAX_AGE: u32 = 360;
const N_ACT_MIN: f64 = 4.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PrevCtrl {
    q: u8,
    z: Vec<f64>,
    dim_keys: Vec<DimKey>,
    concept_bits: Vec<(HypId, u8)>,
    concept_probs: Vec<(HypId, f64)>,
    shadow_vals: Vec<ShadowSnapshot>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct RelationModel {
    pub(super) cfg: RelationConfig,
    next_id: u32,
    pub(super) tick: u64,
    query_ticks: u64,
    rng: u64,
    pub(super) graph: ModeGraph,
    pub(super) slots: Vec<ModeSlot>,
    pub(super) init_cal: InitModeModel,
    pub(super) latches: LatchBank,
    pub(super) concepts: ConceptLibrary,
    znorm: OnlineZNorm,
    screener: ModeScreener,
    #[serde(default)]
    pub(super) regimes: SpatialRegimePool,
    pub(super) scale: VectorScale,
    mode_shadows: ModeShadowPool,
    #[serde(default)]
    pub(super) coalitions: CoalitionTable,
    symmetries: Vec<SymmetryHyp>,
    plan_gates: PlanGateTable,
    struct_cooldown: u32,
    #[serde(default)]
    pub(super) last_revoke_tick: Option<u64>,
    stats: RelationStats,
    telemetry: LearningTelemetry,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct RelationRuntime {
    pub(super) cur_q: u8,
    latch_vals: Vec<f64>,
    #[serde(default)]
    prev_cont: Vec<f64>,
    init_rt: InitModeRuntime,
    prev_ctrl: Option<PrevCtrl>,
    active_plan: Option<(u16, u16, bool)>,
    prev_prev_act: Option<u16>,
    #[serde(default)]
    prev_prev_q: Option<u8>,
    #[serde(default)]
    pub(super) dormant_trig_ema: f64,
    #[serde(default)]
    pub(super) obs_shift_ema: f64,
}

/// Lightweight read-only runtime cursor snapshot for fast multi-step mental rollouts without
/// cloning model weights, concept libraries, or spatial regime tables.
#[derive(Clone, Debug)]
pub struct RuntimeCursor(pub(super) RelationRuntime);

/// Unified Stage 8.0 relational hypothesis agent.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RelationAgent {
    pub(super) model: RelationModel,
    pub(super) rt: RelationRuntime,
}

pub(super) fn build_cont_z(cont: &[f64], cont_dim: usize, latch_vals: &[f64]) -> Vec<f64> {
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
        let concepts = ConceptLibrary::new(
            cfg.cont_dim,
            cfg.num_actions,
            cfg.isotropic_metric_only,
            cfg.halfspace_only,
        );
        let znorm = OnlineZNorm::new(cfg.cont_dim);
        let regimes = SpatialRegimePool::new(1, cfg.num_actions, cfg.out_dim);
        let prev_cont = Vec::new();
        let seed = cfg.seed.max(1);
        let model = RelationModel {
            cfg,
            next_id,
            tick: 0,
            query_ticks: 0,
            rng: seed ^ 0x9e37_79b9_7f4a_7c15,
            graph: ModeGraph::single(),
            slots: vec![slot0],
            init_cal: InitModeModel::new(),
            latches: LatchBank::new(seed),
            concepts,
            znorm,
            screener: ModeScreener::default(),
            regimes,
            scale: VectorScale::default(),
            mode_shadows: ModeShadowPool::default(),
            coalitions: CoalitionTable::default(),
            symmetries: Vec::new(),
            plan_gates: PlanGateTable::default(),
            struct_cooldown: 0,
            last_revoke_tick: None,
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
            prev_cont,
            init_rt: InitModeRuntime::default(),
            prev_ctrl: None,
            active_plan: None,
            prev_prev_act: None,
            prev_prev_q: None,
            dormant_trig_ema: 0.0,
            obs_shift_ema: 0.0,
        };
        Self { model, rt }
    }

    pub(super) fn workspace_dim_keys(&self) -> Vec<DimKey> {
        self.model
            .latches
            .workspace_dim_keys(self.model.cfg.cont_dim)
    }

    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&self.model)
    }

    pub fn n_modes(&self) -> usize {
        self.model.graph.len()
    }

    pub fn concept_infos(&self) -> Vec<ConceptInfo> {
        self.model.concepts.infos()
    }

    /// Fork a local shadow copy of this agent with a candidate `ModeGraph` installed
    /// (for paired learning-value probing `V_learning(H, k)` without mutating `self`).
    pub fn fork_with_mode_graph(&self, graph: ModeGraph) -> Self {
        let mut copy = self.clone();
        let ns = graph.len().max(1);
        let in_dim = copy.model.cfg.cont_dim + copy.model.latches.active_col_count();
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
        copy.model.init_cal.reset_for_fork(ns, &mut copy.rt.init_rt);
        copy.model.mode_shadows.clear_all();
        copy.model.latches.clear_shadows();
        copy.model.coalitions.clear();
        copy.model.symmetries.clear();
        copy.model.screener.clear();
        copy.model.concepts.resize_modes(ns);
        copy.model.regimes.resize_modes(ns);
        copy.rt.cur_q = 0;
        copy.rt.prev_ctrl = None;
        copy.rt.active_plan = None;
        copy.rt.prev_prev_act = None;
        copy.rt.prev_prev_q = None;
        copy
    }

    pub fn latch_shadow_count(&self) -> usize {
        self.model.latches.shadow_len()
    }

    pub fn init_probe_count(&self) -> usize {
        self.rt.init_rt.probe_count()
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

    pub fn mode_action_affine_updates(&self, q: usize, act: Option<u16>) -> u64 {
        self.model
            .slots
            .get(q)
            .map_or(0, |s| s.affine_updates_for(act))
    }

    pub fn plan_gate_count(&self, prep: u16, goal: u16) -> u64 {
        self.model.plan_gates.count(prep, goal)
    }

    pub fn plan_gate_vetoed(&self, prep: u16, goal: u16) -> bool {
        self.model.plan_gates.is_vetoed(prep, goal)
    }

    pub fn active_plan(&self) -> Option<(u16, u16, bool)> {
        self.rt.active_plan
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
        self.rt.cur_q = self
            .model
            .init_cal
            .init_q()
            .min((self.model.graph.len() - 1) as u8);
        self.rt.latch_vals = vec![0.0; self.model.latches.active_col_count()];
        self.rt.prev_cont.clear();
        self.rt.init_rt.clear();
        self.rt.prev_ctrl = None;
        self.rt.active_plan = None;
        self.rt.prev_prev_act = None;
        self.rt.prev_prev_q = None;
        self.rt.dormant_trig_ema = 0.0;
        self.rt.obs_shift_ema = 0.0;
    }

    pub fn reset_episode(&mut self) {
        let any_validated = if self.model.cfg.binary_target {
            self.model
                .slots
                .iter()
                .any(ModeSlot::has_validated_bin_predictor)
        } else {
            self.model.slots.iter().any(ModeSlot::any_cont_validated)
        };
        let all_validated = if self.model.cfg.binary_target {
            self.model
                .slots
                .iter()
                .all(ModeSlot::has_validated_bin_predictor)
        } else {
            self.model.slots.iter().all(ModeSlot::any_cont_validated)
        };
        let ns = self.model.graph.len();
        self.rt.cur_q = self.model.init_cal.on_episode_end(
            &mut self.rt.init_rt,
            ns,
            self.model.cfg.binary_target,
            any_validated,
            all_validated,
            self.model.scale.var(),
        );
        let init_q = self.model.init_cal.init_q();
        self.rt.latch_vals = vec![0.0; self.model.latches.active_col_count()];
        self.rt.prev_cont.clear();
        self.model.latches.reset_shadow_vals();
        self.model.mode_shadows.reset_cursors(init_q, self.rt.cur_q);
        self.model.screener.reset_cursors(init_q);
        self.rt.prev_ctrl = None;
        self.rt.active_plan = None;
        self.rt.prev_prev_act = None;
        self.rt.prev_prev_q = None;
    }

    fn save_prev_cont(&mut self, cont: &[f64]) {
        let cd = self.model.cfg.cont_dim;
        if self.rt.prev_cont.len() != cd {
            self.rt.prev_cont.resize(cd, 0.0);
        }
        for i in 0..cd {
            self.rt.prev_cont[i] = cont.get(i).copied().unwrap_or(0.0);
        }
    }

    pub(super) fn next_latches_ro(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Vec<f64> {
        self.model.latches.next_vals_ro(
            &self.rt.latch_vals,
            cont,
            &self.rt.prev_cont,
            disc,
            prev_act,
        )
    }

    fn advance_runtime_latches(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Vec<f64> {
        self.model.latches.advance_vals(
            &mut self.rt.latch_vals,
            cont,
            &self.rt.prev_cont,
            disc,
            prev_act,
        )
    }

    fn update_runtime_self_monitors(&mut self, cont: &[f64], disc: &[u8]) {
        let hit = f64::from(self.model.latches.any_dormant_matches(disc));
        self.rt.dormant_trig_ema = 0.92 * self.rt.dormant_trig_ema + 0.08 * hit;
        let cd = self.model.cfg.cont_dim.min(cont.len());
        if cd > 0 {
            let norm = self.model.znorm.normalize(&cont[..cd]);
            let mean_abs = norm.iter().map(|v| v.abs()).sum::<f64>() / (cd as f64);
            let shift = (mean_abs / 4.0).clamp(0.0, 1.0);
            self.rt.obs_shift_ema = 0.92 * self.rt.obs_shift_ema + 0.08 * shift;
        }
    }

    fn advance_shadow_latches(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        prev_active: &[f64],
    ) {
        self.model
            .latches
            .advance_shadows(cont, &self.rt.prev_cont, disc, prev_act, prev_active);
    }

    pub(super) fn trans_input<'a>(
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
        let lvals = self.next_latches_ro(cont, disc, prev_act);
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &lvals);
        let dim_keys = self.workspace_dim_keys();
        let (cbits, cprobs) = self.model.concepts.eval_all(&z, &dim_keys);
        let tin = self.trans_input(disc, prev_act, &cbits);
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        let nq = if advance_mode {
            self.model.graph.step(self.rt.cur_q, &tin)
        } else {
            self.rt.cur_q
        };
        self.predict_at(nq, &z, &dim_keys, &cbits, &cprobs, query_act, true)
    }

    pub(super) fn step_rt(
        &self,
        rt: &mut RelationRuntime,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        query_act: Option<u16>,
        include_regimes: bool,
    ) -> RelationPred {
        let _ = self.model.latches.advance_vals(
            &mut rt.latch_vals,
            cont,
            &rt.prev_cont,
            disc,
            prev_act,
        );
        let hit = f64::from(self.model.latches.any_dormant_matches(disc));
        rt.dormant_trig_ema = 0.92 * rt.dormant_trig_ema + 0.08 * hit;
        let cd = self.model.cfg.cont_dim.min(cont.len());
        if cd > 0 {
            let norm = self.model.znorm.normalize(&cont[..cd]);
            let mean_abs = norm.iter().map(|v| v.abs()).sum::<f64>() / (cd as f64);
            rt.obs_shift_ema = 0.92 * rt.obs_shift_ema + 0.08 * (mean_abs / 4.0).clamp(0.0, 1.0);
        }
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &rt.latch_vals);
        let dim_keys = self.workspace_dim_keys();
        let (cbits, cprobs) = self.model.concepts.eval_all(&z, &dim_keys);
        let tin = self.trans_input(disc, prev_act, &cbits);
        if prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0 {
            rt.cur_q = self.model.graph.step(rt.cur_q, &tin);
        }
        let pred = self.predict_at(
            rt.cur_q,
            &z,
            &dim_keys,
            &cbits,
            &cprobs,
            query_act,
            include_regimes,
        );
        let fcd = self.model.cfg.cont_dim;
        if rt.prev_cont.len() != fcd {
            rt.prev_cont.resize(fcd, 0.0);
        }
        for i in 0..fcd {
            rt.prev_cont[i] = cont.get(i).copied().unwrap_or(0.0);
        }
        pred
    }

    /// Frozen step advancing runtime mode & latch cursors ONLY (`model_bytes()` invariant).
    pub fn step_frozen(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        query_act: Option<u16>,
    ) -> RelationPred {
        let mut rt = self.rt.clone();
        let pred = self.step_rt(&mut rt, cont, disc, prev_act, query_act, true);
        self.rt = rt;
        pred
    }

    /// Strictly read-only greedy/planned action query (`== clone().select_action_frozen(...)`).
    pub fn query_action(&self, cont: &[f64], disc: &[u8], prev_act: Option<u16>) -> Option<u16> {
        let lvals = self.next_latches_ro(cont, disc, prev_act);
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &lvals);
        let dim_keys = self.workspace_dim_keys();
        let (cbits, _) = self.model.concepts.eval_all(&z, &dim_keys);
        let tin = self.trans_input(disc, prev_act, &cbits);
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        let nq = if advance_mode {
            self.model.graph.step(self.rt.cur_q, &tin)
        } else {
            self.rt.cur_q
        };
        self.select_action_at(nq, disc, &cbits, false)
            .map(|(a, _)| a)
    }

    /// Frozen action selection advancing runtime cursors ONLY (`model_bytes()` invariant).
    pub fn select_action_frozen(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Option<u16> {
        self.advance_runtime_latches(cont, disc, prev_act);
        self.update_runtime_self_monitors(cont, disc);
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &self.rt.latch_vals);
        let dim_keys = self.workspace_dim_keys();
        let (cbits, _) = self.model.concepts.eval_all(&z, &dim_keys);
        let tin = self.trans_input(disc, prev_act, &cbits);
        let advance_mode =
            prev_act.is_some() || self.model.cfg.num_actions == 0 || self.model.cfg.disc_dim > 0;
        if advance_mode {
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &tin);
        }
        let out = self
            .select_action_at(self.rt.cur_q, disc, &cbits, false)
            .map(|(a, _)| a);
        self.save_prev_cont(cont);
        out
    }

    fn pooled_pair_prob(
        slots: &[ModeSlot],
        qa: usize,
        qb: usize,
        cbits: &[(HypId, u8)],
        act: Option<u16>,
    ) -> f64 {
        let sa = slots[qa].active_outcome(cbits, act);
        let sb = slots[qb].active_outcome(cbits, act);
        sa.pooled_mean(sb).clamp(0.0, 1.0)
    }

    /// Read-only pooled binary outcome estimate for action selection (uses validated discrete
    /// `ConceptBinding` or `base_outcomes` with `SharedTentative` and reversible coalition pooling;
    /// continuous linear readouts stay strictly at `Perm::Predict` and never bypass `Perm::Act`).
    fn shared_bin_prob(&self, q: usize, cbits: &[(HypId, u8)], act: Option<u16>) -> f64 {
        let own = self.model.slots[q].active_outcome(cbits, act);
        let mut w_sum = own.n_eff.max(0.0);
        let mut val_sum = w_sum * own.mean;
        let ns = self.model.slots.len();
        for other in 0..ns {
            if other != q
                && !self.model.coalitions.in_cooldown(q, other)
                && (self.model.coalitions.are_linked(q, other)
                    || self.classify_pair(q, other) == EquivState::SharedTentative)
            {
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
        let slot = self.model.slots.get(q as usize)?;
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
    /// 2-step `ModeGraph` subgoal plan `(prep -> goal)` gated by reversible `PlanGate`.
    fn select_action_at(
        &self,
        q: u8,
        disc: &[u8],
        cbits: &[(HypId, u8)],
        allow_probe: bool,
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
            if !self.model.plan_gates.allows(prep, goal, allow_probe) {
                continue;
            }
            let score = self.shared_bin_prob(nq as usize, cbits, Some(goal));
            if best_plan.is_none_or(|(_, _, bs)| score > bs + 1e-6) {
                best_plan = Some((prep, goal, score));
            }
        }
        best_plan.map(|(p, g, _)| (p, Some((p, g))))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn predict_at(
        &self,
        q: u8,
        z: &[f64],
        dim_keys: &[DimKey],
        cbits: &[(HypId, u8)],
        cprobs: &[(HypId, f64)],
        query_act: Option<u16>,
        include_regimes: bool,
    ) -> RelationPred {
        let cfg = &self.model.cfg;
        let slot = &self.model.slots[q as usize];
        if cfg.binary_target {
            if cfg.num_actions == 0 && cfg.cont_dim > 0 && cfg.enable_geo_predicates {
                let fallback = slot.predict_base_bin(None);
                let (p, perm) = slot.predict_cls(cprobs, fallback);
                return RelationPred {
                    values: vec![p],
                    mode: q,
                    perm,
                };
            }
            if slot.active_concept().is_none() && slot.has_bin_cont_authority_for(query_act) {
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
        let base_perm = slot.perm_for(query_act);
        let base_vals = slot.predict_cont(z, query_act, true);
        // Compositional permission monotonicity: downstream residual regimes cannot overlay
        // onto an unvalidated `Perm::Think` mean fallback or forge `Perm::Predict`.
        if include_regimes
            && base_perm != Perm::Think
            && cfg.enable_spatial_regimes
            && let Some((_, vals)) = self
                .model
                .regimes
                .predict_if_matched(q as usize, z, dim_keys, query_act, &base_vals)
        {
            return RelationPred {
                values: vals,
                mode: q,
                perm: base_perm,
            };
        }
        RelationPred {
            values: base_vals,
            mode: q,
            perm: base_perm,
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
        let prev_active = self.advance_runtime_latches(cont, disc, prev_act);
        self.update_runtime_self_monitors(cont, disc);
        if learn {
            self.advance_shadow_latches(cont, disc, prev_act, &prev_active);
        }
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &self.rt.latch_vals);
        let dim_keys = self.workspace_dim_keys();
        let (cbits, cprobs) = self.model.concepts.eval_all(&z, &dim_keys);
        let cfg_na = self.model.cfg.num_actions;
        let advance_mode = prev_act.is_some() || cfg_na == 0 || self.model.cfg.disc_dim > 0;
        if advance_mode {
            if learn && self.model.cfg.binary_target && self.model.cfg.enable_modes {
                self.ensure_screener_ready();
            }
            let tin = self.trans_input(disc, prev_act, &cbits);
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &tin);
            self.rt.init_rt.step_probes(&self.model.graph, &tin);
            if learn {
                self.model.mode_shadows.step_all(&self.model.graph, &tin);
                self.model.screener.step_all(&tin);
            }
        }
        let pred = self.predict_at(
            self.rt.cur_q,
            &z,
            &dim_keys,
            &cbits,
            &cprobs,
            act_for_target,
            true,
        );
        if !learn {
            self.save_prev_cont(cont);
            return pred;
        }
        let Some(tgt) = target else {
            self.save_prev_cont(cont);
            return pred;
        };
        if cfg_na > 0 && prev_act.is_none() && act_for_target.is_none() {
            self.save_prev_cont(cont);
            return pred;
        }
        self.model.tick = self.model.tick.saturating_add(1);
        self.model.query_ticks = self.model.query_ticks.saturating_add(1);
        if self.model.struct_cooldown > 0 {
            self.model.struct_cooldown -= 1;
        }

        if self.model.cfg.binary_target {
            let y = tgt.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
            let svals = self.model.latches.snapshot_shadow_vals();
            self.learn_binary_step(&z, &dim_keys, &cbits, &cprobs, &svals, act_for_target, y);
        } else {
            self.learn_continuous_step(&z, &dim_keys, act_for_target, tgt);
        }
        self.save_prev_cont(cont);
        pred
    }

    /// Unified closed-loop control step with version-immutable concept library,
    /// per-use-site bindings, strict `prev_act` action receipts, and reversible `PlanGate`s.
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
                self.learn_binary_step(
                    &prev.z,
                    &prev.dim_keys,
                    &prev.concept_bits,
                    &prev.concept_probs,
                    &prev.shadow_vals,
                    Some(a),
                    r,
                );
                let completed_active = matches!(
                    self.rt.active_plan,
                    Some((prep, goal, true)) if a == goal && self.rt.prev_prev_act == Some(prep)
                );
                self.rt.active_plan = match self.rt.active_plan {
                    Some((prep, goal, true))
                        if a == goal && self.rt.prev_prev_act == Some(prep) =>
                    {
                        self.record_active_plan_outcome(prep, goal, r);
                        None
                    }
                    Some((prep, goal, false)) if a == prep => Some((prep, goal, true)),
                    _ => None,
                };
                if !completed_active
                    && let (Some(pp_act), Some(pp_q)) = (self.rt.prev_prev_act, self.rt.prev_prev_q)
                    && prev.q != pp_q
                {
                    self.observe_passive_plan_reentry(pp_act, a, prev.q, &prev.concept_bits, r);
                }
            } else {
                self.rt.active_plan = None;
            }
            self.rt.prev_prev_act = Some(a);
            self.rt.prev_prev_q = Some(prev.q);
        } else {
            self.rt.active_plan = None;
            self.rt.prev_prev_act = None;
            self.rt.prev_prev_q = None;
        }

        let prev_active = self.advance_runtime_latches(cont, disc, prev_act);
        self.update_runtime_self_monitors(cont, disc);
        if learn {
            self.advance_shadow_latches(cont, disc, prev_act, &prev_active);
        }
        let z = build_cont_z(cont, self.model.cfg.cont_dim, &self.rt.latch_vals);
        let dim_keys = self.workspace_dim_keys();
        let (cbits, cprobs) = self.model.concepts.eval_all(&z, &dim_keys);
        let advance_mode = prev_act.is_some() || self.model.cfg.disc_dim > 0;
        if advance_mode {
            if learn && self.model.cfg.enable_modes {
                self.ensure_screener_ready();
            }
            let tin = self.trans_input(disc, prev_act, &cbits);
            self.rt.cur_q = self.model.graph.step(self.rt.cur_q, &tin);
            self.rt.init_rt.step_probes(&self.model.graph, &tin);
            if learn {
                self.model.mode_shadows.step_all(&self.model.graph, &tin);
                self.model.screener.step_all(&tin);
            }
        }
        let shadow_vals = self.model.latches.snapshot_shadow_vals();
        self.rt.prev_ctrl = Some(PrevCtrl {
            q: self.rt.cur_q,
            z: z.clone(),
            dim_keys,
            concept_bits: cbits.clone(),
            concept_probs: cprobs,
            shadow_vals,
        });

        let explore = learn && (next_u32(&mut self.model.rng) % 100) < exp_pct;
        let chosen = if !explore
            && let Some((act, plan_opt)) = self.select_action_at(self.rt.cur_q, disc, &cbits, learn)
        {
            if self.rt.active_plan.is_none()
                && let Some((p, g)) = plan_opt
            {
                self.rt.active_plan = Some((p, g, false));
            }
            act
        } else {
            self.rt.active_plan = None;
            if learn {
                (next_u32(&mut self.model.rng) as usize % na) as u16
            } else {
                0
            }
        };
        self.save_prev_cont(cont);
        chosen
    }

    fn record_active_plan_outcome(&mut self, prep: u16, goal: u16, reward: f64) {
        match self.model.plan_gates.record_active(prep, goal, reward) {
            PlanEvent::Revoked => {
                self.model.stats.revocations = self.model.stats.revocations.saturating_add(1);
                self.model.telemetry.plan_revocations += 1;
                self.model.telemetry.record_event(
                    self.model.tick,
                    LearningActionKind::PlanRevoke,
                    0,
                    1.0 - reward,
                );
            }
            PlanEvent::Reactivated => {
                self.model.telemetry.plan_reactivations += 1;
                self.model.telemetry.record_event(
                    self.model.tick,
                    LearningActionKind::PlanReactivate,
                    0,
                    1.0 - reward,
                );
            }
            PlanEvent::None => {}
        }
    }

    /// Passive re-entry evidence for vetoed plans: only counts real trajectories where `prep`
    /// actually transitioned `q_start -> q_mid` (`q_mid != q_start`) and `goal` is directly
    /// validated at `q_mid`. Sufficient positive evidence unlocks a bounded active probe window.
    fn observe_passive_plan_reentry(
        &mut self,
        prep: u16,
        goal: u16,
        q_mid: u8,
        cbits: &[(HypId, u8)],
        reward: f64,
    ) {
        if self.best_direct_action(q_mid, cbits) != Some(goal) {
            return;
        }
        self.model
            .plan_gates
            .observe_passive_reentry(prep, goal, reward);
    }

    fn learn_continuous_step(
        &mut self,
        z: &[f64],
        dim_keys: &[DimKey],
        act: Option<u16>,
        tgt: &[f64],
    ) {
        self.model.scale.update_vec(tgt);
        let scale_var = self.model.scale.var();
        let min_base = 1e-3 * scale_var.max(1e-24);
        let q = self.rt.cur_q as usize;
        let base_perm = self.model.slots[q].perm_for(act);
        let base_pred = self.model.slots[q].predict_cont(z, act, true);
        let matched_reg = if self.model.cfg.enable_spatial_regimes && base_perm != Perm::Think {
            self.model
                .regimes
                .match_regime_idx(q, z, dim_keys, &base_pred)
        } else {
            None
        };
        let main_pred = if matched_reg.is_some()
            && let Some((_, v)) = self
                .model
                .regimes
                .predict_if_matched(q, z, dim_keys, act, &base_pred)
        {
            v
        } else {
            base_pred.clone()
        };
        let main_loss = vec_mse(&main_pred, tgt);
        self.model.telemetry.observe_step_loss(main_loss);
        self.rt.init_rt.observe_step_loss(main_loss);
        if let Some(ridx) = matched_reg {
            let reg_rev = self
                .model
                .regimes
                .observe_matched_live(q, ridx, z, dim_keys, act, &base_pred, tgt, scale_var);
            if reg_rev {
                self.model.last_revoke_tick = Some(self.model.tick);
                self.model.stats.revocations = self.model.stats.revocations.saturating_add(1);
                self.model.telemetry.local_revocations += 1;
                self.model.telemetry.record_event(
                    self.model.tick,
                    LearningActionKind::LocalRevoke,
                    0,
                    main_loss,
                );
            }
            if !z.is_empty() {
                self.model.znorm.update(z);
            }
            return;
        }
        let scalar_surp = if self.model.cfg.scalar_surprise_zero_center {
            let zeros = vec![0.0; tgt.len()];
            vec_mse(&zeros, tgt).sqrt()
        } else {
            main_loss.sqrt()
        };

        let slots_ref = &self.model.slots;
        self.rt.init_rt.accumulate_probes(slots_ref.len(), |pq| {
            let p = slots_ref[pq as usize].predict_cont(z, act, true);
            vec_mse(&p, tgt)
        });
        // Hold live affine/structural updates for the single initial `init_q` probe episode
        // immediately after a multi-mode split so an inverted starting mode cannot poison freshly
        // promoted unweighted RLS weights before `init_q` aligns.
        if self.model.slots.len() >= 2
            && self.model.init_cal.is_first_probe_episode(&self.rt.init_rt)
            && self.model.slots.iter().any(ModeSlot::any_cont_validated)
        {
            return;
        }

        let can_latch = self.model.cfg.enable_latch
            && (self.model.cfg.cont_dim > 0 || self.model.cfg.num_actions > 0)
            && (self.model.cfg.disc_dim > 0
                || self.model.cfg.num_actions > 0
                || self.model.cfg.enable_recurrent_states);
        let mut promoted_this_step = false;
        if can_latch {
            let svals = self.model.latches.snapshot_shadow_vals();
            if self.update_latch_shadows(z, q, &svals, act, tgt, main_loss, min_base) {
                promoted_this_step = true;
            }
        }

        if !promoted_this_step && self.model.cfg.enable_modes && self.model.struct_cooldown == 0 {
            let mode_main_loss = if self.model.cfg.scalar_surprise_only
                || self.model.cfg.scalar_surprise_zero_center
            {
                main_loss
            } else {
                vec_mse(&self.model.slots[q].predict_shadow_cont(z, act), tgt)
            };
            if self.update_mode_shadows_cont(z, act, tgt, mode_main_loss, scalar_surp, min_base) {
                promoted_this_step = true;
            }
        }

        // Capture strictly pre-update shadow affine baseline before live updates run.
        let pre_shadow_pred = self.model.slots[q].predict_shadow_cont(z, act);
        let pre_shadow_loss = vec_mse(&pre_shadow_pred, tgt);
        let mut revoked_this_step = false;
        if !promoted_this_step {
            let q_now = self.rt.cur_q as usize;
            let in_dim = self.model.cfg.cont_dim + self.model.latches.active_col_count();
            let out_dim = self.model.cfg.out_dim;
            let (revoked, promoted) = self.model.slots[q_now]
                .observe_continuous_live(z, act, tgt, scale_var, min_base, in_dim, out_dim);
            if revoked {
                revoked_this_step = true;
                self.model.last_revoke_tick = Some(self.model.tick);
                self.model.stats.revocations = self.model.stats.revocations.saturating_add(1);
                self.model.telemetry.local_revocations += 1;
                self.model.telemetry.record_event(
                    self.model.tick,
                    LearningActionKind::LocalRevoke,
                    0,
                    main_loss,
                );
                self.purge_stale_shadows();
                self.model.latches.clear_shadows();
                self.model.latches.clear_rejected_cooldowns();
                self.model.mode_shadows.clear_shadows();
                self.model.struct_cooldown = 40;
            }
            if promoted {
                self.model.stats.promoted_relations += 1;
            }
        }
        if !promoted_this_step
            && !revoked_this_step
            && self.model.cfg.enable_spatial_regimes
            && base_perm != Perm::Think
            && self.model.slots[q].perm_for(act) != Perm::Think
        {
            let allow_prop = self.model.struct_cooldown == 0 && self.model.query_ticks >= 60;
            let (revals, promo) = self.model.regimes.step_outside(
                q,
                z,
                dim_keys,
                act,
                tgt,
                &pre_shadow_pred,
                pre_shadow_loss,
                scale_var,
                min_base,
                allow_prop,
                &mut self.model.next_id,
            );
            self.model.telemetry.shadow_evals_geo += revals;
            if let Some(p) = promo {
                self.model.slots[p.mode].install_clean_cont_out_cells(&p.out_cells);
                self.model.stats.promoted_relations += 1;
                self.model.latches.clear_shadows();
                self.model.mode_shadows.clear_shadows();
                self.model.struct_cooldown = 24;
                promoted_this_step = true;
            }
        }
        if !z.is_empty() && !promoted_this_step {
            self.model.znorm.update(z);
        }
        self.update_latch_usefulness();

        if can_latch
            && self.needs_latch_search()
            && self.model.latches.shadow_len() < MAX_LATCH_SHADOWS
            && (self.model.latches.shadows_empty() || self.model.query_ticks.is_multiple_of(8))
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

    #[allow(clippy::too_many_arguments)]
    fn learn_binary_step(
        &mut self,
        z: &[f64],
        dim_keys: &[DimKey],
        cbits: &[(HypId, u8)],
        cprobs: &[(HypId, f64)],
        shadow_vals: &[ShadowSnapshot],
        act: Option<u16>,
        y: f64,
    ) {
        let q = self.rt.cur_q as usize;
        let pure_cls = self.model.cfg.num_actions == 0
            && self.model.cfg.cont_dim > 0
            && self.model.cfg.enable_geo_predicates;
        let base_p = self.model.slots[q].predict_base_bin(act);
        let main_p = if pure_cls {
            self.model.slots[q].predict_cls(cprobs, base_p).0
        } else {
            self.model.slots[q].predict_bin_with_z(z, cbits, act)
        };
        let main_loss = (y - main_p) * (y - main_p);
        let base_loss = (y - base_p) * (y - base_p);
        self.model.telemetry.observe_step_loss(main_loss);
        self.rt.init_rt.observe_step_loss(main_loss);

        // Strictly pre-update per-origin coalition voting ("experiences voting with their feet").
        self.model.coalitions.tick_cooldowns();
        if self.model.coalitions.len() > 0 {
            let slots_ref = &self.model.slots;
            let (cevals, exited) =
                self.model
                    .coalitions
                    .observe_origin_votes(q, main_loss, |qa, qb| {
                        let cp = Self::pooled_pair_prob(slots_ref, qa, qb, cbits, act);
                        (y - cp) * (y - cp)
                    });
            self.model.telemetry.coalition_evals += cevals;
            for _ in exited {
                self.model.telemetry.coalition_exits += 1;
                self.model.telemetry.record_event(
                    self.model.tick,
                    LearningActionKind::CoalitionExit,
                    cevals,
                    main_loss,
                );
            }
        }

        let z_std = self.model.znorm.normalize(z);
        if self.model.cfg.enable_modes
            && !z_std.is_empty()
            && self.model.graph.len() < self.model.cfg.max_states
        {
            self.model.screener.observe(&z_std, act, y - main_p);
        }

        let slots_ref = &self.model.slots;
        self.rt.init_rt.accumulate_probes(slots_ref.len(), |pq| {
            let p = if pure_cls {
                let fb = slots_ref[pq as usize].predict_base_bin(None);
                slots_ref[pq as usize].predict_cls(cprobs, fb).0
            } else {
                slots_ref[pq as usize].predict_bin_with_z(z, cbits, act)
            };
            (y - p) * (y - p)
        });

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
            let (win_opt, evals) = if pure_cls {
                self.model.slots[q].step_dormant_reverify_cls(
                    cprobs,
                    y,
                    base_loss,
                    concept_active_loss,
                    z_crit,
                    Perm::Predict,
                )
            } else {
                self.model.slots[q].step_dormant_reverify(
                    cbits,
                    act,
                    y,
                    base_loss,
                    concept_active_loss,
                    z_crit,
                    perm,
                )
            };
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
            && z.len() == self.model.cfg.cont_dim + self.model.latches.active_col_count()
        {
            let active_cid = self.model.slots[q].active_concept();
            let active_cls_inv = pure_cls && self.model.slots[q].is_active_cls_inverted();
            let active_brier = self.model.slots[q].active_brier();
            let protected = self.protected_concepts();
            let (outcome, evals, props) = self.model.concepts.observe_for_mode(
                q,
                active_cid,
                active_cls_inv,
                concept_active_loss,
                active_brier,
                z,
                dim_keys,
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
                ConceptStepOutcome::BindExisting { id: eid, inverted } => {
                    concept_promoted = true;
                    let na = self.model.cfg.num_actions;
                    let perm = if na > 0 { Perm::Act } else { Perm::Predict };
                    self.model.slots[q].bind_concept_with_polarity(
                        eid,
                        na,
                        perm,
                        pure_cls && inverted,
                    );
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
            let revoked = if pure_cls {
                self.model.slots[q_now].observe_active_concept_cls(cprobs, y, base_loss)
            } else {
                self.model.slots[q_now].observe_active_concept(cbits, act, y, base_loss)
            };
            if revoked {
                self.model.last_revoke_tick = Some(self.model.tick);
                self.model.concepts.clear_mode_rings(q_now);
                self.model.latches.clear_rejected_cooldowns();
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
        if !z.is_empty() && !latch_promoted {
            self.model.znorm.update(z);
        }
        self.update_latch_usefulness();

        if self.model.tick.is_multiple_of(40)
            || (self.model.coalitions.len() > 0 && self.model.tick.is_multiple_of(20))
        {
            self.try_minimize_quotient();
        }
        if self.model.cfg.enable_latch
            && self.model.cfg.cont_dim > 0
            && self.model.cfg.disc_dim > 0
            && self.needs_latch_search()
            && self.model.latches.shadow_len() < MAX_LATCH_SHADOWS
            && (self.model.latches.shadows_empty() || self.model.tick.is_multiple_of(8))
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
                    self.model.cfg.cont_dim + self.model.latches.active_col_count()
                } else {
                    0
                },
                &mut self.model.symmetries,
                &mut self.model.next_id,
            );
        }
    }

    fn needs_latch_search(&self) -> bool {
        if self.model.latches.active_len() < MAX_LATCHES {
            return true;
        }
        if self.model.cfg.binary_target {
            self.model
                .slots
                .iter()
                .any(|s| s.active_concept().is_none() || s.active_brier() > 0.08)
        } else {
            let sv = self.model.scale.recent_var();
            self.model
                .slots
                .iter()
                .any(|s| s.needs_cont_state_search(self.model.cfg.num_actions, sv))
        }
    }

    fn update_latch_usefulness(&mut self) {
        if self.model.latches.active_len() == 0 {
            return;
        }
        let cd = self.model.cfg.cont_dim;
        let in_dim = cd + self.model.latches.active_col_count();
        let sds: Vec<f64> = (0..in_dim).map(|j| self.model.znorm.sd(j)).collect();
        let ranges = self.model.latches.active_col_ranges();
        let binary = self.model.cfg.binary_target;
        let tick = self.model.tick;
        let slots = &self.model.slots;
        let concepts = &self.model.concepts;
        self.model.latches.refresh_usefulness(tick, |i, lid| {
            let r = &ranges[i];
            let by_concept = slots.iter().any(|s| {
                s.active_concept()
                    .is_some_and(|cid| concepts.concept_uses_latch(cid, lid))
            });
            let by_affine = (r.start..r.end).any(|off| {
                slots
                    .iter()
                    .any(|s| s.col_importance(cd + off, &sds, binary) >= 0.08)
            });
            by_concept || by_affine
        });
    }

    fn ensure_screener_ready(&mut self) {
        let in_dim = self.model.cfg.cont_dim + self.model.latches.active_col_count();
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
        self.model.mode_shadows.clear_all();
        self.model.screener.clear();
    }

    fn current_deps(&self) -> Vec<Dep> {
        let mut d = self.model.latches.deps();
        for s in &self.model.slots {
            d.push(s.dep());
        }
        d
    }

    fn purge_stale_shadows(&mut self) {
        let live = self.current_deps();
        let ns = self.model.slots.len();
        self.model.latches.purge_stale(ns, &live);
    }

    #[allow(clippy::too_many_arguments)]
    fn update_latch_shadows(
        &mut self,
        z: &[f64],
        q: usize,
        shadow_vals: &[ShadowSnapshot],
        act: Option<u16>,
        tgt: &[f64],
        main_loss: f64,
        min_base: f64,
    ) -> bool {
        let cd = self.model.cfg.cont_dim;
        let ns = self.model.slots.len();
        let binary = self.model.cfg.binary_target;
        let outcome = self.model.latches.step_shadows(
            z,
            q,
            ns,
            cd,
            binary,
            shadow_vals,
            act,
            tgt,
            main_loss,
            min_base,
            self.model.tick,
            self.model.cfg.state_eval_budget,
            self.model.cfg.adaptive_verification_budget,
            self.model.cfg.fixed_verification_horizon,
            &mut self.model.next_id,
        );
        self.model.telemetry.shadow_evals_latch += outcome.evals;
        self.model.telemetry.budget_early_drops += outcome.early_drops;
        let Some(promo) = outcome.promotion else {
            return false;
        };
        let evals = outcome.evals;
        if promo.is_swap {
            self.model.telemetry.swap_replacements += 1;
        }
        if promo.is_compound {
            self.model.telemetry.compound_promotions += 1;
        }
        if promo.is_dormant_constructive {
            self.model.telemetry.dormant_constructive_reactivations += 1;
        }

        let out_dim = self.model.cfg.out_dim;
        let na = self.model.cfg.num_actions;
        let mut drop_cols = Vec::new();
        for (col_range, vid) in promo.evicted.iter().rev() {
            if col_range.end <= self.rt.latch_vals.len() {
                self.rt.latch_vals.drain(col_range.clone());
            }
            for s in &mut self.model.slots {
                if let Some(cid) = s.active_concept()
                    && self.model.concepts.concept_uses_latch(cid, *vid)
                {
                    s.demote_active_if_cid(cid);
                }
            }
            self.model.telemetry.latch_demotions += 1;
            self.model.telemetry.record_event(
                self.model.tick,
                LearningActionKind::LatchDemote,
                0,
                main_loss,
            );
            for off in col_range.clone() {
                drop_cols.push(cd + off);
            }
        }
        drop_cols.sort_unstable();

        self.rt.latch_vals.extend_from_slice(&promo.initial_vals);
        let new_in = cd + self.model.latches.active_col_count();
        let ldeps = self.model.latches.deps();
        if !drop_cols.is_empty() {
            self.model.concepts.reset_workspace_dim(new_in);
            self.model
                .znorm
                .drop_cols_and_append(&drop_cols, promo.initial_vals.len());
            if !binary {
                for (q_i, s) in self.model.slots.iter_mut().enumerate() {
                    s.install_affine_after_latch_replace(
                        new_in,
                        out_dim,
                        na,
                        &drop_cols,
                        ldeps.clone(),
                        &promo.cand,
                        q_i,
                        promo.act_slots,
                    );
                }
            } else {
                for (q_i, s) in self.model.slots.iter_mut().enumerate() {
                    s.install_bin_affine_after_latch_replace(
                        new_in,
                        na,
                        &drop_cols,
                        ldeps.clone(),
                        &promo.cand,
                        q_i,
                        promo.act_slots,
                    );
                }
            }
        } else {
            self.model.concepts.expand_dim(new_in);
            self.model.znorm.resize(new_in);
            if !binary {
                for (q_i, s) in self.model.slots.iter_mut().enumerate() {
                    s.install_affine_after_latch(
                        new_in,
                        out_dim,
                        na,
                        ldeps.clone(),
                        &promo.cand,
                        q_i,
                        promo.act_slots,
                    );
                }
            } else {
                for (q_i, s) in self.model.slots.iter_mut().enumerate() {
                    s.install_bin_affine_after_latch(
                        new_in,
                        na,
                        ldeps.clone(),
                        &promo.cand,
                        q_i,
                        promo.act_slots,
                    );
                }
            }
        }
        self.model.stats.promoted_relations += 1;
        if promo.is_reactivated {
            self.model.telemetry.latch_reactivations += 1;
        }
        self.model.telemetry.record_event(
            self.model.tick,
            if promo.is_reactivated {
                LearningActionKind::LatchReactivate
            } else {
                LearningActionKind::LatchPromote
            },
            evals,
            main_loss,
        );
        self.model.mode_shadows.clear_all();
        self.model.screener.clear();
        let new_keys = self.workspace_dim_keys();
        self.model.regimes.on_latch_promoted(&new_keys);
        true
    }

    fn nominate_latch_shadows(&mut self) {
        let cd = self.model.cfg.cont_dim;
        let ns = self.model.slots.len();
        let binary = self.model.cfg.binary_target;
        let na = self.model.cfg.num_actions;
        let act_slots = na.max(1);
        let deps = self.current_deps();
        let in_dim = cd + self.model.latches.active_col_count();
        let sds: Vec<f64> = (0..in_dim).map(|j| self.model.znorm.sd(j)).collect();
        let ranges = self.model.latches.active_col_ranges();
        let slots_ref = &self.model.slots;
        let concepts_ref = &self.model.concepts;
        let skips = self.model.latches.nominate(
            cd,
            self.model.cfg.disc_dim,
            self.model.cfg.out_dim,
            ns,
            na,
            act_slots,
            binary,
            &deps,
            self.model.cfg.enable_recurrent_states,
            self.model.cfg.enable_prev_state,
            self.model.cfg.enable_compound_think,
            self.model.cfg.enable_dormant_constructive,
            self.model.cfg.think_policy,
            |i, lid| {
                let r = &ranges[i];
                let used_by_concept = slots_ref.iter().any(|s| {
                    s.active_concept()
                        .is_some_and(|cid| concepts_ref.concept_uses_latch(cid, lid))
                });
                let mut imp = 0.0f64;
                for off in r.start..r.end {
                    for s in slots_ref {
                        imp = imp.max(s.col_importance(cd + off, &sds, binary));
                    }
                }
                (used_by_concept, imp)
            },
        );
        self.model.telemetry.dep_protected_skips += skips;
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
        let (evals, winner) = self.model.mode_shadows.step_cont(
            z,
            act,
            self.model.cfg.num_actions,
            tgt,
            main_loss,
            scalar_surp,
            scalar_only,
            min_base,
        );
        self.model.telemetry.shadow_evals_mode += evals;
        if let Some(chosen) = winner {
            self.apply_won_mode_shadow(chosen, scalar_only, main_loss, evals);
            return true;
        }
        false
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
        let (evals, winner) = self
            .model
            .mode_shadows
            .step_bin(z, z_std, cbits, act, y, main_loss);
        self.model.telemetry.shadow_evals_mode += evals;
        if let Some(chosen) = winner {
            self.apply_won_mode_shadow(chosen, false, main_loss, evals);
            return true;
        }
        false
    }

    fn apply_won_mode_shadow(
        &mut self,
        chosen: WonModeShadow,
        scalar_topology_only: bool,
        loss_before: f64,
        evals: u64,
    ) {
        let new_ns = chosen.graph.len();
        self.model.graph = chosen.graph;
        let in_dim = self.model.cfg.cont_dim + self.model.latches.active_col_count();
        let out_dim = self.model.cfg.out_dim;
        let na = self.model.cfg.num_actions;
        let cids = self.model.concepts.ids();
        let latch_deps = self.model.latches.deps();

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
                    s.promote_continuous(latch_deps.clone(), true);
                    s
                })
                .collect();
        } else {
            self.model.slots = chosen.slots;
            for s in &mut self.model.slots {
                s.promote_continuous(latch_deps.clone(), false);
            }
        }
        self.rt.cur_q = chosen.cur_q;
        self.model
            .init_cal
            .reset_for_split(new_ns, &mut self.rt.init_rt);
        self.rt.prev_prev_q = None;
        self.model.latches.clear_shadows();
        self.model.coalitions.clear();
        self.model.symmetries.clear();
        self.model.screener.clear();
        self.model.regimes.resize_modes(new_ns);
        if !self.model.cfg.binary_target {
            self.model.struct_cooldown = self.model.struct_cooldown.max(40);
        }
        self.model.stats.max_modes_seen = self.model.stats.max_modes_seen.max(new_ns);
        self.model.stats.promoted_relations += 1;
        self.model.telemetry.record_event(
            self.model.tick,
            LearningActionKind::ModeSplit,
            evals,
            loss_before,
        );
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
        let in_dim = self.model.cfg.cont_dim + self.model.latches.active_col_count();
        let scalar_only =
            self.model.cfg.scalar_surprise_only || self.model.cfg.scalar_surprise_zero_center;
        let out_dim = if scalar_only {
            1
        } else {
            self.model.cfg.out_dim
        };
        let na = self.model.cfg.num_actions;
        let cids = self.model.concepts.ids();
        let deps = self.current_deps();
        let binary = self.model.cfg.binary_target;
        self.model.mode_shadows.nominate(
            &self.model.graph,
            &keys,
            self.model.cfg.max_states,
            in_dim,
            out_dim,
            na,
            &cids,
            &deps,
            binary,
            self.rt.cur_q,
            &self.model.screener,
            &mut self.model.rng,
            &mut self.model.next_id,
        );
    }

    pub fn classify_pair(&self, q_i: usize, q_j: usize) -> EquivState {
        let cont_dim = if self.model.cfg.binary_target {
            self.model.cfg.cont_dim + self.model.latches.active_col_count()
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
}
