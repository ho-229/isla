//! Reversible predictive coalitions (`CoalitionTable`) decoupling shared prediction from
//! destructive quotient deletion ("experiences voting with their feet").
//!
//! Two routing states `(q_a, q_b)` certified `VerifiedEquivalent` first enter a reversible
//! coalition: both retain their own `ModeGraph` routing, `ModeSlot`, and `SampleRing` while
//! pooling read-only predictions. Each member runs an independent per-origin prequential exit
//! test (`L_coalition - L_local[q]`) so even a minority origin can unilaterally exit. Hard
//! quotient collapse requires both members to survive probation with zero exit pressure.

use super::RelationAgent;
use super::affine::StateSpec;
use super::evidence::{
    ActionOutcomeStats, EquivState, HypId, MIN_PROSP_N, Perm, PrequentialTest, REL_GAIN,
    SymmetryHyp,
};
use super::latch::{LatchBank, MAX_LATCHES};
use super::metric::GeoPredKind;
use super::mode_graph::{ModeGraph, ModeRule};
use super::telemetry::{InternalStateFeatures, LearningActionKind, RelationStats, ThinkPolicy};
use super::use_site::ModeSlot;
use serde::{Deserialize, Serialize};

pub(crate) const COALITION_PROBATION_DISCRETE: u32 = 24;
pub(crate) const COALITION_PROBATION_CONT: u32 = 120;
pub(crate) const COALITION_EXIT_COOLDOWN: u32 = 600;
const EXIT_MIN_N: u32 = 24;
const EXIT_REL_GAIN: f64 = 0.08;
const EXIT_Z_CRIT: f64 = 2.5;

fn ordered_pair(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// Active reversible sharing bond between two distinct routing states (`q_a < q_b`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ModeCoalition {
    pub(crate) q_a: usize,
    pub(crate) q_b: usize,
    pub(crate) visits_a: u32,
    pub(crate) visits_b: u32,
    pub(crate) exit_a: PrequentialTest,
    pub(crate) exit_b: PrequentialTest,
}

impl ModeCoalition {
    fn new(q_a: usize, q_b: usize) -> Self {
        let (a, b) = ordered_pair(q_a, q_b);
        Self {
            q_a: a,
            q_b: b,
            visits_a: 0,
            visits_b: 0,
            exit_a: PrequentialTest::default(),
            exit_b: PrequentialTest::default(),
        }
    }

    fn contains(&self, q: usize) -> bool {
        self.q_a == q || self.q_b == q
    }
}

/// Table of active reversible mode coalitions and post-exit anti-loop cooldowns.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct CoalitionTable {
    active: Vec<ModeCoalition>,
    cooldowns: Vec<(usize, usize, u32)>,
}

impl CoalitionTable {
    pub(crate) fn clear(&mut self) {
        self.active.clear();
        self.cooldowns.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.active.len()
    }

    pub(crate) fn active_pairs(&self) -> Vec<(usize, usize)> {
        self.active.iter().map(|c| (c.q_a, c.q_b)).collect()
    }

    pub(crate) fn tick_cooldowns(&mut self) {
        for (_, _, rem) in &mut self.cooldowns {
            *rem = rem.saturating_sub(1);
        }
        self.cooldowns.retain(|(_, _, rem)| *rem > 0);
    }

    pub(crate) fn in_cooldown(&self, a: usize, b: usize) -> bool {
        let p = ordered_pair(a, b);
        self.cooldowns.iter().any(|&(x, y, _)| (x, y) == p)
    }

    pub(crate) fn are_linked(&self, a: usize, b: usize) -> bool {
        let p = ordered_pair(a, b);
        self.active.iter().any(|c| (c.q_a, c.q_b) == p)
    }

    /// Number of distinct predictive equivalence classes across `ns` routing states.
    pub(crate) fn effective_modes(&self, ns: usize) -> usize {
        if ns <= 1 || self.active.is_empty() {
            return ns;
        }
        let mut parent: Vec<usize> = (0..ns).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for c in &self.active {
            if c.q_a < ns && c.q_b < ns {
                let ra = find(&mut parent, c.q_a);
                let rb = find(&mut parent, c.q_b);
                if ra != rb {
                    parent[rb] = ra;
                }
            }
        }
        (0..ns).filter(|&i| find(&mut parent, i) == i).count()
    }

    /// Form a reversible coalition between `(a, b)` if not already active or in cooldown.
    pub(crate) fn join(&mut self, a: usize, b: usize) -> bool {
        if a == b || self.are_linked(a, b) || self.in_cooldown(a, b) {
            return false;
        }
        self.active.push(ModeCoalition::new(a, b));
        true
    }

    /// Unilaterally dissolve `(a, b)` and install a cooldown protecting against re-merge loops.
    pub(crate) fn force_exit(&mut self, a: usize, b: usize) -> bool {
        let p = ordered_pair(a, b);
        let before = self.active.len();
        self.active.retain(|c| (c.q_a, c.q_b) != p);
        if self.active.len() < before {
            self.set_cooldown(p.0, p.1);
            true
        } else {
            false
        }
    }

    /// Dissolve `(a, b)` silently (e.g., when coverage becomes `Unknown`) without exit penalty.
    pub(crate) fn dissolve_silent(&mut self, a: usize, b: usize) {
        let p = ordered_pair(a, b);
        self.active.retain(|c| (c.q_a, c.q_b) != p);
    }

    fn set_cooldown(&mut self, a: usize, b: usize) {
        let p = ordered_pair(a, b);
        if let Some((_, _, rem)) = self.cooldowns.iter_mut().find(|(x, y, _)| (*x, *y) == p) {
            *rem = (*rem).max(COALITION_EXIT_COOLDOWN);
        } else {
            self.cooldowns.push((p.0, p.1, COALITION_EXIT_COOLDOWN));
        }
    }

    /// Strictly pre-update per-origin voting on visits to `q`.
    /// Returns `(evals_spent, exited_pairs)` whenever `q`'s own local predictor proves superior
    /// to the pooled coalition predictor.
    pub(crate) fn observe_origin_votes<F>(
        &mut self,
        q: usize,
        l_local: f64,
        mut coal_loss: F,
    ) -> (u64, Vec<(usize, usize)>)
    where
        F: FnMut(usize, usize) -> f64,
    {
        let mut evals = 0u64;
        let mut exited = Vec::new();
        for c in &mut self.active {
            if !c.contains(q) {
                continue;
            }
            evals += 1;
            let l_coal = coal_loss(c.q_a, c.q_b);
            let test = if q == c.q_a {
                c.visits_a = c.visits_a.saturating_add(1);
                &mut c.exit_a
            } else {
                c.visits_b = c.visits_b.saturating_add(1);
                &mut c.exit_b
            };
            test.record(l_local, l_coal);
            if test.wins_z(EXIT_MIN_N, EXIT_REL_GAIN, EXIT_Z_CRIT, 1e-4) {
                exited.push((c.q_a, c.q_b));
            }
        }
        for &(a, b) in &exited {
            let _ = self.force_exit(a, b);
        }
        (evals, exited)
    }

    /// True iff `(a, b)` is in an active coalition where BOTH origins have independently survived
    /// `probation_min` visits with no meaningful upward local-exit trend.
    pub(crate) fn ready_for_collapse(&self, a: usize, b: usize, probation_min: u32) -> bool {
        let p = ordered_pair(a, b);
        self.active.iter().any(|c| {
            (c.q_a, c.q_b) == p
                && c.visits_a >= probation_min
                && c.visits_b >= probation_min
                && !has_exit_pressure(&c.exit_a)
                && !has_exit_pressure(&c.exit_b)
        })
    }
}

fn has_exit_pressure(test: &PrequentialTest) -> bool {
    test.n >= 12
        && test.sum_base > 1e-4 * f64::from(test.n)
        && test.mean_d > 0.005
        && test.rel_reduction() >= 0.04
        && test.t_stat() >= 1.5
}

impl RelationAgent {
    pub fn stats(&self) -> RelationStats {
        let mut s = self.model.stats.clone();
        s.n_modes = self.model.graph.len();
        s.latched_slots = self.model.latches.active_len();
        s.dormant_latches = self.model.latches.dormant_len();
        s.concepts_stored = self.model.concepts.len();
        s.promoted_predicates = self.model.concepts.promoted_count;
        s.concept_evolutions = self.model.telemetry.concept_evolutions;
        s.library_reactivations = self.model.telemetry.library_reactivations;
        s.coalition_joins = self.model.telemetry.coalition_joins;
        s.coalition_exits = self.model.telemetry.coalition_exits;
        s.plan_reactivations = self.model.telemetry.plan_reactivations;
        s.budget_extensions = self.model.telemetry.budget_extensions;
        s.budget_early_drops = self.model.telemetry.budget_early_drops;
        s.swap_replacements = self.model.telemetry.swap_replacements;
        s.compound_promotions = self.model.telemetry.compound_promotions;
        s.dormant_constructive_reactivations =
            self.model.telemetry.dormant_constructive_reactivations;
        s.dep_protected_skips = self.model.telemetry.dep_protected_skips;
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
                if !self.model.coalitions.in_cooldown(i, j)
                    && (self.model.coalitions.are_linked(i, j)
                        || self.classify_pair(i, j) == EquivState::SharedTentative)
                {
                    shared += 1;
                }
            }
        }
        s.shared_pairs = shared;
        s
    }

    pub(super) fn try_minimize_quotient(&mut self) {
        let ns = self.model.graph.len();
        if ns < 2 {
            return;
        }
        // Reconcile existing reversible coalitions against current pairwise evidence.
        for (a, b) in self.model.coalitions.active_pairs() {
            if a >= ns || b >= ns {
                self.model.coalitions.dissolve_silent(a, b);
                continue;
            }
            match self.classify_pair(a, b) {
                EquivState::Distinguishable { .. } => {
                    if self.model.coalitions.force_exit(a, b) {
                        self.model.telemetry.coalition_exits += 1;
                        self.model.telemetry.record_event(
                            self.model.tick,
                            LearningActionKind::CoalitionExit,
                            0,
                            0.0,
                        );
                    }
                }
                EquivState::Unknown { .. } => self.model.coalitions.dissolve_silent(a, b),
                EquivState::VerifiedEquivalent | EquivState::SharedTentative => {}
            }
        }

        let probation_min = if self.model.cfg.cont_dim > 0 {
            COALITION_PROBATION_CONT
        } else {
            COALITION_PROBATION_DISCRETE
        };
        let mut any_unknown = false;
        let mut eq_mat = vec![vec![false; ns]; ns];
        for (i, row) in eq_mat.iter_mut().enumerate() {
            row[i] = true;
            for (j, cell) in row.iter_mut().enumerate().skip(i + 1) {
                match self.classify_pair(i, j) {
                    EquivState::VerifiedEquivalent => {
                        if self.model.cfg.enable_bisim && !self.model.coalitions.in_cooldown(i, j) {
                            if self
                                .model
                                .coalitions
                                .ready_for_collapse(i, j, probation_min)
                                && !self.model.concepts.has_promising_shadow(i)
                                && !self.model.concepts.has_promising_shadow(j)
                            {
                                *cell = true;
                            } else if self.model.coalitions.join(i, j) {
                                self.model.telemetry.coalition_joins += 1;
                                self.model.telemetry.record_event(
                                    self.model.tick,
                                    LearningActionKind::CoalitionJoin,
                                    0,
                                    0.0,
                                );
                            }
                        }
                    }
                    EquivState::Unknown { .. } => any_unknown = true,
                    EquivState::Distinguishable { .. } | EquivState::SharedTentative => {}
                }
            }
        }
        if any_unknown {
            self.model.stats.unknown_blocks = self.model.stats.unknown_blocks.saturating_add(1);
        }
        let start = if self.model.init_cal.has_episodes() {
            self.model.init_cal.init_q()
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
        let old_slots = std::mem::take(&mut self.model.slots);
        let reach = self.model.graph.reachable_from(start);
        self.model.graph.0 = kept
            .iter()
            .map(|&r| self.model.graph.0[r].remap(&cls))
            .collect();
        self.model.slots = kept
            .iter()
            .enumerate()
            .map(|(new_c, &rep)| {
                let mut merged_slot = old_slots[rep].clone();
                for (old_q, slot) in old_slots.iter().enumerate() {
                    if old_q != rep && reach[old_q] && cls[old_q] == new_c as u8 {
                        merged_slot.merge_stats_from(slot);
                    }
                }
                merged_slot
            })
            .collect();
        let new_k = self.model.graph.len();
        self.model
            .init_cal
            .remap_after_quotient(&kept, &cls, new_k, &mut self.rt.init_rt);
        self.rt.cur_q = cls
            .get(self.rt.cur_q as usize)
            .copied()
            .unwrap_or(self.model.init_cal.init_q())
            .min((new_k - 1) as u8);
        self.rt.prev_prev_q = None;
        self.model.mode_shadows.clear_all();
        self.model.latches.clear_shadows();
        self.model.coalitions.clear();
        self.model.symmetries.clear();
        self.model.screener.clear();
        self.model.concepts.resize_modes(new_k);
        self.model.regimes.resize_modes(new_k);
        self.model.stats.pruned_unreachable += pruned as u64;
        self.model.stats.bisim_merged += merged as u64;
        self.model.telemetry.record_event(
            self.model.tick,
            LearningActionKind::QuotientMinimize,
            0,
            0.0,
        );
    }

    pub fn init_mode(&self) -> u8 {
        self.model.init_cal.init_q()
    }

    pub fn latched_slots(&self) -> usize {
        self.model.latches.active_len()
    }

    pub fn dormant_latches(&self) -> usize {
        self.model.latches.dormant_len()
    }

    pub fn active_latch_ids(&self) -> Vec<HypId> {
        self.model.latches.active_ids()
    }

    pub fn active_state_specs(&self) -> Vec<(HypId, StateSpec)> {
        self.model.latches.active_specs()
    }

    pub fn dormant_state_specs(&self) -> Vec<(HypId, StateSpec)> {
        self.model.latches.dormant_specs()
    }

    pub fn active_state_deps_valid(&self) -> bool {
        self.model.latches.deps_valid()
    }

    pub fn spatial_regime_count(&self) -> usize {
        self.model.regimes.total_regimes()
    }

    pub fn mode_bin_cont_perm(&self, q: usize, act: Option<u16>) -> Perm {
        self.model
            .slots
            .get(q)
            .map_or(Perm::Think, |s| s.perm_for(act))
    }

    pub fn set_verification_budget(&mut self, eval_budget: usize, adaptive: bool) {
        self.model.cfg.state_eval_budget = eval_budget;
        self.model.cfg.adaptive_verification_budget = adaptive;
    }

    pub fn set_verification_budget_horizon(
        &mut self,
        eval_budget: usize,
        adaptive: bool,
        fixed_horizon: u32,
    ) {
        self.model.cfg.state_eval_budget = eval_budget;
        self.model.cfg.adaptive_verification_budget = adaptive;
        self.model.cfg.fixed_verification_horizon = fixed_horizon;
    }

    pub fn set_state_features(
        &mut self,
        enable_prev_state: bool,
        enable_compound_think: bool,
        enable_dormant_constructive: bool,
    ) {
        self.model.cfg.enable_prev_state = enable_prev_state;
        self.model.cfg.enable_compound_think = enable_compound_think;
        self.model.cfg.enable_dormant_constructive = enable_dormant_constructive;
        self.model.latches.clear_shadows();
    }

    pub fn think_policy(&self) -> ThinkPolicy {
        self.model.cfg.think_policy
    }

    /// Update `Think`-budget nomination priority strictly non-destructively (zero shadow loss
    /// on repeated calls or policy alternation; governs all future shadow nominations/refills).
    pub fn set_think_policy(&mut self, policy: ThinkPolicy) {
        self.model.cfg.think_policy = policy;
    }

    /// Explicitly commit a `ThinkPolicy` pivot: sets `think_policy` and blindly releases only
    /// off-policy shadows (`is_dormant != wants_dormant`, zero `t_stat` filtering), keeping
    /// all on-policy shadows intact (strict no-op when the pool already matches `policy`).
    pub fn commit_think_policy(&mut self, policy: ThinkPolicy) {
        self.model.cfg.think_policy = policy;
        self.model.latches.drop_off_policy_shadows(policy);
    }

    /// Reseed the internal shadow-nomination PRNG (useful when launching independent task forks
    /// from a shared checkpoint so every fork does not share one frozen nomination shuffle).
    pub fn reseed_nom_rng(&mut self, seed: u64) {
        self.model.latches.reseed_nom_rng(seed);
    }

    pub fn reset_self_monitors(&mut self) {
        self.rt.dormant_trig_ema = 0.0;
        self.rt.obs_shift_ema = 0.0;
    }

    /// Read-only extraction of strictly observable internal cognitive statistics (zero oracle labels).
    pub fn internal_state_features(&self) -> InternalStateFeatures {
        let dorm = self.model.latches.dormant_len();
        let act = self.model.latches.active_len();
        let q = (self.rt.cur_q as usize).min(self.model.slots.len() - 1);
        let live_err_norm = if self.model.cfg.binary_target {
            (self.model.slots[q].active_brier() * 4.0).clamp(0.0, 1.0)
        } else {
            let sv = self.model.scale.recent_var().max(1e-24);
            let mse = self.model.slots[q].recent_cont_mse(self.model.cfg.num_actions, sv);
            (mse / sv).clamp(0.0, 4.0) / 4.0
        };
        let recent_revoke = self
            .model
            .last_revoke_tick
            .is_some_and(|t| self.model.tick.saturating_sub(t) <= 64);
        let (dormant_probe_traction, fresh_probe_traction) = self.model.latches.probe_traction();
        InternalStateFeatures {
            dormant_fill: (dorm as f64) / (LatchBank::dormant_max_cap() as f64),
            active_fill: (act as f64) / (MAX_LATCHES as f64),
            live_err_norm,
            dormant_trigger_rate: self.rt.dormant_trig_ema.clamp(0.0, 1.0),
            obs_shift_norm: self.rt.obs_shift_ema.clamp(0.0, 1.0),
            has_dormant: u8::from(dorm > 0),
            recent_revoke: u8::from(recent_revoke),
            dormant_probe_traction,
            fresh_probe_traction,
        }
    }

    pub fn coalition_count(&self) -> usize {
        self.model.coalitions.len()
    }

    pub fn effective_modes(&self) -> usize {
        self.model
            .coalitions
            .effective_modes(self.model.graph.len())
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

    pub fn spatial_regime_infos(&self) -> Vec<super::screen::SpatialRegimeInfo> {
        self.model.regimes.infos()
    }

    /// Snapshot ONLY the compact runtime cursor (`q`, latch values, `prev_cont`) for fast
    /// multi-step mental rollouts without cloning model weights or hypothesis libraries.
    pub fn snapshot_runtime(&self) -> super::RuntimeCursor {
        super::RuntimeCursor(self.rt.clone())
    }

    /// Restore a previously captured runtime cursor (`model_bytes()` untouched).
    pub fn restore_runtime(&mut self, cursor: &super::RuntimeCursor) {
        self.rt = cursor.0.clone();
    }

    /// Strictly read-only frozen step advancing ONLY the caller-supplied `RuntimeCursor`
    /// (bit-exact with `clone().step_frozen(...)` at ~400x lower allocation cost).
    pub fn step_frozen_with_cursor(
        &self,
        cursor: &mut super::RuntimeCursor,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        query_act: Option<u16>,
    ) -> super::RelationPred {
        self.step_rt(&mut cursor.0, cont, disc, prev_act, query_act, true)
    }

    /// Strictly read-only free-space base prediction (BEFORE discontinuous spatial-regime contact
    /// reflections), preserving pre-contact / pre-reset geometry while honoring `Perm::Think`.
    pub fn query_base(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        query_act: Option<u16>,
    ) -> super::RelationPred {
        let mut cur = self.snapshot_runtime();
        self.step_rt(&mut cur.0, cont, disc, prev_act, query_act, false)
    }

    /// Strictly read-only multi-step continuous mental rollout along an action sequence using
    /// a local `RuntimeCursor` (`self` is compile-time immutable).
    pub fn rollout_frozen(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        actions: &[u16],
    ) -> Vec<super::RelationPred> {
        self.rollout_inner(cont, disc, prev_act, actions, true)
    }

    /// Strictly read-only multi-step free-space mental rollout (omitting discontinuous contact jumps).
    pub fn rollout_base_frozen(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        actions: &[u16],
    ) -> Vec<super::RelationPred> {
        self.rollout_inner(cont, disc, prev_act, actions, false)
    }

    fn rollout_inner(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        actions: &[u16],
        include_regimes: bool,
    ) -> Vec<super::RelationPred> {
        let mut cur = self.snapshot_runtime();
        let mut state = cont.to_vec();
        let mut pa = prev_act;
        let mut out = Vec::with_capacity(actions.len());
        for &a in actions {
            let pred = self.step_rt(&mut cur.0, &state, disc, pa, Some(a), include_regimes);
            if pred.values.len() >= self.model.cfg.cont_dim
                && pred.values.iter().all(|v| v.is_finite())
            {
                state = pred.values[..self.model.cfg.cont_dim].to_vec();
            }
            pa = Some(a);
            out.push(pred);
        }
        out
    }

    /// Read-only query returning which promoted continuous-space regime symbol matches `(cont, disc, prev_act, query_act)`.
    pub fn active_spatial_regime(
        &self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        query_act: Option<u16>,
    ) -> Option<HypId> {
        let lvals = self.next_latches_ro(cont, disc, prev_act);
        let z = super::build_cont_z(cont, self.model.cfg.cont_dim, &lvals);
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
        if self.model.slots[nq as usize].perm_for(query_act) == Perm::Think {
            return None;
        }
        let base_vals = self.model.slots[nq as usize].predict_cont(&z, query_act, true);
        self.model
            .regimes
            .match_regime_id(nq as usize, &z, &dim_keys, &base_vals)
    }

    /// Read-only continuous relational distance `D(z) >= 0` for a learned quadratic concept.
    pub fn concept_distance(
        &self,
        id: HypId,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Option<f64> {
        let lvals = self.next_latches_ro(cont, disc, prev_act);
        let z = super::build_cont_z(cont, self.model.cfg.cont_dim, &lvals);
        let dim_keys = self.workspace_dim_keys();
        self.model.concepts.distance(id, &z, &dim_keys)
    }

    /// Read-only signed boundary margin (`0.0` inside, positive Euclidean distance outside)
    /// for any promoted geometric concept (`Halfspace`, `DiagBall`, `IsoBall`, `SubspaceQuad`).
    pub fn concept_margin(
        &self,
        id: HypId,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Option<f64> {
        let lvals = self.next_latches_ro(cont, disc, prev_act);
        let z = super::build_cont_z(cont, self.model.cfg.cont_dim, &lvals);
        let dim_keys = self.workspace_dim_keys();
        self.model.concepts.margin(id, &z, &dim_keys)
    }

    /// Read-only active pure-classification polarity flag (`true` if active concept is inverted).
    pub fn is_active_cls_inverted(&self, q: usize) -> bool {
        self.model
            .slots
            .get(q)
            .is_some_and(ModeSlot::is_active_cls_inverted)
    }

    /// Read-only inferred action-consequence delay depth (`0` if no `PrevAct`, `1` for `PrevAct`,
    /// `2` for `PrevState(PrevAct)`, etc.) derived directly from active compositional state nodes.
    pub fn inferred_action_delay(&self) -> usize {
        let specs = self.active_state_specs();
        let mut depth_of = std::collections::HashMap::<HypId, usize>::new();
        let mut max_d = 0usize;
        for (id, sp) in &specs {
            if sp.input == super::affine::StateInput::PrevAct {
                depth_of.insert(*id, 1);
                max_d = max_d.max(1);
            }
        }
        for _ in 0..specs.len() {
            let mut changed = false;
            for (id, sp) in &specs {
                if let super::affine::StateInput::PrevState(src) = sp.input
                    && let Some(&sd) = depth_of.get(&src)
                    && depth_of.get(id).copied().unwrap_or(0) < sd + 1
                {
                    depth_of.insert(*id, sd + 1);
                    max_d = max_d.max(sd + 1);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        max_d
    }

    /// Read-only continuous prediction permission for `(mode q, query_act)`.
    pub fn cont_perm_for(&self, q: usize, query_act: Option<u16>) -> Perm {
        self.model
            .slots
            .get(q)
            .map_or(Perm::Think, |s| s.perm_for(query_act))
    }

    /// Read-only copy of a promoted concept's frozen `GeoPredicate` definition (for audit & transfer).
    pub fn concept_predicate(&self, id: HypId) -> Option<super::metric::GeoPredicate> {
        self.model.concepts.get(id).cloned()
    }
}

pub(crate) fn update_symmetries_for(
    slots: &[ModeSlot],
    symmetries: &mut Vec<SymmetryHyp>,
    q: u8,
    cbits: &[(HypId, u8)],
    act: u16,
    y: f64,
    shadow_max_age: u32,
) {
    let a = act as usize;
    for sym in symmetries.iter_mut() {
        if sym.state_b != q {
            continue;
        }
        let sa = sym.state_a as usize;
        if sa >= slots.len() || a >= sym.perm.len() {
            continue;
        }
        let mapped = sym.perm[a];
        let p_sym = slots[sa].predict_bin_raw(cbits, Some(mapped));
        let p_id = slots[sa].predict_bin_raw(cbits, Some(act));
        let p_marg = (sym.base_sum + 1.0) / (sym.base_n as f64 + 2.0);
        let l_sym = (y - p_sym) * (y - p_sym);
        let l_id = (y - p_id) * (y - p_id);
        let l_marg = (y - p_marg) * (y - p_marg);
        sym.vs_marginal.record(l_sym, l_marg);
        sym.vs_identity.record(l_sym, l_id);
        sym.recent_adv.update(l_id - l_sym);
        sym.recent_marg_adv.update(l_marg - l_sym);
        sym.base_n += 1;
        sym.base_sum += y;
        if sym.perm_tier == Perm::Think {
            if sym.vs_marginal.wins(MIN_PROSP_N, REL_GAIN)
                && sym.vs_identity.wins(MIN_PROSP_N, REL_GAIN)
            {
                sym.perm_tier = Perm::Predict;
                sym.revoked = false;
                sym.recent_adv = ActionOutcomeStats::default();
                sym.recent_marg_adv = ActionOutcomeStats::default();
            }
        } else if sym.recent_adv.n_eff >= 12.0
            && (sym.recent_adv.mean < -0.05 || sym.recent_marg_adv.mean < -0.05)
        {
            sym.perm_tier = Perm::Think;
            sym.revoked = true;
            sym.vs_marginal = PrequentialTest::default();
            sym.vs_identity = PrequentialTest::default();
            sym.recent_adv = ActionOutcomeStats::default();
            sym.recent_marg_adv = ActionOutcomeStats::default();
        }
    }
    symmetries.retain(|s| {
        s.perm_tier != Perm::Think
            || (s.vs_marginal.n < shadow_max_age && !s.vs_marginal.clearly_loses(80))
    });
}
