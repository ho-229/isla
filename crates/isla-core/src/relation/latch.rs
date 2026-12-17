//! Finite-capacity reversible recurrent state bank (`LatchBank`) uniting:
//! - Compositional gated linear recurrent state nodes (`StateSpec`: `Assign` / `Accumulate`
//!   over `Raw`, `PrevState(HypId)`, and `Unit`) with synchronous simultaneous updates;
//! - Bounded cooperative `Perm::Think` 2-node compound shadows (`ShadowPlan::Compound`),
//!   including constructive reactivation of `dormant` state definitions preserving original `HypId`;
//! - Hard dependency-closure multi-victim replacement (`deploy == validate` across 1- and 2-node
//!   promotions, guaranteeing zero dangling `PrevState(HypId)` pointers);
//! - Cost-aware UCB + successive-elimination `VerificationBudget`.

use super::affine::{RlsAffine, StateInput, StateMode, StateSpec, StateTrigger, vec_mse};
use super::budget::{self, BudgetDecision, CandidateView, MAX_HORIZON};
use super::evidence::{Dep, DimKey, HypId, MIN_PROSP_N, Perm, PrequentialTest, REL_GAIN, Z_CRIT};
use super::telemetry::ThinkPolicy;
use super::use_site::RLS_RIDGE;
use crate::expr::next_u32;
use serde::{Deserialize, Serialize};
use std::ops::Range;

pub(crate) const MAX_LATCHES: usize = 4;
const MAX_DORMANT_LATCHES: usize = 12;
pub(crate) const MAX_LATCH_SHADOWS: usize = 24;
const REJECT_COOLDOWN_TICKS: u32 = 240;
/// Modest complexity/multiplicity z-margin for 2-node cooperative compound shadows.
const Z_COMPOUND: f64 = Z_CRIT + 0.25;

fn default_one() -> usize {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LatchHyp {
    id: HypId,
    version: u32,
    spec: StateSpec,
    #[serde(default = "default_one")]
    width: usize,
    perm: Perm,
    #[serde(default)]
    last_useful_tick: u64,
}

/// Candidate state plan evaluated atomically by a `StateShadow`:
/// either a single state node (`Single`) or a bounded 2-node cooperative chain (`Compound`)
/// where `first` supplies a `Perm::Think` intermediate state (fresh or constructively reactivated
/// from `dormant`, preserving its original `HypId`) and `second` reads `first`'s previous-tick value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum ShadowPlan {
    Single(StateSpec),
    Compound {
        first: StateSpec,
        dormant_first_id: Option<HypId>,
        second_trigger: StateTrigger,
    },
}

impl ShadowPlan {
    pub(crate) fn node_count(self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Compound { .. } => 2,
        }
    }

    pub(crate) fn is_compound(self) -> bool {
        matches!(self, Self::Compound { .. })
    }

    fn depends_on_active(self, id: HypId) -> bool {
        match self {
            Self::Single(sp) => sp.depends_on_state(id),
            Self::Compound { first, .. } => first.depends_on_state(id),
        }
    }

    fn same_structure(self, other: Self) -> bool {
        match (self, other) {
            (Self::Single(a), Self::Single(b)) => a == b,
            (
                Self::Compound {
                    first: f1,
                    second_trigger: t1,
                    ..
                },
                Self::Compound {
                    first: f2,
                    second_trigger: t2,
                    ..
                },
            ) => f1 == f2 && t1 == t2,
            _ => false,
        }
    }

    fn mdl_rank(self) -> u8 {
        match self {
            Self::Single(sp) => sp.mdl_rank(),
            Self::Compound {
                dormant_first_id: Some(_),
                ..
            } => 6,
            Self::Compound {
                dormant_first_id: None,
                ..
            } => 7,
        }
    }
}

/// Pre-action snapshot of one shadow candidate's runtime values (for delayed-reward control).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ShadowSnapshot {
    pub(crate) plan: ShadowPlan,
    pub(crate) val1: Vec<f64>,
    pub(crate) val2: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StateShadow {
    plan: ShadowPlan,
    /// Sorted active indices to archive on promotion (`len == (active.len() + nodes) - MAX_LATCHES`).
    #[serde(default)]
    victims: Vec<usize>,
    deps: Vec<Dep>,
    cand: Vec<RlsAffine>,
    base: Vec<RlsAffine>,
    act_slots: usize,
    vs_base: PrequentialTest,
    vs_main: PrequentialTest,
    #[serde(default)]
    age: u32,
    val1: Vec<f64>,
    #[serde(default)]
    val2: Vec<f64>,
    has_val1: bool,
    #[serde(default)]
    saw_multi_trigger: bool,
    /// True iff a compound shadow's `second` node actually fired after `first` held a trigger value.
    #[serde(default)]
    saw_second_fired: bool,
}

/// Outcome of a promoted state-node shadow (1-node or 2-node compound, append or exact replacement).
pub(crate) struct LatchPromotion {
    pub(crate) is_reactivated: bool,
    pub(crate) is_compound: bool,
    pub(crate) is_dormant_constructive: bool,
    pub(crate) is_swap: bool,
    /// Archived `(latch_col_range, hyp_id)` pairs in ascending original-index order.
    pub(crate) evicted: Vec<(Range<usize>, HypId)>,
    pub(crate) initial_vals: Vec<f64>,
    pub(crate) cand: Vec<RlsAffine>,
    pub(crate) act_slots: usize,
}

/// Per-step evaluation accounting and optional promotion produced by `LatchBank::step_shadows`.
pub(crate) struct StepShadowOutcome {
    pub(crate) evals: u64,
    pub(crate) early_drops: u64,
    pub(crate) promotion: Option<LatchPromotion>,
}

/// Reversible finite-capacity compositional recurrent state bank (`Active <-> Dormant -> Evict`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct LatchBank {
    active: Vec<LatchHyp>,
    #[serde(default)]
    dormant: Vec<LatchHyp>,
    shadows: Vec<StateShadow>,
    #[serde(default)]
    recent_rejected: Vec<(ShadowPlan, u32)>,
    #[serde(default)]
    rr_cursor: usize,
    #[serde(default)]
    family_cursor: usize,
    #[serde(default)]
    nom_rng: u64,
}

impl LatchBank {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            nom_rng: seed ^ 0x51a7_c41b,
            ..Self::default()
        }
    }
    pub(crate) fn active_len(&self) -> usize {
        self.active.len()
    }

    /// Total workspace columns occupied by active state nodes (scalar = 1, `PrevAct` = `num_actions`).
    pub(crate) fn active_col_count(&self) -> usize {
        self.active.iter().map(|l| l.width.max(1)).sum()
    }

    pub(crate) fn active_col_ranges(&self) -> Vec<Range<usize>> {
        let mut ranges = Vec::with_capacity(self.active.len());
        let mut off = 0usize;
        for l in &self.active {
            let w = l.width.max(1);
            ranges.push(off..(off + w));
            off += w;
        }
        ranges
    }

    fn spec_width(&self, spec: StateSpec, num_actions: usize) -> usize {
        match spec.input {
            StateInput::PrevAct => num_actions.max(1),
            StateInput::PrevState(src) => self
                .active
                .iter()
                .find(|l| l.id == src)
                .map_or(1, |l| l.width.max(1)),
            StateInput::Raw(_) | StateInput::PrevRaw(_) | StateInput::Unit => 1,
        }
    }

    fn plan_node_widths(&self, plan: ShadowPlan, num_actions: usize) -> (usize, usize) {
        match plan {
            ShadowPlan::Single(sp) => (self.spec_width(sp, num_actions), 0),
            ShadowPlan::Compound { first, .. } => {
                let w = self.spec_width(first, num_actions);
                (w, w)
            }
        }
    }

    pub(crate) fn dormant_len(&self) -> usize {
        self.dormant.len()
    }

    pub(crate) fn dormant_max_cap() -> usize {
        MAX_DORMANT_LATCHES
    }

    pub(crate) fn any_dormant_matches(&self, disc: &[u8]) -> bool {
        self.dormant.iter().any(|d| d.spec.matches(disc))
    }

    pub(crate) fn shadow_len(&self) -> usize {
        self.shadows.len()
    }

    pub(crate) fn shadows_empty(&self) -> bool {
        self.shadows.is_empty()
    }

    pub(crate) fn clear_shadows(&mut self) {
        self.shadows.clear();
    }

    fn is_dormant_plan(&self, plan: ShadowPlan) -> bool {
        match plan {
            ShadowPlan::Single(sp) => self.dormant.iter().any(|d| d.spec == sp),
            ShadowPlan::Compound {
                first,
                dormant_first_id,
                ..
            } => dormant_first_id.is_some() || self.dormant.iter().any(|d| d.spec == first),
        }
    }

    /// Strictly blind, zero-threshold off-policy shadow release: when an agent explicitly
    /// commits a `ThinkPolicy`, drop all shadows belonging to the opposite family without
    /// inspecting their `t_stat`, so wrong pivots pay the full real compute/accuracy cost
    /// (zero hidden metacognitive filtering inside `LatchBank`; no-op when the pool already
    /// matches `new_policy`).
    pub(crate) fn drop_off_policy_shadows(&mut self, new_policy: ThinkPolicy) {
        let wants_dormant = new_policy == ThinkPolicy::ReuseFirst;
        let dormant = &self.dormant;
        self.shadows.retain(|ls| {
            let is_dorm = match ls.plan {
                ShadowPlan::Single(sp) => dormant.iter().any(|d| d.spec == sp),
                ShadowPlan::Compound {
                    first,
                    dormant_first_id,
                    ..
                } => dormant_first_id.is_some() || dormant.iter().any(|d| d.spec == first),
            };
            is_dorm == wants_dormant
        });
    }

    /// Read-only summary of live prequential traction in the active `Think` shadow pool:
    /// returns `(dormant_probe_traction, fresh_probe_traction)` in `[0, 1]` from already-billed
    /// prospective evaluations (`n >= 4`), using confidence-shrunk relative MSE reduction
    /// `clamp(rel_reduction, 0, 1) * (t / (t + 2))` to avoid small-sample Student-t tail noise.
    pub(crate) fn probe_traction(&self) -> (f64, f64) {
        let (mut dorm_best, mut fresh_best) = (0.0f64, 0.0f64);
        for ls in &self.shadows {
            if ls.vs_base.n < 4 {
                continue;
            }
            let t = ls.vs_base.t_stat();
            if !t.is_finite() || t <= 0.0 {
                continue;
            }
            let rel = ls.vs_base.rel_reduction().clamp(0.0, 1.0);
            let score = (rel * (t / (t + 2.0))).clamp(0.0, 1.0);
            if self.is_dormant_plan(ls.plan) {
                dorm_best = dorm_best.max(score);
            } else {
                fresh_best = fresh_best.max(score);
            }
        }
        (dorm_best, fresh_best)
    }

    pub(crate) fn reseed_nom_rng(&mut self, seed: u64) {
        self.nom_rng = seed ^ 0x51a7_c0de_10u64;
        self.family_cursor = (seed as usize) % 5;
    }

    pub(crate) fn clear_rejected_cooldowns(&mut self) {
        self.recent_rejected.clear();
    }

    pub(crate) fn active_ids(&self) -> Vec<HypId> {
        self.active.iter().map(|l| l.id).collect()
    }

    pub(crate) fn active_specs(&self) -> Vec<(HypId, StateSpec)> {
        self.active.iter().map(|l| (l.id, l.spec)).collect()
    }

    pub(crate) fn dormant_specs(&self) -> Vec<(HypId, StateSpec)> {
        self.dormant.iter().map(|l| (l.id, l.spec)).collect()
    }

    /// Hard invariant: every active `PrevState(src)` node must reference a distinct live active node.
    pub(crate) fn deps_valid(&self) -> bool {
        self.active.iter().all(|lh| match lh.spec.input {
            StateInput::PrevState(src) => {
                src != lh.id && self.active.iter().any(|other| other.id == src)
            }
            _ => true,
        })
    }

    pub(crate) fn deps(&self) -> Vec<Dep> {
        self.active
            .iter()
            .map(|l| Dep {
                id: l.id,
                version: l.version,
            })
            .collect()
    }

    pub(crate) fn workspace_dim_keys(&self, cont_dim: usize) -> Vec<DimKey> {
        let mut keys = Vec::with_capacity(cont_dim + self.active_col_count());
        for j in 0..cont_dim {
            keys.push(DimKey::Raw(j));
        }
        for l in &self.active {
            let w = l.width.max(1);
            if w == 1 {
                keys.push(DimKey::Latch(l.id));
            } else {
                for k in 0..w {
                    keys.push(DimKey::LatchCol(l.id, k as u16));
                }
            }
        }
        keys
    }

    /// Read-only synchronous state transition (bit-exact with `advance_vals`).
    pub(crate) fn next_vals_ro(
        &self,
        cur: &[f64],
        cont: &[f64],
        prev_cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Vec<f64> {
        let ids = self.active_ids();
        let ranges = self.active_col_ranges();
        let mut out = cur.to_vec();
        for (i, lh) in self.active.iter().enumerate() {
            let r = ranges[i].clone();
            if r.end <= out.len() {
                let next = lh.spec.eval_step_vec(
                    &cur[r.clone()],
                    cont,
                    prev_cont,
                    disc,
                    prev_act,
                    &ids,
                    &ranges,
                    cur,
                );
                out[r].copy_from_slice(&next);
            }
        }
        out
    }

    /// Synchronous state transition updating `cur` in place and returning the pre-tick snapshot
    /// so shadows reading `PrevState(HypId)` see the exact same pre-tick state as active nodes.
    pub(crate) fn advance_vals(
        &self,
        cur: &mut [f64],
        cont: &[f64],
        prev_cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
    ) -> Vec<f64> {
        let prev = cur.to_vec();
        let ids = self.active_ids();
        let ranges = self.active_col_ranges();
        for (i, lh) in self.active.iter().enumerate() {
            let r = ranges[i].clone();
            if r.end <= cur.len() {
                let next = lh.spec.eval_step_vec(
                    &prev[r.clone()],
                    cont,
                    prev_cont,
                    disc,
                    prev_act,
                    &ids,
                    &ranges,
                    &prev,
                );
                cur[r].copy_from_slice(&next);
            }
        }
        prev
    }

    pub(crate) fn advance_shadows(
        &mut self,
        cont: &[f64],
        prev_cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        prev_active: &[f64],
    ) {
        let ids = self.active_ids();
        let ranges = self.active_col_ranges();
        for ls in &mut self.shadows {
            match ls.plan {
                ShadowPlan::Single(spec) => {
                    if spec.matches(disc) {
                        if ls.has_val1 {
                            ls.saw_multi_trigger = true;
                        }
                        ls.has_val1 = true;
                    }
                    ls.val1 = spec.eval_step_vec(
                        &ls.val1,
                        cont,
                        prev_cont,
                        disc,
                        prev_act,
                        &ids,
                        &ranges,
                        prev_active,
                    );
                }
                ShadowPlan::Compound {
                    first,
                    second_trigger,
                    ..
                } => {
                    let prev_v1 = ls.val1.clone();
                    let prev_had_val1 = ls.has_val1;
                    if first.matches(disc) {
                        if ls.has_val1 {
                            ls.saw_multi_trigger = true;
                        }
                        ls.has_val1 = true;
                    }
                    ls.val1 = first.eval_step_vec(
                        &prev_v1,
                        cont,
                        prev_cont,
                        disc,
                        prev_act,
                        &ids,
                        &ranges,
                        prev_active,
                    );
                    if second_trigger.matches(disc) {
                        ls.val2 = prev_v1;
                        if prev_had_val1 {
                            ls.saw_second_fired = true;
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn reset_shadow_vals(&mut self) {
        for ls in &mut self.shadows {
            ls.val1.fill(0.0);
            ls.val2.fill(0.0);
            ls.has_val1 = false;
        }
    }

    pub(crate) fn snapshot_shadow_vals(&self) -> Vec<ShadowSnapshot> {
        self.shadows
            .iter()
            .map(|ls| ShadowSnapshot {
                plan: ls.plan,
                val1: ls.val1.clone(),
                val2: ls.val2.clone(),
            })
            .collect()
    }

    pub(crate) fn purge_stale(&mut self, ns: usize, live_deps: &[Dep]) {
        let active = &self.active;
        let dormant = &self.dormant;
        self.shadows.retain(|ls| {
            ls.cand.len() == ns * ls.act_slots
                && victims_valid_for(active, &ls.victims, ls.plan)
                && match ls.plan {
                    ShadowPlan::Compound {
                        dormant_first_id: Some(did),
                        ..
                    } => dormant.iter().any(|d| d.id == did),
                    _ => true,
                }
                && ls.deps.iter().all(|dep| live_deps.contains(dep))
        });
    }

    pub(crate) fn refresh_usefulness<F>(&mut self, tick: u64, mut is_useful: F)
    where
        F: FnMut(usize, HypId) -> bool,
    {
        for (i, lh) in self.active.iter_mut().enumerate() {
            if is_useful(i, lh.id) {
                lh.last_useful_tick = tick;
            }
        }
    }

    /// Evaluate shadows within `eval_budget` units via `VerificationBudget`, enforcing exact
    /// `deploy == validate` competition (including 2-node compound shadows and hard dependency
    /// closure) and pure successive elimination.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_shadows(
        &mut self,
        z: &[f64],
        q: usize,
        ns: usize,
        cont_dim: usize,
        binary: bool,
        shadow_vals: &[ShadowSnapshot],
        act: Option<u16>,
        tgt: &[f64],
        main_loss: f64,
        min_base: f64,
        tick: u64,
        eval_budget: usize,
        adaptive_budget: bool,
        fixed_horizon: u32,
        next_id: &mut u32,
    ) -> StepShadowOutcome {
        self.recent_rejected.retain_mut(|(_, rem)| {
            if *rem > 1 {
                *rem -= 1;
                true
            } else {
                false
            }
        });

        let expected_in = cont_dim + self.active_col_count();
        if z.len() != expected_in || self.shadows.is_empty() {
            return StepShadowOutcome {
                evals: 0,
                early_drops: 0,
                promotion: None,
            };
        }
        let active_ranges = self.active_col_ranges();

        let mut views = Vec::with_capacity(self.shadows.len());
        for (i, ls) in self.shadows.iter().enumerate() {
            let a_idx = act.map_or(0, usize::from).min(ls.act_slots - 1);
            let slot_idx = q * ls.act_slots + a_idx;
            if ls.cand.len() == ns * ls.act_slots
                && slot_idx < ls.cand.len()
                && victims_valid_for(&self.active, &ls.victims, ls.plan)
            {
                views.push(CandidateView {
                    idx: i,
                    n_evals: ls.vs_base.n,
                    ucb_rel: ls.vs_base.ucb_rel(2.0, min_base),
                    cost: ls.plan.node_count(),
                });
            }
        }
        let selected =
            budget::select_eval_indices(&views, eval_budget, adaptive_budget, &mut self.rr_cursor);

        // Winner tuple: `(idx, rel_gain, is_compound, is_dormant, mdl_rank)`.
        let mut winner: Option<(usize, f64, bool, bool, u8)> = None;
        let mut evals = 0u64;
        for &i in &selected {
            let ls = &mut self.shadows[i];
            let a_idx = act.map_or(0, usize::from).min(ls.act_slots - 1);
            let slot_idx = q * ls.act_slots + a_idx;
            evals += ls.plan.node_count() as u64;
            let (v1, v2) = shadow_vals
                .iter()
                .find(|s| s.plan.same_structure(ls.plan))
                .map_or((ls.val1.as_slice(), ls.val2.as_slice()), |s| {
                    (s.val1.as_slice(), s.val2.as_slice())
                });
            let z_cand = build_cand_z(z, cont_dim, &active_ranges, &ls.victims, ls.plan, v1, v2);
            let cp = ls.cand[slot_idx].predict(&z_cand);
            let bp = ls.base[slot_idx].predict(z);
            let (cl, bl) = if binary {
                let y = tgt[0];
                let pc = cp[0].clamp(0.0, 1.0);
                let pb = bp[0].clamp(0.0, 1.0);
                ((y - pc) * (y - pc), (y - pb) * (y - pb))
            } else {
                (vec_mse(&cp, tgt), vec_mse(&bp, tgt))
            };
            // Record strictly prequential losses once RLS transitions from scalar-mean fallback
            // to linear prediction (`n >= z_cand.len() + 3`).
            if ls.cand[slot_idx].n >= (z_cand.len() as u64 + 3) {
                ls.vs_base.record(cl, bl);
                ls.vs_main.record(cl, main_loss);
            }
            ls.cand[slot_idx].update(&z_cand, tgt);
            ls.base[slot_idx].update(z, tgt);
            ls.age = ls.age.saturating_add(1);

            let is_comp = ls.plan.is_compound();
            let z_req = if is_comp { Z_COMPOUND } else { Z_CRIT };
            // Identifiability guard: a 2-node compound chain must have actually fired its
            // second node on a previously captured first-node value before claiming promotion.
            let ident_ok = !is_comp || ls.saw_second_fired;
            if ident_ok
                && ls.vs_base.wins_z(MIN_PROSP_N, REL_GAIN, z_req, min_base)
                && ls.vs_main.wins_z(MIN_PROSP_N, REL_GAIN, z_req, min_base)
            {
                let rel = ls.vs_base.rel_reduction();
                let is_dorm = match ls.plan {
                    ShadowPlan::Single(sp) => self.dormant.iter().any(|d| d.spec == sp),
                    ShadowPlan::Compound {
                        first,
                        dormant_first_id,
                        ..
                    } => dormant_first_id.is_some() || self.dormant.iter().any(|d| d.spec == first),
                };
                let rank = ls.plan.mdl_rank();
                let better = match winner {
                    None => true,
                    Some((_, br, bc, bd, brank)) => {
                        if is_comp != bc {
                            // A 2-node Compound must beat a simultaneously winning Single by >=2%.
                            if is_comp {
                                rel > br + 0.02
                            } else {
                                rel + 0.02 >= br
                            }
                        } else if (rel - br).abs() > 1e-3 {
                            rel > br
                        } else if is_dorm != bd {
                            is_dorm
                        } else {
                            rank < brank
                        }
                    }
                };
                if better {
                    winner = Some((i, rel, is_comp, is_dorm, rank));
                }
            }
        }

        if let Some((idx, _, _, _, _)) = winner {
            let chosen = self.shadows.remove(idx);
            if victims_valid_for(&self.active, &chosen.victims, chosen.plan) {
                let promo = self.promote_shadow(chosen, tick, next_id);
                return StepShadowOutcome {
                    evals,
                    early_drops: 0,
                    promotion: Some(promo),
                };
            }
        }

        // Pure successive elimination via `VerificationBudget`.
        let mut early_drops = 0u64;
        let mut rejected_plans = Vec::new();
        let active = &self.active;
        self.shadows.retain(|ls| {
            let cells = ns * ls.act_slots;
            if ls.cand.len() != cells || !victims_valid_for(active, &ls.victims, ls.plan) {
                return false;
            }
            if ls.age >= MAX_HORIZON.saturating_mul(2) {
                rejected_plans.push(ls.plan);
                return false;
            }
            match budget::decide_lifecycle(
                &ls.vs_base,
                cells,
                min_base,
                adaptive_budget,
                fixed_horizon,
            ) {
                BudgetDecision::Keep => true,
                BudgetDecision::DropEarly => {
                    early_drops += 1;
                    rejected_plans.push(ls.plan);
                    false
                }
                BudgetDecision::DropHorizon => {
                    rejected_plans.push(ls.plan);
                    false
                }
            }
        });
        for plan in rejected_plans {
            if !self
                .recent_rejected
                .iter()
                .any(|(p, _)| p.same_structure(plan))
            {
                if self.recent_rejected.len() >= 128 {
                    self.recent_rejected.remove(0);
                }
                self.recent_rejected.push((plan, REJECT_COOLDOWN_TICKS));
            }
        }
        StepShadowOutcome {
            evals,
            early_drops,
            promotion: None,
        }
    }

    fn promote_shadow(
        &mut self,
        chosen: StateShadow,
        tick: u64,
        next_id: &mut u32,
    ) -> LatchPromotion {
        let ranges = self.active_col_ranges();
        let mut sorted_victims = chosen.victims.clone();
        sorted_victims.sort_unstable();
        let mut evicted_desc = Vec::with_capacity(sorted_victims.len());
        for &v in sorted_victims.iter().rev() {
            if v < self.active.len() {
                let (_, vid) = self.archive_victim(v);
                evicted_desc.push((ranges[v].clone(), vid));
            }
        }
        evicted_desc.reverse();
        let is_swap = !evicted_desc.is_empty();
        let w1 = chosen.val1.len().max(1);
        let w2 = chosen.val2.len().max(1);

        let (is_reactivated, is_compound, is_dormant_constructive, initial_vals) = match chosen.plan
        {
            ShadowPlan::Single(mut spec) => {
                // Occam identifiability canonicalization: never promote `Accumulate(Raw)` from
                // single-trigger data where it was observationally identical to `Assign(Raw)`.
                if spec.mode == StateMode::Accumulate
                    && matches!(spec.input, StateInput::Raw(_))
                    && !chosen.saw_multi_trigger
                {
                    spec.mode = StateMode::Assign;
                }
                let (node, react) = self.activate_or_create(spec, w1, None, tick, next_id);
                self.active.push(node);
                (react, false, false, chosen.val1)
            }
            ShadowPlan::Compound {
                mut first,
                dormant_first_id,
                second_trigger,
            } => {
                if first.mode == StateMode::Accumulate
                    && matches!(first.input, StateInput::Raw(_))
                    && !chosen.saw_multi_trigger
                {
                    first.mode = StateMode::Assign;
                }
                let (first_node, react) =
                    self.activate_or_create(first, w1, dormant_first_id, tick, next_id);
                let first_id = first_node.id;
                *next_id += 1;
                let second_node = LatchHyp {
                    id: HypId(*next_id),
                    version: 1,
                    spec: StateSpec {
                        trigger: second_trigger,
                        input: StateInput::PrevState(first_id),
                        mode: StateMode::Assign,
                    },
                    width: w2,
                    perm: Perm::Predict,
                    last_useful_tick: tick,
                };
                self.active.push(first_node);
                self.active.push(second_node);
                let mut init = chosen.val1;
                init.extend_from_slice(&chosen.val2);
                (react, true, react, init)
            }
        };

        debug_assert!(self.active.len() <= MAX_LATCHES);
        debug_assert!(self.deps_valid());
        self.shadows.clear();
        self.recent_rejected.clear();
        LatchPromotion {
            is_reactivated,
            is_compound,
            is_dormant_constructive,
            is_swap,
            evicted: evicted_desc,
            initial_vals,
            cand: chosen.cand,
            act_slots: chosen.act_slots,
        }
    }

    fn activate_or_create(
        &mut self,
        spec: StateSpec,
        width: usize,
        prefer_id: Option<HypId>,
        tick: u64,
        next_id: &mut u32,
    ) -> (LatchHyp, bool) {
        let pos = prefer_id
            .and_then(|pid| self.dormant.iter().position(|d| d.id == pid))
            .or_else(|| self.dormant.iter().position(|d| d.spec == spec));
        if let Some(p) = pos {
            let mut old = self.dormant.remove(p);
            old.version = old.version.saturating_add(1);
            old.width = width.max(1);
            old.perm = Perm::Predict;
            old.last_useful_tick = tick;
            (old, true)
        } else {
            *next_id += 1;
            (
                LatchHyp {
                    id: HypId(*next_id),
                    version: 1,
                    spec,
                    width: width.max(1),
                    perm: Perm::Predict,
                    last_useful_tick: tick,
                },
                false,
            )
        }
    }

    fn archive_victim(&mut self, victim_idx: usize) -> (usize, HypId) {
        let victim = self.active.remove(victim_idx);
        let vid = victim.id;
        // Dormant library referential-integrity invariant: only self-contained state
        // definitions (`Raw`/`Unit`, zero dangling `PrevState(HypId)` pointers) may occupy
        // finite `dormant` capacity, preventing orphaned zombie clogging over lifelong streams.
        if !matches!(victim.spec.input, StateInput::PrevState(_)) {
            if self.dormant.len() >= MAX_DORMANT_LATCHES
                && let Some((ev_pos, _)) = self
                    .dormant
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, d)| d.last_useful_tick)
            {
                self.dormant.remove(ev_pos);
            }
            self.dormant.push(victim);
        }
        (victim_idx, vid)
    }

    /// Select an optimal dependency-safe victim subset of size `need` for candidate `plan`.
    /// Hard-forbids evicting any active node referenced by `plan` OR by any surviving active node.
    fn pick_victims_for(
        &self,
        need: usize,
        plan: ShadowPlan,
        scores: &[(bool, f64)],
    ) -> Option<Vec<usize>> {
        if need == 0 {
            return Some(Vec::new());
        }
        let n = self.active.len();
        if need > n || need > 2 {
            return None;
        }
        let subset_key = |sub: &[usize]| -> (usize, f64, u64) {
            let mut n_conc = 0usize;
            let mut sum_imp = 0.0f64;
            let mut max_tick = 0u64;
            for &i in sub {
                if scores[i].0 {
                    n_conc += 1;
                }
                sum_imp += scores[i].1;
                max_tick = max_tick.max(self.active[i].last_useful_tick);
            }
            (n_conc, sum_imp, max_tick)
        };
        let is_better = |k: (usize, f64, u64), bk: (usize, f64, u64)| -> bool {
            k.0 < bk.0
                || (k.0 == bk.0
                    && (k.1 + 1e-6 < bk.1 || ((k.1 - bk.1).abs() <= 1e-6 && k.2 < bk.2)))
        };

        let mut best: Option<(Vec<usize>, (usize, f64, u64))> = None;
        if need == 1 {
            for i in 0..n {
                let sub = [i];
                if !victims_valid_for(&self.active, &sub, plan) {
                    continue;
                }
                let k = subset_key(&sub);
                if best.as_ref().is_none_or(|(_, bk)| is_better(k, *bk)) {
                    best = Some((vec![i], k));
                }
            }
        } else {
            for i in 0..n {
                for j in (i + 1)..n {
                    let sub = [i, j];
                    if !victims_valid_for(&self.active, &sub, plan) {
                        continue;
                    }
                    let k = subset_key(&sub);
                    if best.as_ref().is_none_or(|(_, bk)| is_better(k, *bk)) {
                        best = Some((vec![i, j], k));
                    }
                }
            }
        }
        best.map(|(v, _)| v)
    }

    fn plan_available(&self, plan: ShadowPlan) -> bool {
        match plan {
            ShadowPlan::Single(sp) => {
                if let StateInput::PrevState(src_id) = sp.input
                    && !self.active.iter().any(|l| l.id == src_id)
                {
                    return false;
                }
                if self.active.iter().any(|l| l.spec == sp) {
                    return false;
                }
            }
            ShadowPlan::Compound {
                first,
                dormant_first_id,
                ..
            } => {
                if let StateInput::PrevState(src_id) = first.input
                    && !self.active.iter().any(|l| l.id == src_id)
                {
                    return false;
                }
                if self.active.iter().any(|l| l.spec == first) {
                    return false;
                }
                if let Some(did) = dormant_first_id
                    && !self.dormant.iter().any(|d| d.id == did)
                {
                    return false;
                }
            }
        }
        !self.shadows.iter().any(|s| s.plan.same_structure(plan))
            && !self
                .recent_rejected
                .iter()
                .any(|(p, _)| p.same_structure(plan))
    }

    /// Nominate dormant specs (direct + constructive compound), then balanced stratified single
    /// and compound candidates. Each candidate independently picks a hard dependency-safe victim
    /// subset matching its exact deployed footprint (`deploy == validate`).
    /// Returns the number of candidates skipped due to hard dependency protection.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nominate<V>(
        &mut self,
        cont_dim: usize,
        disc_dim: usize,
        out_dim: usize,
        ns: usize,
        num_actions: usize,
        act_slots: usize,
        binary: bool,
        deps: &[Dep],
        enable_recurrent: bool,
        enable_prev_state: bool,
        enable_compound_think: bool,
        enable_dormant_constructive: bool,
        think_policy: ThinkPolicy,
        victim_score: V,
    ) -> u64
    where
        V: Fn(usize, HypId) -> (bool, f64),
    {
        let avail = MAX_LATCH_SHADOWS.saturating_sub(self.shadows.len());
        if avail == 0 {
            return 0;
        }
        let scores: Vec<(bool, f64)> = self
            .active
            .iter()
            .enumerate()
            .map(|(i, lh)| victim_score(i, lh.id))
            .collect();
        let allow_prev = enable_recurrent && enable_prev_state;
        let allow_comp = allow_prev && enable_compound_think;

        let mut priority_plans: Vec<ShadowPlan> = Vec::new();
        for dl in &self.dormant {
            let sp = dl.spec;
            let allowed_single = (enable_recurrent
                || (sp.mode == StateMode::Assign
                    && matches!(
                        sp.input,
                        StateInput::Raw(_) | StateInput::PrevRaw(_) | StateInput::PrevAct
                    )))
                && (enable_prev_state || !matches!(sp.input, StateInput::PrevState(_)));
            if allowed_single {
                let p = ShadowPlan::Single(sp);
                if self.plan_available(p) && !contains_plan(&priority_plans, p) {
                    priority_plans.push(p);
                }
            }
            if allow_comp && enable_dormant_constructive {
                let p = ShadowPlan::Compound {
                    first: sp,
                    dormant_first_id: Some(dl.id),
                    second_trigger: sp.trigger,
                };
                if self.plan_available(p) && !contains_plan(&priority_plans, p) {
                    priority_plans.push(p);
                }
            }
        }

        let mut triggers: Vec<StateTrigger> = Vec::with_capacity(disc_dim * 2 + 1);
        for d in 0..disc_dim {
            for pol in 0..=1u8 {
                triggers.push(StateTrigger::Disc {
                    idx: d,
                    polarity: pol,
                });
            }
        }
        if disc_dim == 0 || (num_actions > 0 && !binary) {
            triggers.push(StateTrigger::EveryStep);
        }

        let mut q_assign_raw = Vec::new();
        let mut q_accum_raw = Vec::new();
        let mut q_accum_unit = Vec::new();
        let mut q_prev_state = Vec::new();
        let mut q_compound = Vec::new();
        for &trig in &triggers {
            if trig == StateTrigger::EveryStep && num_actions > 0 {
                let s_pa = StateSpec::every_step(StateInput::PrevAct, StateMode::Assign);
                let p_pa = ShadowPlan::Single(s_pa);
                if self.plan_available(p_pa) && !contains_plan(&priority_plans, p_pa) {
                    q_assign_raw.push(p_pa);
                }
                if allow_comp && !self.dormant.iter().any(|dl| dl.spec == s_pa) {
                    let p_comp = ShadowPlan::Compound {
                        first: s_pa,
                        dormant_first_id: None,
                        second_trigger: StateTrigger::EveryStep,
                    };
                    if self.plan_available(p_comp) && !contains_plan(&priority_plans, p_comp) {
                        q_compound.push(p_comp);
                    }
                }
            }
            for c in 0..cont_dim {
                // On `EveryStep`, `Assign(Raw(c))` would duplicate live `cont[c]` already in `z_t`;
                // use 1-slot `PrevRaw(c)` (`x_{t-1}`) instead, while keeping `Disc` latches on `Raw(c)`.
                // When explicit discrete triggers exist (`disc_dim > 0`), queue `EveryStep + PrevRaw`
                // behind discrete-cue triggers so episodic cue-latches are not crowded out.
                let is_every = trig == StateTrigger::EveryStep;
                let assign_input = if is_every {
                    StateInput::PrevRaw(c)
                } else {
                    StateInput::Raw(c)
                };
                let s_asgn = StateSpec {
                    trigger: trig,
                    input: assign_input,
                    mode: StateMode::Assign,
                };
                let p_asgn = ShadowPlan::Single(s_asgn);
                if self.plan_available(p_asgn) && !contains_plan(&priority_plans, p_asgn) {
                    if is_every && disc_dim > 0 {
                        q_prev_state.push(p_asgn);
                    } else {
                        q_assign_raw.push(p_asgn);
                    }
                }
                if enable_recurrent {
                    let s_acc = StateSpec {
                        trigger: trig,
                        input: StateInput::Raw(c),
                        mode: StateMode::Accumulate,
                    };
                    let p_acc = ShadowPlan::Single(s_acc);
                    if self.plan_available(p_acc) && !contains_plan(&priority_plans, p_acc) {
                        q_accum_raw.push(p_acc);
                    }
                }
                if allow_comp {
                    let is_dorm = self.dormant.iter().any(|dl| dl.spec == s_asgn);
                    if !is_dorm {
                        let p_comp = ShadowPlan::Compound {
                            first: s_asgn,
                            dormant_first_id: None,
                            second_trigger: trig,
                        };
                        if self.plan_available(p_comp) && !contains_plan(&priority_plans, p_comp) {
                            q_compound.push(p_comp);
                        }
                    }
                }
            }
            if enable_recurrent {
                let s_unit = StateSpec {
                    trigger: trig,
                    input: StateInput::Unit,
                    mode: StateMode::Accumulate,
                };
                let p_unit = ShadowPlan::Single(s_unit);
                if self.plan_available(p_unit) && !contains_plan(&priority_plans, p_unit) {
                    q_accum_unit.push(p_unit);
                }
            }
            if allow_prev {
                for lh in &self.active {
                    let s_prev = StateSpec {
                        trigger: trig,
                        input: StateInput::PrevState(lh.id),
                        mode: StateMode::Assign,
                    };
                    let p_prev = ShadowPlan::Single(s_prev);
                    if self.plan_available(p_prev) && !contains_plan(&priority_plans, p_prev) {
                        q_prev_state.push(p_prev);
                    }
                    if allow_comp {
                        let is_dorm = self.dormant.iter().any(|dl| dl.spec == s_prev);
                        if !is_dorm {
                            let p_comp = ShadowPlan::Compound {
                                first: s_prev,
                                dormant_first_id: None,
                                second_trigger: trig,
                            };
                            if self.plan_available(p_comp)
                                && !contains_plan(&priority_plans, p_comp)
                            {
                                q_compound.push(p_comp);
                            }
                        }
                    }
                }
            }
        }

        let mut queues = [
            q_assign_raw,
            q_accum_raw,
            q_prev_state,
            q_compound,
            q_accum_unit,
        ];
        for q in &mut queues {
            for i in (1..q.len()).rev() {
                let j = (next_u32(&mut self.nom_rng) as usize) % (i + 1);
                q.swap(i, j);
            }
        }

        let mut ordered = Vec::with_capacity(avail.saturating_mul(2));
        if think_policy == ThinkPolicy::ReuseFirst {
            ordered.extend(priority_plans.iter().copied());
        }
        let weights = [2usize, 2, 2, 2, 1];
        let n_q = queues.len();
        let start_q = self.family_cursor % n_q;
        self.family_cursor = (self.family_cursor + 1) % n_q;
        loop {
            let mut progressed = false;
            for offset in 0..n_q {
                let qi = (start_q + offset) % n_q;
                for _ in 0..weights[qi] {
                    if let Some(plan) = queues[qi].pop() {
                        ordered.push(plan);
                        progressed = true;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
        if think_policy == ThinkPolicy::ExploreFirst {
            ordered.extend(priority_plans);
        }

        let base_in = cont_dim + self.active_col_count();
        let cells = ns * act_slots;
        let mut added = 0usize;
        let mut dep_skips = 0u64;
        for plan in ordered {
            if added >= avail {
                break;
            }
            let need = (self.active.len() + plan.node_count()).saturating_sub(MAX_LATCHES);
            let Some(victims) = self.pick_victims_for(need, plan, &scores) else {
                dep_skips += 1;
                continue;
            };
            let victim_cols: usize = victims.iter().map(|&v| self.active[v].width.max(1)).sum();
            let (w1, w2) = self.plan_node_widths(plan, num_actions);
            let cand_in = base_in - victim_cols + w1 + w2;
            self.shadows.push(StateShadow {
                plan,
                victims,
                deps: deps.to_vec(),
                cand: (0..cells)
                    .map(|_| RlsAffine::new(cand_in, out_dim, RLS_RIDGE))
                    .collect(),
                base: (0..cells)
                    .map(|_| RlsAffine::new(base_in, out_dim, RLS_RIDGE))
                    .collect(),
                act_slots,
                vs_base: PrequentialTest::default(),
                vs_main: PrequentialTest::default(),
                age: 0,
                val1: vec![0.0; w1],
                val2: vec![0.0; w2],
                has_val1: false,
                saw_multi_trigger: false,
                saw_second_fired: false,
            });
            added += 1;
        }
        dep_skips
    }
}

fn contains_plan(list: &[ShadowPlan], plan: ShadowPlan) -> bool {
    list.iter().any(|p| p.same_structure(plan))
}

/// Hard dependency closure check: evicting `victims` while promoting `plan` must leave
/// zero dangling `PrevState(HypId)` references in either `plan` or any surviving active node.
fn victims_valid_for(active: &[LatchHyp], victims: &[usize], plan: ShadowPlan) -> bool {
    for &v in victims {
        if v >= active.len() || plan.depends_on_active(active[v].id) {
            return false;
        }
    }
    for (j, lh) in active.iter().enumerate() {
        if victims.contains(&j) {
            continue;
        }
        if let StateInput::PrevState(src) = lh.spec.input
            && victims.iter().any(|&v| active[v].id == src)
        {
            return false;
        }
    }
    true
}

/// Build the exact candidate workspace `z_cand` matching the deployed column layout after
/// removing `victims` and appending the candidate's 1 or 2 new state value vectors.
fn build_cand_z(
    z: &[f64],
    cont_dim: usize,
    active_ranges: &[Range<usize>],
    victims: &[usize],
    plan: ShadowPlan,
    val1: &[f64],
    val2: &[f64],
) -> Vec<f64> {
    let raw_n = cont_dim.min(z.len());
    let mut out = Vec::with_capacity(z.len() + val1.len() + val2.len());
    out.extend_from_slice(&z[..raw_n]);
    for (i, r) in active_ranges.iter().enumerate() {
        if !victims.contains(&i) {
            let start = raw_n + r.start;
            let end = (raw_n + r.end).min(z.len());
            if start < end {
                out.extend_from_slice(&z[start..end]);
            }
        }
    }
    out.extend_from_slice(val1);
    if plan.is_compound() {
        out.extend_from_slice(val2);
    }
    out
}
