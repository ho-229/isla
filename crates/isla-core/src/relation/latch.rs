//! Finite-capacity reversible recurrent state bank (`LatchBank`) uniting:
//! - Compositional gated linear recurrent state nodes (`StateSpec`: `Assign` / `Accumulate`
//!   over `Raw`, `PrevState(HypId)`, and `Unit`) with synchronous simultaneous updates;
//! - Exact capacity-replacement validation (`deploy == validate` via explicit `replace_idx`);
//! - Active (`<= MAX_LATCHES`) <-> Dormant (`<= MAX_DORMANT_LATCHES`) archival with original
//!   `HypId` reactivation and `PrevState(HypId)` dependency protection;
//! - Second-order adaptive verification budget allocation (`VerificationBudget`).

use super::affine::{RlsAffine, StateInput, StateMode, StateSpec, vec_mse};
use super::budget::{self, BudgetDecision, CandidateView, MAX_HORIZON};
use super::evidence::{Dep, DimKey, HypId, MIN_PROSP_N, Perm, PrequentialTest, REL_GAIN};
use super::use_site::RLS_RIDGE;
use crate::expr::next_u32;
use serde::{Deserialize, Serialize};

pub(crate) const MAX_LATCHES: usize = 4;
const MAX_DORMANT_LATCHES: usize = 12;
pub(crate) const MAX_LATCH_SHADOWS: usize = 24;
const REJECT_COOLDOWN_TICKS: u32 = 240;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LatchHyp {
    id: HypId,
    version: u32,
    spec: StateSpec,
    perm: Perm,
    #[serde(default)]
    last_useful_tick: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StateShadow {
    spec: StateSpec,
    #[serde(default)]
    replace_idx: Option<usize>,
    deps: Vec<Dep>,
    cand: Vec<RlsAffine>,
    base: Vec<RlsAffine>,
    act_slots: usize,
    vs_base: PrequentialTest,
    vs_main: PrequentialTest,
    #[serde(default)]
    horizon: u32,
    #[serde(default)]
    age: u32,
    val: f64,
    has_val: bool,
    #[serde(default)]
    saw_multi_trigger: bool,
}

/// Outcome of a promoted state-node shadow (append or exact capacity replacement).
pub(crate) struct LatchPromotion {
    pub(crate) is_reactivated: bool,
    pub(crate) is_swap: bool,
    pub(crate) evicted: Option<(usize, HypId)>,
    pub(crate) initial_val: f64,
    pub(crate) cand: Vec<RlsAffine>,
    pub(crate) act_slots: usize,
}

/// Per-step evaluation accounting and optional promotion produced by `LatchBank::step_shadows`.
pub(crate) struct StepShadowOutcome {
    pub(crate) evals: u64,
    pub(crate) extensions: u64,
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
    recent_rejected: Vec<(StateSpec, u32)>,
    #[serde(default)]
    rr_cursor: usize,
}

impl LatchBank {
    pub(crate) fn active_len(&self) -> usize {
        self.active.len()
    }

    pub(crate) fn dormant_len(&self) -> usize {
        self.dormant.len()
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

    pub(crate) fn clear_rejected_cooldowns(&mut self) {
        self.recent_rejected.clear();
    }

    pub(crate) fn active_ids(&self) -> Vec<HypId> {
        self.active.iter().map(|l| l.id).collect()
    }

    pub(crate) fn active_specs(&self) -> Vec<(HypId, StateSpec)> {
        self.active.iter().map(|l| (l.id, l.spec)).collect()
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
        let mut keys = Vec::with_capacity(cont_dim + self.active.len());
        for j in 0..cont_dim {
            keys.push(DimKey::Raw(j));
        }
        for l in &self.active {
            keys.push(DimKey::Latch(l.id));
        }
        keys
    }

    /// Read-only synchronous state transition (bit-exact with `advance_vals`).
    pub(crate) fn next_vals_ro(&self, cur: &[f64], cont: &[f64], disc: &[u8]) -> Vec<f64> {
        let ids = self.active_ids();
        let mut out = cur.to_vec();
        for (i, lh) in self.active.iter().enumerate() {
            if i < out.len() {
                out[i] = lh.spec.eval_step(cur[i], cont, disc, &ids, cur);
            }
        }
        out
    }

    /// Synchronous state transition updating `cur` in place and returning the pre-tick snapshot
    /// so shadows reading `PrevState(HypId)` see the exact same pre-tick state as active nodes.
    pub(crate) fn advance_vals(&self, cur: &mut [f64], cont: &[f64], disc: &[u8]) -> Vec<f64> {
        let prev = cur.to_vec();
        let ids = self.active_ids();
        for (i, lh) in self.active.iter().enumerate() {
            if i < cur.len() {
                cur[i] = lh.spec.eval_step(prev[i], cont, disc, &ids, &prev);
            }
        }
        prev
    }

    pub(crate) fn advance_shadows(&mut self, cont: &[f64], disc: &[u8], prev_active: &[f64]) {
        let ids = self.active_ids();
        for ls in &mut self.shadows {
            if ls.spec.matches(disc) {
                if ls.has_val {
                    ls.saw_multi_trigger = true;
                }
                ls.has_val = true;
            }
            ls.val = ls.spec.eval_step(ls.val, cont, disc, &ids, prev_active);
        }
    }

    pub(crate) fn reset_shadow_vals(&mut self) {
        for ls in &mut self.shadows {
            ls.val = 0.0;
            ls.has_val = false;
        }
    }

    pub(crate) fn snapshot_shadow_vals(&self) -> Vec<(StateSpec, f64)> {
        self.shadows.iter().map(|ls| (ls.spec, ls.val)).collect()
    }

    pub(crate) fn purge_stale(&mut self, ns: usize, live_deps: &[Dep]) {
        let active_len = self.active.len();
        self.shadows.retain(|ls| {
            ls.cand.len() == ns * ls.act_slots
                && ls.replace_idx.is_none_or(|v| v < active_len)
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

    /// Evaluate up to `eval_budget` shadows via `VerificationBudget`, enforcing exact
    /// `deploy == validate` competition when `replace_idx.is_some()` and sequential
    /// early-drop vs evidence-gated horizon extension.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_shadows<V>(
        &mut self,
        z: &[f64],
        q: usize,
        ns: usize,
        cont_dim: usize,
        binary: bool,
        shadow_vals: &[(StateSpec, f64)],
        act: Option<u16>,
        tgt: &[f64],
        main_loss: f64,
        min_base: f64,
        tick: u64,
        eval_budget: usize,
        adaptive_budget: bool,
        next_id: &mut u32,
        victim_score: V,
    ) -> StepShadowOutcome
    where
        V: Fn(usize, HypId) -> (bool, f64),
    {
        self.recent_rejected.retain_mut(|(_, rem)| {
            if *rem > 1 {
                *rem -= 1;
                true
            } else {
                false
            }
        });

        let expected_in = cont_dim + self.active.len();
        if z.len() != expected_in || self.shadows.is_empty() {
            return StepShadowOutcome {
                evals: 0,
                extensions: 0,
                early_drops: 0,
                promotion: None,
            };
        }

        let mut views = Vec::with_capacity(self.shadows.len());
        for (i, ls) in self.shadows.iter().enumerate() {
            let a_idx = act.map_or(0, usize::from).min(ls.act_slots - 1);
            let slot_idx = q * ls.act_slots + a_idx;
            if ls.cand.len() == ns * ls.act_slots
                && slot_idx < ls.cand.len()
                && ls.replace_idx.is_none_or(|v| v < self.active.len())
            {
                views.push(CandidateView {
                    idx: i,
                    n_evals: ls.vs_base.n,
                    ucb_rel: ls.vs_base.ucb_rel(2.0, min_base),
                });
            }
        }
        let selected =
            budget::select_eval_indices(&views, eval_budget, adaptive_budget, &mut self.rr_cursor);

        let mut winner: Option<(usize, f64, bool, u8)> = None;
        let mut evals = 0u64;
        for &i in &selected {
            let ls = &mut self.shadows[i];
            let a_idx = act.map_or(0, usize::from).min(ls.act_slots - 1);
            let slot_idx = q * ls.act_slots + a_idx;
            evals += 1;
            let sval = shadow_vals
                .iter()
                .find(|(sp, _)| *sp == ls.spec)
                .map_or(ls.val, |(_, v)| *v);
            let z_cand = build_cand_z(z, cont_dim, ls.replace_idx, sval);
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
            // Record strictly prequential losses once the RLS cell transitions from scalar-mean
            // fallback to linear prediction (`n >= cand_in + 3`) so cold-start fallback noise
            // never handicaps valid additions or replacements against a mature `main` predictor.
            let record_now = ls.cand[slot_idx].n >= (z_cand.len() as u64 + 3);
            if record_now {
                ls.vs_base.record(cl, bl);
                ls.vs_main.record(cl, main_loss);
            }
            ls.cand[slot_idx].update(&z_cand, tgt);
            ls.base[slot_idx].update(z, tgt);
            ls.age = ls.age.saturating_add(1);

            if ls.vs_base.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
                && ls.vs_main.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
            {
                let rel = ls.vs_base.rel_reduction();
                let is_dorm = self.dormant.iter().any(|d| d.spec == ls.spec);
                let rank = ls.spec.mdl_rank();
                let better = match winner {
                    None => true,
                    Some((_, br, bd, brank)) => {
                        if (rel - br).abs() > 1e-3 {
                            rel > br
                        } else if is_dorm != bd {
                            is_dorm
                        } else {
                            rank < brank
                        }
                    }
                };
                if better {
                    winner = Some((i, rel, is_dorm, rank));
                }
            }
        }

        if let Some((idx, _, _, _)) = winner {
            let mut chosen = self.shadows.remove(idx);
            // Identifiability / Occam canonicalization: never promote an `Accumulate(Raw)`
            // integrator from single-trigger data where it was observationally identical to `Assign`.
            if chosen.spec.mode == StateMode::Accumulate
                && matches!(chosen.spec.input, StateInput::Raw(_))
                && !chosen.saw_multi_trigger
            {
                chosen.spec.mode = StateMode::Assign;
            }
            let reactivated_opt = self
                .dormant
                .iter()
                .position(|d| d.spec == chosen.spec)
                .map(|pos| self.dormant.remove(pos));
            let (new_latch, is_reactivated) = if let Some(mut old) = reactivated_opt {
                old.version = old.version.saturating_add(1);
                old.perm = Perm::Predict;
                old.last_useful_tick = tick;
                (old, true)
            } else {
                *next_id += 1;
                (
                    LatchHyp {
                        id: HypId(*next_id),
                        version: 1,
                        spec: chosen.spec,
                        perm: Perm::Predict,
                        last_useful_tick: tick,
                    },
                    false,
                )
            };

            let evicted = if let Some(v) = chosen.replace_idx.filter(|&v| v < self.active.len()) {
                Some(self.archive_victim(v))
            } else if self.active.len() >= MAX_LATCHES {
                let v = self.pick_victim(victim_score);
                Some(self.archive_victim(v))
            } else {
                None
            };
            let is_swap = evicted.is_some();
            self.active.push(new_latch);
            self.shadows.clear();
            self.recent_rejected.clear();
            return StepShadowOutcome {
                evals,
                extensions: 0,
                early_drops: 0,
                promotion: Some(LatchPromotion {
                    is_reactivated,
                    is_swap,
                    evicted,
                    initial_val: chosen.val,
                    cand: chosen.cand,
                    act_slots: chosen.act_slots,
                }),
            };
        }

        // Sequential horizon & early-drop management via `VerificationBudget`.
        let mut extensions = 0u64;
        let mut early_drops = 0u64;
        let mut rejected_specs = Vec::new();
        let active_len = self.active.len();
        self.shadows.retain_mut(|ls| {
            let cells = ns * ls.act_slots;
            if ls.cand.len() != cells || ls.replace_idx.is_some_and(|v| v >= active_len) {
                return false;
            }
            if ls.age >= MAX_HORIZON.saturating_mul(2) {
                rejected_specs.push(ls.spec);
                return false;
            }
            let h = if ls.horizon == 0 {
                budget::base_horizon_for_cells(cells)
            } else {
                ls.horizon
            };
            match budget::decide_horizon(&ls.vs_base, h, cells, min_base, adaptive_budget) {
                BudgetDecision::Keep => true,
                BudgetDecision::Extend(next_h) => {
                    ls.horizon = next_h;
                    extensions += 1;
                    true
                }
                BudgetDecision::DropEarly => {
                    early_drops += 1;
                    rejected_specs.push(ls.spec);
                    false
                }
                BudgetDecision::DropHorizon => {
                    rejected_specs.push(ls.spec);
                    false
                }
            }
        });
        for sp in rejected_specs {
            if !self.recent_rejected.iter().any(|(s, _)| *s == sp) {
                if self.recent_rejected.len() >= 96 {
                    self.recent_rejected.remove(0);
                }
                self.recent_rejected.push((sp, REJECT_COOLDOWN_TICKS));
            }
        }
        StepShadowOutcome {
            evals,
            extensions,
            early_drops,
            promotion: None,
        }
    }

    fn archive_victim(&mut self, victim_idx: usize) -> (usize, HypId) {
        let victim = self.active.remove(victim_idx);
        let vid = victim.id;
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
        (victim_idx, vid)
    }

    fn pick_victim<V>(&self, victim_score: V) -> usize
    where
        V: Fn(usize, HypId) -> (bool, f64),
    {
        let mut best_idx = 0usize;
        let mut best_key = (true, f64::INFINITY, u64::MAX);
        for (i, lh) in self.active.iter().enumerate() {
            let (used_by_concept, imp) = victim_score(i, lh.id);
            let used_by_state = self
                .active
                .iter()
                .enumerate()
                .any(|(j, other)| j != i && other.spec.depends_on_state(lh.id));
            let protected = used_by_concept || used_by_state;
            let key = (protected, imp, lh.last_useful_tick);
            if key.0 < best_key.0
                || (key.0 == best_key.0
                    && (key.1 + 1e-6 < best_key.1
                        || ((key.1 - best_key.1).abs() <= 1e-6 && key.2 < best_key.2)))
            {
                best_key = key;
                best_idx = i;
            }
        }
        best_idx
    }

    fn spec_available(&self, sp: StateSpec) -> bool {
        if let StateInput::PrevState(src_id) = sp.input
            && !self.active.iter().any(|l| l.id == src_id)
        {
            return false;
        }
        !self.active.iter().any(|l| l.spec == sp)
            && !self.shadows.iter().any(|l| l.spec == sp)
            && !self.recent_rejected.iter().any(|(s, _)| *s == sp)
    }

    /// Nominate dormant specs first, then balanced stratified candidates across `Assign(Raw)`,
    /// `Accumulate(Raw)`, `Accumulate(Unit)`, and compositional `Assign(PrevState)`.
    /// When at capacity (`active.len() >= MAX_LATCHES`), binds `replace_idx = Some(victim_idx)`
    /// so every candidate validates the exact deployed replacement (`deploy == validate`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nominate<V>(
        &mut self,
        cont_dim: usize,
        disc_dim: usize,
        out_dim: usize,
        ns: usize,
        act_slots: usize,
        deps: &[Dep],
        enable_recurrent: bool,
        rng: &mut u64,
        victim_score: V,
    ) where
        V: Fn(usize, HypId) -> (bool, f64),
    {
        let avail = MAX_LATCH_SHADOWS.saturating_sub(self.shadows.len());
        if avail == 0 {
            return;
        }
        let replace_idx = if self.active.len() >= MAX_LATCHES {
            Some(self.pick_victim(victim_score))
        } else {
            None
        };

        let mut priority_specs = Vec::new();
        for dl in &self.dormant {
            let sp = dl.spec;
            if (!enable_recurrent
                && (sp.mode != StateMode::Assign || !matches!(sp.input, StateInput::Raw(_))))
                || !self.spec_available(sp)
            {
                continue;
            }
            if !priority_specs.contains(&sp) {
                priority_specs.push(sp);
            }
        }

        let mut q_assign_raw = Vec::new();
        let mut q_accum_raw = Vec::new();
        let mut q_accum_unit = Vec::new();
        let mut q_prev_state = Vec::new();
        for d in 0..disc_dim {
            for pol in 0..=1u8 {
                for c in 0..cont_dim {
                    let s_asgn = StateSpec::latch(d, pol, c);
                    if self.spec_available(s_asgn) && !priority_specs.contains(&s_asgn) {
                        q_assign_raw.push(s_asgn);
                    }
                    if enable_recurrent {
                        let s_acc = StateSpec {
                            disc_idx: d,
                            polarity: pol,
                            input: StateInput::Raw(c),
                            mode: StateMode::Accumulate,
                        };
                        if self.spec_available(s_acc) && !priority_specs.contains(&s_acc) {
                            q_accum_raw.push(s_acc);
                        }
                    }
                }
                if enable_recurrent {
                    let s_unit = StateSpec {
                        disc_idx: d,
                        polarity: pol,
                        input: StateInput::Unit,
                        mode: StateMode::Accumulate,
                    };
                    if self.spec_available(s_unit) && !priority_specs.contains(&s_unit) {
                        q_accum_unit.push(s_unit);
                    }
                    for lh in &self.active {
                        let s_prev = StateSpec {
                            disc_idx: d,
                            polarity: pol,
                            input: StateInput::PrevState(lh.id),
                            mode: StateMode::Assign,
                        };
                        if self.spec_available(s_prev) && !priority_specs.contains(&s_prev) {
                            q_prev_state.push(s_prev);
                        }
                    }
                }
            }
        }

        let mut chosen_specs = Vec::with_capacity(avail);
        for sp in priority_specs {
            if chosen_specs.len() >= avail {
                break;
            }
            chosen_specs.push(sp);
        }
        // Shuffle each family queue and draw balanced stratified rounds so no single operator
        // family starves another.
        let mut queues = [q_assign_raw, q_accum_raw, q_prev_state, q_accum_unit];
        for q in &mut queues {
            for i in (1..q.len()).rev() {
                let j = (next_u32(rng) as usize) % (i + 1);
                q.swap(i, j);
            }
        }
        let weights = [2usize, 2, 2, 1];
        while chosen_specs.len() < avail {
            let mut progressed = false;
            for (q, &w) in queues.iter_mut().zip(weights.iter()) {
                for _ in 0..w {
                    if chosen_specs.len() >= avail {
                        break;
                    }
                    if let Some(sp) = q.pop() {
                        chosen_specs.push(sp);
                        progressed = true;
                    }
                }
            }
            if !progressed {
                break;
            }
        }

        let in_dim = cont_dim + self.active.len();
        let cand_in = if replace_idx.is_some() {
            in_dim
        } else {
            in_dim + 1
        };
        let cells = ns * act_slots;
        let base_h = budget::base_horizon_for_cells(cells);
        for spec in chosen_specs {
            self.shadows.push(StateShadow {
                spec,
                replace_idx,
                deps: deps.to_vec(),
                cand: (0..cells)
                    .map(|_| RlsAffine::new(cand_in, out_dim, RLS_RIDGE))
                    .collect(),
                base: (0..cells)
                    .map(|_| RlsAffine::new(in_dim, out_dim, RLS_RIDGE))
                    .collect(),
                act_slots,
                vs_base: PrequentialTest::default(),
                vs_main: PrequentialTest::default(),
                horizon: base_h,
                age: 0,
                val: 0.0,
                has_val: false,
                saw_multi_trigger: false,
            });
        }
    }
}

fn build_cand_z(z: &[f64], cont_dim: usize, replace_idx: Option<usize>, sval: f64) -> Vec<f64> {
    if let Some(v) = replace_idx {
        let drop_col = cont_dim + v;
        let mut out = Vec::with_capacity(z.len());
        for (j, &val) in z.iter().enumerate() {
            if j != drop_col {
                out.push(val);
            }
        }
        out.push(sval);
        out
    } else {
        let mut out = Vec::with_capacity(z.len() + 1);
        out.extend_from_slice(z);
        out.push(sval);
        out
    }
}
