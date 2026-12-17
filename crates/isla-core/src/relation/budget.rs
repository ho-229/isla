//! Second-order verification budget controller (`VerificationBudget`).
//!
//! Allocates finite per-step evaluation compute across single and compound shadow candidates
//! via cost-aware UCB priority and pure successive elimination (early-drop when `ucb_rel < REL_GAIN`
//! or `t < -1.0`, hard ceiling `MAX_HORIZON = 768`) without ever overriding `PrequentialTest`.

use super::RelationAgent;
use super::evidence::{PrequentialTest, REL_GAIN};
use super::telemetry::{RelationConfig, ThinkPolicy};
use crate::expr::next_u32;
use serde::{Deserialize, Serialize};

pub(crate) const BASE_HORIZON: u32 = 128;
pub(crate) const MAX_HORIZON: u32 = 768;
const WARMUP_EVALS: u32 = 8;
const EARLY_FAIL_MIN: u32 = 48;

/// Read-only summary of one shadow candidate exposed to `VerificationBudget`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CandidateView {
    pub(crate) idx: usize,
    pub(crate) n_evals: u32,
    pub(crate) ucb_rel: f64,
    /// Per-step evaluation cost (`1` for single state node, `2` for compound 2-node chain).
    pub(crate) cost: usize,
}

/// Lifecycle decision produced for a candidate shadow after observing a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BudgetDecision {
    Keep,
    DropEarly,
    DropHorizon,
}

/// Scale the default fixed-mode horizon gently with `(ns * act_slots)` cells.
pub(crate) fn base_horizon_for_cells(cells: usize) -> u32 {
    let scaled = ((BASE_HORIZON as usize) * cells.max(1)) / 2;
    scaled.clamp(BASE_HORIZON as usize, 256) as u32
}

/// Select candidates to evaluate this step without exceeding `budget` evaluation units.
///
/// - When `adaptive == true`: ensures every fresh candidate gets warmup samples (`n < 8`),
///   then concentrates remaining budget on highest epistemic priority `ucb_rel + exploration_bonus`.
/// - When `adaptive == false`: uniform round-robin selection over active shadows.
pub(crate) fn select_eval_indices(
    views: &[CandidateView],
    budget: usize,
    adaptive: bool,
    rr_cursor: &mut usize,
) -> Vec<usize> {
    let n = views.len();
    if n == 0 || budget == 0 {
        return Vec::new();
    }
    let total_cost: usize = views.iter().map(|v| v.cost.max(1)).sum();
    if total_cost <= budget {
        return views.iter().map(|v| v.idx).collect();
    }
    if !adaptive {
        let mut out = Vec::new();
        let start = *rr_cursor % n;
        let mut spent = 0usize;
        let mut advanced = 0usize;
        for k in 0..n {
            let v = views[(start + k) % n];
            let c = v.cost.max(1);
            if spent + c <= budget || (spent == 0 && budget >= 1) {
                out.push(v.idx);
                spent += c;
                advanced = k + 1;
                if spent >= budget {
                    break;
                }
            }
        }
        *rr_cursor = (start + advanced.max(1)) % n;
        return out;
    }

    let total_evals: u64 = views.iter().map(|v| u64::from(v.n_evals)).sum();
    let log_t = ((total_evals as f64) + 2.0).ln();
    let mut ranked: Vec<(usize, u32, usize, f64)> = views
        .iter()
        .map(|v| {
            let bonus = (0.5 * log_t / (f64::from(v.n_evals) + 1.0)).sqrt();
            let ucb = if v.ucb_rel.is_finite() {
                v.ucb_rel.clamp(-2.0, 2.0)
            } else {
                2.0
            };
            (v.idx, v.n_evals, v.cost.max(1), ucb + bonus)
        })
        .collect();
    // Warmup candidates (`n < WARMUP_EVALS`) receive fair initial reads (lowest `n` first);
    // post-warmup candidates compete strictly on UCB priority.
    ranked.sort_by(|a, b| {
        let a_warm = a.1 < WARMUP_EVALS;
        let b_warm = b.1 < WARMUP_EVALS;
        match (a_warm, b_warm) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (true, true) => a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)),
            (false, false) => b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)),
        }
    });
    let mut out = Vec::new();
    let mut spent = 0usize;
    for (idx, _, cost, _) in ranked {
        if spent + cost <= budget || (spent == 0 && budget >= 1) {
            out.push(idx);
            spent += cost;
            if spent >= budget {
                break;
            }
        }
    }
    out
}

/// Decide whether a shadow should stay alive or be dropped.
///
/// - When `adaptive == true`: pure successive elimination up to `MAX_HORIZON`: drop as soon as
///   `n >= fail_n` and (`t < -1.0` or optimistic `ucb_rel(2.0) < REL_GAIN`), keeping promising
///   unresolved contenders alive up to `MAX_HORIZON`.
/// - When `adaptive == false`: fixed horizon (`fixed_horizon` if non-zero, else `base_h`) with
///   standard `clearly_loses` check.
pub(crate) fn decide_lifecycle(
    test: &PrequentialTest,
    cells: usize,
    min_base: f64,
    adaptive: bool,
    fixed_horizon: u32,
) -> BudgetDecision {
    let base_h = base_horizon_for_cells(cells);
    let fail_n =
        ((EARLY_FAIL_MIN as usize * cells.max(1)) / 2).clamp(EARLY_FAIL_MIN as usize, 128) as u32;

    if !adaptive {
        let cap = if fixed_horizon > 0 {
            fixed_horizon.min(MAX_HORIZON)
        } else {
            base_h
        };
        if test.n >= cap {
            return BudgetDecision::DropHorizon;
        }
        if test.clearly_loses(fail_n) {
            return BudgetDecision::DropEarly;
        }
        return BudgetDecision::Keep;
    }

    if test.n >= MAX_HORIZON {
        return BudgetDecision::DropHorizon;
    }
    if test.n >= fail_n {
        let ucb = test.ucb_rel(2.0, min_base);
        let t = test.t_stat();
        if t < -1.0 || ucb < REL_GAIN {
            return BudgetDecision::DropEarly;
        }
    }
    BudgetDecision::Keep
}

/// Second-order metacognitive self-model (`MetaRegulator`) implemented using the exact same
/// first-order `RelationAgent` substrate (`Propose != Validate`, `Perm::{Think, Predict, Act}`,
/// `SurpriseMonitor`, read-only `query`, byte-exact checkpointing).
///
/// Observes strictly legal internal cognitive statistics (`InternalStateFeatures`) and chooses
/// ONLY a `Think`-budget priority (`ThinkPolicy::{ReuseFirst, ExploreFirst}`): it has zero
/// authority to bypass `PrequentialTest` or directly grant `Predict`/`Act` to first-order rules.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaRegulator {
    meta: RelationAgent,
    decisions: u64,
    fo_evals_accounted: u64,
    fork_evals_accounted: u64,
}

impl MetaRegulator {
    pub fn new(cont_dim: usize, disc_dim: usize, seed: u64) -> Self {
        let meta = RelationAgent::new(RelationConfig {
            enable_latch: false,
            enable_modes: disc_dim > 0,
            enable_geo_predicates: cont_dim > 0,
            ..RelationConfig::binary(cont_dim, disc_dim, 2, seed)
        });
        Self {
            meta,
            decisions: 0,
            fo_evals_accounted: 0,
            fork_evals_accounted: 0,
        }
    }

    /// Strictly read-only query of the preferred `ThinkPolicy`; returns `None` (`Unknown`)
    /// whenever the second-order self-model lacks validated `Perm::Act` evidence.
    pub fn query_policy(&self, cont: &[f64], disc: &[u8]) -> Option<ThinkPolicy> {
        self.meta
            .query_action(cont, disc, None)
            .map(ThinkPolicy::from_action)
    }

    /// Parameter-invariant frozen selection (bit-exact with `query_policy`).
    pub fn select_policy_frozen(&mut self, cont: &[f64], disc: &[u8]) -> Option<ThinkPolicy> {
        self.meta
            .select_action_frozen(cont, disc, None)
            .map(ThinkPolicy::from_action)
    }

    /// Choose a `ThinkPolicy` with independent `eps_pct` exploration; falls back to random
    /// exploration when `Unknown`. Returns `(policy, used_validated_meta)`.
    pub fn step_policy(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        eps_pct: u32,
        rng: &mut u64,
    ) -> (ThinkPolicy, bool) {
        if eps_pct > 0 && (next_u32(rng) % 100) < eps_pct {
            let pol = ThinkPolicy::from_action((next_u32(rng) & 1) as u16);
            return (pol, false);
        }
        if let Some(pol) = self.query_policy(cont, disc) {
            return (pol, true);
        }
        let pol = ThinkPolicy::from_action((next_u32(rng) & 1) as u16);
        (pol, false)
    }

    /// Record a single-trajectory live learning outcome for the actually executed `ThinkPolicy`.
    pub fn observe_outcome(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        executed: ThinkPolicy,
        success: bool,
        fo_evals: u64,
        learn: bool,
    ) {
        let _ = self.meta.observe(
            cont,
            disc,
            None,
            Some(executed.to_action()),
            Some(&[f64::from(success)]),
            learn,
        );
        if learn {
            self.decisions = self.decisions.saturating_add(1);
            self.fo_evals_accounted = self.fo_evals_accounted.saturating_add(fo_evals);
        }
    }

    /// Record a paired counterfactual fork outcome where BOTH `ReuseFirst` and `ExploreFirst`
    /// were executed from the exact same cognitive state on identical future samples.
    /// Ties within `min_rel_margin` produce zero preference credit (`None`).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_paired_fork(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        reuse_loss: f64,
        explore_loss: f64,
        fork_evals: u64,
        min_rel_margin: f64,
        learn: bool,
    ) -> Option<ThinkPolicy> {
        if learn {
            self.fork_evals_accounted = self.fork_evals_accounted.saturating_add(fork_evals);
        }
        let hi = reuse_loss.max(explore_loss);
        let lo = reuse_loss.min(explore_loss);
        let margin = min_rel_margin.max(0.0);
        if !hi.is_finite()
            || !lo.is_finite()
            || hi <= 1e-12
            || (hi - lo) <= 1e-12
            || (hi - lo) / hi < margin
        {
            return None;
        }
        let winner = if reuse_loss < explore_loss {
            ThinkPolicy::ReuseFirst
        } else {
            ThinkPolicy::ExploreFirst
        };
        let first_reuse = ((self.decisions / 16) & 1) == 0;
        let pair = if first_reuse {
            [
                (
                    ThinkPolicy::ReuseFirst,
                    f64::from(winner == ThinkPolicy::ReuseFirst),
                ),
                (
                    ThinkPolicy::ExploreFirst,
                    f64::from(winner == ThinkPolicy::ExploreFirst),
                ),
            ]
        } else {
            [
                (
                    ThinkPolicy::ExploreFirst,
                    f64::from(winner == ThinkPolicy::ExploreFirst),
                ),
                (
                    ThinkPolicy::ReuseFirst,
                    f64::from(winner == ThinkPolicy::ReuseFirst),
                ),
            ]
        };
        for (pol, y) in pair {
            let _ = self
                .meta
                .observe(cont, disc, None, Some(pol.to_action()), Some(&[y]), learn);
        }
        if learn {
            self.decisions = self.decisions.saturating_add(1);
        }
        Some(winner)
    }

    pub fn meta_evals(&self) -> u64 {
        self.meta.telemetry().total_candidate_evals()
    }

    pub fn fo_evals(&self) -> u64 {
        self.fo_evals_accounted
    }

    pub fn fork_evals(&self) -> u64 {
        self.fork_evals_accounted
    }

    pub fn total_evals(&self) -> u64 {
        self.fo_evals_accounted
            .saturating_add(self.fork_evals_accounted)
            .saturating_add(self.meta_evals())
    }

    pub fn decisions(&self) -> u64 {
        self.decisions
    }

    pub fn meta_revocations(&self) -> u64 {
        self.meta.model.stats.revocations
    }

    pub fn meta_concepts(&self) -> usize {
        self.meta.concept_infos().len()
    }

    pub fn meta_modes(&self) -> usize {
        self.meta.n_modes()
    }

    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        self.meta.model_bytes()
    }
}
