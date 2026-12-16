//! Second-order adaptive verification budget controller (`VerificationBudget`).
//!
//! Allocates finite per-step evaluation compute across shadow candidates via UCB priority
//! and makes sequential early-drop vs evidence-gated horizon-extension decisions without ever
//! overriding `PrequentialTest` promotion authority.

use super::evidence::{PrequentialTest, REL_GAIN};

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
}

/// Lifecycle decision produced for a candidate shadow after observing a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BudgetDecision {
    Keep,
    Extend(u32),
    DropEarly,
    DropHorizon,
}

/// Scale the base verification horizon gently with `(ns * act_slots)` cells so multi-state
/// control shadows receive sufficient per-cell observations before horizon checks.
pub(crate) fn base_horizon_for_cells(cells: usize) -> u32 {
    let scaled = ((BASE_HORIZON as usize) * cells.max(1)) / 2;
    scaled.clamp(BASE_HORIZON as usize, 256) as u32
}

/// Select up to `budget` candidate indices to evaluate this step.
///
/// - When `adaptive == true`: ensures every fresh candidate gets warmup samples (`n < 16`),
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
    if n <= budget {
        return views.iter().map(|v| v.idx).collect();
    }
    if !adaptive {
        let mut out = Vec::with_capacity(budget);
        let start = *rr_cursor % n;
        for k in 0..budget {
            out.push(views[(start + k) % n].idx);
        }
        *rr_cursor = (start + budget) % n;
        return out;
    }

    let total_evals: u64 = views.iter().map(|v| u64::from(v.n_evals)).sum();
    let log_t = ((total_evals as f64) + 2.0).ln();
    let mut ranked: Vec<(usize, u32, f64)> = views
        .iter()
        .map(|v| {
            let bonus = (0.5 * log_t / (f64::from(v.n_evals) + 1.0)).sqrt();
            let ucb = if v.ucb_rel.is_finite() {
                v.ucb_rel.clamp(-2.0, 2.0)
            } else {
                2.0
            };
            (v.idx, v.n_evals, ucb + bonus)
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
            (false, false) => b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)),
        }
    });
    ranked.into_iter().take(budget).map(|(i, _, _)| i).collect()
}

/// Decide whether a shadow should be kept, extended to a longer verification horizon, or dropped.
pub(crate) fn decide_horizon(
    test: &PrequentialTest,
    cur_horizon: u32,
    cells: usize,
    min_base: f64,
    adaptive: bool,
) -> BudgetDecision {
    let base_h = base_horizon_for_cells(cells);
    let fail_n =
        ((EARLY_FAIL_MIN as usize * cells.max(1)) / 2).clamp(EARLY_FAIL_MIN as usize, 128) as u32;

    if !adaptive {
        if test.n >= base_h {
            return BudgetDecision::DropHorizon;
        }
        if test.clearly_loses(fail_n) {
            return BudgetDecision::DropEarly;
        }
        return BudgetDecision::Keep;
    }

    // 1. Early drop for statistically dominated losers (strictly below `REL_GAIN` even at +2σ,
    //    or clearly negative `t < -1.0`), freeing slot & compute budget immediately.
    if test.n >= fail_n {
        let ucb = test.ucb_rel(2.0, min_base);
        let t = test.t_stat();
        if t < -1.0 || (test.mean_d <= 0.0 && ucb < REL_GAIN) {
            return BudgetDecision::DropEarly;
        }
    }

    // 2. Horizon checkpoint: drop flat/weak contenders; extend unresolved positive-UCB contenders
    //    up to `MAX_HORIZON`.
    if test.n >= cur_horizon {
        if cur_horizon >= MAX_HORIZON {
            return BudgetDecision::DropHorizon;
        }
        let ucb = test.ucb_rel(2.0, min_base);
        let t = test.t_stat();
        let min_t = if cur_horizon >= base_h.saturating_mul(2) {
            1.25
        } else {
            0.75
        };
        if test.mean_d > 0.0 && t >= min_t && ucb >= REL_GAIN {
            let next_h = cur_horizon.saturating_add(base_h).min(MAX_HORIZON);
            return BudgetDecision::Extend(next_h);
        }
        return BudgetDecision::DropHorizon;
    }
    BudgetDecision::Keep
}
