//! Reversible 2-step subgoal plan gate (`PlanGateTable`) and Stage 11.2 autonomous
//! predicted-future purpose discovery, controllability (`K_R`), and lead-time control (`purpose`).

pub mod purpose;

use super::evidence::{ActionOutcomeStats, SurpriseMonitor};
use serde::{Deserialize, Serialize};

const PLAN_PROBE_BUDGET: u8 = 6;

/// Lifecycle transition produced by recording an active plan outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlanEvent {
    None,
    Revoked,
    Reactivated,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PlanGate {
    prep: u16,
    goal: u16,
    stats: ActionOutcomeStats,
    #[serde(default)]
    surprise: SurpriseMonitor,
    #[serde(default)]
    vetoed: bool,
    #[serde(default)]
    reentry_stats: ActionOutcomeStats,
    #[serde(default)]
    probe_budget: u8,
}

/// Collection of reversible `(prep -> goal)` 2-step plan gates.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct PlanGateTable {
    gates: Vec<PlanGate>,
}

impl PlanGateTable {
    pub(crate) fn count(&self, prep: u16, goal: u16) -> u64 {
        self.gates
            .iter()
            .find(|g| g.prep == prep && g.goal == goal)
            .map_or(0, |g| g.stats.n_total)
    }

    pub(crate) fn is_vetoed(&self, prep: u16, goal: u16) -> bool {
        self.gates
            .iter()
            .find(|g| g.prep == prep && g.goal == goal)
            .is_some_and(|g| g.vetoed)
    }

    pub(crate) fn allows(&self, prep: u16, goal: u16, allow_probe: bool) -> bool {
        self.gates
            .iter()
            .find(|g| g.prep == prep && g.goal == goal)
            .is_none_or(|g| !g.vetoed || (allow_probe && g.probe_budget > 0))
    }

    /// Update an actively executed `(prep -> goal)` plan outcome; handles both fast surprise/mean
    /// revocation and bounded active probe confirmation.
    pub(crate) fn record_active(&mut self, prep: u16, goal: u16, reward: f64) -> PlanEvent {
        if let Some(g) = self
            .gates
            .iter_mut()
            .find(|g| g.prep == prep && g.goal == goal)
        {
            if !g.vetoed {
                let pred = if g.stats.n_eff < 1.0 {
                    0.5
                } else {
                    g.stats.mean.clamp(0.0, 1.0)
                };
                let err_sq = (reward - pred) * (reward - pred);
                let surprised = g.stats.n_eff >= 6.0 && g.surprise.observe_binary(err_sq);
                g.stats.update(reward);
                if (g.stats.n_eff >= 6.0 && g.stats.mean < 0.45) || surprised {
                    g.vetoed = true;
                    g.surprise.reset_after_revoke();
                    g.reentry_stats = ActionOutcomeStats::default();
                    g.probe_budget = 0;
                    return PlanEvent::Revoked;
                }
            } else if g.probe_budget > 0 {
                g.probe_budget -= 1;
                g.reentry_stats.update(reward);
                if g.reentry_stats.n_total >= 4 && g.reentry_stats.mean >= 0.70 {
                    g.vetoed = false;
                    g.stats = g.reentry_stats.clone();
                    g.surprise = SurpriseMonitor::new();
                    g.reentry_stats = ActionOutcomeStats::default();
                    g.probe_budget = 0;
                    return PlanEvent::Reactivated;
                } else if g.probe_budget == 0 {
                    g.reentry_stats = ActionOutcomeStats::default();
                }
            }
            return PlanEvent::None;
        }
        let mut stats = ActionOutcomeStats::default();
        stats.update(reward);
        self.gates.push(PlanGate {
            prep,
            goal,
            stats,
            surprise: SurpriseMonitor::new(),
            vetoed: false,
            reentry_stats: ActionOutcomeStats::default(),
            probe_budget: 0,
        });
        PlanEvent::None
    }

    /// Record passive trajectory evidence for a vetoed `(prep -> goal)` plan when the caller has
    /// verified structural context match (`q_start --prep--> q_mid != q_start` and `goal` is valid
    /// at `q_mid`). Sufficient positive evidence unlocks a bounded active probe window.
    pub(crate) fn observe_passive_reentry(&mut self, prep: u16, goal: u16, reward: f64) {
        if let Some(g) = self
            .gates
            .iter_mut()
            .find(|g| g.vetoed && g.probe_budget == 0 && g.prep == prep && g.goal == goal)
        {
            g.reentry_stats.update(reward);
            if g.reentry_stats.n_total >= 4 && g.reentry_stats.mean >= 0.70 {
                g.probe_budget = PLAN_PROBE_BUDGET;
                g.reentry_stats = ActionOutcomeStats::default();
            } else if g.reentry_stats.n_total >= 12 && g.reentry_stats.mean < 0.45 {
                g.reentry_stats = ActionOutcomeStats::default();
            }
        }
    }
}
