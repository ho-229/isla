//! Read-only observational telemetry for internal learning actions, compute cost,
//! and multi-horizon post-action loss curves (`[8, 32, 128, 512]`).
//!
//! Strictly observational in Stage 8: zero influence on predictions, nominations,
//! actions, or updates. Incomplete horizons stay `None` (`Unknown`), never zero-filled.

use serde::{Deserialize, Serialize};

/// Multi-horizon post-action evaluation windows (in learning ticks).
pub const EVENT_HORIZONS: [u64; 4] = [8, 32, 128, 512];
const MAX_EVENTS: usize = 64;

/// Discrete internal learning action / transition logged passively for accounting and Stage 9 baselines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LearningActionKind {
    ConceptPromote,
    ConceptEvolve,
    LibraryReactivate,
    LocalRevoke,
    ModeSplit,
    LatchPromote,
    QuotientMinimize,
}

/// Passive record of an internal learning transition and its realized post-action average loss.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LearningEvent {
    pub tick: u64,
    pub kind: LearningActionKind,
    pub cost_evals: u64,
    pub loss_before: f64,
    pub horizon_loss: [Option<f64>; 4],
    accum_loss: f64,
    accum_n: u64,
}

/// Passive compute & multi-horizon outcome ledger (zero control authority).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LearningTelemetry {
    pub shadow_evals_geo: u64,
    pub shadow_evals_mode: u64,
    pub shadow_evals_latch: u64,
    pub reverify_evals: u64,
    pub concept_proposals: u64,
    pub concept_promotions: u64,
    pub concept_evolutions: u64,
    pub local_revocations: u64,
    pub library_reactivations: u64,
    pub events: Vec<LearningEvent>,
}

impl LearningTelemetry {
    pub fn total_candidate_evals(&self) -> u64 {
        self.shadow_evals_geo
            .saturating_add(self.shadow_evals_mode)
            .saturating_add(self.shadow_evals_latch)
            .saturating_add(self.reverify_evals)
    }

    pub fn record_event(
        &mut self,
        tick: u64,
        kind: LearningActionKind,
        cost_evals: u64,
        loss_before: f64,
    ) {
        if self.events.len() >= MAX_EVENTS {
            self.events.remove(0);
        }
        self.events.push(LearningEvent {
            tick,
            kind,
            cost_evals,
            loss_before,
            horizon_loss: [None; 4],
            accum_loss: 0.0,
            accum_n: 0,
        });
    }

    pub fn observe_step_loss(&mut self, loss: f64) {
        let clamped = loss.max(0.0);
        for ev in &mut self.events {
            if ev.horizon_loss[3].is_some() {
                continue;
            }
            ev.accum_n = ev.accum_n.saturating_add(1);
            ev.accum_loss += clamped;
            for (h_idx, &h) in EVENT_HORIZONS.iter().enumerate() {
                if ev.accum_n == h && ev.horizon_loss[h_idx].is_none() {
                    ev.horizon_loss[h_idx] = Some(ev.accum_loss / (h as f64));
                }
            }
        }
    }
}
