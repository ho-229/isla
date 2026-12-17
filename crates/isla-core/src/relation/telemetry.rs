//! Read-only observational telemetry for internal learning actions, compute cost,
//! and multi-horizon post-action loss curves (`[8, 32, 128, 512]`).
//!
//! Strictly observational in Stage 8: zero influence on predictions, nominations,
//! actions, or updates. Incomplete horizons stay `None` (`Unknown`), never zero-filled.

use super::evidence::Perm;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

fn default_state_eval_budget() -> usize {
    24
}

/// Second-order `Think`-budget nomination priority.
///
/// Controls ONLY shadow-pool ordering in `LatchBank::nominate`; has zero authority to bypass
/// `PrequentialTest` or grant `Predict`/`Act` permissions to first-order hypotheses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThinkPolicy {
    /// Prioritize `dormant` library hypotheses (direct + constructive) before fresh exploration.
    #[default]
    ReuseFirst,
    /// Prioritize fresh exploratory candidate families before `dormant` library hypotheses.
    ExploreFirst,
}

impl ThinkPolicy {
    pub fn to_action(self) -> u16 {
        match self {
            Self::ReuseFirst => 0,
            Self::ExploreFirst => 1,
        }
    }

    pub fn from_action(act: u16) -> Self {
        if act == 0 {
            Self::ReuseFirst
        } else {
            Self::ExploreFirst
        }
    }
}

/// Strictly observable, task-agnostic internal cognitive features extracted from a
/// first-order `RelationAgent` for second-order self-monitoring (zero oracle/world labels).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InternalStateFeatures {
    /// `dormant_latches / MAX_DORMANT_LATCHES` in `[0, 1]`.
    pub dormant_fill: f64,
    /// `active_latches / MAX_LATCHES` in `[0, 1]`.
    pub active_fill: f64,
    /// Normalized live continuous error `clamp(recent_mse / scale_var, 0, 4) / 4`.
    pub live_err_norm: f64,
    /// Unlabeled EMA fraction of recent steps where at least one `dormant` trigger matched.
    pub dormant_trigger_rate: f64,
    /// Unlabeled EMA standardized L2 shift of continuous inputs relative to `OnlineZNorm` in `[0, 1]`.
    pub obs_shift_norm: f64,
    /// `1` if `dormant_latches > 0`, else `0`.
    pub has_dormant: u8,
    /// `1` if a local revocation occurred within the last 64 ticks, else `0`.
    pub recent_revoke: u8,
    /// Best live confidence-shrunk relative MSE reduction (`clamp(rel_reduction, 0, 1) * t / (t + 2)`,
    /// `n >= 4`) among dormant-origin shadows currently in `LatchBank`'s `Think` pool
    /// (zero extra compute; strictly from already-billed prospective evaluations).
    #[serde(default)]
    pub dormant_probe_traction: f64,
    /// Best live confidence-shrunk relative MSE reduction (`clamp(rel_reduction, 0, 1) * t / (t + 2)`,
    /// `n >= 4`) among fresh-origin shadows currently in `LatchBank`'s `Think` pool
    /// (zero extra compute; strictly from already-billed prospective evaluations).
    #[serde(default)]
    pub fresh_probe_traction: f64,
}

impl InternalStateFeatures {
    /// Fixed-order 5D continuous internal feature vector (Stage 10 backward-compatible).
    pub fn as_cont_vec(&self) -> [f64; 5] {
        [
            self.dormant_fill,
            self.active_fill,
            self.live_err_norm,
            self.dormant_trigger_rate,
            self.obs_shift_norm,
        ]
    }

    /// Extended 7D continuous internal feature vector appending already-paid `Think`-pool
    /// diagnostic traction (`[dormant_probe_traction, fresh_probe_traction]`).
    pub fn as_extended_cont_vec(&self) -> [f64; 7] {
        [
            self.dormant_fill,
            self.active_fill,
            self.live_err_norm,
            self.dormant_trigger_rate,
            self.obs_shift_norm,
            self.dormant_probe_traction,
            self.fresh_probe_traction,
        ]
    }

    /// Fixed-order discrete internal feature flags (`[has_dormant, recent_revoke]`).
    pub fn as_disc_vec(&self) -> [u8; 2] {
        [self.has_dormant, self.recent_revoke]
    }
}

/// Configuration for `RelationAgent`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RelationConfig {
    pub cont_dim: usize,
    pub disc_dim: usize,
    pub num_actions: usize,
    pub out_dim: usize,
    pub binary_target: bool,
    pub enable_latch: bool,
    #[serde(default = "default_true")]
    pub enable_recurrent_states: bool,
    #[serde(default = "default_true")]
    pub enable_prev_state: bool,
    #[serde(default = "default_true")]
    pub enable_compound_think: bool,
    #[serde(default = "default_true")]
    pub enable_dormant_constructive: bool,
    #[serde(default = "default_true")]
    pub adaptive_verification_budget: bool,
    #[serde(default = "default_state_eval_budget")]
    pub state_eval_budget: usize,
    #[serde(default)]
    pub fixed_verification_horizon: u32,
    #[serde(default)]
    pub think_policy: ThinkPolicy,
    pub enable_modes: bool,
    pub enable_bisim: bool,
    pub enable_geo_predicates: bool,
    #[serde(default)]
    pub enable_spatial_regimes: bool,
    pub allow_concept_freeze: bool,
    pub scalar_surprise_only: bool,
    pub scalar_surprise_zero_center: bool,
    pub isotropic_metric_only: bool,
    #[serde(default)]
    pub halfspace_only: bool,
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
            enable_latch: cont_dim > 0 || num_actions > 0,
            enable_recurrent_states: true,
            enable_prev_state: true,
            enable_compound_think: true,
            enable_dormant_constructive: true,
            adaptive_verification_budget: true,
            state_eval_budget: default_state_eval_budget(),
            fixed_verification_horizon: 0,
            think_policy: ThinkPolicy::ReuseFirst,
            enable_modes: disc_dim > 0 || num_actions > 0,
            enable_bisim: true,
            enable_geo_predicates: false,
            enable_spatial_regimes: cont_dim > 0,
            allow_concept_freeze: true,
            scalar_surprise_only: false,
            scalar_surprise_zero_center: false,
            isotropic_metric_only: false,
            halfspace_only: false,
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
            enable_recurrent_states: true,
            enable_prev_state: true,
            enable_compound_think: true,
            enable_dormant_constructive: true,
            adaptive_verification_budget: true,
            state_eval_budget: default_state_eval_budget(),
            fixed_verification_horizon: 0,
            think_policy: ThinkPolicy::ReuseFirst,
            enable_modes: disc_dim > 0 || num_actions > 0,
            enable_bisim: true,
            enable_geo_predicates: cont_dim > 0,
            enable_spatial_regimes: false,
            allow_concept_freeze: true,
            scalar_surprise_only: false,
            scalar_surprise_zero_center: false,
            isotropic_metric_only: false,
            halfspace_only: false,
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
    pub dormant_latches: usize,
    pub concepts_stored: usize,
    pub promoted_relations: u64,
    pub promoted_predicates: u64,
    pub concept_evolutions: u64,
    pub library_reactivations: u64,
    pub revocations: u64,
    pub bisim_merged: u64,
    pub pruned_unreachable: u64,
    pub unknown_blocks: u64,
    pub shared_pairs: usize,
    pub coalition_joins: u64,
    pub coalition_exits: u64,
    pub plan_reactivations: u64,
    pub validated_symmetries: usize,
    #[serde(default)]
    pub budget_extensions: u64,
    #[serde(default)]
    pub budget_early_drops: u64,
    #[serde(default)]
    pub swap_replacements: u64,
    #[serde(default)]
    pub compound_promotions: u64,
    #[serde(default)]
    pub dormant_constructive_reactivations: u64,
    #[serde(default)]
    pub dep_protected_skips: u64,
}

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
    LatchDemote,
    LatchReactivate,
    CoalitionJoin,
    CoalitionExit,
    PlanRevoke,
    PlanReactivate,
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
    pub coalition_evals: u64,
    pub concept_proposals: u64,
    pub concept_promotions: u64,
    pub concept_evolutions: u64,
    pub local_revocations: u64,
    pub library_reactivations: u64,
    pub latch_demotions: u64,
    pub latch_reactivations: u64,
    pub coalition_joins: u64,
    pub coalition_exits: u64,
    pub plan_revocations: u64,
    pub plan_reactivations: u64,
    #[serde(default)]
    pub budget_extensions: u64,
    #[serde(default)]
    pub budget_early_drops: u64,
    #[serde(default)]
    pub swap_replacements: u64,
    #[serde(default)]
    pub compound_promotions: u64,
    #[serde(default)]
    pub dormant_constructive_reactivations: u64,
    #[serde(default)]
    pub dep_protected_skips: u64,
    pub events: Vec<LearningEvent>,
}

impl LearningTelemetry {
    pub fn total_candidate_evals(&self) -> u64 {
        self.shadow_evals_geo
            .saturating_add(self.shadow_evals_mode)
            .saturating_add(self.shadow_evals_latch)
            .saturating_add(self.reverify_evals)
            .saturating_add(self.coalition_evals)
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
