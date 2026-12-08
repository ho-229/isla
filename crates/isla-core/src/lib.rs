//! `isla-core`: environment-agnostic, pure-CPU sparse event-driven online learner core.
//!
//! Boundary invariant: this crate has ZERO environment, physics, or GUI dependencies.
//! All inputs are anonymous binary sensory frames, actual executed efference copies,
//! scalar online utility/effort, and explicit missingness or disconnect markers.

pub mod events;
pub mod graph;
pub mod memory;
pub mod percept;
pub mod vision;
pub mod zone;
/// Explicit namespace grouping pluggable 2D spatial/visual prior frontends (`events` + `vision` + `percept`),
/// kept strictly separate from the domain-agnostic [`graph`] core.
pub mod sensory_2d {
    pub use crate::events::*;
    pub use crate::percept::*;
    pub use crate::vision::*;
}

use events::{EventLayer, EventView};
use graph::{GraphAblations, GraphConfig, Mode, SparseGraph};
use serde::{Deserialize, Serialize};
use std::fmt;
use vision::{VISUAL_FEAT_DIM, VisualFrontend, quantize_step};

/// Errors returned on boundary-contract or serialization violations.
/// Validation errors never partially mutate learner state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreError {
    InvalidDimensions { width: u16, height: u16 },
    InvalidActionCount { actions: u16 },
    InvalidHoldLength,
    DimensionMismatch { expected: (u16, u16), got: (u16, u16) },
    LengthMismatch { expected: usize, got: usize },
    NonBinaryCell { index: usize, value: u8 },
    InvalidAction { action: u16, num_actions: u16 },
    NonFiniteScalar { field: &'static str },
    Serialization(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid sensory dimensions {width}x{height}")
            }
            Self::InvalidActionCount { actions } => {
                write!(f, "invalid action count {actions} (must be >= 2)")
            }
            Self::InvalidHoldLength => write!(f, "base_hold must be >= 1"),
            Self::DimensionMismatch { expected, got } => {
                write!(f, "expected {}x{} frame, got {}x{}", expected.0, expected.1, got.0, got.1)
            }
            Self::LengthMismatch { expected, got } => {
                write!(f, "expected {expected} cells, got {got}")
            }
            Self::NonBinaryCell { index, value } => {
                write!(f, "non-binary cell value {value} at index {index} (expected 0 or 1)")
            }
            Self::InvalidAction { action, num_actions } => {
                write!(f, "action {action} out of range 0..{num_actions}")
            }
            Self::NonFiniteScalar { field } => write!(f, "non-finite scalar in `{field}`"),
            Self::Serialization(msg) => write!(f, "serialization error: {msg}"),
        }
    }
}

impl std::error::Error for CoreError {}

/// Anonymous binary sensory frame (`cells[y * width + x] in {0, 1}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensoryInput<'a> {
    pub width: u16,
    pub height: u16,
    pub cells: &'a [u8],
}

impl<'a> SensoryInput<'a> {
    #[inline]
    pub const fn new(width: u16, height: u16, cells: &'a [u8]) -> Self {
        Self { width, height, cells }
    }
}

/// Strict per-tick legal input delivered to the learner.
/// No referee labels (`point`, `serve`, `terminal`, `rack`) or simulator geometry exist here.
#[derive(Clone, Copy, Debug)]
pub struct StepInput<'a> {
    /// `None` denotes true sensory missingness / censorship.
    pub frame: Option<SensoryInput<'a>>,
    /// Exact previously executed action (`efference copy`). `None` on initial frame or after a gap.
    pub prev_action: Option<u16>,
    /// Realized scalar online utility.
    pub utility: f32,
    /// Realized scalar action effort cost.
    pub effort: f32,
}

/// Lifecycle state of a context / regime hypothesis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextState {
    /// Single initial slot before any competitive differentiation.
    #[default]
    ProvisionalInitial,
    /// Differentiated into a provisional slot index.
    Provisional(u16),
    /// Suspended / ambiguous (after disconnect or contradiction withdrawal); old slots read-only.
    Unknown,
    /// Competitively confirmed slot index.
    Confirmed(u16),
}

/// Built-in ablation mask enabling single-switch isolation of each architectural layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ablation {
    /// L0 sparse events + minimal local actuator baseline only.
    LocalOnly,
    /// + L1 action-conditioned controllability, local world forecast, and context state.
    WithWorldModel,
    /// + L2 sparse episodic memory and local TD utility predictor.
    WithMemory,
    /// + L3 revocable developmental authority gate (cannot hide upper-layer losses).
    #[default]
    Full,
}

/// Which subsystem authorized the returned action on a tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthoritySource {
    Exploration,
    LocalPolicy,
    UpperProposal,
    UnknownFallback,
}

/// Read-only prospective readout for a candidate action (zero mutation guarantee via `&self`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryOut {
    pub candidate: u16,
    pub predicted_spikes: u32,
    pub predicted_utility: f32,
    pub confidence: f32,
    pub controllability: f32,
    pub context: ContextState,
}

/// Lightweight per-tick diagnostic receipt returned alongside the chosen action.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepStats {
    pub tick: u64,
    pub transition_valid: bool,
    pub action_transition_valid: bool,
    pub onset_spikes: u32,
    pub offset_spikes: u32,
    pub active_cells: u32,
    pub edge_shift: [i32; 2],
    pub edge_visits: u32,
    pub context: ContextState,
    pub upper_authority: f32,
    pub authority: AuthoritySource,
    pub local_action: u16,
    pub chosen_action: u16,
}

fn default_true() -> bool { true }

/// Configuration for a pure-CPU sparse learner instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreConfig {
    pub width: u16,
    pub height: u16,
    pub num_actions: u16,
    pub seed: u64,
    pub base_hold: u8,
    pub ablation: Ablation,
    #[serde(default = "default_true")]
    pub valence_respawn: bool,
    #[serde(default)]
    pub single_slot: bool,
    #[serde(default)]
    pub graph_mode: Mode,
}

impl CoreConfig {
    pub fn new(width: u16, height: u16, num_actions: u16, seed: u64) -> Self {
        Self {
            width,
            height,
            num_actions,
            seed,
            base_hold: 4,
            ablation: Ablation::Full,
            valence_respawn: true,
            single_slot: false,
            graph_mode: Mode::SpikingBinary,
        }
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        let n = usize::from(self.width) * usize::from(self.height);
        if n == 0 || n > usize::from(u16::MAX) {
            return Err(CoreError::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        if self.num_actions < 2 {
            return Err(CoreError::InvalidActionCount {
                actions: self.num_actions,
            });
        }
        if self.base_hold == 0 {
            return Err(CoreError::InvalidHoldLength);
        }
        Ok(())
    }
}

/// Stage-2 pure-CPU closed-loop agent combining explicit isotropic `sensory_2d` visual frontend
/// with the unmodified domain-agnostic [`SparseGraph`] (`Mode::SpikingBinary` primary line).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Agent {
    config: CoreConfig,
    tick: u64,
    rng: u64,
    events: EventLayer,
    vision: VisualFrontend,
    graph: SparseGraph,
    graph_ready: bool,
    graph_events: u64,
    context: ContextState,
    held_action: u16,
    hold_left: u8,
    explore_left: u8,
    explore_random_each: bool,
    stall_ticks: u16,
    since_self_move: u16,
    warmup_ticks: u16,
    rr_cursor: u16,
    action_obs: Vec<u16>,
    last_exec_action: Option<u16>,
    key_streak: u16,
    key_moves: u16,
    prev_key_dir: (i8, i8),
    last_move_dir: (i8, i8),
    missing_ticks: u64,
    reconnect_count: u64,
    action_transitions: u64,
    cumulative_utility: f64,
    cumulative_effort: f64,
}

impl Agent {
    pub fn new(config: CoreConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let events = EventLayer::new(config.width, config.height)?;
        let vision = VisualFrontend::new(config.width, config.height, config.num_actions, config.valence_respawn);
        let gcfg = GraphConfig::new(VISUAL_FEAT_DIM, config.num_actions, config.seed, config.graph_mode)
            .with_ablations(GraphAblations { single_slot: config.single_slot, ..Default::default() });
        let graph = SparseGraph::new(gcfg)?;
        let rng = config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        Ok(Self {
            config,
            tick: 0,
            rng,
            events,
            vision,
            graph,
            graph_ready: false,
            graph_events: 0,
            context: ContextState::ProvisionalInitial,
            held_action: 0,
            hold_left: 0,
            explore_left: 0,
            explore_random_each: false,
            stall_ticks: 0,
            since_self_move: 0,
            warmup_ticks: 0,
            rr_cursor: 0,
            action_obs: vec![0; usize::from(config.num_actions)],
            last_exec_action: None,
            key_streak: 0,
            key_moves: 0,
            prev_key_dir: (0, 0),
            last_move_dir: (0, 0),
            missing_ticks: 0,
            reconnect_count: 0,
            action_transitions: 0,
            cumulative_utility: 0.0,
            cumulative_effort: 0.0,
        })
    }

    #[inline] pub fn config(&self) -> CoreConfig { self.config }
    #[inline] pub fn tick(&self) -> u64 { self.tick }
    #[inline] pub fn context(&self) -> ContextState { self.context }
    #[inline] pub fn event_layer(&self) -> &EventLayer { &self.events }
    #[inline] pub fn event_view(&self) -> EventView<'_> { self.events.view() }
    #[inline] pub fn action_transitions(&self) -> u64 { self.action_transitions }
    #[inline] pub fn missing_ticks(&self) -> u64 { self.missing_ticks }
    #[inline] pub fn reconnect_count(&self) -> u64 { self.reconnect_count }
    #[inline] pub fn graph(&self) -> &SparseGraph { &self.graph }
    #[inline] pub fn self_found(&self) -> bool { self.vision.self_found() }
    #[inline] pub fn graph_events(&self) -> u64 { self.graph_events }

    fn clear_transient(&mut self) {
        self.hold_left = 0; self.explore_left = 0; self.explore_random_each = false;
        self.stall_ticks = 0; self.since_self_move = 0; self.last_exec_action = None;
        self.key_streak = 0; self.key_moves = 0; self.prev_key_dir = (0, 0); self.last_move_dir = (0, 0);
    }

    /// Real camera / apparatus disconnect. Breaks single-tick transition continuity and transient
    /// motor hold, while preserving slow consolidated statistics and context windows across reconnects.
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        self.events.reconnect(opening)?;
        self.vision.reconnect(opening);
        self.graph.reconnect(&[0u8; VISUAL_FEAT_DIM])?;
        self.graph_ready = true;
        self.context = self.graph.context();
        self.clear_transient();
        self.reconnect_count += 1;
        Ok(())
    }

    /// Explicit missing / censored sensory interval: no sensory injection, no learning,
    /// transient continuity cleared.
    pub fn missing(&mut self) {
        self.events.clear_continuity();
        self.vision.clear_continuity();
        self.graph.missing();
        self.graph_ready = false;
        self.clear_transient();
        self.missing_ticks += 1;
    }

    /// Advance the learner by one legal physical tick and emit the next executed action proposal.
    pub fn step(&mut self, input: StepInput<'_>, learn: bool) -> Result<(u16, StepStats), CoreError> {
        if let Some(a) = input.prev_action
            && a >= self.config.num_actions
        {
            return Err(CoreError::InvalidAction {
                action: a,
                num_actions: self.config.num_actions,
            });
        }
        if !input.utility.is_finite() {
            return Err(CoreError::NonFiniteScalar { field: "utility" });
        }
        if !input.effort.is_finite() {
            return Err(CoreError::NonFiniteScalar { field: "effort" });
        }
        if let Some(frame) = input.frame {
            self.events.validate(frame)?;
        }

        self.tick += 1;
        let use_graph = self.config.ablation != Ablation::LocalOnly;
        let mut graph_visits = 0u32;
        let (transition_valid, action_transition_valid, onset_spikes, offset_spikes, active_cells, edge_shift, self_found) =
            match input.frame {
                None => {
                    self.missing();
                    (false, false, 0, 0, 0, [0, 0], false)
                }
                Some(frame) => {
                    let ev = self.events.observe(frame)?;
                    let tv = ev.transition_valid;
                    let atv = tv && input.prev_action.is_some();
                    let os = ev.onset.len() as u32;
                    let fs = ev.offset.len() as u32;
                    let ac = ev.active_cells;
                    let sh = ev.edge_shift;
                    if learn && atv {
                        self.action_transitions += 1;
                    }
                    self.cumulative_utility += f64::from(input.utility);
                    self.cumulative_effort += f64::from(input.effort);

                    match input.prev_action {
                        Some(a) if self.last_exec_action == Some(a) => self.key_streak = self.key_streak.saturating_add(1),
                        Some(a) => {
                            self.prev_key_dir = if self.since_self_move <= 6 { self.last_move_dir } else { (0, 0) };
                            self.last_exec_action = Some(a);
                            self.key_streak = 1;
                            self.key_moves = 0;
                        }
                        None => { self.last_exec_action = None; self.key_streak = 0; self.key_moves = 0; self.prev_key_dir = (0, 0); }
                    }
                    let eff_clean = self.config.base_hold <= 1 || self.key_streak >= 3;
                    let clean_pa = if eff_clean { input.prev_action } else { None };
                    let mut sf = false;
                    if use_graph {
                        let uncertain = self.context == ContextState::Unknown || self.graph.is_paused();
                        let vs = self.vision.observe(frame, clean_pa, input.utility, learn, uncertain);
                        sf = vs.self_found;
                        let move_dir = (vs.bits[1] as i8 - vs.bits[0] as i8, vs.bits[3] as i8 - vs.bits[2] as i8);
                        if vs.self_moved {
                            self.stall_ticks = 0;
                            self.since_self_move = 0;
                            if vs.clean_self_move {
                                self.key_moves = self.key_moves.saturating_add(1);
                                self.last_move_dir = move_dir;
                            }
                        } else {
                            self.since_self_move = self.since_self_move.saturating_add(1);
                            let want_move = if self.config.base_hold > 1 {
                                self.vision.trying_to_move() && !self.vision.aligned_with_focus()
                            } else {
                                self.vision.trying_to_move() || (self.vision.has_focus() && !self.vision.aligned_with_focus())
                            };
                            if sf && want_move { self.stall_ticks = self.stall_ticks.saturating_add(1); }
                            else { self.stall_ticks = 0; }
                        }
                        let coast_ambig = self.config.base_hold > 1
                            && self.key_streak < 8
                            && self.key_moves == 1
                            && self.prev_key_dir != (0, 0)
                            && move_dir == self.prev_key_dir;
                        let stay_sample = self.config.base_hold > 1
                            && vs.unobstructed_stay
                            && self.since_self_move >= 22
                            && self.key_streak >= 22
                            && self.key_streak % 22 == 0;
                        let feed_action = ((vs.clean_self_move && !coast_ambig) || stay_sample) && eff_clean && clean_pa.is_some();
                        if !self.graph_ready {
                            self.graph.reconnect(&vs.bits)?;
                            self.graph_ready = true;
                        } else if feed_action || input.utility != 0.0 {
                            let (prev_ctx, prev_paused) = (self.context, self.graph.is_paused());
                            let pa = if feed_action { clean_pa } else { None };
                            let gout = self.graph.step(Some(&vs.bits), pa, input.utility, input.effort, learn)?;
                            graph_visits = gout.edge_visits;
                            self.context = gout.context;
                            if self.context != prev_ctx || (!prev_paused && gout.paused) {
                                self.vision.clear_blocked();
                            }
                            if let Some(a) = pa {
                                self.graph_events += 1;
                                let c = &mut self.action_obs[usize::from(a)];
                                *c = c.saturating_add(1);
                            }
                        }
                    }
                    (tv, atv, os, fs, ac, sh, sf)
                }
            };

        let warm_cap = self.config.num_actions.saturating_mul(u16::from(self.config.base_hold)).saturating_mul(6);
        let needs_warmup = input.frame.is_some()
            && use_graph
            && self_found
            && self.action_obs.iter().any(|&c| c < 3)
            && self.warmup_ticks < warm_cap;
        let local_action = if needs_warmup {
            self.warmup_ticks = self.warmup_ticks.saturating_add(1);
            self.next_round_robin_action()
        } else {
            self.next_exploration_action()
        };
        let (chosen_action, authority, upper_authority) = if input.frame.is_none() {
            self.vision.set_last_pred_dir(None);
            (local_action, AuthoritySource::UnknownFallback, 0.0)
        } else if !use_graph || !self_found || needs_warmup {
            self.vision.set_last_pred_dir(None);
            (local_action, AuthoritySource::Exploration, 0.0)
        } else {
            self.select_graph_action(local_action)
        };

        let stats = StepStats {
            tick: self.tick,
            transition_valid,
            action_transition_valid,
            onset_spikes,
            offset_spikes,
            active_cells,
            edge_shift,
            edge_visits: onset_spikes + offset_spikes + graph_visits,
            context: self.context,
            upper_authority,
            authority,
            local_action,
            chosen_action,
        };
        Ok((chosen_action, stats))
    }

    fn select_graph_action(&mut self, fallback: u16) -> (u16, AuthoritySource, f32) {
        let na = self.config.num_actions;
        let mut motions = Vec::with_capacity(usize::from(na));
        let mut max_mag = 0.0f32;
        for a in 0..na {
            let q = self.graph.query_depth(a, 1).expect("valid action");
            let dx = q.step1_probs[1] - q.step1_probs[0];
            let dy = q.step1_probs[3] - q.step1_probs[2];
            let mag = dx.abs() + dy.abs();
            if mag > max_mag { max_mag = mag; }
            motions.push((dx, dy));
        }
        if max_mag < 0.25 || !self.vision.has_focus() {
            self.vision.set_last_pred_dir(None);
            return (fallback, AuthoritySource::Exploration, 0.0);
        }
        let stall_lim = if self.config.base_hold > 1 { u16::from(self.config.base_hold).saturating_mul(5) } else { 4 };
        let stalled = self.stall_ticks >= stall_lim;
        let eps_num: u32 = if self.context == ContextState::Unknown || self.graph.is_paused() {
            500
        } else if stalled {
            self.stall_ticks = 0;
            1000
        } else if self.config.base_hold > 1 {
            8
        } else {
            40
        };
        if self.explore_left == 0 && self.next_u32() % 1000 < eps_num {
            let pick = if stalled && na > 1 && let Some(prev) = self.last_exec_action {
                (prev + 1 + (self.next_u32() % u32::from(na - 1)) as u16) % na
            } else {
                (self.next_u32() % u32::from(na)) as u16
            };
            self.held_action = pick;
            if stalled && self.config.base_hold > 1 {
                self.explore_left = self.config.base_hold.saturating_mul(2);
                self.explore_random_each = false;
            } else if stalled {
                self.explore_left = 3;
                self.explore_random_each = true;
            } else {
                self.explore_left = self.config.base_hold.max(1);
                self.explore_random_each = false;
            }
            self.hold_left = self.explore_left;
        }
        if self.explore_left > 0 {
            let act = if self.explore_random_each && self.explore_left < 3 {
                (self.next_u32() % u32::from(na)) as u16
            } else {
                self.held_action
            };
            self.explore_left -= 1;
            let (dx, dy) = motions[usize::from(act)];
            let qd = quantize_step(dx, dy);
            self.vision.set_last_pred_dir(if qd == (0, 0) { None } else { Some(qd) });
            return (act, AuthoritySource::Exploration, 0.0);
        }
        let mut best_a = 0u16;
        let mut best_s = f32::NEG_INFINITY;
        for (i, &(dx, dy)) in motions.iter().enumerate() {
            let s = self.vision.score_motion(dx, dy);
            if s > best_s { best_s = s; best_a = i as u16; }
        }
        let (dx, dy) = motions[usize::from(best_a)];
        let qd = quantize_step(dx, dy);
        self.vision.set_last_pred_dir(if qd == (0, 0) { None } else { Some(qd) });
        (best_a, AuthoritySource::UpperProposal, max_mag.min(1.0))
    }

    /// Strictly read-only prospective query for a candidate action.
    pub fn query(&self, candidate: u16) -> Result<QueryOut, CoreError> {
        if candidate >= self.config.num_actions {
            return Err(CoreError::InvalidAction {
                action: candidate,
                num_actions: self.config.num_actions,
            });
        }
        let q = self.graph.query_depth(candidate, 1)?;
        let dx = q.step1_probs[1] - q.step1_probs[0];
        let dy = q.step1_probs[3] - q.step1_probs[2];
        let pred_spikes = q.step1_probs.iter().filter(|&&p| p >= 0.5).count() as u32;
        Ok(QueryOut {
            candidate,
            predicted_spikes: pred_spikes,
            predicted_utility: q.predicted_utility,
            confidence: (dx.abs() + dy.abs()).min(1.0),
            controllability: self.vision.controllability(),
            context: self.context,
        })
    }

    /// Serialize complete graph state (valid at any mid-run tick).
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string()))
    }

    /// Restore complete graph state from bytes produced by [`Self::save_bytes`].
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let agent: Self =
            serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        agent.config.validate()?;
        let expected = usize::from(agent.config.width) * usize::from(agent.config.height);
        if usize::from(agent.events.width()) * usize::from(agent.events.height()) != expected {
            return Err(CoreError::DimensionMismatch {
                expected: (agent.config.width, agent.config.height),
                got: (agent.events.width(), agent.events.height()),
            });
        }
        Ok(agent)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng >> 32) as u32
    }

    #[inline]
    fn next_round_robin_action(&mut self) -> u16 {
        let na = self.config.num_actions;
        if self.hold_left == 0 {
            for _ in 0..na {
                let cand = self.rr_cursor % na;
                self.rr_cursor = (self.rr_cursor + 1) % na;
                if self.action_obs[usize::from(cand)] < 3 {
                    self.held_action = cand;
                    break;
                }
            }
            self.hold_left = self.config.base_hold;
        }
        self.hold_left -= 1;
        self.held_action
    }

    #[inline]
    fn next_exploration_action(&mut self) -> u16 {
        if self.hold_left == 0 {
            let r = self.next_u32();
            self.held_action = (r % u32::from(self.config.num_actions)) as u16;
            self.hold_left = self.config.base_hold;
        }
        self.hold_left -= 1;
        self.held_action
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot_frame(w: usize, h: usize, x: usize, y: usize) -> Vec<u8> {
        let mut cells = vec![0u8; w * h];
        cells[y * w + x] = 1;
        cells
    }

    #[test]
    fn rejects_invalid_frames_without_mutating_state() {
        let cfg = CoreConfig::new(4, 3, 3, 7);
        let mut agent = Agent::new(cfg).unwrap();
        let snap = agent.save_bytes().unwrap();

        let bad_val = vec![0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert!(matches!(
            agent.reconnect(SensoryInput::new(4, 3, &bad_val)),
            Err(CoreError::NonBinaryCell { index: 2, value: 2 })
        ));
        assert_eq!(agent.save_bytes().unwrap(), snap);

        let short = vec![0u8; 5];
        assert!(matches!(
            agent.step(
                StepInput {
                    frame: Some(SensoryInput::new(4, 3, &short)),
                    prev_action: None,
                    utility: 0.0,
                    effort: 0.0,
                },
                true,
            ),
            Err(CoreError::LengthMismatch { expected: 12, got: 5 })
        ));
        assert_eq!(agent.save_bytes().unwrap(), snap);

        let ok = dot_frame(4, 3, 1, 1);
        assert!(matches!(
            agent.step(
                StepInput {
                    frame: Some(SensoryInput::new(4, 3, &ok)),
                    prev_action: Some(3),
                    utility: 0.0,
                    effort: 0.0,
                },
                true,
            ),
            Err(CoreError::InvalidAction { action: 3, num_actions: 3 })
        ));
        assert_eq!(agent.save_bytes().unwrap(), snap);

        assert!(matches!(
            agent.step(
                StepInput {
                    frame: Some(SensoryInput::new(4, 3, &ok)),
                    prev_action: None,
                    utility: f32::NAN,
                    effort: 0.0,
                },
                true,
            ),
            Err(CoreError::NonFiniteScalar { field: "utility" })
        ));
        assert_eq!(agent.save_bytes().unwrap(), snap);
    }

    #[test]
    fn sparse_events_track_direction_duplicates_and_gaps() {
        let mut layer = EventLayer::new(6, 5).unwrap();
        let f0 = dot_frame(6, 5, 2, 2);
        let v0 = layer.observe(SensoryInput::new(6, 5, &f0)).unwrap();
        assert!(!v0.transition_valid);
        assert_eq!(v0.spike_count(), 0);
        assert_eq!(v0.active_cells, 1);

        // Duplicate frame emits zero spikes.
        let v_dup = layer.observe(SensoryInput::new(6, 5, &f0)).unwrap();
        assert!(v_dup.transition_valid);
        assert_eq!(v_dup.spike_count(), 0);
        assert_eq!(v_dup.edge_shift, [0, 0]);

        // Shift right (+x).
        let f_r = dot_frame(6, 5, 3, 2);
        let v_r = layer.observe(SensoryInput::new(6, 5, &f_r)).unwrap();
        assert_eq!(v_r.edge_shift, [1, 0]);
        assert_eq!(v_r.onset.len(), 1);
        assert_eq!(v_r.offset.len(), 1);

        // Shift up (-y).
        let f_u = dot_frame(6, 5, 3, 1);
        let v_u = layer.observe(SensoryInput::new(6, 5, &f_u)).unwrap();
        assert_eq!(v_u.edge_shift, [0, -1]);

        // Gap clears continuity; next observation produces no fake cross-gap transition.
        layer.clear_continuity();
        let f_jump = dot_frame(6, 5, 0, 4);
        let v_after_gap = layer.observe(SensoryInput::new(6, 5, &f_jump)).unwrap();
        assert!(!v_after_gap.transition_valid);
        assert_eq!(v_after_gap.spike_count(), 0);
    }

    #[test]
    fn query_is_read_only_and_mid_run_checkpoint_continues_identically() {
        let cfg = CoreConfig::new(8, 6, 4, 2340);
        let mut a = Agent::new(cfg).unwrap();
        let open = dot_frame(8, 6, 1, 1);
        a.reconnect(SensoryInput::new(8, 6, &open)).unwrap();

        let mut prev_act = None;
        for t in 0..37usize {
            let f = dot_frame(8, 6, (t + 1) % 8, (t / 3) % 6);
            let frame = if t == 19 { None } else { Some(SensoryInput::new(8, 6, &f)) };
            let (act, _) = a
                .step(
                    StepInput {
                        frame,
                        prev_action: prev_act,
                        utility: if t % 11 == 0 { 0.5 } else { 0.0 },
                        effort: 0.01,
                    },
                    true,
                )
                .unwrap();
            prev_act = if frame.is_some() { Some(act) } else { None };
        }

        // Read-only queries cannot alter serialized state.
        let saved = a.save_bytes().unwrap();
        for cand in 0..4 {
            let q = a.query(cand).unwrap();
            assert_eq!(q.candidate, cand);
        }
        assert!(a.query(4).is_err());
        assert_eq!(a.save_bytes().unwrap(), saved);

        // Restore mid-run (without calling reconnect!) and verify identical continuation.
        let mut b = Agent::load_bytes(&saved).unwrap();
        assert_eq!(a, b);
        for t in 37..128usize {
            if t == 80 {
                let re = dot_frame(8, 6, 4, 4);
                a.reconnect(SensoryInput::new(8, 6, &re)).unwrap();
                b.reconnect(SensoryInput::new(8, 6, &re)).unwrap();
                prev_act = None;
            }
            let f = dot_frame(8, 6, (t * 3) % 8, (t * 5) % 6);
            let inp = StepInput {
                frame: if t == 60 { None } else { Some(SensoryInput::new(8, 6, &f)) },
                prev_action: prev_act,
                utility: if t % 13 == 0 { -0.65 } else { 0.0 },
                effort: 0.0,
            };
            let ra = a.step(inp, t % 2 == 0).unwrap();
            let rb = b.step(inp, t % 2 == 0).unwrap();
            assert_eq!(ra, rb);
            prev_act = if inp.frame.is_some() { Some(ra.0) } else { None };
        }
        assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());
    }

    #[test]
    fn no_action_transition_without_executed_action_and_utility_isolated_from_l0() {
        let cfg = CoreConfig::new(6, 5, 3, 42);
        let mut a1 = Agent::new(cfg).unwrap();
        let mut a2 = a1.clone();
        for t in 0..32usize {
            let f = dot_frame(6, 5, t % 6, (t / 2) % 5);
            let u1 = if t % 5 == 0 { 1.0 } else { 0.0 };
            let u2 = if t % 7 == 0 { -0.65 } else { 0.0 };
            let (_, s1) = a1
                .step(
                    StepInput {
                        frame: Some(SensoryInput::new(6, 5, &f)),
                        prev_action: None,
                        utility: u1,
                        effort: 0.0,
                    },
                    true,
                )
                .unwrap();
            let (_, s2) = a2
                .step(
                    StepInput {
                        frame: Some(SensoryInput::new(6, 5, &f)),
                        prev_action: None,
                        utility: u2,
                        effort: 0.25,
                    },
                    true,
                )
                .unwrap();
            assert!(!s1.action_transition_valid);
            assert_eq!(s1.onset_spikes, s2.onset_spikes);
            assert_eq!(s1.edge_shift, s2.edge_shift);
        }
        assert_eq!(a1.action_transitions(), 0);
        assert_eq!(a1.event_layer(), a2.event_layer());
    }
}
