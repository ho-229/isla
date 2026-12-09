//! `isla-core`: environment-agnostic, pure-CPU sparse event-driven online learner core.
//!
//! Single unified closed-loop player [`Agent`] composing:
//! - Domain-agnostic [`graph::SparseGraph`] (self action->motion + external autonomous object prediction);
//! - Multi-zone [`zone::ZoneGraph`] (emergent `Assembly` research substrate);
//! - Reusable [`percept`] primitives (`MotionCompLayer`, `AppearanceValenceNet`, `EpisodicMemory`,
//!   `AuthorityGate` L3, `SelfMonitor`, `rollout_external_target`);
//! - Single canonical isotropic 2D visual frontend [`vision::VisualFrontend`] (`ZERO` duplicate agents).

pub mod agency;
pub mod events;
pub mod graph;
pub mod percept;
pub mod planner2d;
pub mod recruit;
pub mod stream;
pub mod vision;
pub mod zone;
pub mod sensory_2d { pub use crate::events::*; pub use crate::percept::*; pub use crate::vision::*; }

use agency::{AgencyConfig, AgencyMode, ReafferenceField};
use events::{EventLayer, EventView};
use graph::{GraphAblations, GraphConfig, Mode, SparseGraph};
use percept::{SelfMonitor, argmax, rollout_external_target};
use serde::{Deserialize, Serialize};
use std::fmt;
use vision::{VISUAL_FEAT_DIM, VisualFrontend, quantize_step};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreError {
    InvalidDimensions { width: u16, height: u16 }, InvalidActionCount { actions: u16 }, InvalidHoldLength,
    DimensionMismatch { expected: (u16, u16), got: (u16, u16) }, LengthMismatch { expected: usize, got: usize },
    NonBinaryCell { index: usize, value: u8 }, InvalidAction { action: u16, num_actions: u16 },
    NonFiniteScalar { field: &'static str }, Serialization(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => write!(f, "invalid sensory dimensions {width}x{height}"),
            Self::InvalidActionCount { actions } => write!(f, "invalid action count {actions} (must be >= 2)"),
            Self::InvalidHoldLength => write!(f, "base_hold must be >= 1"),
            Self::DimensionMismatch { expected, got } => write!(f, "expected {}x{} frame, got {}x{}", expected.0, expected.1, got.0, got.1),
            Self::LengthMismatch { expected, got } => write!(f, "expected {expected} cells, got {got}"),
            Self::NonBinaryCell { index, value } => write!(f, "non-binary cell value {value} at index {index} (expected 0 or 1)"),
            Self::InvalidAction { action, num_actions } => write!(f, "action {action} out of range 0..{num_actions}"),
            Self::NonFiniteScalar { field } => write!(f, "non-finite scalar in `{field}`"),
            Self::Serialization(msg) => write!(f, "serialization error: {msg}"),
        }
    }
}
impl std::error::Error for CoreError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensoryInput<'a> { pub width: u16, pub height: u16, pub cells: &'a [u8] }
impl<'a> SensoryInput<'a> { #[inline] pub const fn new(width: u16, height: u16, cells: &'a [u8]) -> Self { Self { width, height, cells } } }

#[derive(Clone, Copy, Debug)]
pub struct StepInput<'a> { pub frame: Option<SensoryInput<'a>>, pub prev_action: Option<u16>, pub utility: f32, pub effort: f32 }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextState { #[default] ProvisionalInitial, Provisional(u16), Unknown, Confirmed(u16) }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ablation { LocalOnly, WithWorldModel, WithMemory, #[default] Full }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthoritySource { Exploration, LocalPolicy, Verification, UpperProposal, UnknownFallback }

/// Active verification policy (default `Disagreement`; others for controlled ablation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerifyMode { #[default] Disagreement, RandomOnly, Disabled, Always }

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryOut { pub candidate: u16, pub predicted_spikes: u32, pub predicted_utility: f32, pub confidence: f32, pub controllability: f32, pub context: ContextState }

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepStats {
    pub tick: u64, pub transition_valid: bool, pub action_transition_valid: bool,
    pub onset_spikes: u32, pub offset_spikes: u32, pub active_cells: u32,
    pub edge_shift: [i32; 2], pub edge_visits: u32, pub context: ContextState,
    pub upper_authority: f32, pub authority: AuthoritySource, pub local_action: u16, pub chosen_action: u16,
    pub shift: (i8, i8), pub contact_pre_pred: Option<f32>, pub high_conf_error: bool,
    pub body_auth: f32, pub ego_auth: f32, pub valence_auth: f32, pub ext_auth: f32,
}

pub const BRIDGE_2D_BITS: usize = 4;
fn default_true() -> bool { true }
fn default_stream_lag() -> u8 { 6 }
fn default_plan_depth() -> u8 { 3 }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreConfig {
    pub width: u16, pub height: u16, pub num_actions: u16, pub seed: u64,
    pub base_hold: u8, pub ablation: Ablation,
    /// Legacy opt-in shortcut ONLY for identical 1x1 `GridProbe` in Stage 2 (default `false`!).
    #[serde(default)] pub valence_respawn: bool,
    #[serde(default)] pub single_slot: bool,
    #[serde(default)] pub graph_mode: Mode,
    #[serde(default = "default_true")] pub use_motion_comp: bool,
    #[serde(default = "default_true")] pub use_appearance: bool,
    #[serde(default = "default_true")] pub use_value_wave: bool,
    #[serde(default)] pub td_trace_only: bool,
    #[serde(default = "default_true")] pub use_ext_rollout: bool,
    #[serde(default = "default_true")] pub use_l3_gate: bool,
    /// Opt-in legacy Stage 3.6 first-order cliff gate ablation (default `false` = 2nd-order).
    #[serde(default)] pub first_order_gate: bool,
    /// Active hypothesis-testing policy (`Disagreement` default; others for causal ablation).
    #[serde(default)] pub verify_mode: VerifyMode,
    /// Opt-in legacy random action-hash projection ablation (default `false` = disjoint sparse assemblies).
    #[serde(default)] pub random_action_hash: bool,
    /// Enable live 1-shot `EpisodicMemory` inside `Agent` (default `true`; ablatable for causal checks).
    #[serde(default = "default_true")] pub use_episodic: bool,
    /// Opt-in ablation disabling DG sparse pattern separation in `EpisodicMemory` (default `false`).
    #[serde(default)] pub episodic_no_dg: bool,
    /// Enable realized-effort Bellman value wave & verification cost budget (default `true`).
    #[serde(default = "default_true")] pub use_cost_gate: bool,
    /// Enable minimal C1 slow working-memory context zone (`ContextMemoryZone`, default `true`) & event-gated hold (default `true`).
    #[serde(default = "default_true")] pub use_wm_zone: bool,
    #[serde(default = "default_true")] pub wm_event_gated: bool,
    #[serde(default = "default_true")] pub wm_relevance_gated: bool,
    /// Enable bidirectional `ContactToolTracker <-> ReafferenceField` decoupling zone (default `true`).
    #[serde(default = "default_true")] pub use_tool_zone: bool,
    /// Optional non-2D anonymous binary stream (`0` = disabled), max lag (`1..=16`), action-pair & opt-in cross-channel zones.
    #[serde(default)] pub stream_channels: u16,
    #[serde(default = "default_stream_lag")] pub stream_max_lag: u8,
    #[serde(default = "default_true")] pub use_stream_conj: bool,
    #[serde(default)] pub use_stream_cross: bool,
    /// Opt-in fixed-budget residual-driven sparse 3-way recruitment zone (`ResidualRecruitZone`).
    #[serde(default)] pub use_stream_recruit: bool,
    /// Opt-in utility attribution (`StreamGoalZone`) & read-only multi-step causal planner (`depth 1..=5`).
    #[serde(default)] pub use_stream_planner: bool,
    /// Opt-in built-in read-only 2D multi-step tool/key-door planner (`Planner2D`).
    #[serde(default)] pub use_2d_planner: bool,
    /// Opt-in multi-slot body map archive/recall (`ReafferenceField`) & agency-vs-graph handback (default `false`).
    #[serde(default)] pub use_body_slots: bool,
    /// Opt-in on-demand event-driven scheduling (spike-index fan-out, quiet-frame/dark-channel skip, epoch-cached 2D credit; default `false`).
    #[serde(default)] pub use_event_driven: bool,
    /// Opt-in graph-native neural replay (DG `w_rec` spontaneous reactivation consolidating into cortical `val_net`; default `false`).
    #[serde(default)] pub use_neural_replay: bool,
    #[serde(default = "default_plan_depth")] pub stream_plan_depth: u8,
    /// Opt-in internal 4-bit 2D self-state bridge appended onto abstract stream zones (`right_half, bottom_half, self_moved, adjacent_obj`).
    #[serde(default)] pub bridge_2d_to_stream: bool,
}

impl CoreConfig {
    pub fn new(width: u16, height: u16, num_actions: u16, seed: u64) -> Self {
        Self {
            width, height, num_actions, seed, base_hold: 4, ablation: Ablation::Full,
            valence_respawn: false, single_slot: false, graph_mode: Mode::SpikingBinary,
            use_motion_comp: true, use_appearance: true, use_value_wave: true,
            td_trace_only: false, use_ext_rollout: true, use_l3_gate: true, first_order_gate: false,
            verify_mode: VerifyMode::Disagreement, random_action_hash: false,
            use_episodic: true, episodic_no_dg: false, use_cost_gate: true, use_wm_zone: true, wm_event_gated: true, wm_relevance_gated: true, use_tool_zone: true,
            stream_channels: 0, stream_max_lag: 6, use_stream_conj: true, use_stream_cross: false, use_stream_recruit: false, use_stream_planner: false, use_2d_planner: false, use_body_slots: false, use_event_driven: false, use_neural_replay: false, stream_plan_depth: 3, bridge_2d_to_stream: false,
        }
    }
    pub fn validate(&self) -> Result<(), CoreError> {
        let n = usize::from(self.width) * usize::from(self.height);
        if n == 0 || n > usize::from(u16::MAX) { return Err(CoreError::InvalidDimensions { width: self.width, height: self.height }); }
        if self.num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: self.num_actions }); }
        if self.base_hold == 0 || (self.stream_channels > 0 && (self.stream_max_lag == 0 || self.stream_max_lag > 16)) || (self.use_stream_planner && !(1..=5).contains(&self.stream_plan_depth)) { return Err(CoreError::InvalidHoldLength); }
        Ok(())
    }
}

/// The single unified pure-CPU sparse closed-loop player across the entire workspace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Agent {
    config: CoreConfig, tick: u64, rng: u64,
    events: EventLayer, agency: ReafferenceField, tool: stream::ContactToolTracker, vision: VisualFrontend, graph: SparseGraph, ext_graph: SparseGraph,
    #[serde(default)] stream: Option<stream::ChannelAgency>, #[serde(default)] stream_conj: Option<zone::ConjunctiveDelayZone>, #[serde(default)] stream_cross: Option<zone::CrossChannelConjZone>, #[serde(default)] stream_recruit: Option<recruit::ResidualRecruitZone>, #[serde(default)] stream_goal: Option<zone::StreamGoalZone>,
    #[serde(default)] planner2d: Option<planner2d::Planner2D>, monitor: SelfMonitor,
    graph_ready: bool, graph_events: u64, context: ContextState,
    ext_track_id: Option<u32>, ext_sx: i8, ext_sy: i8, ext_ready: bool,
    held_action: u16, hold_left: u8, explore_left: u8, explore_random_each: bool,
    stall_ticks: u16, since_self_move: u16, warmup_ticks: u16, rr_cursor: u16,
    action_obs: Vec<u16>, last_exec_action: Option<u16>,
    key_streak: u16, key_moves: u16, prev_key_dir: (i8, i8), last_move_dir: (i8, i8),
    #[serde(default)] verifying: bool, #[serde(default)] verify_used_probe: bool,
    #[serde(default)] verify_steps: u16, #[serde(default)] verify_cooldown: u16,
    #[serde(default)] verify_hold_left: u8, #[serde(default)] last_verify_action: Option<u16>,
    #[serde(default)] last_was_verify: bool, #[serde(default)] episode_verify_effort: f32,
    missing_ticks: u64, reconnect_count: u64, action_transitions: u64,
    cumulative_utility: f64, cumulative_effort: f64,
}

impl Agent {
    pub fn new(config: CoreConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let events = EventLayer::new(config.width, config.height)?;
        let mut acfg = AgencyConfig::new(config.width, config.height, config.num_actions, config.seed, config.graph_mode);
        acfg.base_hold = config.base_hold; acfg.use_motion_comp = config.use_motion_comp; acfg.first_order_gate = config.first_order_gate; acfg.random_action_hash = config.random_action_hash; acfg.use_body_slots = config.use_body_slots; acfg.use_event_driven = config.use_event_driven;
        let agency = ReafferenceField::new(acfg)?;
        let tool = stream::ContactToolTracker::new(config.width, config.height, config.num_actions, config.seed, config.graph_mode)?;
        let use_epi = config.use_episodic && matches!(config.ablation, Ablation::WithMemory | Ablation::Full);
        let vision = VisualFrontend::new(
            config.width, config.height, config.seed, config.graph_mode,
            config.valence_respawn, config.use_appearance, config.use_value_wave, config.td_trace_only,
            use_epi, !config.episodic_no_dg, config.use_cost_gate, config.use_wm_zone, config.wm_event_gated, config.wm_relevance_gated,
        )?.with_stage64(config.use_event_driven, config.use_neural_replay);
        let graph = SparseGraph::new(GraphConfig::new(VISUAL_FEAT_DIM, config.num_actions, config.seed, config.graph_mode)
            .with_ablations(GraphAblations { single_slot: config.single_slot, ..Default::default() }))?;
        let ext_graph = SparseGraph::new(GraphConfig::new(12, 2, config.seed.wrapping_add(0x5a5a), config.graph_mode)
            .with_ablations(GraphAblations { single_slot: true, single_fast_trace: true, ..Default::default() }))?;
        let s_tot = if config.stream_channels > 0 { config.stream_channels.saturating_add(if config.bridge_2d_to_stream { BRIDGE_2D_BITS as u16 } else { 0 }) } else { 0 };
        let stream = if s_tot > 0 { let mut sc = stream::StreamConfig::new(s_tot, config.num_actions, config.stream_max_lag, config.seed ^ 0x57ea_0001, config.graph_mode); sc.use_event_driven = config.use_event_driven; Some(stream::ChannelAgency::new(sc)?) } else { None };
        let stream_conj = if s_tot > 0 && config.use_stream_conj && config.stream_max_lag >= 2 { Some(zone::ConjunctiveDelayZone::new(s_tot, config.num_actions, config.stream_max_lag, config.seed ^ 0x57ea_0002, config.graph_mode)?) } else { None };
        let stream_cross = if s_tot >= 2 && config.use_stream_cross { Some(zone::CrossChannelConjZone::new(s_tot, config.num_actions, 2, config.stream_max_lag.min(4), config.seed ^ 0x57ea_0003, config.graph_mode)?) } else { None };
        let stream_recruit = if s_tot >= 2 && config.use_stream_recruit { Some(recruit::ResidualRecruitZone::new(s_tot, config.num_actions, config.stream_max_lag.min(6), recruit::DEFAULT_RECRUIT_SLOTS as u16, config.seed ^ 0x57ea_0004, config.graph_mode)?.with_event_driven(config.use_event_driven)) } else { None };
        let planner2d = config.use_2d_planner.then(|| planner2d::Planner2D::new(config.width, config.height, config.seed ^ 0x632d_0001, config.graph_mode).with_event_driven(config.use_event_driven));
        let stream_goal = if s_tot > 0 && config.use_stream_planner { Some(zone::StreamGoalZone::new(s_tot, config.num_actions, config.graph_mode)?) } else { None };
        Ok(Self {
            config, tick: 0, rng: config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            events, agency, tool, vision, graph, ext_graph, stream, stream_conj, stream_cross, stream_recruit, stream_goal, planner2d, monitor: SelfMonitor::with_first_order(config.first_order_gate),
            graph_ready: false, graph_events: 0, context: ContextState::ProvisionalInitial,
            ext_track_id: None, ext_sx: 1, ext_sy: 1, ext_ready: false,
            held_action: 0, hold_left: 0, explore_left: 0, explore_random_each: false,
            stall_ticks: 0, since_self_move: 0, warmup_ticks: 0, rr_cursor: 0,
            action_obs: vec![0; usize::from(config.num_actions)], last_exec_action: None,
            key_streak: 0, key_moves: 0, prev_key_dir: (0, 0), last_move_dir: (0, 0),
            verifying: false, verify_used_probe: false, verify_steps: 0, verify_cooldown: 0,
            verify_hold_left: 0, last_verify_action: None, last_was_verify: false, episode_verify_effort: 0.0,
            missing_ticks: 0, reconnect_count: 0, action_transitions: 0,
            cumulative_utility: 0.0, cumulative_effort: 0.0,
        })
    }

    #[inline] pub fn set_verify_mode(&mut self, mode: VerifyMode) { self.config.verify_mode = mode; }
    #[inline] pub fn config(&self) -> CoreConfig { self.config }
    #[inline] pub fn tick(&self) -> u64 { self.tick }
    #[inline] pub fn context(&self) -> ContextState { self.context }
    #[inline] pub fn event_layer(&self) -> &EventLayer { &self.events }
    #[inline] pub fn event_view(&self) -> EventView<'_> { self.events.view() }
    #[inline] pub fn action_transitions(&self) -> u64 { self.action_transitions }
    #[inline] pub fn missing_ticks(&self) -> u64 { self.missing_ticks }
    #[inline] pub fn reconnect_count(&self) -> u64 { self.reconnect_count }
    #[inline] pub fn agency(&self) -> &ReafferenceField { &self.agency }
    #[inline] pub fn tool(&self) -> &stream::ContactToolTracker { &self.tool }
    #[inline] pub fn stream(&self) -> Option<&stream::ChannelAgency> { self.stream.as_ref() }
    #[inline] pub fn stream_conj(&self) -> Option<&zone::ConjunctiveDelayZone> { self.stream_conj.as_ref() }
    #[inline] pub fn stream_cross(&self) -> Option<&zone::CrossChannelConjZone> { self.stream_cross.as_ref() }
    #[inline] pub fn stream_recruit(&self) -> Option<&recruit::ResidualRecruitZone> { self.stream_recruit.as_ref() }
    #[inline] pub fn planner2d(&self) -> Option<&planner2d::Planner2D> { self.planner2d.as_ref() }
    pub fn query_plan_2d(&self, frame: SensoryInput<'_>) -> Result<Option<u16>, CoreError> { self.events.validate(frame)?; Ok(self.planner2d.as_ref().and_then(|p| p.plan_action(frame.cells, &self.agency, &self.tool, &self.vision, self.config.use_tool_zone, self.config.use_cost_gate, self.config.num_actions).map(|(a, _)| a))) }
    #[inline] pub fn stream_goal(&self) -> Option<&zone::StreamGoalZone> { self.stream_goal.as_ref() }
    #[inline] pub fn set_stream_plan_depth(&mut self, depth: u8) -> Result<(), CoreError> { if !(1..=5).contains(&depth) { Err(CoreError::InvalidHoldLength) } else { self.config.stream_plan_depth = depth; Ok(()) } }
    pub fn query_plan_stream(&self, depth: u8) -> Result<Option<(u16, f32, f32)>, CoreError> { if !(1..=5).contains(&depth) { return Err(CoreError::InvalidHoldLength); } Ok(self.stream.as_ref().zip(self.stream_goal.as_ref()).and_then(|(s, g)| zone::plan_stream_action(s, self.stream_cross.as_ref(), self.stream_recruit.as_ref(), g, depth, self.config.use_cost_gate).map(|(a, q, ga, _)| (a, q, ga)))) }
    pub fn query_plan_stream_scores(&self, depth: u8) -> Result<Option<Vec<f32>>, CoreError> { if !(1..=5).contains(&depth) { return Err(CoreError::InvalidHoldLength); } Ok(self.stream.as_ref().zip(self.stream_goal.as_ref()).and_then(|(s, g)| zone::plan_stream_action(s, self.stream_cross.as_ref(), self.stream_recruit.as_ref(), g, depth, self.config.use_cost_gate).map(|(_, _, _, qs)| qs))) }
    pub fn query_stream_disagreement(&self, c: u16) -> Result<f32, CoreError> { if c >= self.config.num_actions { Err(CoreError::InvalidAction { action: c, num_actions: self.config.num_actions }) } else { self.stream.as_ref().map_or(Ok(0.0), |s| s.query_disagreement(c)) } }
    pub fn stream_max_auth(&self) -> f32 { let ch = usize::from(self.config.stream_channels); self.stream.as_ref().map_or(0.0f32, |s| (0..ch).map(|c| s.max_authority(c)).fold(0.0, f32::max)).max(self.stream_conj.as_ref().map_or(0.0f32, |z| (0..ch).map(|c| z.max_authority(c)).fold(0.0, f32::max))).max(self.stream_cross.as_ref().map_or(0.0f32, |x| (0..ch).map(|c| x.max_authority(c)).fold(0.0, f32::max))).max(self.stream_recruit.as_ref().map_or(0.0f32, |r| (0..ch).map(|c| r.max_authority(c)).fold(0.0, f32::max))) }
    #[inline] pub fn agency_mode(&self) -> AgencyMode { self.agency.mode() }
    #[inline] pub fn graph(&self) -> &SparseGraph { &self.graph }
    #[inline] pub fn ext_graph(&self) -> &SparseGraph { &self.ext_graph }
    #[inline] pub fn monitor(&self) -> &SelfMonitor { &self.monitor }
    #[inline] pub fn episodic(&self) -> &percept::EpisodicMemory { self.vision.episodic() }
    #[inline] pub fn query_cortical_val(&self, patch: &[u8; percept::PATCH_DIM]) -> (f32, f32, f32) { self.vision.val_net_predict(patch) }
    #[inline] pub fn set_use_episodic(&mut self, enabled: bool) { self.vision.set_use_episodic(enabled); }
    #[inline] pub fn replay_consolidate(&mut self, pulses: usize) -> u64 { self.vision.replay_consolidate(pulses, false) }
    #[inline] pub fn replay_consolidate_sham(&mut self, pulses: usize) -> u64 { self.vision.replay_consolidate(pulses, true) }
    #[inline] pub fn wm_zone(&self) -> &zone::ContextMemoryZone { self.vision.wm_zone() }
    #[inline] pub fn wm_rejected_writes(&self) -> u64 { self.vision.wm_rejected_writes() }
    #[inline] pub fn wm_promotions(&self) -> u64 { self.vision.wm_promotions() }
    #[inline] pub fn wm_cue_relevance(&self, ctx32: &[u8]) -> f32 { self.vision.wm_cue_relevance(ctx32) }
    #[inline] pub fn stream_bridge_offset(&self) -> Option<usize> { (self.config.bridge_2d_to_stream && self.config.stream_channels > 0).then(|| usize::from(self.config.stream_channels)) }
    #[inline] pub fn query_episode(&self, key: &[u8]) -> (f32, f32) { self.vision.query_episode(key) }
    #[inline] pub fn current_episode_key(&self, patch: &[u8; percept::PATCH_DIM]) -> [u8; vision::EPI_KEY_DIM] { self.vision.epi_key_for_patch(patch) }
    #[inline] pub fn cell_effort_at(&self, x: usize, y: usize) -> f32 { self.vision.cell_effort_at(x, y) }
    #[inline] pub fn cumulative_utility(&self) -> f64 { self.cumulative_utility }
    #[inline] pub fn cumulative_effort(&self) -> f64 { self.cumulative_effort }
    #[inline] pub fn net_utility(&self) -> f64 { self.cumulative_utility - self.cumulative_effort }
    #[inline] pub fn graph_events(&self) -> u64 { self.graph_events }
    #[inline] pub fn respawn_triggers(&self) -> u64 { self.vision.respawn_triggers }
    #[inline] pub fn self_found(&self) -> bool { self.agency.local_gate.authority() >= 0.30 && self.agency.belief_peak().is_some() }
    #[inline] pub fn self_center_2x(&self) -> Option<(i16, i16)> { (self.agency.local_gate.authority() >= 0.30).then(|| self.agency.belief_peak().map(|(x, y, _)| ((x * 2) as i16, (y * 2) as i16))).flatten() }
    /// Strictly read-only first-person action selection querying `agency.query_ego(a)` (zero avatar needed).
    pub fn choose_ego_action(&self, target_dx: i32, target_dy: i32) -> u16 { (0..self.config.num_actions).min_by_key(|&a| { let (_, (gx, gy), _) = self.agency.query_ego(a).expect("valid action"); (target_dx + i32::from(gx)).abs() + (target_dy + i32::from(gy)).abs() }).unwrap_or(0) }

    fn clear_transient(&mut self) {
        self.hold_left = 0; self.explore_left = 0; self.explore_random_each = false;
        self.stall_ticks = 0; self.since_self_move = 0; self.last_exec_action = None;
        self.key_streak = 0; self.key_moves = 0; self.prev_key_dir = (0, 0); self.last_move_dir = (0, 0);
        self.ext_track_id = None; self.ext_ready = false;
        self.verifying = false; self.verify_used_probe = false; self.verify_steps = 0;
        self.verify_hold_left = 0; self.last_was_verify = false; self.episode_verify_effort = 0.0;
    }

    fn validate_stream(&self, s: &[u8]) -> Result<(), CoreError> { let e = usize::from(self.config.stream_channels); if s.len() != e { Err(CoreError::LengthMismatch { expected: e, got: s.len() }) } else { s.iter().enumerate().find(|&(_, &v)| v > 1).map_or(Ok(()), |(index, &value)| Err(CoreError::NonBinaryCell { index, value })) } }
    fn clear_2d_continuity(&mut self) { self.events.clear_continuity(); self.agency.missing(); self.tool.clear_continuity(); self.vision.clear_continuity(); if let Some(p) = self.planner2d.as_mut() { p.clear_continuity(); } self.graph.missing(); self.ext_graph.missing(); self.graph_ready = false; }
    pub fn missing_stream(&mut self) { if let Some(s) = self.stream.as_mut() { s.clear_continuity(); } if let Some(z) = self.stream_conj.as_mut() { z.clear_continuity(); } if let Some(x) = self.stream_cross.as_mut() { x.clear_continuity(); } if let Some(r) = self.stream_recruit.as_mut() { r.clear_continuity(); } }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> { self.reconnect_multimodal(Some(opening), None) }
    fn compose_stream(&self, so: &[u8], self_moved: bool, has_frame: bool) -> Vec<u8> {
        let mut v = Vec::with_capacity(so.len() + BRIDGE_2D_BITS); v.extend_from_slice(so);
        let bits = if has_frame && self.agency.local_gate.authority() >= 0.30 && !self.agency.is_occluded() && let Some((px, py, _)) = self.agency.belief_peak() {
            [u8::from(px * 2 >= i32::from(self.config.width)), u8::from(py * 2 >= i32::from(self.config.height)), u8::from(self_moved), u8::from(self.vision.self_adjacent_object())]
        } else { [0u8; BRIDGE_2D_BITS] };
        v.extend_from_slice(&bits); v
    }
    pub fn reconnect_multimodal(&mut self, opening: Option<SensoryInput<'_>>, stream_opening: Option<&[u8]>) -> Result<(), CoreError> {
        if let Some(op) = opening { self.events.validate(op)?; }
        if let Some(so) = stream_opening { self.validate_stream(so)?; }
        if let Some(op) = opening { self.events.reconnect(op)?; self.agency.reconnect(op)?; self.tool.reconnect(op, None)?; self.vision.reconnect(op)?; if let Some(p) = self.planner2d.as_mut() { p.clear_continuity(); } self.graph.reconnect(&[0u8; VISUAL_FEAT_DIM])?; self.ext_graph.missing(); self.graph_ready = true; self.context = self.graph.context(); } else { self.clear_2d_continuity(); }
        if let Some(so) = stream_opening {
            let bridged = self.config.bridge_2d_to_stream.then(|| self.compose_stream(so, false, opening.is_some()));
            let se = bridged.as_deref().unwrap_or(so);
            if let Some(s) = self.stream.as_mut() { s.reconnect(se)?; } if let Some(z) = self.stream_conj.as_mut() { z.reconnect(se)?; } if let Some(x) = self.stream_cross.as_mut() { x.reconnect(se)?; } if let Some(r) = self.stream_recruit.as_mut() { r.reconnect(se)?; }
        } else { self.missing_stream(); }
        self.clear_transient(); self.reconnect_count += 1; Ok(())
    }
    pub fn missing(&mut self) { self.clear_2d_continuity(); self.missing_stream(); self.clear_transient(); self.missing_ticks += 1; }
    fn stream_counts(&self) -> (u64, u64) { let Some(s) = self.stream.as_ref() else { return (0, 0); }; let (mut d, mut w) = (0, 0); for c in 0..usize::from(self.config.stream_channels) { for l in 1..=usize::from(self.config.stream_max_lag) { if let Some(g) = s.gate(c, l) { d += g.distinguishable; w += g.wins; } } } (d, w) }
    pub fn step(&mut self, input: StepInput<'_>, learn: bool) -> Result<(u16, StepStats), CoreError> { self.step_multimodal(input, None, learn) }
    pub fn step_multimodal(&mut self, input: StepInput<'_>, stream_obs: Option<&[u8]>, learn: bool) -> Result<(u16, StepStats), CoreError> {
        if let Some(a) = input.prev_action && a >= self.config.num_actions { return Err(CoreError::InvalidAction { action: a, num_actions: self.config.num_actions }); }
        if !input.utility.is_finite() { return Err(CoreError::NonFiniteScalar { field: "utility" }); }
        if !input.effort.is_finite() { return Err(CoreError::NonFiniteScalar { field: "effort" }); }
        if let Some(frame) = input.frame { self.events.validate(frame)?; }
        if let Some(so) = stream_obs { self.validate_stream(so)?; }
        self.tick += 1;
        let use_graph = self.config.ablation != Ablation::LocalOnly;
        let (mut graph_visits, mut shift, mut contact_pre_pred, mut hce) = (0u32, (0i8, 0i8), None, false);
        let (prev_ld, prev_lw, prev_ge, was_verify) = (self.agency.local_gate.distinguishable, self.agency.local_gate.wins, self.graph_events, self.last_was_verify);
        let (prev_sd, prev_sw) = if was_verify && input.frame.is_none() { self.stream_counts() } else { (0, 0) };
        self.last_was_verify = false;
        let (mut tv, mut atv, os, fs, ac, sh, sf, smv) = match input.frame {
            None => { if stream_obs.is_none() { self.missing(); } else { if self.graph_ready { self.clear_2d_continuity(); } self.cumulative_utility += f64::from(input.utility); self.cumulative_effort += f64::from(input.effort); self.last_exec_action = input.prev_action; } (false, false, 0, 0, 0, [0, 0], false, false) }
            Some(frame) => {
                let ev = self.events.observe(frame)?;
                let (tv, os, fs, ac, sh) = (ev.transition_valid, ev.onset.len() as u32, ev.offset.len() as u32, ev.active_cells, ev.edge_shift);
                let atv = tv && input.prev_action.is_some();
                if learn && atv { self.action_transitions += 1; }
                self.cumulative_utility += f64::from(input.utility);
                self.cumulative_effort += f64::from(input.effort);

                match input.prev_action {
                    Some(a) if self.last_exec_action == Some(a) => self.key_streak = self.key_streak.saturating_add(1),
                    Some(a) => {
                        self.prev_key_dir = if self.since_self_move <= 6 { self.last_move_dir } else { (0, 0) };
                        self.last_exec_action = Some(a); self.key_streak = 1; self.key_moves = 0;
                    }
                    None => { self.last_exec_action = None; self.key_streak = 0; self.key_moves = 0; self.prev_key_dir = (0, 0); }
                }
                let eff_clean = self.key_streak >= u16::from(self.config.base_hold.min(3));
                let clean_pa = if eff_clean { input.prev_action } else { None };
                let (mut sf, mut smv) = (false, false);
                if use_graph {
                    let ext_m = (self.config.use_tool_zone && self.tool.gate.wins >= 2).then_some(self.tool.detached_mask());
                    let ast = self.agency.step_with_external(Some(frame), input.prev_action, learn, ext_m)?;
                    shift = ast.global_shift;
                    if self.config.use_tool_zone {
                        let sp = (ast.local_auth >= 0.50 && !ast.occluded).then_some(ast.peak_pos).flatten();
                        let sd = clean_pa.and_then(|a| self.agency.cardinal_dir(a));
                        self.tool.step_shifted(Some(frame), shift, clean_pa, sp, sd, learn)?;
                    }
                    let self_hint = if ast.local_auth >= 0.30 && !ast.occluded { ast.peak_pos } else { None };
                    let uncertain = self.context == ContextState::Unknown || self.graph.is_paused();
                    let mem_dis = self.monitor.memory.losses >= 3 && self.monitor.memory.authority() < 0.10 && self.monitor.memory.expected_err() > 0.40;
                    self.vision.set_memory_gate(self.monitor.memory.authority(), mem_dis);
                    let vs = self.vision.observe(frame, shift, self_hint, ast.local_auth, input.utility, input.effort, learn, uncertain)?;
                    if let Some(p) = self.planner2d.as_mut() {
                        let tp = self.config.use_tool_zone.then(|| self.tool.tool_peak().map(|(x, y, _)| (x, y))).flatten();
                        let pd = clean_pa.and_then(|a| self.tool.query_push_dir(a).ok().filter(|x| x.2 >= 0.30 && (x.0 != 0 || x.1 != 0)).map(|x| (x.0, x.1)).or_else(|| self.agency.cardinal_dir(a)));
                        p.observe(frame.cells, shift, input.prev_action, input.utility, self_hint, tp, if self.config.use_tool_zone { self.tool.gate.authority() } else { 0.0 }, pd, &self.vision, learn);
                    }
                    sf = vs.self_found; smv = vs.self_moved;
                    if let Some((pre, pconf, err)) = vs.contact_pre {
                        contact_pre_pred = Some(pre); hce = err;
                        if learn && input.utility != 0.0 && self.config.use_appearance && !self.config.valence_respawn {
                            let y = if input.utility > 0.0 { 1.0f32 } else { 0.0 };
                            let prob = 0.5 * (pre.clamp(-1.0, 1.0) + 1.0);
                            self.monitor.valence.observe(self.tick, (prob - y).abs(), 0.5, pconf.max(pre.abs()), err, Some(f64::from((prob - y).powi(2))));
                        }
                    }
                    if learn && input.utility != 0.0 && let Some((ev, ec, ehce, sv)) = vs.contact_epi && ec >= 0.25 {
                        let (y, pe, ps) = (0.5 * (input.utility.clamp(-1.0, 1.0) + 1.0), 0.5 * (ev + 1.0), 0.5 * (sv + 1.0));
                        self.monitor.memory.observe(self.tick, (2.0 * (pe - y).powi(2)).min(1.0), (2.0 * (ps - y).powi(2)).min(1.0), ec, ehce, Some(f64::from((pe - y).powi(2))));
                    }
                    let move_dir = (vs.bits[1] as i8 - vs.bits[0] as i8, vs.bits[3] as i8 - vs.bits[2] as i8);
                    if vs.self_moved {
                        self.stall_ticks = 0; self.since_self_move = 0;
                        if vs.clean_self_move { self.key_moves = self.key_moves.saturating_add(1); self.last_move_dir = move_dir; }
                    } else {
                        self.since_self_move = self.since_self_move.saturating_add(1);
                        let want_move = if self.config.base_hold > 1 { self.vision.trying_to_move() && !self.vision.aligned_with_focus() }
                            else { self.vision.trying_to_move() || (self.vision.has_focus() && !self.vision.aligned_with_focus()) };
                        self.stall_ticks = if sf && want_move { self.stall_ticks.saturating_add(1) } else { 0 };
                    }
                    let coast_ambig = self.config.base_hold > 1 && self.key_streak < 8 && self.key_moves == 1 && self.prev_key_dir != (0, 0) && move_dir == self.prev_key_dir;
                    let stay_sample = self.config.base_hold > 1 && vs.unobstructed_stay && self.since_self_move >= 22 && self.key_streak >= 22 && self.key_streak.is_multiple_of(22);
                    let feed_action = ((vs.clean_self_move && !coast_ambig) || stay_sample) && eff_clean && clean_pa.is_some();
                    if !self.graph_ready {
                        self.graph.reconnect(&vs.bits)?; self.graph_ready = true;
                    } else if feed_action || input.utility != 0.0 {
                        let (prev_ctx, prev_paused) = (self.context, self.graph.is_paused());
                        let pa = if feed_action { clean_pa } else { None };
                        let gout = self.graph.step(Some(&vs.bits), pa, input.utility, input.effort, learn)?;
                        graph_visits += gout.edge_visits; self.context = gout.context;
                        if self.context != prev_ctx || (!prev_paused && gout.paused) { self.vision.clear_blocked(); }
                        if let Some(a) = pa {
                            self.graph_events += 1;
                            self.action_obs[usize::from(a)] = self.action_obs[usize::from(a)].saturating_add(1);
                        }
                    }
                    // Event-driven external autonomous object bounce prediction + L3 gated read-only rollout.
                    self.update_external(&vs.ext, learn)?;
                    if learn && self.config.use_neural_replay && tv && os == 0 && fs == 0 && input.utility == 0.0 { self.vision.replay_consolidate(1, false); }
                    if was_verify && input.prev_action.is_some() {
                        self.monitor.verify_effort += f64::from(input.effort); self.monitor.verify_utility += f64::from(input.utility);
                        self.episode_verify_effort += input.effort.max(0.0);
                        let (dd, dw, dg) = (self.agency.local_gate.distinguishable.saturating_sub(prev_ld), self.agency.local_gate.wins.saturating_sub(prev_lw), self.graph_events.saturating_sub(prev_ge));
                        if dd > 0 || dg > 0 { self.monitor.verify_distinguishable += 1; self.monitor.verify_self_sampled_wins += dw; } else { self.monitor.verify_equal_ties += 1; }
                    }
                }
                (tv, atv, os, fs, ac, sh, sf, smv)
            }
        };

        if self.stream.is_some() {
            let bridged = stream_obs.and_then(|so| self.config.bridge_2d_to_stream.then(|| self.compose_stream(so, smv, input.frame.is_some())));
            let se = if self.config.bridge_2d_to_stream { bridged.as_deref() } else { stream_obs };
            let prev_au = self.stream.as_ref().map_or(0, stream::ChannelAgency::action_updates);
            if let Some(st) = self.stream.as_mut() { st.step(se, input.prev_action, learn)?; }
            if let Some(cz) = self.stream_conj.as_mut() { cz.step(se, input.prev_action, learn)?; }
            if let Some(xc) = self.stream_cross.as_mut() { xc.step(se, input.prev_action, learn)?; }
            if self.stream_recruit.is_some() {
                let s_len = se.map_or(0, <[u8]>::len);
                let solved: Vec<bool> = (0..s_len).map(|c| {
                    self.stream.as_ref().is_some_and(|st| (1..=usize::from(self.config.stream_max_lag)).any(|l| st.gate(c, l).is_some_and(|g| g.authority() >= 0.70 && g.brier_ema() < 0.02 && g.expected_err() < 0.08)))
                        || self.stream_cross.as_ref().is_some_and(|xc| xc.best_plan_edge(c, 0.70).is_some_and(|(s, ls, _, be)| be < 0.02 && xc.cross_gate(c, s, ls, 1).is_some_and(|g| g.expected_err() < 0.08)))
                }).collect();
                if let Some(rc) = self.stream_recruit.as_mut() { rc.step_with_solved(se, input.prev_action, se.map(|_| &solved[..]), learn)?; }
            }
            if let Some(sg) = self.stream_goal.as_mut() { sg.step(se, input.prev_action, input.utility, input.effort, learn)?; }
            if input.frame.is_none() && stream_obs.is_some() {
                tv = true; atv = input.prev_action.is_some();
                if learn && self.stream.as_ref().is_some_and(|s| s.action_updates() > prev_au) { self.action_transitions += 1; }
                if was_verify && input.prev_action.is_some() { self.monitor.verify_effort += f64::from(input.effort); self.monitor.verify_utility += f64::from(input.utility); self.episode_verify_effort += input.effort.max(0.0); let (cd, cw) = self.stream_counts(); if cd > prev_sd { self.monitor.verify_distinguishable += 1; self.monitor.verify_self_sampled_wins += cw.saturating_sub(prev_sw); } else { self.monitor.verify_equal_ties += 1; } }
            }
        }
        self.verify_cooldown = self.verify_cooldown.saturating_sub(1);
        let bh = u16::from(self.config.base_hold.max(1));
        let (slot_unc, ag_vol) = (input.frame.is_some() && use_graph && sf && (self.context == ContextState::Unknown || self.graph.is_paused()), input.frame.is_some() && use_graph && sf && self.agency.local_gate.volatility() >= 0.45);
        let post_ret = input.frame.is_some() && use_graph && !sf && self.agency.local_gate.retractions > 0 && self.agency.local_gate.distinguishable > 0;
        let resolved = input.frame.is_some() && use_graph && sf && self.context != ContextState::Unknown && !self.graph.is_paused() && self.agency.local_gate.volatility() < 0.25 && self.agency.local_gate.authority() >= 0.65;
        match self.config.verify_mode {
            VerifyMode::Disabled => { self.verifying = false; self.verify_used_probe = false; self.verify_steps = 0; self.verify_hold_left = 0; }
            VerifyMode::Always => { if input.frame.is_some() && use_graph && !self.verifying { self.verifying = true; self.monitor.verify_episodes += 1; } }
            VerifyMode::RandomOnly => {
                if self.verifying && resolved { if self.verify_used_probe { self.monitor.verify_handbacks += 1; } self.verifying = false; self.verify_used_probe = false; self.verify_steps = 0; }
                else if !self.verifying && (slot_unc || post_ret) { self.verifying = true; self.verify_used_probe = false; self.verify_steps = 0; self.monitor.verify_episodes += 1; }
            }
            VerifyMode::Disagreement => {
                let (need, vlim) = (slot_unc || ag_vol || post_ret, bh.saturating_mul(if slot_unc { 24 } else { 12 }));
                if resolved && self.verify_used_probe { self.monitor.verify_handbacks += 1; self.verify_used_probe = false; }
                if self.verifying && resolved {
                    self.verifying = false; self.verify_steps = 0; self.verify_hold_left = 0; self.episode_verify_effort = 0.0; self.verify_cooldown = bh.saturating_mul(4);
                } else if self.verifying && (self.verify_steps >= vlim || (self.config.use_cost_gate && self.episode_verify_effort >= 1.5)) {
                    self.verifying = false; self.verify_steps = 0; self.verify_hold_left = 0; self.episode_verify_effort = 0.0; self.monitor.verify_aborts += 1; self.verify_cooldown = bh.saturating_mul(48);
                } else if self.verifying && !need && self.verify_hold_left == 0 {
                    self.verifying = false; self.verify_steps = 0; self.episode_verify_effort = 0.0;
                } else if !self.verifying && need && self.verify_cooldown == 0 {
                    self.verifying = true; self.verify_steps = 0; self.verify_hold_left = 0; self.episode_verify_effort = 0.0; self.monitor.verify_episodes += 1;
                }
            }
        }

        let warm_need = if self.config.base_hold <= 1 { 6 } else { 3 };
        let warm_cap = self.config.num_actions.saturating_mul(u16::from(self.config.base_hold)).saturating_mul(10);
        let needs_warmup = input.frame.is_some() && use_graph && sf && self.action_obs.iter().any(|&c| c < warm_need) && self.warmup_ticks < warm_cap;
        let local_action = if needs_warmup { self.warmup_ticks = self.warmup_ticks.saturating_add(1); self.next_round_robin_action() } else { self.next_exploration_action() };
        let offscreen_pk = self.agency.belief_peak().filter(|&(px, py, _)| {
            self.agency.local_gate.authority() >= 0.30 && self.agency.is_occluded()
                && (px < 0 || py < 0 || px >= i32::from(self.config.width) || py >= i32::from(self.config.height))
        });
        let (chosen_action, authority, upper_authority) = if input.frame.is_none() {
            self.vision.set_last_pred_dir(None);
            if stream_obs.is_some() && let Some(st) = self.stream.as_ref() {
                let s_need = (0..usize::from(self.config.stream_channels)).any(|c| {
                    let calm_x = self.config.use_stream_planner && (self.stream_cross.as_ref().is_some_and(|x| x.best_plan_edge(c, 0.50).is_some_and(|(s, ls, _, _)| x.cross_gate(c, s, ls, 1).is_some_and(|xg| xg.volatility() < 0.45))) || self.stream_recruit.as_ref().is_some_and(|r| r.best_ssa_edge(c, 0.50).is_some_and(|(_, _, _, _, v)| v < 0.45)));
                    !calm_x && (1..=usize::from(self.config.stream_max_lag)).any(|l| st.gate(c, l).is_some_and(|g| if self.config.use_stream_planner { g.authority() >= 0.30 && g.volatility() >= 0.45 } else { g.volatility() >= 0.45 || (g.retractions > 0 && g.authority() < 0.50) }))
                });
                let bok = !(self.config.use_cost_gate && self.episode_verify_effort >= 1.5);
                if self.config.verify_mode == VerifyMode::Always || (s_need && bok && self.config.verify_mode == VerifyMode::Disagreement) { let sc: Vec<f32> = (0..self.config.num_actions).map(|a| self.query_stream_disagreement(a).unwrap_or(0.0)).collect(); (self.issue_verify_probe_from(&sc), AuthoritySource::Verification, 0.0) }
                else if s_need && self.config.verify_mode == VerifyMode::RandomOnly { self.monitor.verify_ticks += 1; self.verify_used_probe = true; (local_action, AuthoritySource::Verification, 0.0) }
                else if self.config.use_stream_planner && ((self.next_u32() & 0xffff) as f32 / 65536.0) >= 0.08 && let Some((pa, _, ga)) = self.query_plan_stream(self.config.stream_plan_depth).ok().flatten() { (pa, AuthoritySource::UpperProposal, ga) }
                else { (local_action, AuthoritySource::Exploration, self.stream_max_auth()) }
            } else { (local_action, AuthoritySource::UnknownFallback, 0.0) }
        } else if use_graph && let Some((px, py, _)) = offscreen_pk {
            self.vision.set_last_pred_dir(None);
            let (wi, hi) = (i32::from(self.config.width), i32::from(self.config.height));
            let act = (0..self.config.num_actions).min_by_key(|&a| {
                let (_, (dx, dy), _) = self.agency.query_local(a).expect("valid action");
                let (nx, ny) = (px + dx, py + dy);
                let ox = if nx < 0 { -nx } else if nx >= wi { nx - (wi - 1) } else { 0 };
                let oy = if ny < 0 { -ny } else if ny >= hi { ny - (hi - 1) } else { 0 };
                ox + oy
            }).unwrap_or(local_action);
            (act, AuthoritySource::UpperProposal, self.agency.local_gate.authority())
        } else if !use_graph || !sf || needs_warmup {
            self.vision.set_last_pred_dir(None);
            if use_graph && !sf && post_ret && self.verifying {
                if matches!(self.config.verify_mode, VerifyMode::Disagreement | VerifyMode::Always) { (self.issue_verify_probe(), AuthoritySource::Verification, 0.0) }
                else { self.monitor.verify_ticks += 1; self.verify_used_probe = true; (local_action, AuthoritySource::Verification, 0.0) }
            } else { if use_graph && sf && needs_warmup { self.monitor.verify_ticks += 1; } (local_action, AuthoritySource::Exploration, 0.0) }
        } else if self.config.use_2d_planner && !(self.verifying && (self.context == ContextState::Unknown || self.graph.is_paused())) && (self.next_u32() & 0xff) >= 8 && let (Some(fr), Some(pl)) = (input.frame, self.planner2d.as_ref()) && let Some((pa, pd)) = pl.plan_action(fr.cells, &self.agency, &self.tool, &self.vision, self.config.use_tool_zone, self.config.use_cost_gate, self.config.num_actions) {
            self.vision.set_last_pred_dir(Some(pd));
            if let Some(pm) = self.planner2d.as_mut() { pm.set_last_try_dir(Some(pd)); }
            (pa, AuthoritySource::UpperProposal, self.agency.local_gate.authority())
        } else { let r = self.select_graph_action(local_action); if let Some(pm) = self.planner2d.as_mut() { pm.set_last_try_dir(self.agency.cardinal_dir(r.0)); } r };
        if authority == AuthoritySource::Verification { self.last_was_verify = true; }

        Ok((chosen_action, StepStats {
            tick: self.tick, transition_valid: tv, action_transition_valid: atv,
            onset_spikes: os, offset_spikes: fs, active_cells: ac, edge_shift: sh,
            edge_visits: os + fs + graph_visits, context: self.context,
            upper_authority, authority, local_action, chosen_action,
            shift, contact_pre_pred, high_conf_error: hce,
            body_auth: self.agency.local_gate.authority(), ego_auth: self.agency.ego_gate.authority(),
            valence_auth: self.monitor.valence.authority(), ext_auth: self.monitor.ext.authority(),
        }))
    }

    fn update_external(&mut self, ext: &Option<vision::ExtObs>, learn: bool) -> Result<(), CoreError> {
        self.vision.set_ext_override(None);
        let Some(eo) = ext else { self.ext_track_id = None; self.ext_ready = false; return Ok(()); };
        if eo.dx_cell.abs() > 2 || eo.dy_cell.abs() > 2 || self.ext_track_id != Some(eo.track_id) {
            self.ext_track_id = Some(eo.track_id);
            if eo.vx_ema.abs() > 1e-3 { self.ext_sx = if eo.vx_ema >= 0.0 { 1 } else { -1 }; }
            if eo.vy_ema.abs() > 1e-3 { self.ext_sy = if eo.vy_ema >= 0.0 { 1 } else { -1 }; }
            let mut op = [u8::from(self.ext_sx < 0), u8::from(self.ext_sx > 0), u8::from(self.ext_sy < 0), u8::from(self.ext_sy > 0), 0,0,0,0,0,0,0,0];
            op[4..12].copy_from_slice(&eo.local8);
            self.ext_graph.reconnect(&op)?; self.ext_ready = true;
            return Ok(());
        }
        if eo.moved_cell && self.ext_ready {
            let (psx, psy) = (self.ext_sx, self.ext_sy);
            if eo.dx_cell != 0 { self.ext_sx = eo.dx_cell.signum() as i8; }
            if eo.dy_cell != 0 { self.ext_sy = eo.dy_cell.signum() as i8; }
            let mut obs = [u8::from(self.ext_sx < 0), u8::from(self.ext_sx > 0), u8::from(self.ext_sy < 0), u8::from(self.ext_sy > 0), 0,0,0,0,0,0,0,0];
            obs[4..12].copy_from_slice(&eo.local8);
            let out = self.ext_graph.step(Some(&obs), Some(0), 0.0, 0.0, learn)?;
            if learn {
                let (msx, msy) = (if out.predicted_probs[1] >= out.predicted_probs[0] { 1i8 } else { -1 }, if out.predicted_probs[3] >= out.predicted_probs[2] { 1i8 } else { -1 });
                let merr = if msx == self.ext_sx && msy == self.ext_sy { 0.0 } else { 1.0 };
                let aerr = if psx == self.ext_sx && psy == self.ext_sy { 0.0 } else { 1.0 };
                let conf = ((out.predicted_probs[1] - out.predicted_probs[0]).abs().min((out.predicted_probs[3] - out.predicted_probs[2]).abs())).clamp(0.0, 1.0);
                let p_ok = 0.5 + 0.5 * conf;
                let y_ok = if merr < 0.5 { 1.0 } else { 0.0 };
                self.monitor.ext.observe(self.tick, merr, aerr, conf, merr > 0.5, Some(f64::from((p_ok - y_ok).powi(2))));
            }
        }
        let auth = if self.config.use_l3_gate { self.monitor.ext.authority() } else { 1.0 };
        if self.config.use_ext_rollout && self.ext_ready && auth > 0.05 && (eo.vx_ema.abs() + eo.vy_ema.abs()) > 0.02 {
            let (mx, my, self_pos) = self.vision.self_axes();
            if let Some((sx, sy)) = self_pos {
                let (stop_x, stop_y) = if my && !mx { (Some(sx), None) } else if mx && !my { (None, Some(sy)) } else { (None, None) };
                if stop_x.is_some() || stop_y.is_some() {
                    let (rx, ry, _) = rollout_external_target(&self.ext_graph, self.vision.static_frame(), usize::from(self.config.width), usize::from(self.config.height), eo.fx, eo.fy, eo.vx_ema, eo.vy_ema, stop_x, stop_y, 20);
                    let (lx, ly) = self.vision.focus_target_f32().map_or((eo.fx, eo.fy), |(a, b)| (a * 0.5, b * 0.5));
                    self.vision.set_ext_override(Some((lx * (1.0 - auth) + rx * auth, ly * (1.0 - auth) + ry * auth)));
                }
            }
        }
        Ok(())
    }

    fn select_graph_action(&mut self, fallback: u16) -> (u16, AuthoritySource, f32) {
        let na = self.config.num_actions;
        let (mut motions, mut max_mag, mut ag_contradict) = (Vec::with_capacity(usize::from(na)), 0.0f32, 0u16);
        for a in 0..na {
            let q = self.graph.query_depth(a, 1).expect("valid action");
            let (dx, dy) = (q.step1_probs[1] - q.step1_probs[0], q.step1_probs[3] - q.step1_probs[2]);
            if self.config.use_body_slots && let Some((adx, ady)) = self.agency.cardinal_dir(a) && (dx * adx as f32 + dy * ady as f32) < -0.25 { ag_contradict += 1; }
            max_mag = max_mag.max(dx.abs() + dy.abs());
            motions.push((dx, dy));
        }
        if self.config.use_body_slots && ag_contradict >= 2 && self.agency.local_gate.authority() >= 0.65 && self.agency.vis_conf() >= 0.45 {
            max_mag = 0.0;
            for a in 0..na {
                let (adx, ady) = self.agency.cardinal_dir(a).map_or((0.0, 0.0), |(x, y)| (x as f32, y as f32));
                motions[usize::from(a)] = (adx, ady); max_mag = max_mag.max(adx.abs() + ady.abs());
            }
        }
        if max_mag < 0.25 || !self.vision.has_focus() {
            self.vision.set_last_pred_dir(None);
            return (fallback, AuthoritySource::Exploration, 0.0);
        }
        let slot_unc = self.context == ContextState::Unknown || self.graph.is_paused();
        let auth = if self.config.use_l3_gate { self.agency.local_gate.authority().max(max_mag.min(1.0) * 0.5) } else { max_mag.min(1.0) };
        let (mut best_a, mut best_s) = (0u16, f32::NEG_INFINITY);
        for (i, &(dx, dy)) in motions.iter().enumerate() {
            let s = self.vision.score_motion(dx, dy) + 1e-4 * ((self.next_u32() & 0xffff) as f32 / 65536.0);
            if s > best_s { best_s = s; best_a = i as u16; }
        }
        if matches!(self.config.verify_mode, VerifyMode::Disagreement | VerifyMode::Always) && self.verifying {
            let scores = self.all_disagreements();
            let max_d = scores.iter().copied().fold(0.0f32, f32::max);
            let do_probe = if self.verify_hold_left > 0 { true }
                else if self.config.verify_mode == VerifyMode::Always { max_d > 0.05 && self.next_u32() % 2 == 0 }
                else if slot_unc && self.graph.num_slots() < 2 { max_d > 0.15 && self.verify_steps.is_multiple_of(2) }
                else { max_d > 0.15 && scores[usize::from(best_a)] < 0.50 * max_d };
            if do_probe {
                let act = self.issue_verify_probe_from(&scores);
                let qd = quantize_step(motions[usize::from(act)].0, motions[usize::from(act)].1);
                self.vision.set_last_pred_dir((qd != (0, 0)).then_some(qd));
                return (act, AuthoritySource::Verification, auth);
            }
            if slot_unc && self.graph.num_slots() < 2 { self.verify_steps = self.verify_steps.saturating_add(1); }
        }
        let stall_lim = if self.config.base_hold > 1 { u16::from(self.config.base_hold).saturating_mul(5) } else { 4 };
        let stalled = self.stall_ticks >= stall_lim;
        let eps_num: u32 = if slot_unc && self.config.verify_mode == VerifyMode::RandomOnly { 500 }
            else if slot_unc && self.config.verify_mode == VerifyMode::Disabled { 0 }
            else if stalled { self.stall_ticks = 0; 1000 }
            else if self.config.base_hold > 1 { 8 } else if self.config.use_value_wave && !self.config.valence_respawn { 0 } else { 40 };
        if self.explore_left == 0 && eps_num > 0 && self.next_u32() % 1000 < eps_num {
            self.held_action = if stalled && na > 1 && let Some(prev) = self.last_exec_action { (prev + 1 + (self.next_u32() % u32::from(na - 1)) as u16) % na } else { (self.next_u32() % u32::from(na)) as u16 };
            if stalled && self.config.base_hold > 1 { self.explore_left = self.config.base_hold.saturating_mul(2); self.explore_random_each = false; }
            else if stalled { self.explore_left = if self.config.use_value_wave && !self.config.valence_respawn { 1 } else { 3 }; self.explore_random_each = true; }
            else { self.explore_left = self.config.base_hold.max(1); self.explore_random_each = false; }
            self.hold_left = self.explore_left;
        }
        if self.explore_left > 0 {
            let act = if self.explore_random_each && self.explore_left < 3 { (self.next_u32() % u32::from(na)) as u16 } else { self.held_action };
            self.explore_left -= 1;
            let qd = quantize_step(motions[usize::from(act)].0, motions[usize::from(act)].1);
            self.vision.set_last_pred_dir((qd != (0, 0)).then_some(qd));
            if slot_unc && self.config.verify_mode == VerifyMode::RandomOnly {
                self.monitor.verify_ticks += 1; self.verify_used_probe = true;
                return (act, AuthoritySource::Verification, 0.0);
            }
            return (act, AuthoritySource::Exploration, 0.0);
        }
        let qd = quantize_step(motions[usize::from(best_a)].0, motions[usize::from(best_a)].1);
        self.vision.set_last_pred_dir((qd != (0, 0)).then_some(qd));
        (best_a, AuthoritySource::UpperProposal, auth)
    }

    /// Strictly read-only disagreement score across competing learned hypotheses (`SparseGraph` slots + `self_local` vs `world_local`/inertia).
    pub fn query_disagreement(&self, candidate: u16) -> Result<f32, CoreError> {
        if candidate >= self.config.num_actions { return Err(CoreError::InvalidAction { action: candidate, num_actions: self.config.num_actions }); }
        let (m, mut d_slot) = (self.graph.num_slots(), 0.0f32);
        if m >= 2 {
            let preds: Vec<Vec<f32>> = (0..m).map(|s| self.graph.predict_slot(s, candidate)).collect::<Result<_, _>>()?;
            for i in 0..m { for j in (i + 1)..m { d_slot = d_slot.max(preds[i].iter().zip(&preds[j]).map(|(a, b)| (a - b).abs()).sum::<f32>()); } }
        }
        let ((ps, _, _), pw) = (self.agency.query_local(candidate)?, self.agency.query_world_at_peak());
        let d_ag = (ps[argmax(&ps)] * (1.0 - pw[argmax(&ps)])).clamp(0.0, 1.0);
        Ok(if m >= 2 && (self.context == ContextState::Unknown || self.graph.is_paused()) { 2.0 * d_slot + 0.1 * d_ag } else { d_ag + 0.5 * d_slot })
    }
    fn all_disagreements(&self) -> Vec<f32> { (0..self.config.num_actions).map(|a| self.query_disagreement(a).unwrap_or(0.0)).collect() }
    fn issue_verify_probe(&mut self) -> u16 { let s = self.all_disagreements(); self.issue_verify_probe_from(&s) }
    fn issue_verify_probe_from(&mut self, scores: &[f32]) -> u16 {
        let act = if self.verify_hold_left > 0 && let Some(prev) = self.last_verify_action { self.verify_hold_left -= 1; prev } else {
            let (mut ba, mut bs) = (0u16, f32::NEG_INFINITY);
            for (i, &sc) in scores.iter().enumerate() {
                let a = i as u16;
                let fresh = if self.last_verify_action == Some(a) { 0.70 } else if self.last_exec_action == Some(a) { 0.85 } else { 1.0 };
                let tot = sc * fresh + 1e-3 * ((self.next_u32() & 0xffff) as f32 / 65536.0);
                if tot > bs { bs = tot; ba = a; }
            }
            self.verify_hold_left = self.config.base_hold.saturating_sub(1); self.last_verify_action = Some(ba); ba
        };
        self.verify_steps = self.verify_steps.saturating_add(1); self.verify_used_probe = true; self.monitor.verify_ticks += 1; act
    }

    pub fn query(&self, candidate: u16) -> Result<QueryOut, CoreError> {
        if candidate >= self.config.num_actions { return Err(CoreError::InvalidAction { action: candidate, num_actions: self.config.num_actions }); }
        let q = self.graph.query_depth(candidate, 1)?;
        let (dx, dy) = (q.step1_probs[1] - q.step1_probs[0], q.step1_probs[3] - q.step1_probs[2]);
        Ok(QueryOut { candidate, predicted_spikes: q.step1_probs.iter().filter(|&&p| p >= 0.5).count() as u32, predicted_utility: q.predicted_utility, confidence: (dx.abs() + dy.abs()).min(1.0), controllability: self.vision.self_ctrl(), context: self.context })
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let a: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        a.config.validate()?;
        if usize::from(a.events.width()) * usize::from(a.events.height()) != usize::from(a.config.width) * usize::from(a.config.height) {
            return Err(CoreError::DimensionMismatch { expected: (a.config.width, a.config.height), got: (a.events.width(), a.events.height()) });
        }
        Ok(a)
    }
    #[inline] fn next_u32(&mut self) -> u32 { self.rng = self.rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (self.rng >> 32) as u32 }
    #[inline] fn next_round_robin_action(&mut self) -> u16 {
        let (na, need) = (self.config.num_actions, if self.config.base_hold <= 1 { 6 } else { 3 });
        if self.hold_left == 0 {
            for _ in 0..na { let c = self.rr_cursor % na; self.rr_cursor = (self.rr_cursor + 1) % na; if self.action_obs[usize::from(c)] < need { self.held_action = c; break; } }
            self.hold_left = self.config.base_hold;
        }
        self.hold_left -= 1; self.held_action
    }
    #[inline] fn next_exploration_action(&mut self) -> u16 {
        if self.hold_left == 0 { self.held_action = (self.next_u32() % u32::from(self.config.num_actions)) as u16; self.hold_left = self.config.base_hold; }
        self.hold_left -= 1; self.held_action
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn dot_frame(w: usize, h: usize, x: usize, y: usize) -> Vec<u8> { let mut c = vec![0u8; w * h]; c[y * w + x] = 1; c }

    #[test] fn query_disagreement_is_read_only_and_transfer_resets_auth() {
        let mut ag = Agent::new(CoreConfig::new(8, 6, 4, 99)).unwrap();
        let f = dot_frame(8, 6, 4, 3);
        ag.reconnect(SensoryInput::new(8, 6, &f)).unwrap();
        let snap = ag.save_bytes().unwrap();
        for a in 0..4 { assert!(ag.query_disagreement(a).unwrap() >= 0.0); }
        assert!(ag.query_disagreement(4).is_err() && ag.save_bytes().unwrap() == snap);
        let mut g = percept::AuthorityGate::new(4);
        for i in 0..20u64 { g.observe(1 + i * 5, 0.0, 1.0, 0.9, false, Some(0.002)); }
        assert!(g.authority() >= 0.95);
        g.reset_for_transfer();
        assert_eq!((g.authority(), g.transfer_proposals, g.retractions), (0.0, 1, 1));
        assert!(g.expected_err() < 0.05 && ag.monitor().verify_info_ratio() == 0.0);
    }

    #[test] fn rejects_invalid_frames_without_mutating_state() {
        let mut agent = Agent::new(CoreConfig::new(4, 3, 3, 7)).unwrap();
        let snap = agent.save_bytes().unwrap();
        assert!(matches!(agent.reconnect(SensoryInput::new(4, 3, &[0,0,2,0,0,0,0,0,0,0,0,0])), Err(CoreError::NonBinaryCell { index: 2, value: 2 })));
        assert_eq!(agent.save_bytes().unwrap(), snap);
        assert!(matches!(agent.step(StepInput { frame: Some(SensoryInput::new(4, 3, &[0u8; 5])), prev_action: None, utility: 0.0, effort: 0.0 }, true), Err(CoreError::LengthMismatch { expected: 12, got: 5 })));
        assert_eq!(agent.save_bytes().unwrap(), snap);
        let ok = dot_frame(4, 3, 1, 1);
        assert!(matches!(agent.step(StepInput { frame: Some(SensoryInput::new(4, 3, &ok)), prev_action: Some(3), utility: 0.0, effort: 0.0 }, true), Err(CoreError::InvalidAction { action: 3, num_actions: 3 })));
        assert!(matches!(agent.step(StepInput { frame: Some(SensoryInput::new(4, 3, &ok)), prev_action: None, utility: f32::NAN, effort: 0.0 }, true), Err(CoreError::NonFiniteScalar { field: "utility" })));
        assert_eq!(agent.save_bytes().unwrap(), snap);
    }

    #[test] fn sparse_events_track_direction_duplicates_and_gaps() {
        let mut l = EventLayer::new(6, 5).unwrap();
        let f0 = dot_frame(6, 5, 2, 2);
        let v0 = l.observe(SensoryInput::new(6, 5, &f0)).unwrap();
        assert!(!v0.transition_valid && v0.spike_count() == 0 && v0.active_cells == 1);
        assert_eq!(l.observe(SensoryInput::new(6, 5, &f0)).unwrap().spike_count(), 0);
        assert_eq!(l.observe(SensoryInput::new(6, 5, &dot_frame(6, 5, 3, 2))).unwrap().edge_shift, [1, 0]);
        assert_eq!(l.observe(SensoryInput::new(6, 5, &dot_frame(6, 5, 3, 1))).unwrap().edge_shift, [0, -1]);
        l.clear_continuity();
        assert!(!l.observe(SensoryInput::new(6, 5, &dot_frame(6, 5, 0, 4))).unwrap().transition_valid);
    }

    #[test] fn query_is_read_only_and_mid_run_checkpoint_continues_identically() {
        let mut a = Agent::new(CoreConfig::new(8, 6, 4, 2340)).unwrap();
        a.reconnect(SensoryInput::new(8, 6, &dot_frame(8, 6, 1, 1))).unwrap();
        let mut pa = None;
        for t in 0..37usize {
            let f = dot_frame(8, 6, (t + 1) % 8, (t / 3) % 6);
            let frame = (t != 19).then_some(SensoryInput::new(8, 6, &f));
            let (act, _) = a.step(StepInput { frame, prev_action: pa, utility: if t % 11 == 0 { 0.5 } else { 0.0 }, effort: 0.01 }, true).unwrap();
            pa = frame.map(|_| act);
        }
        let saved = a.save_bytes().unwrap();
        for c in 0..4 { assert_eq!(a.query(c).unwrap().candidate, c); }
        assert!(a.query(4).is_err() && a.save_bytes().unwrap() == saved);
        let mut b = Agent::load_bytes(&saved).unwrap();
        assert_eq!(a, b);
        for t in 37..128usize {
            if t == 80 { let re = dot_frame(8, 6, 4, 4); a.reconnect(SensoryInput::new(8, 6, &re)).unwrap(); b.reconnect(SensoryInput::new(8, 6, &re)).unwrap(); pa = None; }
            let f = dot_frame(8, 6, (t * 3) % 8, (t * 5) % 6);
            let inp = StepInput { frame: (t != 60).then_some(SensoryInput::new(8, 6, &f)), prev_action: pa, utility: if t % 13 == 0 { -0.65 } else { 0.0 }, effort: 0.0 };
            let (ra, rb) = (a.step(inp, t % 2 == 0).unwrap(), b.step(inp, t % 2 == 0).unwrap());
            assert_eq!(ra, rb); pa = inp.frame.map(|_| ra.0);
        }
        assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());
    }

    #[test] fn no_action_transition_without_executed_action_and_utility_isolated_from_l0() {
        let mut a1 = Agent::new(CoreConfig::new(6, 5, 3, 42)).unwrap();
        let mut a2 = a1.clone();
        for t in 0..32usize {
            let f = dot_frame(6, 5, t % 6, (t / 2) % 5);
            let (_, s1) = a1.step(StepInput { frame: Some(SensoryInput::new(6, 5, &f)), prev_action: None, utility: if t % 5 == 0 { 1.0 } else { 0.0 }, effort: 0.0 }, true).unwrap();
            let (_, s2) = a2.step(StepInput { frame: Some(SensoryInput::new(6, 5, &f)), prev_action: None, utility: if t % 7 == 0 { -0.65 } else { 0.0 }, effort: 0.25 }, true).unwrap();
            assert!(!s1.action_transition_valid && s1.onset_spikes == s2.onset_spikes && s1.edge_shift == s2.edge_shift);
        }
        assert_eq!((a1.action_transitions(), a1.event_layer()), (0, a2.event_layer()));
    }

    #[test] fn multimodal_stream_partial_dropout_and_checkpoint_invariants() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut c = CoreConfig::new(6, 5, 4, 77); c.base_hold = 1; c.graph_mode = mode; c.stream_channels = 4; c.stream_max_lag = 4;
            let (mut a, f0) = (Agent::new(c).unwrap(), dot_frame(6, 5, 2, 2));
            a.reconnect_multimodal(Some(SensoryInput::new(6, 5, &f0)), Some(&[0, 1, 0, 1])).unwrap();
            let s0 = a.save_bytes().unwrap();
            assert!(a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 1]), true).is_err());
            assert!(a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0]), true).is_err());
            assert_eq!(a.save_bytes().unwrap(), s0);
            for t in 0..8u8 { let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(6, 5, &f0)), prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[t & 1, 0, 1, 0]), true).unwrap(); }
            assert_eq!((a.agency().action_updates, a.tool().action_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates()), (0, 0, 0, 0));
            for t in 0..24usize { let f = dot_frame(6, 5, (t + 1) % 6, 2); let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(6, 5, &f)), prev_action: Some((t % 4) as u16), utility: 0.0, effort: 0.0 }, Some(&[u8::from(t % 4 == 0), 0, 1, 0]), true).unwrap(); }
            let snap = a.save_bytes().unwrap();
            for act in 0..4 { assert!(a.query_stream_disagreement(act).unwrap() >= 0.0); }
            assert!(a.query_stream_disagreement(4).is_err() && a.save_bytes().unwrap() == snap);
            let mut b = Agent::load_bytes(&snap).unwrap();
            for t in 24..56usize {
                let f = dot_frame(6, 5, (t * 2) % 6, 2);
                let (fr, so) = match t { 30 => (None, Some(&[1u8, 0, 0, 1][..])), 38 => (Some(SensoryInput::new(6, 5, &f)), None), 44 => (None, None), _ => (Some(SensoryInput::new(6, 5, &f)), Some(&[u8::from(t % 4 == 0), 1, 0, 0][..])) };
                let inp = StepInput { frame: fr, prev_action: (t != 45).then_some((t % 4) as u16), utility: 0.0, effort: 0.0 };
                assert_eq!(a.step_multimodal(inp, so, true).unwrap(), b.step_multimodal(inp, so, true).unwrap());
            }
            assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());
            let mut cb = c; cb.use_stream_cross = true; cb.use_stream_planner = true; cb.bridge_2d_to_stream = true;
            let mut ab = Agent::new(cb).unwrap();
            assert_eq!(ab.stream_bridge_offset(), Some(4));
            ab.reconnect_multimodal(Some(SensoryInput::new(6, 5, &f0)), Some(&[0, 1, 0, 1])).unwrap();
            let sb = ab.save_bytes().unwrap();
            assert!(ab.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0; 8]), true).is_err() && ab.save_bytes().unwrap() == sb);
            assert_eq!((ab.wm_rejected_writes(), ab.wm_promotions(), ab.wm_cue_relevance(&[0; 32])), (0, 0, 0.0));
        }
    }

    #[test] fn event_driven_exact_parity_and_replay_invariants_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut c0 = CoreConfig::new(10, 6, 4, 7440); c0.base_hold = 1; c0.graph_mode = mode; c0.use_2d_planner = true;
            let mut c1 = c0; c1.use_event_driven = true;
            let (mut a0, mut a1, mut b, mut pa) = (Agent::new(c0).unwrap(), Agent::new(c1).unwrap(), vec![0u8; 60], None);
            for t in 0..80usize {
                b.fill(0); b[2 * 10 + 7] = 1; b[3 * 10 + 7] = 1; b[(1 + (t / 6) % 4) * 10 + (1 + t % 5)] = 1;
                let fr = SensoryInput::new(10, 6, &b); if t == 0 { a0.reconnect(fr).unwrap(); a1.reconnect(fr).unwrap(); }
                let (act0, _) = a0.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
                let (act1, _) = a1.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
                assert_eq!(act0, act1); pa = Some(act0);
            }
            let mut cr = c1; cr.use_neural_replay = true;
            let mut ar = Agent::new(cr).unwrap(); ar.reconnect(SensoryInput::new(10, 6, &b)).unwrap();
            for _ in 0..12 { let _ = ar.step(StepInput { frame: Some(SensoryInput::new(10, 6, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, false).unwrap(); }
            assert_eq!((ar.episodic().replay_pulses, ar.episodic().replay_accepted, ar.agency().action_updates, ar.graph_events()), (0, 0, 0, 0));
        }
    }
}
