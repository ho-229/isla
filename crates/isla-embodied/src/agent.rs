//! Unified closed-loop 2D embodied player ([`EmbodiedAgent`]) and clean configuration ([`PlayerConfig`]).
//!
//! Composes domain-agnostic primitives from `isla_core` (`SparseGraph`, `SelfMonitor`,
//! `EpisodicMemory`, `PlasticValenceNet`, `ContextMemoryZone`, optional `StreamStack` and
//! `LatentAssemblyZone`) with the 2D visual/motor frontend (`EventLayer`, `ReafferenceField`,
//! `ContactToolTracker`, `VisualFrontend`, `Planner2D`).

use crate::agency::{AgencyConfig, AgencyMode, ReafferenceField};
use crate::events::{EventLayer, EventView};
use crate::frontend::{EPI_KEY_DIM, ExtObs, PROPRIO_DIM, REL_OBS_DIM, VISUAL_FEAT_DIM, VisualFrontend, quantize_step};
use crate::motion::rollout_external_target;
use crate::planner2d::Planner2D;
use crate::tool::ContactToolTracker;
use crate::{SensoryInput, StepInput};
use isla_core::authority::SelfMonitor;
use isla_core::graph::{GraphAblations, GraphConfig, Mode, SparseGraph};
use isla_core::latent::{LatentAssemblyZone, LatentConfig};
use isla_core::memory::{ContextMemoryZone, EpisodicMemory, PATCH_DIM, PlasticValenceNet};
use isla_core::ops::argmax;
use isla_core::recruit::ResidualRecruitZone;
use isla_core::relation::{EntityObs, RelConfig, RelCuriosityPlan, RelGraph, RelPlan};
use isla_core::stream::ChannelAgency;
use isla_core::stream_zones::{
    ConjunctiveDelayZone, CrossChannelConjZone, StreamGoalZone, StreamStack, StreamStackConfig,
};
use isla_core::subgoal::{CuriosityMemory, CuriosityPlan, MotorBridge, SubgoalPlan};
use isla_core::{Ablation, AuthoritySource, ContextState, CoreError, VerifyMode};
use serde::{Deserialize, Serialize};

pub const BRIDGE_2D_BITS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryOut {
    pub candidate: u16,
    pub predicted_spikes: u32,
    pub predicted_utility: f32,
    pub confidence: f32,
    pub controllability: f32,
    pub context: ContextState,
}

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
    pub shift: (i8, i8),
    pub contact_pre_pred: Option<f32>,
    pub high_conf_error: bool,
    pub body_auth: f32,
    pub ego_auth: f32,
    pub valence_auth: f32,
    pub ext_auth: f32,
}

/// Optional abstract binary stream / emergent latent attachment for multimodal embodied runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamAttachConfig {
    pub channels: u16,
    pub max_lag: u8,
    pub use_conj: bool,
    pub use_cross: bool,
    pub use_recruit: bool,
    pub use_planner: bool,
    pub use_subgoal: bool,
    pub use_curiosity: bool,
    pub plan_depth: u8,
    pub bridge_2d: bool,
    pub latent_input_dim: u16,
    pub latent_units: u16,
    pub latent_from_retina: bool,
}

impl StreamAttachConfig {
    pub fn new(channels: u16, max_lag: u8) -> Self {
        Self {
            channels,
            max_lag,
            use_conj: true,
            use_cross: false,
            use_recruit: false,
            use_planner: false,
            use_subgoal: false,
            use_curiosity: false,
            plan_depth: 3,
            bridge_2d: false,
            latent_input_dim: 0,
            latent_units: 0,
            latent_from_retina: false,
        }
    }
    #[inline]
    pub fn total_channels(&self) -> u16 {
        let base = if self.channels > 0 {
            self.channels.saturating_add(if self.bridge_2d { BRIDGE_2D_BITS as u16 } else { 0 })
        } else {
            0
        };
        if self.latent_input_dim > 0 { base.saturating_add(self.latent_units) } else { base }
    }
}

/// Clean unified configuration for [`EmbodiedAgent`].
///
/// [`PlayerConfig::new`] enables the complete mature embodied player stack by default
/// (multi-slot body map, 2D motion compensation, contact tool tracking, 2D planner,
/// event-driven scheduling, DG/CA3 1-shot episodic memory, spontaneous neural replay,
/// backprop-free plastic cortex, and event-gated working memory).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerConfig {
    pub width: u16,
    pub height: u16,
    pub num_actions: u16,
    pub seed: u64,
    pub base_hold: u8,
    pub graph_mode: Mode,
    pub ablation: Ablation,
    pub verify_mode: VerifyMode,
    pub use_event_driven: bool,
    pub use_2d_planner: bool,
    pub use_episodic: bool,
    pub use_cortical_memory: bool,
    pub use_plastic_cortex: bool,
    pub use_neural_replay: bool,
    pub use_wm_zone: bool,
    #[serde(default)]
    pub use_rel_graph: bool,
    pub stream: Option<StreamAttachConfig>,
}

impl PlayerConfig {
    pub fn new(width: u16, height: u16, num_actions: u16, seed: u64) -> Self {
        Self {
            width,
            height,
            num_actions,
            seed,
            base_hold: 1,
            graph_mode: Mode::SpikingBinary,
            ablation: Ablation::Full,
            verify_mode: VerifyMode::Disagreement,
            use_event_driven: true,
            use_2d_planner: true,
            use_episodic: true,
            use_cortical_memory: true,
            use_plastic_cortex: true,
            use_neural_replay: true,
            use_wm_zone: true,
            use_rel_graph: false,
            stream: None,
        }
    }
    #[inline] pub fn with_hold(mut self, base_hold: u8) -> Self { self.base_hold = base_hold; self }
    #[inline] pub fn with_mode(mut self, mode: Mode) -> Self { self.graph_mode = mode; self }
    #[inline] pub fn with_rel_graph(mut self, enabled: bool) -> Self { self.use_rel_graph = enabled; self }
    #[inline] pub fn with_stream(mut self, stream: StreamAttachConfig) -> Self { self.stream = Some(stream); self }
    #[inline] pub fn stream_total_channels(&self) -> u16 { self.stream.map_or(0, |s| s.total_channels()) }

    pub fn validate(&self) -> Result<(), CoreError> {
        let n = usize::from(self.width) * usize::from(self.height);
        if n == 0 || n > usize::from(u16::MAX) {
            return Err(CoreError::InvalidDimensions { width: self.width, height: self.height });
        }
        if self.num_actions < 2 {
            return Err(CoreError::InvalidActionCount { actions: self.num_actions });
        }
        if self.base_hold == 0 {
            return Err(CoreError::InvalidHoldLength);
        }
        if let Some(sc) = self.stream {
            let tot = sc.total_channels();
            if tot > 0 && (sc.max_lag == 0 || sc.max_lag > 16) {
                return Err(CoreError::InvalidHoldLength);
            }
            if sc.use_planner && !(1..=5).contains(&sc.plan_depth) {
                return Err(CoreError::InvalidHoldLength);
            }
            if sc.latent_input_dim > 0 {
                if sc.latent_input_dim < 2 || sc.latent_input_dim > 1024 || sc.latent_units < 2 || sc.latent_units > 64 {
                    return Err(CoreError::InvalidDimensions { width: sc.latent_input_dim, height: sc.latent_units });
                }
                if sc.latent_from_retina && usize::from(sc.latent_input_dim) != n {
                    return Err(CoreError::LengthMismatch { expected: n, got: usize::from(sc.latent_input_dim) });
                }
            }
        }
        Ok(())
    }
}

struct Bridge2DMotor<'a> {
    offset: usize,
    width: i32,
    height: i32,
    agency: &'a ReafferenceField,
}

impl MotorBridge for Bridge2DMotor<'_> {
    fn is_controllable(&self, channel: usize) -> bool {
        self.agency.local_gate.authority() >= 0.50 && channel >= self.offset && (channel - self.offset) <= 2
    }
    fn actions_for_target(&self, channel: usize, target_bit: u8, num_actions: u16) -> Vec<(u16, f32)> {
        let mut out = Vec::new();
        if !self.is_controllable(channel) { return out; }
        let (bi, want) = (channel - self.offset, if target_bit == 1 { 1 } else { -1 });
        if bi <= 1 {
            let rem = self.agency.belief_peak().map_or(2.0, |(px, py, _)| {
                let (pos, half) = if bi == 0 { (px, self.width / 2) } else { (py, self.height / 2) };
                if target_bit == 1 { (half - pos).max(1) as f32 } else { (pos - (half - 1)).max(1) as f32 }
            });
            let dir = if bi == 0 { (want, 0) } else { (0, want) };
            for a in 0..num_actions {
                if self.agency.cardinal_dir(a) == Some(dir) { out.push((a, rem)); }
            }
        } else if bi == 2 && target_bit == 1 {
            for a in 0..num_actions {
                if self.agency.cardinal_dir(a).is_some() { out.push((a, 1.0)); }
            }
        }
        out
    }
}

#[derive(Default)]
struct FrameStepOut {
    tv: bool, atv: bool, os: u32, fs: u32, ac: u32, sh: [i32; 2],
    sf: bool, smv: bool, graph_visits: u32, shift: (i8, i8),
    contact_pre_pred: Option<f32>, hce: bool,
}

/// Unified pure-CPU sparse closed-loop 2D embodied player.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbodiedAgent {
    config: PlayerConfig,
    tick: u64,
    rng: u64,
    events: EventLayer,
    agency: ReafferenceField,
    tool: ContactToolTracker,
    vision: VisualFrontend,
    graph: SparseGraph,
    ext_graph: SparseGraph,
    #[serde(default)] latent: Option<LatentAssemblyZone>,
    #[serde(default)] stream: Option<StreamStack>,
    #[serde(default)] planner2d: Option<Planner2D>,
    #[serde(default)] rel_graph: Option<RelGraph>,
    #[serde(default)] rel_prev_ents: Vec<EntityObs>,
    #[serde(default)] rel_idle_ticks: u16,
    #[serde(default)] rel_plan_hold_left: u8,
    #[serde(default)] rel_plan_held_act: u16,
    #[serde(default)] rel_last_self_id: Option<u32>,
    #[serde(default)] rel_last_self_hint: Option<(i32, i32)>,
    #[serde(default)] rel_prev_key_dir: (i8, i8),
    #[serde(default)] rel_last_move_act: Option<u16>,
    monitor: SelfMonitor,
    graph_ready: bool,
    graph_events: u64,
    context: ContextState,
    ext_track_id: Option<u32>,
    ext_sx: i8,
    ext_sy: i8,
    ext_ready: bool,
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
    #[serde(default)] last_proposed_action: Option<u16>,
    key_streak: u16,
    key_moves: u16,
    prev_key_dir: (i8, i8),
    last_move_dir: (i8, i8),
    #[serde(default)] verifying: bool,
    #[serde(default)] verify_used_probe: bool,
    #[serde(default)] verify_steps: u16,
    #[serde(default)] verify_cooldown: u16,
    #[serde(default)] verify_hold_left: u8,
    #[serde(default)] last_verify_action: Option<u16>,
    #[serde(default)] last_was_verify: bool,
    #[serde(default)] episode_verify_effort: f32,
    missing_ticks: u64,
    reconnect_count: u64,
    action_transitions: u64,
    cumulative_utility: f64,
    cumulative_effort: f64,
}

impl EmbodiedAgent {
    pub fn new(config: PlayerConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let events = EventLayer::new(config.width, config.height)?;
        let mut acfg = AgencyConfig::new(config.width, config.height, config.num_actions, config.seed, config.graph_mode);
        acfg.base_hold = config.base_hold;
        acfg.use_motion_comp = true;
        acfg.use_body_slots = true;
        acfg.use_event_driven = config.use_event_driven;
        let agency = ReafferenceField::new(acfg)?;
        let tool = ContactToolTracker::new(config.width, config.height, config.num_actions, config.seed, config.graph_mode)?;
        let use_epi = config.use_episodic && matches!(config.ablation, Ablation::WithMemory | Ablation::Full);
        let use_app = config.use_cortical_memory && matches!(config.ablation, Ablation::WithMemory | Ablation::Full);
        let vision = VisualFrontend::new(
            config.width, config.height, config.seed, config.graph_mode,
            false, use_app, true, false,
            use_epi, true, true, config.use_wm_zone, true, true,
        )?
        .with_stage64(config.use_event_driven, config.use_neural_replay && use_epi)
        .with_stage65(config.use_plastic_cortex && use_app, false, false)
        .with_no_shatter_blobs(config.use_rel_graph);
        let graph = SparseGraph::new(GraphConfig::new(VISUAL_FEAT_DIM, config.num_actions, config.seed, config.graph_mode))?;
        let ext_graph = SparseGraph::new(
            GraphConfig::new(12, 2, config.seed.wrapping_add(0x5a5a), config.graph_mode)
                .with_ablations(GraphAblations { single_slot: true, single_fast_trace: true, ..Default::default() }),
        )?;
        let (latent, stream) = if let Some(sc) = config.stream {
            let lat = if sc.latent_input_dim > 0 {
                let mut lcfg = LatentConfig::new(sc.latent_input_dim, sc.latent_units, config.num_actions, config.seed ^ 0x8008_a5a5, config.graph_mode);
                lcfg.use_event_driven = config.use_event_driven;
                Some(LatentAssemblyZone::new(lcfg)?)
            } else { None };
            let tot = sc.total_channels();
            let st = if tot > 0 {
                let mut stc = StreamStackConfig::new(tot, config.num_actions, sc.max_lag, config.seed, config.graph_mode);
                stc.use_conj = sc.use_conj;
                stc.use_cross = sc.use_cross;
                stc.use_recruit = sc.use_recruit;
                stc.use_planner = sc.use_planner;
                stc.use_subgoal = sc.use_subgoal;
                stc.use_curiosity = sc.use_curiosity;
                stc.use_event_driven = config.use_event_driven;
                Some(StreamStack::new(stc)?)
            } else { None };
            (lat, st)
        } else { (None, None) };
        let planner2d = (config.use_2d_planner && !config.use_rel_graph).then(|| {
            Planner2D::new(config.width, config.height, config.seed ^ 0x632d_0001, config.graph_mode)
                .with_event_driven(config.use_event_driven)
        });
        let rel_graph = if config.use_rel_graph {
            let rcfg = RelConfig::new(
                PATCH_DIM as u16,
                REL_OBS_DIM as u16,
                config.num_actions,
                config.seed ^ 0x5247_0001,
                config.graph_mode,
            )
            .with_proprio(PROPRIO_DIM as u16)
            .with_event_driven(config.use_event_driven);
            Some(RelGraph::new(rcfg)?)
        } else {
            None
        };
        Ok(Self {
            config,
            tick: 0,
            rng: config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            events, agency, tool, vision, graph, ext_graph, latent, stream, planner2d,
            rel_graph,
            rel_prev_ents: Vec::new(),
            rel_idle_ticks: 0,
            rel_plan_hold_left: 0,
            rel_plan_held_act: 0,
            rel_last_self_id: None,
            rel_last_self_hint: None,
            rel_prev_key_dir: (0, 0),
            rel_last_move_act: None,
            monitor: SelfMonitor::default(),
            graph_ready: false, graph_events: 0, context: ContextState::ProvisionalInitial,
            ext_track_id: None, ext_sx: 1, ext_sy: 1, ext_ready: false,
            held_action: 0, hold_left: 0, explore_left: 0, explore_random_each: false,
            stall_ticks: 0, since_self_move: 0, warmup_ticks: 0, rr_cursor: 0,
            action_obs: vec![0; usize::from(config.num_actions)],
            last_exec_action: None, last_proposed_action: None,
            key_streak: 0, key_moves: 0, prev_key_dir: (0, 0), last_move_dir: (0, 0),
            verifying: false, verify_used_probe: false, verify_steps: 0, verify_cooldown: 0,
            verify_hold_left: 0, last_verify_action: None, last_was_verify: false, episode_verify_effort: 0.0,
            missing_ticks: 0, reconnect_count: 0, action_transitions: 0,
            cumulative_utility: 0.0, cumulative_effort: 0.0,
        })
    }

    #[inline] pub fn set_verify_mode(&mut self, mode: VerifyMode) { self.config.verify_mode = mode; }
    #[inline] pub fn config(&self) -> PlayerConfig { self.config }
    #[inline] pub fn tick(&self) -> u64 { self.tick }
    #[inline] pub fn context(&self) -> ContextState { self.context }
    #[inline] pub fn event_layer(&self) -> &EventLayer { &self.events }
    #[inline] pub fn event_view(&self) -> EventView<'_> { self.events.view() }
    #[inline] pub fn action_transitions(&self) -> u64 { self.action_transitions }
    #[inline] pub fn missing_ticks(&self) -> u64 { self.missing_ticks }
    #[inline] pub fn reconnect_count(&self) -> u64 { self.reconnect_count }
    #[inline] pub fn agency(&self) -> &ReafferenceField { &self.agency }
    #[inline] pub fn tool(&self) -> &ContactToolTracker { &self.tool }
    #[inline] pub fn vision(&self) -> &VisualFrontend { &self.vision }
    #[inline] pub fn latent(&self) -> Option<&LatentAssemblyZone> { self.latent.as_ref() }
    #[inline] pub fn stream(&self) -> Option<&ChannelAgency> { self.stream.as_ref().map(|s| &s.agency) }
    #[inline] pub fn stream_conj(&self) -> Option<&ConjunctiveDelayZone> { self.stream.as_ref().and_then(|s| s.conj.as_ref()) }
    #[inline] pub fn stream_cross(&self) -> Option<&CrossChannelConjZone> { self.stream.as_ref().and_then(|s| s.cross.as_ref()) }
    #[inline] pub fn stream_recruit(&self) -> Option<&ResidualRecruitZone> { self.stream.as_ref().and_then(|s| s.recruit.as_ref()) }
    #[inline] pub fn stream_goal(&self) -> Option<&StreamGoalZone> { self.stream.as_ref().and_then(|s| s.goal.as_ref()) }
    #[inline] pub fn planner2d(&self) -> Option<&Planner2D> { self.planner2d.as_ref() }
    #[inline] pub fn rel_graph(&self) -> Option<&RelGraph> { self.rel_graph.as_ref() }
    /// Strictly read-only prospective plan from the opt-in core [`RelGraph`].
    pub fn query_rel_plan(&self) -> Result<Option<RelPlan>, CoreError> {
        let Some(rg) = self.rel_graph.as_ref() else { return Ok(None); };
        let (_, ents) = self.vision.extract_rel_entities_with_hint(self.rel_last_self_hint, self.rel_last_self_id);
        rg.query_plan(&ents)
    }
    pub fn query_rel_curiosity(&self) -> Result<Option<RelCuriosityPlan>, CoreError> {
        let Some(rg) = self.rel_graph.as_ref() else { return Ok(None); };
        let (_, ents) = self.vision.extract_rel_entities_with_hint(self.rel_last_self_hint, self.rel_last_self_id);
        rg.query_curiosity(&ents)
    }
    #[inline] pub fn agency_mode(&self) -> AgencyMode { self.agency.mode() }
    #[inline] pub fn graph(&self) -> &SparseGraph { &self.graph }
    #[inline] pub fn ext_graph(&self) -> &SparseGraph { &self.ext_graph }
    #[inline] pub fn monitor(&self) -> &SelfMonitor { &self.monitor }
    #[inline] pub fn episodic(&self) -> &EpisodicMemory { self.vision.episodic() }
    #[inline] pub fn val_net(&self) -> &PlasticValenceNet { self.vision.val_net() }
    #[inline] pub fn query_cortical_val(&self, patch: &[u8; PATCH_DIM]) -> (f32, f32, f32) { self.vision.val_net_predict(patch) }
    #[inline] pub fn set_use_episodic(&mut self, enabled: bool) { self.vision.set_use_episodic(enabled); }
    #[inline] pub fn replay_consolidate(&mut self, pulses: usize) -> u64 { self.vision.replay_consolidate(pulses, false) }
    #[inline] pub fn replay_consolidate_sham(&mut self, pulses: usize) -> u64 { self.vision.replay_consolidate(pulses, true) }
    #[inline] pub fn wm_zone(&self) -> &ContextMemoryZone { self.vision.wm_zone() }
    #[inline] pub fn wm_rejected_writes(&self) -> u64 { self.vision.wm_rejected_writes() }
    #[inline] pub fn wm_promotions(&self) -> u64 { self.vision.wm_promotions() }
    #[inline] pub fn wm_cue_relevance(&self, ctx32: &[u8]) -> f32 { self.vision.wm_cue_relevance(ctx32) }
    #[inline] pub fn query_episode(&self, key: &[u8]) -> (f32, f32) { self.vision.query_episode(key) }
    #[inline] pub fn current_episode_key(&self, patch: &[u8; PATCH_DIM]) -> [u8; EPI_KEY_DIM] { self.vision.epi_key_for_patch(patch) }
    #[inline] pub fn cell_effort_at(&self, x: usize, y: usize) -> f32 { self.vision.cell_effort_at(x, y) }
    #[inline] pub fn cumulative_utility(&self) -> f64 { self.cumulative_utility }
    #[inline] pub fn cumulative_effort(&self) -> f64 { self.cumulative_effort }
    #[inline] pub fn net_utility(&self) -> f64 { self.cumulative_utility - self.cumulative_effort }
    #[inline] pub fn graph_events(&self) -> u64 { self.graph_events }
    #[inline] pub fn self_found(&self) -> bool { self.agency.local_gate.authority() >= 0.30 && self.agency.belief_peak().is_some() }
    #[inline] pub fn self_center_2x(&self) -> Option<(i16, i16)> {
        (self.agency.local_gate.authority() >= 0.30).then(|| self.agency.belief_peak().map(|(x, y, _)| ((x * 2) as i16, (y * 2) as i16))).flatten()
    }
    #[inline] pub fn stream_bridge_offset(&self) -> Option<usize> {
        self.config.stream.filter(|s| s.bridge_2d && s.channels > 0).map(|s| usize::from(s.channels))
    }
    #[inline] pub fn stream_latent_offset(&self) -> Option<usize> {
        self.config.stream.filter(|s| s.latent_input_dim > 0).map(|s| {
            usize::from(s.channels) + if s.bridge_2d && s.channels > 0 { BRIDGE_2D_BITS } else { 0 }
        })
    }
    pub fn query_plan_2d(&self, frame: SensoryInput<'_>) -> Result<Option<u16>, CoreError> {
        self.events.validate(frame)?;
        Ok(self.planner2d.as_ref().and_then(|p| {
            p.plan_action(frame.cells, &self.agency, &self.tool, &self.vision, true, true, self.config.num_actions).map(|(a, _)| a)
        }))
    }
    pub fn query_plan_stream(&self, depth: u8) -> Result<Option<(u16, f32, f32)>, CoreError> {
        if !(1..=5).contains(&depth) { return Err(CoreError::InvalidHoldLength); }
        Ok(self.stream.as_ref().and_then(|s| s.query_plan(depth, true)).map(|(a, q, ga, _)| (a, q, ga)))
    }
    fn bridge_motor(&self) -> Option<Bridge2DMotor<'_>> {
        self.stream_bridge_offset().map(|offset| Bridge2DMotor {
            offset, width: i32::from(self.config.width), height: i32::from(self.config.height), agency: &self.agency,
        })
    }
    pub fn query_subgoal_plan(&self) -> Option<SubgoalPlan> {
        let bm = self.bridge_motor();
        let b: Option<&dyn MotorBridge> = bm.as_ref().map(|x| x as &dyn MotorBridge);
        self.stream.as_ref().and_then(|s| s.query_subgoal_plan(true, b))
    }
    pub fn query_curiosity_plan(&self) -> Option<CuriosityPlan> {
        let bm = self.bridge_motor();
        let b: Option<&dyn MotorBridge> = bm.as_ref().map(|x| x as &dyn MotorBridge);
        self.stream.as_ref().and_then(|s| s.query_curiosity_plan(b))
    }
    #[inline] pub fn curiosity_updates(&self) -> u64 { self.stream.as_ref().and_then(|s| s.curiosity.as_ref()).map_or(0, CuriosityMemory::updates) }
    pub fn query_stream_disagreement(&self, c: u16) -> Result<f32, CoreError> {
        if c >= self.config.num_actions { Err(CoreError::InvalidAction { action: c, num_actions: self.config.num_actions }) }
        else { self.stream.as_ref().map_or(Ok(0.0), |s| s.agency.query_disagreement(c)) }
    }
    pub fn stream_max_auth(&self) -> f32 {
        let ch = match self.config.stream {
            Some(sc) if self.latent.is_some() => sc.total_channels(),
            Some(sc) => sc.channels,
            None => 0,
        };
        self.stream.as_ref().map_or(0.0, |s| s.max_auth(ch))
    }
    /// Strictly read-only first-person action selection querying `agency.query_ego(a)`.
    pub fn choose_ego_action(&self, target_dx: i32, target_dy: i32) -> u16 {
        (0..self.config.num_actions).min_by_key(|&a| {
            let (_, (gx, gy), _) = self.agency.query_ego(a).expect("valid action");
            (target_dx + i32::from(gx)).abs() + (target_dy + i32::from(gy)).abs()
        }).unwrap_or(0)
    }

    fn clear_transient(&mut self) {
        self.hold_left = 0; self.explore_left = 0; self.explore_random_each = false;
        self.stall_ticks = 0; self.since_self_move = 0; self.last_exec_action = None; self.last_proposed_action = None;
        self.key_streak = 0; self.key_moves = 0; self.prev_key_dir = (0, 0); self.last_move_dir = (0, 0);
        self.ext_track_id = None; self.ext_ready = false;
        self.verifying = false; self.verify_used_probe = false; self.verify_steps = 0;
        self.verify_hold_left = 0; self.last_was_verify = false; self.episode_verify_effort = 0.0;
        self.rel_prev_ents.clear(); self.rel_idle_ticks = 0; self.rel_plan_hold_left = 0; self.rel_plan_held_act = 0;
        self.rel_last_self_id = None; self.rel_last_self_hint = None; self.rel_prev_key_dir = (0, 0); self.rel_last_move_act = None;
    }

    fn validate_stream(&self, s: &[u8]) -> Result<(), CoreError> {
        let e = usize::from(self.config.stream.map_or(0, |c| c.channels));
        if s.len() != e { Err(CoreError::LengthMismatch { expected: e, got: s.len() }) }
        else { s.iter().enumerate().find(|&(_, &v)| v > 1).map_or(Ok(()), |(index, &value)| Err(CoreError::NonBinaryCell { index, value })) }
    }
    fn validate_sensory(&self, s: &[u8]) -> Result<(), CoreError> {
        let e = usize::from(self.config.stream.map_or(0, |c| c.latent_input_dim));
        if s.len() != e { Err(CoreError::LengthMismatch { expected: e, got: s.len() }) }
        else { s.iter().enumerate().find(|&(_, &v)| v > 1).map_or(Ok(()), |(index, &value)| Err(CoreError::NonBinaryCell { index, value })) }
    }
    fn clear_2d_continuity(&mut self) {
        self.events.clear_continuity(); self.agency.missing(); self.tool.clear_continuity(); self.vision.clear_continuity();
        if let Some(p) = self.planner2d.as_mut() { p.clear_continuity(); }
        if let Some(rg) = self.rel_graph.as_mut() { rg.clear_continuity(); }
        self.graph.missing(); self.ext_graph.missing(); self.graph_ready = false;
    }
    pub fn missing_stream(&mut self) {
        if let Some(l) = self.latent.as_mut() { l.clear_continuity(); }
        if let Some(s) = self.stream.as_mut() { s.clear_continuity(); }
    }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> { self.reconnect_multimodal(Some(opening), None) }
    fn compose_stream(&self, so: &[u8], z_lat: Option<&[u8]>, self_moved: bool, has_frame: bool) -> (Vec<u8>, usize) {
        let Some(sc) = self.config.stream else { return (Vec::new(), 0); };
        let mut v = Vec::with_capacity(usize::from(sc.total_channels()));
        v.extend_from_slice(so);
        let mut valid_len = so.len();
        if sc.bridge_2d && sc.channels > 0 {
            if has_frame && self.agency.local_gate.authority() >= 0.30 && !self.agency.is_occluded() && let Some((px, py, _)) = self.agency.belief_peak() {
                v.extend_from_slice(&[
                    u8::from(px * 2 >= i32::from(self.config.width)),
                    u8::from(py * 2 >= i32::from(self.config.height)),
                    u8::from(self_moved),
                    u8::from(self.vision.self_adjacent_object()),
                ]);
                valid_len += BRIDGE_2D_BITS;
            } else {
                v.extend_from_slice(&[0u8; BRIDGE_2D_BITS]);
            }
        }
        if sc.latent_input_dim > 0 {
            let m = usize::from(sc.latent_units);
            if let Some(z) = z_lat && valid_len == v.len() {
                v.extend_from_slice(z);
                valid_len += m;
            } else {
                v.extend(std::iter::repeat_n(0u8, m));
            }
        }
        (v, valid_len)
    }
    pub fn reconnect_multimodal(&mut self, opening: Option<SensoryInput<'_>>, stream_opening: Option<&[u8]>) -> Result<(), CoreError> {
        self.reconnect_sensory_stream(opening, None, stream_opening)
    }
    pub fn reconnect_sensory_stream(&mut self, opening: Option<SensoryInput<'_>>, sensory: Option<&[u8]>, stream_opening: Option<&[u8]>) -> Result<(), CoreError> {
        if let Some(op) = opening { self.events.validate(op)?; }
        if let Some(so) = stream_opening { self.validate_stream(so)?; }
        let sc = self.config.stream;
        let eff_sens = sensory.or_else(|| sc.is_some_and(|c| c.latent_from_retina).then(|| opening.map(|f| f.cells)).flatten());
        if let Some(sx) = eff_sens { self.validate_sensory(sx)?; }
        if let Some(op) = opening {
            self.events.reconnect(op)?; self.agency.reconnect(op)?; self.tool.reconnect(op, None)?; self.vision.reconnect(op)?;
            if let Some(p) = self.planner2d.as_mut() { p.clear_continuity(); }
            if let Some(rg) = self.rel_graph.as_mut() { rg.clear_continuity(); }
            self.graph.reconnect(&[0u8; VISUAL_FEAT_DIM])?; self.ext_graph.missing(); self.graph_ready = true; self.context = self.graph.context();
        } else { self.clear_2d_continuity(); }
        let z_lat = if let Some(lat) = self.latent.as_mut() {
            if let Some(sx) = eff_sens { Some(lat.reconnect(sx)?.to_vec()) } else { lat.clear_continuity(); None }
        } else { None };
        let has_any_stream = stream_opening.is_some() || (sc.is_some_and(|c| c.channels == 0) && z_lat.is_some());
        if has_any_stream && let Some(sc) = sc {
            let so = stream_opening.unwrap_or(&[]);
            let need_compose = (sc.bridge_2d && sc.channels > 0) || sc.latent_input_dim > 0;
            let composed = need_compose.then(|| self.compose_stream(so, z_lat.as_deref(), false, opening.is_some()));
            let (se, vl) = match &composed { Some((v, vl)) => (v.as_slice(), *vl), None => (so, so.len()) };
            if let Some(s) = self.stream.as_mut() { s.reconnect_masked(se, vl)?; }
        } else { self.missing_stream(); }
        self.clear_transient(); self.reconnect_count += 1; Ok(())
    }
    pub fn missing(&mut self) { self.clear_2d_continuity(); self.missing_stream(); self.clear_transient(); self.missing_ticks += 1; }
    fn stream_counts(&self) -> (u64, u64) {
        let Some(sc) = self.config.stream else { return (0, 0); };
        let ch = if self.latent.is_some() { sc.total_channels() } else { sc.channels };
        self.stream.as_ref().map_or((0, 0), |s| s.counts(ch, sc.max_lag))
    }
    pub fn step(&mut self, input: StepInput<'_>, learn: bool) -> Result<(u16, StepStats), CoreError> {
        self.step_multimodal(input, None, learn)
    }
    pub fn step_multimodal(&mut self, input: StepInput<'_>, stream_obs: Option<&[u8]>, learn: bool) -> Result<(u16, StepStats), CoreError> {
        self.step_sensory_stream(input, None, stream_obs, learn)
    }
    pub fn step_sensory_stream(&mut self, input: StepInput<'_>, sensory: Option<&[u8]>, stream_obs: Option<&[u8]>, learn: bool) -> Result<(u16, StepStats), CoreError> {
        if let Some(a) = input.prev_action && a >= self.config.num_actions { return Err(CoreError::InvalidAction { action: a, num_actions: self.config.num_actions }); }
        if !input.utility.is_finite() { return Err(CoreError::NonFiniteScalar { field: "utility" }); }
        if !input.effort.is_finite() { return Err(CoreError::NonFiniteScalar { field: "effort" }); }
        if let Some(frame) = input.frame { self.events.validate(frame)?; }
        if let Some(so) = stream_obs { self.validate_stream(so)?; }
        let sc = self.config.stream;
        let eff_sens = sensory.or_else(|| sc.is_some_and(|c| c.latent_from_retina).then(|| input.frame.map(|f| f.cells)).flatten());
        if let Some(sx) = eff_sens { self.validate_sensory(sx)?; }
        self.tick += 1;
        let use_graph = self.config.ablation != Ablation::LocalOnly;
        let was_verify = self.last_was_verify;
        let (prev_sd, prev_sw) = if was_verify && input.frame.is_none() { self.stream_counts() } else { (0, 0) };
        self.last_was_verify = false;
        let has_stream_like = stream_obs.is_some() || (sc.is_some_and(|c| c.channels == 0) && eff_sens.is_some());

        let mut f2d = self.step_2d_pipeline(input, has_stream_like, use_graph, was_verify, learn)?;
        self.step_stream_pipeline(input, eff_sens, stream_obs, f2d.smv, was_verify, (prev_sd, prev_sw), learn, &mut f2d.tv, &mut f2d.atv)?;
        let post_ret = self.update_verify_machine(input.frame.is_some(), use_graph, f2d.sf);
        let (local_action, chosen_action, authority, upper_authority) = self.arbitrate_action(input.frame, has_stream_like, use_graph, f2d.sf, post_ret, learn);
        self.last_proposed_action = Some(chosen_action);
        if authority == AuthoritySource::Verification { self.last_was_verify = true; }

        Ok((chosen_action, StepStats {
            tick: self.tick, transition_valid: f2d.tv, action_transition_valid: f2d.atv,
            onset_spikes: f2d.os, offset_spikes: f2d.fs, active_cells: f2d.ac, edge_shift: f2d.sh,
            edge_visits: f2d.os + f2d.fs + f2d.graph_visits, context: self.context,
            upper_authority, authority, local_action, chosen_action,
            shift: f2d.shift, contact_pre_pred: f2d.contact_pre_pred, high_conf_error: f2d.hce,
            body_auth: self.agency.local_gate.authority(), ego_auth: self.agency.ego_gate.authority(),
            valence_auth: self.rel_graph.as_ref().map_or_else(|| self.monitor.valence.authority(), |rg| rg.valence_gate().authority()),
            ext_auth: self.monitor.ext.authority(),
        }))
    }

    fn step_2d_pipeline(&mut self, input: StepInput<'_>, has_stream: bool, use_graph: bool, was_verify: bool, learn: bool) -> Result<FrameStepOut, CoreError> {
        let Some(frame) = input.frame else {
            if !has_stream { self.missing(); } else {
                if self.graph_ready { self.clear_2d_continuity(); }
                self.cumulative_utility += f64::from(input.utility); self.cumulative_effort += f64::from(input.effort); self.last_exec_action = input.prev_action;
            }
            return Ok(FrameStepOut::default());
        };
        let (prev_ld, prev_lw, prev_ge) = (self.agency.local_gate.distinguishable, self.agency.local_gate.wins, self.graph_events);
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
                if self.since_self_move <= 18 && self.last_move_dir != (0, 0) {
                    self.rel_prev_key_dir = self.last_move_dir;
                } else {
                    self.rel_prev_key_dir = (0, 0);
                    self.rel_last_move_act = None;
                }
                self.last_exec_action = Some(a); self.key_streak = 1; self.key_moves = 0;
            }
            None => { self.last_exec_action = None; self.key_streak = 0; self.key_moves = 0; self.prev_key_dir = (0, 0); self.rel_prev_key_dir = (0, 0); self.rel_last_move_act = None; }
        }
        let eff_clean = self.key_streak >= u16::from(self.config.base_hold.min(3));
        let clean_pa = if eff_clean { input.prev_action } else { None };
        let mut out = FrameStepOut { tv, atv, os, fs, ac, sh, ..FrameStepOut::default() };
        if !use_graph { return Ok(out); }

        let ext_m = (self.tool.gate.wins >= 2).then_some(self.tool.detached_mask());
        let ast = self.agency.step_with_external(Some(frame), input.prev_action, learn, ext_m)?;
        out.shift = ast.global_shift;
        let sp = (ast.local_auth >= 0.50 && !ast.occluded).then_some(ast.peak_pos).flatten();
        let sd = clean_pa.and_then(|a| self.agency.cardinal_dir(a));
        self.tool.step_shifted(Some(frame), out.shift, clean_pa, sp, sd, learn)?;
        let self_hint = if ast.local_auth >= 0.30 && !ast.occluded { ast.peak_pos } else { None };
        let uncertain = self.context == ContextState::Unknown || self.graph.is_paused();
        let mem_dis = self.monitor.memory.losses >= 3 && self.monitor.memory.authority() < 0.10 && self.monitor.memory.expected_err() > 0.40;
        self.vision.set_memory_gate(self.monitor.memory.authority(), mem_dis);
        if input.prev_action.is_none() || input.prev_action != self.last_proposed_action {
            self.vision.set_last_pred_dir(clean_pa.and_then(|a| self.agency.cardinal_dir(a)));
        }
        let vs = self.vision.observe(frame, out.shift, self_hint, ast.local_auth, input.utility, input.effort, learn, uncertain)?;
        if let Some(p) = self.planner2d.as_mut() {
            let tp = self.tool.tool_peak().map(|(x, y, _)| (x, y));
            let pd = clean_pa.and_then(|a| {
                self.tool.query_push_dir(a).ok().filter(|x| x.2 >= 0.30 && (x.0 != 0 || x.1 != 0)).map(|x| (x.0, x.1))
                    .or_else(|| self.agency.cardinal_dir(a))
            });
            p.observe(frame.cells, out.shift, input.prev_action, input.utility, self_hint, tp, self.tool.gate.authority(), pd, &self.vision, learn);
        }
        out.sf = vs.self_found; out.smv = vs.self_moved;
        if self.rel_graph.is_none() && let Some((pre, pconf, err)) = vs.contact_pre {
            out.contact_pre_pred = Some(pre); out.hce = err;
            if learn && input.utility != 0.0 && self.config.use_cortical_memory {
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
            self.stall_ticks = if out.sf && want_move { self.stall_ticks.saturating_add(1) } else { 0 };
        }
        let coast_ambig = self.config.base_hold > 1 && self.key_streak < 8 && self.key_moves == 1 && self.prev_key_dir != (0, 0) && move_dir == self.prev_key_dir;
        let stay_sample = self.config.base_hold > 1 && vs.unobstructed_stay && self.since_self_move >= 22 && self.key_streak >= 22 && self.key_streak.is_multiple_of(22);
        let feed_action = ((vs.clean_self_move && !coast_ambig) || stay_sample) && eff_clean && clean_pa.is_some();
        if self.rel_graph.is_some() {
            if ast.local_auth < 0.15 {
                self.rel_last_self_id = None;
                self.rel_last_self_hint = None;
            }
            let eff_hint = self_hint.or(self.rel_last_self_hint);
            let (sid, ents) = self.vision.extract_rel_entities_with_hint(eff_hint, self.rel_last_self_id);
            if let Some(id) = sid {
                self.rel_last_self_id = Some(id);
                if let Some(pos) = self.vision.track_center_cell(id) {
                    self.rel_last_self_hint = Some(pos);
                }
            } else if let Some(h) = self_hint {
                self.rel_last_self_hint = Some(h);
            }
            let rel_changed = ents != self.rel_prev_ents;
            if rel_changed || input.utility != 0.0 {
                self.rel_idle_ticks = 0;
                // Only cancel the short mechanical hold on utility or own-body move (not on
                // external ball-only pixel shifts that would interrupt inertial acceleration & `key_streak`).
                if input.utility != 0.0 || vs.self_moved { self.rel_plan_hold_left = 0; }
            } else {
                self.rel_idle_ticks = self.rel_idle_ticks.saturating_add(1);
            }
            // For high-frequency inertial actuators (`base_hold > 1`, e.g. ArcadeWorld), mask
            // inertial coasting/braking moves continuing along `prev_key_dir` (`key_streak < 14`)
            // so released `Stay` actions never inherit coast velocity into `w_proprio` or `H_act`,
            // while clean active motion and true stationary `rel_stay` frames learn cleanly.
            // ALWAYS deliver non-zero `input.utility` even when `ents` is transiently empty (e.g.,
            // ball-paddle contact merge or serve reset) so hit/miss credit is never dropped!
            let rel_coast_ambig = self.config.base_hold > 1
                && self.key_streak < 16
                && self.rel_prev_key_dir != (0, 0)
                && move_dir == self.rel_prev_key_dir
                && clean_pa != self.rel_last_move_act;
            let rel_feed_action = ((vs.clean_self_move && !rel_coast_ambig) || stay_sample) && eff_clean && clean_pa.is_some();
            if vs.clean_self_move && !rel_coast_ambig && eff_clean && let Some(ca) = clean_pa {
                self.rel_last_move_act = Some(ca);
            }
            let rel_stay_unob = !vs.self_moved
                && self.vision.rel_action_unobstructed(eff_hint, self.rel_last_self_id, clean_pa.and_then(|a| self.agency.cardinal_dir(a)));
            let rel_stay = self.config.base_hold > 1 && rel_stay_unob && self.since_self_move >= 12 && self.key_streak >= 12 && self.key_streak.is_multiple_of(6) && eff_clean && clean_pa.is_some();
            // On high-frequency inertial actuators (`base_hold > 1`), trigger `RelGraph` strictly on
            // canonical relation transitions (`rel_changed`), genuine `rel_stay`, or `utility != 0.0`,
            // guaranteeing resolution-invariant event cadence across `16x9`, `32x18`, and `64x36`!
            let do_rel = (!ents.is_empty() && (self.config.base_hold <= 1 || rel_changed || rel_stay))
                || input.utility != 0.0;
            if do_rel {
                let eff_pa = if self.config.base_hold <= 1 {
                    // For 1-tick grid actuators, pass `input.prev_action` directly so `RelGraph`
                    // detects `self_stalled` from `proprio == 0`, learns factorized blocking
                    // (`solid_mem` × `w_block`), and protects `rel_gates`/`proprio_gates` internally.
                    input.prev_action
                } else if rel_feed_action || rel_stay {
                    clean_pa
                } else {
                    None
                };
                let proprio = self.vision.self_proprio_bits_with_hint(self_hint, self.rel_last_self_id);
                let r_out = self.rel_graph.as_mut().unwrap().step_with_proprio(
                    Some(&ents),
                    None,
                    proprio.as_ref().map(|p| p.as_slice()),
                    eff_pa,
                    input.utility,
                    input.effort,
                    learn,
                )?;
                out.hce = r_out.high_conf_error;
                if !ents.is_empty() {
                    self.rel_prev_ents = ents;
                }
                self.rel_idle_ticks = 0;
            }
        }
        if !self.graph_ready {
            self.graph.reconnect(&vs.bits)?; self.graph_ready = true;
        } else if feed_action || input.utility != 0.0 {
            let (prev_ctx, prev_paused) = (self.context, self.graph.is_paused());
            let pa = if feed_action { clean_pa } else { None };
            let gout = self.graph.step(Some(&vs.bits), pa, input.utility, input.effort, learn)?;
            out.graph_visits += gout.edge_visits; self.context = gout.context;
            if self.context != prev_ctx || (!prev_paused && gout.paused) { self.vision.clear_blocked(); }
            if let Some(a) = pa {
                self.graph_events += 1;
                self.action_obs[usize::from(a)] = self.action_obs[usize::from(a)].saturating_add(1);
            }
        }
        self.update_external(&vs.ext, learn)?;
        if learn && self.config.use_neural_replay && self.config.use_episodic && tv && os == 0 && fs == 0 && input.utility == 0.0 {
            self.vision.replay_consolidate(1, false);
        }
        if was_verify && input.prev_action.is_some() {
            self.monitor.verify_effort += f64::from(input.effort); self.monitor.verify_utility += f64::from(input.utility);
            self.episode_verify_effort += input.effort.max(0.0);
            let (dd, dw, dg) = (self.agency.local_gate.distinguishable.saturating_sub(prev_ld), self.agency.local_gate.wins.saturating_sub(prev_lw), self.graph_events.saturating_sub(prev_ge));
            if dd > 0 || dg > 0 { self.monitor.verify_distinguishable += 1; self.monitor.verify_self_sampled_wins += dw; } else { self.monitor.verify_equal_ties += 1; }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_stream_pipeline(&mut self, input: StepInput<'_>, sensory: Option<&[u8]>, stream_obs: Option<&[u8]>, self_moved: bool, was_verify: bool, prev_s: (u64, u64), learn: bool, tv: &mut bool, atv: &mut bool) -> Result<(), CoreError> {
        let Some(sc) = self.config.stream else { return Ok(()); };
        let z_lat = if let Some(lat) = self.latent.as_mut() {
            let z = lat.step(sensory, input.prev_action, learn)?.to_vec();
            sensory.map(|_| z)
        } else { None };
        if self.stream.is_none() { return Ok(()); }
        let has_any = stream_obs.is_some() || (sc.channels == 0 && z_lat.is_some());
        let need_compose = (sc.bridge_2d && sc.channels > 0) || sc.latent_input_dim > 0;
        let composed = if has_any && need_compose {
            Some(self.compose_stream(stream_obs.unwrap_or(&[]), z_lat.as_deref(), self_moved, input.frame.is_some()))
        } else { None };
        let (se, vl) = match &composed {
            Some((v, vl)) => (Some(v.as_slice()), *vl),
            None => (stream_obs, stream_obs.map_or(0, <[u8]>::len)),
        };
        let (s_tv, s_atv, au_inc) = self.stream.as_mut().unwrap().step_masked(se, vl, input.prev_action, input.utility, input.effort, sc.max_lag, learn)?;
        if input.frame.is_none() && has_any {
            *tv = s_tv; *atv = s_atv;
            if learn && au_inc { self.action_transitions += 1; }
            if was_verify && s_atv {
                self.monitor.verify_effort += f64::from(input.effort); self.monitor.verify_utility += f64::from(input.utility);
                self.episode_verify_effort += input.effort.max(0.0);
                let (cd, cw) = self.stream_counts();
                if cd > prev_s.0 { self.monitor.verify_distinguishable += 1; self.monitor.verify_self_sampled_wins += cw.saturating_sub(prev_s.1); } else { self.monitor.verify_equal_ties += 1; }
            }
        }
        Ok(())
    }

    fn update_verify_machine(&mut self, has_frame: bool, use_graph: bool, sf: bool) -> bool {
        self.verify_cooldown = self.verify_cooldown.saturating_sub(1);
        let bh = u16::from(self.config.base_hold.max(1));
        let (slot_unc, ag_vol) = (has_frame && use_graph && sf && (self.context == ContextState::Unknown || self.graph.is_paused()), has_frame && use_graph && sf && self.agency.local_gate.volatility() >= 0.45);
        let post_ret = has_frame && use_graph && !sf && self.agency.local_gate.retractions > 0 && self.agency.local_gate.distinguishable > 0;
        let resolved = has_frame && use_graph && sf && self.context != ContextState::Unknown && !self.graph.is_paused() && self.agency.local_gate.volatility() < 0.25 && self.agency.local_gate.authority() >= 0.65;
        match self.config.verify_mode {
            VerifyMode::Disabled => { self.verifying = false; self.verify_used_probe = false; self.verify_steps = 0; self.verify_hold_left = 0; }
            VerifyMode::Always => { if has_frame && use_graph && !self.verifying { self.verifying = true; self.monitor.verify_episodes += 1; } }
            VerifyMode::RandomOnly => {
                if self.verifying && resolved { if self.verify_used_probe { self.monitor.verify_handbacks += 1; } self.verifying = false; self.verify_used_probe = false; self.verify_steps = 0; }
                else if !self.verifying && (slot_unc || post_ret) { self.verifying = true; self.verify_used_probe = false; self.verify_steps = 0; self.monitor.verify_episodes += 1; }
            }
            VerifyMode::Disagreement => {
                let (need, vlim) = (slot_unc || ag_vol || post_ret, bh.saturating_mul(if slot_unc { 24 } else { 12 }));
                if resolved && self.verify_used_probe { self.monitor.verify_handbacks += 1; self.verify_used_probe = false; }
                if self.verifying && resolved {
                    self.verifying = false; self.verify_steps = 0; self.verify_hold_left = 0; self.episode_verify_effort = 0.0; self.verify_cooldown = bh.saturating_mul(4);
                } else if self.verifying && (self.verify_steps >= vlim || self.episode_verify_effort >= 1.5) {
                    self.verifying = false; self.verify_steps = 0; self.verify_hold_left = 0; self.episode_verify_effort = 0.0; self.monitor.verify_aborts += 1; self.verify_cooldown = bh.saturating_mul(48);
                } else if self.verifying && !need && self.verify_hold_left == 0 {
                    self.verifying = false; self.verify_steps = 0; self.episode_verify_effort = 0.0;
                } else if !self.verifying && need && self.verify_cooldown == 0 {
                    self.verifying = true; self.verify_steps = 0; self.verify_hold_left = 0; self.episode_verify_effort = 0.0; self.monitor.verify_episodes += 1;
                }
            }
        }
        post_ret
    }

    fn arbitrate_action(&mut self, frame: Option<SensoryInput<'_>>, has_stream_obs: bool, use_graph: bool, sf: bool, post_ret: bool, learn: bool) -> (u16, u16, AuthoritySource, f32) {
        let warm_need = if self.config.base_hold <= 1 { 6 } else { 3 };
        let warm_cap = self.config.num_actions.saturating_mul(u16::from(self.config.base_hold)).saturating_mul(10);
        let needs_warmup = frame.is_some() && use_graph && sf && self.action_obs.iter().any(|&c| c < warm_need) && self.warmup_ticks < warm_cap;
        let local_action = if needs_warmup { self.warmup_ticks = self.warmup_ticks.saturating_add(1); self.next_round_robin_action() } else { self.next_exploration_action() };
        let offscreen_pk = self.agency.belief_peak().filter(|&(px, py, _)| {
            self.agency.local_gate.authority() >= 0.30 && self.agency.is_occluded()
                && (px < 0 || py < 0 || px >= i32::from(self.config.width) || py >= i32::from(self.config.height))
        });
        let sc = self.config.stream;
        let (chosen, auth, uauth) = if frame.is_none() {
            self.vision.set_last_pred_dir(None);
            if has_stream_obs && let (Some(st), Some(sc)) = (self.stream.as_ref(), sc) {
                let use_pl = sc.use_planner || sc.use_subgoal;
                let s_need = st.needs_verify(sc.channels, sc.max_lag, use_pl);
                let bok = self.episode_verify_effort < 1.5;
                if self.config.verify_mode == VerifyMode::Always || (s_need && bok && self.config.verify_mode == VerifyMode::Disagreement) {
                    let scores: Vec<f32> = (0..self.config.num_actions).map(|a| self.query_stream_disagreement(a).unwrap_or(0.0)).collect();
                    (self.issue_verify_probe_from(&scores), AuthoritySource::Verification, 0.0)
                } else if s_need && self.config.verify_mode == VerifyMode::RandomOnly {
                    self.monitor.verify_ticks += 1; self.verify_used_probe = true;
                    (local_action, AuthoritySource::Verification, 0.0)
                } else if use_pl || (learn && sc.use_curiosity) {
                    let roll = (self.next_u32() & 0xffff) as f32 / 65536.0;
                    if roll >= 0.08 && sc.use_subgoal && let Some(sp) = self.query_subgoal_plan() { (sp.first_action, AuthoritySource::UpperProposal, sp.goal_auth) }
                    else if learn && sc.use_curiosity && ((roll < 0.08 && (self.next_u32() & 0xff) < 192) || (roll >= 0.20 && self.query_subgoal_plan().is_none())) && let Some(cp) = self.query_curiosity_plan() { (cp.first_action, AuthoritySource::Exploration, self.stream_max_auth()) }
                    else if roll >= 0.08 && sc.use_planner && let Some((pa, _, ga)) = self.query_plan_stream(sc.plan_depth).ok().flatten() { (pa, AuthoritySource::UpperProposal, ga) }
                    else { (local_action, AuthoritySource::Exploration, self.stream_max_auth()) }
                } else { (local_action, AuthoritySource::Exploration, self.stream_max_auth()) }
            } else { (local_action, AuthoritySource::UnknownFallback, 0.0) }
        } else if let Some(sc) = sc && (sc.use_subgoal || (learn && sc.use_curiosity)) && has_stream_obs && !needs_warmup && !(self.verifying && (self.context == ContextState::Unknown || self.graph.is_paused())) && let Some((a, src, ua)) = {
            let roll = (self.next_u32() & 0xffff) as f32 / 65536.0;
            if roll >= 0.08 && sc.use_subgoal && let Some(sp) = self.query_subgoal_plan() { Some((sp.first_action, AuthoritySource::UpperProposal, sp.goal_auth)) }
            else if learn && sc.use_curiosity && ((roll < 0.08 && (self.next_u32() & 0xff) < 192) || (roll >= 0.20 && self.query_subgoal_plan().is_none())) && let Some(cp) = self.query_curiosity_plan() { Some((cp.first_action, AuthoritySource::Exploration, self.stream_max_auth())) }
            else { None }
        } {
            self.vision.set_last_pred_dir(None);
            (a, src, ua)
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
        } else if self.config.use_rel_graph && use_graph {
            // Strictly opt-in pure core `RelGraph` unified action arbitration: completely bypasses
            // `Planner2D`, `VisualFrontend::pick_focus`, `score_motion`, `wavefront_dir`, and `ext_rollout`,
            // with zero separate `VerifyMotor` hijack or duplicate stall-escape state machine.
            let has_rel_self = sf || self.rel_last_self_id.is_some();
            let act_out = if !has_rel_self {
                self.rel_plan_hold_left = 0;
                (local_action, AuthoritySource::Exploration, 0.0)
            } else if self.config.base_hold > 1 && self.rel_plan_hold_left > 0 {
                self.rel_plan_hold_left -= 1;
                let rg_auth = self.rel_graph.as_ref().map_or(0.0, RelGraph::rel_max_auth);
                (self.rel_plan_held_act, AuthoritySource::UpperProposal, rg_auth)
            } else {
                let (_, ents) = self.vision.extract_rel_entities_with_hint(self.rel_last_self_hint, self.rel_last_self_id);
                let rg_auth = self.rel_graph.as_ref().map_or(0.0, RelGraph::rel_max_auth);
                let slot_upd = self.rel_graph.as_ref().map_or(0, RelGraph::active_slot_updates);
                let sign_upd = self.rel_graph.as_ref().map_or(0, RelGraph::active_slot_sign_updates);
                let has_sg = self.rel_graph.as_ref().is_some_and(RelGraph::has_signed_mode);
                let tot_ev = self.rel_graph.as_ref().map_or(0, RelGraph::total_events);
                let epi_on = self.rel_graph.as_ref().is_some_and(RelGraph::is_verifying_motor);
                if let Some(plan) = self.rel_graph.as_ref().and_then(|rg| rg.query_plan(&ents).ok().flatten()) {
                    let warm_sign = has_sg && (sign_upd < 55 || tot_ev < 8);
                    let eps_pct: u32 = if epi_on && plan.authority < 0.35 {
                        // Unified `query_plan` already injects zero-jitter epistemic info-gain; keep pure eps low.
                        4
                    } else if plan.authority < 0.50 || slot_upd < 50 || tot_ev < 4 || warm_sign {
                        if self.config.base_hold > 1 { 18 } else { 14 }
                    } else if self.config.base_hold > 1 {
                        1
                    } else {
                        4
                    };
                    if (self.next_u32() % 100) < eps_pct {
                        if self.config.base_hold > 1 {
                            self.rel_plan_held_act = local_action;
                            self.rel_plan_hold_left = self.config.base_hold.saturating_sub(1);
                        }
                        (local_action, AuthoritySource::Exploration, plan.authority)
                    } else {
                        if self.config.base_hold > 1 {
                            self.rel_plan_held_act = plan.best_action;
                            self.rel_plan_hold_left = (self.config.base_hold / 2).max(3).saturating_sub(1);
                        }
                        let src = if epi_on && plan.authority < 0.35 { AuthoritySource::Verification } else { AuthoritySource::UpperProposal };
                        (plan.best_action, src, plan.authority)
                    }
                } else {
                    (local_action, AuthoritySource::Exploration, rg_auth)
                }
            };
            self.vision.set_last_pred_dir(self.agency.cardinal_dir(act_out.0));
            act_out
        } else if !use_graph || !sf || needs_warmup {
            self.vision.set_last_pred_dir(None);
            if use_graph && !sf && post_ret && self.verifying {
                if matches!(self.config.verify_mode, VerifyMode::Disagreement | VerifyMode::Always) { (self.issue_verify_probe(), AuthoritySource::Verification, 0.0) }
                else { self.monitor.verify_ticks += 1; self.verify_used_probe = true; (local_action, AuthoritySource::Verification, 0.0) }
            } else { if use_graph && sf && needs_warmup { self.monitor.verify_ticks += 1; } (local_action, AuthoritySource::Exploration, 0.0) }
        } else if self.config.use_2d_planner && !(self.verifying && (self.context == ContextState::Unknown || self.graph.is_paused())) && (self.next_u32() & 0xff) >= 8 && let (Some(fr), Some(pl)) = (frame, self.planner2d.as_ref()) && let Some((pa, pd)) = pl.plan_action(fr.cells, &self.agency, &self.tool, &self.vision, true, true, self.config.num_actions) {
            self.vision.set_last_pred_dir(Some(pd));
            if let Some(pm) = self.planner2d.as_mut() { pm.set_last_try_dir(Some(pd)); }
            (pa, AuthoritySource::UpperProposal, self.agency.local_gate.authority())
        } else {
            let r = self.select_graph_action(local_action);
            if let Some(pm) = self.planner2d.as_mut() { pm.set_last_try_dir(self.agency.cardinal_dir(r.0)); }
            r
        };
        (local_action, chosen, auth, uauth)
    }

    fn update_external(&mut self, ext: &Option<ExtObs>, learn: bool) -> Result<(), CoreError> {
        self.vision.set_ext_override(None);
        if self.config.use_rel_graph { return Ok(()); }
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
            let out = self.ext_graph.step_passive(Some(&obs), 0.0, 0.0, learn)?;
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
        let auth = self.monitor.ext.authority();
        if self.ext_ready && auth > 0.05 && (eo.vx_ema.abs() + eo.vy_ema.abs()) > 0.02 {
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
            if let Some((adx, ady)) = self.agency.cardinal_dir(a) && (dx * adx as f32 + dy * ady as f32) < -0.25 { ag_contradict += 1; }
            max_mag = max_mag.max(dx.abs() + dy.abs());
            motions.push((dx, dy));
        }
        if ag_contradict >= 2 && self.agency.local_gate.authority() >= 0.65 && self.agency.vis_conf() >= 0.45 {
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
        let auth = self.agency.local_gate.authority().max(max_mag.min(1.0) * 0.5);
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
            else if self.config.base_hold > 1 { 8 } else { 0 };
        if self.explore_left == 0 && eps_num > 0 && self.next_u32() % 1000 < eps_num {
            self.held_action = if stalled && na > 1 && let Some(prev) = self.last_exec_action { (prev + 1 + (self.next_u32() % u32::from(na - 1)) as u16) % na } else { (self.next_u32() % u32::from(na)) as u16 };
            if stalled && self.config.base_hold > 1 { self.explore_left = self.config.base_hold.saturating_mul(2); self.explore_random_each = false; }
            else if stalled { self.explore_left = 1; self.explore_random_each = true; }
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
        Ok(QueryOut {
            candidate,
            predicted_spikes: q.step1_probs.iter().filter(|&&p| p >= 0.5).count() as u32,
            predicted_utility: q.predicted_utility,
            confidence: (dx.abs() + dy.abs()).min(1.0),
            controllability: self.vision.self_ctrl(),
            context: self.context,
        })
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let mut a: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        a.config.validate()?;
        if a.events.width() != a.config.width || a.events.height() != a.config.height {
            return Err(CoreError::DimensionMismatch { expected: (a.config.width, a.config.height), got: (a.events.width(), a.events.height()) });
        }
        if a.action_obs.len() != usize::from(a.config.num_actions) {
            return Err(CoreError::LengthMismatch { expected: usize::from(a.config.num_actions), got: a.action_obs.len() });
        }
        a.vision.migrate_and_validate(a.config.width, a.config.height)?;
        a.graph.validate_state()?;
        a.ext_graph.validate_state()?;
        let sc = a.config.stream;
        if let Some(l) = a.latent.as_ref() {
            l.validate_state()?;
            let Some(sc) = sc else { return Err(CoreError::Serialization("unexpected LatentAssemblyZone".into())); };
            if l.config().in_dim != sc.latent_input_dim || l.config().num_latents != sc.latent_units || l.config().num_actions != a.config.num_actions {
                return Err(CoreError::Serialization("LatentAssemblyZone config mismatch".into()));
            }
        } else if sc.is_some_and(|c| c.latent_input_dim > 0) {
            return Err(CoreError::Serialization("missing LatentAssemblyZone for configured latent_input_dim".into()));
        }
        let s_tot = a.config.stream_total_channels();
        if let Some(s) = a.stream.as_mut() { s.migrate_and_validate(s_tot, a.config.num_actions)?; }
        else if s_tot > 0 { return Err(CoreError::Serialization("missing StreamStack for configured stream_channels".into())); }
        if let Some(rg) = a.rel_graph.as_ref() {
            if !a.config.use_rel_graph { return Err(CoreError::Serialization("unexpected RelGraph".into())); }
            rg.validate_state()?;
        } else if a.config.use_rel_graph {
            return Err(CoreError::Serialization("missing RelGraph for use_rel_graph=true".into()));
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

    #[test] fn query_disagreement_is_read_only_and_rejects_invalid() {
        let mut ag = EmbodiedAgent::new(PlayerConfig::new(8, 6, 4, 99)).unwrap();
        let f = dot_frame(8, 6, 4, 3);
        ag.reconnect(SensoryInput::new(8, 6, &f)).unwrap();
        let snap = ag.save_bytes().unwrap();
        for a in 0..4 { assert!(ag.query_disagreement(a).unwrap() >= 0.0); }
        assert!(ag.query_disagreement(4).is_err() && ag.save_bytes().unwrap() == snap);
        assert!(matches!(ag.reconnect(SensoryInput::new(8, 6, &[2u8; 48])), Err(CoreError::NonBinaryCell { index: 0, value: 2 })));
        assert!(matches!(ag.step(StepInput { frame: Some(SensoryInput::new(8, 6, &[0u8; 5])), prev_action: None, utility: 0.0, effort: 0.0 }, true), Err(CoreError::LengthMismatch { expected: 48, got: 5 })));
        assert!(matches!(ag.step(StepInput { frame: Some(SensoryInput::new(8, 6, &f)), prev_action: Some(4), utility: 0.0, effort: 0.0 }, true), Err(CoreError::InvalidAction { action: 4, num_actions: 4 })));
        assert!(matches!(ag.step(StepInput { frame: Some(SensoryInput::new(8, 6, &f)), prev_action: None, utility: f32::NAN, effort: 0.0 }, true), Err(CoreError::NonFiniteScalar { field: "utility" })));
        assert_eq!(ag.save_bytes().unwrap(), snap);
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
        let mut a = EmbodiedAgent::new(PlayerConfig::new(8, 6, 4, 2340).with_hold(4)).unwrap();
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
        let mut b = EmbodiedAgent::load_bytes(&saved).unwrap();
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
        let mut a1 = EmbodiedAgent::new(PlayerConfig::new(6, 5, 3, 42)).unwrap();
        let mut a2 = a1.clone();
        for t in 0..32usize {
            let f = dot_frame(6, 5, t % 6, (t / 2) % 5);
            let (_, s1) = a1.step(StepInput { frame: Some(SensoryInput::new(6, 5, &f)), prev_action: None, utility: if t % 5 == 0 { 1.0 } else { 0.0 }, effort: 0.0 }, true).unwrap();
            let (_, s2) = a2.step(StepInput { frame: Some(SensoryInput::new(6, 5, &f)), prev_action: None, utility: if t % 7 == 0 { -0.65 } else { 0.0 }, effort: 0.25 }, true).unwrap();
            assert!(!s1.action_transition_valid && s1.onset_spikes == s2.onset_spikes && s1.edge_shift == s2.edge_shift);
        }
        assert_eq!((a1.action_transitions(), a1.event_layer()), (0, a2.event_layer()));
    }

    #[test] fn event_driven_exact_parity_and_replay_invariants_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut c0 = PlayerConfig::new(10, 6, 4, 7440).with_mode(mode);
            c0.use_event_driven = false; c0.use_neural_replay = false;
            let mut c1 = c0; c1.use_event_driven = true;
            let (mut a0, mut a1, mut b, mut pa) = (EmbodiedAgent::new(c0).unwrap(), EmbodiedAgent::new(c1).unwrap(), vec![0u8; 60], None);
            for t in 0..80usize {
                b.fill(0); b[2 * 10 + 7] = 1; b[3 * 10 + 7] = 1; b[(1 + (t / 6) % 4) * 10 + (1 + t % 5)] = 1;
                let fr = SensoryInput::new(10, 6, &b); if t == 0 { a0.reconnect(fr).unwrap(); a1.reconnect(fr).unwrap(); }
                let (act0, _) = a0.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
                let (act1, _) = a1.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
                assert_eq!(act0, act1); pa = Some(act0);
            }
            let mut ar = EmbodiedAgent::new(PlayerConfig::new(10, 6, 4, 7440).with_mode(mode)).unwrap();
            ar.reconnect(SensoryInput::new(10, 6, &b)).unwrap();
            for _ in 0..12 { let _ = ar.step(StepInput { frame: Some(SensoryInput::new(10, 6, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, false).unwrap(); }
            assert_eq!((ar.episodic().replay_pulses, ar.episodic().replay_accepted, ar.agency().action_updates, ar.graph_events()), (0, 0, 0, 0));
        }
    }

    #[test] fn multimodal_stream_and_latent_retina_invariants_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut sc = StreamAttachConfig::new(4, 4);
            sc.use_cross = true; sc.use_recruit = true; sc.use_planner = true; sc.bridge_2d = true;
            let c = PlayerConfig::new(8, 6, 4, 8801).with_mode(mode).with_stream(sc);
            let mut a = EmbodiedAgent::new(c).unwrap();
            assert!(a.stream().is_some() && a.stream_conj().is_some() && a.stream_cross().is_some() && a.stream_recruit().is_some() && a.stream_goal().is_some() && a.planner2d().is_some());
            assert_eq!(a.stream_bridge_offset(), Some(4));
            let f = dot_frame(8, 6, 3, 2);
            a.reconnect_multimodal(Some(SensoryInput::new(8, 6, &f)), Some(&[0, 1, 0, 0])).unwrap();
            for t in 0..24usize {
                let ft = dot_frame(8, 6, (t + 2) % 8, 2);
                let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(8, 6, &ft)), prev_action: Some((t % 4) as u16), utility: 0.0, effort: 0.0 }, Some(&[(t & 1) as u8, 0, 1, 0]), true).unwrap();
            }
            let snap = a.save_bytes().unwrap();
            let mut b = EmbodiedAgent::load_bytes(&snap).unwrap();
            for t in 24..40usize {
                let ft = dot_frame(8, 6, (t + 3) % 8, 3);
                let inp = StepInput { frame: Some(SensoryInput::new(8, 6, &ft)), prev_action: Some((t % 4) as u16), utility: 0.0, effort: 0.0 };
                let so = [u8::from(t % 3 == 0), 1, 0, 0];
                assert_eq!(a.step_multimodal(inp, Some(&so), true).unwrap(), b.step_multimodal(inp, Some(&so), true).unwrap());
            }
            assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());

            // Camera missing + bridge_2d censors bridge bits cleanly.
            let mut ab = EmbodiedAgent::new(c).unwrap();
            ab.reconnect_multimodal(Some(SensoryInput::new(8, 6, &f)), Some(&[0, 0, 0, 0])).unwrap();
            for t in 0..40usize {
                let act = (t % 4) as u16;
                let _ = ab.step_multimodal(StepInput { frame: None, prev_action: Some(act), utility: 0.0, effort: 0.0 }, Some(&[u8::from(act == 0), 0, 0, 0]), true).unwrap();
            }
            assert!(ab.stream().unwrap().gate(0, 1).unwrap().wins > 0);
            for bch in 4..8 {
                let g = ab.stream().unwrap().gate(bch, 1).unwrap();
                assert_eq!((g.distinguishable, g.wins, g.losses, g.unknown_judgments, g.brier_ema().to_bits()), (0, 0, 0, 0, 0.25f32.to_bits()));
            }

            // Latent retina attachment + read-only subgoal/curiosity queries + checkpoint parity.
            let mut sl = StreamAttachConfig::new(2, 1);
            sl.use_conj = false; sl.use_cross = true; sl.use_subgoal = true; sl.use_curiosity = true;
            sl.latent_input_dim = 64; sl.latent_units = 8; sl.latent_from_retina = true;
            let mut cl = PlayerConfig::new(8, 8, 4, 9850).with_mode(mode).with_stream(sl);
            cl.ablation = Ablation::LocalOnly; cl.verify_mode = VerifyMode::Disabled;
            let mut al = EmbodiedAgent::new(cl).unwrap();
            assert!(al.latent().is_some() && al.stream_latent_offset() == Some(2));
            let f0 = dot_frame(8, 8, 2, 2);
            al.reconnect_multimodal(Some(SensoryInput::new(8, 8, &f0)), Some(&[0, 0])).unwrap();
            for t in 0..24usize {
                let ft = dot_frame(8, 8, 1 + (t % 4), 1 + ((t / 4) % 4));
                let _ = al.step_multimodal(StepInput { frame: Some(SensoryInput::new(8, 8, &ft)), prev_action: (t > 0).then_some((t % 4) as u16), utility: 0.0, effort: 0.01 }, Some(&[(t & 1) as u8, 0]), true).unwrap();
            }
            let snap_l = al.save_bytes().unwrap();
            let _ = al.query_subgoal_plan();
            let _ = al.query_curiosity_plan();
            assert_eq!(al.save_bytes().unwrap(), snap_l);
            let mut bl = EmbodiedAgent::load_bytes(&snap_l).unwrap();
            for t in 24..40usize {
                let ft = dot_frame(8, 8, 1 + (t % 4), 1 + ((t / 4) % 4));
                let inp = StepInput { frame: Some(SensoryInput::new(8, 8, &ft)), prev_action: Some((t % 4) as u16), utility: 0.0, effort: 0.01 };
                assert_eq!(al.step_multimodal(inp, Some(&[0, 0]), true).unwrap(), bl.step_multimodal(inp, Some(&[0, 0]), true).unwrap());
            }
            assert_eq!(al.save_bytes().unwrap(), bl.save_bytes().unwrap());
        }
    }

    #[test] fn embodied_rel_graph_ed_parity_ro_and_checkpoint_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut c0 = PlayerConfig::new(12, 8, 4, 9910).with_mode(mode).with_rel_graph(true);
            c0.use_event_driven = false;
            let c1 = PlayerConfig::new(12, 8, 4, 9910).with_mode(mode).with_rel_graph(true);
            let (mut a0, mut a1) = (EmbodiedAgent::new(c0).unwrap(), EmbodiedAgent::new(c1).unwrap());
            assert!(a1.rel_graph().is_some() && a1.planner2d().is_none());
            let (mut ax, mut ay, mut fx, mut fy) = (3i32, 4i32, 8i32, 4i32);
            let mk = |ax: i32, ay: i32, fx: i32, fy: i32| -> Vec<u8> {
                let mut b = vec![0u8; 12 * 8];
                b[(ay * 12 + ax) as usize] = 1;
                b[(fy * 12 + fx) as usize] = 1;
                b[(fy * 12 + (fx + 1).min(11)) as usize] = 1;
                b
            };
            let f0 = mk(ax, ay, fx, fy);
            a0.reconnect(SensoryInput::new(12, 8, &f0)).unwrap();
            a1.reconnect(SensoryInput::new(12, 8, &f0)).unwrap();
            let (mut pa, mut u) = (None, 0.0f32);
            for t in 0..80usize {
                let f = mk(ax, ay, fx, fy);
                let inp = StepInput { frame: Some(SensoryInput::new(12, 8, &f)), prev_action: pa, utility: u, effort: 0.0 };
                let r0 = a0.step(inp, true).unwrap();
                let r1 = a1.step(inp, true).unwrap();
                assert_eq!(r0, r1, "Embodied RelGraph ED parity mismatch at t={t} in {mode:?}");
                let (dx, dy) = match r1.0 { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
                ax = (ax + dx).clamp(0, 11); ay = (ay + dy).clamp(0, 7);
                if (ax == fx || ax == (fx + 1).min(11)) && ay == fy { u = 1.0; fx = if ax < 6 { 9 } else { 1 }; fy = ((t as i32 * 3) % 6) + 1; } else { u = 0.0; }
                pa = Some(r1.0);
            }
            let snap = a1.save_bytes().unwrap();
            let _ = a1.query_rel_plan().unwrap();
            let _ = a1.query_rel_curiosity().unwrap();
            assert_eq!(a1.save_bytes().unwrap(), snap, "query_rel_plan/curiosity mutated agent");
            let mut ack = EmbodiedAgent::load_bytes(&snap).unwrap();
            for _ in 0..25 {
                let f = mk(ax, ay, fx, fy);
                let inp = StepInput { frame: Some(SensoryInput::new(12, 8, &f)), prev_action: pa, utility: u, effort: 0.0 };
                let r1 = a1.step(inp, true).unwrap();
                let rck = ack.step(inp, true).unwrap();
                assert_eq!(r1, rck);
                let (dx, dy) = match r1.0 { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
                ax = (ax + dx).clamp(0, 11); ay = (ay + dy).clamp(0, 7); u = 0.0; pa = Some(r1.0);
            }
            assert_eq!(a1.save_bytes().unwrap(), ack.save_bytes().unwrap());
        }
    }

    #[test] fn no_shatter_blobs_keeps_moving_bar_intact_and_separates_contact() {
        let mut vf = VisualFrontend::new(16, 9, 9910, Mode::SpikingBinary, false, false, false, false, false, false, false, false, false, false)
            .unwrap()
            .with_no_shatter_blobs(true);
        let mk = |px: usize, pw: usize, bx: usize, by: usize| -> Vec<u8> {
            let mut b = vec![0u8; 16 * 9];
            for x in px..(px + pw) { b[8 * 16 + x] = 1; }
            b[by * 16 + bx] = 1;
            b
        };
        let f0 = mk(4, 4, 2, 2);
        vf.reconnect(SensoryInput::new(16, 9, &f0)).unwrap();
        assert_eq!(vf.tracks().len(), 2);
        // Moving and width-jittering multi-pixel bar must never shatter into splinter blobs.
        for &(px, pw, by) in &[(4, 4, 2), (5, 3, 3), (5, 4, 4), (6, 4, 5), (7, 3, 6), (8, 4, 7)] {
            let f = mk(px, pw, 2, by);
            vf.observe(SensoryInput::new(16, 9, &f), (0, 0), Some((px as i32 + 1, 8)), 0.9, 0.0, 0.0, true, false).unwrap();
            assert_eq!(vf.tracks().len(), 2, "bar shattered at px={px}, pw={pw}: {:?}", vf.tracks().iter().map(|t| t.area).collect::<Vec<_>>());
        }
        // Contact between two distinct tracks splits into 2 (never 3 splinters).
        let f_touch = mk(8, 4, 8, 7);
        vf.observe(SensoryInput::new(16, 9, &f_touch), (0, 0), Some((9, 8)), 0.9, 0.0, 0.0, true, false).unwrap();
        assert!(vf.tracks().len() <= 2, "contact spawned splinter: {}", vf.tracks().len());
    }
}
