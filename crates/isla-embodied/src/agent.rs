//! Unified pure-`RelGraph` closed-loop 2D embodied player ([`EmbodiedAgent`]) and [`PlayerConfig`].
//!
//! Composes strictly three layers with zero legacy dual-track duplication:
//! 1. [`ReafferenceField`]: zero-object-tracker 2D body/ego agency & global shift cancellation;
//! 2. [`VisualFrontend`]: topological anti-shatter 4-CC extraction & resolution-invariant foveal
//!    log-scale entity-relation coding;
//! 3. [`RelGraph`]: domain-agnostic factorized Entity-Relation Spiking World Model.

use crate::agency::{AgencyConfig, AgencyMode, ReafferenceField};
use crate::frontend::{PROPRIO_DIM, REL_OBS_DIM, VisualFrontend};
use crate::{SensoryInput, StepInput};
use isla_core::memory::PATCH_DIM;
use isla_core::relation::{EntityObs, PairRelObs, RelConfig, RelCuriosityPlan, RelGraph, RelPlan};
use isla_core::{AuthoritySource, CoreError, Mode, SymbolCall, SymbolConfig, SymbolReadout};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentTelemetry {
    pub mode: Mode,
    pub body_auth: f32,
    pub ego_auth: f32,
    pub self_id: Option<u32>,
    pub rel_auth: f32,
    pub world_auth: f32,
    pub active_slot: usize,
    pub num_slots: usize,
    pub slot_switches: u64,
    pub epistemic_drive: f32,
    pub tool_auth: f32,
    pub tool_spontaneous_wins: u64,
    pub tool_probe_wins: u64,
    pub tool_probe_steps: u64,
    pub tool_probe_handbacks: u64,
    pub tool_probe_aborts: u64,
    pub subgoal_retractions: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepStats {
    pub tick: u64,
    pub transition_valid: bool,
    pub action_transition_valid: bool,
    pub authority: AuthoritySource,
    pub upper_authority: f32,
    pub local_action: u16,
    pub chosen_action: u16,
    pub shift: (i8, i8),
    pub high_conf_error: bool,
    pub body_auth: f32,
    pub ego_auth: f32,
    pub valence_auth: f32,
    pub rel_auth: f32,
    pub world_auth: f32,
    #[serde(default)]
    pub context_auth: f32,
}

fn default_true() -> bool {
    true
}

/// Clean single-track configuration for [`EmbodiedAgent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerConfig {
    pub width: u16,
    pub height: u16,
    pub num_actions: u16,
    pub seed: u64,
    pub base_hold: u8,
    pub graph_mode: Mode,
    pub use_event_driven: bool,
    pub use_subgoal: bool,
    pub use_indirect_tool: bool,
    #[serde(default = "default_true")]
    pub use_push_prior: bool,
    #[serde(default = "default_true", alias = "use_orbit_bfs")]
    pub use_tool_rollout: bool,
    #[serde(default = "default_true")]
    pub use_active_verify: bool,
    #[serde(default)]
    pub context_dim: u16,
    #[serde(default)]
    pub symbol: SymbolConfig,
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
            use_event_driven: true,
            use_subgoal: true,
            use_indirect_tool: true,
            use_push_prior: true,
            use_tool_rollout: true,
            use_active_verify: true,
            context_dim: 0,
            symbol: SymbolConfig::disabled(),
        }
    }
    #[inline]
    pub fn with_hold(mut self, base_hold: u8) -> Self {
        self.base_hold = base_hold;
        self
    }
    #[inline]
    pub fn with_mode(mut self, mode: Mode) -> Self {
        self.graph_mode = mode;
        self
    }
    #[inline]
    pub fn with_event_driven(mut self, enabled: bool) -> Self {
        self.use_event_driven = enabled;
        self
    }
    #[inline]
    pub fn with_subgoal(mut self, enabled: bool) -> Self {
        self.use_subgoal = enabled;
        self
    }
    #[inline]
    pub fn with_indirect_tool(mut self, enabled: bool) -> Self {
        self.use_indirect_tool = enabled;
        self
    }
    #[inline]
    pub fn with_push_prior(mut self, enabled: bool) -> Self {
        self.use_push_prior = enabled;
        self
    }
    #[inline]
    pub fn with_tool_rollout(mut self, enabled: bool) -> Self {
        self.use_tool_rollout = enabled;
        self
    }
    #[inline]
    pub fn with_active_verify(mut self, enabled: bool) -> Self {
        self.use_active_verify = enabled;
        self
    }
    #[inline]
    pub fn with_context(mut self, context_dim: u16) -> Self {
        self.context_dim = context_dim;
        self
    }
    #[inline]
    pub fn with_symbol(mut self, symbol: SymbolConfig) -> Self {
        self.symbol = symbol;
        self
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
        if self.context_dim > 64 {
            return Err(CoreError::InvalidDimensions {
                width: self.context_dim,
                height: 64,
            });
        }
        self.symbol.validate(self.num_actions)?;
        Ok(())
    }
}

/// Pure-CPU sparse event-driven closed-loop 2D embodied player powered exclusively by [`RelGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbodiedAgent {
    config: PlayerConfig,
    tick: u64,
    rng: u64,
    agency: ReafferenceField,
    vision: VisualFrontend,
    rel_graph: RelGraph,
    rel_prev_ents: Vec<EntityObs>,
    rel_plan_hold_left: u8,
    rel_plan_held_act: u16,
    rel_last_self_id: Option<u32>,
    rel_last_self_hint: Option<(i32, i32)>,
    rel_prev_key_dir: (i8, i8),
    rel_last_move_act: Option<u16>,
    last_slot_switches: u64,
    held_action: u16,
    hold_left: u8,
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

impl EmbodiedAgent {
    pub fn new(config: PlayerConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let mut acfg = AgencyConfig::new(
            config.width,
            config.height,
            config.num_actions,
            config.seed,
            config.graph_mode,
        );
        acfg.base_hold = config.base_hold;
        acfg.use_motion_comp = true;
        acfg.use_body_slots = true;
        acfg.use_event_driven = config.use_event_driven;
        let agency = ReafferenceField::new(acfg)?;
        let vision = VisualFrontend::new(config.width, config.height, config.use_event_driven)?
            .with_push_prior(config.use_push_prior);
        let rcfg = RelConfig::new(
            PATCH_DIM as u16,
            REL_OBS_DIM as u16,
            config.num_actions,
            config.seed ^ 0x5247_0001,
            config.graph_mode,
        )
        .with_proprio(PROPRIO_DIM as u16)
        .with_context(config.context_dim)
        .with_symbol(config.symbol)
        .with_event_driven(config.use_event_driven)
        .with_subgoal(config.use_subgoal)
        .with_indirect_tool(config.use_indirect_tool)
        .with_tool_rollout(config.use_tool_rollout)
        .with_active_verify(config.use_active_verify);
        let rel_graph = RelGraph::new(rcfg)?;
        Ok(Self {
            config,
            tick: 0,
            rng: config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            agency,
            vision,
            rel_graph,
            rel_prev_ents: Vec::new(),
            rel_plan_hold_left: 0,
            rel_plan_held_act: 0,
            rel_last_self_id: None,
            rel_last_self_hint: None,
            rel_prev_key_dir: (0, 0),
            rel_last_move_act: None,
            last_slot_switches: 0,
            held_action: 0,
            hold_left: 0,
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

    #[inline]
    pub fn config(&self) -> PlayerConfig {
        self.config
    }
    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }
    #[inline]
    pub fn action_transitions(&self) -> u64 {
        self.action_transitions
    }
    #[inline]
    pub fn missing_ticks(&self) -> u64 {
        self.missing_ticks
    }
    #[inline]
    pub fn reconnect_count(&self) -> u64 {
        self.reconnect_count
    }
    #[inline]
    pub fn agency_mode(&self) -> AgencyMode {
        self.agency.mode()
    }
    #[inline]
    pub fn cumulative_utility(&self) -> f64 {
        self.cumulative_utility
    }
    #[inline]
    pub fn cumulative_effort(&self) -> f64 {
        self.cumulative_effort
    }
    #[inline]
    pub fn net_utility(&self) -> f64 {
        self.cumulative_utility - self.cumulative_effort
    }
    #[inline]
    pub fn self_found(&self) -> bool {
        self.agency.local_auth() >= 0.30 && self.agency.belief_peak().is_some()
    }

    /// Strictly read-only diagnostic snapshot of frontend and core graph state.
    pub fn telemetry(&self) -> AgentTelemetry {
        AgentTelemetry {
            mode: self.config.graph_mode,
            body_auth: self.agency.local_auth(),
            ego_auth: self.agency.ego_auth(),
            self_id: self.vision.self_id(),
            rel_auth: self.rel_graph.rel_max_auth(),
            world_auth: self.rel_graph.world_max_auth(),
            active_slot: self.rel_graph.active_slot(),
            num_slots: self.rel_graph.num_slots(),
            slot_switches: self.rel_graph.slot_switches(),
            epistemic_drive: self.rel_graph.epistemic_drive(),
            tool_auth: self.rel_graph.tool_auth(),
            tool_spontaneous_wins: self.rel_graph.tool_spontaneous_wins(),
            tool_probe_wins: self.rel_graph.tool_probe_wins(),
            tool_probe_steps: self.rel_graph.tool_probe_steps(),
            tool_probe_handbacks: self.rel_graph.tool_probe_handbacks(),
            tool_probe_aborts: self.rel_graph.tool_probe_aborts(),
            subgoal_retractions: self.rel_graph.subgoal_retractions(),
        }
    }

    /// Strictly read-only anonymous entity-relation extraction from current frontend state.
    pub fn extract_rel_entities(&self) -> (Option<u32>, Vec<EntityObs>) {
        self.vision.extract_rel_entities_with_hint(
            self.agency.belief_peak().map(|(x, y, _)| (x, y)),
            self.vision.self_id(),
        )
    }

    /// Serialize only the domain-agnostic core [`RelGraph`] (e.g., for cross-resolution transfer).
    pub fn core_save_bytes(&self) -> Result<Vec<u8>, CoreError> {
        self.rel_graph.save_bytes()
    }

    /// Strictly read-only fingerprint of the core [`RelGraph`]'s learned parameters.
    pub fn core_fingerprint_bytes(&self) -> Result<Vec<u8>, CoreError> {
        self.rel_graph.learned_fingerprint_bytes()
    }

    fn extract_pairs(
        &self,
        eff_hint: Option<(i32, i32)>,
        ents: &[EntityObs],
    ) -> Option<Vec<PairRelObs>> {
        if ents.len() < 2 || self.rel_graph.has_signed_mode() {
            return None;
        }
        let p = self
            .vision
            .extract_pair_rels(eff_hint, self.rel_last_self_id);
        (!p.is_empty()).then_some(p)
    }

    /// Strictly read-only prospective plan from the core [`RelGraph`].
    pub fn query_rel_plan(&self) -> Result<Option<RelPlan>, CoreError> {
        let (_, ents) = self
            .vision
            .extract_rel_entities_with_hint(self.rel_last_self_hint, self.rel_last_self_id);
        let pairs = self.extract_pairs(self.rel_last_self_hint, &ents);
        self.rel_graph
            .query_plan_relational(&ents, pairs.as_deref())
    }

    /// Strictly read-only epistemic curiosity plan from the core [`RelGraph`].
    pub fn query_rel_curiosity(&self) -> Result<Option<RelCuriosityPlan>, CoreError> {
        let (_, ents) = self
            .vision
            .extract_rel_entities_with_hint(self.rel_last_self_hint, self.rel_last_self_id);
        self.rel_graph.query_curiosity(&ents)
    }

    /// Strictly read-only diagnostic projection of the core [`isla_core::SymbolCortex`].
    pub fn query_symbol_readout(&self) -> Result<Option<SymbolReadout>, CoreError> {
        let (_, ents) = self
            .vision
            .extract_rel_entities_with_hint(self.rel_last_self_hint, self.rel_last_self_id);
        self.rel_graph.query_symbol_readout(&ents)
    }

    fn clear_transient(&mut self) {
        self.hold_left = 0;
        self.since_self_move = 0;
        self.last_exec_action = None;
        self.key_streak = 0;
        self.key_moves = 0;
        self.prev_key_dir = (0, 0);
        self.last_move_dir = (0, 0);
        self.rel_prev_ents.clear();
        self.rel_plan_hold_left = 0;
        self.rel_plan_held_act = 0;
        self.rel_last_self_id = None;
        self.rel_last_self_hint = None;
        self.rel_prev_key_dir = (0, 0);
        self.rel_last_move_act = None;
    }

    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        self.reconnect_with_context(opening, None)
    }

    pub fn reconnect_with_context(
        &mut self,
        opening: SensoryInput<'_>,
        context: Option<&[u8]>,
    ) -> Result<(), CoreError> {
        self.reconnect_multimodal(opening, context, None)
    }

    pub fn reconnect_multimodal(
        &mut self,
        opening: SensoryInput<'_>,
        context: Option<&[u8]>,
        symbol: Option<SymbolCall>,
    ) -> Result<(), CoreError> {
        opening.validate(self.config.width, self.config.height)?;
        if let Some(ctx) = context {
            let k = usize::from(self.config.context_dim);
            if k == 0 {
                return Err(CoreError::LengthMismatch {
                    expected: 0,
                    got: ctx.len(),
                });
            }
            isla_core::ops::val_bin_obs(ctx, k)?;
        }
        if let Some(call) = symbol {
            self.rel_graph.validate_symbol_call(call)?;
        }
        self.agency.reconnect(opening)?;
        self.vision.reconnect(opening)?;
        self.rel_graph.clear_continuity();
        if let Some(ctx) = context {
            self.rel_graph.seed_context(ctx)?;
        }
        if let Some(call) = symbol {
            self.rel_graph.seed_symbol_call(call)?;
        }
        self.clear_transient();
        self.reconnect_count += 1;
        Ok(())
    }

    pub fn missing(&mut self) {
        self.agency.missing();
        self.vision.clear_continuity();
        self.rel_graph.clear_continuity();
        self.clear_transient();
        self.missing_ticks += 1;
    }

    pub fn step(
        &mut self,
        input: StepInput<'_>,
        learn: bool,
    ) -> Result<(u16, StepStats), CoreError> {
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
            frame.validate(self.config.width, self.config.height)?;
        }
        if let Some(ctx) = input.context {
            let k = usize::from(self.config.context_dim);
            if k == 0 {
                return Err(CoreError::LengthMismatch {
                    expected: 0,
                    got: ctx.len(),
                });
            }
            isla_core::ops::val_bin_obs(ctx, k)?;
        }
        if let Some(call) = input.symbol {
            self.rel_graph.validate_symbol_call(call)?;
        }

        self.tick += 1;
        let (mut tv, mut atv, mut sf, mut shift, mut hce) =
            (false, false, false, (0i8, 0i8), false);

        if let Some(frame) = input.frame {
            tv = self.vision.has_prev();
            atv = tv && input.prev_action.is_some();
            if learn && atv {
                self.action_transitions += 1;
            }
            self.cumulative_utility += f64::from(input.utility);
            self.cumulative_effort += f64::from(input.effort);

            match input.prev_action {
                Some(a) if self.last_exec_action == Some(a) => {
                    self.key_streak = self.key_streak.saturating_add(1)
                }
                Some(a) => {
                    self.prev_key_dir = if self.since_self_move <= 6 {
                        self.last_move_dir
                    } else {
                        (0, 0)
                    };
                    if self.since_self_move <= 18 && self.last_move_dir != (0, 0) {
                        self.rel_prev_key_dir = self.last_move_dir;
                    } else {
                        self.rel_prev_key_dir = (0, 0);
                        self.rel_last_move_act = None;
                    }
                    self.last_exec_action = Some(a);
                    self.key_streak = 1;
                    self.key_moves = 0;
                }
                None => {
                    self.last_exec_action = None;
                    self.key_streak = 0;
                    self.key_moves = 0;
                    self.prev_key_dir = (0, 0);
                    self.rel_prev_key_dir = (0, 0);
                    self.rel_last_move_act = None;
                }
            }
            let eff_clean = self.key_streak >= u16::from(self.config.base_hold.min(3));
            let clean_pa = if eff_clean { input.prev_action } else { None };

            let ast = self.agency.step(Some(frame), input.prev_action, learn)?;
            shift = ast.global_shift;
            let self_hint = if ast.local_auth >= 0.30 && !ast.occluded {
                ast.peak_pos
            } else {
                None
            };
            // Derive visual motion expectation strictly from executed efference copy (`clean_pa`),
            // never from the previous tick's proposed action.
            let pred_dir = clean_pa.and_then(|a| self.agency.cardinal_dir(a));
            let motor_uncertain = self.rel_graph.is_verifying_motor();
            let vs = self.vision.observe(
                frame,
                shift,
                self_hint,
                pred_dir,
                input.utility == 0.0,
                learn,
                motor_uncertain,
            )?;
            sf = vs.self_found;

            let move_dir = vs.move_dir;
            if vs.self_moved {
                self.since_self_move = 0;
                if vs.clean_self_move {
                    self.key_moves = self.key_moves.saturating_add(1);
                    self.last_move_dir = move_dir;
                }
            } else {
                self.since_self_move = self.since_self_move.saturating_add(1);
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
                && self.key_streak.is_multiple_of(22);
            let feed_action = ((vs.clean_self_move && !coast_ambig) || stay_sample)
                && eff_clean
                && clean_pa.is_some();
            if learn
                && feed_action
                && let Some(a) = clean_pa
            {
                self.action_obs[usize::from(a)] = self.action_obs[usize::from(a)].saturating_add(1);
            }

            if ast.local_auth < 0.15 {
                self.rel_last_self_id = None;
                self.rel_last_self_hint = None;
            }
            let eff_hint = self_hint.or(self.rel_last_self_hint);
            let (sid, ents) = self
                .vision
                .extract_rel_entities_with_hint(eff_hint, self.rel_last_self_id);
            if let Some(id) = sid {
                self.rel_last_self_id = Some(id);
                if let Some(pos) = self.vision.track_center_cell(id) {
                    self.rel_last_self_hint = Some(pos);
                }
            } else if let Some(h) = self_hint {
                self.rel_last_self_hint = Some(h);
            }

            let rel_changed = ents != self.rel_prev_ents;
            if (rel_changed || input.utility != 0.0) && (input.utility != 0.0 || vs.self_moved) {
                self.rel_plan_hold_left = 0;
            }

            // Mask inertial coasting/braking along `rel_prev_key_dir` (`key_streak < 16`) on
            // high-frequency inertial actuators (`base_hold > 1`), while clean active motion
            // and true stationary `rel_stay` frames learn cleanly. Always deliver non-zero utility.
            let rel_coast_ambig = self.config.base_hold > 1
                && self.key_streak < 16
                && self.rel_prev_key_dir != (0, 0)
                && move_dir == self.rel_prev_key_dir
                && clean_pa != self.rel_last_move_act;
            let rel_feed_action = ((vs.clean_self_move && !rel_coast_ambig) || stay_sample)
                && eff_clean
                && clean_pa.is_some();
            if vs.clean_self_move
                && !rel_coast_ambig
                && eff_clean
                && let Some(ca) = clean_pa
            {
                self.rel_last_move_act = Some(ca);
            }
            let rel_stay_unob = !vs.self_moved
                && self.vision.rel_action_unobstructed(
                    eff_hint,
                    self.rel_last_self_id,
                    clean_pa.and_then(|a| self.agency.cardinal_dir(a)),
                );
            let rel_stay = self.config.base_hold > 1
                && rel_stay_unob
                && self.since_self_move >= 12
                && self.key_streak >= 12
                && self.key_streak.is_multiple_of(6)
                && eff_clean
                && clean_pa.is_some();

            let has_ctx_pulse = input.context.is_some_and(|c| c.iter().any(|&b| b != 0));
            let do_rel = (!ents.is_empty()
                && (self.config.base_hold <= 1 || rel_changed || rel_stay))
                || input.utility != 0.0
                || has_ctx_pulse
                || input.symbol.is_some();
            if do_rel {
                let eff_pa = if self.config.base_hold <= 1 {
                    input.prev_action
                } else if rel_feed_action || rel_stay {
                    clean_pa
                } else {
                    None
                };
                let proprio = self
                    .vision
                    .self_proprio_bits_with_hint(self_hint, self.rel_last_self_id);
                let pairs = self.extract_pairs(eff_hint, &ents);
                let r_out = self.rel_graph.step_with_symbol(
                    Some(&ents),
                    pairs.as_deref(),
                    input.context,
                    proprio.as_ref().map(|p| p.as_slice()),
                    input.symbol,
                    eff_pa,
                    input.utility,
                    input.effort,
                    learn,
                )?;
                hce = r_out.high_conf_error;
                if self.rel_graph.slot_switches() != self.last_slot_switches {
                    self.last_slot_switches = self.rel_graph.slot_switches();
                    self.vision.clear_blocked();
                }
                if !ents.is_empty() {
                    self.rel_prev_ents = ents;
                }
            }
        } else {
            self.missing();
        }

        let (local_action, chosen_action, authority, upper_authority) =
            self.arbitrate_action(input.frame.is_some(), sf);

        Ok((
            chosen_action,
            StepStats {
                tick: self.tick,
                transition_valid: tv,
                action_transition_valid: atv,
                authority,
                upper_authority,
                local_action,
                chosen_action,
                shift,
                high_conf_error: hce,
                body_auth: self.agency.local_auth(),
                ego_auth: self.agency.ego_auth(),
                valence_auth: self.rel_graph.valence_auth(),
                rel_auth: self.rel_graph.rel_max_auth(),
                world_auth: self.rel_graph.world_max_auth(),
                context_auth: self.rel_graph.context_auth(),
            },
        ))
    }

    fn arbitrate_action(&mut self, has_frame: bool, sf: bool) -> (u16, u16, AuthoritySource, f32) {
        let warm_need = if self.config.base_hold <= 1 { 6 } else { 3 };
        let warm_cap = self
            .config
            .num_actions
            .saturating_mul(u16::from(self.config.base_hold))
            .saturating_mul(10);
        let needs_warmup = has_frame
            && sf
            && self.action_obs.iter().any(|&c| c < warm_need)
            && self.warmup_ticks < warm_cap;
        let local_action = if needs_warmup {
            self.warmup_ticks = self.warmup_ticks.saturating_add(1);
            self.next_round_robin_action()
        } else {
            self.next_exploration_action()
        };
        let offscreen_pk = self.agency.belief_peak().filter(|&(px, py, _)| {
            self.agency.local_auth() >= 0.30
                && self.agency.is_occluded()
                && (px < 0
                    || py < 0
                    || px >= i32::from(self.config.width)
                    || py >= i32::from(self.config.height))
        });

        let (chosen, auth, uauth) = if !has_frame {
            (local_action, AuthoritySource::UnknownFallback, 0.0)
        } else if let Some((px, py, _)) = offscreen_pk {
            let (wi, hi) = (i32::from(self.config.width), i32::from(self.config.height));
            let act = (0..self.config.num_actions)
                .min_by_key(|&a| {
                    let (_, (dx, dy), _) = self.agency.query_local(a).expect("valid action");
                    let (nx, ny) = (px + dx, py + dy);
                    let ox = if nx < 0 {
                        -nx
                    } else if nx >= wi {
                        nx - (wi - 1)
                    } else {
                        0
                    };
                    let oy = if ny < 0 {
                        -ny
                    } else if ny >= hi {
                        ny - (hi - 1)
                    } else {
                        0
                    };
                    ox + oy
                })
                .unwrap_or(local_action);
            (
                act,
                AuthoritySource::UpperProposal,
                self.agency.local_auth(),
            )
        } else {
            let has_rel_self = sf || self.rel_last_self_id.is_some();
            let act_out = if !has_rel_self {
                self.rel_plan_hold_left = 0;
                (local_action, AuthoritySource::Exploration, 0.0)
            } else if self.config.base_hold > 1 && self.rel_plan_hold_left > 0 {
                self.rel_plan_hold_left -= 1;
                (
                    self.rel_plan_held_act,
                    AuthoritySource::UpperProposal,
                    self.rel_graph.rel_max_auth(),
                )
            } else {
                let (_, ents) = self
                    .vision
                    .extract_rel_entities_with_hint(self.rel_last_self_hint, self.rel_last_self_id);
                let pairs = self.extract_pairs(self.rel_last_self_hint, &ents);
                let rg_auth = self.rel_graph.rel_max_auth();
                let slot_upd = self.rel_graph.active_slot_updates();
                let sign_upd = self.rel_graph.active_slot_sign_updates();
                let has_sg = self.rel_graph.has_signed_mode();
                let tot_ev = self.rel_graph.total_events();
                let epi_on = self.rel_graph.is_verifying_motor();
                if let Some(plan) = self
                    .rel_graph
                    .query_plan_relational(&ents, pairs.as_deref())
                    .ok()
                    .flatten()
                {
                    let warm_sign = has_sg && (sign_upd < 55 || tot_ev < 8);
                    let eps_pct: u32 = if epi_on && plan.authority < 0.35 {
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
                            self.rel_plan_hold_left =
                                (self.config.base_hold / 2).max(3).saturating_sub(1);
                        }
                        let src = if epi_on && plan.authority < 0.35 {
                            AuthoritySource::Verification
                        } else {
                            AuthoritySource::UpperProposal
                        };
                        (plan.best_action, src, plan.authority)
                    }
                } else {
                    (local_action, AuthoritySource::Exploration, rg_auth)
                }
            };
            act_out
        };
        (local_action, chosen, auth, uauth)
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let a: Self =
            serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        a.config.validate()?;
        a.agency.config().validate()?;
        if a.action_obs.len() != usize::from(a.config.num_actions) {
            return Err(CoreError::LengthMismatch {
                expected: usize::from(a.config.num_actions),
                got: a.action_obs.len(),
            });
        }
        a.vision.validate_state(a.config.width, a.config.height)?;
        a.rel_graph.validate_state()?;
        Ok(a)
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
        let (na, need) = (
            self.config.num_actions,
            if self.config.base_hold <= 1 { 6 } else { 3 },
        );
        if self.hold_left == 0 {
            for _ in 0..na {
                let c = self.rr_cursor % na;
                self.rr_cursor = (self.rr_cursor + 1) % na;
                if self.action_obs[usize::from(c)] < need {
                    self.held_action = c;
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
            self.held_action = (self.next_u32() % u32::from(self.config.num_actions)) as u16;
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
        let mut c = vec![0u8; w * h];
        c[y * w + x] = 1;
        c
    }

    #[test]
    fn rejects_invalid_inputs_without_mutating_state() {
        let mut ag = EmbodiedAgent::new(PlayerConfig::new(8, 6, 4, 99)).unwrap();
        let f = dot_frame(8, 6, 4, 3);
        ag.reconnect(SensoryInput::new(8, 6, &f)).unwrap();
        let snap = ag.save_bytes().unwrap();
        assert!(matches!(
            ag.reconnect(SensoryInput::new(8, 6, &[2u8; 48])),
            Err(CoreError::NonBinaryCell { index: 0, value: 2 })
        ));
        assert!(matches!(
            ag.step(
                StepInput::new(Some(SensoryInput::new(8, 6, &[0u8; 5])), None, 0.0, 0.0),
                true
            ),
            Err(CoreError::LengthMismatch {
                expected: 48,
                got: 5
            })
        ));
        assert!(matches!(
            ag.step(
                StepInput::new(Some(SensoryInput::new(8, 6, &f)), Some(4), 0.0, 0.0),
                true
            ),
            Err(CoreError::InvalidAction {
                action: 4,
                num_actions: 4
            })
        ));
        assert!(matches!(
            ag.step(
                StepInput::new(Some(SensoryInput::new(8, 6, &f)), None, f32::NAN, 0.0),
                true
            ),
            Err(CoreError::NonFiniteScalar { field: "utility" })
        ));
        assert_eq!(ag.save_bytes().unwrap(), snap);
    }

    #[test]
    fn no_action_transition_without_executed_action() {
        let mut a = EmbodiedAgent::new(PlayerConfig::new(6, 5, 3, 42)).unwrap();
        for t in 0..32usize {
            let f = dot_frame(6, 5, t % 6, (t / 2) % 5);
            let (_, s) = a
                .step(
                    StepInput::new(
                        Some(SensoryInput::new(6, 5, &f)),
                        None,
                        if t % 5 == 0 { 1.0 } else { 0.0 },
                        0.0,
                    ),
                    true,
                )
                .unwrap();
            assert!(!s.action_transition_valid);
        }
        assert_eq!(a.action_transitions(), 0);
    }

    #[test]
    fn embodied_rel_graph_ed_parity_ro_and_checkpoint_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let c0 = PlayerConfig::new(12, 8, 4, 9910)
                .with_mode(mode)
                .with_event_driven(false);
            let c1 = PlayerConfig::new(12, 8, 4, 9910)
                .with_mode(mode)
                .with_event_driven(true);
            let (mut a0, mut a1) = (
                EmbodiedAgent::new(c0).unwrap(),
                EmbodiedAgent::new(c1).unwrap(),
            );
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
                let inp = StepInput::new(Some(SensoryInput::new(12, 8, &f)), pa, u, 0.0);
                let r0 = a0.step(inp, true).unwrap();
                let r1 = a1.step(inp, true).unwrap();
                assert_eq!(
                    r0, r1,
                    "Embodied RelGraph ED parity mismatch at t={t} in {mode:?}"
                );
                let (dx, dy) = match r1.0 {
                    0 => (0, -1),
                    1 => (0, 1),
                    2 => (-1, 0),
                    _ => (1, 0),
                };
                ax = (ax + dx).clamp(0, 11);
                ay = (ay + dy).clamp(0, 7);
                if (ax == fx || ax == (fx + 1).min(11)) && ay == fy {
                    u = 1.0;
                    fx = if ax < 6 { 9 } else { 1 };
                    fy = ((t as i32 * 3) % 6) + 1;
                } else {
                    u = 0.0;
                }
                pa = Some(r1.0);
            }
            let snap = a1.save_bytes().unwrap();
            let _ = a1.query_rel_plan().unwrap();
            let _ = a1.query_rel_curiosity().unwrap();
            assert_eq!(
                a1.save_bytes().unwrap(),
                snap,
                "query_rel_plan/curiosity mutated agent"
            );
            let mut ack = EmbodiedAgent::load_bytes(&snap).unwrap();
            for t in 80..115usize {
                if t == 95 {
                    let re = mk(ax, ay, fx, fy);
                    a1.reconnect(SensoryInput::new(12, 8, &re)).unwrap();
                    ack.reconnect(SensoryInput::new(12, 8, &re)).unwrap();
                    pa = None;
                }
                let f = mk(ax, ay, fx, fy);
                let frame = (t != 88).then_some(SensoryInput::new(12, 8, &f));
                let inp = StepInput::new(frame, pa, u, 0.0);
                let r1 = a1.step(inp, t % 2 == 0).unwrap();
                let rck = ack.step(inp, t % 2 == 0).unwrap();
                assert_eq!(r1, rck);
                let (dx, dy) = match r1.0 {
                    0 => (0, -1),
                    1 => (0, 1),
                    2 => (-1, 0),
                    _ => (1, 0),
                };
                ax = (ax + dx).clamp(0, 11);
                ay = (ay + dy).clamp(0, 7);
                u = 0.0;
                pa = frame.map(|_| r1.0);
            }
            assert_eq!(a1.save_bytes().unwrap(), ack.save_bytes().unwrap());
        }
    }

    #[test]
    fn no_shatter_blobs_keeps_moving_bar_intact_and_separates_contact() {
        let mut vf = VisualFrontend::new(16, 9, true).unwrap();
        let mk = |px: usize, pw: usize, bx: usize, by: usize| -> Vec<u8> {
            let mut b = vec![0u8; 16 * 9];
            for x in px..(px + pw) {
                b[8 * 16 + x] = 1;
            }
            b[by * 16 + bx] = 1;
            b
        };
        let f0 = mk(4, 4, 2, 2);
        vf.reconnect(SensoryInput::new(16, 9, &f0)).unwrap();
        assert_eq!(vf.tracks().len(), 2);
        for &(px, pw, by) in &[
            (4, 4, 2),
            (5, 3, 3),
            (5, 4, 4),
            (6, 4, 5),
            (7, 3, 6),
            (8, 4, 7),
        ] {
            let f = mk(px, pw, 2, by);
            vf.observe(
                SensoryInput::new(16, 9, &f),
                (0, 0),
                Some((px as i32 + 1, 8)),
                None,
                true,
                true,
                false,
            )
            .unwrap();
            assert_eq!(
                vf.tracks().len(),
                2,
                "bar shattered at px={px}, pw={pw}: {:?}",
                vf.tracks().iter().map(|t| t.area).collect::<Vec<_>>()
            );
        }
        let f_touch = mk(8, 4, 8, 7);
        vf.observe(
            SensoryInput::new(16, 9, &f_touch),
            (0, 0),
            Some((9, 8)),
            None,
            true,
            true,
            false,
        )
        .unwrap();
        assert!(
            vf.tracks().len() <= 2,
            "contact spawned splinter: {}",
            vf.tracks().len()
        );
    }

    #[test]
    fn box_push_keeps_separate_tracks_and_pair_rels_both_modes() {
        let mut vf = VisualFrontend::new(10, 8, true).unwrap();
        let mk = |sx: usize, sy: usize, bx: usize, by: usize, gx: usize, gy: usize| -> Vec<u8> {
            let mut b = vec![0u8; 10 * 8];
            b[sy * 10 + sx] = 1;
            b[by * 10 + bx] = 1;
            b[by * 10 + bx + 1] = 1;
            b[gy * 10 + gx] = 1;
            b[(gy + 1) * 10 + gx] = 1;
            b
        };
        let f0 = mk(1, 3, 3, 3, 7, 3);
        vf.reconnect(SensoryInput::new(10, 8, &f0)).unwrap();
        assert_eq!(vf.tracks().len(), 3);
        // Age tracks for 3 ticks before pushing so all bodies are established distinct objects.
        for _ in 0..3 {
            vf.observe(
                SensoryInput::new(10, 8, &f0),
                (0, 0),
                Some((1, 3)),
                None,
                true,
                true,
                false,
            )
            .unwrap();
        }
        // Step right into contact with 2x1 box, then push it 3 consecutive ticks until touching 1x2 goal.
        let seq = [(2, 3, 3, 3), (3, 3, 4, 3), (4, 3, 5, 3)];
        for (sx, sy, bx, by) in seq {
            let f = mk(sx, sy, bx, by, 7, 3);
            let vs = vf
                .observe(
                    SensoryInput::new(10, 8, &f),
                    (0, 0),
                    Some((sx as i32, sy as i32)),
                    Some((1, 0)),
                    true,
                    true,
                    false,
                )
                .unwrap();
            assert!(vs.self_moved);
            assert_eq!(
                vf.tracks().len(),
                3,
                "push merged self/box/goal at sx={sx}, bx={bx}"
            );
        }
        let pairs = vf.extract_pair_rels(Some((4, 3)), None);
        assert_eq!(
            pairs.len(),
            2,
            "expected 2 directed non-self pair relations"
        );
        assert!(pairs.iter().all(|p| p.rel.len() == REL_OBS_DIM));
        assert!(
            pairs.iter().any(|p| p.rel[6] == 1),
            "pushed 2x1 box at x=5..6 must be in cardinal contact with goal at x=7"
        );

        // Verify EmbodiedAgent ED parity + RO + checkpoint with PairRelObs & M1/M2 active in both modes.
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let c0 = PlayerConfig::new(10, 8, 4, 9910)
                .with_mode(mode)
                .with_event_driven(false);
            let c1 = PlayerConfig::new(10, 8, 4, 9910)
                .with_mode(mode)
                .with_event_driven(true);
            let (mut a0, mut a1) = (
                EmbodiedAgent::new(c0).unwrap(),
                EmbodiedAgent::new(c1).unwrap(),
            );
            let (mut sx, mut sy, mut bx, mut by) = (1i32, 3i32, 4i32, 3i32);
            let (gx, gy) = (7i32, 3i32);
            let f_init = mk(
                sx as usize,
                sy as usize,
                bx as usize,
                by as usize,
                gx as usize,
                gy as usize,
            );
            a0.reconnect(SensoryInput::new(10, 8, &f_init)).unwrap();
            a1.reconnect(SensoryInput::new(10, 8, &f_init)).unwrap();
            let (mut pa, mut u) = (None, 0.0f32);
            for _ in 0..60 {
                let f = mk(
                    sx as usize,
                    sy as usize,
                    bx as usize,
                    by as usize,
                    gx as usize,
                    gy as usize,
                );
                let inp = StepInput::new(Some(SensoryInput::new(10, 8, &f)), pa, u, 0.0);
                let r0 = a0.step(inp, true).unwrap();
                let r1 = a1.step(inp, true).unwrap();
                assert_eq!(
                    r0, r1,
                    "multi-entity PairRel ED parity mismatch in {mode:?}"
                );
                let (dx, dy) = match r1.0 {
                    0 => (0, -1),
                    1 => (0, 1),
                    2 => (-1, 0),
                    _ => (1, 0),
                };
                let (nx, ny) = ((sx + dx).clamp(0, 9), (sy + dy).clamp(0, 7));
                u = 0.0;
                if ny == by && (nx == bx || nx == bx + 1) {
                    let (nbx, nby) = (bx + dx, by + dy);
                    if nbx >= 0 && nbx + 1 <= 9 && nby >= 0 && nby <= 7 {
                        sx = nx;
                        sy = ny;
                        bx = nbx;
                        by = nby;
                        if (bx == gx || bx + 1 == gx) && (by == gy || by == gy + 1) {
                            u = 1.0;
                            bx = 4;
                            by = 3;
                        }
                    }
                } else if !(nx == gx && (ny == gy || ny == gy + 1)) {
                    sx = nx;
                    sy = ny;
                }
                pa = Some(r1.0);
            }
            let snap = a1.save_bytes().unwrap();
            let _ = a1.query_rel_plan().unwrap();
            assert_eq!(
                a1.save_bytes().unwrap(),
                snap,
                "query_rel_plan with pairs mutated state"
            );
        }
    }

    #[test]
    fn embodied_multimodal_symbol_ed_ro_ckpt_and_validation_both_modes() {
        let mk = |ax: i32, ay: i32, fx: i32, fy: i32| -> Vec<u8> {
            let mut c = vec![0u8; 10 * 8];
            c[ay as usize * 10 + ax as usize] = 1;
            c[fy as usize * 10 + fx as usize] = 1;
            c
        };
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let scfg = SymbolConfig::new(6);
            let c0 = PlayerConfig::new(10, 8, 4, 9914)
                .with_mode(mode)
                .with_symbol(scfg)
                .with_event_driven(false);
            let c1 = c0.with_event_driven(true);
            let (mut a0, mut a1) = (
                EmbodiedAgent::new(c0).unwrap(),
                EmbodiedAgent::new(c1).unwrap(),
            );
            let f0 = mk(2, 3, 7, 3);
            a0.reconnect_multimodal(
                SensoryInput::new(10, 8, &f0),
                None,
                Some(SymbolCall::single(0, 1)),
            )
            .unwrap();
            a1.reconnect_multimodal(
                SensoryInput::new(10, 8, &f0),
                None,
                Some(SymbolCall::single(0, 1)),
            )
            .unwrap();

            // Invalid out-of-range symbol call must fail atomically without mutating state.
            let pre_err = a1.save_bytes().unwrap();
            assert!(
                a1.step(
                    StepInput::new(Some(SensoryInput::new(10, 8, &f0)), None, 0.0, 0.0)
                        .with_symbol(Some(SymbolCall::single(0, 99))),
                    true
                )
                .is_err()
            );
            assert_eq!(a1.save_bytes().unwrap(), pre_err);

            let (mut ax, mut ay, mut pa) = (2i32, 3i32, None::<u16>);
            for t in 0..45usize {
                let f = mk(ax, ay, 7, 3);
                let miss = t == 20;
                let sym = if miss {
                    None
                } else if t % 5 == 0 {
                    Some(SymbolCall::composed(0, 0, 2))
                } else {
                    None
                };
                let inp = StepInput::new(
                    (!miss).then_some(SensoryInput::new(10, 8, &f)),
                    pa,
                    0.0,
                    0.0,
                )
                .with_symbol(sym);
                let r0 = a0.step(inp, true).unwrap();
                let r1 = a1.step(inp, true).unwrap();
                assert_eq!(
                    r0, r1,
                    "embodied multimodal symbol ED mismatch at tick {t} in {mode:?}"
                );
                assert_eq!(
                    a0.query_symbol_readout().unwrap(),
                    a1.query_symbol_readout().unwrap()
                );
                if miss {
                    assert_eq!(a1.rel_graph.symbol_status().unwrap().active_call, None);
                }
                let (dx, dy) = match r1.0 {
                    0 => (0, -1),
                    1 => (0, 1),
                    2 => (-1, 0),
                    _ => (1, 0),
                };
                ax = (ax + dx).clamp(0, 9);
                ay = (ay + dy).clamp(0, 7);
                pa = (!miss).then_some(r1.0);
            }
            let snap = a1.save_bytes().unwrap();
            let _ = a1.query_symbol_readout().unwrap();
            let _ = a1.query_rel_plan().unwrap();
            assert_eq!(
                a1.save_bytes().unwrap(),
                snap,
                "query_symbol_readout mutated EmbodiedAgent"
            );
            let mut ack = EmbodiedAgent::load_bytes(&snap).unwrap();
            let f = mk(ax, ay, 7, 3);
            let inp = StepInput::new(Some(SensoryInput::new(10, 8, &f)), pa, 0.0, 0.0)
                .with_symbol(Some(SymbolCall::single(1, 3)));
            assert_eq!(a1.step(inp, true).unwrap(), ack.step(inp, true).unwrap());
            assert_eq!(a1.save_bytes().unwrap(), ack.save_bytes().unwrap());
        }
    }

    #[test]
    fn embodied_reconnect_preserves_opening_cues_and_frozen_preserves_action_obs() {
        let mk = |ax: i32, ay: i32, fx: i32, fy: i32| -> Vec<u8> {
            let mut c = vec![0u8; 10 * 8];
            c[ay as usize * 10 + ax as usize] = 1;
            c[fy as usize * 10 + fx as usize] = 1;
            c
        };
        let cfg = PlayerConfig::new(10, 8, 4, 9915)
            .with_context(4)
            .with_symbol(SymbolConfig::new(6));
        let mut ag = EmbodiedAgent::new(cfg).unwrap();
        let (mut ax, mut ay, mut pa) = (2i32, 3i32, None::<u16>);
        let f_start = mk(ax, ay, 7, 3);
        ag.reconnect(SensoryInput::new(10, 8, &f_start)).unwrap();
        // Warm up body localization so `vision.self_id()` binds reliably and `RelGraph` receives non-empty entities.
        for t in 0..160usize {
            let f = mk(ax, ay, 7, 3);
            let _ = ag
                .step(
                    StepInput::new(Some(SensoryInput::new(10, 8, &f)), pa, 0.0, 0.0),
                    true,
                )
                .unwrap();
            if ag.vision.self_id().is_some() && ag.rel_graph.tick() >= 2 {
                break;
            }
            let a = ((t / 2) % 4) as u16;
            let (dx, dy) = match a {
                0 => (0, -1),
                1 => (0, 1),
                2 => (-1, 0),
                _ => (1, 0),
            };
            ax = (ax + dx).clamp(0, 9);
            ay = (ay + dy).clamp(0, 7);
            pa = Some(a);
        }
        assert!(
            ag.vision.self_id().is_some(),
            "warm-up failed to bind self_id"
        );
        let open_ctx = [1u8, 0, 1, 0];
        let open_call = SymbolCall::single(0, 2);
        let f_re = mk(ax, ay, 7, 3);
        ag.reconnect_multimodal(
            SensoryInput::new(10, 8, &f_re),
            Some(&open_ctx),
            Some(open_call),
        )
        .unwrap();
        let rg_tick_before = ag.rel_graph.tick();
        // Step with genuine motion (and `context: None, symbol: None`) until `RelGraph::step_with_symbol`
        // executes BOTH its `!has_prev` opening-frame step (`+1`) and a subsequent transition (`+2`) with
        // non-empty entities; BOTH opening cues (`open_call` and `open_ctx`) must survive.
        let mut pa_re = None::<u16>;
        for t in 0..16usize {
            let f = mk(ax, ay, 7, 3);
            let _ = ag
                .step(
                    StepInput::new(Some(SensoryInput::new(10, 8, &f)), pa_re, 0.0, 0.0),
                    true,
                )
                .unwrap();
            if ag.rel_graph.tick() >= rg_tick_before + 2 {
                break;
            }
            let a = if (t / 2) % 2 == 0 {
                if ax < 5 { 3u16 } else { 2u16 }
            } else if ay < 4 {
                1u16
            } else {
                0u16
            };
            let (dx, dy) = match a {
                0 => (0, -1),
                1 => (0, 1),
                2 => (-1, 0),
                _ => (1, 0),
            };
            ax = (ax + dx).clamp(0, 9);
            ay = (ay + dy).clamp(0, 7);
            pa_re = Some(a);
        }
        assert!(
            ag.rel_graph.tick() >= rg_tick_before + 2,
            "reconnect test never completed opening + transition RelGraph steps"
        );
        assert_eq!(
            ag.rel_graph.symbol_status().unwrap().active_call,
            Some(open_call)
        );
        assert_eq!(ag.rel_graph.context_active_bits().unwrap(), open_ctx);

        // Verify `learn = false` never mutates `action_obs`.
        let mut ag_f = EmbodiedAgent::new(PlayerConfig::new(10, 8, 4, 9916)).unwrap();
        let (mut ax, mut ay, mut pa) = (3i32, 3i32, None::<u16>);
        let f_init = mk(ax, ay, 8, 3);
        ag_f.reconnect(SensoryInput::new(10, 8, &f_init)).unwrap();
        for t in 0..12usize {
            let f = mk(ax, ay, 8, 3);
            let _ = ag_f
                .step(
                    StepInput::new(Some(SensoryInput::new(10, 8, &f)), pa, 0.0, 0.0),
                    true,
                )
                .unwrap();
            let a = (t % 4) as u16;
            let (dx, dy) = match a {
                0 => (0, -1),
                1 => (0, 1),
                2 => (-1, 0),
                _ => (1, 0),
            };
            ax = (ax + dx).clamp(0, 9);
            ay = (ay + dy).clamp(0, 7);
            pa = Some(a);
        }
        let obs_before = ag_f.action_obs.clone();
        for t in 0..12usize {
            let f = mk(ax, ay, 8, 3);
            let _ = ag_f
                .step(
                    StepInput::new(Some(SensoryInput::new(10, 8, &f)), pa, 0.0, 0.0),
                    false,
                )
                .unwrap();
            let a = (t % 4) as u16;
            let (dx, dy) = match a {
                0 => (0, -1),
                1 => (0, 1),
                2 => (-1, 0),
                _ => (1, 0),
            };
            ax = (ax + dx).clamp(0, 9);
            ay = (ay + dy).clamp(0, 7);
            pa = Some(a);
        }
        assert_eq!(
            ag_f.action_obs, obs_before,
            "learn=false mutated action_obs"
        );
    }
}
