//! Pure domain-agnostic factorized Entity-Relation Spiking World Model (`RelGraph` v1).
//!
//! Contains **ZERO** 2D coordinates, **ZERO** pixel grids, **ZERO** semantic object labels,
//! **ZERO** backprop, and **ZERO** external ML dependencies:
//! - **Structure pathway (`MotorSlot`)**: action-conditioned sparse spiking relation transition
//!   predictor `H_act(r_t, a) -> r_{t+1}` competing against passive trajectory continuation
//!   `H_world(r_{t-1}, r_t)` via per-channel 2nd-order `AuthorityGate`s, plus emergent
//!   event-relation discovery (`w_rel_abs`, `w_rel_signed`) and local TD event-proximity /
//!   alignment value (`S_event(r, a)`, `S_signed(r, a)`) with multi-slot motor context switching;
//! - **Content pathway (`RelValenceSystem`)**: 1-shot DG/CA3 `EpisodicMemory` (with spontaneous
//!   neural replay `w_rec`) + backprop-free `PlasticValenceNet` + event-gated `ContextMemoryZone`
//!   and `context_gate` (native substrate for Direction-1 sparse symbolic/language conditioning
//!   with automatic liar-source retraction);
//! - **Read-only prospective query (`query_plan`)**: aggregates
//!   `val(content_i, ctx) * S_event(r_i, a) + S_signed(r_i, a) - effort(a)` with zero state drift.

use crate::authority::AuthorityGate;
use crate::memory::{ContextChannel, EpisodicMemory, PlasticValenceNet};
use crate::ops::{brier_scaled, check_bin, sm_unit, val_act_id, val_bin_obs};
use crate::symbol::{SymbolCall, SymbolConfig, SymbolCortex, SymbolReadout, SymbolStatus};
use crate::{CoreError, Mode};
use serde::{Deserialize, Serialize};

mod indirect;
mod plan;
mod slot;
mod world;

use indirect::{SubgoalState, ToolCausalityState};
use slot::MotorSlot;

const H_WORLD: usize = 128;
const K_WORLD: usize = 8;
const H_EXIT_MAX: usize = 1024;
const H_EXIT_CTX: usize = 384;
const K_EXIT_CTX: usize = 12;
const H_ACT: usize = 128;
const K_ACT: usize = 6;
const H_VAL: usize = 128;
const K_VAL: usize = 8;
const ELIG_LEN: usize = 12;
const LR_WORLD: f32 = 0.25;
const LR_EXIT: f32 = 0.85;
const LR_ACT_REL: f32 = 0.75;
const LR_V: f32 = 0.28;
const LR_ADV: f32 = 0.28;
const LR_LIN: f32 = 0.22;
const SUCC_GAMMA: f32 = 0.86;
const ELIG_LAMBDA: f32 = 0.84;
const ERR_ALPHA: f32 = 0.04;
const BG_ALPHA: f32 = 0.015;
const EV_ALPHA: f32 = 0.18;

fn default_true() -> bool {
    true
}

/// Configuration for [`RelGraph`] (100% domain-agnostic; `context_dim > 0` activates the
/// Direction-1 sparse symbolic/language context-binding substrate).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelConfig {
    pub content_dim: u16,
    pub rel_dim: u16,
    pub context_dim: u16,
    #[serde(default)]
    pub proprio_dim: u16,
    pub num_actions: u16,
    pub seed: u64,
    pub mode: Mode,
    pub use_event_driven: bool,
    pub max_motor_slots: u8,
    #[serde(default = "default_true")]
    pub use_multistep_block: bool,
    #[serde(default = "default_true")]
    pub use_world_rollout: bool,
    #[serde(default = "default_true")]
    pub use_active_verify: bool,
    #[serde(default = "default_true")]
    pub use_subgoal: bool,
    #[serde(default = "default_true")]
    pub use_indirect_tool: bool,
    #[serde(default = "default_true", alias = "use_orbit_bfs")]
    pub use_tool_rollout: bool,
    #[serde(default)]
    pub symbol: SymbolConfig,
}

impl RelConfig {
    pub fn new(content_dim: u16, rel_dim: u16, num_actions: u16, seed: u64, mode: Mode) -> Self {
        Self {
            content_dim,
            rel_dim,
            context_dim: 0,
            proprio_dim: 0,
            num_actions,
            seed,
            mode,
            use_event_driven: true,
            max_motor_slots: 4,
            use_multistep_block: true,
            use_world_rollout: true,
            use_active_verify: true,
            use_subgoal: true,
            use_indirect_tool: true,
            use_tool_rollout: true,
            symbol: SymbolConfig::disabled(),
        }
    }
    #[inline]
    pub fn with_context(mut self, context_dim: u16) -> Self {
        self.context_dim = context_dim;
        self
    }
    #[inline]
    pub fn with_proprio(mut self, proprio_dim: u16) -> Self {
        self.proprio_dim = proprio_dim;
        self
    }
    #[inline]
    pub fn with_event_driven(mut self, ed: bool) -> Self {
        self.use_event_driven = ed;
        self
    }
    #[inline]
    pub fn with_max_slots(mut self, max_slots: u8) -> Self {
        self.max_motor_slots = max_slots;
        self
    }
    #[inline]
    pub fn with_multistep_block(mut self, enabled: bool) -> Self {
        self.use_multistep_block = enabled;
        self
    }
    #[inline]
    pub fn with_world_rollout(mut self, enabled: bool) -> Self {
        self.use_world_rollout = enabled;
        self
    }
    #[inline]
    pub fn with_active_verify(mut self, enabled: bool) -> Self {
        self.use_active_verify = enabled;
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
    pub fn with_tool_rollout(mut self, enabled: bool) -> Self {
        self.use_tool_rollout = enabled;
        self
    }
    #[inline]
    pub fn with_symbol(mut self, symbol: SymbolConfig) -> Self {
        self.symbol = symbol;
        self
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if !(2..=64).contains(&self.content_dim) || !(2..=64).contains(&self.rel_dim) {
            return Err(CoreError::InvalidDimensions {
                width: self.content_dim,
                height: self.rel_dim,
            });
        }
        if self.context_dim > 64 || self.proprio_dim > 32 {
            return Err(CoreError::InvalidDimensions {
                width: self.context_dim,
                height: self.proprio_dim,
            });
        }
        if self.num_actions < 2 {
            return Err(CoreError::InvalidActionCount {
                actions: self.num_actions,
            });
        }
        if self.max_motor_slots == 0 || self.max_motor_slots > 8 {
            return Err(CoreError::InvalidHoldLength);
        }
        self.symbol.validate(self.num_actions)?;
        Ok(())
    }
}

/// One anonymous entity or active symbol observation (zero labels, zero absolute coordinates).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityObs {
    pub id: u32,
    pub content: Vec<u8>,
    pub rel: Vec<u8>,
}

/// Anonymous directed pairwise relation from entity `src_id` to entity `dst_id`
/// in the exact same `rel_dim`-bit relation code space as [`EntityObs::rel`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairRelObs {
    pub src_id: u32,
    pub dst_id: u32,
    pub rel: Vec<u8>,
}

/// Receipt returned by [`RelGraph::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelStepOut {
    pub tick: u64,
    pub transition_valid: bool,
    pub action_transition_valid: bool,
    pub motor_slot: usize,
    pub motor_slots_total: usize,
    pub rel_max_auth: f32,
    pub valence_auth: f32,
    pub context_auth: f32,
    pub high_conf_error: bool,
    pub rel_retracted: bool,
}

/// Strictly read-only prospective plan returned by [`RelGraph::query_plan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelPlan {
    pub best_action: u16,
    pub scores: Vec<f32>,
    pub authority: f32,
}

/// Active epistemic curiosity / verification kind in [`RelGraph::query_curiosity`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RelCuriosityKind {
    VerifyMotor,
    ProbeEntity,
}

/// Strictly read-only active curiosity or verification proposal returned by [`RelGraph::query_curiosity`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelCuriosityPlan {
    pub kind: RelCuriosityKind,
    pub action: u16,
    pub target_entity_id: Option<u32>,
    pub score: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct TrackedPrev {
    id: u32,
    content: Vec<u8>,
    rel: Vec<u8>,
    prev_rel: Vec<u8>,
    has_prev_rel: bool,
    age: u16,
    moved_recently: bool,
    /// Per-entity asynchronous passive event clock (increments ONLY on clean passive relation flips;
    /// completely invariant to own-body action rate and idle frame skipping).
    #[serde(default)]
    passive_clk: u32,
    /// Per-bit entry-source bitmask `[R]`: bits that turned OFF on the passive event when bit `k` last turned ON.
    #[serde(default)]
    bwd_mask: Vec<u64>,
    /// Per-bit reafference-transported forward hint `[R]` when own-body action chases an autonomous chain.
    #[serde(default)]
    fwd_hint: Vec<u64>,
    /// Per-bit `passive_clk` timestamp `[R]` when bit `k` last turned ON passively.
    #[serde(default)]
    onset_pclk: Vec<u32>,
    /// Per-bit chain-inherited dwell interval `[R]` (in `passive_clk` ticks) for asynchronous event-queue rollout.
    #[serde(default)]
    chain_dwell: Vec<f32>,
    /// Online residual unpredictability (`min(err_act, err_world)`) & content instability for Noisy-TV immunity.
    #[serde(default)]
    chaos_ema: f32,
    #[serde(default)]
    rel_flip_ema: f32,
    #[serde(default)]
    content_flip_ema: f32,
    /// Local synaptic eligibility trace over recent state-value spikes (`V(rel)`).
    #[serde(default)]
    v_elig: Vec<Vec<(usize, f32)>>,
}

impl TrackedPrev {
    fn fresh(e: &EntityObs, r: usize) -> Self {
        Self {
            id: e.id,
            content: e.content.clone(),
            rel: e.rel.clone(),
            prev_rel: vec![0; r],
            has_prev_rel: false,
            age: 1,
            moved_recently: false,
            passive_clk: 0,
            bwd_mask: vec![0; r],
            fwd_hint: vec![0; r],
            onset_pclk: vec![0; r],
            chain_dwell: vec![0.0; r],
            chaos_ema: 0.0,
            rel_flip_ema: 0.0,
            content_flip_ema: 0.0,
            v_elig: Vec::new(),
        }
    }

    fn is_chaotic(&self) -> bool {
        // Require genuine spatial unpredictability (`chaos_ema`) so coarse raster aliasing of
        // moving physical objects never triggers false Noisy-TV quarantine while high-entropy
        // distractors (`content_flip_ema >= 0.28` Hamming fraction + `chaos_ema >= 0.10`) stay blocked.
        self.age >= 16
            && ((self.content_flip_ema >= 0.28 && self.chaos_ema >= 0.10)
                || (self.age >= 24 && self.chaos_ema >= 0.18 && self.rel_flip_ema >= 0.35))
    }
}

/// Pure domain-agnostic factorized Entity-Relation Spiking World Model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelGraph {
    config: RelConfig,
    tick: u64,
    action_updates: u64,
    has_prev: bool,
    prev_entities: Vec<TrackedPrev>,
    // Passive world/trajectory baseline `H_world(r_{t-1} || r_t) -> r_{t+1}`:
    w_in_world: Vec<f32>,  // [H_WORLD * (2 * R)]
    w_out_world: Vec<f32>, // [R * H_WORLD]
    world_base_p: Vec<f32>,
    world_ew_hist: Vec<f32>,
    world_ew_base: Vec<f32>,
    #[serde(default)]
    world_ew_pers: Vec<f32>,
    // Asynchronous subchannel event-exit trajectory predictor `H_exit(m_exit ∧ bwd_src) -> Δr`
    // using CSR-sorted sparse 2-synapse NMDA coincidence detectors (`exit_synapses`) competing
    // against persistence/marginal base-rate baseline on `world_gates`:
    #[serde(default)]
    exit_synapses: Vec<[u16; 2]>, // [H_EXIT] sorted by (m_exit, bwd_src), m_exit != bwd_src
    #[serde(default)]
    exit_m_off: Vec<usize>, // [R + 1] CSR offsets into `exit_synapses`
    #[serde(default)]
    w_exit_delta: Vec<f32>, // [R * H_EXIT]
    /// Compact apical-context pattern-separated assembly `[r_cur || off_bits || bwd_union]`
    /// providing cross-axis & sign-context gating on top of asynchronous `H_exit` pair chains.
    #[serde(default)]
    w_in_exit_ctx: Vec<f32>, // [H_EXIT_CTX * (3 * R)]
    #[serde(default)]
    w_out_exit_ctx: Vec<f32>, // [R * H_EXIT_CTX]
    #[serde(default)]
    world_gates: Vec<AuthorityGate>,
    #[serde(default)]
    proprio_base_p: Vec<f32>,
    // Action-independent state-proximity critic `V(rel) in [0,1]` & `V_signed(rel) in [-1,1]`
    // (shared across motor slots so actuator remap instantly bootstraps new action advantages via `ΔV`!).
    w_in_v: Vec<f32>,  // [H_VAL * R]
    w_out_v: Vec<f32>, // [H_VAL]
    /// Noise-free direct sparse 1-bit linear signed-alignment critic `[R]` (eliminates random
    /// hidden-hash jitter from orthogonal axes like `dy` on Pong).
    #[serde(default)]
    w_lin_vs: Vec<f32>,
    // Multi-slot motor structure cortex (`H_act`, `A_event`, `A_signed`, `rel_gates`):
    slots: Vec<MotorSlot>,
    active_slot: usize,
    slot_switches: u64,
    slot_switch_cd: u16,
    // Emergent event-relation prototypes (zero hardcoded contact/alignment index):
    bg_rel: Vec<f32>,
    vanish_rel: Vec<f32>,
    vanish_events: u64,
    #[serde(default)]
    vanish_pos_events: u64,
    pos_rel: Vec<f32>,
    neg_rel: Vec<f32>,
    pos_events: u64,
    neg_events: u64,
    // Content & optional Direction-1 context-binding valence system:
    ctx_channel: Option<ContextChannel>,
    epi_plain: EpisodicMemory,
    /// Factorized content-solidity memory (`content -> +1 solid / -1 passable`, shared across motor slots).
    #[serde(default)]
    solid_mem: Option<EpisodicMemory>,
    cortex: Option<PlasticValenceNet>,
    valence_gate: AuthorityGate,
    act_effort: Vec<f32>,
    #[serde(default)]
    ticks_since_pos: u32,
    // Continuous epistemic neuromodulator & habituation ledger (unified inside `query_plan`, zero hard motor lock!):
    #[serde(default)]
    epistemic_drive: f32,
    #[serde(default)]
    epistemic_habit: f32,
    #[serde(default)]
    epistemic_active: bool,
    #[serde(default)]
    epistemic_peak_auth: f32,
    #[serde(default)]
    verify_episodes: u64,
    #[serde(default)]
    verify_handbacks: u64,
    #[serde(default)]
    verify_aborts: u64,
    // Working-memory short-term path commitment (`wm_plan`) & motor inhibition of return (`wm_inhibit`):
    #[serde(default)]
    wm_plan: Vec<u16>,
    #[serde(default)]
    wm_plan_ttl: u8,
    #[serde(default)]
    wm_inhibit: Vec<f32>,
    #[serde(default)]
    wm_prev_state_hash: u64,
    #[serde(default)]
    wm_prev2_state_hash: u64,
    #[serde(default)]
    wm_prev_act: Option<u16>,
    /// Short-horizon cold-start motor persistence (LC-NE exploratory heading before any reward is found).
    #[serde(default)]
    wm_explore_act: Option<u16>,
    #[serde(default)]
    wm_explore_ttl: u8,
    // M1: Optional endogenous zero-utility subgoal subsystem (flattened for JSON/RG5 compatibility).
    #[serde(flatten)]
    subgoal: SubgoalState,
    // M2 + E3: Optional pairwise conditional tool causality subsystem (flattened for JSON/RG5 compatibility).
    #[serde(flatten)]
    tool: ToolCausalityState,
    // Ecological bidirectional symbol cortex (omitted when `config.symbol.vocab_size == 0` -> zero RG5/non-symbol impact).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) symbol: Option<SymbolCortex>,
}

impl RelGraph {
    pub fn new(config: RelConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let (c, r, k_ctx, p_dim, na) = (
            usize::from(config.content_dim),
            usize::from(config.rel_dim),
            usize::from(config.context_dim),
            usize::from(config.proprio_dim),
            usize::from(config.num_actions),
        );
        let mut sw = config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let w_in_world = (0..H_WORLD * (2 * r))
            .map(|_| 2.0 * sm_unit(&mut sw) - 1.0)
            .collect();
        let ww0 = 0.5
            / (K_WORLD as f32
                * if config.mode == Mode::SpikingBinary {
                    1.0
                } else {
                    0.72
                });
        let w_out_world = vec![ww0; r * H_WORLD];
        let mut sd = config.seed ^ 0x243f_6a88_85a3_08d3;
        let pair_tot = r.saturating_mul(r.saturating_sub(1));
        let h_exit = pair_tot.min(H_EXIT_MAX);
        let mut exit_synapses: Vec<[u16; 2]> = Vec::with_capacity(h_exit);
        if pair_tot <= H_EXIT_MAX {
            for m in 0..r {
                for b in 0..r {
                    if b != m {
                        exit_synapses.push([m as u16, b as u16]);
                    }
                }
            }
        } else {
            let mut all_pairs: Vec<[u16; 2]> = Vec::with_capacity(pair_tot);
            for m in 0..r {
                for b in 0..r {
                    if b != m {
                        all_pairs.push([m as u16, b as u16]);
                    }
                }
            }
            for i in 0..h_exit {
                let rem = all_pairs.len() - i;
                let j = i + ((sm_unit(&mut sd) * rem as f32) as usize).min(rem - 1);
                all_pairs.swap(i, j);
                exit_synapses.push(all_pairs[i]);
            }
        }
        exit_synapses.sort_unstable();
        let mut exit_m_off = vec![0usize; r + 1];
        for &[m, _] in &exit_synapses {
            exit_m_off[usize::from(m) + 1] += 1;
        }
        for k in 0..r {
            exit_m_off[k + 1] += exit_m_off[k];
        }
        let w_exit_delta = vec![0.0f32; r * h_exit];
        let mut sctx = config.seed ^ 0x3c6e_f372_fe94_f82b;
        let w_in_exit_ctx = (0..H_EXIT_CTX * 3 * r)
            .map(|_| 2.0 * sm_unit(&mut sctx) - 1.0)
            .collect();
        let w_out_exit_ctx = vec![0.0f32; r * H_EXIT_CTX];
        let world_gates = (0..r)
            .map(|_| AuthorityGate::with_window(2, 0.97, 4.0))
            .collect();
        let mut sv = config.seed ^ 0x1319_8a2e_0370_7344;
        let w_in_v = (0..H_VAL * r)
            .map(|_| 2.0 * sm_unit(&mut sv) - 1.0)
            .collect();
        let slot0 = MotorSlot::new(na, r, p_dim, config.seed ^ 0x51a7_0000, config.mode);
        let ctx_channel = (k_ctx > 0).then(|| {
            ContextChannel::new(
                k_ctx,
                c,
                config.seed ^ 0x4301_0002,
                config.mode,
                config.use_event_driven,
            )
        });
        let epi_plain = EpisodicMemory::new(c, 2, config.seed ^ 0x4301_0001, config.mode, true)
            .with_event_driven(config.use_event_driven)
            .with_replay(true);
        let solid_mem = Some(
            EpisodicMemory::new(c, 2, config.seed ^ 0x4301_0004, config.mode, true)
                .with_event_driven(config.use_event_driven),
        );
        let cortex = Some(
            PlasticValenceNet::new_dim(c, config.seed ^ 0x4301_0003, config.mode)
                .with_event_driven(config.use_event_driven)
                .with_plastic_cortex(true, false, false),
        );
        let subgoal = SubgoalState::new(c, config.seed, config.mode, config.use_event_driven);
        let tool = ToolCausalityState::new(c, config.seed, config.mode, config.use_event_driven);
        let symbol = if config.symbol.is_enabled() {
            Some(SymbolCortex::new(
                config.symbol,
                c,
                config.num_actions,
                config.seed ^ 0x4301_0005,
                config.mode,
                config.use_event_driven,
            )?)
        } else {
            None
        };
        Ok(Self {
            config,
            tick: 0,
            action_updates: 0,
            has_prev: false,
            prev_entities: Vec::new(),
            w_in_world,
            w_out_world,
            world_base_p: vec![0.5; r],
            world_ew_hist: vec![0.25; r],
            world_ew_base: vec![0.25; r],
            world_ew_pers: vec![0.15; r],
            exit_synapses,
            exit_m_off,
            w_exit_delta,
            w_in_exit_ctx,
            w_out_exit_ctx,
            world_gates,
            proprio_base_p: vec![0.5; p_dim],
            w_in_v,
            w_out_v: vec![0.0; H_VAL],
            w_lin_vs: vec![0.0; r],
            slots: vec![slot0],
            active_slot: 0,
            slot_switches: 0,
            slot_switch_cd: 0,
            bg_rel: vec![0.0; r],
            vanish_rel: vec![0.0; r],
            vanish_events: 0,
            vanish_pos_events: 0,
            pos_rel: vec![0.0; r],
            neg_rel: vec![0.0; r],
            pos_events: 0,
            neg_events: 0,
            ctx_channel,
            epi_plain,
            solid_mem,
            cortex,
            valence_gate: AuthorityGate::new(1),
            act_effort: vec![0.0; na],
            ticks_since_pos: 0,
            epistemic_drive: 0.0,
            epistemic_habit: 0.0,
            epistemic_active: false,
            epistemic_peak_auth: 0.0,
            verify_episodes: 0,
            verify_handbacks: 0,
            verify_aborts: 0,
            wm_plan: Vec::new(),
            wm_plan_ttl: 0,
            wm_inhibit: vec![0.0; na],
            wm_prev_state_hash: 0,
            wm_prev2_state_hash: 0,
            wm_prev_act: None,
            wm_explore_act: None,
            wm_explore_ttl: 0,
            subgoal,
            tool,
            symbol,
        })
    }

    #[inline]
    pub fn config(&self) -> RelConfig {
        self.config
    }
    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }
    #[inline]
    pub fn action_updates(&self) -> u64 {
        self.action_updates
    }
    #[inline]
    pub fn active_slot(&self) -> usize {
        self.active_slot
    }
    #[inline]
    pub fn active_slot_updates(&self) -> u64 {
        self.slots[self.active_slot].updates
    }
    #[inline]
    pub fn active_slot_sign_updates(&self) -> u64 {
        self.slots[self.active_slot].sign_updates
    }
    #[inline]
    pub fn has_signed_mode(&self) -> bool {
        self.pos_events >= 1 && self.pos_events > self.vanish_pos_events && self.neg_events >= 1
    }
    /// Developmental action-authority maturation for relational signed mode: learns silently from
    /// the very first hit/miss (`has_signed_mode()`), but only grants motor bias authority after
    /// `>= 2` independent positive and `>= 2` negative outcomes confirm the alignment contrast!
    #[inline]
    fn signed_mode_ready(&self) -> bool {
        self.pos_events >= 2 && self.pos_events > self.vanish_pos_events && self.neg_events >= 2
    }
    #[inline]
    pub fn total_events(&self) -> u64 {
        self.vanish_events
            .saturating_add(self.pos_events)
            .saturating_add(self.neg_events)
    }
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }
    #[inline]
    pub fn slot_switches(&self) -> u64 {
        self.slot_switches
    }
    #[inline]
    pub fn rel_max_auth(&self) -> f32 {
        self.slots[self.active_slot].max_auth()
    }
    #[inline]
    pub fn active_slot_volatility(&self) -> f32 {
        self.slots[self.active_slot].mature_max_volatility()
    }
    #[inline]
    pub fn world_max_auth(&self) -> f32 {
        self.world_gates
            .iter()
            .map(AuthorityGate::authority)
            .fold(0.0f32, f32::max)
    }
    #[inline]
    pub fn is_verifying_motor(&self) -> bool {
        self.epistemic_active
    }
    #[inline]
    pub fn epistemic_drive(&self) -> f32 {
        self.epistemic_drive
    }
    #[inline]
    pub fn verify_episodes(&self) -> u64 {
        self.verify_episodes
    }
    #[inline]
    pub fn verify_handbacks(&self) -> u64 {
        self.verify_handbacks
    }
    #[inline]
    pub fn verify_aborts(&self) -> u64 {
        self.verify_aborts
    }
    #[inline]
    pub fn tool_probe_budget(&self) -> u16 {
        self.tool.tool_probe_budget
    }
    #[inline]
    pub fn tool_spontaneous_wins(&self) -> u64 {
        self.tool.tool_spontaneous_wins
    }
    #[inline]
    pub fn tool_probe_wins(&self) -> u64 {
        self.tool.tool_probe_wins
    }
    #[inline]
    pub fn tool_probe_steps(&self) -> u64 {
        self.tool.tool_probe_steps
    }
    #[inline]
    pub fn tool_probe_handbacks(&self) -> u64 {
        self.tool.tool_probe_handbacks
    }
    #[inline]
    pub fn tool_probe_aborts(&self) -> u64 {
        self.tool.tool_probe_aborts
    }
    #[inline]
    pub fn is_entity_chaotic(&self, entity_id: u32) -> bool {
        self.prev_entities
            .iter()
            .find(|p| p.id == entity_id)
            .is_some_and(TrackedPrev::is_chaotic)
    }
    #[inline]
    pub fn valence_auth(&self) -> f32 {
        self.valence_gate.authority()
    }
    #[inline]
    pub fn context_auth(&self) -> f32 {
        self.ctx_channel
            .as_ref()
            .map_or(0.0, ContextChannel::authority)
    }
    #[inline]
    pub fn context_retractions(&self) -> u64 {
        self.ctx_channel
            .as_ref()
            .map_or(0, ContextChannel::retractions)
    }
    #[inline]
    pub fn context_active_bits(&self) -> Option<Vec<u8>> {
        self.ctx_channel.as_ref().map(ContextChannel::active_bits)
    }
    #[inline]
    pub fn subgoal_auth(&self) -> f32 {
        self.subgoal.subgoal_gate.authority()
    }
    #[inline]
    pub fn subgoal_retractions(&self) -> u64 {
        self.subgoal
            .evt_ctx_gate
            .retractions
            .saturating_add(self.subgoal.subgoal_gate.retractions)
    }
    #[inline]
    pub fn tool_auth(&self) -> f32 {
        self.tool.tool_gate.authority()
    }
    #[inline]
    pub fn tool_retractions(&self) -> u64 {
        self.tool.tool_gate.retractions
    }
    #[inline]
    pub fn symbol_status(&self) -> Option<SymbolStatus> {
        self.symbol.as_ref().map(SymbolCortex::status)
    }
    #[inline]
    pub fn symbol_speaker_status(&self, speaker_id: u16) -> (f32, u64) {
        self.symbol
            .as_ref()
            .map_or((0.0, 0), |s| s.speaker_status(speaker_id))
    }
    #[inline]
    pub fn symbol_spam_auth(&self, speaker_id: u16) -> f32 {
        self.symbol
            .as_ref()
            .map_or(0.0, |s| s.spam_source_auth(speaker_id))
    }
    #[inline]
    pub fn query_symbol_directive(&self, sym: u16) -> (f32, f32) {
        self.symbol
            .as_ref()
            .map_or((0.0, 0.0), |s| s.query_directive(sym))
    }

    pub fn validate_symbol_call(&self, call: SymbolCall) -> Result<(), CoreError> {
        let Some(sym) = self.symbol.as_ref() else {
            return Err(CoreError::InvalidAction {
                action: call.primary,
                num_actions: 0,
            });
        };
        sym.validate_call(call)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn symbol(&self) -> Option<&SymbolCortex> {
        self.symbol.as_ref()
    }

    pub(super) fn plain_content_val(&self, content: &[u8]) -> (f32, f32) {
        let (v, c, _) = self.plain_content_val_stale(content);
        (v, c)
    }

    pub(super) fn plain_content_val_stale(&self, content: &[u8]) -> (f32, f32, f32) {
        let (ev, ec) = self.epi_plain.query_signed(content);
        let e_stale = self.epi_plain.query_staleness(content);
        if let Some(cx) = self.cortex.as_ref()
            && content.len() == cx.in_dim()
        {
            let (sv, sc, c_stale) = cx.predict(content);
            // Trust pattern-separated DG/CA3 episodic memory first; never let coarse cortical
            // overlap hallucinate strong valence onto never-experienced shapes (e.g. static walls).
            if ec < 0.05 {
                return (0.10 * sv, 0.10 * sc, c_stale);
            }
            let w = ec / (ec + 0.20 * sc + 1e-4);
            return (w * ev + (1.0 - w) * sv, ec.max(sc), e_stale);
        }
        (ev, ec, e_stale)
    }

    pub(super) fn entity_solid_prob(&self, content: &[u8]) -> f32 {
        let (sv, sc) = self
            .solid_mem
            .as_ref()
            .map_or((0.0, 0.0), |sm| sm.query_signed(content));
        if sc >= 0.15 && sv > 0.25 {
            (sv * sc).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Strictly read-only diagnostic projection of [`SymbolCortex`] state (never written back).
    pub fn query_symbol_readout(
        &self,
        entities: &[EntityObs],
    ) -> Result<Option<SymbolReadout>, CoreError> {
        let (c, r) = (
            usize::from(self.config.content_dim),
            usize::from(self.config.rel_dim),
        );
        for e in entities {
            val_bin_obs(&e.content, c)?;
            val_bin_obs(&e.rel, r)?;
        }
        let Some(sym) = self.symbol.as_ref() else {
            return Ok(None);
        };
        let pairs: Vec<(u32, &[u8])> = entities
            .iter()
            .map(|e| (e.id, e.content.as_slice()))
            .collect();
        Ok(Some(sym.query_readout(&pairs)))
    }
    #[inline]
    pub fn total_rel_retractions(&self) -> u64 {
        self.slots
            .iter()
            .flat_map(|s| s.rel_gates.iter().chain(s.proprio_gates.iter()))
            .map(|g| g.retractions)
            .sum()
    }

    fn validate_inputs(
        &self,
        entities: Option<&[EntityObs]>,
        context: Option<&[u8]>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
    ) -> Result<(), CoreError> {
        if let Some(a) = prev_action {
            val_act_id(a, self.config.num_actions)?;
        }
        if !utility.is_finite() {
            return Err(CoreError::NonFiniteScalar { field: "utility" });
        }
        if !effort.is_finite() {
            return Err(CoreError::NonFiniteScalar { field: "effort" });
        }
        if let Some(ctx) = context {
            let k = usize::from(self.config.context_dim);
            if k == 0 {
                return Err(CoreError::LengthMismatch {
                    expected: 0,
                    got: ctx.len(),
                });
            }
            val_bin_obs(ctx, k)?;
        }
        if let Some(ents) = entities {
            let (c, r) = (
                usize::from(self.config.content_dim),
                usize::from(self.config.rel_dim),
            );
            for e in ents {
                val_bin_obs(&e.content, c)?;
                val_bin_obs(&e.rel, r)?;
            }
        }
        Ok(())
    }

    pub fn clear_continuity(&mut self) {
        self.has_prev = false;
        self.prev_entities.clear();
        self.wm_plan.clear();
        self.wm_plan_ttl = 0;
        self.wm_inhibit.fill(0.0);
        self.wm_prev_state_hash = 0;
        self.wm_prev2_state_hash = 0;
        self.wm_prev_act = None;
        self.wm_explore_act = None;
        self.wm_explore_ttl = 0;
        if let Some(ch) = self.ctx_channel.as_mut() {
            ch.clear();
        }
        self.subgoal.clear_continuity();
        self.tool.clear_continuity();
        if let Some(sym) = self.symbol.as_mut() {
            sym.clear_continuity();
        }
    }

    /// Seed the event-gated context working memory without prematurely setting `has_prev = true`.
    pub fn seed_context(&mut self, context: &[u8]) -> Result<(), CoreError> {
        self.validate_inputs(None, Some(context), None, 0.0, 0.0)?;
        if let Some(ch) = self.ctx_channel.as_mut() {
            ch.step_context(context);
        }
        Ok(())
    }

    /// Seed the symbolic call working memory without prematurely setting `has_prev = true`.
    pub fn seed_symbol_call(&mut self, call: SymbolCall) -> Result<(), CoreError> {
        let Some(sym) = self.symbol.as_mut() else {
            return Err(CoreError::InvalidAction {
                action: call.primary,
                num_actions: 0,
            });
        };
        sym.seed_call(call)
    }

    pub fn reconnect(
        &mut self,
        entities: &[EntityObs],
        context: Option<&[u8]>,
    ) -> Result<(), CoreError> {
        self.reconnect_with_symbol(entities, context, None)
    }

    pub fn reconnect_with_symbol(
        &mut self,
        entities: &[EntityObs],
        context: Option<&[u8]>,
        symbol_call: Option<SymbolCall>,
    ) -> Result<(), CoreError> {
        self.validate_inputs(Some(entities), context, None, 0.0, 0.0)?;
        if let Some(call) = symbol_call {
            let Some(sym) = self.symbol.as_ref() else {
                return Err(CoreError::InvalidAction {
                    action: call.primary,
                    num_actions: 0,
                });
            };
            sym.validate_call(call)?;
        }
        self.clear_continuity();
        self.attach_opening_frame(entities, context, symbol_call);
        Ok(())
    }

    /// Attach the opening observation frame after continuity was cleared, without wiping
    /// context or symbol working memory that was already seeded during `reconnect`.
    fn attach_opening_frame(
        &mut self,
        entities: &[EntityObs],
        context: Option<&[u8]>,
        symbol_call: Option<SymbolCall>,
    ) {
        if let (Some(ch), Some(ctx)) = (self.ctx_channel.as_mut(), context) {
            ch.step_context(ctx);
        }
        let sal_ct = if self.symbol.is_some() {
            self.salient_entity_for_symbol(entities)
                .map(|e| e.content.clone())
        } else {
            None
        };
        if let Some(sym) = self.symbol.as_mut() {
            if let Some(call) = symbol_call {
                let _ = sym.seed_call(call);
            }
            if let Some(ct) = sal_ct {
                sym.record_salient_content(&ct);
            }
        }
        let r = usize::from(self.config.rel_dim);
        self.prev_entities = entities.iter().map(|e| TrackedPrev::fresh(e, r)).collect();
        self.has_prev = true;
    }

    fn salient_entity_for_symbol<'a>(&self, entities: &'a [EntityObs]) -> Option<&'a EntityObs> {
        if entities.is_empty() {
            return None;
        }
        if entities.len() == 1 {
            return (!self.is_entity_chaotic(entities[0].id)).then_some(&entities[0]);
        }
        entities
            .iter()
            .filter(|e| !self.is_entity_chaotic(e.id))
            .max_by(|a, b| {
                let sa = self.event_score(&a.rel) + self.predict_v(&a.rel);
                let sb = self.event_score(&b.rel) + self.predict_v(&b.rel);
                sa.total_cmp(&sb)
            })
    }

    /// Advance `RelGraph` by one physical step with strictly legal learner inputs.
    pub fn step(
        &mut self,
        entities: Option<&[EntityObs]>,
        context: Option<&[u8]>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
        learn: bool,
    ) -> Result<RelStepOut, CoreError> {
        self.step_with_proprio(entities, context, None, prev_action, utility, effort, learn)
    }

    /// Advance `RelGraph` by one physical step with optional proprioceptive self-change bits
    /// (competes action-conditioned motor prediction vs passive baseline strictly inside `MotorSlot`,
    /// completely isolated from `V(rel)` and `A(rel, a)` so previous actions never leak into state value!).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_proprio(
        &mut self,
        entities: Option<&[EntityObs]>,
        context: Option<&[u8]>,
        proprio: Option<&[u8]>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
        learn: bool,
    ) -> Result<RelStepOut, CoreError> {
        self.step_relational(
            entities,
            None,
            context,
            proprio,
            prev_action,
            utility,
            effort,
            learn,
        )
    }

    /// Advance `RelGraph` by one physical step with optional directed pairwise entity relations
    /// (`pairs: Option<&[PairRelObs]>`), optional external context, and optional proprioception.
    #[allow(clippy::too_many_arguments)]
    pub fn step_relational(
        &mut self,
        entities: Option<&[EntityObs]>,
        pairs: Option<&[PairRelObs]>,
        context: Option<&[u8]>,
        proprio: Option<&[u8]>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
        learn: bool,
    ) -> Result<RelStepOut, CoreError> {
        self.step_with_symbol(
            entities,
            pairs,
            context,
            proprio,
            None,
            prev_action,
            utility,
            effort,
            learn,
        )
    }

    /// Advance `RelGraph` by one physical step with full multimodal legal inputs, including an
    /// optional anonymous [`SymbolCall`] (zero oracle labels, zero shared weights).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_symbol(
        &mut self,
        entities: Option<&[EntityObs]>,
        pairs: Option<&[PairRelObs]>,
        context: Option<&[u8]>,
        proprio: Option<&[u8]>,
        symbol_call: Option<SymbolCall>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
        learn: bool,
    ) -> Result<RelStepOut, CoreError> {
        self.validate_inputs(entities, context, prev_action, utility, effort)?;
        if let Some(call) = symbol_call {
            let Some(sym) = self.symbol.as_ref() else {
                return Err(CoreError::InvalidAction {
                    action: call.primary,
                    num_actions: 0,
                });
            };
            sym.validate_call(call)?;
        }
        if let Some(ps) = pairs {
            let r = usize::from(self.config.rel_dim);
            for p in ps {
                val_bin_obs(&p.rel, r)?;
            }
        }
        if let Some(pr) = proprio {
            let pd = usize::from(self.config.proprio_dim);
            if pd == 0 {
                return Err(CoreError::LengthMismatch {
                    expected: 0,
                    got: pr.len(),
                });
            }
            val_bin_obs(pr, pd)?;
        }
        self.tick = self.tick.saturating_add(1);
        self.slot_switch_cd = self.slot_switch_cd.saturating_sub(1);
        let Some(ents) = entities else {
            self.clear_continuity();
            return Ok(RelStepOut {
                tick: self.tick,
                transition_valid: false,
                action_transition_valid: false,
                motor_slot: self.active_slot,
                motor_slots_total: self.slots.len(),
                rel_max_auth: self.rel_max_auth(),
                valence_auth: self.valence_gate.authority(),
                context_auth: self.context_auth(),
                high_conf_error: false,
                rel_retracted: false,
            });
        };
        if utility > 0.0 {
            self.ticks_since_pos = 0;
        } else {
            self.ticks_since_pos = self.ticks_since_pos.saturating_add(1);
        }
        if !self.has_prev {
            self.attach_opening_frame(ents, context, symbol_call);
            if let Some(ps) = pairs {
                self.tool.prev_pairs = ps.to_vec();
            }
            return Ok(RelStepOut {
                tick: self.tick,
                transition_valid: false,
                action_transition_valid: false,
                motor_slot: self.active_slot,
                motor_slots_total: self.slots.len(),
                rel_max_auth: self.rel_max_auth(),
                valence_auth: self.valence_gate.authority(),
                context_auth: self.context_auth(),
                high_conf_error: false,
                rel_retracted: false,
            });
        }

        let (r, na, mode, ed) = (
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
            self.config.mode,
            self.config.use_event_driven,
        );
        let atv = prev_action.is_some();
        let mut hce = false;
        let mut rel_retracted = false;

        // 1. Update background relation stats and match `prev_entities -> ents` by transient handle `id`.
        let mut matched: Vec<(usize, usize)> = Vec::new();
        let mut vanished: Vec<usize> = Vec::new();
        for (pi, pe) in self.prev_entities.iter().enumerate() {
            if let Some(ci) = ents.iter().position(|e| e.id == pe.id) {
                matched.push((pi, ci));
            } else {
                vanished.push(pi);
            }
        }
        if learn && utility == 0.0 {
            for e in ents {
                for (bg, &b) in self.bg_rel.iter_mut().zip(&e.rel) {
                    *bg = (1.0 - BG_ALPHA) * *bg + BG_ALPHA * f32::from(b);
                }
            }
        }

        let cur_state_hash_pre = self.entities_state_hash(ents);
        let self_stalled_pre = if let Some(a) = prev_action
            && utility == 0.0
            && vanished.is_empty()
        {
            let ai = usize::from(a);
            let pd = usize::from(self.config.proprio_dim);
            let slot = &self.slots[self.active_slot];
            if pd > 0 {
                let exp_move = slot.w_proprio[ai * pd..(ai + 1) * pd]
                    .iter()
                    .any(|&w| w >= 0.72);
                exp_move && proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0))
            } else {
                let exp_move = slot.act_moved_cnt[ai] >= 2;
                let any_non_chaotic = matched
                    .iter()
                    .any(|&(pi, _)| !self.prev_entities[pi].is_chaotic());
                let all_unchanged = !matched.is_empty()
                    && matched
                        .iter()
                        .filter(|&&(pi, _)| {
                            !any_non_chaotic || !self.prev_entities[pi].is_chaotic()
                        })
                        .all(|&(pi, ci)| self.prev_entities[pi].rel == ents[ci].rel);
                // Repeated identical state hash under the SAME executed action (`3` frames)
                // catches outer-border stalls even when every entity sits in a coarse `d >= 5` bin.
                let same_act_stuck = self.wm_prev_act == Some(a)
                    && cur_state_hash_pre != 0
                    && cur_state_hash_pre == self.wm_prev_state_hash
                    && cur_state_hash_pre == self.wm_prev2_state_hash;
                // Only filter coarse peripheral bins (`d >= 5`) when `wm_evt` is active or every
                // entity sits far from contact (`ev < 0.20 && V < 0.35`); nearby entities (`d <= 3`)
                // always report immediate 1-step wall stalls cleanly (preserving `RG6a` detours).
                let any_expected_change = same_act_stuck
                    || slot.rel_only_auth() < 0.25
                    || matched.iter().any(|&(pi, _)| {
                        let pe = &self.prev_entities[pi];
                        if any_non_chaotic && pe.is_chaotic() {
                            return false;
                        }
                        let close_enough = if self.subgoal.wm_evt.is_active() {
                            (self.has_contact_peak_bits(&pe.rel)
                                && self.event_score(&pe.rel) >= 0.30)
                                || self.predict_v(&pe.rel) >= 0.78
                        } else {
                            self.event_score(&pe.rel) >= 0.20 || self.predict_v(&pe.rel) >= 0.35
                        };
                        if close_enough {
                            return true;
                        }
                        let act_s = slot.encode_sep(&pe.rel, ai, r, mode, ed);
                        let pr = slot.predict_rel_from(&act_s, &pe.rel, ai, r);
                        pr.iter()
                            .zip(&pe.rel)
                            .any(|(&p, &b)| (p >= 0.5) != (b == 1) && (2.0 * p - 1.0).abs() >= 0.35)
                    });
                exp_move && all_unchanged && any_expected_change
            }
        } else {
            false
        };
        let proprio_moved_pre = proprio.is_some_and(|pr| pr.iter().any(|&b| b != 0));
        let tool_info = if let Some(ps) = pairs {
            self.update_indirect_tool_step(
                ents,
                ps,
                &matched,
                prev_action,
                self_stalled_pre,
                proprio_moved_pre,
                utility,
                learn,
            )
        } else {
            indirect::ToolStepInfo {
                pushed_tool_id: None,
                pushed_tool_prev_idx: None,
                any_tool_hce: false,
            }
        };
        hce |= tool_info.any_tool_hce;

        // 2. Utility & Content / Event-Relation / Symbol learning.
        if utility != 0.0
            && let Some(sym) = self.symbol.as_mut()
        {
            hce |= sym.observe_comm_action_outcome(self.tick, prev_action, utility, learn);
        }
        if utility == 0.0 && learn && self.symbol.is_some() {
            if let Some(call) = symbol_call
                && ents.len() == 1
                && !self.is_entity_chaotic(ents[0].id)
                && let Some(sym) = self.symbol.as_mut()
            {
                // Fresh incoming call on tick `t` co-occurs with current unambiguous entity `ents[0]`.
                let sym_ref = call.secondary.unwrap_or(call.primary);
                sym.observe_grounding_event(
                    self.tick,
                    call.speaker_id,
                    sym_ref,
                    &ents[0].content,
                    true,
                );
            } else if !vanished.is_empty() {
                // Vanishing contact during `t-1 -> t` pairs strictly with prior `wm_call` (never a new tick-`t` scene call).
                if let Some(pi) = vanished.iter().copied().max_by(|&a, &b| {
                    self.event_score(&self.prev_entities[a].rel)
                        .total_cmp(&self.event_score(&self.prev_entities[b].rel))
                        .then_with(|| self.prev_entities[a].age.cmp(&self.prev_entities[b].age))
                }) && !self.prev_entities[pi].is_chaotic()
                {
                    let pe_ct = self.prev_entities[pi].content.clone();
                    if let Some(sym) = self.symbol.as_mut()
                        && let Some(call) = sym.active_call()
                    {
                        let sym_ref = call.secondary.unwrap_or(call.primary);
                        sym.observe_grounding_event(
                            self.tick,
                            call.speaker_id,
                            sym_ref,
                            &pe_ct,
                            true,
                        );
                    }
                }
            }
        }
        let mut is_vanish_pickup_event = false;
        let mut attributed_prev_idx: Option<usize> = None;
        let indirect_u_hce = self.try_indirect_utility_attribution(
            ents,
            &vanished,
            prev_action,
            utility,
            &tool_info,
            learn,
        );
        if let Some(ihce) = indirect_u_hce {
            hce |= ihce;
        } else if utility != 0.0 {
            let vanished_hit = if !vanished.is_empty() {
                vanished.iter().copied().max_by(|&a, &b| {
                    let (ea, eb) = (
                        self.event_score(&self.prev_entities[a].rel),
                        self.event_score(&self.prev_entities[b].rel),
                    );
                    let (ha, hb) = (ea > 0.15, eb > 0.15);
                    ha.cmp(&hb)
                        .then_with(|| ea.total_cmp(&eb))
                        .then_with(|| self.prev_entities[a].age.cmp(&self.prev_entities[b].age))
                })
            } else {
                None
            };
            // In pixel arenas where a consumed stationary target (e.g. a respawned Door) re-appears
            // close enough to keep the same visual track ID, detect its sudden respawn jump at contact!
            let jumped_contact_hit = if vanished_hit.is_none()
                && self.config.use_subgoal
                && self.subgoal.wm_evt.is_active()
                && !self.has_signed_mode()
            {
                matched
                    .iter()
                    .copied()
                    .filter(|&(pi, ci)| {
                        let pe = &self.prev_entities[pi];
                        if pe.is_chaotic() || pe.passive_clk > 2 {
                            return false;
                        }
                        let ham = pe
                            .rel
                            .iter()
                            .zip(&ents[ci].rel)
                            .filter(|&(&x, &y)| x != y)
                            .count();
                        let ev0 = self.event_score(&pe.rel);
                        let ev1 = self.event_score(&ents[ci].rel);
                        ham >= 3
                            || (ev0 >= 0.35 && ev1 + 0.15 < ev0)
                            || (self.subgoal.wm_evt.is_active()
                                && self.entity_solid_prob(&pe.content) >= 0.25
                                && pe.rel != ents[ci].rel)
                    })
                    .max_by(|&(pi1, _), &(pi2, _)| {
                        let s1 = self.event_score(&self.prev_entities[pi1].rel)
                            + self.predict_v(&self.prev_entities[pi1].rel);
                        let s2 = self.event_score(&self.prev_entities[pi2].rel)
                            + self.predict_v(&self.prev_entities[pi2].rel);
                        s1.total_cmp(&s2)
                    })
                    .map(|(pi, _)| pi)
            } else {
                None
            };
            let target_pi = vanished_hit.or(jumped_contact_hit).or_else(|| {
                // Non-vanishing contact (e.g. Pong ball bounce): pick the active/moving entity.
                self.prev_entities
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| {
                        a.moved_recently
                            .cmp(&b.moved_recently)
                            .then_with(|| {
                                self.signed_event_score(&a.rel)
                                    .abs()
                                    .total_cmp(&self.signed_event_score(&b.rel).abs())
                            })
                            .then_with(|| a.age.cmp(&b.age))
                    })
                    .map(|(i, _)| i)
            });
            attributed_prev_idx = target_pi;

            if let Some(pi) = target_pi {
                let pe_content = self.prev_entities[pi].content.clone();
                let pe_rel = self.prev_entities[pi].rel.clone();
                // Distinguish genuine multi-entity item pickup/respawn (`vanished_hit || jumped_contact_hit`)
                // from non-vanishing bounce OR transient single-entity contact merge (`ents.is_empty()`).
                let is_vanished =
                    (vanished_hit.is_some() || jumped_contact_hit.is_some()) && !ents.is_empty();
                is_vanish_pickup_event = is_vanished;
                let (plain_pre, plain_conf) = self.plain_content_val(&pe_content);

                let (sg_hce, suppress_plain_overwrite) = if is_vanished {
                    self.update_subgoal_on_utility(&pe_content, plain_pre, utility, learn)
                } else {
                    (false, false)
                };
                hce |= sg_hce;

                // External context and symbol channels update independently of M1 `suppress_plain_overwrite`
                // and leave `epi_plain` unsuppressed so unconditional `plain_pre` remains an honest H0 baseline.
                if is_vanished && let Some(ch) = self.ctx_channel.as_mut() {
                    hce |= ch.observe_outcome(self.tick, &pe_content, plain_pre, utility, learn);
                }
                if is_vanished && let Some(sym) = self.symbol.as_mut() {
                    let (sym_hce, _) =
                        sym.observe_call_outcome(self.tick, &pe_content, plain_pre, utility, learn);
                    hce |= sym_hce;
                }

                // Unconditional plain content valence strictly belongs to vanishing-contact events
                // when not suppressed by an endogenous precondition (M1).
                if is_vanished && !suppress_plain_overwrite {
                    if learn {
                        let u_cl = utility.clamp(-1.0, 1.0);
                        let err_m = ((plain_pre - u_cl).powi(2) * 0.5).min(1.0);
                        let err_null = (u_cl * u_cl * 0.5).min(1.0);
                        let wrong_p =
                            plain_conf >= 0.45 && plain_pre.abs() >= 0.25 && plain_pre * u_cl < 0.0;
                        if plain_conf >= 0.20 {
                            self.valence_gate.observe(
                                self.tick,
                                err_m,
                                err_null,
                                plain_conf,
                                wrong_p,
                                Some(f64::from(err_m)),
                            );
                        } else {
                            self.valence_gate.observe_uncomparable(
                                plain_conf,
                                wrong_p,
                                Some(f64::from(err_m)),
                            );
                        }
                        let (_, _, e_hce) = self.epi_plain.write_signed(&pe_content, u_cl);
                        hce |= e_hce;
                        if let Some(cx) = self.cortex.as_mut()
                            && pe_content.len() == cx.in_dim()
                        {
                            let (_, _, c_hce) = cx.update(&pe_content, u_cl);
                            hce |= c_hce;
                        }
                    } else if plain_conf >= 0.45
                        && plain_pre.abs() >= 0.25
                        && plain_pre * utility < 0.0
                    {
                        hce = true;
                    }
                }

                if learn {
                    let u_cl = utility.clamp(-1.0, 1.0);
                    if is_vanished {
                        if !suppress_plain_overwrite && let Some(sm) = self.solid_mem.as_mut() {
                            sm.write_signed(&pe_content, -1.0);
                        }
                        self.vanish_events = self.vanish_events.saturating_add(1);
                        if u_cl > 0.0 {
                            self.vanish_pos_events = self.vanish_pos_events.saturating_add(1);
                        }
                        let a = if self.vanish_events == 1 {
                            1.0
                        } else {
                            EV_ALPHA
                        };
                        for (dst, &b) in self.vanish_rel.iter_mut().zip(&pe_rel) {
                            *dst = (1.0 - a) * *dst + a * f32::from(b);
                        }
                        // Also record negative vanish relation (e.g. Pong miss) so the very first
                        // non-vanishing positive interaction (bounce) unlocks signed relation contrast.
                        if u_cl < 0.0 {
                            self.neg_events = self.neg_events.saturating_add(1);
                            let a_neg = (1.0 / self.neg_events as f32).max(EV_ALPHA);
                            for (dst, &b) in self.neg_rel.iter_mut().zip(&pe_rel) {
                                *dst = (1.0 - a_neg) * *dst + a_neg * f32::from(b);
                            }
                        }
                    } else if u_cl > 0.0 {
                        self.pos_events = self.pos_events.saturating_add(1);
                        let a = (1.0 / self.pos_events as f32).max(EV_ALPHA);
                        for (dst, &b) in self.pos_rel.iter_mut().zip(&pe_rel) {
                            *dst = (1.0 - a) * *dst + a * f32::from(b);
                        }
                    } else if u_cl < 0.0 {
                        self.neg_events = self.neg_events.saturating_add(1);
                        let a = (1.0 / self.neg_events as f32).max(EV_ALPHA);
                        for (dst, &b) in self.neg_rel.iter_mut().zip(&pe_rel) {
                            *dst = (1.0 - a) * *dst + a * f32::from(b);
                        }
                    }
                }
            }
        }

        // 3. Structure pathway learning: action-independent `V(rel)` + `H_world` (always on `learn`),
        //    and action-conditioned `H_act / A_event / A_signed` (strictly when `prev_action = Some(a)`!).
        if learn {
            // 3a. Terminal eligibility-trace update for action-independent state proximity critic `V(rel)` / `V_signed(rel)`.
            if let Some(pi) = attributed_prev_idx {
                let pe_rel = self.prev_entities[pi].rel.clone();
                let pe_v_elig = self.prev_entities[pi].v_elig.clone();
                let v0 = self.encode_v(&pe_rel);
                let mut v_chain: Vec<Vec<(usize, f32)>> = Vec::with_capacity(pe_v_elig.len() + 1);
                if !v0.is_empty() {
                    v_chain.push(v0);
                }
                for sp in pe_v_elig.iter().rev() {
                    if !sp.is_empty() {
                        v_chain.push(sp.clone());
                    }
                }
                let (mut disc, mut lam) = (1.0f32, 1.0f32);
                for spikes in &v_chain {
                    let norm = spikes.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                    if is_vanish_pickup_event {
                        let pred = self.predict_v_from(spikes);
                        let step = (LR_V * 1.4 * lam / norm) * (disc - pred);
                        for &(j, v) in spikes {
                            self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5);
                        }
                    }
                    disc *= SUCC_GAMMA;
                    lam *= ELIG_LAMBDA;
                }
                // `w_lin_vs` is maintained strictly by balanced Bellman TD-0 from emergent `pos_rel - neg_rel`
                // contrast below (avoiding uncontrasted hit-only sweeps that flatten shared axis bits like `dy < 0`).
            }

            // 3b. Action-conditioned terminal advantage credit (strictly on actually-executed actions!).
            if let Some(a) = prev_action {
                let ai = usize::from(a);
                self.action_updates = self.action_updates.saturating_add(1);
                self.act_effort[ai] = 0.85 * self.act_effort[ai] + 0.15 * effort.max(0.0);
                if let Some(pi) = attributed_prev_idx
                    && is_vanish_pickup_event
                {
                    let pe_rel = self.prev_entities[pi].rel.clone();
                    let slot = &mut self.slots[self.active_slot];
                    let act_v = slot.encode_val(&pe_rel, ai, r, mode, ed);
                    if !act_v.is_empty() {
                        let norm = act_v.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        // Exact action that produced the vanishing contact gets strong positive advantage `+1.0`!
                        let row = ai * H_ACT;
                        let hid = act_v
                            .iter()
                            .map(|&(j, v)| slot.w_out_succ[row + j] * v)
                            .sum::<f32>()
                            .clamp(-1.0, 1.0);
                        let step = (LR_ADV * 1.5 / norm) * (1.0 - hid);
                        for &(j, v) in &act_v {
                            slot.w_out_succ[row + j] =
                                (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                        }
                        MotorSlot::update_lin(
                            &mut slot.w_lin_adv,
                            &pe_rel,
                            ai,
                            na,
                            r,
                            1.0,
                            LR_LIN * 1.4,
                        );
                    }
                }
            }
            // Signed action advantage `A_signed` is learned strictly from balanced potential progress
            // `ΔV_signed = V_signed(cur) - V_signed(prev)` below (avoiding late-arrival miss penalties
            // punishing the correct approach direction on imbalanced hit/miss tasks like Pong).

            // 3c. Evaluate continuous matched entities (`prev_e.id == cur_e.id`):
            //     Update `V(rel)`, `H_world`, `H_act`, and zero-mean `ΔV` action advantage `A(rel, a)`!
            let mut slot_loss_sum = 0.0f32;
            let mut slot_loss_n = 0u32;
            let prev_rets: Vec<u64> = self.slots[self.active_slot]
                .rel_gates
                .iter()
                .map(|g| g.retractions)
                .collect();
            // Pre-step multi-step detour continuation check (strictly when adjacent to a known solid
            // obstacle, no existing WM commitment, and an executed action is advancing cleanly).
            let mut candidate_wm_suffix: Vec<u16> = Vec::new();
            if let Some(a) = prev_action
                && utility == 0.0
                && self.config.use_multistep_block
                && !self.has_signed_mode()
                && self.wm_plan.is_empty()
                && self.prev_entities.iter().any(|p| {
                    self.entity_solid_prob(&p.content) >= 0.25 && self.event_score(&p.rel) >= 0.30
                })
            {
                let pre_ents: Vec<EntityObs> = self
                    .prev_entities
                    .iter()
                    .map(|p| EntityObs {
                        id: p.id,
                        content: p.content.clone(),
                        rel: p.rel.clone(),
                    })
                    .collect();
                if let Ok(Some((pl, suf))) = self.query_plan_with_suffix(&pre_ents, false)
                    && pl.best_action == a
                    && !suf.is_empty()
                {
                    candidate_wm_suffix = suf;
                }
            }
            let mut matched_v_spikes: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            let mut matched_err_e: Vec<(usize, f32)> = Vec::new();
            let self_stalled = self_stalled_pre;
            let (blocked_by_entity, stall_hce) =
                self.update_solid_blocking_step(ents, &matched, prev_action, self_stalled);
            hce |= stall_hce;
            // Update working-memory path commitment (`wm_plan`) & motor inhibition of return (`wm_inhibit`).
            let cur_state_hash = self.entities_state_hash(ents);
            if utility != 0.0 {
                self.wm_plan.clear();
                self.wm_plan_ttl = 0;
                self.wm_inhibit.fill(0.0);
                self.wm_prev_state_hash = cur_state_hash;
                self.wm_prev2_state_hash = 0;
                self.wm_prev_act = None;
                self.wm_explore_act = None;
                self.wm_explore_ttl = 0;
            } else if let Some(a) = prev_action {
                let ai = usize::from(a);
                for x in &mut self.wm_inhibit {
                    *x *= 0.45;
                }
                if self_stalled {
                    if self.config.use_multistep_block {
                        self.wm_inhibit[ai] = (self.wm_inhibit[ai] + 0.85).min(1.50);
                    }
                    self.wm_plan.clear();
                    self.wm_plan_ttl = 0;
                    self.wm_explore_act = None;
                    self.wm_explore_ttl = 0;
                } else {
                    if !self.has_signed_mode() && self.vanish_events == 0 {
                        if self.wm_explore_act == Some(a) && self.wm_explore_ttl > 0 {
                            self.wm_explore_ttl = self.wm_explore_ttl.saturating_sub(1);
                            if self.wm_explore_ttl == 0 {
                                self.wm_explore_act = None;
                            }
                        } else if self.wm_explore_ttl == 0 {
                            self.wm_explore_act = Some(a);
                            self.wm_explore_ttl = 2;
                        }
                    } else {
                        self.wm_explore_act = None;
                        self.wm_explore_ttl = 0;
                    }
                    if !self.wm_plan.is_empty() {
                        if self.wm_plan[0] == a {
                            self.wm_plan.remove(0);
                            self.wm_plan_ttl = if self.wm_plan.is_empty() { 0 } else { 3 };
                        } else {
                            self.wm_plan.clear();
                            self.wm_plan_ttl = 0;
                        }
                    } else if !candidate_wm_suffix.is_empty() {
                        self.wm_plan = candidate_wm_suffix;
                        self.wm_plan_ttl = 3;
                    } else {
                        self.wm_plan_ttl = self.wm_plan_ttl.saturating_sub(1);
                    }
                    if !self.has_signed_mode()
                        && cur_state_hash != 0
                        && cur_state_hash == self.wm_prev2_state_hash
                        && cur_state_hash != self.wm_prev_state_hash
                        && let Some(pa0) = self.wm_prev_act
                    {
                        let p0 = usize::from(pa0);
                        self.wm_inhibit[p0] = (self.wm_inhibit[p0] + 0.65).min(1.50);
                    }
                }
                self.wm_prev2_state_hash = self.wm_prev_state_hash;
                self.wm_prev_state_hash = cur_state_hash;
                self.wm_prev_act = Some(a);
            }
            let proprio_moved = proprio.is_some_and(|pr| pr.iter().any(|&b| b != 0));
            let passive_step = !proprio_moved
                && (prev_action.is_none()
                    || self_stalled
                    || prev_action.is_some_and(|a| {
                        self.slots[self.active_slot].is_passive_action(usize::from(a))
                    })
                    || proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0)));
            let pass_m_step: Vec<bool> = (0..na)
                .map(|a| self.slots[self.active_slot].is_passive_action(a))
                .collect();
            let ctrl_w_step: Vec<f32> = if self.has_signed_mode() {
                (0..r).map(|k| self.ctrl_weight(k)).collect()
            } else {
                Vec::new()
            };
            let signed_w_step: Vec<f32> = if self.has_signed_mode() {
                self.signed_rel_weights()
            } else {
                Vec::new()
            };
            for &(pi, ci) in &matched {
                let pe_rel = self.prev_entities[pi].rel.clone();
                let pe_prev_rel = self.prev_entities[pi].prev_rel.clone();
                let pe_has_prev = self.prev_entities[pi].has_prev_rel;
                let pe_bwd = self.prev_entities[pi].bwd_mask.clone();
                let is_chaotic = self.prev_entities[pi].is_chaotic();
                let cur_rel = &ents[ci].rel;
                let hamming = pe_rel
                    .iter()
                    .zip(cur_rel)
                    .filter(|&(&x, &y)| x != y)
                    .count();
                let jumped = utility != 0.0 || hamming > 10;
                let (pw_best, pw_hist, w_act) =
                    self.predict_world(&pe_prev_rel, &pe_rel, pe_has_prev);
                // Quarantine confirmed chaotic Noisy-TV distractors from corrupting motor/world models
                // while still tracking residual error so recovery remains possible if chaos ceases.
                if is_chaotic {
                    let mse_w: f32 = cur_rel
                        .iter()
                        .enumerate()
                        .take(r)
                        .map(|(k, &b)| (pw_best[k] - f32::from(b)).powi(2))
                        .sum::<f32>()
                        / r.max(1) as f32;
                    matched_err_e.push((ci, mse_w));
                    continue;
                }
                if tool_info.pushed_tool_id == Some(ents[ci].id) {
                    continue;
                }
                let v_act_prev = self.encode_v(&pe_rel);
                let v_act_cur = self.encode_v(cur_rel);
                let v_prev = self.predict_v_from(&v_act_prev);
                let v_cur = self.predict_v_from(&v_act_cur);
                let vs_prev = self.predict_vs_lin(&pe_rel);
                let vs_cur = self.predict_vs_lin(cur_rel);
                if !v_act_prev.is_empty() {
                    matched_v_spikes.push((ci, v_act_prev.clone()));
                }
                if passive_step && !jumped && cur_rel.as_slice() != pe_rel.as_slice() {
                    let slot_p = &mut self.slots[self.active_slot];
                    if slot_p.pas_bit_flip_ema.len() == r {
                        for k in 0..r {
                            slot_p.pas_bit_flip_ema[k] = 0.96 * slot_p.pas_bit_flip_ema[k]
                                + 0.04 * f32::from(u8::from(cur_rel[k] != pe_rel[k]));
                        }
                    }
                    let (off_m, on_m) = Self::bit_diff_masks(&pe_rel, cur_rel, r);
                    if off_m != 0 && on_m != 0 {
                        self.update_exit(&pe_rel, cur_rel, off_m, &pe_bwd);
                    }
                }
                if let Some(a) = prev_action {
                    let ai = usize::from(a);
                    let slot = &mut self.slots[self.active_slot];
                    slot.last_used_tick = self.tick;
                    slot.updates = slot.updates.saturating_add(1);
                    let diff_frac = cur_rel
                        .iter()
                        .zip(&pe_rel)
                        .filter(|&(&x, &y)| x != y)
                        .count() as f32
                        / r.max(1) as f32;
                    if !self_stalled {
                        slot.act_change_ema[ai] = 0.90 * slot.act_change_ema[ai] + 0.10 * diff_frac;
                        slot.act_change_n[ai] = slot.act_change_n[ai].saturating_add(1);
                        if diff_frac > 0.0 {
                            slot.act_moved_cnt[ai] = slot.act_moved_cnt[ai].saturating_add(1);
                        }
                        if !pass_m_step[ai]
                            && !jumped
                            && cur_rel.as_slice() != pe_rel.as_slice()
                            && slot.act_bit_flip_ema.len() == r
                        {
                            slot.act_bit_samples = slot.act_bit_samples.saturating_add(1);
                            for k in 0..r {
                                slot.act_bit_flip_ema[k] = 0.96 * slot.act_bit_flip_ema[k]
                                    + 0.04 * f32::from(u8::from(cur_rel[k] != pe_rel[k]));
                            }
                        }
                    }
                    let act_sep = slot.encode_sep(&pe_rel, ai, r, mode, ed);
                    let act_val = slot.encode_val(&pe_rel, ai, r, mode, ed);
                    let pa_pred = slot.predict_rel_from(&act_sep, &pe_rel, ai, r);
                    let mut mse_a = 0.0f32;
                    let mut mse_w = 0.0f32;
                    // Repeated identical stalled frames (or solid obstacle stalls) must not accumulate
                    // spurious remap losses or corrupt free-space `H_act` transition dynamics.
                    let repeated_stall = self_stalled
                        || (cur_rel.as_slice() == pe_rel.as_slice()
                            && pe_has_prev
                            && pe_rel == pe_prev_rel);
                    for k in 0..r {
                        let y = f32::from(cur_rel[k]);
                        mse_a += (pa_pred[k] - y).powi(2);
                        mse_w += (pw_best[k] - y).powi(2);
                        let ea = brier_scaled(pa_pred[k], y);
                        let ew = brier_scaled(pw_best[k], y);
                        let conf = (2.0 * pa_pred[k] - 1.0).abs();
                        let wrong = (pa_pred[k] >= 0.5) != (cur_rel[k] == 1);
                        if !repeated_stall {
                            if slot.ever_mature[k] {
                                slot_loss_sum += (pa_pred[k] - y).powi(2);
                                slot_loss_n += 1;
                            }
                            slot.rel_gates[k].observe(
                                self.tick,
                                ea,
                                ew,
                                conf,
                                wrong,
                                Some(f64::from((pa_pred[k] - y).powi(2))),
                            );
                            if slot.rel_gates[k].authority() >= 0.50 {
                                slot.ever_mature[k] = true;
                            }
                        }
                    }
                    matched_err_e.push((ci, mse_a.min(mse_w) / r.max(1) as f32));
                    // Update `H_act` relation transition weights (pattern-separated assembly) on clean non-stalled moves.
                    // Metaplasticity: fast acquisition (`0.75`) on fresh/immature slots, consolidated slow drift (`0.25`)
                    // once mature so silent motor remaps produce crisp falsification instead of in-place smearing!
                    if !act_sep.is_empty() && !self_stalled {
                        let consolidated = slot.peak_max_auth >= 0.65
                            && slot.updates >= 80
                            && (self.config.proprio_dim == 0 || slot.total_act_visits() >= 45);
                        let lr_rel = if consolidated { 0.25 } else { LR_ACT_REL };
                        let norm = act_sep.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        let ab = ai * r * H_ACT;
                        for (k, &ck) in cur_rel.iter().enumerate().take(r) {
                            let step = (lr_rel / norm) * (f32::from(ck) - pa_pred[k]);
                            let row = ab + k * H_ACT;
                            for &(j, v) in &act_sep {
                                slot.w_out_rel[row + j] =
                                    (slot.w_out_rel[row + j] + step * v).clamp(-1.5, 1.5);
                            }
                        }
                        slot.update_rel_lin(&pe_rel, cur_rel, ai, r, 0.25);
                    }
                    // Zero-mean potential-based action advantage `A(rel, a)` from `ΔV = V(cur) - V(prev)`!
                    // Solid entity stalls (`blocked_by_entity`) are handled cleanly by `w_out_block` without
                    // corrupting free-space `w_lin_adv`; invisible outer-border stalls gently clear local `w_out_succ`.
                    if !act_val.is_empty() && !blocked_by_entity {
                        let norm = act_val.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        if self.vanish_events > 0 {
                            let dv = v_cur - v_prev;
                            let row = ai * H_ACT;
                            let hid = act_val
                                .iter()
                                .map(|&(j, v)| slot.w_out_succ[row + j] * v)
                                .sum::<f32>()
                                .clamp(-1.0, 1.0);
                            if !self_stalled && dv.abs() > 0.012 {
                                let is_fresh = slot.updates < 120
                                    || (self.config.proprio_dim > 0
                                        && slot.total_act_visits() < 45);
                                let fresh_mul = if is_fresh { 1.6 } else { 1.0 };
                                let tgt_adv = (dv * 9.0).clamp(-1.0, 1.0);
                                let step = (LR_ADV * fresh_mul / norm) * (tgt_adv - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_succ[row + j] =
                                        (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                                MotorSlot::update_lin(
                                    &mut slot.w_lin_adv,
                                    &pe_rel,
                                    ai,
                                    na,
                                    r,
                                    tgt_adv,
                                    LR_LIN * fresh_mul,
                                );
                            } else if self_stalled {
                                let step = (LR_ADV * 0.25 / norm) * (0.0 - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_succ[row + j] =
                                        (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                            }
                        }
                        if !self_stalled
                            && !pass_m_step[ai]
                            && self.pos_events >= 1
                            && self.pos_events > self.vanish_pos_events
                            && self.neg_events >= 1
                        {
                            let dvs = vs_cur - vs_prev;
                            if dvs.abs() > 0.010 {
                                slot.sign_updates = slot.sign_updates.saturating_add(1);
                                let tgt_s = (dvs * 8.0).clamp(-1.0, 1.0);
                                let active_m: Vec<bool> = pass_m_step.iter().map(|&p| !p).collect();
                                MotorSlot::update_lin_ctrl(
                                    &mut slot.w_lin_sign,
                                    &pe_rel,
                                    &ctrl_w_step,
                                    &signed_w_step,
                                    &active_m,
                                    ai,
                                    r,
                                    tgt_s,
                                    0.25,
                                );
                            }
                        }
                    }
                } else {
                    let mse_w: f32 = cur_rel
                        .iter()
                        .enumerate()
                        .take(r)
                        .map(|(k, &b)| (pw_best[k] - f32::from(b)).powi(2))
                        .sum::<f32>()
                        / r.max(1) as f32;
                    matched_err_e.push((ci, mse_w));
                }
                // Gentle TD-0 maintenance on action-independent `V(rel)` (skips stationary/stalled
                // self-loops while preserving contact anchoring at `ev_cur >= 0.55`) and `V_signed(rel)`
                // (strictly gated on controllable-subspace motion `ctrl_moved` or contact anchoring).
                if !v_act_prev.is_empty() {
                    let norm = v_act_prev
                        .iter()
                        .map(|&(_, v)| v * v)
                        .sum::<f32>()
                        .max(1e-6);
                    if self.vanish_events > 0 {
                        let ev_cur = self.event_score(cur_rel);
                        if ev_cur >= 0.55 || (!self_stalled && cur_rel != pe_rel.as_slice()) {
                            let tgt = SUCC_GAMMA
                                * v_cur.max(if ev_cur >= 0.55 { 0.85 * ev_cur } else { 0.0 });
                            let step = (LR_V * 0.16 / norm) * (tgt - v_prev);
                            for &(j, v) in &v_act_prev {
                                self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5);
                            }
                        }
                    }
                    if self.has_signed_mode() {
                        // Anchor noise-free additive LMS `w_lin_vs` on continuous unimodal `signed_event_score`
                        // + Bellman propagation `SUCC_GAMMA * vs_cur` strictly across genuine transitions
                        // in the controllable subspace (never self-loop `V <- γ V` when only autonomous
                        // uncontrollable channels such as ball height `uy` moved!).
                        let sg_prev = self.signed_event_score(&pe_rel);
                        let sg_cur = self.signed_event_score(cur_rel);
                        let ctrl_moved = (0..r).any(|k| {
                            ctrl_w_step.get(k).copied().unwrap_or(0.0) > 0.10
                                && cur_rel[k] != pe_rel[k]
                        });
                        if sg_prev >= 0.20 || (!self_stalled && ctrl_moved) {
                            let tgt = sg_prev
                                .max(0.0)
                                .max(SUCC_GAMMA * vs_cur.max(sg_cur.max(0.0)))
                                .clamp(0.0, 1.0);
                            let norm_cw: f32 = pe_rel
                                .iter()
                                .enumerate()
                                .take(r)
                                .filter(|&(_, &b)| b != 0)
                                .map(|(k, _)| {
                                    let c = self.ctrl_weight(k);
                                    if c > 0.10 { c * c } else { 0.0 }
                                })
                                .sum();
                            if norm_cw > 1e-4 {
                                let step = (0.30 / norm_cw) * (tgt - vs_prev);
                                for (k, &b) in pe_rel.iter().enumerate().take(r) {
                                    if b != 0 {
                                        let cw = self.ctrl_weight(k);
                                        if cw > 0.10 {
                                            self.w_lin_vs[k] =
                                                (self.w_lin_vs[k] + step * cw).clamp(-1.0, 1.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                self.update_world(&pe_rel, cur_rel, &pw_hist, &w_act);
            }

            // Detect genuine systemic actuator remap via cerebellar metaplastic `proprio_gates` &
            // controllable-subspace `rel_gates` collapse -> fast multi-slot switch!
            let prev_p_rets: Vec<u64> = self.slots[self.active_slot]
                .proprio_gates
                .iter()
                .map(|g| g.retractions)
                .collect();
            if let (Some(a), Some(pr)) = (prev_action, proprio)
                && !self_stalled
            {
                let (ai, pd) = (usize::from(a), usize::from(self.config.proprio_dim));
                let slot = &mut self.slots[self.active_slot];
                slot.last_used_tick = self.tick;
                slot.updates = slot.updates.saturating_add(1);
                let mut any_p_hce = false;
                let mut any_p_ok = false;
                for (k, &yk_b) in pr.iter().enumerate().take(pd) {
                    let y = f32::from(yk_b);
                    let idx = ai * pd + k;
                    let pa_p = slot.w_proprio[idx];
                    let pb_p = self.proprio_base_p[k];
                    let ea = brier_scaled(pa_p, y);
                    let ew = brier_scaled(pb_p, y);
                    let conf = (2.0 * pa_p - 1.0).abs();
                    let wrong = (pa_p >= 0.5) != (yk_b == 1);
                    if slot.proprio_ever_mature[k] && conf >= 0.45 {
                        if wrong {
                            any_p_hce = true;
                        } else {
                            any_p_ok = true;
                        }
                    }
                    slot.proprio_gates[k].observe(
                        self.tick,
                        ea,
                        ew,
                        conf,
                        wrong,
                        Some(f64::from((pa_p - y).powi(2))),
                    );
                    if slot.proprio_gates[k].authority() >= 0.50 {
                        slot.proprio_ever_mature[k] = true;
                    }
                    // Cerebellar metaplasticity: slow consolidated drift (`0.08`) once mature so
                    // genuine motor remaps produce crisp falsification instead of in-place smearing!
                    let lr_p = if slot.proprio_ever_mature[k] && slot.updates >= 80 {
                        0.08
                    } else {
                        0.40
                    };
                    slot.w_proprio[idx] = (pa_p + lr_p * (y - pa_p)).clamp(0.0, 1.0);
                    self.proprio_base_p[k] = (pb_p + 0.05 * (y - pb_p)).clamp(0.0, 1.0);
                }
                if any_p_hce {
                    slot.ctrl_hce_streak = slot.ctrl_hce_streak.saturating_add(1).min(32);
                } else if any_p_ok {
                    slot.ctrl_hce_streak = slot.ctrl_hce_streak.saturating_sub(2);
                }
            } else if let Some(pr) = proprio {
                for (k, &yk_b) in pr
                    .iter()
                    .enumerate()
                    .take(usize::from(self.config.proprio_dim))
                {
                    self.proprio_base_p[k] = (self.proprio_base_p[k]
                        + 0.05 * (f32::from(yk_b) - self.proprio_base_p[k]))
                        .clamp(0.0, 1.0);
                }
            }
            if let Some(a) = prev_action {
                let ai = usize::from(a);
                {
                    let slot = &mut self.slots[self.active_slot];
                    slot.act_last_tick[ai] = self.tick;
                    for cd in &mut slot.act_stall_cd {
                        *cd = cd.saturating_sub(1);
                    }
                    if self_stalled {
                        slot.act_stall_cd[ai] = 4;
                    } else {
                        slot.act_visits[ai] = slot.act_visits[ai].saturating_add(1);
                    }
                }
                let ctrl_ok: Vec<bool> = (0..r)
                    .map(|k| {
                        self.slots[self.active_slot].act_bit_samples < 20
                            || self.ctrl_weight(k) >= 0.35
                    })
                    .collect();
                let any_rel_ret = self.slots[self.active_slot]
                    .rel_gates
                    .iter()
                    .zip(&prev_rets)
                    .enumerate()
                    .any(|(k, (g, &pr))| ctrl_ok[k] && g.retractions > pr);
                let any_p_ret = self.slots[self.active_slot]
                    .proprio_gates
                    .iter()
                    .zip(&prev_p_rets)
                    .any(|(g, &pr)| g.retractions > pr);
                let any_ret = any_rel_ret || any_p_ret;
                let cur_max = self.slots[self.active_slot].max_auth();
                if cur_max > self.slots[self.active_slot].peak_max_auth {
                    self.slots[self.active_slot].peak_max_auth = cur_max;
                }
                if slot_loss_n > 0 {
                    let avg = slot_loss_sum / slot_loss_n as f32;
                    let slot = &mut self.slots[self.active_slot];
                    slot.rel_err_ema = 0.85 * slot.rel_err_ema + 0.15 * avg;
                }
                let p_ever = self.slots[self.active_slot]
                    .proprio_ever_mature
                    .iter()
                    .filter(|&&b| b)
                    .count();
                let p_cur_max = self.slots[self.active_slot]
                    .proprio_gates
                    .iter()
                    .map(AuthorityGate::authority)
                    .fold(0.0f32, f32::max);
                let cerebellar_contradiction = p_ever >= 2
                    && self.slots[self.active_slot].updates >= 80
                    && self.slots[self.active_slot].ctrl_hce_streak >= 6
                    && p_cur_max < 0.72;
                if any_ret || cerebellar_contradiction {
                    if any_ret {
                        rel_retracted = true;
                    }
                    let now_t = self.tick;
                    let slot = &mut self.slots[self.active_slot];
                    for (k, (g, &pr)) in slot.rel_gates.iter().zip(&prev_rets).enumerate() {
                        if ctrl_ok[k] && g.retractions > pr {
                            slot.recent_ret_bits.push((now_t, k));
                        }
                    }
                    for (k, (g, &pr)) in slot.proprio_gates.iter().zip(&prev_p_rets).enumerate() {
                        if g.retractions > pr {
                            slot.recent_p_ret_bits.push((now_t, k));
                        }
                    }
                    slot.recent_ret_bits
                        .retain(|&(t, _)| now_t.saturating_sub(t) <= 48);
                    slot.recent_p_ret_bits
                        .retain(|&(t, _)| now_t.saturating_sub(t) <= 48);
                    let mut seen_bits: Vec<usize> = Vec::new();
                    for &(_, k) in &slot.recent_ret_bits {
                        if !seen_bits.contains(&k) {
                            seen_bits.push(k);
                        }
                    }
                    let distinct_rets = seen_bits.len();
                    let mut seen_p_bits: Vec<usize> = Vec::new();
                    for &(_, k) in &slot.recent_p_ret_bits {
                        if !seen_p_bits.contains(&k) {
                            seen_p_bits.push(k);
                        }
                    }
                    let distinct_p_rets = seen_p_bits.len();
                    // Cerebellar reafference protection: when proprioception is mature, calm, and
                    // uncontradicted, autonomous external motion (e.g. Pong ball) has ZERO vote!
                    let proprio_healthy = p_ever >= 1
                        && p_cur_max >= 0.65
                        && distinct_p_rets == 0
                        && slot.ctrl_hce_streak < 3;
                    let proprio_collapse = p_ever >= 2
                        && slot.updates >= 80
                        && (p_cur_max < 0.25 || distinct_p_rets >= 2);
                    let rel_collapse = !proprio_healthy
                        && slot.peak_max_auth >= 0.65
                        && slot.updates >= 80
                        && (cur_max < 0.25
                            || (distinct_rets >= 3 && slot.rel_err_ema >= 0.085)
                            || (distinct_rets >= 2 && slot.rel_err_ema >= 0.10));
                    if (cerebellar_contradiction || proprio_collapse || rel_collapse)
                        && self.slot_switch_cd == 0
                        && self.config.max_motor_slots > 1
                    {
                        self.switch_or_allocate_slot();
                    }
                }
            }

            // Continuous opportunistic epistemic neuromodulator (`epistemic_drive`) + Noisy-TV habituation:
            if self.config.use_active_verify {
                if prev_action.is_some() {
                    let slot = &self.slots[self.active_slot];
                    let auth_now = if self.has_signed_mode() {
                        slot.max_auth()
                    } else {
                        slot.rel_only_auth()
                    };
                    let vol_now = slot.mature_max_volatility();
                    let auth_tgt = if slot.min_act_visits() >= 4 {
                        0.30
                    } else {
                        0.42
                    };
                    let need_auth = ((auth_tgt - auth_now) / auth_tgt).clamp(0.0, 1.0);
                    let need_vol = if vol_now >= 0.38 {
                        ((vol_now - 0.32) / 0.35).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let need = need_auth.max(need_vol);
                    if auth_now > self.epistemic_peak_auth + 0.04 {
                        self.epistemic_peak_auth = auth_now;
                        self.epistemic_habit = (self.epistemic_habit * 0.50).max(0.0);
                    } else if self.epistemic_active && need > 0.15 {
                        let all_chaotic =
                            !ents.is_empty() && ents.iter().all(|e| self.is_entity_chaotic(e.id));
                        let dh = if all_chaotic { 0.08 } else { 0.020 };
                        self.epistemic_habit = (self.epistemic_habit + dh).min(1.0);
                    } else if need <= 0.05 {
                        self.epistemic_habit *= 0.85;
                    }
                    let eff = (need * (1.0 - self.epistemic_habit)).clamp(0.0, 1.0);
                    self.epistemic_drive = eff;
                    if !self.epistemic_active && eff >= 0.20 {
                        self.epistemic_active = true;
                        self.epistemic_peak_auth = auth_now;
                        self.verify_episodes = self.verify_episodes.saturating_add(1);
                    } else if self.epistemic_active {
                        if need <= 0.05 {
                            self.epistemic_active = false;
                            self.epistemic_habit = 0.0;
                            self.verify_handbacks = self.verify_handbacks.saturating_add(1);
                        } else if self.epistemic_habit >= 0.95 {
                            self.epistemic_active = false;
                            self.verify_aborts = self.verify_aborts.saturating_add(1);
                        }
                    }
                }
            } else {
                self.epistemic_drive = 0.0;
                self.epistemic_active = false;
            }

            // Quiet-tick spontaneous hippocampal neural replay into plastic cortex (zero host history!).
            if utility == 0.0
                && let Some(cx) = self.cortex.as_mut()
                && let Some((kh, val, _)) = self.epi_plain.reactivate_one()
                && kh.len() == cx.in_dim()
            {
                cx.update_replay(&kh, val, 0.25);
            }

            self.advance_post_step_continuity(
                ents,
                pairs,
                context,
                symbol_call,
                &matched,
                &vanished,
                prev_action,
                utility,
                self_stalled,
                passive_step,
                &matched_v_spikes,
                &matched_err_e,
                true,
            );
        } else {
            // Frozen (`learn == false`): advance only transient sensory continuity & WM, zero weight/trace drift.
            let proprio_moved_fr = proprio.is_some_and(|pr| pr.iter().any(|&b| b != 0));
            let passive_fr = !proprio_moved_fr
                && (prev_action.is_none()
                    || prev_action.is_some_and(|a| {
                        self.slots[self.active_slot].is_passive_action(usize::from(a))
                    })
                    || proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0)));
            self.advance_post_step_continuity(
                ents,
                pairs,
                context,
                symbol_call,
                &matched,
                &vanished,
                prev_action,
                utility,
                self_stalled_pre,
                passive_fr,
                &[],
                &[],
                false,
            );
        }

        Ok(RelStepOut {
            tick: self.tick,
            transition_valid: true,
            action_transition_valid: atv,
            motor_slot: self.active_slot,
            motor_slots_total: self.slots.len(),
            rel_max_auth: self.rel_max_auth(),
            valence_auth: self.valence_gate.authority(),
            context_auth: self.context_auth(),
            high_conf_error: hce,
            rel_retracted,
        })
    }

    /// Factorized blocking discovery on executed actions: credits proximal non-collectible entity
    /// content (`solid_mem`) & per-slot blocking relation (`w_out_block`) on stall, or contrastively
    /// clears non-blocking relations on clean motion. Returns `(blocked_by_entity, stall_hce)`.
    fn update_solid_blocking_step(
        &mut self,
        ents: &[EntityObs],
        matched: &[(usize, usize)],
        prev_action: Option<u16>,
        self_stalled: bool,
    ) -> (bool, bool) {
        let Some(a) = prev_action else {
            return (false, false);
        };
        if !self.config.use_multistep_block {
            return (false, false);
        }
        let (ai, r, na, mode, ed) = (
            usize::from(a),
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
            self.config.mode,
            self.config.use_event_driven,
        );
        if !self_stalled {
            for &(pi, _) in matched {
                if self.entity_solid_prob(&self.prev_entities[pi].content) < 0.25 {
                    continue;
                }
                let pe_rel = self.prev_entities[pi].rel.clone();
                let slot = &mut self.slots[self.active_slot];
                let act_s = slot.encode_sep(&pe_rel, ai, r, mode, ed);
                slot.update_block_from(&act_s, ai, 0.0, 0.25);
            }
            return (false, false);
        }
        let mut cands: Vec<(usize, f32, f32, bool)> = Vec::new();
        let slot_ref = &self.slots[self.active_slot];
        for &(pi, _) in matched {
            let pe = &self.prev_entities[pi];
            if pe.is_chaotic() || pe.content_flip_ema >= 0.20 || self.vanish_events == 0 {
                continue;
            }
            let ev = self.event_score(&pe.rel);
            let vp = self.predict_v(&pe.rel);
            let r1_pred = self.imagine_step_rel(slot_ref, &pe.rel, ai);
            let r1_ones = r1_pred.iter().filter(|&&b| b != 0).count();
            let pe_ones = pe.rel.iter().filter(|&&b| b != 0).count();
            let wm_active = self.config.use_subgoal && self.subgoal.wm_evt.is_active();
            let std_contact = ev >= 0.40 || vp >= 0.88;
            let rare_lift = self.rare_contact_lift(&pe.rel);
            let h_stayed = r1_pred == pe.rel;
            let ortho_contact = self.config.use_subgoal
                && self.vanish_events < 6
                && ev >= 0.20
                && self.has_contact_peak_bits(&pe.rel)
                && (vp >= 0.55 || r1_ones + 2 <= pe_ones);
            let ortho_wall_block = !wm_active
                && self.vanish_events >= 1
                && ev >= 0.20
                && rare_lift >= 0.70
                && h_stayed;
            let contact_ok = if wm_active {
                self.has_contact_peak_bits(&pe.rel) && (std_contact || ortho_contact)
            } else {
                std_contact || ortho_contact || ortho_wall_block
            };
            if !contact_ok {
                continue;
            }
            let act_v = slot_ref.encode_val(&pe.rel, ai, r, mode, ed);
            let adv_toward = slot_ref.predict_adv_from(&act_v, &pe.rel, ai, r);
            let (pv, pc) = self.plain_content_val(&pe.content);
            let (sv, sc) = self
                .solid_mem
                .as_ref()
                .map_or((0.0, 0.0), |sm| sm.query_signed(&pe.content));
            let need_strict_dir = wm_active
                || (!std_contact && (ortho_contact || ortho_wall_block))
                || (pc >= 0.25 && pv.abs() >= 0.25)
                || (sc >= 0.30 && sv < -0.25);
            let mut better_dir = false;
            let mut strict_better_dir = false;
            if need_strict_dir {
                for oa in 0..na {
                    if oa == ai || slot_ref.is_passive_action(oa) {
                        continue;
                    }
                    let avo = slot_ref.encode_val(&pe.rel, oa, r, mode, ed);
                    let adv_oa = slot_ref.predict_adv_from(&avo, &pe.rel, oa, r);
                    if self.vanish_events >= 6 && adv_oa > adv_toward + 0.06 {
                        strict_better_dir = true;
                    }
                    if self.vanish_events >= 6 && adv_oa > adv_toward + 0.20 {
                        better_dir = true;
                        break;
                    }
                    if slot_ref.rel_only_auth() >= 0.35 {
                        let ro = self.imagine_step_rel(slot_ref, &pe.rel, oa);
                        let o_ones = ro.iter().filter(|&&b| b != 0).count();
                        if o_ones < pe_ones && o_ones < r1_ones {
                            better_dir = true;
                            break;
                        }
                    }
                }
            }
            let v_r1 = self.predict_v(&r1_pred);
            let v_away = need_strict_dir && adv_toward < 0.15 && r1_ones >= 3 && v_r1 + 0.05 < vp;
            if adv_toward < -0.10 || better_dir || v_away {
                continue;
            }
            let head_on = self.has_contact_peak_bits(&pe.rel)
                && (adv_toward >= 0.25
                    || (slot_ref.rel_only_auth() >= 0.30
                        && adv_toward >= -0.05
                        && !better_dir
                        && !v_away));
            if pc >= 0.25 && pv.abs() >= 0.25 && !(self.config.use_subgoal && head_on) {
                continue;
            }
            if sc >= 0.30 && sv < -0.25 && !(self.config.use_subgoal && head_on) {
                continue;
            }
            let stay_bonus = if !wm_active
                && slot_ref.rel_only_auth() >= 0.35
                && (h_stayed || r1_ones < pe_ones)
            {
                0.60
            } else {
                0.0
            };
            let prox = ev + vp + 0.35 * adv_toward + 0.50 * rare_lift + stay_bonus;
            cands.push((pi, prox, adv_toward, strict_better_dir));
        }
        let Some((best_pi, _, best_adv, best_strict_better)) =
            cands.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            return (false, false);
        };
        let ct = self.prev_entities[best_pi].content.clone();
        let rl = self.prev_entities[best_pi].rel.clone();
        let stall_hce = if !best_strict_better || best_adv >= 0.20 {
            self.update_subgoal_on_stall(&ct, ents, best_adv)
        } else {
            false
        };
        let is_live_tool = self.config.use_indirect_tool && {
            let (tv, tc) = self.tool.tool_mem.query_signed(&ct);
            tc >= 0.20 && tv >= 0.25
        };
        if !is_live_tool && let Some(sm) = self.solid_mem.as_mut() {
            sm.write_signed(&ct, 1.0);
        }
        if !is_live_tool {
            let slot = &mut self.slots[self.active_slot];
            let act_s = slot.encode_sep(&rl, ai, r, mode, ed);
            slot.update_block_from(&act_s, ai, 1.0, 0.70);
        }
        (true, stall_hce)
    }

    /// Unified post-step continuity advancement (runs strictly AFTER tick `t` utility attribution
    /// for BOTH `learn = true` and frozen `learn = false` with zero weight/trace drift when frozen).
    #[allow(clippy::too_many_arguments)]
    fn advance_post_step_continuity(
        &mut self,
        ents: &[EntityObs],
        pairs: Option<&[PairRelObs]>,
        context: Option<&[u8]>,
        symbol_call: Option<SymbolCall>,
        matched: &[(usize, usize)],
        vanished: &[usize],
        prev_action: Option<u16>,
        utility: f32,
        stalled: bool,
        passive_step: bool,
        matched_v_spikes: &[(usize, Vec<(usize, f32)>)],
        matched_err_e: &[(usize, f32)],
        learn: bool,
    ) {
        let r = usize::from(self.config.rel_dim);
        if let (Some(ch), Some(ctx)) = (self.ctx_channel.as_mut(), context) {
            ch.step_context(ctx);
        }
        if self.symbol.is_some() {
            let sal_ct = self
                .salient_entity_for_symbol(ents)
                .map(|e| e.content.clone());
            if let Some(sym) = self.symbol.as_mut() {
                sym.advance_call_wm(symbol_call, utility);
                if let Some(ct) = sal_ct {
                    sym.record_salient_content(&ct);
                } else {
                    sym.record_salient_content(&[]);
                }
            }
        }
        if utility == 0.0 {
            self.update_wm_evt_zero_step(ents, matched, vanished, prev_action, stalled, learn);
        }
        if let Some(ps) = pairs {
            self.advance_pair_traces(ps, learn);
        } else {
            self.tool.prev_pairs.clear();
            self.tool.prev_pair_v_elig.clear();
        }
        let mut next_prev = Vec::with_capacity(ents.len());
        for (ci, e) in ents.iter().enumerate() {
            if let Some(old) = self.prev_entities.iter().find(|p| p.id == e.id) {
                let moved = old.rel != e.rel;
                let jumped = utility != 0.0
                    || old
                        .rel
                        .iter()
                        .zip(&e.rel)
                        .filter(|&(&x, &y)| x != y)
                        .count()
                        > 10;
                let (passive_clk, bwd_mask, fwd_hint, onset_pclk, chain_dwell) =
                    self.advance_entity_async(old, &e.rel, passive_step, jumped);
                let (chaos_ema, rel_flip_ema, content_flip_ema, v_elig) = if learn {
                    let mut ve = old.v_elig.clone();
                    if let Some((_, sp)) = matched_v_spikes.iter().find(|(idx, _)| *idx == ci) {
                        if ve.len() >= ELIG_LEN {
                            ve.remove(0);
                        }
                        ve.push(sp.clone());
                    }
                    let err_e = matched_err_e
                        .iter()
                        .find(|(idx, _)| *idx == ci)
                        .map_or(old.chaos_ema, |&(_, v)| v);
                    let ce = 0.85 * old.chaos_ema + 0.15 * err_e;
                    let rel_flip = e
                        .rel
                        .iter()
                        .zip(&old.rel)
                        .filter(|&(&a, &b)| a != b)
                        .count() as f32
                        / r.max(1) as f32;
                    let rfe = 0.85 * old.rel_flip_ema + 0.15 * rel_flip;
                    let c_flip = if e.content.is_empty() {
                        0.0
                    } else {
                        e.content
                            .iter()
                            .zip(&old.content)
                            .filter(|&(&a, &b)| a != b)
                            .count() as f32
                            / e.content.len() as f32
                    };
                    let cfe = 0.85 * old.content_flip_ema + 0.15 * c_flip;
                    (ce, rfe, cfe, ve)
                } else {
                    (
                        old.chaos_ema,
                        old.rel_flip_ema,
                        old.content_flip_ema,
                        Vec::new(),
                    )
                };
                next_prev.push(TrackedPrev {
                    id: e.id,
                    content: e.content.clone(),
                    rel: e.rel.clone(),
                    prev_rel: old.rel.clone(),
                    has_prev_rel: true,
                    age: old.age.saturating_add(1),
                    moved_recently: moved,
                    passive_clk,
                    bwd_mask,
                    fwd_hint,
                    onset_pclk,
                    chain_dwell,
                    chaos_ema,
                    rel_flip_ema,
                    content_flip_ema,
                    v_elig,
                });
            } else {
                next_prev.push(TrackedPrev::fresh(e, r));
            }
        }
        self.prev_entities = next_prev;
    }

    fn switch_or_allocate_slot(&mut self) {
        let (na, r, p, mode) = (
            usize::from(self.config.num_actions),
            usize::from(self.config.rel_dim),
            usize::from(self.config.proprio_dim),
            self.config.mode,
        );
        if self.slots.len() < usize::from(self.config.max_motor_slots) {
            let idx = self.slots.len();
            let seed = self.config.seed ^ (0x51a7_0000u64 + (idx as u64).wrapping_mul(0x9e37_79b9));
            self.slots.push(MotorSlot::new(na, r, p, seed, mode));
            self.active_slot = idx;
        } else {
            let victim = (0..self.slots.len())
                .filter(|&i| i != self.active_slot)
                .min_by_key(|&i| self.slots[i].last_used_tick)
                .unwrap_or(0);
            let seed = self.config.seed ^ (0x51a7_0000u64 + self.tick.wrapping_mul(0x9e37_79b9));
            self.slots[victim] = MotorSlot::new(na, r, p, seed, mode);
            self.active_slot = victim;
        }
        self.slot_switches = self.slot_switches.saturating_add(1);
        self.slot_switch_cd = 64;
        self.epistemic_habit = 0.0;
        self.epistemic_peak_auth = 0.0;
        self.wm_plan.clear();
        self.wm_plan_ttl = 0;
        self.wm_inhibit.fill(0.0);
        self.wm_explore_act = None;
        self.wm_explore_ttl = 0;
        self.tool.reset_probe_on_slot_switch();
    }

    /// Read-only snapshot of learned weights, gates, and counters for frozen `learn=false` checks.
    pub fn learned_fingerprint_bytes(&self) -> Result<Vec<u8>, CoreError> {
        let ctx_fp = self
            .ctx_channel
            .as_ref()
            .map(ContextChannel::learned_fingerprint_bytes)
            .transpose()?;
        let sym_fp = self
            .symbol
            .as_ref()
            .map(SymbolCortex::learned_fingerprint_bytes)
            .transpose()?;
        serde_json::to_vec(&(
            (
                &self.action_updates,
                &self.w_out_world,
                &self.w_exit_delta,
                &self.w_out_exit_ctx,
                &self.world_gates,
                &self.w_out_v,
                &self.w_lin_vs,
            ),
            (
                &self.slots,
                &self.active_slot,
                &self.slot_switches,
                &self.bg_rel,
                &self.vanish_rel,
                &self.pos_rel,
                &self.neg_rel,
            ),
            (
                &self.epi_plain,
                &ctx_fp,
                &self.solid_mem,
                &self.cortex,
                &self.valence_gate,
                &self.act_effort,
                &self.epistemic_active,
                &self.verify_episodes,
                &self.verify_handbacks,
                &self.verify_aborts,
            ),
            (
                &self.subgoal.epi_evt,
                &self.subgoal.solid_evt,
                &self.subgoal.subgoal_mem,
                &self.subgoal.evt_ctx_gate,
                &self.subgoal.subgoal_gate,
                &self.tool.tool_mem,
                &self.tool.tool_gate,
                &self.tool.indirect_val_mem,
                &self.tool.tool_goal_gate,
            ),
            (
                &self.tool.tool_probe_budget,
                &self.tool.tool_probe_episodes,
                &self.tool.tool_spontaneous_wins,
                &self.tool.tool_probe_wins,
                &self.tool.tool_probe_steps,
                &self.tool.tool_probe_handbacks,
                &self.tool.tool_probe_aborts,
                &sym_fp,
            ),
        ))
        .map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn validate_state(&self) -> Result<(), CoreError> {
        self.config.validate()?;
        let (r, p, na) = (
            usize::from(self.config.rel_dim),
            usize::from(self.config.proprio_dim),
            usize::from(self.config.num_actions),
        );
        let h_exit = r.saturating_mul(r.saturating_sub(1)).min(H_EXIT_MAX);
        if self.w_in_world.len() != H_WORLD * 2 * r
            || self.w_out_world.len() != r * H_WORLD
            || self.world_base_p.len() != r
            || self.world_ew_hist.len() != r
            || self.world_ew_base.len() != r
            || self.world_ew_pers.len() != r
            || self.exit_synapses.len() != h_exit
            || self.exit_m_off.len() != r + 1
            || self.w_exit_delta.len() != r * h_exit
            || self.w_in_exit_ctx.len() != H_EXIT_CTX * 3 * r
            || self.w_out_exit_ctx.len() != r * H_EXIT_CTX
            || self.world_gates.len() != r
            || self.w_in_v.len() != H_VAL * r
            || self.w_out_v.len() != H_VAL
            || self.w_lin_vs.len() != r
            || self.proprio_base_p.len() != p
            || self.bg_rel.len() != r
            || self.vanish_rel.len() != r
            || self.pos_rel.len() != r
            || self.neg_rel.len() != r
            || self.slots.is_empty()
            || self.active_slot >= self.slots.len()
            || self.act_effort.len() != na
            || self.wm_inhibit.len() != na
        {
            return Err(CoreError::Serialization(
                "RelGraph dimension mismatch".into(),
            ));
        }
        if let Some(cx) = self.cortex.as_ref() {
            cx.validate()?;
        }
        if self.exit_m_off[0] != 0
            || self.exit_m_off[r] != h_exit
            || self.exit_m_off.windows(2).any(|w| w[0] > w[1])
            || self
                .exit_synapses
                .iter()
                .any(|&[m, b]| usize::from(m) >= r || usize::from(b) >= r || m == b)
        {
            return Err(CoreError::Serialization(
                "RelGraph invalid CSR exit_synapses".into(),
            ));
        }
        for sl in &self.slots {
            if sl.w_in_act.len() != na * H_ACT * r
                || sl.w_out_rel.len() != na * r * H_ACT
                || sl.w_out_succ.len() != na * H_ACT
                || sl.w_lin_adv.len() != na * r
                || sl.w_lin_sign.len() != na * r
                || sl.w_lin_rel.len() != na * r * r
                || sl.w_out_block.len() != na * H_ACT
                || sl.w_proprio.len() != na * p
                || sl.proprio_gates.len() != p
                || sl.proprio_ever_mature.len() != p
                || sl.rel_gates.len() != r
                || sl.ever_mature.len() != r
                || sl.act_bit_flip_ema.len() != r
                || sl.pas_bit_flip_ema.len() != r
                || sl.act_visits.len() != na
                || sl.act_last_tick.len() != na
                || sl.act_stall_cd.len() != na
                || sl.act_change_ema.len() != na
                || sl.act_change_n.len() != na
                || sl.act_moved_cnt.len() != na
                || sl.push_pose.len() != na * r
                || sl.push_pose_n.len() != na
            {
                return Err(CoreError::Serialization(
                    "RelGraph MotorSlot dimension mismatch".into(),
                ));
            }
        }
        self.tool.validate_state(r)?;
        if self.config.symbol.is_enabled() != self.symbol.is_some() {
            return Err(CoreError::Serialization(
                "RelGraph SymbolCortex presence mismatch".into(),
            ));
        }
        if let Some(sym) = self.symbol.as_ref() {
            sym.validate_state(
                usize::from(self.config.content_dim),
                self.config.num_actions,
            )?;
        }
        for e in &self.prev_entities {
            if e.content.len() != usize::from(self.config.content_dim) || e.rel.len() != r {
                return Err(CoreError::Serialization(
                    "RelGraph prev_entities mismatch".into(),
                ));
            }
            check_bin(&e.content)?;
            check_bin(&e.rel)?;
        }
        Ok(())
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let s: Self =
            serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        s.validate_state()?;
        Ok(s)
    }
}

#[cfg(test)]
mod tests;
