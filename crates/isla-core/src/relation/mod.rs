//! Pure domain-agnostic factorized Entity-Relation Spiking World Model (`RelGraph` v1).
//!
//! Contains **ZERO** 2D coordinates, **ZERO** pixel grids, **ZERO** semantic object labels,
//! **ZERO** backprop, and **ZERO** external ML dependencies:
//! - **Structure pathway (`MotorSlot`)**: action-conditioned sparse spiking relation transition
//!   predictor `H_act(r_t, a) -> r_{t+1}` competing against passive trajectory continuation
//!   `H_world(r_{t-1}, r_t)` via per-channel 2nd-order `AuthorityGate`s, plus emergent
//!   event-relation discovery (`w_rel_abs`, `w_rel_signed`) and local TD event-proximity /
//!   alignment value (`S_event(r, a)`, `S_signed(r, a)`) with multi-slot motor context switching;
//! - **Content pathway (`epi_plain`, `PlasticValenceNet`, `ContextChannel`)**: 1-shot DG/CA3 `EpisodicMemory` (with spontaneous
//!   neural replay `w_rec`) + backprop-free `PlasticValenceNet` + event-gated `ContextMemoryZone`
//!   and `context_gate` (native substrate for Direction-1 sparse symbolic/language conditioning
//!   with automatic liar-source retraction);
//! - **Read-only prospective query (`query_plan`)**: aggregates
//!   `val(content_i, ctx) * S_event(r_i, a) + S_signed(r_i, a) - effort(a)` with zero state drift.

use crate::authority::AuthorityGate;
use crate::memory::{ContextChannel, EpisodicMemory, PlasticValenceNet};
use crate::ops::{check_bin, sm_unit, val_act_id, val_bin_obs};
use crate::symbol::{SymbolCall, SymbolConfig, SymbolCortex, SymbolReadout, SymbolStatus};
use crate::{CoreError, Mode};
use serde::{Deserialize, Serialize};

mod plan;
mod slot;
mod step;
mod subgoal;
mod tool;
mod world;

use slot::MotorSlot;
use subgoal::SubgoalState;
use tool::ToolCausalityState;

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
        Self::new_with_context_gate(config, None)
    }

    /// Construct [`RelGraph`] with an explicit [`AuthorityGate`] for its external context channel
    /// (for controlled gate-mechanism ablations without changing serialized [`RelConfig`]).
    pub fn new_with_context_gate(
        config: RelConfig,
        ctx_gate: Option<AuthorityGate>,
    ) -> Result<Self, CoreError> {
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
        let ctx_channel = (k_ctx > 0).then(|| match ctx_gate {
            Some(gate) => ContextChannel::new_with_gate(
                k_ctx,
                c,
                config.seed ^ 0x4301_0002,
                config.mode,
                config.use_event_driven,
                gate,
            ),
            None => ContextChannel::new(
                k_ctx,
                c,
                config.seed ^ 0x4301_0002,
                config.mode,
                config.use_event_driven,
            ),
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
