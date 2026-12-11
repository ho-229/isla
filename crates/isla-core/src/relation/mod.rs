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
use crate::{CoreError, Mode};
use crate::memory::{ContextMemoryZone, EpisodicMemory, PATCH_DIM, PlasticValenceNet};
use crate::ops::{brier_scaled, check_bin, sm_unit, val_act_id, val_bin_obs};
use serde::{Deserialize, Serialize};

mod indirect;
mod plan;
mod slot;
mod world;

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

fn default_true() -> bool { true }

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
    #[serde(default = "default_true")]
    pub use_orbit_bfs: bool,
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
            use_orbit_bfs: true,
        }
    }
    #[inline] pub fn with_context(mut self, context_dim: u16) -> Self { self.context_dim = context_dim; self }
    #[inline] pub fn with_proprio(mut self, proprio_dim: u16) -> Self { self.proprio_dim = proprio_dim; self }
    #[inline] pub fn with_event_driven(mut self, ed: bool) -> Self { self.use_event_driven = ed; self }
    #[inline] pub fn with_max_slots(mut self, max_slots: u8) -> Self { self.max_motor_slots = max_slots; self }
    #[inline] pub fn with_multistep_block(mut self, enabled: bool) -> Self { self.use_multistep_block = enabled; self }
    #[inline] pub fn with_world_rollout(mut self, enabled: bool) -> Self { self.use_world_rollout = enabled; self }
    #[inline] pub fn with_active_verify(mut self, enabled: bool) -> Self { self.use_active_verify = enabled; self }
    #[inline] pub fn with_subgoal(mut self, enabled: bool) -> Self { self.use_subgoal = enabled; self }
    #[inline] pub fn with_indirect_tool(mut self, enabled: bool) -> Self { self.use_indirect_tool = enabled; self }
    #[inline] pub fn with_orbit_bfs(mut self, enabled: bool) -> Self { self.use_orbit_bfs = enabled; self }

    pub fn validate(&self) -> Result<(), CoreError> {
        if !(2..=64).contains(&self.content_dim) || !(2..=64).contains(&self.rel_dim) {
            return Err(CoreError::InvalidDimensions { width: self.content_dim, height: self.rel_dim });
        }
        if self.context_dim > 64 || self.proprio_dim > 32 {
            return Err(CoreError::InvalidDimensions { width: self.context_dim, height: self.proprio_dim });
        }
        if self.num_actions < 2 {
            return Err(CoreError::InvalidActionCount { actions: self.num_actions });
        }
        if self.max_motor_slots == 0 || self.max_motor_slots > 8 {
            return Err(CoreError::InvalidHoldLength);
        }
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
        self.age >= 16 && (
            (self.content_flip_ema >= 0.28 && self.chaos_ema >= 0.10)
            || (self.age >= 24 && self.chaos_ema >= 0.18 && self.rel_flip_ema >= 0.35)
        )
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
    exit_m_off: Vec<usize>,       // [R + 1] CSR offsets into `exit_synapses`
    #[serde(default)]
    w_exit_delta: Vec<f32>,       // [R * H_EXIT]
    /// Compact apical-context pattern-separated assembly `[r_cur || off_bits || bwd_union]`
    /// providing cross-axis & sign-context gating on top of asynchronous `H_exit` pair chains.
    #[serde(default)]
    w_in_exit_ctx: Vec<f32>,      // [H_EXIT_CTX * (3 * R)]
    #[serde(default)]
    w_out_exit_ctx: Vec<f32>,     // [R * H_EXIT_CTX]
    #[serde(default)]
    world_gates: Vec<AuthorityGate>,
    #[serde(default)]
    proprio_base_p: Vec<f32>,
    // Action-independent state-proximity critic `V(rel) in [0,1]` & `V_signed(rel) in [-1,1]`
    // (shared across motor slots so actuator remap instantly bootstraps new action advantages via `ΔV`!).
    w_in_v: Vec<f32>,   // [H_VAL * R]
    w_out_v: Vec<f32>,  // [H_VAL]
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
    rel_u_gate: AuthorityGate,
    // Content & optional Direction-1 context-binding valence system:
    wm_ctx: Option<ContextMemoryZone>,
    epi_plain: EpisodicMemory,
    epi_ctx: Option<EpisodicMemory>,
    /// Factorized content-solidity memory (`content -> +1 solid / -1 passable`, shared across motor slots).
    #[serde(default)]
    solid_mem: Option<EpisodicMemory>,
    cortex: Option<PlasticValenceNet>,
    valence_gate: AuthorityGate,
    context_gate: AuthorityGate,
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
    // M1: Endogenous zero-utility event working memory + Rescorla-Wagner instrumental subgoal system:
    wm_evt: ContextMemoryZone,
    #[serde(default)]
    wm_evt_ttl: u16,
    epi_evt: EpisodicMemory,
    solid_evt: EpisodicMemory,
    subgoal_mem: EpisodicMemory,
    evt_ctx_gate: AuthorityGate,
    subgoal_gate: AuthorityGate,
    #[serde(default)]
    zero_vanish_events: u64,
    // M2: Pairwise entity-to-entity conditional tool agency & indirect goal attribution:
    #[serde(default)]
    prev_pairs: Vec<PairRelObs>,
    #[serde(default)]
    prev_pair_v_elig: Vec<(u32, u32, Vec<Vec<(usize, f32)>>)>,
    tool_mem: EpisodicMemory,
    tool_gate: AuthorityGate,
    indirect_val_mem: EpisodicMemory,
    tool_goal_gate: AuthorityGate,
    #[serde(default)]
    tool_stall_streak: u8,
    #[serde(default)]
    tool_stall_mask: u32,
    #[serde(default)]
    rigid_suspect: Vec<(u32, u8)>,
    #[serde(default)]
    auto_moved_ids: Vec<(u32, u8)>,
    #[serde(default)]
    last_comove_pose: Vec<(u32, Vec<u8>, u16)>,
    // Bounded falsifiable epistemic tool hypothesis probing (zero bypass of `tool_gate >= 0.10`!):
    #[serde(default)]
    tool_probe_budget: u16,
    #[serde(default)]
    tool_probe_episodes: u8,
    #[serde(default)]
    tool_probe_last_act: Option<u16>,
    #[serde(default)]
    tool_probe_same_dir_streak: u8,
    #[serde(default)]
    tool_probe_last_tick: u64,
    #[serde(default)]
    tool_spontaneous_wins: u64,
    #[serde(default)]
    tool_probe_wins: u64,
    #[serde(default)]
    tool_probe_steps: u64,
    #[serde(default)]
    tool_probe_handbacks: u64,
    #[serde(default)]
    tool_probe_aborts: u64,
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
        let w_in_world = (0..H_WORLD * (2 * r)).map(|_| 2.0 * sm_unit(&mut sw) - 1.0).collect();
        let ww0 = 0.5 / (K_WORLD as f32 * if config.mode == Mode::SpikingBinary { 1.0 } else { 0.72 });
        let w_out_world = vec![ww0; r * H_WORLD];
        let mut sd = config.seed ^ 0x243f_6a88_85a3_08d3;
        let pair_tot = r.saturating_mul(r.saturating_sub(1));
        let h_exit = pair_tot.min(H_EXIT_MAX);
        let mut exit_synapses: Vec<[u16; 2]> = Vec::with_capacity(h_exit);
        if pair_tot <= H_EXIT_MAX {
            for m in 0..r {
                for b in 0..r {
                    if b != m { exit_synapses.push([m as u16, b as u16]); }
                }
            }
        } else {
            let mut all_pairs: Vec<[u16; 2]> = Vec::with_capacity(pair_tot);
            for m in 0..r {
                for b in 0..r {
                    if b != m { all_pairs.push([m as u16, b as u16]); }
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
        let w_in_exit_ctx = (0..H_EXIT_CTX * 3 * r).map(|_| 2.0 * sm_unit(&mut sctx) - 1.0).collect();
        let w_out_exit_ctx = vec![0.0f32; r * H_EXIT_CTX];
        let world_gates = (0..r).map(|_| AuthorityGate::with_window(2, 0.97, 4.0)).collect();
        let mut sv = config.seed ^ 0x1319_8a2e_0370_7344;
        let w_in_v = (0..H_VAL * r).map(|_| 2.0 * sm_unit(&mut sv) - 1.0).collect();
        let slot0 = MotorSlot::new(na, r, p_dim, config.seed ^ 0x51a7_0000, config.mode);
        let wm_ctx = (k_ctx > 0).then(|| ContextMemoryZone::new(k_ctx, 0.975, 0.25, config.mode).with_event_gate(true));
        let epi_plain = EpisodicMemory::new(c, 2, config.seed ^ 0x4301_0001, config.mode, true)
            .with_event_driven(config.use_event_driven)
            .with_replay(c == PATCH_DIM);
        let epi_ctx = (k_ctx > 0).then(|| {
            EpisodicMemory::new(k_ctx + c, 2, config.seed ^ 0x4301_0002, config.mode, true)
                .with_event_driven(config.use_event_driven)
        });
        let solid_mem = Some(
            EpisodicMemory::new(c, 2, config.seed ^ 0x4301_0004, config.mode, true)
                .with_event_driven(config.use_event_driven),
        );
        let cortex = (c == PATCH_DIM).then(|| {
            PlasticValenceNet::new(config.seed ^ 0x4301_0003, config.mode)
                .with_event_driven(config.use_event_driven)
                .with_plastic_cortex(true, false, false)
        });
        let wm_evt = ContextMemoryZone::new(c, 0.975, 0.25, config.mode).with_event_gate(true);
        let epi_evt = EpisodicMemory::new(2 * c, 2, config.seed ^ 0x4301_0005, config.mode, true)
            .with_event_driven(config.use_event_driven);
        let solid_evt = EpisodicMemory::new(2 * c, 2, config.seed ^ 0x4301_0006, config.mode, true)
            .with_event_driven(config.use_event_driven);
        let subgoal_mem = EpisodicMemory::new(c, 2, config.seed ^ 0x4301_0007, config.mode, true)
            .with_event_driven(config.use_event_driven);
        let tool_mem = EpisodicMemory::new(c, 2, config.seed ^ 0x4301_0008, config.mode, true)
            .with_event_driven(config.use_event_driven);
        let indirect_val_mem = EpisodicMemory::new(2 * c, 2, config.seed ^ 0x4301_0009, config.mode, true)
            .with_event_driven(config.use_event_driven);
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
            rel_u_gate: AuthorityGate::new(1),
            wm_ctx,
            epi_plain,
            epi_ctx,
            solid_mem,
            cortex,
            valence_gate: AuthorityGate::new(1),
            context_gate: AuthorityGate::with_window(1, 0.95, 3.5),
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
            wm_evt,
            wm_evt_ttl: 0,
            epi_evt,
            solid_evt,
            subgoal_mem,
            evt_ctx_gate: AuthorityGate::with_window(1, 0.96, 3.5),
            subgoal_gate: AuthorityGate::with_window(1, 0.96, 3.5),
            zero_vanish_events: 0,
            prev_pairs: Vec::new(),
            prev_pair_v_elig: Vec::new(),
            tool_mem,
            tool_gate: AuthorityGate::with_window(2, 0.96, 4.0),
            indirect_val_mem,
            tool_goal_gate: AuthorityGate::with_window(1, 0.96, 3.5),
            tool_stall_streak: 0,
            tool_stall_mask: 0,
            rigid_suspect: Vec::new(),
            auto_moved_ids: Vec::new(),
            last_comove_pose: Vec::new(),
            tool_probe_budget: 0,
            tool_probe_episodes: 0,
            tool_probe_last_act: None,
            tool_probe_same_dir_streak: 0,
            tool_probe_last_tick: 0,
            tool_spontaneous_wins: 0,
            tool_probe_wins: 0,
            tool_probe_steps: 0,
            tool_probe_handbacks: 0,
            tool_probe_aborts: 0,
        })
    }

    #[inline] pub fn config(&self) -> RelConfig { self.config }
    #[inline] pub fn tick(&self) -> u64 { self.tick }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    #[inline] pub fn active_slot(&self) -> usize { self.active_slot }
    #[inline] pub fn active_slot_updates(&self) -> u64 { self.slots[self.active_slot].updates }
    #[inline] pub fn active_slot_sign_updates(&self) -> u64 { self.slots[self.active_slot].sign_updates }
    #[inline] pub fn has_signed_mode(&self) -> bool { self.pos_events >= 1 && self.pos_events > self.vanish_pos_events && self.neg_events >= 1 }
    /// Developmental action-authority maturation for relational signed mode: learns silently from
    /// the very first hit/miss (`has_signed_mode()`), but only grants motor bias authority after
    /// `>= 2` independent positive and `>= 2` negative outcomes confirm the alignment contrast!
    #[inline] fn signed_mode_ready(&self) -> bool { self.pos_events >= 2 && self.pos_events > self.vanish_pos_events && self.neg_events >= 2 }
    #[inline] pub fn total_events(&self) -> u64 { self.vanish_events.saturating_add(self.pos_events).saturating_add(self.neg_events) }
    #[inline] pub fn num_slots(&self) -> usize { self.slots.len() }
    #[inline] pub fn slot_switches(&self) -> u64 { self.slot_switches }
    #[inline] pub fn rel_max_auth(&self) -> f32 { self.slots[self.active_slot].max_auth() }
    #[inline] pub fn active_slot_volatility(&self) -> f32 { self.slots[self.active_slot].mature_max_volatility() }
    #[inline] pub fn world_max_auth(&self) -> f32 { self.world_gates.iter().map(AuthorityGate::authority).fold(0.0f32, f32::max) }
    #[inline] pub fn is_verifying_motor(&self) -> bool { self.epistemic_active }
    #[inline] pub fn epistemic_drive(&self) -> f32 { self.epistemic_drive }
    #[inline] pub fn verify_episodes(&self) -> u64 { self.verify_episodes }
    #[inline] pub fn verify_handbacks(&self) -> u64 { self.verify_handbacks }
    #[inline] pub fn verify_aborts(&self) -> u64 { self.verify_aborts }
    #[inline] pub fn tool_probe_budget(&self) -> u16 { self.tool_probe_budget }
    #[inline] pub fn tool_spontaneous_wins(&self) -> u64 { self.tool_spontaneous_wins }
    #[inline] pub fn tool_probe_wins(&self) -> u64 { self.tool_probe_wins }
    #[inline] pub fn tool_probe_steps(&self) -> u64 { self.tool_probe_steps }
    #[inline] pub fn tool_probe_handbacks(&self) -> u64 { self.tool_probe_handbacks }
    #[inline] pub fn tool_probe_aborts(&self) -> u64 { self.tool_probe_aborts }
    #[inline] pub fn is_entity_chaotic(&self, entity_id: u32) -> bool { self.prev_entities.iter().find(|p| p.id == entity_id).is_some_and(TrackedPrev::is_chaotic) }
    #[inline] pub fn rel_gate(&self, bit: usize) -> Option<&AuthorityGate> { self.slots[self.active_slot].rel_gates.get(bit) }
    #[inline] pub fn valence_gate(&self) -> &AuthorityGate { &self.valence_gate }
    #[inline] pub fn context_gate(&self) -> &AuthorityGate { &self.context_gate }
    #[inline] pub fn evt_ctx_gate(&self) -> &AuthorityGate { &self.evt_ctx_gate }
    #[inline] pub fn subgoal_gate(&self) -> &AuthorityGate { &self.subgoal_gate }
    #[inline] pub fn tool_gate(&self) -> &AuthorityGate { &self.tool_gate }
    #[inline] pub fn tool_goal_gate(&self) -> &AuthorityGate { &self.tool_goal_gate }
    #[inline] pub fn wm_ctx(&self) -> Option<&ContextMemoryZone> { self.wm_ctx.as_ref() }
    #[inline] pub fn wm_evt(&self) -> &ContextMemoryZone { &self.wm_evt }
    #[inline] pub fn episodic(&self) -> &EpisodicMemory { &self.epi_plain }
    #[inline] pub fn total_rel_retractions(&self) -> u64 {
        self.slots.iter()
            .flat_map(|s| s.rel_gates.iter().chain(s.proprio_gates.iter()))
            .map(|g| g.retractions)
            .sum()
    }

    fn validate_inputs(&self, entities: Option<&[EntityObs]>, context: Option<&[u8]>, prev_action: Option<u16>, utility: f32, effort: f32) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.config.num_actions)?; }
        if !utility.is_finite() { return Err(CoreError::NonFiniteScalar { field: "utility" }); }
        if !effort.is_finite() { return Err(CoreError::NonFiniteScalar { field: "effort" }); }
        if let Some(ctx) = context {
            let k = usize::from(self.config.context_dim);
            if k == 0 { return Err(CoreError::LengthMismatch { expected: 0, got: ctx.len() }); }
            val_bin_obs(ctx, k)?;
        }
        if let Some(ents) = entities {
            let (c, r) = (usize::from(self.config.content_dim), usize::from(self.config.rel_dim));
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
        if let Some(wm) = self.wm_ctx.as_mut() { wm.clear(); }
        self.wm_evt.clear();
        self.wm_evt_ttl = 0;
        self.tool_stall_streak = 0;
        self.tool_stall_mask = 0;
        self.prev_pairs.clear();
        self.prev_pair_v_elig.clear();
        self.rigid_suspect.clear();
        self.auto_moved_ids.clear();
        self.last_comove_pose.clear();
        self.tool_probe_budget = 0;
        self.tool_probe_last_act = None;
        self.tool_probe_same_dir_streak = 0;
    }

    pub fn reconnect(&mut self, entities: &[EntityObs], context: Option<&[u8]>) -> Result<(), CoreError> {
        self.validate_inputs(Some(entities), context, None, 0.0, 0.0)?;
        self.clear_continuity();
        if let (Some(wm), Some(ctx)) = (self.wm_ctx.as_mut(), context) { wm.step(ctx); }
        let r = usize::from(self.config.rel_dim);
        self.prev_entities = entities.iter().map(|e| TrackedPrev::fresh(e, r)).collect();
        self.has_prev = true;
        Ok(())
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
        self.step_relational(entities, None, context, proprio, prev_action, utility, effort, learn)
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
        self.validate_inputs(entities, context, prev_action, utility, effort)?;
        if let Some(ps) = pairs {
            let r = usize::from(self.config.rel_dim);
            for p in ps {
                val_bin_obs(&p.rel, r)?;
            }
        }
        if let Some(pr) = proprio {
            let pd = usize::from(self.config.proprio_dim);
            if pd == 0 { return Err(CoreError::LengthMismatch { expected: 0, got: pr.len() }); }
            val_bin_obs(pr, pd)?;
        }
        self.tick = self.tick.saturating_add(1);
        self.slot_switch_cd = self.slot_switch_cd.saturating_sub(1);
        let Some(ents) = entities else {
            self.clear_continuity();
            return Ok(RelStepOut {
                tick: self.tick, transition_valid: false, action_transition_valid: false,
                motor_slot: self.active_slot, motor_slots_total: self.slots.len(),
                rel_max_auth: self.rel_max_auth(), valence_auth: self.valence_gate.authority(),
                context_auth: self.context_gate.authority(), high_conf_error: false, rel_retracted: false,
            });
        };
        if utility > 0.0 { self.ticks_since_pos = 0; } else { self.ticks_since_pos = self.ticks_since_pos.saturating_add(1); }
        if !self.has_prev {
            self.reconnect(ents, context)?;
            if let Some(ps) = pairs { self.prev_pairs = ps.to_vec(); }
            return Ok(RelStepOut {
                tick: self.tick, transition_valid: false, action_transition_valid: false,
                motor_slot: self.active_slot, motor_slots_total: self.slots.len(),
                rel_max_auth: self.rel_max_auth(), valence_auth: self.valence_gate.authority(),
                context_auth: self.context_gate.authority(), high_conf_error: false, rel_retracted: false,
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
        let self_stalled_pre = if let Some(a) = prev_action && utility == 0.0 && vanished.is_empty() {
            let ai = usize::from(a);
            let pd = usize::from(self.config.proprio_dim);
            let slot = &self.slots[self.active_slot];
            if pd > 0 {
                let exp_move = slot.w_proprio[ai * pd..(ai + 1) * pd].iter().any(|&w| w >= 0.72);
                exp_move && proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0))
            } else {
                let exp_move = slot.act_moved_cnt[ai] >= 2;
                let any_non_chaotic = matched.iter().any(|&(pi, _)| !self.prev_entities[pi].is_chaotic());
                let all_unchanged = !matched.is_empty() && matched.iter()
                    .filter(|&&(pi, _)| !any_non_chaotic || !self.prev_entities[pi].is_chaotic())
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
                let any_expected_change = same_act_stuck || slot.rel_only_auth() < 0.25 || matched.iter().any(|&(pi, _)| {
                    let pe = &self.prev_entities[pi];
                    if any_non_chaotic && pe.is_chaotic() { return false; }
                    let close_enough = if self.wm_evt.is_active() {
                        (self.has_contact_peak_bits(&pe.rel) && self.event_score(&pe.rel) >= 0.30)
                            || self.predict_v(&pe.rel) >= 0.78
                    } else {
                        self.event_score(&pe.rel) >= 0.20 || self.predict_v(&pe.rel) >= 0.35
                    };
                    if close_enough {
                        return true;
                    }
                    let act_s = slot.encode_sep(&pe.rel, ai, r, mode, ed);
                    let pr = slot.predict_rel_from(&act_s, &pe.rel, ai, r);
                    pr.iter().zip(&pe.rel).any(|(&p, &b)| {
                        (p >= 0.5) != (b == 1) && (2.0 * p - 1.0).abs() >= 0.35
                    })
                });
                exp_move && all_unchanged && any_expected_change
            }
        } else {
            false
        };
        let proprio_moved_pre = proprio.is_some_and(|pr| pr.iter().any(|&b| b != 0));
        let tool_info = if let Some(ps) = pairs {
            self.update_indirect_tool_step(ents, ps, &matched, prev_action, self_stalled_pre, proprio_moved_pre, utility, learn)
        } else {
            indirect::ToolStepInfo { pushed_tool_id: None, pushed_tool_prev_idx: None, any_tool_hce: false }
        };
        hce |= tool_info.any_tool_hce;

        // 2. Utility & Content / Event-Relation learning (strictly when `utility != 0.0`).
        let mut is_vanish_pickup_event = false;
        let mut attributed_prev_idx: Option<usize> = None;
        let indirect_u_hce = self.try_indirect_utility_attribution(ents, &vanished, prev_action, utility, &tool_info, learn);
        if let Some(ihce) = indirect_u_hce {
            hce |= ihce;
        } else if utility != 0.0 {
            let vanished_hit = if !vanished.is_empty() {
                vanished.iter().copied().max_by(|&a, &b| {
                    let (ea, eb) = (self.event_score(&self.prev_entities[a].rel), self.event_score(&self.prev_entities[b].rel));
                    let (ha, hb) = (ea > 0.15, eb > 0.15);
                    ha.cmp(&hb)
                        .then_with(|| ea.total_cmp(&eb))
                        .then_with(|| self.prev_entities[a].age.cmp(&self.prev_entities[b].age))
                })
            } else { None };
            // In pixel arenas where a consumed stationary target (e.g. a respawned Door) re-appears
            // close enough to keep the same visual track ID, detect its sudden respawn jump at contact!
            let jumped_contact_hit = if vanished_hit.is_none()
                && self.config.use_subgoal
                && self.wm_evt.is_active()
                && !self.has_signed_mode()
            {
                matched.iter().copied()
                    .filter(|&(pi, ci)| {
                        let pe = &self.prev_entities[pi];
                        if pe.is_chaotic() || pe.passive_clk > 2 { return false; }
                        let ham = pe.rel.iter().zip(&ents[ci].rel).filter(|&(&x, &y)| x != y).count();
                        let ev0 = self.event_score(&pe.rel);
                        let ev1 = self.event_score(&ents[ci].rel);
                        ham >= 3
                            || (ev0 >= 0.35 && ev1 + 0.15 < ev0)
                            || (self.wm_evt.is_active() && self.entity_solid_prob(&pe.content) >= 0.25 && pe.rel != ents[ci].rel)
                    })
                    .max_by(|&(pi1, _), &(pi2, _)| {
                        let s1 = self.event_score(&self.prev_entities[pi1].rel) + self.predict_v(&self.prev_entities[pi1].rel);
                        let s2 = self.event_score(&self.prev_entities[pi2].rel) + self.predict_v(&self.prev_entities[pi2].rel);
                        s1.total_cmp(&s2)
                    })
                    .map(|(pi, _)| pi)
            } else { None };
            let target_pi = vanished_hit.or(jumped_contact_hit).or_else(|| {
                // Non-vanishing contact (e.g. Pong ball bounce): pick the active/moving entity.
                self.prev_entities.iter().enumerate().max_by(|(_, a), (_, b)| {
                    a.moved_recently.cmp(&b.moved_recently)
                        .then_with(|| self.signed_event_score(&a.rel).abs().total_cmp(&self.signed_event_score(&b.rel).abs()))
                        .then_with(|| a.age.cmp(&b.age))
                }).map(|(i, _)| i)
            });
            attributed_prev_idx = target_pi;

            if let Some(pi) = target_pi {
                let pe_content = self.prev_entities[pi].content.clone();
                let pe_rel = self.prev_entities[pi].rel.clone();
                // Distinguish genuine multi-entity item pickup/respawn (`vanished_hit || jumped_contact_hit`)
                // from non-vanishing bounce OR transient single-entity contact merge (`ents.is_empty()`).
                let is_vanished = (vanished_hit.is_some() || jumped_contact_hit.is_some()) && !ents.is_empty();
                is_vanish_pickup_event = is_vanished;
                let (plain_pre, plain_conf) = self.plain_content_val(&pe_content);

                let (sg_hce, suppress_plain_overwrite) = if is_vanished {
                    self.update_subgoal_on_utility(&pe_content, plain_pre, utility, learn)
                } else {
                    (false, false)
                };
                hce |= sg_hce;

                // Context-bound & plain content valence strictly belong to vanishing-contact events
                // (so non-vanishing relational bounces such as Pong hits never corrupt vanish valence).
                if is_vanished && !suppress_plain_overwrite {
                    // Context-bound vs plain prediction comparison BEFORE updating weights.
                    if let (Some(wm), Some(ec_mem)) = (self.wm_ctx.as_ref(), self.epi_ctx.as_mut()) && wm.is_active() {
                        let k_ctx = usize::from(self.config.context_dim);
                        let mut key = vec![0u8; k_ctx + pe_content.len()];
                        wm.write_bits_into(&mut key[..k_ctx]);
                        key[k_ctx..].copy_from_slice(&pe_content);
                        let (ctx_pre, ctx_conf) = ec_mem.query_signed(&key);
                        if learn {
                            let u_cl = utility.clamp(-1.0, 1.0);
                            let err_ctx = ((ctx_pre - u_cl).powi(2) * 0.5).min(1.0);
                            let err_plain = ((plain_pre - u_cl).powi(2) * 0.5).min(1.0);
                            let wrong_ctx = ctx_conf >= 0.45 && ctx_pre.abs() >= 0.25 && ctx_pre * u_cl < 0.0;
                            if ctx_conf >= 0.20 || (self.context_gate.authority() >= 0.30 && err_ctx > err_plain + 0.05) {
                                self.context_gate.observe(self.tick, err_ctx, err_plain, ctx_conf.max(0.50), wrong_ctx, Some(f64::from(err_ctx)));
                                // On high-confidence direct falsification where plain baseline also missed,
                                // decay stale context authority rather than staying frozen at high trust.
                                if wrong_ctx && err_ctx >= 0.65 && (err_plain - err_ctx).abs() <= 0.05 && self.context_gate.authority() >= 0.30 {
                                    self.context_gate.decay_absent(0.75);
                                }
                            } else {
                                self.context_gate.observe_uncomparable(ctx_conf, wrong_ctx, Some(f64::from(err_ctx)));
                                if self.context_gate.authority() >= 0.30 && ctx_conf < 0.15 && err_ctx >= 0.35 {
                                    self.context_gate.decay_absent(0.82);
                                }
                            }
                            let (_, _, c_hce) = ec_mem.write_signed(&key, u_cl);
                            hce |= c_hce;
                        } else if ctx_conf >= 0.45 && ctx_pre.abs() >= 0.25 && ctx_pre * utility < 0.0 {
                            hce = true;
                        }
                    }

                    if learn {
                        let u_cl = utility.clamp(-1.0, 1.0);
                        let err_m = ((plain_pre - u_cl).powi(2) * 0.5).min(1.0);
                        let err_null = (u_cl * u_cl * 0.5).min(1.0);
                        let wrong_p = plain_conf >= 0.45 && plain_pre.abs() >= 0.25 && plain_pre * u_cl < 0.0;
                        if plain_conf >= 0.20 {
                            self.valence_gate.observe(self.tick, err_m, err_null, plain_conf, wrong_p, Some(f64::from(err_m)));
                        } else {
                            self.valence_gate.observe_uncomparable(plain_conf, wrong_p, Some(f64::from(err_m)));
                        }
                        let (_, _, e_hce) = self.epi_plain.write_signed(&pe_content, u_cl);
                        hce |= e_hce;
                        if let Some(cx) = self.cortex.as_mut() && pe_content.len() == PATCH_DIM {
                            let mut pat = [0u8; PATCH_DIM];
                            pat.copy_from_slice(&pe_content);
                            let (_, _, c_hce) = cx.update(&pat, u_cl);
                            hce |= c_hce;
                        }
                    } else if plain_conf >= 0.45 && plain_pre.abs() >= 0.25 && plain_pre * utility < 0.0 {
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
                        if u_cl > 0.0 { self.vanish_pos_events = self.vanish_pos_events.saturating_add(1); }
                        let a = if self.vanish_events == 1 { 1.0 } else { EV_ALPHA };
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
                    let ev_now = self.event_score(&pe_rel);
                    self.rel_u_gate.observe(self.tick, (1.0 - ev_now).powi(2), 0.5, ev_now, false, Some(f64::from((1.0 - ev_now).powi(2))));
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
                if !v0.is_empty() { v_chain.push(v0); }
                for sp in pe_v_elig.iter().rev() {
                    if !sp.is_empty() { v_chain.push(sp.clone()); }
                }
                let (mut disc, mut lam) = (1.0f32, 1.0f32);
                for spikes in &v_chain {
                    let norm = spikes.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                    if is_vanish_pickup_event {
                        let pred = self.predict_v_from(spikes);
                        let step = (LR_V * 1.4 * lam / norm) * (disc - pred);
                        for &(j, v) in spikes { self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5); }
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
                if let Some(pi) = attributed_prev_idx && is_vanish_pickup_event {
                    let pe_rel = self.prev_entities[pi].rel.clone();
                    let slot = &mut self.slots[self.active_slot];
                    let act_v = slot.encode_val(&pe_rel, ai, r, mode, ed);
                    if !act_v.is_empty() {
                        let norm = act_v.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        // Exact action that produced the vanishing contact gets strong positive advantage `+1.0`!
                        let row = ai * H_ACT;
                        let hid = act_v.iter().map(|&(j, v)| slot.w_out_succ[row + j] * v).sum::<f32>().clamp(-1.0, 1.0);
                        let step = (LR_ADV * 1.5 / norm) * (1.0 - hid);
                        for &(j, v) in &act_v { slot.w_out_succ[row + j] = (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5); }
                        MotorSlot::update_lin(&mut slot.w_lin_adv, &pe_rel, ai, na, r, 1.0, LR_LIN * 1.4);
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
            let prev_rets: Vec<u64> = self.slots[self.active_slot].rel_gates.iter().map(|g| g.retractions).collect();
            // Pre-step multi-step detour continuation check (strictly when adjacent to a known solid
            // obstacle, no existing WM commitment, and an executed action is advancing cleanly).
            let mut candidate_wm_suffix: Vec<u16> = Vec::new();
            if let Some(a) = prev_action
                && utility == 0.0
                && self.config.use_multistep_block
                && !self.has_signed_mode()
                && self.wm_plan.is_empty()
                && self.prev_entities.iter().any(|p| self.entity_solid_prob(&p.content) >= 0.25 && self.event_score(&p.rel) >= 0.30)
            {
                let pre_ents: Vec<EntityObs> = self.prev_entities.iter()
                    .map(|p| EntityObs { id: p.id, content: p.content.clone(), rel: p.rel.clone() })
                    .collect();
                if let Ok(Some((pl, suf))) = self.query_plan_with_suffix(&pre_ents, false)
                    && pl.best_action == a && !suf.is_empty()
                {
                    candidate_wm_suffix = suf;
                }
            }
            let mut matched_v_spikes: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            let mut matched_err_e: Vec<(usize, f32)> = Vec::new();
            let self_stalled = self_stalled_pre;
            // Factorized blocking discovery: when an expected-move action stalls with `utility == 0.0`,
            // credit proximal non-collectible entity content (`solid_mem`) & per-slot blocking relation (`w_block`);
            // when the action succeeds cleanly (`!self_stalled`), contrastively clear non-blocking relations to `0.0`.
            let mut blocked_by_entity = false;
            if let Some(a) = prev_action && self.config.use_multistep_block {
                let ai = usize::from(a);
                if self_stalled {
                    let mut cands: Vec<(usize, f32, f32, bool)> = Vec::new();
                    let slot_ref = &self.slots[self.active_slot];
                    for &(pi, _) in &matched {
                        let pe = &self.prev_entities[pi];
                        if pe.is_chaotic() || pe.content_flip_ema >= 0.20 { continue; }
                        if self.vanish_events == 0 { continue; }
                        let ev = self.event_score(&pe.rel);
                        let vp = self.predict_v(&pe.rel);
                        let r1_pred = self.imagine_step_rel(slot_ref, &pe.rel, ai);
                        let r1_ones = r1_pred.iter().filter(|&&b| b != 0).count();
                        let pe_ones = pe.rel.iter().filter(|&&b| b != 0).count();
                        let wm_active = self.config.use_subgoal && self.wm_evt.is_active();
                        let std_contact = ev >= 0.40 || vp >= 0.88;
                        let rare_lift = self.rare_contact_lift(&pe.rel);
                        let h_stayed = r1_pred == pe.rel;
                        let ortho_contact = self.config.use_subgoal
                            && self.vanish_events < 6
                            && ev >= 0.20
                            && self.has_contact_peak_bits(&pe.rel)
                            && (vp >= 0.55 || r1_ones + 2 <= pe_ones);
                        // Pure-relational orthogonal wall contact when early pickups were 1-sided:
                        // entity shares a rare universal contact bit (`lift >= 0.70`) AND `H_act` has
                        // never observed `pe.rel` moving cleanly under `ai` (`h_stayed`).
                        let ortho_wall_block = !wm_active
                            && self.vanish_events >= 1
                            && ev >= 0.20
                            && rare_lift >= 0.70
                            && h_stayed;
                        // Require true contact adjacency (`d == 1`): preserve exact `pure-relgraph-v1`
                        // wall discovery on `std_contact && !wm_active` (`RG6a`), add 1-sided
                        // orthogonal wall contact (`ortho_wall_block`), while enforcing strict
                        // peak-bit + head-on filtering whenever `wm_active` or `ortho_contact` runs.
                        let contact_ok = if wm_active {
                            self.has_contact_peak_bits(&pe.rel) && (std_contact || ortho_contact)
                        } else {
                            std_contact || ortho_contact || ortho_wall_block
                        };
                        if !contact_ok { continue; }
                        let act_v = slot_ref.encode_val(&pe.rel, ai, r, mode, ed);
                        let adv_toward = slot_ref.predict_adv_from(&act_v, &pe.rel, ai, r);
                        let (pv, pc) = self.plain_content_val(&pe.content);
                        let (sv, sc) = self.solid_mem.as_ref().map_or((0.0, 0.0), |sm| sm.query_signed(&pe.content));
                        let need_strict_dir = wm_active
                            || (!std_contact && (ortho_contact || ortho_wall_block))
                            || (pc >= 0.25 && pv.abs() >= 0.25)
                            || (sc >= 0.30 && sv < -0.25);
                        let mut better_dir = false;
                        let mut strict_better_dir = false;
                        if need_strict_dir {
                            for oa in 0..na {
                                if oa == ai || slot_ref.is_passive_action(oa) { continue; }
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
                        // Once motor dynamics are reliable (`rel_only_auth >= 0.30`) and perpendicular/away
                        // arena-border stalls are already filtered (`!better_dir && !v_away`), stalling
                        // straight into a previously-passable/rewarding entity (`Door`) is direct causal
                        // proof it is currently locked/solid. Require peak contact bits so unconditional
                        // food (`!wm_active`) is never misclassified as solid on side/border stalls.
                        let head_on = self.has_contact_peak_bits(&pe.rel)
                            && (adv_toward >= 0.25
                                || (slot_ref.rel_only_auth() >= 0.30 && adv_toward >= -0.05 && !better_dir && !v_away));
                        if pc >= 0.25 && pv.abs() >= 0.25 && !(self.config.use_subgoal && head_on) {
                            continue;
                        }
                        if sc >= 0.30 && sv < -0.25 && !(self.config.use_subgoal && head_on) {
                            continue;
                        }
                        let stay_bonus = if !wm_active && slot_ref.rel_only_auth() >= 0.35 && (h_stayed || r1_ones < pe_ones) {
                            0.60
                        } else {
                            0.0
                        };
                        let prox = ev + vp + 0.35 * adv_toward + 0.50 * rare_lift + stay_bonus;
                        cands.push((pi, prox, adv_toward, strict_better_dir));
                    }
                    // Credit ONLY the single closest adjacent entity in the direction of motion.
                    if let Some((best_pi, _, best_adv, best_strict_better)) = cands.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                        blocked_by_entity = true;
                        let ct = self.prev_entities[best_pi].content.clone();
                        let rl = self.prev_entities[best_pi].rel.clone();
                        let stall_hce = if !best_strict_better || best_adv >= 0.20 {
                            self.update_subgoal_on_stall(&ct, ents, best_adv)
                        } else {
                            false
                        };
                        hce |= stall_hce;
                        let is_live_tool = self.config.use_indirect_tool && {
                            let (tv, tc) = self.tool_mem.query_signed(&ct);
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
                    }
                } else {
                    for &(pi, _) in &matched {
                        if self.entity_solid_prob(&self.prev_entities[pi].content) < 0.25 { continue; }
                        let pe_rel = self.prev_entities[pi].rel.clone();
                        let slot = &mut self.slots[self.active_slot];
                        let act_s = slot.encode_sep(&pe_rel, ai, r, mode, ed);
                        slot.update_block_from(&act_s, ai, 0.0, 0.25);
                    }
                }
            }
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
                for x in &mut self.wm_inhibit { *x *= 0.45; }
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
                            if self.wm_explore_ttl == 0 { self.wm_explore_act = None; }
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
            let passive_step = !proprio_moved && (prev_action.is_none()
                || self_stalled
                || prev_action.is_some_and(|a| self.slots[self.active_slot].is_passive_action(usize::from(a)))
                || proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0)));
            let pass_m_step: Vec<bool> = (0..na).map(|a| self.slots[self.active_slot].is_passive_action(a)).collect();
            let ctrl_w_step: Vec<f32> = if self.has_signed_mode() { (0..r).map(|k| self.ctrl_weight(k)).collect() } else { Vec::new() };
            let signed_w_step: Vec<f32> = if self.has_signed_mode() { self.signed_rel_weights() } else { Vec::new() };
            for &(pi, ci) in &matched {
                let pe_rel = self.prev_entities[pi].rel.clone();
                let pe_prev_rel = self.prev_entities[pi].prev_rel.clone();
                let pe_has_prev = self.prev_entities[pi].has_prev_rel;
                let pe_bwd = self.prev_entities[pi].bwd_mask.clone();
                let is_chaotic = self.prev_entities[pi].is_chaotic();
                let cur_rel = &ents[ci].rel;
                let hamming = pe_rel.iter().zip(cur_rel).filter(|&(&x, &y)| x != y).count();
                let jumped = utility != 0.0 || hamming > 10;
                let (pw_best, pw_hist, w_act) = self.predict_world(&pe_prev_rel, &pe_rel, pe_has_prev);
                // Quarantine confirmed chaotic Noisy-TV distractors from corrupting motor/world models
                // while still tracking residual error so recovery remains possible if chaos ceases.
                if is_chaotic {
                    let mse_w: f32 = cur_rel.iter().enumerate().take(r).map(|(k, &b)| (pw_best[k] - f32::from(b)).powi(2)).sum::<f32>() / r.max(1) as f32;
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
                if !v_act_prev.is_empty() { matched_v_spikes.push((ci, v_act_prev.clone())); }
                if passive_step && !jumped && cur_rel.as_slice() != pe_rel.as_slice() {
                    let slot_p = &mut self.slots[self.active_slot];
                    if slot_p.pas_bit_flip_ema.len() == r {
                        for k in 0..r {
                            slot_p.pas_bit_flip_ema[k] = 0.96 * slot_p.pas_bit_flip_ema[k] + 0.04 * f32::from(u8::from(cur_rel[k] != pe_rel[k]));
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
                    let diff_frac = cur_rel.iter().zip(&pe_rel).filter(|&(&x, &y)| x != y).count() as f32 / r.max(1) as f32;
                    if !self_stalled {
                        slot.act_change_ema[ai] = 0.90 * slot.act_change_ema[ai] + 0.10 * diff_frac;
                        slot.act_change_n[ai] = slot.act_change_n[ai].saturating_add(1);
                        if diff_frac > 0.0 { slot.act_moved_cnt[ai] = slot.act_moved_cnt[ai].saturating_add(1); }
                        if !pass_m_step[ai] && !jumped && cur_rel.as_slice() != pe_rel.as_slice() && slot.act_bit_flip_ema.len() == r {
                            slot.act_bit_samples = slot.act_bit_samples.saturating_add(1);
                            for k in 0..r {
                                slot.act_bit_flip_ema[k] = 0.96 * slot.act_bit_flip_ema[k] + 0.04 * f32::from(u8::from(cur_rel[k] != pe_rel[k]));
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
                    let repeated_stall = self_stalled || (cur_rel.as_slice() == pe_rel.as_slice() && pe_has_prev && pe_rel == pe_prev_rel);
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
                            let pre_obs = slot.rel_gates[k].distinguishable;
                            slot.rel_gates[k].observe(self.tick, ea, ew, conf, wrong, Some(f64::from((pa_pred[k] - y).powi(2))));
                            if slot.rel_gates[k].distinguishable > pre_obs {
                                slot.rel_last_obs_tick[k] = self.tick;
                            }
                            if slot.rel_gates[k].authority() >= 0.50 { slot.ever_mature[k] = true; }
                        }
                    }
                    matched_err_e.push((ci, mse_a.min(mse_w) / r.max(1) as f32));
                    // Update `H_act` relation transition weights (pattern-separated assembly) on clean non-stalled moves.
                    // Metaplasticity: fast acquisition (`0.75`) on fresh/immature slots, consolidated slow drift (`0.25`)
                    // once mature so silent motor remaps produce crisp falsification instead of in-place smearing!
                    if !act_sep.is_empty() && !self_stalled {
                        let consolidated = slot.peak_max_auth >= 0.65 && slot.updates >= 80
                            && (self.config.proprio_dim == 0 || slot.total_act_visits() >= 45);
                        let lr_rel = if consolidated { 0.25 } else { LR_ACT_REL };
                        let norm = act_sep.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        let ab = ai * r * H_ACT;
                        for (k, &ck) in cur_rel.iter().enumerate().take(r) {
                            let step = (lr_rel / norm) * (f32::from(ck) - pa_pred[k]);
                            let row = ab + k * H_ACT;
                            for &(j, v) in &act_sep {
                                slot.w_out_rel[row + j] = (slot.w_out_rel[row + j] + step * v).clamp(-1.5, 1.5);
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
                            let hid = act_val.iter().map(|&(j, v)| slot.w_out_succ[row + j] * v).sum::<f32>().clamp(-1.0, 1.0);
                            if !self_stalled && dv.abs() > 0.012 {
                                let is_fresh = slot.updates < 120 || (self.config.proprio_dim > 0 && slot.total_act_visits() < 45);
                                let fresh_mul = if is_fresh { 1.6 } else { 1.0 };
                                let tgt_adv = (dv * 9.0).clamp(-1.0, 1.0);
                                let step = (LR_ADV * fresh_mul / norm) * (tgt_adv - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_succ[row + j] = (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                                MotorSlot::update_lin(&mut slot.w_lin_adv, &pe_rel, ai, na, r, tgt_adv, LR_LIN * fresh_mul);
                            } else if self_stalled {
                                let step = (LR_ADV * 0.25 / norm) * (0.0 - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_succ[row + j] = (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                            }
                        }
                        if !self_stalled && !pass_m_step[ai] && self.pos_events >= 1 && self.pos_events > self.vanish_pos_events && self.neg_events >= 1 {
                            let dvs = vs_cur - vs_prev;
                            if dvs.abs() > 0.010 {
                                slot.sign_updates = slot.sign_updates.saturating_add(1);
                                let tgt_s = (dvs * 8.0).clamp(-1.0, 1.0);
                                let active_m: Vec<bool> = pass_m_step.iter().map(|&p| !p).collect();
                                MotorSlot::update_lin_ctrl(&mut slot.w_lin_sign, &pe_rel, &ctrl_w_step, &signed_w_step, &active_m, ai, r, tgt_s, 0.25);
                            }
                        }
                    }
                } else {
                    let mse_w: f32 = cur_rel.iter().enumerate().take(r).map(|(k, &b)| (pw_best[k] - f32::from(b)).powi(2)).sum::<f32>() / r.max(1) as f32;
                    matched_err_e.push((ci, mse_w));
                }
                // Gentle TD-0 maintenance on action-independent `V(rel)` and `V_signed(rel)`
                // strictly across genuine state transitions (never self-loop `V(s) <- γ V(s)`
                // when stalled against walls/borders or when only uncontrollable channels moved!).
                if !v_act_prev.is_empty() {
                    let norm = v_act_prev.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                    if self.vanish_events > 0 {
                        let ev_cur = self.event_score(cur_rel);
                        let tgt = SUCC_GAMMA * v_cur.max(if ev_cur >= 0.55 { 0.85 * ev_cur } else { 0.0 });
                        let step = (LR_V * 0.16 / norm) * (tgt - v_prev);
                        for &(j, v) in &v_act_prev {
                            self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5);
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
                            ctrl_w_step.get(k).copied().unwrap_or(0.0) > 0.10 && cur_rel[k] != pe_rel[k]
                        });
                        if sg_prev >= 0.20 || (!self_stalled && ctrl_moved) {
                            let tgt = sg_prev.max(0.0).max(SUCC_GAMMA * vs_cur.max(sg_cur.max(0.0))).clamp(0.0, 1.0);
                            let norm_cw: f32 = pe_rel.iter().enumerate().take(r)
                                .filter(|&(_, &b)| b != 0)
                                .map(|(k, _)| { let c = self.ctrl_weight(k); if c > 0.10 { c * c } else { 0.0 } })
                                .sum();
                            if norm_cw > 1e-4 {
                                let step = (0.30 / norm_cw) * (tgt - vs_prev);
                                for (k, &b) in pe_rel.iter().enumerate().take(r) {
                                    if b != 0 {
                                        let cw = self.ctrl_weight(k);
                                        if cw > 0.10 {
                                            self.w_lin_vs[k] = (self.w_lin_vs[k] + step * cw).clamp(-1.0, 1.0);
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
            let prev_p_rets: Vec<u64> = self.slots[self.active_slot].proprio_gates.iter().map(|g| g.retractions).collect();
            if let (Some(a), Some(pr)) = (prev_action, proprio) && !self_stalled {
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
                        if wrong { any_p_hce = true; } else { any_p_ok = true; }
                    }
                    slot.proprio_gates[k].observe(self.tick, ea, ew, conf, wrong, Some(f64::from((pa_p - y).powi(2))));
                    if slot.proprio_gates[k].authority() >= 0.50 { slot.proprio_ever_mature[k] = true; }
                    // Cerebellar metaplasticity: slow consolidated drift (`0.08`) once mature so
                    // genuine motor remaps produce crisp falsification instead of in-place smearing!
                    let lr_p = if slot.proprio_ever_mature[k] && slot.updates >= 80 { 0.08 } else { 0.40 };
                    slot.w_proprio[idx] = (pa_p + lr_p * (y - pa_p)).clamp(0.0, 1.0);
                    self.proprio_base_p[k] = (pb_p + 0.05 * (y - pb_p)).clamp(0.0, 1.0);
                }
                if any_p_hce {
                    slot.ctrl_hce_streak = slot.ctrl_hce_streak.saturating_add(1).min(32);
                } else if any_p_ok {
                    slot.ctrl_hce_streak = slot.ctrl_hce_streak.saturating_sub(2);
                }
            } else if let Some(pr) = proprio {
                for (k, &yk_b) in pr.iter().enumerate().take(usize::from(self.config.proprio_dim)) {
                    self.proprio_base_p[k] = (self.proprio_base_p[k] + 0.05 * (f32::from(yk_b) - self.proprio_base_p[k])).clamp(0.0, 1.0);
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
                    .map(|k| self.slots[self.active_slot].act_bit_samples < 20 || self.ctrl_weight(k) >= 0.35)
                    .collect();
                let any_rel_ret = self.slots[self.active_slot].rel_gates.iter().zip(&prev_rets).enumerate()
                    .any(|(k, (g, &pr))| ctrl_ok[k] && g.retractions > pr);
                let any_p_ret = self.slots[self.active_slot].proprio_gates.iter().zip(&prev_p_rets).any(|(g, &pr)| g.retractions > pr);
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
                let p_ever = self.slots[self.active_slot].proprio_ever_mature.iter().filter(|&&b| b).count();
                let p_cur_max = self.slots[self.active_slot].proprio_gates.iter().map(AuthorityGate::authority).fold(0.0f32, f32::max);
                let cerebellar_contradiction = p_ever >= 2
                    && self.slots[self.active_slot].updates >= 80
                    && self.slots[self.active_slot].ctrl_hce_streak >= 6
                    && p_cur_max < 0.72;
                if any_ret || cerebellar_contradiction {
                    if any_ret { rel_retracted = true; }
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
                    slot.recent_ret_bits.retain(|&(t, _)| now_t.saturating_sub(t) <= 48);
                    slot.recent_p_ret_bits.retain(|&(t, _)| now_t.saturating_sub(t) <= 48);
                    let mut seen_bits: Vec<usize> = Vec::new();
                    for &(_, k) in &slot.recent_ret_bits {
                        if !seen_bits.contains(&k) { seen_bits.push(k); }
                    }
                    let distinct_rets = seen_bits.len();
                    let mut seen_p_bits: Vec<usize> = Vec::new();
                    for &(_, k) in &slot.recent_p_ret_bits {
                        if !seen_p_bits.contains(&k) { seen_p_bits.push(k); }
                    }
                    let distinct_p_rets = seen_p_bits.len();
                    // Cerebellar reafference protection: when proprioception is mature, calm, and
                    // uncontradicted, autonomous external motion (e.g. Pong ball) has ZERO vote!
                    let proprio_healthy = p_ever >= 1 && p_cur_max >= 0.65 && distinct_p_rets == 0 && slot.ctrl_hce_streak < 3;
                    let proprio_collapse = p_ever >= 2 && slot.updates >= 80 && (p_cur_max < 0.25 || distinct_p_rets >= 2);
                    let rel_collapse = !proprio_healthy && slot.peak_max_auth >= 0.65 && slot.updates >= 80
                        && (cur_max < 0.25 || (distinct_rets >= 3 && slot.rel_err_ema >= 0.085) || (distinct_rets >= 2 && slot.rel_err_ema >= 0.10));
                    if (cerebellar_contradiction || proprio_collapse || rel_collapse) && self.slot_switch_cd == 0 && self.config.max_motor_slots > 1 {
                        self.switch_or_allocate_slot();
                    }
                }
            }

            // Continuous opportunistic epistemic neuromodulator (`epistemic_drive`) + Noisy-TV habituation:
            if self.config.use_active_verify {
                if prev_action.is_some() {
                    let slot = &self.slots[self.active_slot];
                    let auth_now = if self.has_signed_mode() { slot.max_auth() } else { slot.rel_only_auth() };
                    let vol_now = slot.mature_max_volatility();
                    let auth_tgt = if slot.min_act_visits() >= 4 { 0.30 } else { 0.42 };
                    let need_auth = ((auth_tgt - auth_now) / auth_tgt).clamp(0.0, 1.0);
                    let need_vol = if vol_now >= 0.38 { ((vol_now - 0.32) / 0.35).clamp(0.0, 1.0) } else { 0.0 };
                    let need = need_auth.max(need_vol);
                    if auth_now > self.epistemic_peak_auth + 0.04 {
                        self.epistemic_peak_auth = auth_now;
                        self.epistemic_habit = (self.epistemic_habit * 0.50).max(0.0);
                    } else if self.epistemic_active && need > 0.15 {
                        let all_chaotic = !ents.is_empty() && ents.iter().all(|e| self.is_entity_chaotic(e.id));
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
            if utility == 0.0 && let Some(cx) = self.cortex.as_mut() && let Some((kh, val, _)) = self.epi_plain.reactivate_one() && kh.len() == PATCH_DIM {
                let mut pat = [0u8; PATCH_DIM];
                pat.copy_from_slice(&kh);
                cx.update_replay(&pat, val, 0.25);
            }

            // Advance event-gated working-memory context AFTER attributing tick `t` utility to tick `t-1` context!
            if let (Some(wm), Some(ctx)) = (self.wm_ctx.as_mut(), context) {
                wm.step(ctx);
            }
            if utility == 0.0 {
                self.update_wm_evt_zero_step(ents, &matched, &vanished, prev_action, self_stalled, true);
            }
            if let Some(ps) = pairs {
                self.advance_pair_traces(ps, true);
            } else {
                self.prev_pairs.clear();
                self.prev_pair_v_elig.clear();
            }

            // Update tracked previous entities + local synaptic eligibility traces for next tick.
            let mut next_prev = Vec::with_capacity(ents.len());
            for (ci, e) in ents.iter().enumerate() {
                if let Some(old) = self.prev_entities.iter().find(|p| p.id == e.id) {
                    let moved = old.rel != e.rel;
                    let jumped = utility != 0.0 || old.rel.iter().zip(&e.rel).filter(|&(&x, &y)| x != y).count() > 10;
                    let (passive_clk, bwd_mask, fwd_hint, onset_pclk, chain_dwell) =
                        self.advance_entity_async(old, &e.rel, passive_step, jumped);
                    let mut v_elig = old.v_elig.clone();
                    if let Some((_, sp)) = matched_v_spikes.iter().find(|(idx, _)| *idx == ci) {
                        if v_elig.len() >= ELIG_LEN { v_elig.remove(0); }
                        v_elig.push(sp.clone());
                    }
                    let err_e = matched_err_e.iter().find(|(idx, _)| *idx == ci).map_or(old.chaos_ema, |&(_, v)| v);
                    let chaos_ema = 0.85 * old.chaos_ema + 0.15 * err_e;
                    let rel_flip = e.rel.iter().zip(&old.rel).filter(|&(&a, &b)| a != b).count() as f32 / r.max(1) as f32;
                    let rel_flip_ema = 0.85 * old.rel_flip_ema + 0.15 * rel_flip;
                    let c_flip = if e.content.is_empty() {
                        0.0
                    } else {
                        e.content.iter().zip(&old.content).filter(|&(&a, &b)| a != b).count() as f32 / e.content.len() as f32
                    };
                    let content_flip_ema = 0.85 * old.content_flip_ema + 0.15 * c_flip;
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
        } else {
            // Frozen (`learn == false`): advance only transient sensory continuity & WM, zero weight/trace drift.
            let proprio_moved_fr = proprio.is_some_and(|pr| pr.iter().any(|&b| b != 0));
            let passive_fr = !proprio_moved_fr && (prev_action.is_none()
                || prev_action.is_some_and(|a| self.slots[self.active_slot].is_passive_action(usize::from(a)))
                || proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0)));
            if let (Some(wm), Some(ctx)) = (self.wm_ctx.as_mut(), context) {
                wm.step(ctx);
            }
            if utility == 0.0 {
                self.update_wm_evt_zero_step(ents, &matched, &vanished, prev_action, self_stalled_pre, false);
            }
            if let Some(ps) = pairs {
                self.advance_pair_traces(ps, false);
            } else {
                self.prev_pairs.clear();
                self.prev_pair_v_elig.clear();
            }
            let mut next_prev = Vec::with_capacity(ents.len());
            for e in ents {
                if let Some(old) = self.prev_entities.iter().find(|p| p.id == e.id) {
                    let jumped = utility != 0.0 || old.rel.iter().zip(&e.rel).filter(|&(&x, &y)| x != y).count() > 10;
                    let (passive_clk, bwd_mask, fwd_hint, onset_pclk, chain_dwell) =
                        self.advance_entity_async(old, &e.rel, passive_fr, jumped);
                    next_prev.push(TrackedPrev {
                        id: e.id,
                        content: e.content.clone(),
                        rel: e.rel.clone(),
                        prev_rel: old.rel.clone(),
                        has_prev_rel: true,
                        age: old.age.saturating_add(1),
                        moved_recently: old.rel != e.rel,
                        passive_clk,
                        bwd_mask,
                        fwd_hint,
                        onset_pclk,
                        chain_dwell,
                        chaos_ema: old.chaos_ema,
                        rel_flip_ema: old.rel_flip_ema,
                        content_flip_ema: old.content_flip_ema,
                        v_elig: Vec::new(),
                    });
                } else {
                    next_prev.push(TrackedPrev::fresh(e, r));
                }
            }
            self.prev_entities = next_prev;
        }

        Ok(RelStepOut {
            tick: self.tick,
            transition_valid: true,
            action_transition_valid: atv,
            motor_slot: self.active_slot,
            motor_slots_total: self.slots.len(),
            rel_max_auth: self.rel_max_auth(),
            valence_auth: self.valence_gate.authority(),
            context_auth: self.context_gate.authority(),
            high_conf_error: hce,
            rel_retracted,
        })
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
        self.tool_probe_budget = 0;
        self.tool_probe_last_act = None;
        self.tool_probe_same_dir_streak = 0;
    }

    /// Read-only snapshot of learned weights, gates, and counters for frozen `learn=false` checks.
    pub fn learned_fingerprint_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(
            (&self.action_updates, &self.w_out_world, &self.w_exit_delta, &self.w_out_exit_ctx, &self.world_gates, &self.w_out_v, &self.w_lin_vs),
            (&self.slots, &self.active_slot, &self.slot_switches, &self.bg_rel, &self.vanish_rel, &self.pos_rel, &self.neg_rel),
            (&self.epi_plain, &self.epi_ctx, &self.solid_mem, &self.cortex, &self.valence_gate, &self.context_gate, &self.act_effort, &self.epistemic_active, &self.verify_episodes, &self.verify_handbacks, &self.verify_aborts),
            (&self.epi_evt, &self.solid_evt, &self.subgoal_mem, &self.evt_ctx_gate, &self.subgoal_gate, &self.zero_vanish_events, &self.tool_mem, &self.tool_gate, &self.indirect_val_mem, &self.tool_goal_gate),
            (&self.tool_probe_budget, &self.tool_probe_episodes, &self.tool_spontaneous_wins, &self.tool_probe_wins, &self.tool_probe_steps, &self.tool_probe_handbacks, &self.tool_probe_aborts),
        ))
        .map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn validate_state(&self) -> Result<(), CoreError> {
        self.config.validate()?;
        let (r, p, na) = (usize::from(self.config.rel_dim), usize::from(self.config.proprio_dim), usize::from(self.config.num_actions));
        let h_exit = r.saturating_mul(r.saturating_sub(1)).min(H_EXIT_MAX);
        if self.w_in_world.len() != H_WORLD * 2 * r || self.w_out_world.len() != r * H_WORLD || self.exit_synapses.len() != h_exit || self.exit_m_off.len() != r + 1 || self.w_exit_delta.len() != r * h_exit || self.w_in_exit_ctx.len() != H_EXIT_CTX * 3 * r || self.w_out_exit_ctx.len() != r * H_EXIT_CTX || self.world_gates.len() != r || self.w_in_v.len() != H_VAL * r || self.w_out_v.len() != H_VAL || self.w_lin_vs.len() != r || self.proprio_base_p.len() != p || self.slots.is_empty() || self.active_slot >= self.slots.len() || self.act_effort.len() != na || self.wm_inhibit.len() != na {
            return Err(CoreError::Serialization("RelGraph dimension mismatch".into()));
        }
        if self.exit_m_off[0] != 0 || self.exit_m_off[r] != h_exit
            || self.exit_m_off.windows(2).any(|w| w[0] > w[1])
            || self.exit_synapses.iter().any(|&[m, b]| usize::from(m) >= r || usize::from(b) >= r || m == b)
        {
            return Err(CoreError::Serialization("RelGraph invalid CSR exit_synapses".into()));
        }
        for sl in &self.slots {
            if sl.w_in_act.len() != na * H_ACT * r || sl.w_out_rel.len() != na * r * H_ACT || sl.w_out_succ.len() != na * H_ACT || sl.w_lin_adv.len() != na * r || sl.w_lin_sign.len() != na * r || sl.w_lin_rel.len() != na * r * r || sl.w_out_block.len() != na * H_ACT || sl.w_proprio.len() != na * p || sl.proprio_gates.len() != p || sl.proprio_ever_mature.len() != p || sl.rel_gates.len() != r || sl.rel_last_obs_tick.len() != r || sl.act_visits.len() != na || sl.act_last_tick.len() != na || sl.act_stall_cd.len() != na || sl.act_change_ema.len() != na || sl.act_change_n.len() != na || sl.act_moved_cnt.len() != na || sl.push_pose.len() != na * r || sl.push_pose_n.len() != na {
                return Err(CoreError::Serialization("RelGraph MotorSlot dimension mismatch".into()));
            }
        }
        for p in &self.prev_pairs {
            val_bin_obs(&p.rel, r)?;
        }
        for e in &self.prev_entities {
            if e.content.len() != usize::from(self.config.content_dim) || e.rel.len() != r {
                return Err(CoreError::Serialization("RelGraph prev_entities mismatch".into()));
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
        let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        s.validate_state()?;
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_rel_1d(dx: i32) -> Vec<u8> {
        let d = dx.abs();
        vec![
            u8::from(dx < 0), u8::from(dx == 0), u8::from(dx > 0),
            u8::from(d == 0), u8::from(d == 1), u8::from((2..=3).contains(&d)), u8::from(d >= 4),
            u8::from(dx == -1), u8::from(dx == 1), u8::from(dx <= -2), u8::from(dx >= 2), 1,
        ]
    }

    #[test]
    fn relgraph_ed_parity_ro_checkpoint_actionless_noise_movie_and_frozen_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let c0 = RelConfig::new(16, 12, 4, 9910, mode).with_context(8).with_event_driven(false);
            let c1 = c0.with_event_driven(true);
            let (mut g0, mut g1) = (RelGraph::new(c0).unwrap(), RelGraph::new(c1).unwrap());
            let mut p1 = vec![0u8; 16]; p1[0] = 1; p1[1] = 1;
            let mut p2 = vec![0u8; 16]; p2[0] = 1; p2[4] = 1;
            let mut rng = 9910u64;
            let mut nu = || -> u32 { rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (rng >> 32) as u32 };
            let (mut x_self, mut x_a, mut x_b, mut pa, mut u) = (4i32, 7i32, 1i32, None::<u16>, 0.0f32);
            let mk_ents = |xs: i32, xa: i32, xb: i32| -> Vec<EntityObs> {
                vec![
                    EntityObs { id: 1, content: p1.clone(), rel: mk_rel_1d(xa - xs) },
                    EntityObs { id: 2, content: p2.clone(), rel: mk_rel_1d(xb - xs) },
                ]
            };
            let ctx0 = [1u8, 0, 1, 0, 0, 0, 0, 0];
            let e0 = mk_ents(x_self, x_a, x_b);
            g0.reconnect(&e0, Some(&ctx0)).unwrap();
            g1.reconnect(&e0, Some(&ctx0)).unwrap();
            for t in 1..=120usize {
                let ents = mk_ents(x_self, x_a, x_b);
                let miss = t == 40;
                let eo = (!miss).then_some(ents.as_slice());
                let co = (t == 1 || t == 60).then_some(&ctx0[..]).or_else(|| (!miss).then_some(&[0u8; 8][..]));
                let r0 = g0.step(eo, co, pa, u, 0.01, true).unwrap();
                let r1 = g1.step(eo, co, pa, u, 0.01, true).unwrap();
                assert_eq!(r0, r1, "ED parity mismatch at tick {t} in {mode:?}");
                let a = (nu() % 4) as u16;
                let dx = match a { 0 => -1, 1 => 1, _ => 0 };
                x_self = (x_self + dx).clamp(0, 8);
                u = if x_self == x_a { x_a = if x_self < 4 { 7 } else { 1 }; 1.0 } else if x_self == x_b { x_b = if x_self < 4 { 8 } else { 0 }; -1.0 } else { 0.0 };
                pa = (!miss).then_some(a);
            }
            // Read-only query + checkpoint exact continuation + frozen learn=false.
            let snap = g1.save_bytes().unwrap();
            let fp0 = g1.learned_fingerprint_bytes().unwrap();
            let cur = mk_ents(x_self, x_a, x_b);
            let _ = g1.query_plan(&cur).unwrap();
            let _ = g1.query_curiosity(&cur).unwrap();
            let _ = g1.query_transition(&cur[0].rel, 0).unwrap();
            let _ = g1.query_world_rollout(cur[0].id, &cur[0].rel, 4).unwrap();
            let _ = g1.query_content_val(&p1).unwrap();
            let _ = g1.query_content_solid(&p1).unwrap();
            assert_eq!(g1.save_bytes().unwrap(), snap, "RO query mutated RelGraph");
            let mut g_ck = RelGraph::load_bytes(&snap).unwrap();
            let mut g_fr = RelGraph::load_bytes(&snap).unwrap();
            for t in 121..=150usize {
                let ents = mk_ents(x_self, x_a, x_b);
                let a = (t % 4) as u16;
                assert_eq!(g1.step(Some(&ents), Some(&[0; 8]), Some(a), 0.0, 0.01, true).unwrap(),
                           g_ck.step(Some(&ents), Some(&[0; 8]), Some(a), 0.0, 0.01, true).unwrap());
                let _ = g_fr.step(Some(&ents), Some(&[0; 8]), Some(a), 1.0, 0.01, false).unwrap();
                x_self = (x_self + if a == 0 { -1 } else if a == 1 { 1 } else { 0 }).clamp(0, 8);
            }
            assert_eq!(g1.save_bytes().unwrap(), g_ck.save_bytes().unwrap());
            assert_eq!(g_fr.learned_fingerprint_bytes().unwrap(), fp0);

            // Actionless, pure noise, and deterministic uncontrollable movie walls.
            let mut ga = RelGraph::new(RelConfig::new(16, 12, 4, 9911, mode)).unwrap();
            let mut gn = RelGraph::new(RelConfig::new(16, 12, 4, 9912, mode)).unwrap();
            let mut gm = RelGraph::new(RelConfig::new(16, 12, 4, 9913, mode)).unwrap();
            let o0 = vec![EntityObs { id: 1, content: p1.clone(), rel: mk_rel_1d(2) }];
            ga.reconnect(&o0, None).unwrap(); gn.reconnect(&o0, None).unwrap(); gm.reconnect(&o0, None).unwrap();
            for t in 1..=200usize {
                let mut nr = vec![0u8; 12];
                for v in &mut nr { *v = (nu() & 1) as u8; }
                let en = vec![EntityObs { id: 1, content: p1.clone(), rel: nr }];
                let em = vec![EntityObs { id: 1, content: p1.clone(), rel: mk_rel_1d(((t % 5) as i32) - 2) }];
                ga.step(Some(&em), None, None, 0.0, 0.0, true).unwrap();
                gn.step(Some(&en), None, Some((nu() % 4) as u16), 0.0, 0.0, true).unwrap();
                gm.step(Some(&em), None, Some((nu() % 4) as u16), 0.0, 0.0, true).unwrap();
            }
            assert_eq!((ga.action_updates(), ga.rel_max_auth()), (0, 0.0));
            assert!(gn.rel_max_auth() <= 0.05 && gn.world_max_auth() <= 0.05 && gn.valence_gate().authority() <= 0.05,
                "noise leaked: rel={} world={}", gn.rel_max_auth(), gn.world_max_auth());
            assert!(gm.rel_max_auth() <= 0.05, "movie leaked: {}", gm.rel_max_auth());
        }
    }

    fn mk_rel_2d(dx: i32, dy: i32) -> Vec<u8> {
        let d = dx.abs() + dy.abs();
        vec![
            u8::from(dx < 0), u8::from(dx == 0), u8::from(dx > 0),
            u8::from(dy < 0), u8::from(dy == 0), u8::from(dy > 0),
            u8::from(d == 1), u8::from(d == 2), u8::from((3..=4).contains(&d)), u8::from(d >= 5),
            u8::from(dx.abs() == 1), u8::from(dy.abs() == 1),
            u8::from(dx <= -2), u8::from(dx >= 2), u8::from(dy <= -2), u8::from(dy >= 2),
        ]
    }

    struct ToyRelEnv {
        w: i32, h: i32, sx: i32, sy: i32,
        objs: Vec<(u32, i32, i32, Vec<u8>, f32)>,
        next_id: u32,
        rng: u64,
        keymap: [usize; 4],
    }

    impl ToyRelEnv {
        fn new(seed: u64, pa: Vec<u8>, pb: Vec<u8>) -> Self {
            let mut e = Self { w: 7, h: 7, sx: 3, sy: 3, objs: Vec::new(), next_id: 1, rng: seed ^ 0x1234_5678, keymap: [0, 1, 2, 3] };
            for _ in 0..2 { e.spawn(pa.clone(), 1.0); }
            for _ in 0..2 { e.spawn(pb.clone(), -1.0); }
            e
        }
        fn nu(&mut self) -> u32 { self.rng = self.rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (self.rng >> 32) as u32 }
        fn spawn(&mut self, content: Vec<u8>, val: f32) {
            for _ in 0..64 {
                let x = (self.nu() % self.w as u32) as i32;
                let y = (self.nu() % self.h as u32) as i32;
                if (x == self.sx && y == self.sy) || self.objs.iter().any(|o| o.1 == x && o.2 == y) { continue; }
                let id = self.next_id; self.next_id += 1;
                self.objs.push((id, x, y, content, val));
                return;
            }
        }
        fn obs(&self) -> Vec<EntityObs> {
            self.objs.iter().map(|(id, x, y, c, _)| EntityObs { id: *id, content: c.clone(), rel: mk_rel_2d(*x - self.sx, *y - self.sy) }).collect()
        }
        fn step(&mut self, a: u16) -> f32 {
            let m = self.keymap[(a as usize) % 4];
            let (dx, dy) = match m { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
            self.sx = (self.sx + dx).clamp(0, self.w - 1);
            self.sy = (self.sy + dy).clamp(0, self.h - 1);
            if let Some(idx) = self.objs.iter().position(|o| o.1 == self.sx && o.2 == self.sy) {
                let (_, _, _, c, v) = self.objs.remove(idx);
                self.spawn(c, v);
                v
            } else { 0.0 }
        }
        fn replace_contents(&mut self, pos_c: Vec<u8>, neg_c: Vec<u8>) {
            for o in &mut self.objs {
                o.0 = self.next_id; self.next_id += 1;
                o.3 = if o.4 > 0.0 { pos_c.clone() } else { neg_c.clone() };
            }
        }
        fn set_valences(&mut self, va: f32, vb: f32, pat_a: &[u8]) {
            for o in &mut self.objs { o.4 = if o.3 == pat_a { va } else { vb }; }
        }
    }

    fn pat16(bits: &[usize]) -> Vec<u8> { let mut v = vec![0u8; 16]; for &b in bits { v[b] = 1; } v }

    fn choose_act(g: &RelGraph, ents: &[EntityObs], rng: &mut u64, eps_num: u32) -> u16 {
        *rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let r = (*rng >> 32) as u32;
        if (r % 100) < eps_num { return ((r >> 8) % 4) as u16; }
        g.query_plan(ents).unwrap().map_or(((r >> 8) % 4) as u16, |p| p.best_action)
    }

    #[test]
    fn relgraph_factorized_zeroshot_transfer_both_modes() {
        let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
        let (pc, pd) = (pat16(&[8, 9, 10, 11]), pat16(&[12, 13, 14, 15]));
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut env = ToyRelEnv::new(9910, pa.clone(), pb.clone());
            let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9910, mode)).unwrap();
            let mut rng = 9910u64 ^ 0xbeef;
            let o0 = env.obs(); g.reconnect(&o0, None).unwrap();
            let (mut pa_act, mut u) = (None, 0.0);
            for t in 0..500usize {
                let ents = env.obs();
                g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
                let a = choose_act(&g, &ents, &mut rng, if t < 120 { 100 } else { 10 });
                u = env.step(a); pa_act = Some(a);
            }
            assert!(g.rel_max_auth() >= 0.65, "{mode:?}: rel_max_auth={}", g.rel_max_auth());
            // Switch to brand-new unseen contents (C, D) without resetting RelGraph!
            env.replace_contents(pc.clone(), pd.clone());
            let mut tx_u = 0.0f32;
            for _ in 0..250usize {
                let ents = env.obs();
                g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
                let a = choose_act(&g, &ents, &mut rng, 8);
                u = env.step(a); pa_act = Some(a);
                tx_u += u;
            }
            assert!(tx_u >= 10.0, "{mode:?}: zero-shot transfer tx_u={tx_u:.1} < 10.0");
        }
    }

    #[test]
    fn relgraph_orthogonal_reversal_and_remap_both_modes() {
        let (pa, pb) = (pat16(&[0, 1, 4, 5]), pat16(&[10, 11, 14, 15]));
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut env = ToyRelEnv::new(9911, pa.clone(), pb.clone());
            let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9911, mode)).unwrap();
            let mut rng = 9911u64 ^ 0xcafe;
            let o0 = env.obs(); g.reconnect(&o0, None).unwrap();
            let (mut pa_act, mut u) = (None, 0.0);
            for t in 0..500usize {
                let ents = env.obs();
                g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
                let a = choose_act(&g, &ents, &mut rng, if t < 120 { 100 } else { 10 });
                u = env.step(a); pa_act = Some(a);
            }
            // Phase 2: Valence reversal (A -> -1, B -> +1).
            env.set_valences(-1.0, 1.0, &pa);
            let (mut rev_u2, mut rev_hce) = (0.0f32, 0u32);
            for t in 0..350usize {
                let ents = env.obs();
                let out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
                if out.high_conf_error { rev_hce += 1; }
                let a = choose_act(&g, &ents, &mut rng, 10);
                u = env.step(a); pa_act = Some(a);
                if t >= 150 { rev_u2 += u; }
            }
            let rev_auth = g.rel_max_auth();
            assert!(rev_u2 >= 10.0 && rev_hce >= 1 && rev_auth >= 0.65,
                "{mode:?}: rev_u2={rev_u2:.1}, rev_hce={rev_hce}, rev_auth={rev_auth:.2}");

            // Phase 3: 4-way key rotation remap (content valence stays A=-1, B=+1!).
            env.keymap = [3, 2, 0, 1];
            let rets_before = g.total_rel_retractions();
            let sw_before = g.slot_switches();
            let mut remap_u2 = 0.0f32;
            for t in 0..600usize {
                let ents = env.obs();
                let out = g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
                let eps = if out.rel_max_auth < 0.45 { 45 } else { 10 };
                let a = choose_act(&g, &ents, &mut rng, eps);
                u = env.step(a); pa_act = Some(a);
                if t >= 300 { remap_u2 += u; }
            }
            let (va, _) = g.query_content_val(&pa).unwrap();
            let (vb, _) = g.query_content_val(&pb).unwrap();
            let ret_or_sw = g.total_rel_retractions() > rets_before || g.slot_switches() > sw_before;
            assert!(ret_or_sw && remap_u2 >= 8.0 && va < 0.0 && vb > 0.0,
                "{mode:?}: ret_or_sw={ret_or_sw} (rets={}->{}, sw={}->{}), remap_u2={remap_u2:.1}, va={va:.2}, vb={vb:.2}",
                rets_before, g.total_rel_retractions(), sw_before, g.slot_switches());
        }
    }

    #[test]
    fn relgraph_direction1_symbol_context_honest_and_liar_both_modes() {
        let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
        let (s0, s1) = (pat16(&[0, 3, 7, 11]), pat16(&[1, 5, 9, 13]));
        let blank = vec![0u8; 16];
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut env = ToyRelEnv::new(9912, pa.clone(), pb.clone());
            let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9912, mode).with_context(16)).unwrap();
            let mut rng = 9912u64 ^ 0xface;
            let o0 = env.obs(); g.reconnect(&o0, Some(&s0)).unwrap();
            let (mut pa_act, mut u) = (None, 0.0);
            let mut honest_u = 0.0f32;
            // Phase A: Honest sparse symbol pulse every 60 ticks, held across 59 blank delay ticks!
            for t in 0..1200usize {
                let block = t / 60;
                let rule = block % 2;
                if t % 60 == 0 {
                    if rule == 0 { env.set_valences(1.0, -1.0, &pa); } else { env.set_valences(-1.0, 1.0, &pa); }
                }
                let ctx = if t % 60 == 0 { if rule == 0 { &s0 } else { &s1 } } else { &blank };
                let ents = env.obs();
                g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true).unwrap();
                let a = choose_act(&g, &ents, &mut rng, if t < 150 { 90 } else { 10 });
                u = env.step(a); pa_act = Some(a);
                if t >= 600 { honest_u += u; }
            }
            let auth_honest = g.context_gate().authority();
            assert!(honest_u >= 10.0 && auth_honest >= 0.60,
                "{mode:?}: honest_u={honest_u:.1}, auth_honest={auth_honest:.2}, wins={}, losses={}",
                g.context_gate().wins, g.context_gate().losses);

            // Phase B: Symbol stream turns into an uncorrelated random liar (world flips every 40 ticks
            // independently of random S0/S1 pulses every 15 ticks -> context_gate must retract!).
            let rets_before = g.context_gate().retractions;
            for t in 0..500usize {
                if t % 40 == 0 {
                    if (t / 40) % 2 == 0 { env.set_valences(-1.0, 1.0, &pa); } else { env.set_valences(1.0, -1.0, &pa); }
                }
                let ctx = if t % 15 == 0 {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    if ((rng >> 32) & 1) == 0 { &s0 } else { &s1 }
                } else {
                    &blank
                };
                let ents = env.obs();
                g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true).unwrap();
                let a = choose_act(&g, &ents, &mut rng, 15);
                u = env.step(a); pa_act = Some(a);
            }
            assert!(g.context_gate().retractions > rets_before && g.context_gate().authority() <= 0.25,
                "{mode:?}: liar failed to retract! rets={}->{}, end_auth={:.2}, losses={}",
                rets_before, g.context_gate().retractions, g.context_gate().authority(), g.context_gate().losses);
        }
    }

    #[test]
    fn relgraph_v2_blocking_and_world_rollout_both_modes() {
        let (pa, pb, pw) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]), pat16(&[12, 13, 14, 15]));
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            // 1. Solid blocking discovery & depth-2 detour awareness with a 3-cell barrier wall.
            let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9910, mode)).unwrap();
            let (mut sx, mut sy) = (3i32, 3i32);
            let walls = [(2i32, 2i32), (2, 3), (2, 4)];
            let (mut fx, mut fy, mut fid) = (5i32, 3i32, 10u32);
            let mk = |sx: i32, sy: i32, fx: i32, fy: i32, fid: u32| -> Vec<EntityObs> {
                let mut v = vec![
                    EntityObs { id: fid, content: pa.clone(), rel: mk_rel_2d(fx - sx, fy - sy) },
                    EntityObs { id: 3, content: pb.clone(), rel: mk_rel_2d(6 - sx, 6 - sy) },
                ];
                for (wi, &(wx, wy)) in walls.iter().enumerate() {
                    v.push(EntityObs { id: 100 + wi as u32, content: pw.clone(), rel: mk_rel_2d(wx - sx, wy - sy) });
                }
                v
            };
            let o0 = mk(sx, sy, fx, fy, fid);
            g.reconnect(&o0, None).unwrap();
            let mut rng = 9910u64 ^ 0x9999;
            let (mut pa_act, mut u) = (None, 0.0f32);
            for t in 0..420usize {
                let ents = mk(sx, sy, fx, fy, fid);
                g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
                let a = if t < 120 {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    ((rng >> 32) % 4) as u16
                } else {
                    choose_act(&g, &ents, &mut rng, 8)
                };
                let (dx, dy) = match a { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
                let (nx, ny) = ((sx + dx).clamp(0, 6), (sy + dy).clamp(0, 6));
                if !walls.contains(&(nx, ny)) { sx = nx; sy = ny; }
                u = if sx == fx && sy == fy { fid += 1; fx = if sx < 3 { 5 } else { 1 }; fy = 3; 1.0 } else { 0.0 };
                pa_act = Some(a);
            }
            let (sv, sc) = g.query_content_solid(&pw).unwrap();
            assert!(sv > 0.2 && sc > 0.2,
                "{mode:?}: wall not discovered solid: sv={sv:.2} sc={sc:.2} van={} auth={:.2}",
                g.total_events(), g.rel_max_auth());
            let (fv, _) = g.query_content_solid(&pa).unwrap();
            assert!(fv < 0.0, "{mode:?}: food falsely marked solid: fv={fv:.2}");

            // 2. Passive ballistic drift learning (`H_dyn` + `world_gates`) & read-only rollout.
            let mut gd = RelGraph::new(RelConfig::new(16, 12, 3, 9911, mode)).unwrap();
            let (mut bx, mut vx) = (-3i32, 1i32);
            let o_init = vec![EntityObs { id: 1, content: pa.clone(), rel: mk_rel_1d(bx) }];
            gd.reconnect(&o_init, None).unwrap();
            for _ in 0..242usize {
                bx += vx;
                if bx >= 3 { vx = -1; } else if bx <= -3 { vx = 1; }
                let ents = vec![EntityObs { id: 1, content: pa.clone(), rel: mk_rel_1d(bx) }];
                gd.step(Some(&ents), None, None, 0.0, 0.0, true).unwrap();
            }
            assert!(gd.world_max_auth() >= 0.55, "{mode:?}: world_max_auth={:.2} < 0.55", gd.world_max_auth());
            let snap = gd.save_bytes().unwrap();
            let ro = gd.query_world_rollout(1, &mk_rel_1d(bx), 3).unwrap();
            assert_eq!(gd.save_bytes().unwrap(), snap, "query_world_rollout mutated state");
            assert!(ro.is_some(), "{mode:?}: passive rollout returned None on ballistic motion");
        }
    }

    #[test]
    fn relgraph_v2_active_verify_and_noisy_tv_immunity_both_modes() {
        let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            // 1. Active verification matures and hands back cleanly on controllable env.
            let mut env = ToyRelEnv::new(9910, pa.clone(), pb.clone());
            let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9910, mode)).unwrap();
            let mut rng = 9910u64 ^ 0x5555;
            let o0 = env.obs(); g.reconnect(&o0, None).unwrap();
            let (mut pa_act, mut u) = (None, 0.0f32);
            for _ in 0..160usize {
                let ents = env.obs();
                g.step(Some(&ents), None, pa_act, u, 0.0, true).unwrap();
                let a = if let Some(cp) = g.query_curiosity(&ents).unwrap() && cp.kind == RelCuriosityKind::VerifyMotor {
                    cp.action
                } else {
                    choose_act(&g, &ents, &mut rng, 10)
                };
                u = env.step(a); pa_act = Some(a);
            }
            let gstats: Vec<(usize, u64, u64, f32)> = g.slots[g.active_slot].rel_gates.iter().enumerate()
                .map(|(k, rg)| (k, rg.wins, rg.losses, rg.authority())).collect();
            assert!(g.verify_episodes() >= 1 && g.verify_handbacks() >= 1,
                "{mode:?}: verify ep={} hb={} aborts={} auth={:.2} vol={:.2} min_v={} slots={} gstats={gstats:?}",
                g.verify_episodes(), g.verify_handbacks(), g.verify_aborts(),
                g.rel_max_auth(), g.slots[g.active_slot].mature_max_volatility(), g.slots[g.active_slot].min_act_visits(), g.num_slots());

            // 2. Pure white-noise Noisy-TV triggers finite abort and flags chaotic entity.
            let mut gn = RelGraph::new(RelConfig::new(16, 12, 4, 9912, mode)).unwrap();
            let mut nr = vec![0u8; 12];
            let o_n = vec![EntityObs { id: 7, content: pa.clone(), rel: nr.clone() }];
            gn.reconnect(&o_n, None).unwrap();
            for _ in 0..90usize {
                for b in &mut nr {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    *b = ((rng >> 32) & 1) as u8;
                }
                let ents = vec![EntityObs { id: 7, content: pa.clone(), rel: nr.clone() }];
                let a = gn.query_curiosity(&ents).unwrap().map_or(0, |cp| cp.action);
                gn.step(Some(&ents), None, Some(a), 0.0, 0.0, true).unwrap();
            }
            assert!(gn.verify_aborts() >= 1 && gn.is_entity_chaotic(7) && gn.rel_max_auth() <= 0.05,
                "{mode:?}: aborts={} chaotic={} auth={:.2}", gn.verify_aborts(), gn.is_entity_chaotic(7), gn.rel_max_auth());
        }
    }

    #[test]
    fn relgraph_v6_indirect_safety_walls_both_modes() {
        let (pk, pd, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]), pat16(&[8, 9, 10, 11]));
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let c0 = RelConfig::new(16, 16, 4, 9910, mode).with_event_driven(false);
            let c1 = c0.with_event_driven(true);
            let (mut g0, mut g1) = (RelGraph::new(c0).unwrap(), RelGraph::new(c1).unwrap());
            let mut rng = 9910u64 ^ 0x6601;
            let mut nu = || -> u32 {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (rng >> 32) as u32
            };
            let (mut sx, mut sy, mut bx, mut by, mut gx, mut gy) = (2i32, 3i32, 3i32, 3i32, 5i32, 3i32);
            let mk = |sx: i32, sy: i32, bx: i32, by: i32, gx: i32, gy: i32| -> (Vec<EntityObs>, Vec<PairRelObs>) {
                let ents = vec![
                    EntityObs { id: 1, content: pb.clone(), rel: mk_rel_2d(bx - sx, by - sy) },
                    EntityObs { id: 2, content: pd.clone(), rel: mk_rel_2d(gx - sx, gy - sy) },
                ];
                let pairs = vec![
                    PairRelObs { src_id: 1, dst_id: 2, rel: mk_rel_2d(gx - bx, gy - by) },
                    PairRelObs { src_id: 2, dst_id: 1, rel: mk_rel_2d(bx - gx, by - gy) },
                ];
                (ents, pairs)
            };
            let (e0, p0) = mk(sx, sy, bx, by, gx, gy);
            g0.reconnect(&e0, None).unwrap();
            g1.reconnect(&e0, None).unwrap();
            let (mut pa, mut u) = (None::<u16>, 0.0f32);
            for t in 1..=100usize {
                let (ents, pairs) = mk(sx, sy, bx, by, gx, gy);
                let miss = t == 45;
                let eo = (!miss).then_some(ents.as_slice());
                let po = (!miss).then_some(pairs.as_slice());
                let r0 = g0.step_relational(eo, po, None, None, pa, u, 0.01, true).unwrap();
                let r1 = g1.step_relational(eo, po, None, None, pa, u, 0.01, true).unwrap();
                assert_eq!(r0, r1, "v6 ED parity mismatch at t={t} in {mode:?}");
                let a = (nu() % 4) as u16;
                let (dx, dy) = match a { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
                let (nx, ny) = ((sx + dx).clamp(0, 6), (sy + dy).clamp(0, 6));
                u = 0.0;
                if nx == bx && ny == by {
                    let (nbx, nby) = (bx + dx, by + dy);
                    if (0..=6).contains(&nbx) && (0..=6).contains(&nby) {
                        sx = nx; sy = ny; bx = nbx; by = nby;
                        if bx == gx && by == gy { u = 1.0; bx = 3; by = 3; gx = if sx < 3 { 5 } else { 1 }; gy = 3; }
                    }
                } else {
                    sx = nx; sy = ny;
                }
                pa = (!miss).then_some(a);
            }
            let snap = g1.save_bytes().unwrap();
            let fp0 = g1.learned_fingerprint_bytes().unwrap();
            let (cur_e, cur_p) = mk(sx, sy, bx, by, gx, gy);
            let _ = g1.query_plan_relational(&cur_e, Some(&cur_p)).unwrap();
            let _ = g1.query_subgoal_val(&pk).unwrap();
            let _ = g1.query_tool_ctrl(&pb).unwrap();
            let _ = g1.query_indirect_val(&pb, &pd).unwrap();
            assert_eq!(g1.save_bytes().unwrap(), snap, "v6 RO queries mutated RelGraph");
            let mut g_ck = RelGraph::load_bytes(&snap).unwrap();
            let mut g_fr = RelGraph::load_bytes(&snap).unwrap();
            for t in 101..=130usize {
                let (ents, pairs) = mk(sx, sy, bx, by, gx, gy);
                let a = (t % 4) as u16;
                assert_eq!(
                    g1.step_relational(Some(&ents), Some(&pairs), None, None, Some(a), 0.0, 0.0, true).unwrap(),
                    g_ck.step_relational(Some(&ents), Some(&pairs), None, None, Some(a), 0.0, 0.0, true).unwrap(),
                );
                let _ = g_fr.step_relational(Some(&ents), Some(&pairs), None, None, Some(a), 1.0, 0.0, false).unwrap();
                sx = (sx + if a == 2 { -1 } else if a == 3 { 1 } else { 0 }).clamp(0, 6);
            }
            assert_eq!(g1.save_bytes().unwrap(), g_ck.save_bytes().unwrap());
            assert_eq!(g_fr.learned_fingerprint_bytes().unwrap(), fp0);

            // Actionless, white-noise, and movie walls WITH PairRelObs active.
            let mut ga = RelGraph::new(RelConfig::new(16, 16, 4, 9911, mode)).unwrap();
            let mut gn = RelGraph::new(RelConfig::new(16, 16, 4, 9912, mode)).unwrap();
            let mut gm = RelGraph::new(RelConfig::new(16, 16, 4, 9913, mode)).unwrap();
            ga.reconnect(&e0, None).unwrap(); gn.reconnect(&e0, None).unwrap(); gm.reconnect(&e0, None).unwrap();
            for t in 1..=180usize {
                let mut nr1 = vec![0u8; 16]; let mut nr2 = vec![0u8; 16]; let mut np12 = vec![0u8; 16];
                for k in 0..16 { nr1[k] = (nu() & 1) as u8; nr2[k] = (nu() & 1) as u8; np12[k] = (nu() & 1) as u8; }
                let en = vec![
                    EntityObs { id: 1, content: pb.clone(), rel: nr1 },
                    EntityObs { id: 2, content: pd.clone(), rel: nr2 },
                ];
                let pn = vec![PairRelObs { src_id: 1, dst_id: 2, rel: np12 }];
                let mx = ((t % 5) as i32) - 2;
                let em = vec![
                    EntityObs { id: 1, content: pb.clone(), rel: mk_rel_2d(mx, 0) },
                    EntityObs { id: 2, content: pd.clone(), rel: mk_rel_2d(2, 1) },
                ];
                let pm = vec![PairRelObs { src_id: 1, dst_id: 2, rel: mk_rel_2d(2 - mx, 1) }];
                ga.step_relational(Some(&em), Some(&pm), None, None, None, 0.0, 0.0, true).unwrap();
                gn.step_relational(Some(&en), Some(&pn), None, None, Some((nu() % 4) as u16), 0.0, 0.0, true).unwrap();
                gm.step_relational(Some(&em), Some(&pm), None, None, Some((nu() % 4) as u16), 0.0, 0.0, true).unwrap();
            }
            assert_eq!((ga.action_updates(), ga.rel_max_auth(), ga.tool_gate().authority(), ga.subgoal_gate().authority()), (0, 0.0, 0.0, 0.0));
            assert!(gn.rel_max_auth() <= 0.05 && gn.tool_gate().authority() <= 0.05 && gn.subgoal_gate().authority() <= 0.05,
                "{mode:?}: noise leaked rel={} tool={} sg={}", gn.rel_max_auth(), gn.tool_gate().authority(), gn.subgoal_gate().authority());
            assert!(gm.rel_max_auth() <= 0.05 && gm.tool_gate().authority() <= 0.05,
                "{mode:?}: movie leaked rel={} tool={}", gm.rel_max_auth(), gm.tool_gate().authority());
            let _ = p0;
        }
    }

    #[test]
    fn relgraph_v6_subgoal_key_door_decoy_and_swap_both_modes() {
        let (p_key, p_dec, p_door) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]), pat16(&[12, 13, 14, 15]));
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9912, mode)).unwrap();
            let mut rng = 9912u64 ^ 0x6610;
            let nu_fn = |r: &mut u64| -> u32 {
                *r = r.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (*r >> 32) as u32
            };
            let (w, h) = (7i32, 7i32);
            let (mut sx, mut sy) = (3i32, 3i32);
            let (mut kx, mut ky, mut kid, mut k_alive) = (1i32, 1i32, 1u32, true);
            let (mut dxp, mut dyp, mut did, mut d_alive) = (5i32, 1i32, 2u32, true);
            let (mut door_x, mut door_y, mut door_id) = (3i32, 5i32, 3u32);
            let mut next_id = 4u32;
            let mut unlocked = false;
            let mut swapped = false;

            let pick_pos = |r: &mut u64, avoid: &[(i32, i32)]| -> (i32, i32) {
                for _ in 0..64 {
                    let x = (nu_fn(r) % w as u32) as i32;
                    let y = (nu_fn(r) % h as u32) as i32;
                    if !avoid.contains(&(x, y)) { return (x, y); }
                }
                (0, 0)
            };
            let mk_obs = |sx: i32, sy: i32, kx: i32, ky: i32, kid: u32, ka: bool, dxp: i32, dyp: i32, did: u32, da: bool, door_x: i32, door_y: i32, door_id: u32| -> Vec<EntityObs> {
                let mut v = Vec::new();
                if ka { v.push(EntityObs { id: kid, content: p_key.clone(), rel: mk_rel_2d(kx - sx, ky - sy) }); }
                if da { v.push(EntityObs { id: did, content: p_dec.clone(), rel: mk_rel_2d(dxp - sx, dyp - sy) }); }
                v.push(EntityObs { id: door_id, content: p_door.clone(), rel: mk_rel_2d(door_x - sx, door_y - sy) });
                v
            };

            let o0 = mk_obs(sx, sy, kx, ky, kid, k_alive, dxp, dyp, did, d_alive, door_x, door_y, door_id);
            g.reconnect(&o0, None).unwrap();
            let (mut pa, mut u) = (None::<u16>, 0.0f32);
            let (mut p1_clears, mut p2_clears) = (0u32, 0u32);
            let mut rets_at_swap = 0u64;

            for t in 0..2000usize {
                if t == 1000 {
                    swapped = true;
                    unlocked = false;
                    if !k_alive {
                        let p = pick_pos(&mut rng, &[(sx, sy), (dxp, dyp), (door_x, door_y)]);
                        kx = p.0; ky = p.1; kid = next_id; next_id += 1; k_alive = true;
                    }
                    if !d_alive {
                        let p = pick_pos(&mut rng, &[(sx, sy), (kx, ky), (door_x, door_y)]);
                        dxp = p.0; dyp = p.1; did = next_id; next_id += 1; d_alive = true;
                    }
                    rets_at_swap = g.evt_ctx_gate().retractions + g.subgoal_gate().retractions;
                }
                let ents = mk_obs(sx, sy, kx, ky, kid, k_alive, dxp, dyp, did, d_alive, door_x, door_y, door_id);
                g.step(Some(&ents), None, pa, u, 0.0, true).unwrap();
                let eps = if t < 100 { 80 } else { 8 };
                let a = choose_act(&g, &ents, &mut rng, eps);
                let (ddx, ddy) = match a { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
                let (nx, ny) = ((sx + ddx).clamp(0, w - 1), (sy + ddy).clamp(0, h - 1));
                u = 0.0;
                if nx == door_x && ny == door_y {
                    if unlocked {
                        sx = nx; sy = ny;
                        u = 1.0;
                        unlocked = false;
                        if t < 1000 { p1_clears += 1; } else { p2_clears += 1; }
                        let p = pick_pos(&mut rng, &[(sx, sy)]);
                        door_x = p.0; door_y = p.1; door_id = next_id; next_id += 1;
                        let p2 = pick_pos(&mut rng, &[(sx, sy), (door_x, door_y)]);
                        kx = p2.0; ky = p2.1; kid = next_id; next_id += 1; k_alive = true;
                        let p3 = pick_pos(&mut rng, &[(sx, sy), (door_x, door_y), (kx, ky)]);
                        dxp = p3.0; dyp = p3.1; did = next_id; next_id += 1; d_alive = true;
                    }
                } else {
                    sx = nx; sy = ny;
                    if k_alive && sx == kx && sy == ky {
                        k_alive = false;
                        if !swapped { unlocked = true; }
                    }
                    if d_alive && sx == dxp && sy == dyp {
                        d_alive = false;
                        if swapped { unlocked = true; }
                    }
                }
                pa = Some(a);
            }
            let swap_rets = (g.evt_ctx_gate().retractions + g.subgoal_gate().retractions) - rets_at_swap;
            let (sg_k_v, _) = g.query_subgoal_val(&p_key).unwrap();
            let (sg_d_v, _) = g.query_subgoal_val(&p_dec).unwrap();
            let min_p1 = if mode == Mode::SpikingBinary { 6 } else { 3 };
            assert!(p1_clears >= min_p1 && p2_clears >= 3 && swap_rets >= 1 && sg_k_v <= -0.20 && sg_d_v >= 0.50,
                "{mode:?}: p1_clears={p1_clears} p2_clears={p2_clears} swap_rets={swap_rets} sg_k={:?} sg_d={:?} door_plain={:?} door_solid={:?} sg_auth={:.2} evt_auth={:.2} wm_act={} zvan={} van={}",
                g.query_subgoal_val(&p_key).unwrap(), g.query_subgoal_val(&p_dec).unwrap(),
                g.query_content_val(&p_door).unwrap(), g.query_content_solid(&p_door).unwrap(),
                g.subgoal_gate().authority(), g.evt_ctx_gate().authority(),
                g.wm_evt().is_active(), g.zero_vanish_events, g.vanish_events);
        }
    }

    #[test]
    fn relgraph_v6_indirect_tool_push_nail_and_rigid_both_modes() {
        let (p_box, p_goal, p_wall) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]), pat16(&[12, 13, 14, 15]));
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut g = RelGraph::new(RelConfig::new(16, 16, 4, 9910, mode)).unwrap();
            let mut rng = 9910u64 ^ 0x6620;
            let mut nu = || -> u32 {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (rng >> 32) as u32
            };
            let (w, h) = (7i32, 7i32);
            let walls = [(0i32, 0i32), (6, 0), (0, 6), (6, 6)];
            let (mut sx, mut sy) = (1i32, 3i32);
            let (mut bx, mut by, mut bid) = (3i32, 3i32, 1u32);
            let (mut gx, mut gy, mut gid) = (5i32, 3i32, 2u32);
            let mut next_id = 10u32;

            let mk = |sx: i32, sy: i32, bx: i32, by: i32, bid: u32, gx: i32, gy: i32, gid: u32| -> (Vec<EntityObs>, Vec<PairRelObs>) {
                let mut coords: Vec<(u32, i32, i32, Vec<u8>)> = vec![
                    (bid, bx, by, p_box.clone()),
                    (gid, gx, gy, p_goal.clone()),
                ];
                for (wi, &(wx, wy)) in walls.iter().enumerate() {
                    coords.push((1_000_000 + wi as u32, wx, wy, p_wall.clone()));
                }
                let ents: Vec<EntityObs> = coords.iter().map(|(id, x, y, c)| EntityObs {
                    id: *id, content: c.clone(), rel: mk_rel_2d(*x - sx, *y - sy),
                }).collect();
                let mut pairs = Vec::new();
                for (i, &(id1, x1, y1, _)) in coords.iter().enumerate() {
                    for (j, &(id2, x2, y2, _)) in coords.iter().enumerate() {
                        if i != j {
                            pairs.push(PairRelObs { src_id: id1, dst_id: id2, rel: mk_rel_2d(x2 - x1, y2 - y1) });
                        }
                    }
                }
                (ents, pairs)
            };

            let (e0, _) = mk(sx, sy, bx, by, bid, gx, gy, gid);
            g.reconnect(&e0, None).unwrap();
            let (mut pa, mut u) = (None::<u16>, 0.0f32);
            let mut clears = 0u32;
            // Under strict developmental gating (`tool_gate.authority() >= 0.10`, zero bypass),
            // allow spontaneous exploration enough ticks (`1800`) to earn >= 5 spaced competitive pushes.
            for t in 0..1800usize {
                let (ents, pairs) = mk(sx, sy, bx, by, bid, gx, gy, gid);
                g.step_relational(Some(&ents), Some(&pairs), None, None, pa, u, 0.0, true).unwrap();
                let eps = if t < 120 { 85 } else { 8 };
                let r = nu();
                let a = if (r % 100) < eps {
                    ((r >> 8) % 4) as u16
                } else {
                    g.query_plan_relational(&ents, Some(&pairs)).unwrap().map_or(((r >> 8) % 4) as u16, |p| p.best_action)
                };
                let (dx, dy) = match a { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
                let (nx, ny) = ((sx + dx).clamp(0, w - 1), (sy + dy).clamp(0, h - 1));
                u = 0.0;
                if nx == bx && ny == by {
                    let (nbx, nby) = (bx + dx, by + dy);
                    if (1..w - 1).contains(&nbx) && (1..h - 1).contains(&nby) && !walls.contains(&(nbx, nby)) {
                        sx = nx; sy = ny; bx = nbx; by = nby;
                        if bx == gx && by == gy {
                            u = 1.0;
                            clears += 1;
                            // Respawn box on interior `(2..=4, 2..=4)` and goal away from box/self.
                            for _ in 0..64 {
                                let x = 2 + (nu() % 3) as i32;
                                let y = 2 + (nu() % 3) as i32;
                                if (x, y) != (sx, sy) { bx = x; by = y; break; }
                            }
                            for _ in 0..64 {
                                let x = 1 + (nu() % 5) as i32;
                                let y = 1 + (nu() % 5) as i32;
                                if (x, y) != (sx, sy) && (x, y) != (bx, by) && !walls.contains(&(x, y)) {
                                    gx = x; gy = y; break;
                                }
                            }
                            bid = next_id; next_id += 1;
                            gid = next_id; next_id += 1;
                        }
                    }
                } else if !walls.contains(&(nx, ny)) {
                    sx = nx; sy = ny;
                }
                pa = Some(a);
            }
            let auth_p1 = g.tool_gate().authority();
            let (wall_tv, _) = g.query_tool_ctrl(&p_wall).unwrap();
            assert!(clears >= 5 && auth_p1 >= 0.60 && wall_tv <= 0.10,
                "{mode:?}: P1 clears={clears} tool_auth={auth_p1:.2} t_w={} t_l={} t_ret={} streak={} wall_tv={wall_tv:.2} box_tv={:?} box_sol={:?} ind_val={:?} rel_auth={:.2} pp_n={:?} van={} auto={:?} rigid={:?}",
                g.tool_gate().wins, g.tool_gate().losses, g.tool_gate().retractions, g.tool_stall_streak,
                g.query_tool_ctrl(&p_box).unwrap(), g.query_content_solid(&p_box).unwrap(),
                g.query_indirect_val(&p_box, &p_goal).unwrap(), g.rel_max_auth(),
                g.slots[g.active_slot].push_pose_n, g.vanish_events, g.auto_moved_ids, g.rigid_suspect);

            // Phase 2: Nailed-box falsification (box nailed in place — no mid-run teleport!).
            let rets_before = g.tool_gate().retractions;
            for _ in 0..250usize {
                let (ents, pairs) = mk(sx, sy, bx, by, bid, gx, gy, gid);
                g.step_relational(Some(&ents), Some(&pairs), None, None, pa, 0.0, 0.0, true).unwrap();
                let r = nu();
                let a = if (r % 100) < 10 {
                    ((r >> 8) % 4) as u16
                } else {
                    g.query_plan_relational(&ents, Some(&pairs)).unwrap().map_or(((r >> 8) % 4) as u16, |p| p.best_action)
                };
                let (dx, dy) = match a { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
                let (nx, ny) = ((sx + dx).clamp(0, w - 1), (sy + dy).clamp(0, h - 1));
                if !(nx == bx && ny == by) && !walls.contains(&(nx, ny)) {
                    sx = nx; sy = ny;
                }
                pa = Some(a);
            }
            assert!(g.tool_gate().retractions > rets_before && g.tool_gate().authority() < 0.35,
                "{mode:?}: nail falsification failed rets={}->{}, auth={:.2}, box_tv={:?}, streak={}, t_l={}, mask={:#b}, s=({sx},{sy}) b=({bx},{by}) g=({gx},{gy}) pp={:?}",
                rets_before, g.tool_gate().retractions, g.tool_gate().authority(), g.query_tool_ctrl(&p_box).unwrap(),
                g.tool_stall_streak, g.tool_gate().losses, g.tool_stall_mask, g.slots[g.active_slot].push_pose_n);

            // Phase 3: Rigid-follow companion falsification (glued at offset `(+1, 0)` from self!).
            let mut gr = RelGraph::new(RelConfig::new(16, 16, 4, 9915, mode)).unwrap();
            let (mut rsx, mut rsy) = (2i32, 3i32);
            let mk_r = |sx: i32, sy: i32| -> (Vec<EntityObs>, Vec<PairRelObs>) {
                let (rx, ry, lx, ly) = (sx + 1, sy, 5i32, 1i32);
                let ents = vec![
                    EntityObs { id: 1, content: p_box.clone(), rel: mk_rel_2d(rx - sx, ry - sy) },
                    EntityObs { id: 2, content: p_wall.clone(), rel: mk_rel_2d(lx - sx, ly - sy) },
                ];
                let pairs = vec![
                    PairRelObs { src_id: 1, dst_id: 2, rel: mk_rel_2d(lx - rx, ly - ry) },
                    PairRelObs { src_id: 2, dst_id: 1, rel: mk_rel_2d(rx - lx, ry - ly) },
                ];
                (ents, pairs)
            };
            let (re0, _) = mk_r(rsx, rsy);
            gr.reconnect(&re0, None).unwrap();
            let mut rpa = None;
            for _ in 0..200usize {
                let (ents, pairs) = mk_r(rsx, rsy);
                gr.step_relational(Some(&ents), Some(&pairs), None, None, rpa, 0.0, 0.0, true).unwrap();
                let a = (nu() % 4) as u16;
                let (dx, dy) = match a { 0 => (0, -1), 1 => (0, 1), 2 => (-1, 0), _ => (1, 0) };
                rsx = (rsx + dx).clamp(0, 5);
                rsy = (rsy + dy).clamp(0, 6);
                rpa = Some(a);
            }
            assert!(gr.tool_gate().authority() <= 0.15,
                "{mode:?}: rigid-follow falsely granted tool authority={:.2}", gr.tool_gate().authority());
        }
    }

    #[test]
    fn relgraph_audit_p0_actionless_missing_and_csr_validation() {
        let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[4, 5, 6, 7]));
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            // 1. Strict `prev_action = None` must NEVER write `tool_mem`, `auto_moved_ids`, `rigid_suspect`, or `tool_gate`.
            let mut ga = RelGraph::new(RelConfig::new(16, 16, 4, 9916, mode)).unwrap();
            let e0 = vec![
                EntityObs { id: 1, content: pa.clone(), rel: mk_rel_2d(1, 0) },
                EntityObs { id: 2, content: pb.clone(), rel: mk_rel_2d(3, 1) },
            ];
            ga.reconnect(&e0, None).unwrap();
            let tm_before = ga.tool_mem.clone();
            let tg_before = ga.tool_gate.clone();
            for t in 1..=60usize {
                let mx = ((t % 5) as i32) - 2;
                let em = vec![
                    EntityObs { id: 1, content: pa.clone(), rel: mk_rel_2d(mx, 0) },
                    EntityObs { id: 2, content: pb.clone(), rel: mk_rel_2d(3, 1) },
                ];
                let pm = vec![PairRelObs { src_id: 1, dst_id: 2, rel: mk_rel_2d(3 - mx, 1) }];
                ga.step_relational(Some(&em), Some(&pm), None, None, None, 0.0, 0.0, true).unwrap();
            }
            assert_eq!(ga.tool_mem, tm_before, "{mode:?}: actionless mutated tool_mem");
            assert_eq!(ga.tool_gate, tg_before, "{mode:?}: actionless mutated tool_gate");
            assert!(ga.auto_moved_ids.is_empty() && ga.rigid_suspect.is_empty(), "{mode:?}: actionless mutated counters");
            assert_eq!(ga.tool_probe_budget, 0, "{mode:?}: actionless mutated tool_probe_budget");
            assert_eq!(ga.tool_probe_steps, 0, "{mode:?}: actionless mutated tool_probe_steps");
            assert!(ga.slots[ga.active_slot].act_last_tick.iter().all(|&t| t == 0), "{mode:?}: actionless mutated act_last_tick");
            assert!(ga.slots[ga.active_slot].act_stall_cd.iter().all(|&c| c == 0), "{mode:?}: actionless mutated act_stall_cd");

            // 2. Missing frame (`entities = None`) with positive utility must NOT reset `ticks_since_pos`.
            let mut gm = RelGraph::new(RelConfig::new(16, 16, 4, 9917, mode)).unwrap();
            gm.reconnect(&e0, None).unwrap();
            for _ in 0..10 {
                gm.step(Some(&e0), None, Some(0), 0.0, 0.0, true).unwrap();
            }
            let tsp_before = gm.ticks_since_pos;
            assert_eq!(tsp_before, 10);
            gm.step(None, None, Some(0), 1.0, 0.0, true).unwrap();
            assert_eq!(gm.ticks_since_pos, tsp_before, "{mode:?}: missing frame consumed utility into ticks_since_pos");

            // 3. `validate_state()` must reject corrupted CSR offsets or out-of-range synapse indices.
            let mut bad_csr = gm.clone();
            bad_csr.exit_m_off[1] = bad_csr.exit_synapses.len() + 5;
            assert!(bad_csr.validate_state().is_err(), "{mode:?}: non-monotonic CSR accepted");
            let mut bad_syn = gm.clone();
            bad_syn.exit_synapses[0] = [99, 1];
            assert!(bad_syn.validate_state().is_err(), "{mode:?}: OOB exit_synapse accepted");
        }
    }
}
