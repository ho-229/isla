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

use crate::CoreError;
use crate::authority::AuthorityGate;
use crate::graph::Mode;
use crate::memory::{ContextMemoryZone, EpisodicMemory, PATCH_DIM, PlasticValenceNet};
use crate::ops::{brier_scaled, check_bin, sm_unit, sparse_topk_inner, val_act_id, val_bin_obs};
use serde::{Deserialize, Serialize};

const H_WORLD: usize = 128;
const K_WORLD: usize = 8;
const H_ACT: usize = 128;
const K_ACT: usize = 6;
const H_VAL: usize = 128;
const K_VAL: usize = 8;
const ELIG_LEN: usize = 12;
const LR_WORLD: f32 = 0.25;
const LR_ACT_REL: f32 = 0.30;
const LR_V: f32 = 0.28;
const LR_ADV: f32 = 0.28;
const LR_SIGNED: f32 = 0.32;
const LR_LIN: f32 = 0.22;
const SUCC_GAMMA: f32 = 0.86;
const ELIG_LAMBDA: f32 = 0.84;
const ERR_ALPHA: f32 = 0.04;
const BG_ALPHA: f32 = 0.015;
const EV_ALPHA: f32 = 0.18;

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
        }
    }
    #[inline] pub fn with_context(mut self, context_dim: u16) -> Self { self.context_dim = context_dim; self }
    #[inline] pub fn with_proprio(mut self, proprio_dim: u16) -> Self { self.proprio_dim = proprio_dim; self }
    #[inline] pub fn with_event_driven(mut self, ed: bool) -> Self { self.use_event_driven = ed; self }
    #[inline] pub fn with_max_slots(mut self, max_slots: u8) -> Self { self.max_motor_slots = max_slots; self }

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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct TrackedPrev {
    id: u32,
    content: Vec<u8>,
    rel: Vec<u8>,
    prev_rel: Vec<u8>,
    has_prev_rel: bool,
    age: u16,
    moved_recently: bool,
    /// Local synaptic eligibility trace over recent state-value spikes (`V(rel)`).
    #[serde(default)]
    v_elig: Vec<Vec<(usize, f32)>>,
    /// Local synaptic eligibility trace over recent actually-executed `(slot_idx, action, active_val_spikes)`.
    #[serde(default)]
    elig: Vec<(usize, u16, Vec<(usize, f32)>)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct MotorSlot {
    w_in_act: Vec<f32>,   // [A * H_ACT * R]
    w_out_rel: Vec<f32>,  // [A * R * H_ACT]
    w_out_succ: Vec<f32>, // [A * H_ACT]
    w_out_sign: Vec<f32>, // [A * H_ACT]
    /// Direct monosynaptic binary-spike skip weights `[A * R]` for fast cross-axis advantage generalization.
    #[serde(default)]
    w_lin_adv: Vec<f32>,
    #[serde(default)]
    w_lin_sign: Vec<f32>,
    /// Optional action -> proprioceptive self-change predictions `[A * P]` (separate from `V(rel)`!).
    #[serde(default)]
    w_proprio: Vec<f32>,
    #[serde(default)]
    proprio_gates: Vec<AuthorityGate>,
    rel_gates: Vec<AuthorityGate>,
    ever_mature: Vec<bool>,
    #[serde(default)]
    peak_max_auth: f32,
    rel_err_ema: f32,
    last_used_tick: u64,
    updates: u64,
    #[serde(default)]
    sign_updates: u64,
}

impl MotorSlot {
    fn new(na: usize, r: usize, p: usize, seed: u64, mode: Mode) -> Self {
        let mut s = seed.wrapping_add(0x6a09_e667_f3bc_c908);
        let w_in_act = (0..na * H_ACT * r).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect();
        let rel_gates = (0..r).map(|_| AuthorityGate::with_window(2, 0.97, 10.0)).collect();
        let proprio_gates = (0..p).map(|_| AuthorityGate::with_window(2, 0.97, 12.0)).collect();
        let w0 = 0.5 / (K_ACT as f32 * if mode == Mode::SpikingBinary { 1.0 } else { 0.72 });
        Self {
            w_in_act,
            w_out_rel: vec![w0; na * r * H_ACT],
            w_out_succ: vec![0.0; na * H_ACT],
            w_out_sign: vec![0.0; na * H_ACT],
            w_lin_adv: vec![0.0; na * r],
            w_lin_sign: vec![0.0; na * r],
            w_proprio: vec![0.5; na * p],
            proprio_gates,
            rel_gates,
            ever_mature: vec![false; r],
            peak_max_auth: 0.0,
            rel_err_ema: 0.0,
            last_used_tick: 0,
            updates: 0,
            sign_updates: 0,
        }
    }

    /// Pattern-separated DG-style encoding (`ei_balanced = true`) for crisp 1-step `H_act` transition prediction.
    fn encode_sep(&self, rel: &[u8], action: usize, r: usize, mode: Mode, ed: bool) -> Vec<(usize, f32)> {
        let base = action * H_ACT * r;
        sparse_topk_inner(&self.w_in_act[base..base + H_ACT * r], None, rel, H_ACT, r, K_ACT, mode, true, ed)
    }

    /// Smooth overlapping receptive-field encoding (`ei_balanced = false`) sharing `w_in_act`
    /// for cross-distance generalization in local TD(lambda) event-proximity (`S_event`, `S_signed`).
    fn encode_val(&self, rel: &[u8], action: usize, r: usize, mode: Mode, ed: bool) -> Vec<(usize, f32)> {
        let base = action * H_ACT * r;
        sparse_topk_inner(&self.w_in_act[base..base + H_ACT * r], None, rel, H_ACT, r, K_ACT, mode, false, ed)
    }

    fn predict_rel_from(&self, act: &[(usize, f32)], action: usize, r: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; r];
        if act.is_empty() { return out; }
        let ab = action * r * H_ACT;
        for (k, dst) in out.iter_mut().enumerate() {
            let row = ab + k * H_ACT;
            let s: f32 = act.iter().map(|&(j, v)| self.w_out_rel[row + j] * v).sum();
            *dst = s.clamp(0.0, 1.0);
        }
        out
    }

    fn predict_lin(w: &[f32], rel: &[u8], action: usize, r: usize) -> f32 {
        let row = action * r;
        let (mut s, mut n) = (0.0f32, 0u32);
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 { s += w[row + k]; n += 1; }
        }
        if n == 0 { 0.0 } else { (s / (n as f32).sqrt()).clamp(-1.0, 1.0) }
    }

    fn update_lin(w: &mut [f32], rel: &[u8], action: usize, na: usize, r: usize, target: f32, lr: f32) {
        let n: u32 = rel.iter().take(r).map(|&b| u32::from(b != 0)).sum();
        if n == 0 { return; }
        let pred = Self::predict_lin(w, rel, action, r);
        let step = (lr / (n as f32).sqrt()) * (target - pred);
        let row = action * r;
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 {
                w[row + k] = (w[row + k] + step).clamp(-1.5, 1.5);
                // Exact zero-mean cross-action lateral inhibition on active feature `k`:
                // cancels out symmetric/constant background features and isolates true
                // action-selective directional cues.
                let mean_a: f32 = (0..na).map(|a| w[a * r + k]).sum::<f32>() / na.max(1) as f32;
                for a in 0..na {
                    w[a * r + k] = (w[a * r + k] - mean_a).clamp(-1.5, 1.5);
                }
            }
        }
    }

    fn predict_adv_from(&self, act: &[(usize, f32)], rel: &[u8], action: usize, r: usize) -> f32 {
        let hid = if act.is_empty() {
            0.0
        } else {
            let row = action * H_ACT;
            act.iter().map(|&(j, v)| self.w_out_succ[row + j] * v).sum::<f32>().clamp(-1.0, 1.0)
        };
        let lin = Self::predict_lin(&self.w_lin_adv, rel, action, r);
        (0.50 * hid + 0.50 * lin).clamp(-1.0, 1.0)
    }

    fn predict_sign_from(&self, act: &[(usize, f32)], rel: &[u8], action: usize, r: usize) -> f32 {
        let hid = if act.is_empty() {
            0.0
        } else {
            let row = action * H_ACT;
            act.iter().map(|&(j, v)| self.w_out_sign[row + j] * v).sum::<f32>().clamp(-1.0, 1.0)
        };
        let lin = Self::predict_lin(&self.w_lin_sign, rel, action, r);
        (0.20 * hid + 0.80 * lin).clamp(-1.0, 1.0)
    }

    fn max_auth(&self) -> f32 {
        let rm = self.rel_gates.iter().map(AuthorityGate::authority).fold(0.0f32, f32::max);
        self.proprio_gates.iter().map(AuthorityGate::authority).fold(rm, f32::max)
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
    proprio_base_p: Vec<f32>,
    // Action-independent state-proximity critic `V(rel) in [0,1]` & `V_signed(rel) in [-1,1]`
    // (shared across motor slots so actuator remap instantly bootstraps new action advantages via `ΔV`!).
    w_in_v: Vec<f32>,   // [H_VAL * R]
    w_out_v: Vec<f32>,  // [H_VAL]
    w_out_vs: Vec<f32>, // [H_VAL]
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
    cortex: Option<PlasticValenceNet>,
    valence_gate: AuthorityGate,
    context_gate: AuthorityGate,
    act_effort: Vec<f32>,
    #[serde(default)]
    ticks_since_pos: u32,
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
        let mut s = config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let w_in_world = (0..H_WORLD * (2 * r)).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect();
        let ww0 = 0.5 / (K_WORLD as f32 * if config.mode == Mode::SpikingBinary { 1.0 } else { 0.72 });
        let w_out_world = vec![ww0; r * H_WORLD];
        let w_in_v = (0..H_VAL * r).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect();
        let slot0 = MotorSlot::new(na, r, p_dim, config.seed ^ 0x51a7_0000, config.mode);
        let wm_ctx = (k_ctx > 0).then(|| ContextMemoryZone::new(k_ctx, 0.975, 0.25, config.mode).with_event_gate(true));
        let epi_plain = EpisodicMemory::new(c, 2, config.seed ^ 0x4301_0001, config.mode, true)
            .with_event_driven(config.use_event_driven)
            .with_replay(c == PATCH_DIM);
        let epi_ctx = (k_ctx > 0).then(|| {
            EpisodicMemory::new(k_ctx + c, 2, config.seed ^ 0x4301_0002, config.mode, true)
                .with_event_driven(config.use_event_driven)
        });
        let cortex = (c == PATCH_DIM).then(|| {
            PlasticValenceNet::new(config.seed ^ 0x4301_0003, config.mode)
                .with_event_driven(config.use_event_driven)
                .with_plastic_cortex(true, false, false)
        });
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
            proprio_base_p: vec![0.5; p_dim],
            w_in_v,
            w_out_v: vec![0.0; H_VAL],
            w_out_vs: vec![0.0; H_VAL],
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
            cortex,
            valence_gate: AuthorityGate::new(1),
            context_gate: AuthorityGate::with_window(1, 0.95, 3.5),
            act_effort: vec![0.0; na],
            ticks_since_pos: 0,
        })
    }

    #[inline] pub fn config(&self) -> RelConfig { self.config }
    #[inline] pub fn tick(&self) -> u64 { self.tick }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    #[inline] pub fn active_slot(&self) -> usize { self.active_slot }
    #[inline] pub fn active_slot_updates(&self) -> u64 { self.slots[self.active_slot].updates }
    #[inline] pub fn active_slot_sign_updates(&self) -> u64 { self.slots[self.active_slot].sign_updates }
    #[inline] pub fn has_signed_mode(&self) -> bool { self.pos_events >= 1 && self.pos_events >= self.vanish_pos_events && self.neg_events > 0 }
    #[inline] pub fn total_events(&self) -> u64 { self.vanish_events.saturating_add(self.pos_events) }
    #[inline] pub fn num_slots(&self) -> usize { self.slots.len() }
    #[inline] pub fn slot_switches(&self) -> u64 { self.slot_switches }
    #[inline] pub fn rel_max_auth(&self) -> f32 { self.slots[self.active_slot].max_auth() }
    #[inline] pub fn rel_gate(&self, bit: usize) -> Option<&AuthorityGate> { self.slots[self.active_slot].rel_gates.get(bit) }
    #[inline] pub fn valence_gate(&self) -> &AuthorityGate { &self.valence_gate }
    #[inline] pub fn context_gate(&self) -> &AuthorityGate { &self.context_gate }
    #[inline] pub fn wm_ctx(&self) -> Option<&ContextMemoryZone> { self.wm_ctx.as_ref() }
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
        if let Some(wm) = self.wm_ctx.as_mut() { wm.clear(); }
    }

    pub fn reconnect(&mut self, entities: &[EntityObs], context: Option<&[u8]>) -> Result<(), CoreError> {
        self.validate_inputs(Some(entities), context, None, 0.0, 0.0)?;
        self.clear_continuity();
        if let (Some(wm), Some(ctx)) = (self.wm_ctx.as_mut(), context) { wm.step(ctx); }
        let r = usize::from(self.config.rel_dim);
        self.prev_entities = entities.iter().map(|e| TrackedPrev {
            id: e.id,
            content: e.content.clone(),
            rel: e.rel.clone(),
            prev_rel: vec![0; r],
            has_prev_rel: false,
            age: 1,
            moved_recently: false,
            v_elig: Vec::new(),
            elig: Vec::new(),
        }).collect();
        self.has_prev = true;
        Ok(())
    }

    #[inline]
    fn event_rel_weights(&self) -> Vec<f32> {
        if self.vanish_events == 0 { return vec![0.0; usize::from(self.config.rel_dim)]; }
        self.vanish_rel.iter().zip(&self.bg_rel).map(|(&ev, &bg)| (ev - bg).max(0.0)).collect()
    }

    #[inline]
    fn signed_rel_weights(&self) -> Vec<f32> {
        if self.pos_events == 0 || self.neg_events == 0 { return vec![0.0; usize::from(self.config.rel_dim)]; }
        self.pos_rel.iter().zip(&self.neg_rel).map(|(&p, &n)| (p - n).clamp(-1.0, 1.0)).collect()
    }

    fn event_score(&self, rel: &[u8]) -> f32 {
        let w = self.event_rel_weights();
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for (&wk, &b) in w.iter().zip(rel) {
            if wk > 0.10 {
                den += wk;
                if b != 0 { num += wk; }
            }
        }
        if den <= 1e-4 { 0.0 } else { (num / den).clamp(0.0, 1.0) }
    }

    fn signed_event_score(&self, rel: &[u8]) -> f32 {
        let w = self.signed_rel_weights();
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for (&wk, &b) in w.iter().zip(rel) {
            if wk.abs() > 0.18 {
                den += wk.abs();
                if b != 0 { num += wk; }
            }
        }
        if den <= 1e-4 { 0.0 } else { (num / den).clamp(-1.0, 1.0) }
    }

    fn encode_v(&self, rel: &[u8]) -> Vec<(usize, f32)> {
        let r = usize::from(self.config.rel_dim);
        sparse_topk_inner(&self.w_in_v, None, rel, H_VAL, r, K_VAL, self.config.mode, false, self.config.use_event_driven)
    }

    fn predict_v_from(&self, act: &[(usize, f32)]) -> f32 {
        if act.is_empty() { return 0.0; }
        act.iter().map(|&(j, v)| self.w_out_v[j] * v).sum::<f32>().clamp(0.0, 1.0)
    }

    fn predict_v(&self, rel: &[u8]) -> f32 {
        let act = self.encode_v(rel);
        self.predict_v_from(&act)
    }

    fn predict_vs_lin(&self, rel: &[u8]) -> f32 {
        let r = usize::from(self.config.rel_dim);
        let (mut s, mut n) = (0.0f32, 0u32);
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 { s += self.w_lin_vs[k]; n += 1; }
        }
        if n == 0 { 0.0 } else { (s / n as f32).clamp(-1.0, 1.0) }
    }

    fn predict_vs_probs(&self, probs: &[f32]) -> f32 {
        let r = usize::from(self.config.rel_dim);
        let (mut s, mut d) = (0.0f32, 0.0f32);
        for (k, &p) in probs.iter().enumerate().take(r) {
            s += p * self.w_lin_vs[k];
            d += p;
        }
        if d <= 1e-4 { 0.0 } else { (s / d).clamp(-1.0, 1.0) }
    }

    fn predict_vs(&self, rel: &[u8]) -> f32 {
        self.predict_vs_lin(rel)
    }

    fn world_input(prev_rel: &[u8], rel: &[u8], has_prev_rel: bool) -> Vec<u8> {
        let r = rel.len();
        let mut x = vec![0u8; 2 * r];
        if has_prev_rel { x[..r].copy_from_slice(prev_rel); }
        x[r..].copy_from_slice(rel);
        x
    }

    fn predict_world(&self, prev_rel: &[u8], rel: &[u8], has_prev_rel: bool) -> (Vec<f32>, Vec<f32>, Vec<(usize, f32)>) {
        let r = usize::from(self.config.rel_dim);
        let x = Self::world_input(prev_rel, rel, has_prev_rel);
        let act = sparse_topk_inner(&self.w_in_world, None, &x, H_WORLD, 2 * r, K_WORLD, self.config.mode, true, self.config.use_event_driven);
        let mut p_hist = vec![0.0f32; r];
        let mut p_best = vec![0.0f32; r];
        for k in 0..r {
            let row = k * H_WORLD;
            let ph = if act.is_empty() {
                self.world_base_p[k]
            } else {
                act.iter().map(|&(j, v)| self.w_out_world[row + j] * v).sum::<f32>().clamp(0.0, 1.0)
            };
            p_hist[k] = ph;
            p_best[k] = if self.world_ew_hist[k] <= self.world_ew_base[k] { ph } else { self.world_base_p[k] };
        }
        (p_best, p_hist, act)
    }

    fn update_world(&mut self, y: &[u8], p_hist: &[f32], act: &[(usize, f32)]) {
        let r = usize::from(self.config.rel_dim);
        let norm = act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
        for (k, &yk_b) in y.iter().enumerate().take(r) {
            let yk = f32::from(yk_b);
            self.world_ew_hist[k] = (1.0 - ERR_ALPHA) * self.world_ew_hist[k] + ERR_ALPHA * (p_hist[k] - yk).powi(2);
            self.world_ew_base[k] = (1.0 - ERR_ALPHA) * self.world_ew_base[k] + ERR_ALPHA * (self.world_base_p[k] - yk).powi(2);
            self.world_base_p[k] = (1.0 - 0.05) * self.world_base_p[k] + 0.05 * yk;
            if !act.is_empty() {
                let sw = (LR_WORLD / norm) * (yk - p_hist[k]);
                let row = k * H_WORLD;
                for &(j, v) in act {
                    self.w_out_world[row + j] = (self.w_out_world[row + j] + sw * v).clamp(-0.5, 1.5);
                }
            }
        }
    }

    fn plain_content_val(&self, content: &[u8]) -> (f32, f32) {
        let (v, c, _) = self.plain_content_val_stale(content);
        (v, c)
    }

    fn plain_content_val_stale(&self, content: &[u8]) -> (f32, f32, f32) {
        let (ev, ec) = self.epi_plain.query_signed(content);
        let e_stale = self.epi_plain.query_staleness(content);
        if let Some(cx) = self.cortex.as_ref() && content.len() == PATCH_DIM {
            let mut pat = [0u8; PATCH_DIM];
            pat.copy_from_slice(content);
            let (sv, sc, c_stale) = cx.predict(&pat);
            // Trust pattern-separated DG/CA3 episodic memory first; never let coarse cortical
            // overlap hallucinate strong valence onto never-experienced shapes (e.g. static walls).
            if ec < 0.05 { return (0.10 * sv, 0.10 * sc, c_stale); }
            let w = ec / (ec + 0.20 * sc + 1e-4);
            return (w * ev + (1.0 - w) * sv, ec.max(sc), e_stale);
        }
        (ev, ec, e_stale)
    }

    /// Strictly read-only content valence conditioned on active working-memory context (if trusted).
    pub fn query_content_val(&self, content: &[u8]) -> Result<(f32, f32), CoreError> {
        let (v, c, _) = self.query_content_val_stale(content)?;
        Ok((v, c))
    }

    fn query_content_val_stale(&self, content: &[u8]) -> Result<(f32, f32, f32), CoreError> {
        val_bin_obs(content, usize::from(self.config.content_dim))?;
        let (pv, pc, p_stale) = self.plain_content_val_stale(content);
        if let (Some(wm), Some(ec_mem)) = (self.wm_ctx.as_ref(), self.epi_ctx.as_ref()) && wm.is_active() {
            let mut key = vec![0u8; usize::from(self.config.context_dim) + content.len()];
            wm.write_bits_into(&mut key[..usize::from(self.config.context_dim)]);
            key[usize::from(self.config.context_dim)..].copy_from_slice(content);
            let (cv, cc) = ec_mem.query_signed(&key);
            let c_stale = ec_mem.query_staleness(&key);
            let ca = self.context_gate.authority();
            let distrust = self.context_gate.losses >= 3 && ca < 0.15 && self.context_gate.expected_err() > 0.35;
            if !distrust && cc >= 0.20 {
                // Blend context-bound episodic prediction by developmental context_gate authority
                // (plus tentative pull when plain content is genuinely ambiguous/zero).
                let plain_ambig = pc < 0.20 || pv.abs() < 0.15;
                let alpha = if ca >= 0.25 { ca } else if plain_ambig && self.context_gate.retractions == 0 { 0.65 * cc } else { 0.0 };
                if alpha > 0.0 {
                    return Ok((alpha * cv + (1.0 - alpha) * pv, cc.max(pc), c_stale));
                }
            }
        }
        Ok((pv, pc, p_stale))
    }

    /// Strictly read-only predicted next relation probabilities `r_{t+1}` under candidate `action`.
    pub fn query_transition(&self, rel: &[u8], action: u16) -> Result<Vec<f32>, CoreError> {
        val_bin_obs(rel, usize::from(self.config.rel_dim))?;
        val_act_id(action, self.config.num_actions)?;
        let r = usize::from(self.config.rel_dim);
        let slot = &self.slots[self.active_slot];
        let act = slot.encode_sep(rel, usize::from(action), r, self.config.mode, self.config.use_event_driven);
        Ok(slot.predict_rel_from(&act, usize::from(action), r))
    }

    /// Strictly read-only prospective action selection over anonymous `entities` (zero state mutation).
    pub fn query_plan(&self, entities: &[EntityObs]) -> Result<Option<RelPlan>, CoreError> {
        let (c, r, na) = (
            usize::from(self.config.content_dim),
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
        );
        for e in entities {
            val_bin_obs(&e.content, c)?;
            val_bin_obs(&e.rel, r)?;
        }
        let slot = &self.slots[self.active_slot];
        let rel_auth = slot.max_auth();
        if rel_auth < 0.30 || entities.is_empty() {
            return Ok(None);
        }
        let has_ev = self.vanish_events >= 1;
        let has_sg = self.has_signed_mode();
        if !has_ev && !has_sg {
            return Ok(None);
        }

        // Precompute read-only content valences, staleness, and current state proximities once per entity.
        let vals: Vec<(f32, f32, f32)> = entities.iter().map(|e| self.query_content_val_stale(&e.content).unwrap_or((0.0, 0.0, 0.0))).collect();
        let v_nows: Vec<f32> = entities.iter().map(|e| self.predict_v(&e.rel)).collect();
        let vs_nows: Vec<f32> = entities.iter().map(|e| self.predict_vs(&e.rel)).collect();
        let any_known_pos = vals.iter().any(|&(v, cf, _)| v >= 0.15 && cf >= 0.15);
        let starving = !any_known_pos && self.ticks_since_pos >= 10;
        let max_neg_stale = vals.iter().filter(|&&(v, _, _)| v <= -0.15).map(|&(_, _, st)| st).fold(0.0f32, f32::max);
        let mut scores = vec![0.0f32; na];
        let mut r1_buf = vec![0u8; r];
        for (a, sc_dst) in scores.iter_mut().enumerate() {
            let mut best_pos = f32::NEG_INFINITY;
            let mut sum_neg = 0.0f32;
            let mut best_sign = f32::NEG_INFINITY;
            for (ei, e) in entities.iter().enumerate() {
                let act_sep = slot.encode_sep(&e.rel, a, r, self.config.mode, self.config.use_event_driven);
                let act_val = slot.encode_val(&e.rel, a, r, self.config.mode, self.config.use_event_driven);
                let pred_r = slot.predict_rel_from(&act_sep, a, r);
                for k in 0..r { r1_buf[k] = u8::from(pred_r[k] >= 0.5); }
                if has_ev {
                    let adv_direct = slot.predict_adv_from(&act_val, &e.rel, a, r);
                    // Strictly read-only 1-step forward lookahead through learned `H_act` into `V(rel)`,
                    // weighted by `H_act`'s own prediction confidence `mean|2p - 1|` (automatically 0
                    // on unseen/vanishing actions and fresh slots!).
                    let mod_conf = pred_r.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32;
                    let v_next = self.predict_v(&r1_buf);
                    let adv_model = ((v_next - v_nows[ei]) * 5.0).clamp(-1.0, 1.0);
                    let w_mod = if v_nows[ei] >= 0.78 && adv_direct > 0.25 { 0.0 } else { 0.30 * mod_conf };
                    let prog = ((1.0 - w_mod) * adv_direct + w_mod * adv_model).clamp(-1.0, 1.0);
                    let (v, cf, stale) = vals[ei];
                    let eff_v = if v >= 0.10 {
                        v
                    } else if v <= -0.15 {
                        // When starving with zero known positive target, re-verify the stalest
                        // negative belief (strictly excluding `stale == 0` just-confirmed negative)
                        // rather than hiding in a corner after a valence reversal.
                        if starving && !has_sg && max_neg_stale >= 0.75 && stale >= max_neg_stale - 0.15 { 0.38 } else { v }
                    } else if !any_known_pos {
                        // Gentle curiosity pull toward unfamiliar anonymous entities when no positive target is known yet.
                        0.40 * (1.0 - cf)
                    } else {
                        0.0
                    };
                    if eff_v > 0.0 {
                        let prox_w = 0.35 + 0.65 * v_nows[ei];
                        let sc = eff_v * prox_w * prog;
                        if sc > best_pos { best_pos = sc; }
                    } else if eff_v < 0.0 && !has_sg {
                        // Cubic proximity avoidance: hard-stop repulsion at d==1 without trapping at far distances.
                        let vn = v_nows[ei];
                        let risk = (vn * vn * vn) * (prog + 0.35).max(0.0);
                        sum_neg += 1.8 * eff_v * risk;
                    }
                }
                if has_sg {
                    let sg_direct = slot.predict_sign_from(&act_val, &e.rel, a, r);
                    let mod_conf = pred_r.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32;
                    let vs_next = self.predict_vs_probs(&pred_r);
                    let sg_model = ((vs_next - vs_nows[ei]) * 8.0).clamp(-1.0, 1.0);
                    let w_mod = 0.50 * mod_conf;
                    let sg = ((1.0 - w_mod) * sg_direct + w_mod * sg_model).clamp(-1.0, 1.0);
                    if sg > best_sign { best_sign = sg; }
                }
            }
            let pos_term = if best_pos.is_finite() { best_pos } else { 0.0 };
            let sg_term = if has_sg && best_sign.is_finite() { best_sign } else { 0.0 };
            *sc_dst = pos_term + sum_neg + sg_term - self.act_effort[a];
        }
        let (mut bi, mut mx, mut mn) = (0usize, f32::NEG_INFINITY, f32::INFINITY);
        for (i, &s) in scores.iter().enumerate() {
            if s > mx { mx = s; bi = i; }
            if s < mn { mn = s; }
        }
        if mx - mn <= 0.015 {
            return Ok(None);
        }
        Ok(Some(RelPlan { best_action: bi as u16, scores, authority: rel_auth }))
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
        self.validate_inputs(entities, context, prev_action, utility, effort)?;
        if let Some(pr) = proprio {
            let pd = usize::from(self.config.proprio_dim);
            if pd == 0 { return Err(CoreError::LengthMismatch { expected: 0, got: pr.len() }); }
            val_bin_obs(pr, pd)?;
        }
        self.tick = self.tick.saturating_add(1);
        self.slot_switch_cd = self.slot_switch_cd.saturating_sub(1);
        if utility > 0.0 { self.ticks_since_pos = 0; } else { self.ticks_since_pos = self.ticks_since_pos.saturating_add(1); }
        let Some(ents) = entities else {
            self.clear_continuity();
            return Ok(RelStepOut {
                tick: self.tick, transition_valid: false, action_transition_valid: false,
                motor_slot: self.active_slot, motor_slots_total: self.slots.len(),
                rel_max_auth: self.rel_max_auth(), valence_auth: self.valence_gate.authority(),
                context_auth: self.context_gate.authority(), high_conf_error: false, rel_retracted: false,
            });
        };
        if !self.has_prev {
            self.reconnect(ents, context)?;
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

        // 2. Utility & Content / Event-Relation learning (strictly when `utility != 0.0`).
        let mut attributed_prev_idx: Option<usize> = None;
        if utility != 0.0 {
            let vanished_hit = if !vanished.is_empty() {
                vanished.iter().copied().max_by(|&a, &b| {
                    let (ea, eb) = (self.event_score(&self.prev_entities[a].rel), self.event_score(&self.prev_entities[b].rel));
                    let (ha, hb) = (ea > 0.15, eb > 0.15);
                    ha.cmp(&hb)
                        .then_with(|| ea.total_cmp(&eb))
                        .then_with(|| self.prev_entities[a].age.cmp(&self.prev_entities[b].age))
                })
            } else { None };
            let target_pi = vanished_hit.or_else(|| {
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
                let is_vanished = vanished_hit.is_some();
                let (plain_pre, plain_conf) = self.plain_content_val(&pe_content);

                // Context-bound & plain content valence strictly belong to vanishing-contact events
                // (so non-vanishing relational bounces such as Pong hits never corrupt vanish valence).
                if is_vanished {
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
                            } else {
                                self.context_gate.observe_uncomparable(ctx_conf, wrong_ctx, Some(f64::from(err_ctx)));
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
                            let a_neg = if self.neg_events == 1 { 1.0 } else { EV_ALPHA };
                            for (dst, &b) in self.neg_rel.iter_mut().zip(&pe_rel) {
                                *dst = (1.0 - a_neg) * *dst + a_neg * f32::from(b);
                            }
                        }
                    } else if u_cl > 0.0 {
                        self.pos_events = self.pos_events.saturating_add(1);
                        let a = if self.pos_events == 1 { 1.0 } else { EV_ALPHA };
                        for (dst, &b) in self.pos_rel.iter_mut().zip(&pe_rel) {
                            *dst = (1.0 - a) * *dst + a * f32::from(b);
                        }
                    } else if u_cl < 0.0 {
                        self.neg_events = self.neg_events.saturating_add(1);
                        let a = if self.neg_events == 1 { 1.0 } else { EV_ALPHA };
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
                    if !vanished.is_empty() {
                        let pred = self.predict_v_from(spikes);
                        let step = (LR_V * 1.4 * lam / norm) * (disc - pred);
                        for &(j, v) in spikes { self.w_out_v[j] = (self.w_out_v[j] + step * v).clamp(-0.2, 1.5); }
                    }
                    disc *= SUCC_GAMMA;
                    lam *= ELIG_LAMBDA;
                }
            }

            // 3b. Action-conditioned terminal advantage credit (strictly on actually-executed actions!).
            if let Some(a) = prev_action {
                let ai = usize::from(a);
                self.action_updates = self.action_updates.saturating_add(1);
                self.act_effort[ai] = 0.85 * self.act_effort[ai] + 0.15 * effort.max(0.0);
                if let Some(pi) = attributed_prev_idx && !vanished.is_empty() {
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
            let mut matched_v_spikes: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            let mut matched_val_spikes: Vec<(usize, u16, Vec<(usize, f32)>)> = Vec::new();
            for &(pi, ci) in &matched {
                let pe_rel = self.prev_entities[pi].rel.clone();
                let pe_prev_rel = self.prev_entities[pi].prev_rel.clone();
                let pe_has_prev = self.prev_entities[pi].has_prev_rel;
                let cur_rel = &ents[ci].rel;
                let v_act_prev = self.encode_v(&pe_rel);
                let v_act_cur = self.encode_v(cur_rel);
                let v_prev = self.predict_v_from(&v_act_prev);
                let v_cur = self.predict_v_from(&v_act_cur);
                let vs_prev = self.predict_vs_lin(&pe_rel);
                let vs_cur = self.predict_vs_lin(cur_rel);
                if !v_act_prev.is_empty() { matched_v_spikes.push((ci, v_act_prev.clone())); }
                let (pw_best, pw_hist, w_act) = self.predict_world(&pe_prev_rel, &pe_rel, pe_has_prev);
                if let Some(a) = prev_action {
                    let ai = usize::from(a);
                    let slot = &mut self.slots[self.active_slot];
                    slot.last_used_tick = self.tick;
                    slot.updates = slot.updates.saturating_add(1);
                    let act_sep = slot.encode_sep(&pe_rel, ai, r, mode, ed);
                    let act_val = slot.encode_val(&pe_rel, ai, r, mode, ed);
                    if !act_val.is_empty() { matched_val_spikes.push((ci, a, act_val.clone())); }
                    let pa_pred = slot.predict_rel_from(&act_sep, ai, r);
                    // Repeated identical stalled frames (e.g. pushing into the same static boundary wall)
                    // are one correlated stall event and must not accumulate spurious remap losses.
                    let repeated_stall = cur_rel.as_slice() == pe_rel.as_slice() && pe_has_prev && pe_rel == pe_prev_rel;
                    for k in 0..r {
                        let y = f32::from(cur_rel[k]);
                        let ea = brier_scaled(pa_pred[k], y);
                        let ew = brier_scaled(pw_best[k], y);
                        let conf = (2.0 * pa_pred[k] - 1.0).abs();
                        let wrong = (pa_pred[k] >= 0.5) != (cur_rel[k] == 1);
                        if !repeated_stall {
                            if slot.ever_mature[k] {
                                slot_loss_sum += (pa_pred[k] - y).powi(2);
                                slot_loss_n += 1;
                            }
                            slot.rel_gates[k].observe(self.tick, ea, ew, conf, wrong, Some(f64::from((pa_pred[k] - y).powi(2))));
                            if slot.rel_gates[k].authority() >= 0.50 { slot.ever_mature[k] = true; }
                        }
                    }
                    // Update `H_act` relation transition weights (pattern-separated assembly).
                    if !act_sep.is_empty() {
                        let norm = act_sep.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        let ab = ai * r * H_ACT;
                        for (k, &ck) in cur_rel.iter().enumerate().take(r) {
                            let step = (LR_ACT_REL / norm) * (f32::from(ck) - pa_pred[k]);
                            let row = ab + k * H_ACT;
                            for &(j, v) in &act_sep {
                                slot.w_out_rel[row + j] = (slot.w_out_rel[row + j] + step * v).clamp(-0.5, 1.5);
                            }
                        }
                    }
                    // Zero-mean potential-based action advantage `A(rel, a)` from `ΔV = V(cur) - V(prev)`!
                    // Moving closer => `+1`, moving farther => `-1`; on identical stalled relation
                    // (`cur_rel == pe_rel`) gently extinguish stale advantage toward `0` so wall pushes self-unstick.
                    if !act_val.is_empty() {
                        let norm = act_val.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
                        if self.vanish_events > 0 {
                            let dv = v_cur - v_prev;
                            let row = ai * H_ACT;
                            let hid = act_val.iter().map(|&(j, v)| slot.w_out_succ[row + j] * v).sum::<f32>().clamp(-1.0, 1.0);
                            if dv.abs() > 0.012 {
                                let tgt_adv = (dv * 9.0).clamp(-1.0, 1.0);
                                let step = (LR_ADV / norm) * (tgt_adv - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_succ[row + j] = (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                                MotorSlot::update_lin(&mut slot.w_lin_adv, &pe_rel, ai, na, r, tgt_adv, LR_LIN);
                            } else if repeated_stall {
                                let step = (LR_ADV * 0.12 / norm) * (0.0 - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_succ[row + j] = (slot.w_out_succ[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                                MotorSlot::update_lin(&mut slot.w_lin_adv, &pe_rel, ai, na, r, 0.0, LR_LIN * 0.12);
                            }
                        }
                        if self.pos_events >= 1 && self.pos_events >= self.vanish_pos_events && self.neg_events > 0 {
                            let dvs = vs_cur - vs_prev;
                            let row = ai * H_ACT;
                            let hid = act_val.iter().map(|&(j, v)| slot.w_out_sign[row + j] * v).sum::<f32>().clamp(-1.0, 1.0);
                            if dvs.abs() > 0.020 {
                                slot.sign_updates = slot.sign_updates.saturating_add(1);
                                let tgt_s = (dvs * 8.0).clamp(-1.0, 1.0);
                                let step = (LR_SIGNED * 0.45 / norm) * (tgt_s - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_sign[row + j] = (slot.w_out_sign[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                                MotorSlot::update_lin(&mut slot.w_lin_sign, &pe_rel, ai, na, r, tgt_s, 0.08);
                            } else if repeated_stall {
                                let step = (LR_SIGNED * 0.10 / norm) * (0.0 - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_sign[row + j] = (slot.w_out_sign[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                                MotorSlot::update_lin(&mut slot.w_lin_sign, &pe_rel, ai, na, r, 0.0, 0.04);
                            }
                        }
                    }
                }
                // Gentle TD-0 maintenance on action-independent `V(rel)` and `V_signed(rel)`.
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
                        // Anchor noise-free `w_lin_vs` strictly on emergent `pos_rel - neg_rel` contrast
                        // + Bellman propagation `SUCC_GAMMA * vs_cur` across disjoint distance rings.
                        let sg_prev = self.signed_event_score(&pe_rel);
                        let sg_cur = self.signed_event_score(cur_rel);
                        let tgt = if sg_prev >= 0.20 {
                            1.0
                        } else if sg_cur >= 0.20 {
                            SUCC_GAMMA
                        } else {
                            SUCC_GAMMA * vs_cur.max(0.0)
                        };
                        let n_on: u32 = pe_rel.iter().take(r).map(|&b| u32::from(b != 0)).sum();
                        if n_on > 0 {
                            let step = 0.15 * (tgt - vs_prev);
                            for (k, &b) in pe_rel.iter().enumerate().take(r) {
                                if b != 0 {
                                    self.w_lin_vs[k] = (self.w_lin_vs[k] + step).clamp(-0.2, 1.5);
                                }
                            }
                        }
                    }
                }
                self.update_world(cur_rel, &pw_hist, &w_act);
            }

            // Detect genuine systemic actuator remap via `rel_gates` / `proprio_gates` Page-CUSUM collapse -> multi-slot switch!
            let slot_before_switch = self.active_slot;
            let prev_p_rets: Vec<u64> = self.slots[self.active_slot].proprio_gates.iter().map(|g| g.retractions).collect();
            if let (Some(a), Some(pr)) = (prev_action, proprio) {
                let (ai, pd) = (usize::from(a), usize::from(self.config.proprio_dim));
                let slot = &mut self.slots[self.active_slot];
                slot.last_used_tick = self.tick;
                slot.updates = slot.updates.saturating_add(1);
                for (k, &yk_b) in pr.iter().enumerate().take(pd) {
                    let y = f32::from(yk_b);
                    let idx = ai * pd + k;
                    let pa_p = slot.w_proprio[idx];
                    let pb_p = self.proprio_base_p[k];
                    let ea = brier_scaled(pa_p, y);
                    let ew = brier_scaled(pb_p, y);
                    let conf = (2.0 * pa_p - 1.0).abs();
                    let wrong = (pa_p >= 0.5) != (yk_b == 1);
                    slot.proprio_gates[k].observe(self.tick, ea, ew, conf, wrong, Some(f64::from((pa_p - y).powi(2))));
                    slot.w_proprio[idx] = (pa_p + 0.25 * (y - pa_p)).clamp(0.0, 1.0);
                    self.proprio_base_p[k] = (pb_p + 0.05 * (y - pb_p)).clamp(0.0, 1.0);
                }
            } else if let Some(pr) = proprio {
                for (k, &yk_b) in pr.iter().enumerate().take(usize::from(self.config.proprio_dim)) {
                    self.proprio_base_p[k] = (self.proprio_base_p[k] + 0.05 * (f32::from(yk_b) - self.proprio_base_p[k])).clamp(0.0, 1.0);
                }
            }
            if prev_action.is_some() {
                let any_rel_ret = self.slots[self.active_slot].rel_gates.iter().zip(&prev_rets).any(|(g, &pr)| g.retractions > pr);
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
                if any_ret {
                    rel_retracted = true;
                    // Only switch motor slots on genuine systemic collapse of a seasoned mature slot
                    // (prevents false thrashing from isolated wall bumps or moving objects).
                    let slot = &self.slots[self.active_slot];
                    let systemic_collapse = slot.peak_max_auth >= 0.65 && cur_max < 0.25 && slot.updates >= 100;
                    if systemic_collapse && self.slot_switch_cd == 0 && self.config.max_motor_slots > 1 {
                        self.switch_or_allocate_slot();
                    }
                }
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

            // Update tracked previous entities + local synaptic eligibility traces for next tick.
            let mut next_prev = Vec::with_capacity(ents.len());
            for (ci, e) in ents.iter().enumerate() {
                if let Some(old) = self.prev_entities.iter().find(|p| p.id == e.id) {
                    let moved = old.rel != e.rel;
                    let mut v_elig = old.v_elig.clone();
                    if let Some((_, sp)) = matched_v_spikes.iter().find(|(idx, _)| *idx == ci) {
                        if v_elig.len() >= ELIG_LEN { v_elig.remove(0); }
                        v_elig.push(sp.clone());
                    }
                    let mut elig = if self.active_slot == slot_before_switch { old.elig.clone() } else { Vec::new() };
                    if self.active_slot == slot_before_switch
                        && let Some((_, a_exec, sp)) = matched_val_spikes.iter().find(|(idx, _, _)| *idx == ci)
                    {
                        if elig.len() >= ELIG_LEN { elig.remove(0); }
                        elig.push((slot_before_switch, *a_exec, sp.clone()));
                    }
                    next_prev.push(TrackedPrev {
                        id: e.id,
                        content: e.content.clone(),
                        rel: e.rel.clone(),
                        prev_rel: old.rel.clone(),
                        has_prev_rel: true,
                        age: old.age.saturating_add(1),
                        moved_recently: moved,
                        v_elig,
                        elig,
                    });
                } else {
                    next_prev.push(TrackedPrev {
                        id: e.id,
                        content: e.content.clone(),
                        rel: e.rel.clone(),
                        prev_rel: vec![0; r],
                        has_prev_rel: false,
                        age: 1,
                        moved_recently: false,
                        v_elig: Vec::new(),
                        elig: Vec::new(),
                    });
                }
            }
            self.prev_entities = next_prev;
        } else {
            // Frozen (`learn == false`): advance only transient sensory continuity & WM, zero weight/trace drift.
            if let (Some(wm), Some(ctx)) = (self.wm_ctx.as_mut(), context) {
                wm.step(ctx);
            }
            let mut next_prev = Vec::with_capacity(ents.len());
            for e in ents {
                if let Some(old) = self.prev_entities.iter().find(|p| p.id == e.id) {
                    next_prev.push(TrackedPrev {
                        id: e.id,
                        content: e.content.clone(),
                        rel: e.rel.clone(),
                        prev_rel: old.rel.clone(),
                        has_prev_rel: true,
                        age: old.age.saturating_add(1),
                        moved_recently: old.rel != e.rel,
                        v_elig: Vec::new(),
                        elig: Vec::new(),
                    });
                } else {
                    next_prev.push(TrackedPrev {
                        id: e.id,
                        content: e.content.clone(),
                        rel: e.rel.clone(),
                        prev_rel: vec![0; r],
                        has_prev_rel: false,
                        age: 1,
                        moved_recently: false,
                        v_elig: Vec::new(),
                        elig: Vec::new(),
                    });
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
    }

    /// Read-only snapshot of learned weights, gates, and counters for frozen `learn=false` checks.
    pub fn learned_fingerprint_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(
            (&self.action_updates, &self.w_out_world, &self.w_out_v, &self.w_out_vs, &self.w_lin_vs, &self.slots, &self.active_slot, &self.slot_switches),
            (&self.bg_rel, &self.vanish_rel, &self.pos_rel, &self.neg_rel),
            (&self.epi_plain, &self.epi_ctx, &self.cortex, &self.valence_gate, &self.context_gate, &self.act_effort),
        ))
        .map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn validate_state(&self) -> Result<(), CoreError> {
        self.config.validate()?;
        let (r, p, na) = (usize::from(self.config.rel_dim), usize::from(self.config.proprio_dim), usize::from(self.config.num_actions));
        if self.w_in_world.len() != H_WORLD * 2 * r || self.w_out_world.len() != r * H_WORLD || self.w_in_v.len() != H_VAL * r || self.w_out_v.len() != H_VAL || self.w_out_vs.len() != H_VAL || self.w_lin_vs.len() != r || self.proprio_base_p.len() != p || self.slots.is_empty() || self.active_slot >= self.slots.len() || self.act_effort.len() != na {
            return Err(CoreError::Serialization("RelGraph dimension mismatch".into()));
        }
        for sl in &self.slots {
            if sl.w_in_act.len() != na * H_ACT * r || sl.w_out_rel.len() != na * r * H_ACT || sl.w_out_succ.len() != na * H_ACT || sl.w_out_sign.len() != na * H_ACT || sl.w_lin_adv.len() != na * r || sl.w_lin_sign.len() != na * r || sl.w_proprio.len() != na * p || sl.proprio_gates.len() != p || sl.rel_gates.len() != r {
                return Err(CoreError::Serialization("RelGraph MotorSlot dimension mismatch".into()));
            }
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
            let _ = g1.query_transition(&cur[0].rel, 0).unwrap();
            let _ = g1.query_content_val(&p1).unwrap();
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
            assert!(gn.rel_max_auth() <= 0.05 && gn.valence_gate().authority() <= 0.05, "noise leaked: {}", gn.rel_max_auth());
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
}
