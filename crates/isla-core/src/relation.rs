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
const LR_SIGNED: f32 = 0.32;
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
        }
    }
    #[inline] pub fn with_context(mut self, context_dim: u16) -> Self { self.context_dim = context_dim; self }
    #[inline] pub fn with_proprio(mut self, proprio_dim: u16) -> Self { self.proprio_dim = proprio_dim; self }
    #[inline] pub fn with_event_driven(mut self, ed: bool) -> Self { self.use_event_driven = ed; self }
    #[inline] pub fn with_max_slots(mut self, max_slots: u8) -> Self { self.max_motor_slots = max_slots; self }
    #[inline] pub fn with_multistep_block(mut self, enabled: bool) -> Self { self.use_multistep_block = enabled; self }
    #[inline] pub fn with_world_rollout(mut self, enabled: bool) -> Self { self.use_world_rollout = enabled; self }
    #[inline] pub fn with_active_verify(mut self, enabled: bool) -> Self { self.use_active_verify = enabled; self }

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
    /// Distinct recent relation vectors visited by this entity for fast `V_signed(rel)` traces.
    #[serde(default)]
    vs_elig: Vec<Vec<u8>>,
    /// Local synaptic eligibility trace over recent actually-executed `(slot_idx, action, active_val_spikes)`.
    #[serde(default)]
    elig: Vec<(usize, u16, Vec<(usize, f32)>)>,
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
            vs_elig: Vec::new(),
            elig: Vec::new(),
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
    /// Local per-synapse mean absolute target `[A * R]` for online precision/SNR weighting of
    /// `w_lin_sign`: automatically isolates sign-consistent directional cues (`|w|/abs ≈ 1`) and
    /// silences unsigned/ambiguous features (`adx`, `d`, `dy`) whose `w` cancels near `0`.
    #[serde(default)]
    w_lin_sign_abs: Vec<f32>,
    /// Monosynaptic residual transition fallback `[A * R * R]` for zero-shot cross-axis
    /// generalization in read-only multi-step imagination when `encode_sep` has not yet seen `(rel, a)`.
    #[serde(default)]
    w_lin_rel: Vec<f32>,
    /// Per-slot pattern-separated conjunctive blocking predictor `[A * H_ACT]` sharing `encode_sep`.
    #[serde(default)]
    w_out_block: Vec<f32>,
    /// Optional action -> proprioceptive self-change predictions `[A * P]` (separate from `V(rel)`!).
    #[serde(default)]
    w_proprio: Vec<f32>,
    #[serde(default)]
    proprio_gates: Vec<AuthorityGate>,
    #[serde(default)]
    proprio_ever_mature: Vec<bool>,
    rel_gates: Vec<AuthorityGate>,
    ever_mature: Vec<bool>,
    #[serde(default)]
    rel_last_obs_tick: Vec<u64>,
    #[serde(default)]
    act_visits: Vec<u16>,
    #[serde(default)]
    recent_ret_bits: Vec<(u64, usize)>,
    #[serde(default)]
    recent_p_ret_bits: Vec<(u64, usize)>,
    #[serde(default)]
    act_change_ema: Vec<f32>,
    #[serde(default)]
    act_change_n: Vec<u32>,
    #[serde(default)]
    act_moved_cnt: Vec<u32>,
    /// Per-channel action-step vs passive-step bit-flip rates `[R]` for jitter-robust
    /// separation of controllable steering channels from autonomous world channels.
    #[serde(default)]
    act_bit_flip_ema: Vec<f32>,
    #[serde(default)]
    pas_bit_flip_ema: Vec<f32>,
    #[serde(default)]
    act_bit_samples: u32,
    #[serde(default)]
    peak_max_auth: f32,
    /// Cerebellar consecutive high-confidence controllable/proprioceptive contradiction streak.
    #[serde(default)]
    ctrl_hce_streak: u8,
    rel_err_ema: f32,
    last_used_tick: u64,
    updates: u64,
    #[serde(default)]
    sign_updates: u64,
}

impl MotorSlot {
    fn new(na: usize, r: usize, p: usize, seed: u64, _mode: Mode) -> Self {
        let mut s = seed.wrapping_add(0x6a09_e667_f3bc_c908);
        let w_in_act = (0..na * H_ACT * r).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect();
        let rel_gates = (0..r).map(|_| AuthorityGate::with_window(2, 0.97, 10.0)).collect();
        let proprio_gates = (0..p).map(|_| AuthorityGate::with_window(2, 0.97, 12.0)).collect();
        Self {
            w_in_act,
            w_out_rel: vec![0.0; na * r * H_ACT],
            w_out_succ: vec![0.0; na * H_ACT],
            w_out_sign: vec![0.0; na * H_ACT],
            w_lin_adv: vec![0.0; na * r],
            w_lin_sign: vec![0.0; na * r],
            w_lin_sign_abs: vec![0.0; na * r],
            w_lin_rel: vec![0.0; na * r * r],
            w_out_block: vec![0.0; na * H_ACT],
            w_proprio: vec![0.25; na * p],
            proprio_gates,
            proprio_ever_mature: vec![false; p],
            rel_gates,
            ever_mature: vec![false; r],
            rel_last_obs_tick: vec![0; r],
            act_visits: vec![0; na],
            recent_ret_bits: Vec::new(),
            recent_p_ret_bits: Vec::new(),
            act_change_ema: vec![0.0; na],
            act_change_n: vec![0; na],
            act_moved_cnt: vec![0; na],
            act_bit_flip_ema: vec![0.0; r],
            pas_bit_flip_ema: vec![0.0; r],
            act_bit_samples: 0,
            peak_max_auth: 0.0,
            ctrl_hce_streak: 0,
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

    /// Residual pattern-separated next-relation prediction: `clamp(pe_rel[k] + Δ_act(pe_rel, a), 0, 1)`.
    /// Starts at identity persistence (`w_out_rel = 0.0`) so unchanged bits incur zero cold-start penalty
    /// and `H_act` competes strictly on genuine action-caused bit flips against persistence/history `H_world`.
    fn predict_rel_from(&self, act: &[(usize, f32)], pe_rel: &[u8], action: usize, r: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; r];
        for (k, dst) in out.iter_mut().enumerate() {
            let base = f32::from(pe_rel.get(k).copied().unwrap_or(0));
            if act.is_empty() {
                *dst = base;
            } else {
                let row = action * r * H_ACT + k * H_ACT;
                let delta: f32 = act.iter().map(|&(j, v)| self.w_out_rel[row + j] * v).sum();
                *dst = (base + delta).clamp(0.0, 1.0);
            }
        }
        out
    }

    fn predict_rel_lin(&self, pe_rel: &[u8], action: usize, r: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; r];
        if self.w_lin_rel.len() != self.act_visits.len() * r * r {
            for k in 0..r { out[k] = f32::from(pe_rel.get(k).copied().unwrap_or(0)); }
            return out;
        }
        let active: Vec<usize> = pe_rel.iter().enumerate().take(r).filter_map(|(m, &b)| (b != 0).then_some(m)).collect();
        let inv = if active.is_empty() { 0.0 } else { 1.0 / (active.len() as f32).sqrt() };
        let ab = action * r * r;
        for (k, dst) in out.iter_mut().enumerate() {
            let base = f32::from(pe_rel.get(k).copied().unwrap_or(0));
            let row = ab + k * r;
            let delta: f32 = active.iter().map(|&m| self.w_lin_rel[row + m]).sum::<f32>() * inv;
            *dst = (base + delta).clamp(0.0, 1.0);
        }
        out
    }

    fn update_rel_lin(&mut self, pe_rel: &[u8], cur_rel: &[u8], action: usize, r: usize, lr: f32) {
        if self.w_lin_rel.len() != self.act_visits.len() * r * r { return; }
        let active: Vec<usize> = pe_rel.iter().enumerate().take(r).filter_map(|(m, &b)| (b != 0).then_some(m)).collect();
        if active.is_empty() { return; }
        let inv = 1.0 / (active.len() as f32).sqrt();
        let ab = action * r * r;
        for (k, &ck) in cur_rel.iter().enumerate().take(r) {
            let base = f32::from(pe_rel[k]);
            let row = ab + k * r;
            let delta: f32 = active.iter().map(|&m| self.w_lin_rel[row + m]).sum::<f32>() * inv;
            let pred = (base + delta).clamp(0.0, 1.0);
            let step = (lr * inv) * (f32::from(ck) - pred);
            for &m in &active {
                self.w_lin_rel[row + m] = (self.w_lin_rel[row + m] + step).clamp(-1.5, 1.5);
            }
        }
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

    /// Smooth local precision-weighted linear signed-advantage readout (`prec = snr^3`, prior `0.35`):
    /// isolates sign-consistent directional cues (`snr ≈ 1`) while crushing unsigned/ambiguous noise
    /// without a hard zeroing cliff that could starve a recovering action.
    fn predict_lin_precision(w: &[f32], w_abs: &[f32], rel: &[u8], action: usize, r: usize) -> f32 {
        let row = action * r;
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 {
                let wk = w[row + k];
                let ak = w_abs.get(row + k).copied().unwrap_or(0.0);
                if ak > 0.05 {
                    let snr = (wk.abs() / ak.max(0.15)).clamp(0.0, 1.0);
                    let prec = snr * snr * snr;
                    num += prec * wk;
                    den += prec;
                }
            }
        }
        if den <= 1e-4 { 0.0 } else { (num / (den + 0.35)).clamp(-1.0, 1.0) }
    }

    /// Local per-synapse EMA update for precision-weighted signed action advantage (zero cross-action
    /// `-mean_a` poisoning, so BOTH `Left` and `Right` can simultaneously learn `-1.0` at `dx == 0`!).
    fn update_lin_precision(w: &mut [f32], w_abs: &mut [f32], rel: &[u8], action: usize, r: usize, target: f32, lr: f32) {
        let row = action * r;
        let t_abs = target.abs();
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 {
                let idx = row + k;
                w[idx] = ((1.0 - lr) * w[idx] + lr * target).clamp(-1.5, 1.5);
                if idx < w_abs.len() {
                    w_abs[idx] = ((1.0 - lr) * w_abs[idx] + lr * t_abs).clamp(0.0, 1.5);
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

    fn predict_sign_from(&self, act: &[(usize, f32)], rel: &[u8], _ctrl_mask: &[f32], action: usize, r: usize) -> f32 {
        let hid = if act.is_empty() {
            0.0
        } else {
            let row = action * H_ACT;
            act.iter().map(|&(j, v)| self.w_out_sign[row + j] * v).sum::<f32>().clamp(-1.0, 1.0)
        };
        let lin = Self::predict_lin_precision(&self.w_lin_sign, &self.w_lin_sign_abs, rel, action, r);
        (0.25 * hid + 0.75 * lin).clamp(-1.0, 1.0)
    }

    fn predict_block_from(&self, act_sep: &[(usize, f32)], action: usize) -> f32 {
        if act_sep.is_empty() { return 0.0; }
        let row = action * H_ACT;
        act_sep.iter().map(|&(j, v)| self.w_out_block[row + j] * v).sum::<f32>().clamp(0.0, 1.0)
    }

    fn update_block_from(&mut self, act_sep: &[(usize, f32)], action: usize, target: f32, lr: f32) {
        if act_sep.is_empty() { return; }
        let norm = act_sep.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
        let pred = self.predict_block_from(act_sep, action);
        let step = (lr / norm) * (target - pred);
        let row = action * H_ACT;
        for &(j, v) in act_sep {
            self.w_out_block[row + j] = (self.w_out_block[row + j] + step * v).clamp(-0.2, 1.5);
        }
    }

    fn rel_only_auth(&self) -> f32 {
        self.rel_gates.iter().map(AuthorityGate::authority).fold(0.0f32, f32::max)
    }

    fn max_auth(&self) -> f32 {
        let rm = self.rel_only_auth();
        self.proprio_gates.iter().map(AuthorityGate::authority).fold(rm, f32::max)
    }

    fn total_act_visits(&self) -> u32 {
        self.act_visits.iter().map(|&v| u32::from(v)).sum()
    }

    fn mature_max_volatility(&self) -> f32 {
        let rv = self.rel_gates.iter().enumerate()
            .filter(|&(k, g)| self.ever_mature[k] || g.authority() >= 0.30)
            .map(|(_, g)| g.volatility())
            .fold(0.0f32, f32::max);
        let pv = self.proprio_gates.iter().enumerate()
            .filter(|&(k, g)| self.proprio_ever_mature[k] || g.authority() >= 0.30)
            .map(|(_, g)| g.volatility())
            .fold(0.0f32, f32::max);
        rv.max(pv)
    }

    fn min_act_visits(&self) -> u16 {
        self.act_visits.iter().copied().min().unwrap_or(0)
    }

    fn is_passive_action(&self, ai: usize) -> bool {
        if ai >= self.act_change_ema.len() || self.updates < 30 {
            return false;
        }
        let pd = self.proprio_gates.len();
        if pd > 0 && self.w_proprio.len() == self.act_change_ema.len() * pd {
            let max_p = |a: usize| self.w_proprio[a * pd..(a + 1) * pd].iter().copied().fold(0.0f32, f32::max);
            let best_other_p = (0..self.act_change_ema.len()).filter(|&a| a != ai).map(&max_p).fold(0.0f32, f32::max);
            if best_other_p >= 0.55 {
                let p_ai = max_p(ai);
                let n_ai = self.act_change_n[ai];
                let min_other_n = (0..self.act_change_ema.len()).filter(|&a| a != ai).map(|a| self.act_change_n[a]).min().unwrap_or(0);
                if (n_ai >= 1 && p_ai <= 0.25) || (n_ai == 0 && min_other_n >= 12) {
                    return true;
                }
            }
        }
        if self.act_change_n.iter().any(|&c| c < 4) {
            return false;
        }
        let max_c = self.act_change_ema.iter().copied().fold(0.0f32, f32::max);
        max_c >= 0.04 && self.act_change_ema[ai] <= 0.68 * max_c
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
        })
    }

    #[inline] pub fn config(&self) -> RelConfig { self.config }
    #[inline] pub fn tick(&self) -> u64 { self.tick }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    #[inline] pub fn active_slot(&self) -> usize { self.active_slot }
    #[inline] pub fn active_slot_updates(&self) -> u64 { self.slots[self.active_slot].updates }
    #[inline] pub fn active_slot_sign_updates(&self) -> u64 { self.slots[self.active_slot].sign_updates }
    #[inline] pub fn has_signed_mode(&self) -> bool { self.pos_events >= 1 && self.pos_events >= self.vanish_pos_events && self.neg_events >= 1 }
    /// Developmental action-authority maturation for relational signed mode: learns silently from
    /// the very first hit/miss (`has_signed_mode()`), but only grants motor bias authority after
    /// `>= 2` independent positive and `>= 2` negative outcomes confirm the alignment contrast!
    #[inline] fn signed_mode_ready(&self) -> bool { self.pos_events >= 2 && self.pos_events >= self.vanish_pos_events && self.neg_events >= 2 }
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
    #[inline] pub fn is_entity_chaotic(&self, entity_id: u32) -> bool { self.prev_entities.iter().find(|p| p.id == entity_id).is_some_and(TrackedPrev::is_chaotic) }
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
        self.wm_plan.clear();
        self.wm_plan_ttl = 0;
        self.wm_inhibit.fill(0.0);
        self.wm_prev_state_hash = 0;
        self.wm_prev2_state_hash = 0;
        self.wm_prev_act = None;
        self.wm_explore_act = None;
        self.wm_explore_ttl = 0;
        if let Some(wm) = self.wm_ctx.as_mut() { wm.clear(); }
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

    #[inline]
    fn event_rel_weights(&self) -> Vec<f32> {
        if self.vanish_events == 0 { return vec![0.0; usize::from(self.config.rel_dim)]; }
        self.vanish_rel.iter().zip(&self.bg_rel).map(|(&ev, &bg)| (ev - bg).max(0.0)).collect()
    }

    /// Controllable-subspace weight for relation channel `k`: combines `rel_gates` authority with
    /// action-vs-passive flip causality (`act_bit_flip_ema` vs `pas_bit_flip_ema`), staying robust
    /// under sub-pixel bounding-box width jitter while cleanly zeroing uncontrollable channels (`dy`).
    #[inline]
    fn ctrl_weight(&self, k: usize) -> f32 {
        let slot = &self.slots[self.active_slot];
        if slot.act_bit_samples >= 20 && slot.act_bit_flip_ema.len() == usize::from(self.config.rel_dim) {
            let max_af = slot.act_bit_flip_ema.iter().copied().fold(0.0f32, f32::max);
            if max_af >= 0.04 {
                let af = slot.act_bit_flip_ema[k];
                let pf = slot.pas_bit_flip_ema.get(k).copied().unwrap_or(0.0);
                let g_auth = slot.rel_gates.get(k).map_or(0.0, AuthorityGate::authority);
                let ratio = af / (af + pf + 0.001);
                let rel_act = (af / (0.18 * max_af)).clamp(0.0, 1.0);
                // Smooth causal dominance gate: isolates pure controllable channels (`ratio >= 0.44`)
                // while suppressing both autonomous (`ratio ~ 0`) and passively-coupled mixed channels
                // (e.g. L1 distance rings whose flips are dominated by autonomous falling motion).
                let dom = ((ratio - 0.32) / 0.12).clamp(0.0, 1.0);
                let base = (g_auth / 0.25).clamp(0.0, 1.0).max(rel_act);
                return dom * base;
            }
        }
        if slot.rel_gates.iter().any(|g| g.authority() >= 0.45) {
            if let Some(g) = slot.rel_gates.get(k) {
                let a = (g.authority() / 0.25).clamp(0.0, 1.0);
                let w = if g.wins >= 1 && g.wins > g.losses { 0.85 } else { 0.0 };
                a.max(w)
            } else {
                0.0
            }
        } else {
            1.0
        }
    }

    #[inline]
    fn signed_rel_weights(&self) -> Vec<f32> {
        if self.pos_events == 0 || self.neg_events == 0 { return vec![0.0; usize::from(self.config.rel_dim)]; }
        self.pos_rel.iter().zip(&self.neg_rel).enumerate()
            .map(|(k, (&p, &n))| self.ctrl_weight(k) * (p - n).clamp(-1.0, 1.0))
            .collect()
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

    /// Emergent impact-horizon score on uncontrollable/autonomous channels shared by BOTH positive
    /// and negative utility events (`(1 - 0.85 * ctrl_w) * (0.5 * (pos_rel + neg_rel) - bg_rel)`):
    /// identifies when an autonomous target reaches the interaction boundary independent of alignment.
    fn impact_horizon_score(&self, rel: &[u8]) -> f32 {
        if self.pos_events == 0 || self.neg_events == 0 { return 0.0; }
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for (k, &b) in rel.iter().enumerate().take(usize::from(self.config.rel_dim)) {
            let raw = (0.5 * (self.pos_rel[k] + self.neg_rel[k]) - self.bg_rel[k]).max(0.0);
            if raw > 0.18 {
                let wk = raw * (1.0 - 0.85 * self.ctrl_weight(k));
                den += wk;
                if b != 0 { num += wk; }
            }
        }
        if den <= 1e-4 { 0.0 } else { (num / den).clamp(0.0, 1.0) }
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

    /// Additive controllable-subspace signed alignment critic `V_signed(rel) = clamp(Σ cw_k * w_k, -1, 1)`.
    /// Using an additive LMS dot product (rather than dividing by variable active-bit count) eliminates
    /// Simpson's paradox between `dx == 0` (2 active bits) and `dx == ±1` (3 active bits).
    fn predict_vs_lin(&self, rel: &[u8]) -> f32 {
        let r = usize::from(self.config.rel_dim);
        let mut s = 0.0f32;
        for (k, &b) in rel.iter().enumerate().take(r) {
            if b != 0 {
                let cw = self.ctrl_weight(k);
                if cw > 0.05 { s += cw * self.w_lin_vs[k]; }
            }
        }
        s.clamp(-1.0, 1.0)
    }

    fn predict_vs_probs(&self, probs: &[f32]) -> f32 {
        let r = usize::from(self.config.rel_dim);
        let mut s = 0.0f32;
        for (k, &p) in probs.iter().enumerate().take(r) {
            let cw = self.ctrl_weight(k);
            if cw > 0.05 { s += cw * p * self.w_lin_vs[k]; }
        }
        s.clamp(-1.0, 1.0)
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
            let pe = f32::from(rel[k]);
            let (eh, eb, ep) = (self.world_ew_hist[k], self.world_ew_base[k], self.world_ew_pers.get(k).copied().unwrap_or(0.25));
            p_best[k] = if ep <= eh && ep <= eb { pe } else if eh <= eb { ph } else { self.world_base_p[k] };
        }
        (p_best, p_hist, act)
    }

    #[inline]
    fn bit_diff_masks(old: &[u8], new: &[u8], r: usize) -> (u64, u64) {
        let (mut off, mut on) = (0u64, 0u64);
        for k in 0..r.min(64) {
            if old[k] == 1 && new[k] == 0 { off |= 1u64 << k; }
            else if old[k] == 0 && new[k] == 1 { on |= 1u64 << k; }
        }
        (off, on)
    }

    /// Bit-exact event-driven / dense NMDA 2-synapse exit encoding `(m_exit ∧ bwd_src)`.
    /// Each exiting bit `m` normalizes its own active `(m, b)` coincidences by `1 / count_m`
    /// so single-axis asynchronous exits (Pong) and multi-axis synchronous exits (`RG6b`)
    /// superpose additively without magnitude dilution.
    fn encode_exit(&self, off_mask: u64, bwd_masks: &[u64]) -> (Vec<(usize, f32)>, Vec<usize>) {
        let r = usize::from(self.config.rel_dim);
        let mut act: Vec<(usize, f32)> = Vec::with_capacity(16);
        let mut m_list: Vec<usize> = Vec::with_capacity(8);
        if self.config.use_event_driven {
            let mut mm = off_mask;
            while mm != 0 {
                let m = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                if m >= r { break; }
                let bm = bwd_masks.get(m).copied().unwrap_or(0);
                if bm == 0 { continue; }
                let (lo, hi) = (self.exit_m_off[m], self.exit_m_off[m + 1]);
                let start = act.len();
                for (h, &[_, b]) in self.exit_synapses[lo..hi].iter().enumerate() {
                    if (bm >> usize::from(b)) & 1 != 0 {
                        act.push((lo + h, 1.0));
                    }
                }
                let cnt = act.len() - start;
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    for item in &mut act[start..] { item.1 = inv; }
                    m_list.push(m);
                }
            }
        } else {
            let mut cnt_m = [0u32; 64];
            for &[m_u, b_u] in &self.exit_synapses {
                let (m, b) = (usize::from(m_u), usize::from(b_u));
                if ((off_mask >> m) & 1 != 0) && ((bwd_masks.get(m).copied().unwrap_or(0) >> b) & 1 != 0) {
                    cnt_m[m] += 1;
                }
            }
            for (h, &[m_u, b_u]) in self.exit_synapses.iter().enumerate() {
                let (m, b) = (usize::from(m_u), usize::from(b_u));
                if ((off_mask >> m) & 1 != 0) && ((bwd_masks.get(m).copied().unwrap_or(0) >> b) & 1 != 0) {
                    act.push((h, 1.0 / cnt_m[m] as f32));
                }
            }
            for (m, &c) in cnt_m.iter().enumerate().take(r) {
                if c > 0 { m_list.push(m); }
            }
        }
        (act, m_list)
    }

    /// Compact apical-context encoding over `[r_cur || valid_off_bits || bwd_union]` (bit-exact ED parity).
    /// Masks `off_mask` strictly to bits `m` that carry `bwd_masks[m] != 0` so training and read-only
    /// asynchronous rollout receive identical input distributions (zero train/rollout mismatch!).
    fn encode_exit_ctx(&self, r_cur: &[u8], off_mask: u64, bwd_masks: &[u64]) -> Vec<(usize, f32)> {
        let r = usize::from(self.config.rel_dim);
        if self.w_in_exit_ctx.len() != H_EXIT_CTX * 3 * r { return Vec::new(); }
        let mut valid_off = 0u64;
        let mut bwd_union = 0u64;
        let mut mm = off_mask;
        while mm != 0 {
            let m = mm.trailing_zeros() as usize;
            mm &= mm - 1;
            if m < r {
                let bm = bwd_masks.get(m).copied().unwrap_or(0);
                if bm != 0 {
                    valid_off |= 1u64 << m;
                    bwd_union |= bm;
                }
            }
        }
        if valid_off == 0 || bwd_union == 0 { return Vec::new(); }
        let mut x = vec![0u8; 3 * r];
        x[..r].copy_from_slice(&r_cur[..r]);
        for k in 0..r.min(64) {
            if (valid_off >> k) & 1 != 0 { x[r + k] = 1; }
            if (bwd_union >> k) & 1 != 0 { x[2 * r + k] = 1; }
        }
        sparse_topk_inner(&self.w_in_exit_ctx, None, &x, H_EXIT_CTX, 3 * r, K_EXIT_CTX, self.config.mode, true, self.config.use_event_driven)
    }

    /// Predict next relation probabilities `p_exit` combining zero-shot pair chains `(m_exit ∧ bwd_src)`
    /// with apical cross-axis context gating `(r_cur || off_bits || bwd_union)`.
    fn predict_exit(&self, r_cur: &[u8], off_mask: u64, bwd_masks: &[u64]) -> (Vec<f32>, Vec<(usize, f32)>, Vec<(usize, f32)>, Vec<usize>) {
        let r = usize::from(self.config.rel_dim);
        let h_exit = self.exit_synapses.len();
        let (act, m_list) = self.encode_exit(off_mask, bwd_masks);
        let act_ctx = if act.is_empty() { Vec::new() } else { self.encode_exit_ctx(r_cur, off_mask, bwd_masks) };
        let has_ctx = !act_ctx.is_empty() && self.w_out_exit_ctx.len() == r * H_EXIT_CTX;
        let mut p_exit = vec![0.0f32; r];
        for (k, dst) in p_exit.iter_mut().enumerate() {
            let base = f32::from(r_cur[k]);
            let de: f32 = if act.is_empty() {
                0.0
            } else {
                let hrow = k * h_exit;
                act.iter().map(|&(j, v)| self.w_exit_delta[hrow + j] * v).sum()
            };
            let dc: f32 = if has_ctx {
                let crow = k * H_EXIT_CTX;
                act_ctx.iter().map(|&(j, v)| self.w_out_exit_ctx[crow + j] * v).sum()
            } else {
                0.0
            };
            *dst = (base + de + dc).clamp(0.0, 1.0);
        }
        (p_exit, act, act_ctx, m_list)
    }

    /// Predict which bit(s) would turn ON if single bit `m` exited with entry bitmask `bm`
    /// (uses max-over-predecessor Tier-1 pair weights to avoid dilution when `bm` spans multiple axes).
    fn predict_exit_single_on_mask(&self, r_cur: &[u8], m: usize, bm: u64) -> u64 {
        let r = usize::from(self.config.rel_dim);
        if m >= r || bm == 0 { return 0; }
        let h_exit = self.exit_synapses.len();
        let (lo, hi) = (self.exit_m_off[m], self.exit_m_off[m + 1]);
        let mut on_m = 0u64;
        for k in 0..r.min(64) {
            if k == m || r_cur.get(k).copied().unwrap_or(0) != 0 { continue; }
            let hrow = k * h_exit;
            let mut mx = 0.0f32;
            for (h, &[_, b]) in self.exit_synapses[lo..hi].iter().enumerate() {
                if ((bm >> usize::from(b)) & 1 != 0) && self.w_exit_delta[hrow + lo + h] > mx {
                    mx = self.w_exit_delta[hrow + lo + h];
                }
            }
            if mx >= 0.25 { on_m |= 1u64 << k; }
        }
        on_m
    }

    fn update_exit(&mut self, pe_rel: &[u8], y: &[u8], off_mask: u64, bwd_masks: &[u64]) {
        let r = usize::from(self.config.rel_dim);
        let h_exit = self.exit_synapses.len();
        let (p_exit, act, act_ctx, m_list) = self.predict_exit(pe_rel, off_mask, bwd_masks);
        if act.is_empty() || m_list.is_empty() { return; }

        // Evaluate `H_exit(m, bwd, r_cur)` strictly on non-exiting channels that turned ON or were predicted
        // to flip, competing against persistence / marginal base-rate baseline `min(ep, eb)`.
        let (mut ee_sum, mut ea_sum, mut mse_sum, mut conf_sum, mut n_cmp, mut any_delta) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0u32, false);
        for (k, &yk_b) in y.iter().enumerate().take(r) {
            if k < 64 && ((off_mask >> k) & 1 != 0) { continue; }
            let pk = f32::from(pe_rel[k]);
            let d_mag = (p_exit[k] - pk).abs();
            if d_mag > 0.05 { any_delta = true; }
            if yk_b == pe_rel[k] && d_mag <= 0.25 {
                continue;
            }
            let yk = f32::from(yk_b);
            let ee = brier_scaled(p_exit[k], yk);
            let ep = brier_scaled(pk, yk);
            let eb = brier_scaled(self.world_base_p[k], yk);
            ee_sum += ee;
            ea_sum += ep.min(eb);
            mse_sum += (p_exit[k] - yk).powi(2);
            conf_sum += d_mag.min(1.0) * (2.0 * p_exit[k] - 1.0).abs();
            n_cmp += 1;
        }
        if n_cmp > 0 && any_delta {
            let inv = 1.0 / n_cmp as f32;
            let (ee, ea, mse, conf) = (ee_sum * inv, ea_sum * inv, mse_sum * inv, conf_sum * inv);
            let wrong_exit = ee > ea + 0.05;
            for &m in &m_list {
                self.world_gates[m].observe(self.tick, ee, ea, conf, wrong_exit, Some(f64::from(mse)));
            }
        }
        let has_ctx = !act_ctx.is_empty() && self.w_out_exit_ctx.len() == r * H_EXIT_CTX;
        let norm_e = act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
        let norm_c = if has_ctx { act_ctx.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6) } else { 1.0 };
        let lr_e = if has_ctx { 0.44 } else { LR_EXIT };
        let lr_c = 0.44f32;
        for (k, &yk_b) in y.iter().enumerate().take(r) {
            let err = f32::from(yk_b) - p_exit[k];
            let sw_e = (lr_e / norm_e) * err;
            let hrow = k * h_exit;
            for &(j, v) in &act {
                self.w_exit_delta[hrow + j] = (self.w_exit_delta[hrow + j] * 0.998 + sw_e * v).clamp(-2.0, 2.0);
            }
            if has_ctx {
                let sw_c = (lr_c / norm_c) * err;
                let crow = k * H_EXIT_CTX;
                for &(j, v) in &act_ctx {
                    self.w_out_exit_ctx[crow + j] = (self.w_out_exit_ctx[crow + j] * 0.998 + sw_c * v).clamp(-2.0, 2.0);
                }
            }
        }
    }

    /// Advance per-entity asynchronous subchannel momentum & dwell intervals:
    /// - On passive transitions: record `bwd_mask`, measure/inherit `chain_dwell`, advance `passive_clk`;
    /// - On own-body moves (efference copy): preserve unchanged channels intact and transport active
    ///   momentum along learned `H_exit` topology without polluting `H_exit` weights.
    fn advance_entity_async(
        &self,
        old: &TrackedPrev,
        cur_rel: &[u8],
        passive_step: bool,
        jumped: bool,
    ) -> (u32, Vec<u64>, Vec<u64>, Vec<u32>, Vec<f32>) {
        let r = usize::from(self.config.rel_dim);
        if jumped {
            return (old.passive_clk, vec![0; r], vec![0; r], vec![old.passive_clk; r], vec![0.0; r]);
        }
        let mut pclk = old.passive_clk;
        let mut bwd = if old.bwd_mask.len() == r { old.bwd_mask.clone() } else { vec![0; r] };
        let mut fwd = if old.fwd_hint.len() == r { old.fwd_hint.clone() } else { vec![0; r] };
        let mut onset = if old.onset_pclk.len() == r { old.onset_pclk.clone() } else { vec![pclk; r] };
        let mut dwell = if old.chain_dwell.len() == r { old.chain_dwell.clone() } else { vec![0.0; r] };

        let (off_m, on_m) = Self::bit_diff_masks(&old.rel, cur_rel, r);
        if off_m == 0 && on_m == 0 {
            return (pclk, bwd, fwd, onset, dwell);
        }
        if passive_step {
            pclk = pclk.saturating_add(1);
            // Compute average measured/inherited dwell across exiting bits in this passive event.
            let (mut d_sum, mut d_cnt) = (0.0f32, 0u32);
            let mut mm = off_m;
            while mm != 0 {
                let m = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                if m < r {
                    if old.bwd_mask.get(m).copied().unwrap_or(0) != 0 || old.fwd_hint.get(m).copied().unwrap_or(0) != 0 {
                        let dt = pclk.saturating_sub(old.onset_pclk.get(m).copied().unwrap_or(pclk)).clamp(1, 16) as f32;
                        let prev_d = old.chain_dwell.get(m).copied().unwrap_or(0.0);
                        let est = if prev_d >= 1.0 { 0.55 * prev_d + 0.45 * dt } else { dt };
                        d_sum += est;
                        d_cnt += 1;
                    }
                    bwd[m] = 0;
                    fwd[m] = 0;
                }
            }
            let inh_d = if d_cnt > 0 { (d_sum / d_cnt as f32).clamp(1.0, 16.0) } else { 0.0 };
            let mut nn = on_m;
            while nn != 0 {
                let k = nn.trailing_zeros() as usize;
                nn &= nn - 1;
                if k < r {
                    bwd[k] = off_m;
                    fwd[k] = 0;
                    onset[k] = pclk;
                    if inh_d >= 1.0 { dwell[k] = inh_d; }
                }
            }
        } else {
            // Own-body action (efference copy): unchanged bits keep their momentum & dwell intact;
            // shifted bits transport passive momentum along `H_exit` topology!
            let mut mm = off_m;
            while mm != 0 {
                let m = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                if m >= r { break; }
                let old_bm = old.bwd_mask.get(m).copied().unwrap_or(0);
                let old_fh = old.fwd_hint.get(m).copied().unwrap_or(0);
                let old_on = old.onset_pclk.get(m).copied().unwrap_or(pclk);
                let old_dw = old.chain_dwell.get(m).copied().unwrap_or(0.0);
                bwd[m] = 0;
                fwd[m] = 0;
                if old_bm == 0 && old_fh == 0 { continue; }
                let pred_fwd = if old_fh != 0 { old_fh } else { self.predict_exit_single_on_mask(&old.rel, m, old_bm) };
                let fwd_hit = on_m & pred_fwd;
                let bwd_hit = on_m & old_bm;
                if fwd_hit != 0 {
                    let mut hh = fwd_hit;
                    while hh != 0 {
                        let k = hh.trailing_zeros() as usize;
                        hh &= hh - 1;
                        if k < r { bwd[k] |= 1u64 << m; fwd[k] = 0; onset[k] = old_on; if old_dw >= 1.0 { dwell[k] = old_dw; } }
                    }
                } else if bwd_hit != 0 {
                    let mut hh = bwd_hit;
                    while hh != 0 {
                        let k = hh.trailing_zeros() as usize;
                        hh &= hh - 1;
                        if k < r { fwd[k] |= 1u64 << m; bwd[k] = 0; onset[k] = old_on; if old_dw >= 1.0 { dwell[k] = old_dw; } }
                    }
                } else if old_fh != 0 {
                    // Consecutive chase step: check if any `k in on_m` is the learned predecessor of `m -> old_fh`.
                    let mut hh = on_m;
                    while hh != 0 {
                        let k = hh.trailing_zeros() as usize;
                        hh &= hh - 1;
                        if k < r && (self.predict_exit_single_on_mask(&old.rel, m, 1u64 << k) & old_fh) != 0 {
                            fwd[k] |= 1u64 << m;
                            bwd[k] = 0;
                            onset[k] = old_on;
                            if old_dw >= 1.0 { dwell[k] = old_dw; }
                        }
                    }
                }
            }
        }
        (pclk, bwd, fwd, onset, dwell)
    }

    /// Strictly read-only asynchronous event-queue passive trajectory rollout `r_t -> r_{t+H}^{world}`
    /// using learned `H_exit` (subsumes synchronous diagonal motion `τ_x == τ_y == 1` AND asynchronous
    /// single-axis continuous-pixel trajectories such as physical Pong!).
    pub fn query_world_rollout(&self, entity_id: u32, rel: &[u8], steps: usize) -> Result<Option<(Vec<u8>, f32)>, CoreError> {
        let r = usize::from(self.config.rel_dim);
        val_bin_obs(rel, r)?;
        if !self.config.use_world_rollout || steps == 0 || self.world_max_auth() < 0.45 {
            return Ok(None);
        }
        let Some(prev) = self.prev_entities.iter().find(|p| p.id == entity_id) else {
            return Ok(None);
        };
        let mut r_cur = rel.to_vec();
        let mut bwd = if prev.bwd_mask.len() == r { prev.bwd_mask.clone() } else { vec![0; r] };
        let mut fwd = if prev.fwd_hint.len() == r { prev.fwd_hint.clone() } else { vec![0; r] };
        let mut onset: Vec<f32> = if prev.onset_pclk.len() == r {
            prev.onset_pclk.iter().map(|&t| t as f32).collect()
        } else {
            vec![prev.passive_clk as f32; r]
        };
        let mut dwell = if prev.chain_dwell.len() == r { prev.chain_dwell.clone() } else { vec![0.0; r] };
        let mut t_sim = prev.passive_clk as f32;
        let default_dwell = {
            let (mut s, mut c) = (0.0f32, 0u32);
            for &d in &dwell { if d >= 1.0 { s += d; c += 1; } }
            if c > 0 { (s / c as f32).clamp(1.0, 12.0) } else { 1.5 }
        };

        let mut min_conf = 1.0f32;
        let mut rolled = 0usize;
        let mut hit_horizon = self.has_signed_mode() && self.impact_horizon_score(&r_cur) >= 0.45;
        for _ in 0..steps.min(8) {
            let mut t_min = f32::INFINITY;
            let mut t_fire = vec![f32::INFINITY; r];
            for m in 0..r.min(64) {
                if r_cur[m] == 0 { continue; }
                if bwd[m] == 0 && fwd[m] == 0 { continue; }
                if self.world_gates[m].authority() < 0.30 { continue; }
                let dm = if dwell[m] >= 1.0 { dwell[m] } else { default_dwell };
                let tf = (onset[m] + dm).max(t_sim + 1.0);
                t_fire[m] = tf;
                if tf < t_min { t_min = tf; }
            }
            if !t_min.is_finite() { break; }

            let mut fire_bwd_mask = 0u64;
            let mut fire_fwd_list: Vec<usize> = Vec::new();
            let (mut d_sum, mut d_cnt) = (0.0f32, 0u32);
            for m in 0..r.min(64) {
                if t_fire[m] <= t_min + 0.55 {
                    let dm = if dwell[m] >= 1.0 { dwell[m] } else { default_dwell };
                    d_sum += dm;
                    d_cnt += 1;
                    if bwd[m] != 0 { fire_bwd_mask |= 1u64 << m; }
                    else if fwd[m] != 0 { fire_fwd_list.push(m); }
                }
            }
            if fire_bwd_mask == 0 && fire_fwd_list.is_empty() { break; }

            let mut p_next: Vec<f32> = if fire_bwd_mask != 0 {
                self.predict_exit(&r_cur, fire_bwd_mask, &bwd).0
            } else {
                r_cur.iter().map(|&b| f32::from(b)).collect()
            };
            for &m in &fire_fwd_list {
                p_next[m] = 0.0;
                let mut fh = fwd[m];
                while fh != 0 {
                    let k = fh.trailing_zeros() as usize;
                    fh &= fh - 1;
                    if k < r { p_next[k] = 1.0; }
                }
            }

            let r_next: Vec<u8> = p_next.iter().map(|&p| u8::from(p >= 0.5)).collect();
            let active_next = r_next.iter().filter(|&&b| b != 0).count();
            let hamming = r_next.iter().zip(&r_cur).filter(|&(&a, &b)| a != b).count();
            if r_next == r_cur || active_next < 2 || hamming > 10 { break; }

            let (mut ch_conf, mut ch_n) = (0.0f32, 0u32);
            for k in 0..r {
                if r_next[k] != r_cur[k] {
                    ch_conf += (2.0 * p_next[k] - 1.0).abs();
                    ch_n += 1;
                }
            }
            let step_conf = if ch_n == 0 { 0.0 } else { ch_conf / ch_n as f32 };
            if step_conf < 0.35 { break; }
            min_conf = min_conf.min(step_conf);

            let (off_sim, on_sim) = Self::bit_diff_masks(&r_cur, &r_next, r);
            let avg_d = if d_cnt > 0 { (d_sum / d_cnt as f32).clamp(1.0, 16.0) } else { default_dwell };
            let mut mm = off_sim;
            while mm != 0 {
                let m = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                if m < r { bwd[m] = 0; fwd[m] = 0; }
            }
            let mut nn = on_sim;
            while nn != 0 {
                let k = nn.trailing_zeros() as usize;
                nn &= nn - 1;
                if k < r {
                    bwd[k] = off_sim;
                    fwd[k] = 0;
                    onset[k] = t_min;
                    dwell[k] = avg_d;
                }
            }
            t_sim = t_min;
            r_cur = r_next;
            rolled += 1;
            if hit_horizon || self.event_score(&r_cur) >= 0.55 {
                break;
            }
            if self.has_signed_mode() && self.impact_horizon_score(&r_cur) >= 0.45 {
                hit_horizon = true;
            }
        }
        if rolled == 0 || r_cur == rel { Ok(None) } else { Ok(Some((r_cur, min_conf))) }
    }

    fn update_world(&mut self, pe_rel: &[u8], y: &[u8], p_hist: &[f32], act: &[(usize, f32)]) {
        let r = usize::from(self.config.rel_dim);
        if self.world_ew_pers.len() != r { self.world_ew_pers = vec![0.15; r]; }
        let norm = act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6);
        for (k, &yk_b) in y.iter().enumerate().take(r) {
            let yk = f32::from(yk_b);
            let pk = f32::from(pe_rel.get(k).copied().unwrap_or(0));
            self.world_ew_hist[k] = (1.0 - ERR_ALPHA) * self.world_ew_hist[k] + ERR_ALPHA * (p_hist[k] - yk).powi(2);
            self.world_ew_base[k] = (1.0 - ERR_ALPHA) * self.world_ew_base[k] + ERR_ALPHA * (self.world_base_p[k] - yk).powi(2);
            self.world_ew_pers[k] = (1.0 - ERR_ALPHA) * self.world_ew_pers[k] + ERR_ALPHA * (pk - yk).powi(2);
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

    /// Strictly read-only solidity belief `(score in [-1, 1], confidence in [0, 1])` for `content`.
    pub fn query_content_solid(&self, content: &[u8]) -> Result<(f32, f32), CoreError> {
        val_bin_obs(content, usize::from(self.config.content_dim))?;
        Ok(self.solid_mem.as_ref().map_or((0.0, 0.0), |sm| sm.query_signed(content)))
    }

    fn entity_solid_prob(&self, content: &[u8]) -> f32 {
        let (sv, sc) = self.solid_mem.as_ref().map_or((0.0, 0.0), |sm| sm.query_signed(content));
        if sc >= 0.15 && sv > 0.25 { (sv * sc).clamp(0.0, 1.0) } else { 0.0 }
    }

    /// Strictly read-only predicted next relation probabilities `r_{t+1}` under candidate `action`.
    pub fn query_transition(&self, rel: &[u8], action: u16) -> Result<Vec<f32>, CoreError> {
        val_bin_obs(rel, usize::from(self.config.rel_dim))?;
        val_act_id(action, self.config.num_actions)?;
        let r = usize::from(self.config.rel_dim);
        let slot = &self.slots[self.active_slot];
        let act = slot.encode_sep(rel, usize::from(action), r, self.config.mode, self.config.use_event_driven);
        Ok(slot.predict_rel_from(&act, rel, usize::from(action), r))
    }

    /// Deterministic hash over non-chaotic entity relations for working-memory 2-step oscillation detection.
    fn entities_state_hash(&self, entities: &[EntityObs]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut any = false;
        for e in entities {
            if self.is_entity_chaotic(e.id) { continue; }
            any = true;
            h ^= u64::from(e.id);
            h = h.wrapping_mul(0x0100_0000_01b3);
            for &b in &e.rel {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        if any { h } else { 0 }
    }

    /// Strictly read-only deterministic zero-jitter per-action epistemic information gain on
    /// non-chaotic entities (strict priority for under-sampled actions + predictive uncertainty +
    /// tiny non-periodic tie-break `< 0.04` so `H_world` never memorizes a fixed cycle).
    fn compute_info_gain(&self, entities: &[EntityObs]) -> Vec<f32> {
        let (r, na) = (usize::from(self.config.rel_dim), usize::from(self.config.num_actions));
        let mut ig = vec![0.0f32; na];
        let Some(e0) = entities.iter().find(|e| !self.is_entity_chaotic(e.id)) else {
            return ig;
        };
        let slot = &self.slots[self.active_slot];
        for (a, dst) in ig.iter_mut().enumerate() {
            let v_cnt = slot.act_visits.get(a).copied().unwrap_or(0);
            let visit_term = match v_cnt {
                0 => 1.15,
                1 => 0.45,
                _ => 0.0,
            };
            let unc = if v_cnt < 4 {
                let act_cur = slot.encode_sep(&e0.rel, a, r, self.config.mode, self.config.use_event_driven);
                let p_cur = slot.predict_rel_from(&act_cur, &e0.rel, a, r);
                let mean_conf = p_cur.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32;
                let learned_flips = p_cur.iter().zip(&e0.rel).filter(|&(&p, &b)| (p - f32::from(b)).abs() > 0.15).count();
                if learned_flips == 0 { 0.45 } else { 1.0 - mean_conf }
            } else {
                0.0
            };
            let mut h = self.tick.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ ((a as u64).wrapping_add(1)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ self.config.seed;
            let tie_break = 0.15 * sm_unit(&mut h);
            let inh = 0.60 * self.wm_inhibit.get(a).copied().unwrap_or(0.0);
            *dst = (visit_term + 0.50 * unc + tie_break - inh).max(0.0);
        }
        ig
    }

    /// Strictly read-only prospective action selection over anonymous `entities` (zero state mutation).
    /// Unifies utility, continuous epistemic information gain (`epistemic_drive`), working-memory
    /// path commitment (`wm_plan`), and motor inhibition of return (`wm_inhibit`) in one arbitration score.
    pub fn query_plan(&self, entities: &[EntityObs]) -> Result<Option<RelPlan>, CoreError> {
        Ok(self.query_plan_with_suffix(entities, true)?.map(|(p, _)| p))
    }

    fn query_plan_with_suffix(&self, entities: &[EntityObs], apply_wm: bool) -> Result<Option<(RelPlan, Vec<u16>)>, CoreError> {
        let (c, r, na) = (
            usize::from(self.config.content_dim),
            usize::from(self.config.rel_dim),
            usize::from(self.config.num_actions),
        );
        for e in entities {
            val_bin_obs(&e.content, c)?;
            val_bin_obs(&e.rel, r)?;
        }
        if entities.is_empty() {
            return Ok(None);
        }
        let slot = &self.slots[self.active_slot];
        let has_ev = self.vanish_events >= 1;
        let has_sg = self.signed_mode_ready();
        // In vanishing/foraging mode (`!has_sg`), require true entity-relation authority (`rel_only_auth`)
        // so fast 4-bit proprioception never masks unlearned `H_act`/`A_event` right after a slot switch;
        // in relational signed mode (Pong), proprioceptive body authority unlocks alignment immediately.
        let rel_auth = if has_sg || self.has_signed_mode() { slot.max_auth() } else { slot.rel_only_auth() };
        let can_util = rel_auth >= 0.25 && (has_ev || has_sg);
        // Opportunistic zero-jitter curiosity: active when `!can_util` (fresh/unmapped slot),
        // or strictly when `can_util` has NO clear positive winner and an action remains under-visited.
        let min_v_slot = slot.min_act_visits();
        let beta_cold = if !self.config.use_active_verify {
            0.0
        } else if !can_util {
            0.90 * self.epistemic_drive
        } else if min_v_slot < 2 && self.epistemic_drive >= 0.15 {
            0.35 * self.epistemic_drive
        } else {
            0.0
        };
        if !can_util && beta_cold < 0.08 {
            // Cold-start LC-NE motor persistence when no reward has been discovered yet.
            if apply_wm && self.config.use_multistep_block && !has_sg && self.vanish_events == 0
                && self.wm_explore_ttl > 0 && let Some(ae) = self.wm_explore_act
                && usize::from(ae) < na && self.wm_inhibit.get(usize::from(ae)).copied().unwrap_or(0.0) < 0.30
            {
                let mut sc = vec![0.0f32; na];
                sc[usize::from(ae)] = 0.20;
                return Ok(Some((RelPlan { best_action: ae, scores: sc, authority: rel_auth }, Vec::new())));
            }
            return Ok(None);
        }

        // Precompute read-only content valences, solidity, staleness, current state proximities, and optional passive rollouts.
        let vals: Vec<(f32, f32, f32)> = entities.iter().map(|e| self.query_content_val_stale(&e.content).unwrap_or((0.0, 0.0, 0.0))).collect();
        let solids: Vec<f32> = if self.config.use_multistep_block {
            entities.iter().map(|e| self.entity_solid_prob(&e.content)).collect()
        } else {
            vec![0.0; entities.len()]
        };
        let v_nows: Vec<f32> = entities.iter().map(|e| self.predict_v(&e.rel)).collect();
        let vs_nows: Vec<f32> = entities.iter().map(|e| self.predict_vs(&e.rel)).collect();
        let w_auth = self.world_max_auth();
        let rollouts: Vec<Option<(Vec<u8>, f32, f32, f32)>> = if self.config.use_world_rollout && has_sg && w_auth >= 0.45 {
            entities.iter().map(|e| {
                self.query_world_rollout(e.id, &e.rel, 8).ok().flatten().map(|(rf, rc)| {
                    let vf = self.predict_v(&rf);
                    let vsf = self.predict_vs(&rf);
                    (rf, rc, vf, vsf)
                })
            }).collect()
        } else {
            vec![None; entities.len()]
        };
        let any_known_pos = vals.iter().any(|&(v, cf, _)| v >= 0.15 && cf >= 0.15);
        // Under-explored value frontier escape: if the proximity critic has NEVER found a positive
        // entity yet and has been starving for >= 60 ticks, abstain so exploratory steps discover
        // positive utility rather than locking onto a sparse negative-only critic.
        if !has_sg && !any_known_pos && self.vanish_pos_events == 0 && self.ticks_since_pos >= 60 && beta_cold < 0.08 {
            return Ok(None);
        }
        let no_pos_ever = self.pos_events == 0 && self.vanish_pos_events == 0;
        let any_other_non_neg = (0..entities.len()).any(|j| vals[j].0 > -0.15 && solids[j] < 0.25 && !self.is_entity_chaotic(entities[j].id));
        let starving = !any_known_pos && self.ticks_since_pos >= 10;
        let max_neg_stale = vals.iter().filter(|&&(v, _, _)| v <= -0.15).map(|&(_, _, st)| st).fold(0.0f32, f32::max);
        let eff_vals: Vec<f32> = (0..entities.len()).map(|ei| {
            let (v, cf, stale) = vals[ei];
            if v >= 0.10 {
                v
            } else if v <= -0.15 {
                if no_pos_ever && !any_other_non_neg {
                    // Never seen a positive outcome yet and no other non-negative entity exists:
                    // remain neutral rather than fleeing forever from the sole entity in the world.
                    0.0
                } else if starving && !has_sg && max_neg_stale >= 0.75 && stale >= max_neg_stale - 0.15 {
                    0.38
                } else {
                    v
                }
            } else if !any_known_pos && solids[ei] < 0.25 && !self.is_entity_chaotic(entities[ei].id) {
                0.40 * (1.0 - cf)
            } else {
                0.0
            }
        }).collect();
        let ig_scores = if beta_cold >= 0.05 { self.compute_info_gain(entities) } else { vec![0.0; na] };
        let w_u = if can_util {
            (rel_auth / 0.35).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut util_only = vec![0.0f32; na];
        let mut scores = vec![0.0f32; na];
        let mut sum_neg_per_a = vec![0.0f32; na];
        let mut p_blk1 = vec![0.0f32; na];
        let mut pred_r_cache: Vec<Vec<Vec<u8>>> = if can_util && self.config.use_multistep_block && has_ev && !has_sg {
            vec![vec![Vec::new(); entities.len()]; na]
        } else {
            Vec::new()
        };
        let mut r1_buf = vec![0u8; r];
        for (a, sc_dst) in util_only.iter_mut().enumerate() {
            let mut best_pos = f32::NEG_INFINITY;
            let mut sum_neg = 0.0f32;
            let mut best_sign = f32::NEG_INFINITY;
            let mut max_blk = 0.0f32;
            let v_cnt = slot.act_visits.get(a).copied().unwrap_or(0);
            for (ei, e) in entities.iter().enumerate() {
                if self.is_entity_chaotic(e.id) { continue; }
                let act_sep = slot.encode_sep(&e.rel, a, r, self.config.mode, self.config.use_event_driven);
                let act_val = slot.encode_val(&e.rel, a, r, self.config.mode, self.config.use_event_driven);
                if self.config.use_multistep_block && solids[ei] >= 0.25 {
                    let prox_g = (self.event_score(&e.rel) / 0.30).clamp(0.0, 1.0);
                    let pb = solids[ei] * prox_g * slot.predict_block_from(&act_sep, a);
                    if pb >= 0.35 && pb > max_blk { max_blk = pb; }
                }
                let pred_r = slot.predict_rel_from(&act_sep, &e.rel, a, r);
                for k in 0..r { r1_buf[k] = u8::from(pred_r[k] >= 0.5); }
                if r1_buf == e.rel && !slot.is_passive_action(a) {
                    let pl = slot.predict_rel_lin(&e.rel, a, r);
                    for k in 0..r { r1_buf[k] = u8::from(pl[k] >= 0.5); }
                }
                if !pred_r_cache.is_empty() {
                    pred_r_cache[a][ei] = r1_buf.clone();
                }
                if has_ev {
                    let adv_direct = slot.predict_adv_from(&act_val, &e.rel, a, r);
                    let mod_conf = pred_r.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32;
                    let v_next = self.predict_v(&r1_buf);
                    let adv_model = ((v_next - v_nows[ei]) * 5.0).clamp(-1.0, 1.0);
                    let w_mod_base = if slot.updates < 200 { 0.45 } else { 0.30 };
                    let w_mod = if v_nows[ei] >= 0.78 && adv_direct > 0.25 { 0.0 } else { w_mod_base * rel_auth * mod_conf };
                    let prog = ((1.0 - w_mod) * adv_direct + w_mod * adv_model).clamp(-1.0, 1.0);
                    let eff_v = eff_vals[ei];
                    if eff_v > 0.0 && can_util {
                        let prox_w = 0.35 + 0.65 * v_nows[ei];
                        let sc = eff_v * prox_w * prog;
                        if sc > best_pos { best_pos = sc; }
                    } else if eff_v < 0.0 && !has_sg && (can_util || v_cnt >= 2) {
                        let vn = v_nows[ei];
                        let risk = (vn * vn * vn) * (prog + 0.35).max(0.0);
                        sum_neg += 1.8 * eff_v * risk;
                    }
                }
                if has_sg && can_util {
                    let is_pass = slot.is_passive_action(a);
                    let sg_direct = if is_pass { 0.0 } else { slot.predict_sign_from(&act_val, &e.rel, &[], a, r) };
                    let pred_changed = pred_r.iter().zip(&e.rel).any(|(&p, &b)| (p - f32::from(b)).abs() > 0.12);
                    let mod_conf = if pred_changed {
                        pred_r.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32
                    } else {
                        0.0
                    };
                    let vs_next = self.predict_vs_probs(&pred_r);
                    let sg_model = if is_pass { 0.0 } else { ((vs_next - vs_nows[ei]) * 8.0).clamp(-1.0, 1.0) };
                    let w_mod = 0.50 * rel_auth * mod_conf;
                    let mut sg = ((1.0 - w_mod) * sg_direct + w_mod * sg_model).clamp(-1.0, 1.0);
                    if let Some((rf, rc, _, vsf)) = &rollouts[ei] {
                        let sg_f = if is_pass {
                            0.0
                        } else {
                            let act_sf = slot.encode_sep(rf, a, r, self.config.mode, self.config.use_event_driven);
                            let act_vf = slot.encode_val(rf, a, r, self.config.mode, self.config.use_event_driven);
                            let pr_f = slot.predict_rel_from(&act_sf, rf, a, r);
                            let pf_chg = pr_f.iter().zip(rf).any(|(&p, &b)| (p - f32::from(b)).abs() > 0.12);
                            let mc_f = if pf_chg {
                                pr_f.iter().map(|&p| (2.0 * p - 1.0).abs()).sum::<f32>() / r.max(1) as f32
                            } else {
                                0.0
                            };
                            let sg_df = slot.predict_sign_from(&act_vf, rf, &[], a, r);
                            let sg_mf = ((self.predict_vs_probs(&pr_f) - vsf) * 8.0).clamp(-1.0, 1.0);
                            let wm_f = 0.50 * rel_auth * mc_f;
                            ((1.0 - wm_f) * sg_df + wm_f * sg_mf).clamp(-1.0, 1.0)
                        };
                        let ih_now = self.impact_horizon_score(&e.rel);
                        let ih_fut = self.impact_horizon_score(rf);
                        let appro_mul = if ih_fut >= 0.35 || ih_fut >= ih_now - 0.05 { 1.0 } else { 0.25 };
                        let alpha = (1.10 * w_auth * rc * appro_mul).clamp(0.0, 0.92);
                        sg = ((1.0 - alpha) * sg + alpha * sg_f).clamp(-1.0, 1.0);
                    }
                    if sg > best_sign { best_sign = sg; }
                }
            }
            p_blk1[a] = max_blk;
            sum_neg_per_a[a] = sum_neg;
            let pos_term = if best_pos.is_finite() { best_pos } else { 0.0 };
            let sg_term = if has_sg && best_sign.is_finite() { best_sign } else { 0.0 };
            let ior_pen = if apply_wm { 0.75 * self.wm_inhibit.get(a).copied().unwrap_or(0.0) } else { 0.0 };
            *sc_dst = w_u * (pos_term + sg_term) + sum_neg - self.act_effort[a] - ior_pen;
        }
        // Opportunistic arbitration: yield completely (`beta = 0`) whenever utility already offers a
        // clear positive action; otherwise allow zero-jitter info-gain to map under-visited actions.
        let (u_max, u_min) = util_only.iter().fold((f32::NEG_INFINITY, f32::INFINITY), |(mx, mn), &s| (mx.max(s), mn.min(s)));
        let beta = if !can_util {
            beta_cold
        } else if u_max >= 0.10 && (u_max - u_min) >= 0.08 {
            0.0
        } else {
            beta_cold
        };
        for a in 0..na {
            scores[a] = util_only[a] + beta * ig_scores[a];
        }

        // Strictly read-only Depth-2/3 multi-entity relational imagination through `H_act` with
        // full multi-entity round-trip backtrack filtering and imagined continuation capture.
        let mut best_suffix: Vec<Vec<u16>> = vec![Vec::new(); na];
        let mut used_d2 = false;
        if !pred_r_cache.is_empty() {
            let need_d2 = p_blk1.iter().any(|&b| b >= 0.35);
            if need_d2 {
                used_d2 = true;
                let mut subset: Vec<usize> = Vec::with_capacity(4);
                if let Some((best_ti, _)) = (0..entities.len())
                    .filter(|&ei| eff_vals[ei] > 0.0)
                    .map(|ei| (ei, eff_vals[ei] * (0.35 + 0.65 * v_nows[ei])))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    subset.push(best_ti);
                }
                let mut obs_ids: Vec<(usize, f32)> = (0..entities.len())
                    .filter(|&ei| !subset.contains(&ei) && (solids[ei] >= 0.25 || eff_vals[ei] < -0.15))
                    .map(|ei| (ei, v_nows[ei]))
                    .collect();
                obs_ids.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (ei, _) in obs_ids.into_iter().take(3) { subset.push(ei); }

                if !subset.is_empty() {
                    let imm1 = scores.clone();
                    let best_ti = subset.first().copied().filter(|&ei| eff_vals[ei] > 0.0);
                    let mut r2_buf = vec![0u8; r];
                    let mut r2_cont: Vec<Vec<u8>> = vec![Vec::new(); entities.len()];
                    let mut r3_buf = vec![0u8; r];
                    for a1 in 0..na {
                        if p_blk1[a1] >= 0.45 {
                            scores[a1] = -1.25 * p_blk1[a1] - self.act_effort[a1];
                            continue;
                        }
                        let mut best_d2 = f32::NEG_INFINITY;
                        let mut win_suf: Vec<u16> = Vec::new();
                        let mut cont_ok = false;
                        for a2 in 0..na {
                            let mut pos2 = f32::NEG_INFINITY;
                            let mut neg2 = 0.0f32;
                            let mut blk2 = 0.0f32;
                            let mut all_same = true;
                            let mut ti_same = false;
                            let mut obs_same = false;
                            for &ei in &subset {
                                let r1 = &pred_r_cache[a1][ei];
                                if solids[ei] >= 0.25 {
                                    let prox_g2 = (self.event_score(r1) / 0.30).clamp(0.0, 1.0);
                                    if prox_g2 > 0.0 {
                                        let act_s2 = slot.encode_sep(r1, a2, r, self.config.mode, self.config.use_event_driven);
                                        let pb = solids[ei] * prox_g2 * slot.predict_block_from(&act_s2, a2);
                                        if pb >= 0.35 && pb > blk2 { blk2 = pb; }
                                    }
                                }
                                let act_s2 = slot.encode_sep(r1, a2, r, self.config.mode, self.config.use_event_driven);
                                let pr2 = slot.predict_rel_from(&act_s2, r1, a2, r);
                                for k in 0..r { r2_buf[k] = u8::from(pr2[k] >= 0.5); }
                                if r2_buf.as_slice() == r1.as_slice() && !slot.is_passive_action(a2) {
                                    let pl2 = slot.predict_rel_lin(r1, a2, r);
                                    for k in 0..r { r2_buf[k] = u8::from(pl2[k] >= 0.5); }
                                }
                                if a2 == a1 { r2_cont[ei] = r2_buf.clone(); }
                                let eq0 = r2_buf == entities[ei].rel;
                                if !eq0 { all_same = false; }
                                if best_ti == Some(ei) && eq0 { ti_same = true; }
                                if solids[ei] >= 0.25 && eq0 { obs_same = true; }
                                let eff_v = eff_vals[ei];
                                if eff_v != 0.0 {
                                    let v1 = self.predict_v(r1);
                                    let act_v2 = slot.encode_val(r1, a2, r, self.config.mode, self.config.use_event_driven);
                                    let prog2 = slot.predict_adv_from(&act_v2, r1, a2, r);
                                    if eff_v > 0.0 {
                                        let sc2 = eff_v * (0.35 + 0.65 * v1) * prog2;
                                        if sc2 > pos2 { pos2 = sc2; }
                                    } else {
                                        let risk2 = (v1 * v1 * v1) * (prog2 + 0.35).max(0.0);
                                        neg2 += 1.8 * eff_v * risk2;
                                    }
                                }
                            }
                            let is_backtrack = all_same || (ti_same && obs_same);
                            if a2 == a1 && blk2 < 0.45 && !is_backtrack { cont_ok = true; }
                            if is_backtrack { continue; }
                            let p2 = if pos2.is_finite() { pos2 } else { 0.0 };
                            // Detour-unlock bonus strictly for non-retreating orthogonal sidesteps (`imm1[a1] >= -0.15`).
                            let unlock2 = if imm1[a1] >= -0.15 && blk2 < 0.35 && p_blk1[a2] >= 0.35 && imm1[a2] > 0.0 && p2 > 0.0 {
                                0.35 + 0.50 * imm1[a2]
                            } else {
                                0.0
                            };
                            let s2 = if blk2 >= 0.45 { -1.10 * blk2 } else { p2 + unlock2 + neg2 - 1.10 * blk2 };
                            if s2 > best_d2 {
                                best_d2 = s2;
                                win_suf = if unlock2 > 0.0 { vec![a2 as u16] } else { Vec::new() };
                            }
                        }
                        if cont_ok && imm1[a1] >= -0.15 {
                            for a3 in 0..na {
                                let mut pos3 = f32::NEG_INFINITY;
                                let mut neg3 = 0.0f32;
                                let mut blk3 = 0.0f32;
                                let mut bt3 = false;
                                for &ei in &subset {
                                    let r2 = &r2_cont[ei];
                                    if r2.is_empty() { continue; }
                                    if solids[ei] >= 0.25 {
                                        let prox_g3 = (self.event_score(r2) / 0.30).clamp(0.0, 1.0);
                                        if prox_g3 > 0.0 {
                                            let act_s3 = slot.encode_sep(r2, a3, r, self.config.mode, self.config.use_event_driven);
                                            let pb = solids[ei] * prox_g3 * slot.predict_block_from(&act_s3, a3);
                                            if pb >= 0.35 && pb > blk3 { blk3 = pb; }
                                        }
                                    }
                                    let eff_v = eff_vals[ei];
                                    if eff_v != 0.0 {
                                        if best_ti == Some(ei) {
                                            let act_s3 = slot.encode_sep(r2, a3, r, self.config.mode, self.config.use_event_driven);
                                            let pr3 = slot.predict_rel_from(&act_s3, r2, a3, r);
                                            for k in 0..r { r3_buf[k] = u8::from(pr3[k] >= 0.5); }
                                            if r3_buf.as_slice() == r2.as_slice() && !slot.is_passive_action(a3) {
                                                let pl3 = slot.predict_rel_lin(r2, a3, r);
                                                for k in 0..r { r3_buf[k] = u8::from(pl3[k] >= 0.5); }
                                            }
                                            if r3_buf == pred_r_cache[a1][ei] || r3_buf == entities[ei].rel { bt3 = true; }
                                        }
                                        let v2 = self.predict_v(r2);
                                        let act_v3 = slot.encode_val(r2, a3, r, self.config.mode, self.config.use_event_driven);
                                        let prog3 = slot.predict_adv_from(&act_v3, r2, a3, r);
                                        if eff_v > 0.0 {
                                            let sc3 = eff_v * (0.35 + 0.65 * v2) * prog3;
                                            if sc3 > pos3 { pos3 = sc3; }
                                        } else {
                                            let risk3 = (v2 * v2 * v2) * (prog3 + 0.35).max(0.0);
                                            neg3 += 1.8 * eff_v * risk3;
                                        }
                                    }
                                }
                                if bt3 || blk3 >= 0.45 { continue; }
                                let p3 = if pos3.is_finite() { pos3 } else { 0.0 };
                                let unlock3 = if blk3 < 0.35 && p_blk1[a3] >= 0.35 && imm1[a3] > 0.0 && p3 > 0.0 {
                                    0.30 + 0.45 * imm1[a3]
                                } else {
                                    0.0
                                };
                                let s3 = 0.85 * (p3 + unlock3 + neg3 - 1.10 * blk3);
                                if s3 > best_d2 {
                                    best_d2 = s3;
                                    win_suf = if unlock3 > 0.0 { vec![a1 as u16, a3 as u16] } else { Vec::new() };
                                }
                            }
                        }
                        let d2_term = if best_d2.is_finite() { best_d2 } else { 0.0 };
                        let ior_pen = if apply_wm { 0.75 * self.wm_inhibit.get(a1).copied().unwrap_or(0.0) } else { 0.0 };
                        scores[a1] = 0.45 * imm1[a1] + 0.90 * d2_term - 1.25 * p_blk1[a1] - ior_pen;
                        best_suffix[a1] = win_suf;
                    }
                }
            } else {
                for a in 0..na { scores[a] -= 1.25 * p_blk1[a]; }
            }
        }
        // Top-down working-memory path commitment bias (automatically yields on unexpected block,
        // close hazard, inhibition of return, or immediate adjacent positive target!).
        if apply_wm && can_util && !has_sg && self.wm_plan_ttl > 0 && let Some(&a_wm) = self.wm_plan.first() {
            let ai = usize::from(a_wm);
            if ai < na {
                let wm_safe = p_blk1[ai] < 0.35
                    && sum_neg_per_a[ai] > -0.25
                    && self.wm_inhibit.get(ai).copied().unwrap_or(0.0) < 0.30;
                let immediate_goal = (0..entities.len()).any(|ei| eff_vals[ei] >= 0.50 && v_nows[ei] >= 0.88);
                if wm_safe && !immediate_goal {
                    scores[ai] += 0.55;
                }
            }
        }
        let (mut bi, mut mx, mut mn) = (0usize, f32::NEG_INFINITY, f32::INFINITY);
        for (i, &s) in scores.iter().enumerate() {
            if s > mx { mx = s; bi = i; }
            if s < mn { mn = s; }
        }
        if mx - mn <= 0.015 {
            if apply_wm && self.config.use_multistep_block && !has_sg && self.vanish_events == 0
                && self.wm_explore_ttl > 0 && let Some(ae) = self.wm_explore_act
                && usize::from(ae) < na && self.wm_inhibit.get(usize::from(ae)).copied().unwrap_or(0.0) < 0.30
                && p_blk1[usize::from(ae)] < 0.35 && sum_neg_per_a[usize::from(ae)] > -0.25
            {
                let mut sc = vec![0.0f32; na];
                sc[usize::from(ae)] = 0.20;
                return Ok(Some((RelPlan { best_action: ae, scores: sc, authority: rel_auth }, Vec::new())));
            }
            return Ok(None);
        }
        let suf = if used_d2 { best_suffix[bi].clone() } else { Vec::new() };
        Ok(Some((RelPlan { best_action: bi as u16, scores, authority: rel_auth }, suf)))
    }

    /// Strictly read-only epistemic introspection view (active motor information gain or
    /// Noisy-TV-immune frontier entity curiosity; motor verification is natively unified inside
    /// [`RelGraph::query_plan`] with zero hard motor lock).
    pub fn query_curiosity(&self, entities: &[EntityObs]) -> Result<Option<RelCuriosityPlan>, CoreError> {
        let (c, r) = (usize::from(self.config.content_dim), usize::from(self.config.rel_dim));
        for e in entities {
            val_bin_obs(&e.content, c)?;
            val_bin_obs(&e.rel, r)?;
        }
        if !self.config.use_active_verify || entities.is_empty() {
            return Ok(None);
        }
        if self.epistemic_active && self.epistemic_drive >= 0.15 {
            let ig = self.compute_info_gain(entities);
            if let Some((best_a, &best_s)) = ig.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) && best_s > 0.0 {
                return Ok(Some(RelCuriosityPlan {
                    kind: RelCuriosityKind::VerifyMotor,
                    action: best_a as u16,
                    target_entity_id: None,
                    score: best_s,
                }));
            }
        }
        let slot = &self.slots[self.active_slot];
        if slot.max_auth() >= 0.50 && self.vanish_events >= 1 && !self.has_signed_mode() {
            let vals: Vec<(f32, f32, f32)> = entities.iter().map(|e| self.query_content_val_stale(&e.content).unwrap_or((0.0, 0.0, 0.0))).collect();
            let any_known_pos = vals.iter().any(|&(v, cf, _)| v >= 0.15 && cf >= 0.15);
            if !any_known_pos {
                let probe_ent = entities.iter().enumerate()
                    .filter(|&(ei, e)| {
                        let (v, cf, _) = vals[ei];
                        v.abs() < 0.15 && cf < 0.20 && self.entity_solid_prob(&e.content) < 0.25 && !self.is_entity_chaotic(e.id)
                    })
                    .max_by(|&(i, _), &(j, _)| self.predict_v(&entities[i].rel).total_cmp(&self.predict_v(&entities[j].rel)));
                if let Some((_, tgt)) = probe_ent && let Some(plan) = self.query_plan(entities)? {
                    return Ok(Some(RelCuriosityPlan {
                        kind: RelCuriosityKind::ProbeEntity,
                        action: plan.best_action,
                        target_entity_id: Some(tgt.id),
                        score: plan.scores[usize::from(plan.best_action)],
                    }));
                }
            }
        }
        Ok(None)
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
        let mut is_vanish_pickup_event = false;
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
                // Distinguish genuine multi-entity item pickup (`vanished_hit && !ents.is_empty()`)
                // from non-vanishing bounce OR transient single-entity contact merge (`ents.is_empty()`).
                let is_vanished = vanished_hit.is_some() && !ents.is_empty();
                is_vanish_pickup_event = is_vanished;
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
                        if let Some(sm) = self.solid_mem.as_mut() {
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
            let mut matched_val_spikes: Vec<(usize, u16, Vec<(usize, f32)>)> = Vec::new();
            let mut matched_err_e: Vec<(usize, f32)> = Vec::new();
            let self_stalled = if let Some(a) = prev_action && utility == 0.0 {
                let ai = usize::from(a);
                let pd = usize::from(self.config.proprio_dim);
                let slot = &self.slots[self.active_slot];
                if pd > 0 {
                    let exp_move = slot.w_proprio[ai * pd..(ai + 1) * pd].iter().any(|&w| w >= 0.40);
                    exp_move && proprio.is_some_and(|pr| pr.iter().all(|&b| b == 0))
                } else {
                    let exp_move = slot.act_moved_cnt[ai] >= 2;
                    let any_non_chaotic = matched.iter().any(|&(pi, _)| !self.prev_entities[pi].is_chaotic());
                    let all_unchanged = !matched.is_empty() && matched.iter()
                        .filter(|&&(pi, _)| !any_non_chaotic || !self.prev_entities[pi].is_chaotic())
                        .all(|&(pi, ci)| self.prev_entities[pi].rel == ents[ci].rel);
                    exp_move && all_unchanged
                }
            } else {
                false
            };
            // Factorized blocking discovery: when an expected-move action stalls with `utility == 0.0`,
            // credit proximal non-collectible entity content (`solid_mem`) & per-slot blocking relation (`w_block`);
            // when the action succeeds cleanly (`!self_stalled`), contrastively clear non-blocking relations to `0.0`.
            let mut blocked_by_entity = false;
            if let Some(a) = prev_action && self.config.use_multistep_block {
                let ai = usize::from(a);
                if self_stalled {
                    let mut cands: Vec<(usize, f32)> = Vec::new();
                    let slot_ref = &self.slots[self.active_slot];
                    for &(pi, _) in &matched {
                        let pe = &self.prev_entities[pi];
                        if pe.is_chaotic() || pe.content_flip_ema >= 0.20 { continue; }
                        let (pv, pc) = self.plain_content_val(&pe.content);
                        if pc >= 0.25 && pv.abs() >= 0.25 { continue; }
                        let (sv, sc) = self.solid_mem.as_ref().map_or((0.0, 0.0), |sm| sm.query_signed(&pe.content));
                        if sc >= 0.30 && sv < -0.25 { continue; }
                        if self.vanish_events == 0 { continue; }
                        let ev = self.event_score(&pe.rel);
                        let vp = self.predict_v(&pe.rel);
                        // Require true contact adjacency (`d == 1`) so diagonal neighbors (`d == 2`)
                        // never acquire phantom blocking around open wall corners!
                        if ev < 0.40 && vp < 0.88 { continue; }
                        let act_v = slot_ref.encode_val(&pe.rel, ai, r, mode, ed);
                        let adv_toward = slot_ref.predict_adv_from(&act_v, &pe.rel, ai, r);
                        // Reject adjacent entities clearly behind the direction of motion (`adv_toward < -0.10`),
                        // without falsely rejecting direct contact collisions (`d == 1 -> d == 0`).
                        if adv_toward < -0.10 { continue; }
                        let prox = ev + vp + 0.35 * adv_toward;
                        cands.push((pi, prox));
                    }
                    // Credit ONLY the single closest adjacent entity in the direction of motion.
                    if let Some((best_pi, _)) = cands.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                        blocked_by_entity = true;
                        let ct = self.prev_entities[best_pi].content.clone();
                        let rl = self.prev_entities[best_pi].rel.clone();
                        if let Some(sm) = self.solid_mem.as_mut() { sm.write_signed(&ct, 1.0); }
                        let slot = &mut self.slots[self.active_slot];
                        let act_s = slot.encode_sep(&rl, ai, r, mode, ed);
                        slot.update_block_from(&act_s, ai, 1.0, 0.70);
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
                    if !act_val.is_empty() { matched_val_spikes.push((ci, a, act_val.clone())); }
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
                        if !self_stalled && !pass_m_step[ai] && self.pos_events >= 1 && self.pos_events >= self.vanish_pos_events && self.neg_events >= 1 {
                            let dvs = vs_cur - vs_prev;
                            let row = ai * H_ACT;
                            let hid = act_val.iter().map(|&(j, v)| slot.w_out_sign[row + j] * v).sum::<f32>().clamp(-1.0, 1.0);
                            if dvs.abs() > 0.010 {
                                slot.sign_updates = slot.sign_updates.saturating_add(1);
                                let tgt_s = (dvs * 8.0).clamp(-1.0, 1.0);
                                let step = (LR_SIGNED * 0.55 / norm) * (tgt_s - hid);
                                for &(j, v) in &act_val {
                                    slot.w_out_sign[row + j] = (slot.w_out_sign[row + j] + step * v).clamp(-1.5, 1.5);
                                }
                                MotorSlot::update_lin_precision(&mut slot.w_lin_sign, &mut slot.w_lin_sign_abs, &pe_rel, ai, r, tgt_s, 0.12);
                            }
                        }
                    }
                } else {
                    let mse_w: f32 = cur_rel.iter().enumerate().take(r).map(|(k, &b)| (pw_best[k] - f32::from(b)).powi(2)).sum::<f32>() / r.max(1) as f32;
                    matched_err_e.push((ci, mse_w));
                }
                // Gentle TD-0 maintenance on action-independent `V(rel)` and `V_signed(rel)`
                // strictly across genuine state transitions (`cur_rel != pe_rel`, never self-loop
                // `V(s) <- γ V(s)` decay when stalled against walls or borders!).
                let rel_moved = cur_rel.as_slice() != pe_rel.as_slice();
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
                        // + Bellman propagation `SUCC_GAMMA * vs_cur` strictly on controllable channels.
                        let sg_prev = self.signed_event_score(&pe_rel);
                        let sg_cur = self.signed_event_score(cur_rel);
                        if sg_prev >= 0.20 || (!self_stalled && rel_moved) {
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
            let slot_before_switch = self.active_slot;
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
                if !self_stalled {
                    let av = &mut self.slots[self.active_slot].act_visits[ai];
                    *av = av.saturating_add(1);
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
                    let auth_tgt = if slot.min_act_visits() >= 2 { 0.30 } else { 0.36 };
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
                    let mut vs_elig = old.vs_elig.clone();
                    if moved {
                        if vs_elig.len() >= ELIG_LEN { vs_elig.remove(0); }
                        vs_elig.push(old.rel.clone());
                    }
                    let mut elig = if self.active_slot == slot_before_switch { old.elig.clone() } else { Vec::new() };
                    if self.active_slot == slot_before_switch
                        && let Some((_, a_exec, sp)) = matched_val_spikes.iter().find(|(idx, _, _)| *idx == ci)
                    {
                        if elig.len() >= ELIG_LEN { elig.remove(0); }
                        elig.push((slot_before_switch, *a_exec, sp.clone()));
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
                        vs_elig,
                        elig,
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
                        vs_elig: Vec::new(),
                        elig: Vec::new(),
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
    }

    /// Read-only snapshot of learned weights, gates, and counters for frozen `learn=false` checks.
    pub fn learned_fingerprint_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(
            (&self.action_updates, &self.w_out_world, &self.w_exit_delta, &self.w_out_exit_ctx, &self.world_gates, &self.w_out_v, &self.w_out_vs, &self.w_lin_vs),
            (&self.slots, &self.active_slot, &self.slot_switches, &self.bg_rel, &self.vanish_rel, &self.pos_rel, &self.neg_rel),
            (&self.epi_plain, &self.epi_ctx, &self.solid_mem, &self.cortex, &self.valence_gate, &self.context_gate, &self.act_effort, &self.epistemic_active, &self.verify_episodes, &self.verify_handbacks, &self.verify_aborts),
        ))
        .map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn validate_state(&self) -> Result<(), CoreError> {
        self.config.validate()?;
        let (r, p, na) = (usize::from(self.config.rel_dim), usize::from(self.config.proprio_dim), usize::from(self.config.num_actions));
        let h_exit = r.saturating_mul(r.saturating_sub(1)).min(H_EXIT_MAX);
        if self.w_in_world.len() != H_WORLD * 2 * r || self.w_out_world.len() != r * H_WORLD || self.exit_synapses.len() != h_exit || self.exit_m_off.len() != r + 1 || self.w_exit_delta.len() != r * h_exit || self.w_in_exit_ctx.len() != H_EXIT_CTX * 3 * r || self.w_out_exit_ctx.len() != r * H_EXIT_CTX || self.world_gates.len() != r || self.w_in_v.len() != H_VAL * r || self.w_out_v.len() != H_VAL || self.w_out_vs.len() != H_VAL || self.w_lin_vs.len() != r || self.proprio_base_p.len() != p || self.slots.is_empty() || self.active_slot >= self.slots.len() || self.act_effort.len() != na || self.wm_inhibit.len() != na {
            return Err(CoreError::Serialization("RelGraph dimension mismatch".into()));
        }
        for sl in &self.slots {
            if sl.w_in_act.len() != na * H_ACT * r || sl.w_out_rel.len() != na * r * H_ACT || sl.w_out_succ.len() != na * H_ACT || sl.w_out_sign.len() != na * H_ACT || sl.w_lin_adv.len() != na * r || sl.w_lin_sign.len() != na * r || sl.w_lin_sign_abs.len() != na * r || sl.w_lin_rel.len() != na * r * r || sl.w_out_block.len() != na * H_ACT || sl.w_proprio.len() != na * p || sl.proprio_gates.len() != p || sl.proprio_ever_mature.len() != p || sl.rel_gates.len() != r || sl.rel_last_obs_tick.len() != r || sl.act_visits.len() != na || sl.act_change_ema.len() != na || sl.act_change_n.len() != na || sl.act_moved_cnt.len() != na {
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
}
