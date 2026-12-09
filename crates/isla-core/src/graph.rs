//! Domain-agnostic minimal sparse two-phase causal graph (`Stage 1 v5` frozen prereg).
//! Zero knowledge of `(width, height)`, 2D geometry, object labels, or referee flags.

use crate::{ContextState, CoreError};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const DEFAULT_ALPHAS: [f32; 4] = [1.0, 0.25, 0.0625, 0.015_625];
const SINGLE_FAST_ALPHA: [f32; 1] = [0.5];
const ALPHA_BG: f32 = 1.0 / 256.0;
const DEADZONE: f32 = 0.08;
const WEBER_SLOPE: f32 = 0.15;
const RAW_EPS: f32 = 1e-3;
const PROB_EPS: f64 = 1e-4;
const BASE_EPS: f32 = 1e-3;
const ALPHA_SKILL: f64 = 1.0 / 256.0;
const ALPHA_PERSIST: f32 = 1.0 / 64.0;
const SKILL_WARMUP: u64 = 64;
const SKILL_DEADZONE: f64 = 0.005;
const SKILL_RAMP: f64 = 0.045;
const BLOCK_LEN: usize = 24;
const WIN_LEN: usize = 6;
const REC_WARM: u32 = 2;
const ACT_DEADZONE: f32 = 0.15;
const DELTA_SW: f64 = 0.08;
const DELTA_REC: f64 = 0.15;
const ALPHA_SLOT_LOSS: f64 = 0.15;
const SURPRISE_PAD: f64 = 0.40;
const MATURE_LOSS_MAX: f64 = 0.35;
const MATURE_WRITES: u64 = (4 * BLOCK_LEN) as u64;
const W_MAX: f32 = 6.0;
const THETA_MAX: f32 = 2.0;
const BETA_FIXED: f32 = 0.75;
const FB_CAP: f32 = 0.5;
const ETA_H: f32 = 0.20;
const ETA_O: f32 = 0.20;
const ETA_REC: f32 = 0.35;
const REC_DECAY: f32 = 0.75;
const ETA_THETA: f32 = 0.01;
const ETA_V: f32 = 0.2;
const DG_DIM: usize = 256;
const DG_K: usize = 4;
const LAMBDA_IN: f32 = 3e-3;
const LAMBDA_O: f32 = 5e-4;
const GAMMA: f32 = 0.95;

/// Activation path: 1-bit sparse spikes (primary) vs isomorphic sparse scalar (reference).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode { #[default] SpikingBinary, SparseScalar }

/// Pre-registered ablation switches (all `false` in the primary arm).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphAblations {
    pub positive_only: bool, pub fixed_hidden: bool, pub fa_random_fb: bool,
    pub single_fast_trace: bool, pub soft_marginal_rollout: bool, pub single_slot: bool,
    pub wipe_on_reconnect: bool, pub plastic_shared_win: bool, pub no_skill_gate: bool,
    pub uncentered_peak: bool, pub no_rare_gain: bool, pub fixed_beta: bool, pub no_rec_decay: bool, pub no_persist_null: bool,
}

/// Configuration for [`SparseGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphConfig {
    pub input_dim: usize, pub num_actions: u16, pub hidden_dim: usize, pub top_k: usize,
    pub max_slots: usize, pub seed: u64, pub mode: Mode, pub ablations: GraphAblations,
}

impl GraphConfig {
    pub fn new(input_dim: usize, num_actions: u16, seed: u64, mode: Mode) -> Self {
        Self { input_dim, num_actions, hidden_dim: 64, top_k: 8, max_slots: 8, seed, mode, ablations: GraphAblations::default() }
    }
    pub fn with_ablations(mut self, ablations: GraphAblations) -> Self {
        self.ablations = ablations;
        if ablations.single_slot { self.max_slots = 1; }
        self
    }
    pub fn effective_max_slots(&self) -> usize { if self.ablations.single_slot { 1 } else { self.max_slots } }
    pub fn alphas(&self) -> &'static [f32] {
        if self.ablations.single_fast_trace { &SINGLE_FAST_ALPHA } else { &DEFAULT_ALPHAS }
    }
    pub fn feature_dim(&self) -> usize { self.alphas().len() * self.input_dim }
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.input_dim == 0 || self.input_dim > usize::from(u16::MAX) {
            return Err(CoreError::InvalidDimensions { width: self.input_dim as u16, height: 1 });
        }
        if self.num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: self.num_actions }); }
        if self.hidden_dim == 0 || self.top_k == 0 || self.top_k > self.hidden_dim {
            return Err(CoreError::InvalidDimensions { width: self.hidden_dim as u16, height: self.top_k as u16 });
        }
        if self.effective_max_slots() == 0 { return Err(CoreError::InvalidHoldLength); }
        Ok(())
    }
}

/// Per-tick diagnostic receipt returned by [`SparseGraph::step`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphStepOut {
    pub tick: u64, pub transition_valid: bool, pub action_transition_valid: bool, pub block_settled: bool,
    pub context: ContextState, pub paused: bool, pub num_slots: usize, pub active_slot_used: usize,
    pub spikes: u32, pub flipped_units: u32, pub margin_k: f32, pub edge_visits: u32,
    pub predicted_probs: Vec<f32>, pub predicted_utility: f32,
}

/// Read-only multi-step prospective query output (`&self` zero mutation guarantee).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphQueryOut {
    pub first_action: u16, pub depth: usize, pub predicted_utility: f32,
    pub step1_probs: Vec<f32>, pub context: ContextState, pub slot_used: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ActionHead { w_out: Vec<f32>, w_skip: Vec<f32>, bias: Vec<f32> }

impl ActionHead {
    fn new(d: usize, h: usize, f: usize) -> Self { Self { w_out: vec![0.0; d * h], w_skip: vec![0.0; d * f], bias: vec![0.0; d] } }
    fn clear(&mut self) { self.w_out.fill(0.0); self.w_skip.fill(0.0); self.bias.fill(0.0); }
    fn scale(&mut self, s: f32) {
        for v in self.w_out.iter_mut().chain(&mut self.w_skip).chain(&mut self.bias) { *v *= s; }
    }
    fn predict(&self, d: usize, h: usize, f: usize, ah: &[(usize, f32)], ax: &[(usize, f32)], out: &mut [f32]) -> u32 {
        for (di, dst) in out.iter_mut().enumerate().take(d) {
            let (mut logit, ro, rs) = (self.bias[di], di * h, di * f);
            for &(j, hv) in ah { logit += self.w_out[ro + j] * hv; }
            for &(i, xv) in ax { logit += self.w_skip[rs + i] * xv; }
            *dst = sigmoid(logit);
        }
        (d * (ah.len() + ax.len())) as u32
    }
    fn update(&mut self, h: usize, f: usize, k: usize, eta: f32, nx: f32, ah: &[(usize, f32)], ax: &[(usize, f32)], delta: &[f32]) -> bool {
        let (sh, sx, keep, mut touched) = (eta / (1.0 + k as f32), eta / nx, 1.0 - LAMBDA_O, false);
        for (di, &dd) in delta.iter().enumerate() {
            if dd == 0.0 { continue; }
            touched = true;
            self.bias[di] = (self.bias[di] * keep + eta * dd).clamp(-W_MAX, W_MAX);
            let (ro, rs) = (di * h, di * f);
            for &(j, hv) in ah { self.w_out[ro + j] = (self.w_out[ro + j] * keep + sh * dd * hv).clamp(-W_MAX, W_MAX); }
            for &(i, xv) in ax { self.w_skip[rs + i] = (self.w_skip[rs + i] * keep + sx * dd * xv).clamp(-W_MAX, W_MAX); }
        }
        touched
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ReadoutSlot { heads: Vec<ActionHead>, writes: u64 }

impl ReadoutSlot {
    fn new(a: usize, d: usize, h: usize, f: usize) -> Self { Self { heads: (0..a).map(|_| ActionHead::new(d, h, f)).collect(), writes: 0 } }
    fn clear(&mut self) { for hd in &mut self.heads { hd.clear(); } self.writes = 0; }
    fn scale(&mut self, s: f32) { for hd in &mut self.heads { hd.scale(s); } }
    fn predict(&self, act: u16, d: usize, h: usize, f: usize, ah: &[(usize, f32)], ax: &[(usize, f32)], out: &mut [f32]) -> u32 {
        self.heads[usize::from(act)].predict(d, h, f, ah, ax, out)
    }
    fn update(&mut self, act: u16, h: usize, f: usize, k: usize, eta: f32, nx: f32, ah: &[(usize, f32)], ax: &[(usize, f32)], delta: &[f32]) {
        if self.heads[usize::from(act)].update(h, f, k, eta, nx, ah, ax, delta) { self.writes += 1; }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Encoder { w_in: Vec<f32>, bias: Vec<f32>, theta: Vec<f32> }

impl Encoder {
    fn preact(&self, h: usize, f: usize, ax: &[(usize, f32)], out: &mut [f32]) -> u32 {
        for (j, dst) in out.iter_mut().enumerate().take(h) {
            let (mut acc, row) = (self.bias[j], j * f);
            for &(i, xv) in ax { acc += self.w_in[row + i] * xv; }
            *dst = acc;
        }
        (h * ax.len()) as u32
    }
    fn select_k(&self, u: &[f32], k: usize, mode: Mode, out: &mut Vec<(usize, f32)>) -> f32 {
        out.clear();
        let mut best = [(0usize, f32::NEG_INFINITY); 17];
        let margin = if k < best.len() {
            let (mut len, want) = (0usize, (k + 1).min(u.len()));
            for (j, &uj) in u.iter().enumerate() {
                let c = (j, uj - self.theta[j]);
                if len < want { best[len] = c; len += 1; }
                else if better(c, best[len - 1]) { best[len - 1] = c; }
                else { continue; }
                let mut p = len - 1;
                while p > 0 && better(best[p], best[p - 1]) { best.swap(p, p - 1); p -= 1; }
            }
            for &(j, sc) in &best[..k.min(len)] { out.push((j, if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(sc) })); }
            if len > k { best[k - 1].1 - best[k].1 } else { 0.0 }
        } else {
            let mut sc: Vec<(usize, f32)> = u.iter().enumerate().map(|(j, &uj)| (j, uj - self.theta[j])).collect();
            sc.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(j, v) in sc.iter().take(k) { out.push((j, if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(v) })); }
            if sc.len() > k { sc[k - 1].1 - sc[k].1 } else { 0.0 }
        };
        margin
    }
    fn apply_contrastive(&mut self, f: usize, nx: f32, ax: &[(usize, f32)], hm: &[(usize, f32)], hp: &[(usize, f32)], pos_only: bool) -> (u32, u32) {
        let mut diffs: Vec<(usize, f32)> = hp.to_vec();
        for &(j, vm) in hm {
            if let Some(e) = diffs.iter_mut().find(|e| e.0 == j) { e.1 -= vm; } else { diffs.push((j, -vm)); }
        }
        let (sw, keep, lo, mut flipped) = (ETA_H / nx, 1.0 - LAMBDA_IN, if pos_only { 0.0 } else { -W_MAX }, 0u32);
        for (j, dh) in diffs {
            if dh == 0.0 { continue; }
            flipped += 1;
            self.bias[j] = (self.bias[j] * keep + ETA_H * dh).clamp(-W_MAX, W_MAX);
            let row = j * f;
            for w in &mut self.w_in[row..row + f] { *w *= keep; }
            for &(i, xv) in ax { self.w_in[row + i] = (self.w_in[row + i] + sw * dh * xv).clamp(lo, W_MAX); }
        }
        (flipped, flipped * (f + ax.len()) as u32)
    }
}

/// Sparse stateless DG coincidence separator (`H_dg=256, k_dg=4`, Rademacher `±1 + U[-0.05,0.05]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ValueHead { seed: u64, v0: f32, u_v: Vec<f32> }

impl ValueHead {
    fn new(seed: u64) -> Self { Self { seed: seed.wrapping_add(0x517c_c1b7_2722_0a95), v0: 0.0, u_v: vec![0.0; DG_DIM] } }
    fn dg_top_k(&self, active: &[(usize, f32)]) -> ([usize; DG_K], usize, u32) {
        if active.is_empty() { return ([0; DG_K], 0, 0); }
        let (mut best, mut len) = ([(0usize, f32::NEG_INFINITY); DG_K], 0usize);
        for j in 0..DG_DIM {
            let mut acc = 0.0f32;
            for &(d, v) in active { acc += dg_weight(self.seed, d, j) * v; }
            let c = (j, acc);
            if len < DG_K { best[len] = c; len += 1; } else if better(c, best[len - 1]) { best[len - 1] = c; } else { continue; }
            let mut p = len - 1;
            while p > 0 && better(best[p], best[p - 1]) { best.swap(p, p - 1); p -= 1; }
        }
        let mut idx = [0usize; DG_K];
        for i in 0..len { idx[i] = best[i].0; }
        (idx, len, (active.len() * DG_DIM) as u32)
    }
    fn predict_f32(&self, obs: &[f32]) -> (f32, u32) {
        let act: Vec<(usize, f32)> = obs.iter().enumerate().filter(|&(_, &v)| v > RAW_EPS).map(|(i, &v)| (i, v)).collect();
        let (idx, len, v) = self.dg_top_k(&act);
        let acc = self.v0 + idx[..len].iter().map(|&j| self.u_v[j]).sum::<f32>();
        (acc, v + len as u32)
    }
    fn predict_u8(&self, obs: &[u8]) -> (f32, u32) {
        let act: Vec<(usize, f32)> = obs.iter().enumerate().filter(|&(_, &b)| b == 1).map(|(i, _)| (i, 1.0)).collect();
        let (idx, len, v) = self.dg_top_k(&act);
        (self.v0 + idx[..len].iter().map(|&j| self.u_v[j]).sum::<f32>(), v + len as u32)
    }
    fn update_u8(&mut self, obs: &[u8], target: f32) -> (f32, u32) {
        let act: Vec<(usize, f32)> = obs.iter().enumerate().filter(|&(_, &b)| b == 1).map(|(i, _)| (i, 1.0)).collect();
        let (idx, len, v) = self.dg_top_k(&act);
        let pred = self.v0 + idx[..len].iter().map(|&j| self.u_v[j]).sum::<f32>();
        let err = target - pred;
        if err != 0.0 {
            let st = ETA_V * err / (1.0 + len as f32);
            self.v0 = (self.v0 + st).clamp(-16.0, 16.0);
            for &j in &idx[..len] { self.u_v[j] = (self.u_v[j] + st).clamp(-16.0, 16.0); }
        }
        (pred, v + len as u32)
    }
}

#[inline]
fn dg_weight(seed: u64, d: usize, j: usize) -> f32 {
    let mut z = seed.wrapping_add((d as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_add((j as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let sign = if (z & 1) == 0 { 1.0f32 } else { -1.0f32 };
    sign + (((z >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5) * 0.1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct BlockSnap { encoder: Encoder, trace_mean: Vec<f32>, obs_mean: Vec<f32>, models: Vec<ReadoutSlot>, recent: ReadoutSlot }
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LearnSample { action: u16, active_x: Vec<(usize, f32)>, norm_x: f32, target: Vec<u8> }
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LastTx { before: Vec<u8>, action: u16, after: Vec<u8> }

/// Domain-agnostic pure-CPU sparse two-phase causal graph (`Stage 1 v4`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparseGraph {
    config: GraphConfig, tick: u64, missing_ticks: u64, reconnect_count: u64, has_prev: bool,
    prev_obs: Vec<u8>, traces: Vec<f32>, trace_mean: Vec<f32>, obs_mean: Vec<f32>, last_tx: Option<LastTx>,
    encoder: Encoder, fb_random: Vec<f32>, models: Vec<ReadoutSlot>, recent: ReadoutSlot, recent_blocks: u32,
    p01: Vec<f32>, p11: Vec<f32>, l_base: Vec<f64>, l_persist: Vec<f64>, l_model: Vec<f64>, skill_steps: u64,
    value: ValueHead, context: ContextState, paused: bool,
    pair_wins: Vec<Vec<VecDeque<f64>>>, rec_wins: Vec<VecDeque<f64>>, pure_new_blocks: VecDeque<Vec<LearnSample>>,
    block_snap: BlockSnap, block_count: usize, block_weight_sum: f64,
    block_loss_sum: Vec<f64>, block_rec_loss_sum: f64, slot_loss_ema: Vec<f64>, learn_buf: Vec<LearnSample>,
    settled_blocks: u64, cumulative_effort: f64,
}

impl SparseGraph {
    pub fn new(config: GraphConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let (d, h, f, a) = (config.input_dim, config.hidden_dim, config.feature_dim(), usize::from(config.num_actions));
        let mut rng = SplitMix64(config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
        let w_in = (0..h * f).map(|_| { let u = rng.unit(); if config.ablations.positive_only { 0.25 * u } else { 0.5 * u - 0.25 } }).collect();
        let fb_random = if config.ablations.fa_random_fb { (0..h * d).map(|_| rng.unit() - 0.5).collect() } else { Vec::new() };
        let (encoder, trace_mean, obs_mean) = (Encoder { w_in, bias: vec![0.0; h], theta: vec![0.0; h] }, vec![0.0; f], vec![0.0; d]);
        let (models, recent, ln2) = (vec![ReadoutSlot::new(a, d, h, f)], ReadoutSlot::new(a, d, h, f), 2.0f64.ln());
        let block_snap = BlockSnap { encoder: encoder.clone(), trace_mean: trace_mean.clone(), obs_mean: obs_mean.clone(), models: models.clone(), recent: recent.clone() };
        Ok(Self {
            config, tick: 0, missing_ticks: 0, reconnect_count: 0, has_prev: false, prev_obs: vec![0; d],
            traces: vec![0.0; f], trace_mean, obs_mean, last_tx: None, encoder, fb_random, models, recent, recent_blocks: 0,
            l_base: vec![ln2; d], l_persist: vec![ln2; d], l_model: vec![ln2; d], p01: vec![0.5; d], p11: vec![0.5; d],
            skill_steps: 0, value: ValueHead::new(config.seed),
            context: ContextState::ProvisionalInitial, paused: false,
            pair_wins: vec![vec![VecDeque::with_capacity(WIN_LEN)]], rec_wins: vec![VecDeque::with_capacity(WIN_LEN)],
            pure_new_blocks: VecDeque::with_capacity(2), block_snap, block_count: 0, block_weight_sum: 0.0,
            block_loss_sum: vec![0.0], block_rec_loss_sum: 0.0, slot_loss_ema: vec![-1.0], learn_buf: Vec::with_capacity(BLOCK_LEN),
            settled_blocks: 0, cumulative_effort: 0.0,
        })
    }

    pub fn config(&self) -> GraphConfig { self.config }
    pub fn tick(&self) -> u64 { self.tick }
    pub fn context(&self) -> ContextState { self.context }
    pub fn is_paused(&self) -> bool { self.paused }
    pub fn num_slots(&self) -> usize { self.models.len() }
    pub fn settled_blocks(&self) -> u64 { self.settled_blocks }
    pub fn slot_write_count(&self, slot: usize) -> Option<u64> { self.models.get(slot).map(|s| s.writes) }
    pub fn slot_weights_bytes(&self, slot: usize) -> Option<Vec<u8>> { self.models.get(slot).and_then(|s| serde_json::to_vec(s).ok()) }
    pub fn skill_gates(&self) -> Vec<f32> { (0..self.config.input_dim).map(|d| self.skill_gate(d)).collect() }
    pub fn predict_value_obs(&self, obs: &[u8]) -> Result<f32, CoreError> {
        self.validate_obs(obs)?;
        Ok(self.value.predict_u8(obs).0)
    }
    pub fn sensory_context_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(
            (&self.traces, &self.trace_mean, &self.obs_mean, &self.encoder, &self.models, &self.recent, self.recent_blocks),
            (&self.p01, &self.p11, &self.l_base, &self.l_persist, &self.l_model, self.skill_steps, self.context, self.paused),
            (&self.pair_wins, &self.rec_wins, &self.pure_new_blocks),
            (self.block_count, self.block_weight_sum, &self.block_loss_sum, self.block_rec_loss_sum, &self.slot_loss_ema, &self.learn_buf),
        )).map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn missing(&mut self) { self.traces.fill(0.0); self.has_prev = false; self.last_tx = None; self.missing_ticks += 1; }

    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> {
        self.validate_obs(opening)?;
        let d = self.config.input_dim;
        for lv in 0..self.config.alphas().len() { for i in 0..d { self.traces[lv * d + i] = f32::from(opening[i]); } }
        self.prev_obs.copy_from_slice(opening);
        self.has_prev = true;
        self.last_tx = None;
        self.reconnect_count += 1;
        self.reset_block();
        for row in &mut self.pair_wins { for w in row { w.clear(); } }
        if self.models.len() > 1 { self.context = ContextState::Unknown; }
        if self.config.ablations.wipe_on_reconnect {
            self.recent.clear(); self.recent_blocks = 0;
            for w in &mut self.rec_wins { w.clear(); }
            self.pure_new_blocks.clear();
        }
        self.refresh_snap();
        Ok(())
    }

    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, utility: f32, effort: f32, learn: bool) -> Result<GraphStepOut, CoreError> {
        self.step_inner(obs, prev_action, false, utility, effort, learn)
    }

    /// Explicit autonomous/passive external-world step (`s_t -> s_{t+1}` with no executed action; `action_transition_valid` is always `false`).
    pub fn step_passive(&mut self, obs: Option<&[u8]>, utility: f32, effort: f32, learn: bool) -> Result<GraphStepOut, CoreError> {
        self.step_inner(obs, None, true, utility, effort, learn)
    }

    fn step_inner(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, passive_world: bool, utility: f32, effort: f32, learn: bool) -> Result<GraphStepOut, CoreError> {
        if let Some(a) = prev_action && a >= self.config.num_actions {
            return Err(CoreError::InvalidAction { action: a, num_actions: self.config.num_actions });
        }
        if !utility.is_finite() { return Err(CoreError::NonFiniteScalar { field: "utility" }); }
        if !effort.is_finite() { return Err(CoreError::NonFiniteScalar { field: "effort" }); }
        if let Some(s) = obs { self.validate_obs(s)?; }

        self.tick += 1;
        let (d, h, f) = (self.config.input_dim, self.config.hidden_dim, self.config.feature_dim());
        let Some(s_curr) = obs else {
            self.missing();
            return Ok(GraphStepOut {
                tick: self.tick, transition_valid: false, action_transition_valid: false, block_settled: false,
                context: self.context, paused: self.paused, num_slots: self.models.len(),
                active_slot_used: self.readout_slot(), spikes: 0, flipped_units: 0, margin_k: 0.0,
                edge_visits: 0, predicted_probs: vec![0.5; d], predicted_utility: 0.0,
            });
        };

        self.cumulative_effort += f64::from(effort);
        let (tv, atv, active_slot) = (self.has_prev, self.has_prev && !passive_world && prev_action.is_some(), self.readout_slot());
        let tx_head = if passive_world { Some(0u16) } else { prev_action };
        let mut pred_probs = vec![0.5f32; d];
        let (mut spikes, mut flipped, mut visits, mut margin_k, mut settled) = (0u32, 0u32, 0u32, 0.0f32, false);

        if let (true, Some(a)) = (tv, tx_head) {
            let mut ax = Vec::with_capacity(f);
            let nx = collect_features(d, &self.traces, &self.trace_mean, &self.obs_mean, &self.config.ablations, &mut ax);
            let (mut u_minus, mut h_minus) = (vec![0.0f32; h], Vec::with_capacity(self.config.top_k));
            visits += self.encoder.preact(h, f, &ax, &mut u_minus);
            margin_k = self.encoder.select_k(&u_minus, self.config.top_k, self.config.mode, &mut h_minus);
            spikes = h_minus.len() as u32;
            visits += self.models[active_slot].predict(a, d, h, f, &h_minus, &ax, &mut pred_probs);

            let is_dup = self.last_tx.as_ref().is_some_and(|p| p.action == a && p.before == self.prev_obs && p.after == s_curr);
            self.last_tx = Some(LastTx { before: self.prev_obs.clone(), action: a, after: s_curr.to_vec() });

            if learn {
                for i in 0..d {
                    let pb = self.obs_mean[i].clamp(BASE_EPS, 1.0 - BASE_EPS);
                    let pp = (if self.prev_obs[i] == 1 { self.p11[i] } else { self.p01[i] }).clamp(BASE_EPS, 1.0 - BASE_EPS);
                    self.l_base[i] += ALPHA_SKILL * (bce(s_curr[i], pb) - self.l_base[i]);
                    self.l_persist[i] += ALPHA_SKILL * (bce(s_curr[i], pp) - self.l_persist[i]);
                    self.l_model[i] += ALPHA_SKILL * (bce(s_curr[i], pred_probs[i]) - self.l_model[i]);
                    if self.prev_obs[i] == 1 { self.p11[i] += ALPHA_PERSIST * (f32::from(s_curr[i]) - self.p11[i]); }
                    else { self.p01[i] += ALPHA_PERSIST * (f32::from(s_curr[i]) - self.p01[i]); }
                }
                self.skill_steps += 1;

                if let Some(m) = self.writable_slot() {
                    let mut delta = vec![0.0f32; d];
                    let (mut any_d, mut any_fb) = (false, false);
                    for i in 0..d {
                        delta[i] = f32::from(s_curr[i]) - pred_probs[i];
                        if delta[i] != 0.0 { any_d = true; if self.skill_gate(i) > 0.0 { any_fb = true; } }
                    }
                    let enc_plastic = self.models.len() == 1 || self.config.ablations.plastic_shared_win;
                    if any_fb && enc_plastic && !self.config.ablations.fixed_hidden {
                        let mut du = vec![0.0f32; h];
                        for (di, &dd) in delta.iter().enumerate() {
                            let gd = self.skill_gate(di);
                            if dd == 0.0 || gd == 0.0 { continue; }
                            let sc = BETA_FIXED * gd * dd;
                            visits += h as u32;
                            if self.config.ablations.fa_random_fb {
                                for (j, dv) in du.iter_mut().enumerate() { *dv += sc * self.fb_random[j * d + di]; }
                            } else {
                                let row = &self.models[m].heads[usize::from(a)].w_out[di * h..(di + 1) * h];
                                for (dv, &w) in du.iter_mut().zip(row) { *dv += sc * w; }
                            }
                        }
                        let mut u_plus = u_minus.clone();
                        for (up, &dv) in u_plus.iter_mut().zip(&du) {
                            *up += if self.config.ablations.fixed_beta { dv } else { dv.clamp(-FB_CAP, FB_CAP) };
                        }
                        let mut h_plus = Vec::with_capacity(self.config.top_k);
                        self.encoder.select_k(&u_plus, self.config.top_k, self.config.mode, &mut h_plus);
                        let (fl, ev) = self.encoder.apply_contrastive(f, nx, &ax, &h_minus, &h_plus, self.config.ablations.positive_only);
                        flipped = fl; visits += ev;
                    }
                    if any_d && !self.is_mature(m) {
                        self.models[m].update(a, h, f, self.config.top_k, ETA_O, nx, &h_minus, &ax, &delta);
                        visits += (d * (h_minus.len() + ax.len())) as u32;
                    }
                    if enc_plastic {
                        let (rho, mut hd) = (self.config.top_k as f32 / h as f32, vec![0.0f32; h]);
                        for &(j, hv) in &h_minus { hd[j] = hv; }
                        for j in 0..h { self.encoder.theta[j] = (self.encoder.theta[j] + ETA_THETA * (hd[j] - rho)).clamp(-THETA_MAX, THETA_MAX); }
                    }
                }
            }
            if !is_dup && self.config.effective_max_slots() > 1 {
                visits += self.record_block_tx(a, s_curr, &ax, nx, learn);
                if self.block_count >= BLOCK_LEN { visits += self.settle_block(learn); settled = true; }
            }
        } else {
            self.last_tx = None;
        }

        // Update slow sensory baselines ONLY on valid transitions (`atv` or explicit `passive_world`) with `learn == true`.
        let update_bg = learn && (atv || (passive_world && tv));
        for (lv, &alpha) in self.config.alphas().iter().enumerate() {
            let (decay, base) = (1.0 - alpha, lv * d);
            for i in 0..d {
                let r = (if tv { decay * self.traces[base + i] } else { 0.0 }).max(f32::from(s_curr[i]));
                self.traces[base + i] = r;
                if update_bg { self.trace_mean[base + i] += ALPHA_BG * (r - self.trace_mean[base + i]); }
            }
        }
        if update_bg {
            for i in 0..d { self.obs_mean[i] += ALPHA_BG * (f32::from(s_curr[i]) - self.obs_mean[i]); }
        }
        self.prev_obs.copy_from_slice(s_curr);
        self.has_prev = true;

        let (predicted_utility, vv) = if learn { self.value.update_u8(s_curr, utility) } else { self.value.predict_u8(s_curr) };
        visits += vv;

        Ok(GraphStepOut {
            tick: self.tick, transition_valid: tv, action_transition_valid: atv, block_settled: settled,
            context: self.context, paused: self.paused, num_slots: self.models.len(),
            active_slot_used: active_slot, spikes, flipped_units: flipped, margin_k, edge_visits: visits,
            predicted_probs: pred_probs, predicted_utility,
        })
    }

    pub fn query_depth(&self, first_action: u16, depth: usize) -> Result<GraphQueryOut, CoreError> {
        if first_action >= self.config.num_actions { return Err(CoreError::InvalidAction { action: first_action, num_actions: self.config.num_actions }); }
        if depth == 0 || depth > 8 { return Err(CoreError::InvalidHoldLength); }
        let slot = self.readout_slot();
        let (step1_probs, predicted_utility) = self.rollout(&self.traces, first_action, depth, slot);
        Ok(GraphQueryOut { first_action, depth, predicted_utility, step1_probs, context: self.context, slot_used: slot })
    }

    /// Read-only 1-step autonomous/passive external-world prediction (`s_t -> s_{t+1}`).
    pub fn query_passive(&self) -> Result<GraphQueryOut, CoreError> { self.query_depth(0, 1) }

    pub fn predict_slot(&self, slot: usize, action: u16) -> Result<Vec<f32>, CoreError> {
        if action >= self.config.num_actions { return Err(CoreError::InvalidAction { action, num_actions: self.config.num_actions }); }
        if slot >= self.models.len() { return Err(CoreError::InvalidAction { action: slot as u16, num_actions: self.models.len() as u16 }); }
        Ok(self.eval_trace(&self.traces, slot, action))
    }

    /// Read-only thresholded rollout along an explicit action sequence (for path diagnostics).
    pub fn rollout_path(&self, actions: &[u16]) -> Result<Vec<Vec<u8>>, CoreError> {
        let (d, slot, mut tr, mut states) = (self.config.input_dim, self.readout_slot(), self.traces.clone(), Vec::with_capacity(actions.len()));
        for &a in actions {
            if a >= self.config.num_actions { return Err(CoreError::InvalidAction { action: a, num_actions: self.config.num_actions }); }
            let bits: Vec<u8> = self.eval_trace(&tr, slot, a).into_iter().map(|p| u8::from(p >= 0.5)).collect();
            for (lv, &al) in self.config.alphas().iter().enumerate() {
                for i in 0..d { tr[lv * d + i] = ((1.0 - al) * tr[lv * d + i]).max(f32::from(bits[i])); }
            }
            states.push(bits);
        }
        Ok(states)
    }

    fn eval_trace(&self, traces: &[f32], slot: usize, action: u16) -> Vec<f32> {
        let (d, h, f) = (self.config.input_dim, self.config.hidden_dim, self.config.feature_dim());
        let (mut ax, mut u, mut hm, mut pr) = (Vec::with_capacity(f), vec![0.0; h], Vec::with_capacity(self.config.top_k), vec![0.0; d]);
        collect_features(d, traces, &self.trace_mean, &self.obs_mean, &self.config.ablations, &mut ax);
        self.encoder.preact(h, f, &ax, &mut u);
        self.encoder.select_k(&u, self.config.top_k, self.config.mode, &mut hm);
        self.models[slot].predict(action, d, h, f, &hm, &ax, &mut pr);
        pr
    }

    pub fn validate_state(&self) -> Result<(), CoreError> {
        self.config.validate()?;
        let (d, f) = (self.config.input_dim, self.config.feature_dim());
        if self.prev_obs.len() != d || self.traces.len() != f || self.trace_mean.len() != f || self.obs_mean.len() != d || self.models.is_empty() || self.slot_loss_ema.len() != self.models.len() {
            return Err(CoreError::LengthMismatch { expected: d, got: self.prev_obs.len() });
        }
        Ok(())
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let g: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        g.validate_state()?;
        Ok(g)
    }

    fn skill_gate(&self, d: usize) -> f32 {
        if self.config.ablations.no_skill_gate { return 1.0; }
        if self.skill_steps < SKILL_WARMUP { return 0.0; }
        let lref = if self.config.ablations.no_persist_null { self.l_base[d] } else { self.l_base[d].min(self.l_persist[d]) };
        let rel = (lref - self.l_model[d]) / lref.max(0.01);
        ((rel - SKILL_DEADZONE) / SKILL_RAMP).clamp(0.0, 1.0) as f32
    }
    fn validate_obs(&self, obs: &[u8]) -> Result<(), CoreError> {
        if obs.len() != self.config.input_dim { return Err(CoreError::LengthMismatch { expected: self.config.input_dim, got: obs.len() }); }
        for (index, &value) in obs.iter().enumerate() { if value > 1 { return Err(CoreError::NonBinaryCell { index, value }); } }
        Ok(())
    }
    fn is_mature(&self, m: usize) -> bool { self.config.effective_max_slots() > 1 && (0.0..=MATURE_LOSS_MAX).contains(&self.slot_loss_ema[m]) && self.models[m].writes >= MATURE_WRITES }
    fn writable_slot(&self) -> Option<usize> {
        if self.paused { return None; }
        match self.context {
            ContextState::ProvisionalInitial => Some(0),
            ContextState::Provisional(m) | ContextState::Confirmed(m) => Some(usize::from(m)),
            ContextState::Unknown => None,
        }
    }
    fn readout_slot(&self) -> usize {
        match self.context {
            ContextState::ProvisionalInitial => 0,
            ContextState::Provisional(m) | ContextState::Confirmed(m) => usize::from(m),
            ContextState::Unknown => self.best_slots().map(|(b, _)| b).unwrap_or(0),
        }
    }
    fn rollout(&self, traces: &[f32], act: u16, depth: usize, slot: usize) -> (Vec<f32>, f32) {
        let (d, f, pr) = (self.config.input_dim, self.config.feature_dim(), self.eval_trace(traces, slot, act));
        let next: Vec<f32> = if self.config.ablations.soft_marginal_rollout { pr.clone() } else { pr.iter().map(|&p| if p >= 0.5 { 1.0 } else { 0.0 }).collect() };
        let (imm, _) = self.value.predict_f32(&next);
        if depth <= 1 { return (pr, imm); }
        let mut ntr = vec![0.0f32; f];
        for (lv, &al) in self.config.alphas().iter().enumerate() {
            for i in 0..d { ntr[lv * d + i] = ((1.0 - al) * traces[lv * d + i]).max(next[i]); }
        }
        let bf = (0..self.config.num_actions).map(|an| self.rollout(&ntr, an, depth - 1, slot).1).fold(f32::NEG_INFINITY, f32::max);
        (pr, imm + GAMMA * bf)
    }

    fn record_block_tx(&mut self, executed: u16, target: &[u8], ax_exec: &[(usize, f32)], nx_exec: f32, learn: bool) -> u32 {
        let (d, h, f, m_cnt) = (self.config.input_dim, self.config.hidden_dim, self.config.feature_dim(), self.block_snap.models.len());
        let tot_p = m_cnt + 1;
        let (mut ax, mut u, mut hm, mut pr) = (Vec::with_capacity(f), vec![0.0; h], Vec::with_capacity(self.config.top_k), vec![0.0; d]);
        collect_features(d, &self.traces, &self.block_snap.trace_mean, &self.block_snap.obs_mean, &self.config.ablations, &mut ax);
        let mut visits = self.block_snap.encoder.preact(h, f, &ax, &mut u);
        self.block_snap.encoder.select_k(&u, self.config.top_k, self.config.mode, &mut hm);

        let (mut min_p, mut max_p, mut exec_p) = (vec![f32::INFINITY; tot_p * d], vec![f32::NEG_INFINITY; tot_p * d], vec![0.0; tot_p * d]);
        for a in 0..self.config.num_actions {
            for p in 0..tot_p {
                let slot = if p < m_cnt { &self.block_snap.models[p] } else { &self.block_snap.recent };
                visits += slot.predict(a, d, h, f, &hm, &ax, &mut pr);
                let base = p * d;
                for i in 0..d {
                    let pv = pr[i];
                    min_p[base + i] = min_p[base + i].min(pv);
                    max_p[base + i] = max_p[base + i].max(pv);
                    if a == executed { exec_p[base + i] = pv; }
                }
            }
        }
        let w_act: Vec<f64> = (0..d).map(|i| {
            let g = (0..tot_p).map(|p| max_p[p * d + i] - min_p[p * d + i]).fold(0.0f32, f32::max);
            f64::from((g - ACT_DEADZONE).max(0.0))
        }).collect();
        let w_sum: f64 = w_act.iter().sum();
        if w_sum > 0.0 {
            let denom = w_sum.max(1e-3);
            self.block_weight_sum += 1.0;
            for p in 0..tot_p {
                let loss: f64 = (0..d).filter(|&i| w_act[i] > 0.0).map(|i| w_act[i] * bce(target[i], exec_p[p * d + i])).sum::<f64>() / denom;
                if p < m_cnt { self.block_loss_sum[p] += loss; } else { self.block_rec_loss_sum += loss; }
            }
        }
        if learn { self.learn_buf.push(LearnSample { action: executed, active_x: ax_exec.to_vec(), norm_x: nx_exec, target: target.to_vec() }); }
        self.block_count += 1;
        visits
    }

    fn settle_block(&mut self, learn: bool) -> u32 {
        self.settled_blocks += 1;
        let (m_cnt, mut recruited, mut visits) = (self.models.len(), false, 0u32);
        let (mut mean_m, has_w, has_stat) = (Vec::new(), self.block_weight_sum > 0.0, self.block_weight_sum >= 8.0);
        if has_w {
            let inv = 1.0 / self.block_weight_sum;
            mean_m = self.block_loss_sum.iter().map(|&s| s * inv).collect();
            let mean_rec = self.block_rec_loss_sum * inv;
            for p in 0..m_cnt { for q in 0..m_cnt { if p != q { push_cap(&mut self.pair_wins[p][q], mean_m[q] - mean_m[p], WIN_LEN); } } }
            let spike0 = has_stat && m_cnt == 1 && self.slot_loss_ema[0] >= 0.0 && mean_m[0] > 2.0 * self.slot_loss_ema[0] + SURPRISE_PAD;
            if learn {
                if self.recent_blocks >= REC_WARM {
                    let mut all_pos = true;
                    for m in 0..m_cnt { let b = mean_m[m] - mean_rec; push_cap(&mut self.rec_wins[m], b, WIN_LEN); all_pos &= b > 0.0; }
                    if all_pos && !self.learn_buf.is_empty() { push_cap(&mut self.pure_new_blocks, self.learn_buf.clone(), 2); }
                }
                if !self.learn_buf.is_empty() && m_cnt < self.config.effective_max_slots() && self.recent_blocks >= REC_WARM
                    && (0..m_cnt).all(|m| passes_recruit(&self.rec_wins[m], DELTA_REC)) && !self.pure_new_blocks.is_empty()
                {
                    visits += self.recruit_slot();
                    recruited = true;
                } else {
                    self.step_context_gate(spike0);
                }
            } else {
                self.step_context_gate(spike0);
            }
        }
        if learn && !recruited && !self.learn_buf.is_empty() {
            let samples = std::mem::take(&mut self.learn_buf);
            if let Some(m) = self.writable_slot() {
                let ema = self.slot_loss_ema[m];
                let spike = has_stat && m < mean_m.len() && ema >= 0.0 && mean_m[m] > 2.0 * ema + SURPRISE_PAD;
                if !spike {
                    if self.is_mature(m) { visits += fit_samples(&self.encoder, &self.config, &mut self.models[m], &samples, ETA_O); }
                    if has_stat && m < mean_m.len() {
                        self.slot_loss_ema[m] = if ema < 0.0 { mean_m[m] } else { ema + ALPHA_SLOT_LOSS * (mean_m[m] - ema) };
                    }
                }
            }
            if !self.config.ablations.no_rec_decay { self.recent.scale(REC_DECAY); }
            visits += fit_samples(&self.encoder, &self.config, &mut self.recent, &samples, ETA_REC);
            self.recent_blocks = self.recent_blocks.saturating_add(1);
        }
        self.reset_block();
        if learn { self.refresh_snap(); }
        visits
    }

    fn step_context_gate(&mut self, spike0: bool) {
        let m_cnt = self.models.len();
        if m_cnt == 1 {
            if self.refutes(0) || spike0 { self.paused = true; }
            else if self.paused && (self.recent_blocks < REC_WARM || (self.rec_wins[0].len() >= 2 && self.rec_wins[0].iter().rev().take(2).all(|&v| v <= 0.0))) { self.paused = false; }
            return;
        }
        match self.context {
            ContextState::Unknown => {
                if let Some((b, s)) = self.best_slots() && passes_confirm(&self.pair_wins[b][s], DELTA_SW) && !self.refutes(b) {
                    self.context = ContextState::Confirmed(b as u16); self.paused = false;
                }
            }
            ctx => {
                let cur = match ctx { ContextState::ProvisionalInitial => 0, ContextState::Provisional(m) | ContextState::Confirmed(m) => usize::from(m), ContextState::Unknown => unreachable!() };
                if let Some((b, _)) = self.best_slots() && b != cur && passes_switch(&self.pair_wins[b][cur], DELTA_SW) && !self.refutes(b) {
                    self.context = ContextState::Confirmed(b as u16); self.paused = false; return;
                }
                if self.refutes(cur) {
                    let rm = win_stats(&self.rec_wins[cur]).2;
                    let mg = (0..m_cnt).filter(|&j| j != cur).map(|j| win_stats(&self.pair_wins[cur][j]).2).fold(f64::INFINITY, f64::min);
                    if !mg.is_finite() || rm >= 0.5 * mg.max(0.0) { self.context = ContextState::Unknown; }
                }
            }
        }
    }

    fn recruit_slot(&mut self) -> u32 {
        let mut slot = ReadoutSlot::new(usize::from(self.config.num_actions), self.config.input_dim, self.config.hidden_dim, self.config.feature_dim());
        let visits: u32 = self.pure_new_blocks.iter().map(|blk| fit_samples(&self.encoder, &self.config, &mut slot, blk, ETA_REC)).sum();
        let idx = self.models.len();
        self.models.push(slot);
        self.slot_loss_ema.push(-1.0);
        let mn = self.models.len();
        self.pair_wins = vec![vec![VecDeque::with_capacity(WIN_LEN); mn]; mn];
        self.rec_wins = vec![VecDeque::with_capacity(WIN_LEN); mn];
        self.pure_new_blocks.clear(); self.recent.clear(); self.recent_blocks = 0; self.paused = false;
        self.context = ContextState::Confirmed(idx as u16);
        visits
    }

    fn refutes(&self, slot: usize) -> bool { self.recent_blocks >= REC_WARM && passes_switch(&self.rec_wins[slot], DELTA_REC) }
    fn best_slots(&self) -> Option<(usize, usize)> {
        let m = self.models.len();
        if m < 2 { return None; }
        let mut sc = Vec::with_capacity(m);
        for p in 0..m {
            let (mut s, mut c) = (0.0, 0usize);
            for q in 0..m { if p != q && !self.pair_wins[p][q].is_empty() { s += win_stats(&self.pair_wins[p][q]).2; c += 1; } }
            if c == 0 { return None; }
            sc.push((p, s / c as f64));
        }
        sc.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Some((sc[0].0, sc[1].0))
    }
    fn reset_block(&mut self) {
        self.block_count = 0; self.block_weight_sum = 0.0;
        self.block_loss_sum.clear(); self.block_loss_sum.resize(self.models.len(), 0.0);
        self.block_rec_loss_sum = 0.0; self.learn_buf.clear();
    }
    fn refresh_snap(&mut self) {
        self.block_snap = BlockSnap {
            encoder: self.encoder.clone(), trace_mean: self.trace_mean.clone(),
            obs_mean: self.obs_mean.clone(), models: self.models.clone(), recent: self.recent.clone(),
        };
    }
}

fn fit_samples(enc: &Encoder, cfg: &GraphConfig, slot: &mut ReadoutSlot, samples: &[LearnSample], eta: f32) -> u32 {
    let (d, h, f, mut v) = (cfg.input_dim, cfg.hidden_dim, cfg.feature_dim(), 0u32);
    let (mut u, mut hm, mut pr, mut dl) = (vec![0.0; h], Vec::with_capacity(cfg.top_k), vec![0.0; d], vec![0.0; d]);
    for s in samples {
        v += enc.preact(h, f, &s.active_x, &mut u);
        enc.select_k(&u, cfg.top_k, cfg.mode, &mut hm);
        v += slot.predict(s.action, d, h, f, &hm, &s.active_x, &mut pr);
        for i in 0..d { dl[i] = f32::from(s.target[i]) - pr[i]; }
        slot.update(s.action, h, f, cfg.top_k, eta, s.norm_x, &hm, &s.active_x, &dl);
        v += (d * (hm.len() + s.active_x.len())) as u32;
    }
    v
}

fn collect_features(d_dim: usize, traces: &[f32], t_mean: &[f32], o_mean: &[f32], abl: &GraphAblations, out: &mut Vec<(usize, f32)>) -> f32 {
    out.clear();
    let mut n2 = 0.0f32;
    if abl.uncentered_peak {
        for (i, &r) in traces.iter().enumerate() { if r > RAW_EPS { out.push((i, r)); n2 += r * r; } }
        return 1.0 + n2;
    }
    let levels = traces.len() / d_dim;
    for lv in 0..levels {
        let base = lv * d_dim;
        for d in 0..d_dim {
            let i = base + d;
            let q = traces[i] - t_mean[i];
            let dz = if lv == 0 || abl.no_rare_gain { DEADZONE } else { DEADZONE + WEBER_SLOPE * t_mean[i] };
            if q.abs() >= dz {
                let qv = if lv == 0 || abl.no_rare_gain { q } else {
                    (q * (1.0 + 2.0 * (1.0 - 2.0 * o_mean[d]).max(0.0))).clamp(-1.0, 1.0)
                };
                out.push((i, qv)); n2 += qv * qv;
            }
        }
    }
    1.0 + n2
}

#[inline] fn better(a: (usize, f32), b: (usize, f32)) -> bool { a.1 > b.1 || (a.1 == b.1 && a.0 < b.0) }
#[inline] fn sigmoid(x: f32) -> f32 { if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) } }
#[inline] fn bce(y: u8, pred: f32) -> f64 { let p = f64::from(pred).clamp(PROB_EPS, 1.0 - PROB_EPS); if y == 1 { -p.ln() } else { -(1.0 - p).ln() } }
fn push_cap<T>(q: &mut VecDeque<T>, item: T, cap: usize) { if q.len() >= cap { q.pop_front(); } q.push_back(item); }

fn win_stats(buf: &VecDeque<f64>) -> (usize, usize, f64, f64) {
    let k = buf.len();
    if k == 0 { return (0, 0, 0.0, 0.0); }
    let (mut sum, mut kp) = (0.0, 0usize);
    for &v in buf { sum += v; if v > 0.0 { kp += 1; } }
    let mean = sum / k as f64;
    if k < 2 { return (k, kp, mean, 0.0); }
    let var: f64 = buf.iter().map(|&v| (v - mean).powi(2)).sum();
    (k, kp, mean, mean / ((var / ((k - 1) * k) as f64).sqrt() + 1e-9))
}
fn passes_confirm(b: &VecDeque<f64>, d: f64) -> bool { let (k, kp, m, r) = win_stats(b); k >= 2 && m >= d && if k == 2 { kp == 2 } else { kp * 4 >= k * 3 && r >= 2.0 } }
fn passes_switch(b: &VecDeque<f64>, d: f64) -> bool { let (k, kp, m, r) = win_stats(b); k >= 3 && kp * 4 >= k * 3 && m >= d && r >= 2.5 }
fn passes_recruit(b: &VecDeque<f64>, d: f64) -> bool { let (k, kp, m, r) = win_stats(b); k >= 4 && m >= d && r >= 3.0 && if k == 4 { kp == 4 } else { kp * 5 >= k * 4 } }

struct SplitMix64(u64);
impl SplitMix64 {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_inputs_without_mutating_state() {
        let mut g = SparseGraph::new(GraphConfig::new(4, 2, 2540, Mode::SpikingBinary)).unwrap();
        let snap = g.save_bytes().unwrap();
        assert!(matches!(g.reconnect(&[0, 1, 2, 0]), Err(CoreError::NonBinaryCell { index: 2, value: 2 })));
        assert!(matches!(g.step(Some(&[0, 1]), None, 0.0, 0.0, true), Err(CoreError::LengthMismatch { expected: 4, got: 2 })));
        assert!(matches!(g.step(Some(&[0, 1, 0, 1]), Some(2), 0.0, 0.0, true), Err(CoreError::InvalidAction { action: 2, num_actions: 2 })));
        assert!(matches!(g.step(Some(&[0, 1, 0, 1]), None, f32::NAN, 0.0, true), Err(CoreError::NonFiniteScalar { field: "utility" })));
        assert!(matches!(g.step(Some(&[0, 1, 0, 1]), None, 0.0, f32::INFINITY, true), Err(CoreError::NonFiniteScalar { field: "effort" })));
        assert_eq!(g.save_bytes().unwrap(), snap);
    }

    #[test]
    fn query_is_read_only_and_mid_block_checkpoint_continues_identically() {
        let mut a = SparseGraph::new(GraphConfig::new(6, 2, 2541, Mode::SpikingBinary)).unwrap();
        a.reconnect(&[1, 0, 0, 0, 0, 0]).unwrap();
        let mut prev = None;
        for t in 0..39usize {
            let mut obs = [0u8; 6]; obs[t % 4] = 1; obs[4 + (t / 7) % 2] = 1;
            let miss = t == 17;
            a.step(if miss { None } else { Some(&obs) }, prev, if t % 9 == 0 { 1.0 } else { 0.0 }, 0.05, t % 5 != 0).unwrap();
            prev = if miss { None } else { Some((t % 2) as u16) };
        }
        assert!(a.block_count > 0 && a.block_count < BLOCK_LEN);
        let snap = a.save_bytes().unwrap();
        for d in 1..=3 { for act in 0..2 { a.query_depth(act, d).unwrap(); } }
        assert!(a.query_depth(2, 1).is_err() && a.query_depth(0, 0).is_err());
        assert_eq!(a.save_bytes().unwrap(), snap);

        let mut b = SparseGraph::load_bytes(&snap).unwrap();
        for t in 39..130usize {
            if t == 83 { a.reconnect(&[0, 1, 0, 0, 1, 0]).unwrap(); b.reconnect(&[0, 1, 0, 0, 1, 0]).unwrap(); prev = None; }
            let mut obs = [0u8; 6]; obs[(t * 3) % 4] = 1; obs[4 + (t / 5) % 2] = 1;
            let inp = if t == 61 { None } else { Some(obs.as_slice()) };
            assert_eq!(a.step(inp, prev, if t % 11 == 0 { -1.0 } else { 0.0 }, 0.0, t % 3 != 0).unwrap(),
                       b.step(inp, prev, if t % 11 == 0 { -1.0 } else { 0.0 }, 0.0, t % 3 != 0).unwrap());
            prev = if inp.is_none() { None } else { Some(((t + 1) % 2) as u16) };
        }
        assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());
    }

    #[test]
    fn mixed_frozen_learn_and_actionless_utility_preserve_sensory_baselines() {
        let mut g = SparseGraph::new(GraphConfig::new(4, 2, 2542, Mode::SpikingBinary)).unwrap();
        g.reconnect(&[1, 0, 0, 0]).unwrap();
        let (s0, e0, m0, o0) = (g.slot_weights_bytes(0).unwrap(), g.encoder.clone(), g.trace_mean.clone(), g.obs_mean.clone());
        for t in 0..14usize {
            let mut obs = [0u8; 4]; obs[(t + 1) % 4] = 1;
            g.step(Some(&obs), Some((t % 2) as u16), 1.0, 0.2, false).unwrap();
        }
        assert_eq!((g.slot_write_count(0), g.slot_weights_bytes(0).unwrap(), g.encoder.clone(), g.trace_mean.clone(), g.obs_mean.clone(), g.learn_buf.len()),
                   (Some(0), s0, e0, m0, o0, 0));
        for t in 14..(BLOCK_LEN - 1) {
            let mut obs = [0u8; 4]; obs[(t + 1) % 4] = 1;
            g.step(Some(&obs), Some((t % 2) as u16), 0.0, 0.0, true).unwrap();
        }
        let (before_last, before_rec, before_ema, before_enc, before_nb, before_rb) = (g.slot_weights_bytes(0).unwrap(), g.recent.clone(), g.slot_loss_ema.clone(), g.encoder.clone(), g.models.len(), g.recent_blocks);
        assert!(g.step(Some(&[1, 0, 0, 0]), Some(1), 0.0, 0.0, false).unwrap().block_settled);
        assert_eq!((g.slot_weights_bytes(0).unwrap(), g.recent.clone(), g.slot_loss_ema.clone(), g.encoder.clone(), g.models.len(), g.recent_blocks),
                   (before_last, before_rec, before_ema, before_enc, before_nb, before_rb));
        assert!(g.query_depth(0, 9).is_err());
        let p_out = g.step_passive(Some(&[0, 1, 0, 0]), 0.0, 0.0, true).unwrap();
        assert!(p_out.transition_valid && !p_out.action_transition_valid && g.query_passive().is_ok());

        // Actionless utility exposure (prev_action=None) learns V without touching sensory/context baselines.
        g.reconnect(&[1, 0, 0, 0]).unwrap();
        let sc0 = g.sensory_context_bytes().unwrap();
        for _ in 0..16 {
            g.reconnect(&[0, 0, 1, 0]).unwrap();
            g.step(Some(&[0, 0, 1, 0]), None, 1.0, 0.0, true).unwrap();
        }
        g.reconnect(&[1, 0, 0, 0]).unwrap();
        assert_eq!(g.sensory_context_bytes().unwrap(), sc0);
        assert!(g.predict_value_obs(&[0, 0, 1, 0]).unwrap() > 0.8);
    }

    #[test]
    fn utility_flips_and_zero_contrastive_diff_leave_sensory_unchanged() {
        let cfg = GraphConfig::new(5, 2, 2543, Mode::SpikingBinary);
        let (mut g1, mut g2) = (SparseGraph::new(cfg).unwrap(), SparseGraph::new(cfg).unwrap());
        g1.reconnect(&[1, 0, 0, 0, 0]).unwrap(); g2.reconnect(&[1, 0, 0, 0, 0]).unwrap();
        for t in 0..72usize {
            let mut obs = [0u8; 5]; obs[(t + 1) % 5] = 1;
            let o1 = g1.step(Some(&obs), Some((t % 2) as u16), if t % 3 == 0 { 1.0 } else { -1.0 }, 0.0, true).unwrap();
            let o2 = g2.step(Some(&obs), Some((t % 2) as u16), if t % 3 == 0 { -1.0 } else { 1.0 }, 0.75, true).unwrap();
            assert_eq!((o1.predicted_probs, o1.context, o1.paused), (o2.predicted_probs, o2.context, o2.paused));
        }
        assert_eq!(g1.sensory_context_bytes().unwrap(), g2.sensory_context_bytes().unwrap());
        let enc_before = g1.encoder.clone();
        let hm = vec![(0, 1.0), (2, 1.0)];
        assert_eq!(g1.encoder.apply_contrastive(g1.config.feature_dim(), 1.5, &[(0, 0.5)], &hm, &hm, false), (0, 0));
        assert_eq!(g1.encoder, enc_before);
    }

    #[test]
    fn single_fast_trace_uses_raw_obs_mean_not_trace_mean() {
        let cfg = GraphConfig::new(2, 2, 2544, Mode::SpikingBinary)
            .with_ablations(GraphAblations { single_fast_trace: true, ..Default::default() });
        let mut g = SparseGraph::new(cfg).unwrap();
        g.reconnect(&[1, 0]).unwrap();
        for t in 0..2048usize {
            let b = (t & 1) as u8; // alternating 0,1 => raw rate = 0.5, peak-1(alpha=0.5) = 0.75
            g.step(Some(&[b, 1 - b]), Some(0), 0.0, 0.0, true).unwrap();
        }
        assert!((g.obs_mean[0] - 0.5).abs() < 0.03, "obs_mean={}", g.obs_mean[0]);
        assert!((g.trace_mean[0] - 0.75).abs() < 0.03, "trace_mean={}", g.trace_mean[0]);
        // Alternating bit is 100% self-Markov predictable (p01=1, p11=0) => persistence null silences its feedback gate.
        assert_eq!(g.skill_gates()[0], 0.0);
    }
}
