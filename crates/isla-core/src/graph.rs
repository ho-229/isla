//! Domain-agnostic minimal sparse two-phase causal graph (`Stage 1 v2` frozen prereg).
//!
//! Zero knowledge of `(width, height)`, 2D geometry, object labels, or referee flags.
//! Consumes anonymous binary vectors `s_t in {0, 1}^D`, executed efference copies `a_t in 0..A`,
//! realized scalar `utility`/`effort`, and explicit `missing`/`reconnect` markers.

use crate::{ContextState, CoreError};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const DEFAULT_ALPHAS: [f32; 4] = [1.0, 0.25, 0.0625, 0.015_625];
const SINGLE_FAST_ALPHA: [f32; 1] = [0.5];
const ALPHA_BG: f32 = 1.0 / 256.0;
const DEADZONE: f32 = 0.08;
const RAW_EPS: f32 = 1e-3;
const PROB_EPS: f64 = 1e-4;
const BASE_EPS: f32 = 1e-3;
const ALPHA_SKILL: f64 = 1.0 / 256.0;
const SKILL_WARMUP: u64 = 64;
const SKILL_DEADZONE: f64 = 0.005;
const SKILL_RAMP: f64 = 0.045;
const BLOCK_LEN: usize = 24;
const WIN_LEN: usize = 6;
const REC_WARM: u32 = 2;
const ACT_DEADZONE: f32 = 0.15;
const DELTA_SW: f64 = 0.08;
const DELTA_REC: f64 = 0.15;
const W_MAX: f32 = 6.0;
const THETA_MAX: f32 = 2.0;
const BETA: f32 = 0.75;
const ETA_H: f32 = 0.20;
const ETA_O: f32 = 0.20;
const ETA_REC: f32 = 0.35;
const REC_DECAY: f32 = 0.75;
const ETA_THETA: f32 = 0.01;
const ETA_V: f32 = 0.2;
const LAMBDA_IN: f32 = 3e-3;
const LAMBDA_O: f32 = 5e-4;
const GAMMA: f32 = 0.95;

/// Activation path: 1-bit sparse spikes (primary) vs isomorphic sparse scalar (reference).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    #[default]
    SpikingBinary,
    SparseScalar,
}

/// Pre-registered ablation switches (all `false` in the primary arm).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphAblations {
    pub positive_only: bool,
    pub fixed_hidden: bool,
    pub fa_random_fb: bool,
    pub single_fast_trace: bool,
    pub soft_marginal_rollout: bool,
    pub single_slot: bool,
    pub wipe_on_reconnect: bool,
    pub plastic_shared_win: bool,
    pub no_skill_gate: bool,
    pub uncentered_peak: bool,
}

/// Configuration for [`SparseGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphConfig {
    pub input_dim: usize,
    pub num_actions: u16,
    pub hidden_dim: usize,
    pub top_k: usize,
    pub max_slots: usize,
    pub seed: u64,
    pub mode: Mode,
    pub ablations: GraphAblations,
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
        if self.num_actions < 2 {
            return Err(CoreError::InvalidActionCount { actions: self.num_actions });
        }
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
    pub tick: u64,
    pub transition_valid: bool,
    pub action_transition_valid: bool,
    pub block_settled: bool,
    pub context: ContextState,
    pub paused: bool,
    pub num_slots: usize,
    pub active_slot_used: usize,
    pub spikes: u32,
    pub flipped_units: u32,
    pub edge_visits: u32,
    pub predicted_probs: Vec<f32>,
    pub predicted_utility: f32,
}

/// Read-only multi-step prospective query output (`&self` zero mutation guarantee).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphQueryOut {
    pub first_action: u16,
    pub depth: usize,
    pub predicted_utility: f32,
    pub step1_probs: Vec<f32>,
    pub context: ContextState,
    pub slot_used: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ActionHead {
    w_out: Vec<f32>,  // [d * H + j]
    w_skip: Vec<f32>, // [d * F + i]
    bias: Vec<f32>,   // [d]
}

impl ActionHead {
    fn new(d: usize, h: usize, f: usize) -> Self {
        Self { w_out: vec![0.0; d * h], w_skip: vec![0.0; d * f], bias: vec![0.0; d] }
    }
    fn clear(&mut self) { self.w_out.fill(0.0); self.w_skip.fill(0.0); self.bias.fill(0.0); }
    fn scale(&mut self, s: f32) {
        for v in &mut self.w_out { *v *= s; }
        for v in &mut self.w_skip { *v *= s; }
        for v in &mut self.bias { *v *= s; }
    }
    fn predict(&self, d: usize, h: usize, f: usize, ah: &[(usize, f32)], ax: &[(usize, f32)], out: &mut [f32]) -> u32 {
        for (di, dst) in out.iter_mut().enumerate().take(d) {
            let mut logit = self.bias[di];
            let (ro, rs) = (di * h, di * f);
            for &(j, hv) in ah { logit += self.w_out[ro + j] * hv; }
            for &(i, xv) in ax { logit += self.w_skip[rs + i] * xv; }
            *dst = sigmoid(logit);
        }
        (d * (ah.len() + ax.len())) as u32
    }
    fn update(&mut self, h: usize, f: usize, k: usize, eta: f32, nx: f32, ah: &[(usize, f32)], ax: &[(usize, f32)], delta: &[f32]) -> bool {
        let (sh, sx, keep) = (eta / (1.0 + k as f32), eta / nx, 1.0 - LAMBDA_O);
        let mut touched = false;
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
struct ReadoutSlot {
    heads: Vec<ActionHead>,
    writes: u64,
}

impl ReadoutSlot {
    fn new(a: usize, d: usize, h: usize, f: usize) -> Self {
        Self { heads: (0..a).map(|_| ActionHead::new(d, h, f)).collect(), writes: 0 }
    }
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
struct Encoder {
    w_in: Vec<f32>,  // [j * F + i]
    bias: Vec<f32>,  // [j]
    theta: Vec<f32>, // [j]
}

impl Encoder {
    fn preact(&self, h: usize, f: usize, ax: &[(usize, f32)], out: &mut [f32]) -> u32 {
        for (j, dst) in out.iter_mut().enumerate().take(h) {
            let mut acc = self.bias[j];
            let row = j * f;
            for &(i, xv) in ax { acc += self.w_in[row + i] * xv; }
            *dst = acc;
        }
        (h * ax.len()) as u32
    }
    fn select_k(&self, u: &[f32], k: usize, mode: Mode, out: &mut Vec<(usize, f32)>) {
        out.clear();
        let mut best = [(0usize, f32::NEG_INFINITY); 16];
        if k <= best.len() {
            let mut len = 0;
            for (j, &uj) in u.iter().enumerate() {
                let c = (j, uj - self.theta[j]);
                if len < k { best[len] = c; len += 1; }
                else if better(c, best[len - 1]) { best[len - 1] = c; }
                else { continue; }
                let mut p = len - 1;
                while p > 0 && better(best[p], best[p - 1]) { best.swap(p, p - 1); p -= 1; }
            }
            for &(j, sc) in &best[..len] {
                out.push((j, if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(sc) }));
            }
            return;
        }
        let mut scored: Vec<(usize, f32)> = u.iter().enumerate().map(|(j, &uj)| (j, uj - self.theta[j])).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(j, sc) in scored.iter().take(k) {
            out.push((j, if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(sc) }));
        }
    }
    fn apply_contrastive(&mut self, f: usize, nx: f32, ax: &[(usize, f32)], hm: &[(usize, f32)], hp: &[(usize, f32)], pos_only: bool) -> u32 {
        let mut diffs: Vec<(usize, f32)> = Vec::with_capacity(hm.len() + hp.len());
        for &(j, vp) in hp { diffs.push((j, vp)); }
        for &(j, vm) in hm {
            if let Some(e) = diffs.iter_mut().find(|e| e.0 == j) { e.1 -= vm; } else { diffs.push((j, -vm)); }
        }
        let (sw, keep, lo) = (ETA_H / nx, 1.0 - LAMBDA_IN, if pos_only { 0.0 } else { -W_MAX });
        let mut flipped = 0u32;
        for (j, dh) in diffs {
            if dh == 0.0 { continue; }
            flipped += 1;
            self.bias[j] = (self.bias[j] * keep + ETA_H * dh).clamp(-W_MAX, W_MAX);
            let row = j * f;
            // Decay the entire flipped row to prune uncorrelated distractor weights.
            for w in &mut self.w_in[row..row + f] { *w *= keep; }
            for &(i, xv) in ax { self.w_in[row + i] = (self.w_in[row + i] + sw * dh * xv).clamp(lo, W_MAX); }
        }
        flipped
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ValueHead { v0: f32, w_v: Vec<f32>, u_v: Vec<f32> }

impl ValueHead {
    fn new(d: usize, h: usize) -> Self { Self { v0: 0.0, w_v: vec![0.0; d], u_v: vec![0.0; h] } }
    fn predict(&self, obs: &[f32], ah: &[(usize, f32)]) -> f32 {
        let mut acc = self.v0;
        for (d, &v) in obs.iter().enumerate() { if v > RAW_EPS { acc += self.w_v[d] * v; } }
        for &(j, hv) in ah { acc += self.u_v[j] * hv; }
        acc
    }
    fn update(&mut self, obs: &[u8], ah: &[(usize, f32)], target: f32) -> f32 {
        let (mut pred, mut sn2, mut hn2) = (self.v0, 0.0f32, 0.0f32);
        for (d, &b) in obs.iter().enumerate() { if b == 1 { pred += self.w_v[d]; sn2 += 1.0; } }
        for &(j, hv) in ah { pred += self.u_v[j] * hv; hn2 += hv * hv; }
        let err = target - pred;
        if err != 0.0 {
            let st = ETA_V * err / (1.0 + sn2 + hn2);
            self.v0 = (self.v0 + st).clamp(-16.0, 16.0);
            for (d, &b) in obs.iter().enumerate() { if b == 1 { self.w_v[d] = (self.w_v[d] + st).clamp(-16.0, 16.0); } }
            for &(j, hv) in ah { self.u_v[j] = (self.u_v[j] + st * hv).clamp(-16.0, 16.0); }
        }
        pred
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct BlockSnap { encoder: Encoder, trace_mean: Vec<f32>, models: Vec<ReadoutSlot>, recent: ReadoutSlot }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LearnSample { action: u16, active_x: Vec<(usize, f32)>, norm_x: f32, target: Vec<u8> }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LastTx { before: Vec<u8>, action: u16, after: Vec<u8> }

/// Domain-agnostic pure-CPU sparse two-phase causal graph (`Stage 1 v2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparseGraph {
    config: GraphConfig,
    tick: u64,
    missing_ticks: u64,
    reconnect_count: u64,
    has_prev: bool,
    prev_obs: Vec<u8>,
    traces: Vec<f32>,
    trace_mean: Vec<f32>,
    last_tx: Option<LastTx>,

    encoder: Encoder,
    fb_random: Vec<f32>,
    models: Vec<ReadoutSlot>,
    recent: ReadoutSlot,
    recent_blocks: u32,
    l_base: Vec<f64>,
    l_model: Vec<f64>,
    skill_steps: u64,
    value: ValueHead,

    context: ContextState,
    paused: bool,
    pair_wins: Vec<Vec<VecDeque<f64>>>,
    rec_wins: Vec<VecDeque<f64>>,
    pure_new_blocks: VecDeque<Vec<LearnSample>>,

    block_snap: BlockSnap,
    block_count: usize,
    block_weight_sum: f64,
    block_loss_sum: Vec<f64>,
    block_rec_loss_sum: f64,
    learn_buf: Vec<LearnSample>,

    settled_blocks: u64,
    cumulative_effort: f64,
}

impl SparseGraph {
    pub fn new(config: GraphConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let (d, h, f, a) = (config.input_dim, config.hidden_dim, config.feature_dim(), usize::from(config.num_actions));
        let mut rng = SplitMix64(config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
        let w_in: Vec<f32> = (0..h * f)
            .map(|_| { let u = rng.unit(); if config.ablations.positive_only { 0.25 * u } else { 0.5 * u - 0.25 } })
            .collect();
        let fb_random = if config.ablations.fa_random_fb {
            (0..h * d).map(|_| rng.unit() - 0.5).collect()
        } else {
            Vec::new()
        };
        let encoder = Encoder { w_in, bias: vec![0.0; h], theta: vec![0.0; h] };
        let trace_mean = vec![0.0; f];
        let models = vec![ReadoutSlot::new(a, d, h, f)];
        let recent = ReadoutSlot::new(a, d, h, f);
        let block_snap = BlockSnap {
            encoder: encoder.clone(), trace_mean: trace_mean.clone(), models: models.clone(), recent: recent.clone(),
        };
        let ln2 = 2.0f64.ln();
        Ok(Self {
            config, tick: 0, missing_ticks: 0, reconnect_count: 0, has_prev: false,
            prev_obs: vec![0; d], traces: vec![0.0; f], trace_mean, last_tx: None,
            encoder, fb_random, models, recent, recent_blocks: 0,
            l_base: vec![ln2; d], l_model: vec![ln2; d], skill_steps: 0,
            value: ValueHead::new(d, h),
            context: ContextState::ProvisionalInitial, paused: false,
            pair_wins: vec![vec![VecDeque::with_capacity(WIN_LEN)]],
            rec_wins: vec![VecDeque::with_capacity(WIN_LEN)],
            pure_new_blocks: VecDeque::with_capacity(2),
            block_snap, block_count: 0, block_weight_sum: 0.0, block_loss_sum: vec![0.0],
            block_rec_loss_sum: 0.0, learn_buf: Vec::with_capacity(BLOCK_LEN),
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
    pub fn slot_weights_bytes(&self, slot: usize) -> Option<Vec<u8>> {
        self.models.get(slot).and_then(|s| serde_json::to_vec(s).ok())
    }
    pub fn skill_gates(&self) -> Vec<f32> {
        (0..self.config.input_dim).map(|d| self.skill_gate(d)).collect()
    }
    pub fn sensory_context_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(
            (&self.traces, &self.trace_mean, &self.encoder, &self.models, &self.recent, self.recent_blocks),
            (&self.l_base, &self.l_model, self.skill_steps, self.context, self.paused),
            (&self.pair_wins, &self.rec_wins, &self.pure_new_blocks),
            (self.block_count, self.block_weight_sum, &self.block_loss_sum, self.block_rec_loss_sum, &self.learn_buf),
        )).map_err(|e| CoreError::Serialization(e.to_string()))
    }

    /// Explicit missing / censored tick: clear transient traces only, preserve slow baselines/windows.
    pub fn missing(&mut self) {
        self.traces.fill(0.0);
        self.has_prev = false;
        self.last_tx = None;
        self.missing_ticks += 1;
    }

    /// Real apparatus disconnect. Preserves slow `trace_mean`, `recent`, and settled `rec_wins`
    /// (unless `wipe_on_reconnect` ablation is set).
    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> {
        self.validate_obs(opening)?;
        let d = self.config.input_dim;
        for lv in 0..self.config.alphas().len() {
            for i in 0..d { self.traces[lv * d + i] = f32::from(opening[i]); }
        }
        self.prev_obs.copy_from_slice(opening);
        self.has_prev = true;
        self.last_tx = None;
        self.reconnect_count += 1;
        self.reset_block();
        for row in &mut self.pair_wins { for w in row { w.clear(); } }
        if self.models.len() > 1 { self.context = ContextState::Unknown; }
        if self.config.ablations.wipe_on_reconnect {
            self.recent.clear();
            self.recent_blocks = 0;
            for w in &mut self.rec_wins { w.clear(); }
            self.pure_new_blocks.clear();
        }
        self.refresh_snap();
        Ok(())
    }

    /// Advance one legal sensory tick. Validation failures never mutate state.
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, utility: f32, effort: f32, learn: bool) -> Result<GraphStepOut, CoreError> {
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
                active_slot_used: self.readout_slot(), spikes: 0, flipped_units: 0, edge_visits: 0,
                predicted_probs: vec![0.5; d], predicted_utility: 0.0,
            });
        };

        self.cumulative_effort += f64::from(effort);
        let tv = self.has_prev;
        let atv = tv && prev_action.is_some();
        let active_slot = self.readout_slot();
        let mut pred_probs = vec![0.5f32; d];
        let (mut spikes, mut flipped, mut visits, mut settled) = (0u32, 0u32, 0u32, false);

        if let (true, Some(a)) = (tv, prev_action) {
            let mut ax = Vec::with_capacity(f);
            let nx = collect_features(&self.traces, &self.trace_mean, self.config.ablations.uncentered_peak, &mut ax);
            let mut u_minus = vec![0.0f32; h];
            visits += self.encoder.preact(h, f, &ax, &mut u_minus);
            let mut h_minus = Vec::with_capacity(self.config.top_k);
            self.encoder.select_k(&u_minus, self.config.top_k, self.config.mode, &mut h_minus);
            spikes += h_minus.len() as u32;
            visits += self.models[active_slot].predict(a, d, h, f, &h_minus, &ax, &mut pred_probs);

            let is_dup = self.last_tx.as_ref().is_some_and(|p| p.action == a && p.before == self.prev_obs && p.after == s_curr);
            self.last_tx = Some(LastTx { before: self.prev_obs.clone(), action: a, after: s_curr.to_vec() });

            if learn {
                // Strictly prequential per-bit predictability EMAs using pre-update pred_probs.
                for i in 0..d {
                    let p_base = self.trace_mean[i].clamp(BASE_EPS, 1.0 - BASE_EPS);
                    self.l_base[i] += ALPHA_SKILL * (bce(s_curr[i], p_base) - self.l_base[i]);
                    self.l_model[i] += ALPHA_SKILL * (bce(s_curr[i], pred_probs[i]) - self.l_model[i]);
                }
                self.skill_steps += 1;

                if let Some(m) = self.writable_slot() {
                    let mut delta = vec![0.0f32; d];
                    let (mut any_delta, mut any_fb) = (false, false);
                    for i in 0..d {
                        let dd = f32::from(s_curr[i]) - pred_probs[i];
                        delta[i] = dd;
                        if dd != 0.0 {
                            any_delta = true;
                            if self.skill_gate(i) > 0.0 { any_fb = true; }
                        }
                    }
                    let enc_plastic = self.models.len() == 1 || self.config.ablations.plastic_shared_win;
                    if any_fb && enc_plastic && !self.config.ablations.fixed_hidden {
                        let mut u_plus = u_minus.clone();
                        for (di, &dd) in delta.iter().enumerate() {
                            let gd = self.skill_gate(di);
                            if dd == 0.0 || gd == 0.0 { continue; }
                            let sc = BETA * gd * dd;
                            if self.config.ablations.fa_random_fb {
                                for (j, up) in u_plus.iter_mut().enumerate() { *up += sc * self.fb_random[j * d + di]; }
                            } else {
                                let row = &self.models[m].heads[usize::from(a)].w_out[di * h..(di + 1) * h];
                                for (up, &w) in u_plus.iter_mut().zip(row) { *up += sc * w; }
                            }
                        }
                        let mut h_plus = Vec::with_capacity(self.config.top_k);
                        self.encoder.select_k(&u_plus, self.config.top_k, self.config.mode, &mut h_plus);
                        flipped = self.encoder.apply_contrastive(f, nx, &ax, &h_minus, &h_plus, self.config.ablations.positive_only);
                    }
                    if any_delta {
                        self.models[m].update(a, h, f, self.config.top_k, ETA_O, nx, &h_minus, &ax, &delta);
                    }
                    if enc_plastic {
                        let rho = self.config.top_k as f32 / h as f32;
                        let mut hd = vec![0.0f32; h];
                        for &(j, hv) in &h_minus { hd[j] = hv; }
                        for j in 0..h {
                            self.encoder.theta[j] = (self.encoder.theta[j] + ETA_THETA * (hd[j] - rho)).clamp(-THETA_MAX, THETA_MAX);
                        }
                    }
                }
            }

            if !is_dup && self.config.effective_max_slots() > 1 {
                self.record_block_tx(a, s_curr, &ax, nx, learn);
                if self.block_count >= BLOCK_LEN {
                    self.settle_block();
                    settled = true;
                }
            }
        } else {
            self.last_tx = None;
        }

        // Advance peak-1 traces; update slow channel baselines ONLY when learn == true.
        for (lv, &alpha) in self.config.alphas().iter().enumerate() {
            let (decay, base) = (1.0 - alpha, lv * d);
            for i in 0..d {
                let sv = f32::from(s_curr[i]);
                let prev = if tv { decay * self.traces[base + i] } else { 0.0 };
                let r = prev.max(sv);
                self.traces[base + i] = r;
                if learn { self.trace_mean[base + i] += ALPHA_BG * (r - self.trace_mean[base + i]); }
            }
        }
        self.prev_obs.copy_from_slice(s_curr);
        self.has_prev = true;

        // Decoupled utility readout on instantaneous [s_curr, 0, ...] (zero effect on sensory/context).
        let h_obs = self.encode_instant_obs(s_curr);
        let predicted_utility = if learn {
            self.value.update(s_curr, &h_obs, utility)
        } else {
            let of: Vec<f32> = s_curr.iter().map(|&b| f32::from(b)).collect();
            self.value.predict(&of, &h_obs)
        };

        Ok(GraphStepOut {
            tick: self.tick, transition_valid: tv, action_transition_valid: atv, block_settled: settled,
            context: self.context, paused: self.paused, num_slots: self.models.len(),
            active_slot_used: active_slot, spikes, flipped_units: flipped, edge_visits: visits,
            predicted_probs: pred_probs, predicted_utility,
        })
    }

    /// Strictly read-only K-step prospective rollout (`&self` zero mutation guarantee).
    pub fn query_depth(&self, first_action: u16, depth: usize) -> Result<GraphQueryOut, CoreError> {
        if first_action >= self.config.num_actions {
            return Err(CoreError::InvalidAction { action: first_action, num_actions: self.config.num_actions });
        }
        if depth == 0 { return Err(CoreError::InvalidHoldLength); }
        let slot = self.readout_slot();
        let (step1_probs, predicted_utility) = self.rollout(&self.traces, first_action, depth, slot);
        Ok(GraphQueryOut { first_action, depth, predicted_utility, step1_probs, context: self.context, slot_used: slot })
    }

    /// Read-only 1-step sensory prediction for a specific slot.
    pub fn predict_slot(&self, slot: usize, action: u16) -> Result<Vec<f32>, CoreError> {
        if action >= self.config.num_actions {
            return Err(CoreError::InvalidAction { action, num_actions: self.config.num_actions });
        }
        let s = self.models.get(slot).ok_or(CoreError::InvalidAction { action: slot as u16, num_actions: self.models.len() as u16 })?;
        let (d, h, f) = (self.config.input_dim, self.config.hidden_dim, self.config.feature_dim());
        let mut ax = Vec::with_capacity(f);
        collect_features(&self.traces, &self.trace_mean, self.config.ablations.uncentered_peak, &mut ax);
        let (mut u, mut hm, mut out) = (vec![0.0; h], Vec::with_capacity(self.config.top_k), vec![0.0; d]);
        self.encoder.preact(h, f, &ax, &mut u);
        self.encoder.select_k(&u, self.config.top_k, self.config.mode, &mut hm);
        s.predict(action, d, h, f, &hm, &ax, &mut out);
        Ok(out)
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string()))
    }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let g: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        g.config.validate()?;
        if g.prev_obs.len() != g.config.input_dim {
            return Err(CoreError::LengthMismatch { expected: g.config.input_dim, got: g.prev_obs.len() });
        }
        Ok(g)
    }

    fn skill_gate(&self, d: usize) -> f32 {
        if self.config.ablations.no_skill_gate { return 1.0; }
        if self.skill_steps < SKILL_WARMUP { return 0.0; }
        let rel = (self.l_base[d] - self.l_model[d]) / self.l_base[d].max(0.01);
        ((rel - SKILL_DEADZONE) / SKILL_RAMP).clamp(0.0, 1.0) as f32
    }
    fn validate_obs(&self, obs: &[u8]) -> Result<(), CoreError> {
        if obs.len() != self.config.input_dim {
            return Err(CoreError::LengthMismatch { expected: self.config.input_dim, got: obs.len() });
        }
        for (index, &value) in obs.iter().enumerate() {
            if value > 1 { return Err(CoreError::NonBinaryCell { index, value }); }
        }
        Ok(())
    }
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
    fn encode_instant_obs(&self, obs: &[u8]) -> Vec<(usize, f32)> {
        let ox: Vec<(usize, f32)> = obs.iter().enumerate().filter(|&(_, &b)| b == 1).map(|(i, _)| (i, 1.0)).collect();
        let (mut u, mut ho) = (vec![0.0; self.config.hidden_dim], Vec::with_capacity(self.config.top_k));
        self.encoder.preact(self.config.hidden_dim, self.config.feature_dim(), &ox, &mut u);
        self.encoder.select_k(&u, self.config.top_k, self.config.mode, &mut ho);
        ho
    }
    fn rollout(&self, traces: &[f32], act: u16, depth: usize, slot: usize) -> (Vec<f32>, f32) {
        let (d, h, f) = (self.config.input_dim, self.config.hidden_dim, self.config.feature_dim());
        let mut ax = Vec::with_capacity(f);
        collect_features(traces, &self.trace_mean, self.config.ablations.uncentered_peak, &mut ax);
        let (mut u, mut hm, mut probs) = (vec![0.0; h], Vec::with_capacity(self.config.top_k), vec![0.0; d]);
        self.encoder.preact(h, f, &ax, &mut u);
        self.encoder.select_k(&u, self.config.top_k, self.config.mode, &mut hm);
        self.models[slot].predict(act, d, h, f, &hm, &ax, &mut probs);

        let next_obs: Vec<f32> = if self.config.ablations.soft_marginal_rollout {
            probs.clone()
        } else {
            probs.iter().map(|&p| if p >= 0.5 { 1.0 } else { 0.0 }).collect()
        };
        let ox: Vec<(usize, f32)> = next_obs.iter().enumerate().filter(|&(_, &v)| v > RAW_EPS).map(|(i, &v)| (i, v)).collect();
        let (mut uo, mut ho) = (vec![0.0; h], Vec::with_capacity(self.config.top_k));
        self.encoder.preact(h, f, &ox, &mut uo);
        self.encoder.select_k(&uo, self.config.top_k, self.config.mode, &mut ho);
        let imm = self.value.predict(&next_obs, &ho);
        if depth <= 1 { return (probs, imm); }

        let mut next_tr = vec![0.0f32; f];
        for (lv, &alpha) in self.config.alphas().iter().enumerate() {
            let (decay, base) = (1.0 - alpha, lv * d);
            for i in 0..d { next_tr[base + i] = (decay * traces[base + i]).max(next_obs[i]); }
        }
        let best_fut = (0..self.config.num_actions)
            .map(|an| self.rollout(&next_tr, an, depth - 1, slot).1)
            .fold(f32::NEG_INFINITY, f32::max);
        (probs, imm + GAMMA * best_fut)
    }

    fn record_block_tx(&mut self, executed: u16, target: &[u8], ax_exec: &[(usize, f32)], nx_exec: f32, learn: bool) {
        let (d, h, f) = (self.config.input_dim, self.config.hidden_dim, self.config.feature_dim());
        let m_cnt = self.block_snap.models.len();
        let tot_p = m_cnt + 1;
        // Encode ONCE under pre-block frozen encoder & baseline (shared across all actions).
        let mut ax = Vec::with_capacity(f);
        collect_features(&self.traces, &self.block_snap.trace_mean, self.config.ablations.uncentered_peak, &mut ax);
        let (mut u, mut hm, mut probs) = (vec![0.0; h], Vec::with_capacity(self.config.top_k), vec![0.0; d]);
        self.block_snap.encoder.preact(h, f, &ax, &mut u);
        self.block_snap.encoder.select_k(&u, self.config.top_k, self.config.mode, &mut hm);

        let (mut min_p, mut max_p, mut exec_p) = (vec![f32::INFINITY; tot_p * d], vec![f32::NEG_INFINITY; tot_p * d], vec![0.0; tot_p * d]);
        for a in 0..self.config.num_actions {
            let is_ex = a == executed;
            for p in 0..tot_p {
                let slot = if p < m_cnt { &self.block_snap.models[p] } else { &self.block_snap.recent };
                slot.predict(a, d, h, f, &hm, &ax, &mut probs);
                let base = p * d;
                for i in 0..d {
                    let pv = probs[i];
                    if pv < min_p[base + i] { min_p[base + i] = pv; }
                    if pv > max_p[base + i] { max_p[base + i] = pv; }
                    if is_ex { exec_p[base + i] = pv; }
                }
            }
        }
        let mut w_act = vec![0.0f64; d];
        let mut w_sum = 0.0f64;
        for i in 0..d {
            let g = (0..tot_p).map(|p| max_p[p * d + i] - min_p[p * d + i]).fold(0.0f32, f32::max);
            let w = f64::from((g - ACT_DEADZONE).max(0.0));
            w_act[i] = w;
            w_sum += w;
        }
        if w_sum > 0.0 {
            let denom = w_sum.max(1e-3);
            self.block_weight_sum += 1.0;
            for p in 0..tot_p {
                let base = p * d;
                let loss: f64 = (0..d).filter(|&i| w_act[i] > 0.0).map(|i| w_act[i] * bce(target[i], exec_p[base + i])).sum();
                if p < m_cnt { self.block_loss_sum[p] += loss / denom; } else { self.block_rec_loss_sum += loss / denom; }
            }
        }
        if learn {
            self.learn_buf.push(LearnSample { action: executed, active_x: ax_exec.to_vec(), norm_x: nx_exec, target: target.to_vec() });
        }
        self.block_count += 1;
    }

    fn settle_block(&mut self) {
        self.settled_blocks += 1;
        let m_cnt = self.models.len();
        let mut recruited = false;
        if self.block_weight_sum > 0.0 {
            let inv = 1.0 / self.block_weight_sum;
            let mean_m: Vec<f64> = self.block_loss_sum.iter().map(|&s| s * inv).collect();
            let mean_rec = self.block_rec_loss_sum * inv;
            for p in 0..m_cnt {
                for q in 0..m_cnt { if p != q { push_cap(&mut self.pair_wins[p][q], mean_m[q] - mean_m[p], WIN_LEN); } }
            }
            if self.recent_blocks >= REC_WARM {
                let mut all_pos = true;
                for m in 0..m_cnt {
                    let b = mean_m[m] - mean_rec;
                    push_cap(&mut self.rec_wins[m], b, WIN_LEN);
                    if b <= 0.0 { all_pos = false; }
                }
                if all_pos && !self.learn_buf.is_empty() { push_cap(&mut self.pure_new_blocks, self.learn_buf.clone(), 2); }
            }
            if !self.learn_buf.is_empty()
                && m_cnt < self.config.effective_max_slots()
                && self.recent_blocks >= REC_WARM
                && (0..m_cnt).all(|m| passes_recruit(&self.rec_wins[m], DELTA_REC))
                && !self.pure_new_blocks.is_empty()
            {
                self.recruit_slot();
                recruited = true;
            } else {
                self.step_context_gate();
            }
        }
        if !recruited && !self.learn_buf.is_empty() {
            let samples = std::mem::take(&mut self.learn_buf);
            self.recent.scale(REC_DECAY);
            fit_samples(&self.encoder, &self.config, &mut self.recent, &samples, ETA_REC);
            self.recent_blocks = self.recent_blocks.saturating_add(1);
        }
        self.reset_block();
        self.refresh_snap();
    }

    fn step_context_gate(&mut self) {
        let m_cnt = self.models.len();
        if m_cnt == 1 {
            if self.refutes(0) { self.paused = true; }
            else if self.paused && self.recent_blocks >= REC_WARM && self.rec_wins[0].len() >= 2
                && self.rec_wins[0].iter().rev().take(2).all(|&v| v <= 0.0) { self.paused = false; }
            return;
        }
        match self.context {
            ContextState::Unknown => {
                if let Some((best, sec)) = self.best_slots()
                    && passes_confirm(&self.pair_wins[best][sec], DELTA_SW) && !self.refutes(best)
                {
                    self.context = ContextState::Confirmed(best as u16);
                    self.paused = false;
                }
            }
            ContextState::ProvisionalInitial | ContextState::Provisional(_) | ContextState::Confirmed(_) => {
                let cur = match self.context {
                    ContextState::ProvisionalInitial => 0,
                    ContextState::Provisional(m) | ContextState::Confirmed(m) => usize::from(m),
                    ContextState::Unknown => unreachable!(),
                };
                if let Some((best, _)) = self.best_slots()
                    && best != cur && passes_switch(&self.pair_wins[best][cur], DELTA_SW) && !self.refutes(best)
                {
                    self.context = ContextState::Confirmed(best as u16);
                    self.paused = false;
                    return;
                }
                if self.refutes(cur) {
                    let rec_m = win_stats(&self.rec_wins[cur]).2;
                    let min_mg = (0..m_cnt).filter(|&j| j != cur).map(|j| win_stats(&self.pair_wins[cur][j]).2).fold(f64::INFINITY, f64::min);
                    if !min_mg.is_finite() || rec_m >= 0.5 * min_mg.max(0.0) { self.context = ContextState::Unknown; }
                }
            }
        }
    }

    fn recruit_slot(&mut self) {
        let mut slot = ReadoutSlot::new(usize::from(self.config.num_actions), self.config.input_dim, self.config.hidden_dim, self.config.feature_dim());
        for blk in &self.pure_new_blocks { fit_samples(&self.encoder, &self.config, &mut slot, blk, ETA_REC); }
        let idx = self.models.len();
        self.models.push(slot);
        let mn = self.models.len();
        self.pair_wins = vec![vec![VecDeque::with_capacity(WIN_LEN); mn]; mn];
        self.rec_wins = vec![VecDeque::with_capacity(WIN_LEN); mn];
        self.pure_new_blocks.clear();
        self.recent.clear();
        self.recent_blocks = 0;
        self.paused = false;
        self.context = ContextState::Confirmed(idx as u16);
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
        self.block_count = 0;
        self.block_weight_sum = 0.0;
        self.block_loss_sum.clear();
        self.block_loss_sum.resize(self.models.len(), 0.0);
        self.block_rec_loss_sum = 0.0;
        self.learn_buf.clear();
    }
    fn refresh_snap(&mut self) {
        self.block_snap = BlockSnap {
            encoder: self.encoder.clone(), trace_mean: self.trace_mean.clone(),
            models: self.models.clone(), recent: self.recent.clone(),
        };
    }
}

fn fit_samples(enc: &Encoder, cfg: &GraphConfig, slot: &mut ReadoutSlot, samples: &[LearnSample], eta: f32) {
    let (d, h, f) = (cfg.input_dim, cfg.hidden_dim, cfg.feature_dim());
    let (mut u, mut hm, mut pr, mut dl) = (vec![0.0; h], Vec::with_capacity(cfg.top_k), vec![0.0; d], vec![0.0; d]);
    for s in samples {
        enc.preact(h, f, &s.active_x, &mut u);
        enc.select_k(&u, cfg.top_k, cfg.mode, &mut hm);
        slot.predict(s.action, d, h, f, &hm, &s.active_x, &mut pr);
        for i in 0..d { dl[i] = f32::from(s.target[i]) - pr[i]; }
        slot.update(s.action, h, f, cfg.top_k, eta, s.norm_x, &hm, &s.active_x, &dl);
    }
}

fn collect_features(traces: &[f32], mean: &[f32], uncentered: bool, out: &mut Vec<(usize, f32)>) -> f32 {
    out.clear();
    let mut n2 = 0.0f32;
    if uncentered {
        for (i, &r) in traces.iter().enumerate() {
            if r > RAW_EPS { out.push((i, r)); n2 += r * r; }
        }
    } else {
        for (i, (&r, &m)) in traces.iter().zip(mean).enumerate() {
            let q = r - m;
            if q.abs() >= DEADZONE { out.push((i, q)); n2 += q * q; }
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
    let se = (var / ((k - 1) * k) as f64).sqrt();
    (k, kp, mean, mean / (se + 1e-9))
}
fn passes_confirm(b: &VecDeque<f64>, d: f64) -> bool {
    let (k, kp, m, r) = win_stats(b);
    k >= 2 && m >= d && if k == 2 { kp == 2 } else { kp * 4 >= k * 3 && r >= 2.0 }
}
fn passes_switch(b: &VecDeque<f64>, d: f64) -> bool {
    let (k, kp, m, r) = win_stats(b);
    k >= 3 && kp * 4 >= k * 3 && m >= d && r >= 2.5
}
fn passes_recruit(b: &VecDeque<f64>, d: f64) -> bool {
    let (k, kp, m, r) = win_stats(b);
    k >= 4 && m >= d && r >= 3.0 && if k == 4 { kp == 4 } else { kp * 5 >= k * 4 }
}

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
        let mut g = SparseGraph::new(GraphConfig::new(4, 2, 2440, Mode::SpikingBinary)).unwrap();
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
        let mut a = SparseGraph::new(GraphConfig::new(6, 2, 2441, Mode::SpikingBinary)).unwrap();
        a.reconnect(&[1, 0, 0, 0, 0, 0]).unwrap();
        let mut prev = None;
        for t in 0..39usize {
            let mut obs = [0u8; 6];
            obs[t % 4] = 1;
            obs[4 + (t / 7) % 2] = 1;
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
        assert_eq!(a, b);
        for t in 39..130usize {
            if t == 83 {
                let re = [0, 1, 0, 0, 1, 0];
                a.reconnect(&re).unwrap();
                b.reconnect(&re).unwrap();
                prev = None;
            }
            let mut obs = [0u8; 6];
            obs[(t * 3) % 4] = 1;
            obs[4 + (t / 5) % 2] = 1;
            let miss = t == 61;
            let inp = if miss { None } else { Some(obs.as_slice()) };
            assert_eq!(
                a.step(inp, prev, if t % 11 == 0 { -1.0 } else { 0.0 }, 0.0, t % 3 != 0).unwrap(),
                b.step(inp, prev, if t % 11 == 0 { -1.0 } else { 0.0 }, 0.0, t % 3 != 0).unwrap()
            );
            prev = if miss { None } else { Some(((t + 1) % 2) as u16) };
        }
        assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());
    }

    #[test]
    fn mixed_frozen_and_learn_ticks_do_not_leak_and_frozen_preserves_baselines() {
        let mut g = SparseGraph::new(GraphConfig::new(4, 2, 2442, Mode::SpikingBinary)).unwrap();
        g.reconnect(&[1, 0, 0, 0]).unwrap();
        let (s0, e0, m0) = (g.slot_weights_bytes(0).unwrap(), g.encoder.clone(), g.trace_mean.clone());
        for t in 0..14usize {
            let mut obs = [0u8; 4]; obs[(t + 1) % 4] = 1;
            g.step(Some(&obs), Some((t % 2) as u16), 1.0, 0.2, false).unwrap();
        }
        assert_eq!(g.slot_write_count(0), Some(0));
        assert_eq!(g.slot_weights_bytes(0).unwrap(), s0);
        assert_eq!(g.encoder, e0);
        assert_eq!(g.trace_mean, m0);
        assert_eq!(g.skill_steps, 0);
        assert_eq!(g.learn_buf.len(), 0);

        for t in 14..(BLOCK_LEN - 1) {
            let mut obs = [0u8; 4]; obs[(t + 1) % 4] = 1;
            g.step(Some(&obs), Some((t % 2) as u16), 0.0, 0.0, true).unwrap();
        }
        assert_eq!(g.learn_buf.len(), BLOCK_LEN - 15);
        let before_last = g.slot_weights_bytes(0).unwrap();
        let out = g.step(Some(&[1, 0, 0, 0]), Some(1), 0.0, 0.0, false).unwrap();
        assert!(out.block_settled);
        assert_eq!(g.slot_weights_bytes(0).unwrap(), before_last);
        assert_eq!(g.recent_blocks, 1);

        let (ss, sr, sm, sk) = (g.slot_weights_bytes(0).unwrap(), g.recent.clone(), g.trace_mean.clone(), g.skill_steps);
        for t in 0..BLOCK_LEN {
            let mut obs = [0u8; 4]; obs[(t + 1) % 4] = 1;
            g.step(Some(&obs), Some((t % 2) as u16), -1.0, 0.5, false).unwrap();
        }
        assert_eq!(g.slot_weights_bytes(0).unwrap(), ss);
        assert_eq!(g.recent, sr);
        assert_eq!(g.trace_mean, sm);
        assert_eq!(g.skill_steps, sk);
    }

    #[test]
    fn utility_and_effort_flips_never_affect_sensory_or_context_state() {
        let cfg = GraphConfig::new(5, 2, 2443, Mode::SpikingBinary);
        let (mut g1, mut g2) = (SparseGraph::new(cfg).unwrap(), SparseGraph::new(cfg).unwrap());
        g1.reconnect(&[1, 0, 0, 0, 0]).unwrap();
        g2.reconnect(&[1, 0, 0, 0, 0]).unwrap();
        for t in 0..96usize {
            let mut obs = [0u8; 5]; obs[(t + 1) % 5] = 1;
            let a = Some((t % 2) as u16);
            let o1 = g1.step(Some(&obs), a, if t % 3 == 0 { 1.0 } else { -1.0 }, 0.0, true).unwrap();
            let o2 = g2.step(Some(&obs), a, if t % 3 == 0 { -1.0 } else { 1.0 }, 0.75, true).unwrap();
            assert_eq!((o1.predicted_probs, o1.context, o1.paused), (o2.predicted_probs, o2.context, o2.paused));
        }
        assert_eq!(g1.sensory_context_bytes().unwrap(), g2.sensory_context_bytes().unwrap());
    }

    #[test]
    fn equal_plus_minus_performs_exact_zero_encoder_write() {
        let mut g = SparseGraph::new(GraphConfig::new(4, 2, 2444, Mode::SpikingBinary)).unwrap();
        let before = g.encoder.clone();
        let hm = vec![(0, 1.0), (2, 1.0)];
        let ax = vec![(0, 0.5), (1, -0.5)];
        assert_eq!(g.encoder.apply_contrastive(g.config.feature_dim(), 1.5, &ax, &hm, &hm, false), 0);
        assert_eq!(g.encoder, before);
    }
}
