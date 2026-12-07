//! Domain-agnostic minimal sparse two-phase causal graph (`Stage 1` frozen prereg v1).
//!
//! Boundary invariant: this module has ZERO knowledge of `(width, height)`, 2D geometry,
//! object labels, referee flags, or simulator internals. It consumes only anonymous binary
//! sensory vectors `s_t in {0, 1}^D`, executed efference copies `a_t in 0..A`, realized
//! scalar `utility`/`effort`, and explicit `missing`/`reconnect` markers.

use crate::{ContextState, CoreError};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const DEFAULT_ALPHAS: [f32; 4] = [1.0, 0.25, 0.0625, 0.015_625];
const SINGLE_FAST_ALPHA: [f32; 1] = [0.5];
const ACTIVE_EPS: f32 = 1e-3;
const PROB_EPS: f64 = 1e-4;
const BLOCK_LEN: usize = 32;
const WIN_LEN: usize = 6;
const REC_WARM: u32 = 2;
const ACT_DEADZONE: f32 = 0.15;
const DELTA_SW: f64 = 0.08;
const DELTA_REC: f64 = 0.15;
const W_MAX: f32 = 4.0;
const THETA_MAX: f32 = 2.0;
const BETA: f32 = 1.5;
const ETA_H: f32 = 0.05;
const ETA_O: f32 = 0.15;
const ETA_REC: f32 = 0.25;
const ETA_THETA: f32 = 0.01;
const ETA_V: f32 = 0.2;
const WEIGHT_DECAY: f32 = 1e-4;
const GAMMA: f32 = 0.95;

/// Activation path: 1-bit sparse spikes (primary line) vs isomorphic sparse scalar (reference).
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
        Self {
            input_dim,
            num_actions,
            hidden_dim: 64,
            top_k: 8,
            max_slots: 8,
            seed,
            mode,
            ablations: GraphAblations::default(),
        }
    }

    pub fn with_ablations(mut self, ablations: GraphAblations) -> Self {
        self.ablations = ablations;
        if ablations.single_slot {
            self.max_slots = 1;
        }
        self
    }

    pub fn effective_max_slots(&self) -> usize {
        if self.ablations.single_slot { 1 } else { self.max_slots }
    }

    pub fn alphas(&self) -> &'static [f32] {
        if self.ablations.single_fast_trace {
            &SINGLE_FAST_ALPHA
        } else {
            &DEFAULT_ALPHAS
        }
    }

    pub fn feature_dim(&self) -> usize {
        self.alphas().len() * self.input_dim + usize::from(self.num_actions)
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.input_dim == 0 || self.input_dim > usize::from(u16::MAX) {
            return Err(CoreError::InvalidDimensions { width: self.input_dim as u16, height: 1 });
        }
        if self.num_actions < 2 {
            return Err(CoreError::InvalidActionCount { actions: self.num_actions });
        }
        if self.hidden_dim == 0 || self.top_k == 0 || self.top_k > self.hidden_dim {
            return Err(CoreError::InvalidDimensions {
                width: self.hidden_dim as u16,
                height: self.top_k as u16,
            });
        }
        if self.effective_max_slots() == 0 {
            return Err(CoreError::InvalidHoldLength);
        }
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
struct ReadoutSlot {
    /// `[d * hidden + j]`
    w_out: Vec<f32>,
    /// `[d * feat + i]`
    w_skip: Vec<f32>,
    /// `[d]`
    bias: Vec<f32>,
    writes: u64,
}

impl ReadoutSlot {
    fn new(d: usize, h: usize, f: usize) -> Self {
        Self { w_out: vec![0.0; d * h], w_skip: vec![0.0; d * f], bias: vec![0.0; d], writes: 0 }
    }

    fn clear(&mut self) {
        self.w_out.fill(0.0);
        self.w_skip.fill(0.0);
        self.bias.fill(0.0);
        self.writes = 0;
    }

    fn predict_into(
        &self,
        d_dim: usize,
        h_dim: usize,
        f_dim: usize,
        active_h: &[(usize, f32)],
        active_x: &[(usize, f32)],
        out: &mut [f32],
    ) -> u32 {
        let mut visits = 0u32;
        for (d, dst) in out.iter_mut().enumerate().take(d_dim) {
            let mut logit = self.bias[d];
            let ro = d * h_dim;
            for &(j, hv) in active_h {
                logit += self.w_out[ro + j] * hv;
            }
            let rs = d * f_dim;
            for &(i, xv) in active_x {
                logit += self.w_skip[rs + i] * xv;
            }
            visits += (active_h.len() + active_x.len()) as u32;
            *dst = sigmoid_f32(logit);
        }
        visits
    }

    fn update_from_delta(
        &mut self,
        h_dim: usize,
        f_dim: usize,
        top_k: usize,
        eta: f32,
        norm_x: f32,
        active_h: &[(usize, f32)],
        active_x: &[(usize, f32)],
        delta: &[f32],
    ) {
        let step_h = eta / (1.0 + top_k as f32);
        let step_x = eta / norm_x;
        let keep = 1.0 - WEIGHT_DECAY;
        let mut touched = false;
        for (d, &dd) in delta.iter().enumerate() {
            if dd == 0.0 {
                continue;
            }
            touched = true;
            self.bias[d] = (self.bias[d] * keep + eta * dd).clamp(-W_MAX, W_MAX);
            let ro = d * h_dim;
            for &(j, hv) in active_h {
                let idx = ro + j;
                self.w_out[idx] = (self.w_out[idx] * keep + step_h * dd * hv).clamp(-W_MAX, W_MAX);
            }
            let rs = d * f_dim;
            for &(i, xv) in active_x {
                let idx = rs + i;
                self.w_skip[idx] =
                    (self.w_skip[idx] * keep + step_x * dd * xv).clamp(-W_MAX, W_MAX);
            }
        }
        if touched {
            self.writes += 1;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SharedEncoder {
    /// `[j * feat + i]`
    w_in: Vec<f32>,
    /// `[j]`
    bias: Vec<f32>,
    /// Homeostatic threshold `[j]`
    theta: Vec<f32>,
}

impl SharedEncoder {
    fn preact(&self, h_dim: usize, f_dim: usize, active_x: &[(usize, f32)], out: &mut [f32]) -> u32 {
        for (j, dst) in out.iter_mut().enumerate().take(h_dim) {
            let mut acc = self.bias[j];
            let row = j * f_dim;
            for &(i, xv) in active_x {
                acc += self.w_in[row + i] * xv;
            }
            *dst = acc;
        }
        (h_dim * active_x.len()) as u32
    }

    fn select_k(&self, u: &[f32], top_k: usize, mode: Mode, out: &mut Vec<(usize, f32)>) {
        out.clear();
        let mut best: [(usize, f32); 16] = [(0, f32::NEG_INFINITY); 16];
        if top_k <= best.len() {
            let mut len = 0usize;
            for (j, &uj) in u.iter().enumerate() {
                let score = uj - self.theta[j];
                if len < top_k {
                    best[len] = (j, score);
                    len += 1;
                    // Keep ascending by rank? Insertion-sort descending by (score, Reverse(j)).
                    let mut p = len - 1;
                    while p > 0 && better(best[p], best[p - 1]) {
                        best.swap(p, p - 1);
                        p -= 1;
                    }
                } else if better((j, score), best[len - 1]) {
                    best[len - 1] = (j, score);
                    let mut p = len - 1;
                    while p > 0 && better(best[p], best[p - 1]) {
                        best.swap(p, p - 1);
                        p -= 1;
                    }
                }
            }
            for &(j, score) in best.iter().take(len) {
                let val = match mode {
                    Mode::SpikingBinary => 1.0,
                    Mode::SparseScalar => sigmoid_f32(score),
                };
                out.push((j, val));
            }
            return;
        }
        let mut scored: Vec<(usize, f32)> =
            u.iter().enumerate().map(|(j, &uj)| (j, uj - self.theta[j])).collect();
        scored.sort_by(|a, b| cmp_desc(*a, *b));
        for &(j, score) in scored.iter().take(top_k) {
            let val = match mode {
                Mode::SpikingBinary => 1.0,
                Mode::SparseScalar => sigmoid_f32(score),
            };
            out.push((j, val));
        }
    }
}

#[inline]
fn better(a: (usize, f32), b: (usize, f32)) -> bool {
    a.1 > b.1 || (a.1 == b.1 && a.0 < b.0)
}

#[inline]
fn cmp_desc(a: (usize, f32), b: (usize, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct BlockSnapshot {
    encoder: SharedEncoder,
    models: Vec<ReadoutSlot>,
    recent: ReadoutSlot,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LearnSample {
    active_x: Vec<(usize, f32)>,
    norm_x: f32,
    target: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LastTransition {
    before: Vec<u8>,
    action: u16,
    after: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ValueHead {
    v0: f32,
    w_v: Vec<f32>,
    u_v: Vec<f32>,
}

impl ValueHead {
    fn new(d: usize, h: usize) -> Self {
        Self { v0: 0.0, w_v: vec![0.0; d], u_v: vec![0.0; h] }
    }

    fn predict(&self, obs: &[f32], active_h: &[(usize, f32)]) -> f32 {
        let mut acc = self.v0;
        for (d, &v) in obs.iter().enumerate() {
            if v > ACTIVE_EPS {
                acc += self.w_v[d] * v;
            }
        }
        for &(j, hv) in active_h {
            acc += self.u_v[j] * hv;
        }
        acc
    }

    fn update(&mut self, obs: &[u8], active_h: &[(usize, f32)], target: f32) -> f32 {
        let mut pred = self.v0;
        let mut s_norm2 = 0.0f32;
        for (d, &b) in obs.iter().enumerate() {
            if b == 1 {
                pred += self.w_v[d];
                s_norm2 += 1.0;
            }
        }
        let mut h_norm2 = 0.0f32;
        for &(j, hv) in active_h {
            pred += self.u_v[j] * hv;
            h_norm2 += hv * hv;
        }
        let err = target - pred;
        if err != 0.0 {
            let step = ETA_V * err / (1.0 + s_norm2 + h_norm2);
            self.v0 = (self.v0 + step).clamp(-16.0, 16.0);
            for (d, &b) in obs.iter().enumerate() {
                if b == 1 {
                    self.w_v[d] = (self.w_v[d] + step).clamp(-16.0, 16.0);
                }
            }
            for &(j, hv) in active_h {
                self.u_v[j] = (self.u_v[j] + step * hv).clamp(-16.0, 16.0);
            }
        }
        pred
    }
}

/// Minimal pure-CPU sparse two-phase causal graph with decoupled utility readout and context gate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparseGraph {
    config: GraphConfig,
    tick: u64,
    missing_ticks: u64,
    reconnect_count: u64,
    has_prev: bool,
    prev_obs: Vec<u8>,
    /// Flattened `[L * D]` peak-1 spike traces.
    traces: Vec<f32>,
    last_tx: Option<LastTransition>,

    encoder: SharedEncoder,
    /// Optional fixed random signed feedback matrix `[j * D + d]` (only used when `fa_random_fb`).
    fb_random: Vec<f32>,
    models: Vec<ReadoutSlot>,
    recent: ReadoutSlot,
    recent_blocks: u32,
    value: ValueHead,

    context: ContextState,
    paused: bool,
    /// Pairwise window `b_{p,q} = L_q - L_p` (`p` beats `q` when positive).
    pair_wins: Vec<Vec<VecDeque<f64>>>,
    /// `b_{rec, m} = L_m - L_rec` (`recent` beats slot `m` when positive), preserved across reconnect.
    rec_wins: Vec<VecDeque<f64>>,
    /// Last 2 pure-new `learn_buf` blocks where `b_{rec, m} > 0` for all existing slots `m`.
    pure_new_blocks: VecDeque<Vec<LearnSample>>,

    block_snap: BlockSnapshot,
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
        let d = config.input_dim;
        let h = config.hidden_dim;
        let l = config.alphas().len();
        let f = config.feature_dim();

        let mut rng = SplitMix64::new(config.seed);
        let mut w_in = Vec::with_capacity(h * f);
        for _ in 0..(h * f) {
            let u = rng.next_f32_unit();
            let v = if config.ablations.positive_only { 0.25 * u } else { 0.5 * u - 0.25 };
            w_in.push(v);
        }
        let mut fb_random = Vec::new();
        if config.ablations.fa_random_fb {
            fb_random.reserve_exact(h * d);
            for _ in 0..(h * d) {
                fb_random.push(rng.next_f32_unit() - 0.5);
            }
        }
        let encoder = SharedEncoder { w_in, bias: vec![0.0; h], theta: vec![0.0; h] };
        let models = vec![ReadoutSlot::new(d, h, f)];
        let recent = ReadoutSlot::new(d, h, f);
        let block_snap =
            BlockSnapshot { encoder: encoder.clone(), models: models.clone(), recent: recent.clone() };

        Ok(Self {
            config,
            tick: 0,
            missing_ticks: 0,
            reconnect_count: 0,
            has_prev: false,
            prev_obs: vec![0; d],
            traces: vec![0.0; l * d],
            last_tx: None,
            encoder,
            fb_random,
            models,
            recent,
            recent_blocks: 0,
            value: ValueHead::new(d, h),
            context: ContextState::ProvisionalInitial,
            paused: false,
            pair_wins: vec![vec![VecDeque::with_capacity(WIN_LEN)]],
            rec_wins: vec![VecDeque::with_capacity(WIN_LEN)],
            pure_new_blocks: VecDeque::with_capacity(2),
            block_snap,
            block_count: 0,
            block_weight_sum: 0.0,
            block_loss_sum: vec![0.0],
            block_rec_loss_sum: 0.0,
            learn_buf: Vec::with_capacity(BLOCK_LEN),
            settled_blocks: 0,
            cumulative_effort: 0.0,
        })
    }

    pub fn config(&self) -> GraphConfig {
        self.config
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn context(&self) -> ContextState {
        self.context
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn num_slots(&self) -> usize {
        self.models.len()
    }

    pub fn settled_blocks(&self) -> u64 {
        self.settled_blocks
    }

    pub fn slot_write_count(&self, slot: usize) -> Option<u64> {
        self.models.get(slot).map(|s| s.writes)
    }

    /// Exact serialized weight snapshot of a single readout slot (for zero-write audits).
    pub fn slot_weights_bytes(&self, slot: usize) -> Option<Vec<u8>> {
        self.models.get(slot).and_then(|s| serde_json::to_vec(s).ok())
    }

    /// Exact sensory + context state excluding utility/effort diagnostics (for isolation checks).
    pub fn sensory_context_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(
            &self.traces,
            &self.encoder,
            &self.models,
            &self.recent,
            self.recent_blocks,
            self.context,
            self.paused,
            &self.pair_wins,
            &self.rec_wins,
            &self.pure_new_blocks,
            self.block_count,
            self.block_weight_sum,
            &self.block_loss_sum,
            self.block_rec_loss_sum,
            &self.learn_buf,
        ))
        .map_err(|e| CoreError::Serialization(e.to_string()))
    }

    /// Explicit missing / censored tick: clear transient traces and continuity, zero plasticity.
    pub fn missing(&mut self) {
        self.traces.fill(0.0);
        self.has_prev = false;
        self.last_tx = None;
        self.missing_ticks += 1;
    }

    /// Real apparatus / stream disconnect. Clears transient traces and unfinished half-block,
    /// sets `Unknown` when `M > 1`, and preserves `recent` + settled `rec_wins` (unless
    /// `wipe_on_reconnect` ablation is enabled).
    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> {
        self.validate_obs(opening)?;
        let d = self.config.input_dim;
        let l = self.config.alphas().len();
        self.traces.fill(0.0);
        for level in 0..l {
            let base = level * d;
            for i in 0..d {
                self.traces[base + i] = f32::from(opening[i]);
            }
        }
        self.prev_obs.copy_from_slice(opening);
        self.has_prev = true;
        self.last_tx = None;
        self.reconnect_count += 1;

        // Drop unfinished half-block and fast slot-vs-slot identification window.
        self.reset_block_accumulators();
        for row in &mut self.pair_wins {
            for w in row {
                w.clear();
            }
        }
        if self.models.len() > 1 {
            self.context = ContextState::Unknown;
        }
        if self.config.ablations.wipe_on_reconnect {
            self.recent.clear();
            self.recent_blocks = 0;
            for w in &mut self.rec_wins {
                w.clear();
            }
            self.pure_new_blocks.clear();
        }
        self.refresh_block_snapshot();
        Ok(())
    }

    /// Advance one legal sensory tick. On validation error, state is completely unchanged.
    pub fn step(
        &mut self,
        obs: Option<&[u8]>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
        learn: bool,
    ) -> Result<GraphStepOut, CoreError> {
        if let Some(a) = prev_action
            && a >= self.config.num_actions
        {
            return Err(CoreError::InvalidAction { action: a, num_actions: self.config.num_actions });
        }
        if !utility.is_finite() {
            return Err(CoreError::NonFiniteScalar { field: "utility" });
        }
        if !effort.is_finite() {
            return Err(CoreError::NonFiniteScalar { field: "effort" });
        }
        if let Some(s) = obs {
            self.validate_obs(s)?;
        }

        self.tick += 1;
        let d = self.config.input_dim;
        let h = self.config.hidden_dim;
        let f = self.config.feature_dim();

        let Some(s_curr) = obs else {
            self.missing();
            let slot_used = self.readout_slot_index();
            return Ok(GraphStepOut {
                tick: self.tick,
                transition_valid: false,
                action_transition_valid: false,
                block_settled: false,
                context: self.context,
                paused: self.paused,
                num_slots: self.models.len(),
                active_slot_used: slot_used,
                spikes: 0,
                edge_visits: 0,
                predicted_probs: vec![0.5; d],
                predicted_utility: 0.0,
            });
        };

        self.cumulative_effort += f64::from(effort);
        let transition_valid = self.has_prev;
        let action_transition_valid = transition_valid && prev_action.is_some();
        let active_slot = self.readout_slot_index();
        let mut pred_probs = vec![0.5f32; d];
        let mut spikes = 0u32;
        let mut edge_visits = 0u32;
        let mut block_settled = false;

        if let (true, Some(a)) = (transition_valid, prev_action) {
            let mut active_x = Vec::with_capacity(self.traces.len() + 1);
            let norm_x = collect_active_features(&self.traces, a, &mut active_x);

            // Minus phase using live encoder & currently selected slot.
            let mut u_minus = vec![0.0f32; h];
            edge_visits += self.encoder.preact(h, f, &active_x, &mut u_minus);
            let mut h_minus = Vec::with_capacity(self.config.top_k);
            self.encoder.select_k(&u_minus, self.config.top_k, self.config.mode, &mut h_minus);
            spikes += h_minus.len() as u32;
            edge_visits +=
                self.models[active_slot].predict_into(d, h, f, &h_minus, &active_x, &mut pred_probs);

            // Context gate: merge adjacent identical (before, action, after) transitions.
            let is_dup = self.last_tx.as_ref().is_some_and(|p| {
                p.action == a && p.before.as_slice() == self.prev_obs.as_slice() && p.after.as_slice() == s_curr
            });
            self.last_tx =
                Some(LastTransition { before: self.prev_obs.clone(), action: a, after: s_curr.to_vec() });

            // Fast online plus phase (only when learn && active non-paused slot).
            if learn && let Some(m) = self.writable_slot_index() {
                let mut delta = vec![0.0f32; d];
                let mut any_delta = false;
                for i in 0..d {
                    let dd = f32::from(s_curr[i]) - pred_probs[i];
                    delta[i] = dd;
                    if dd != 0.0 {
                        any_delta = true;
                    }
                }
                let can_train_enc = !self.config.ablations.fixed_hidden
                    && (self.models.len() == 1 || self.config.ablations.plastic_shared_win);
                if any_delta && can_train_enc {
                    let mut u_plus = u_minus.clone();
                    if self.config.ablations.fa_random_fb {
                        for (j, up) in u_plus.iter_mut().enumerate().take(h) {
                            let row = j * d;
                            let mut fb = 0.0f32;
                            for (di, &dd) in delta.iter().enumerate() {
                                fb += self.fb_random[row + di] * dd;
                            }
                            *up += BETA * fb;
                        }
                    } else {
                        let w_out = &self.models[m].w_out;
                        for (di, &dd) in delta.iter().enumerate() {
                            if dd == 0.0 {
                                continue;
                            }
                            let row = di * h;
                            let scale = BETA * dd;
                            for (j, up) in u_plus.iter_mut().enumerate().take(h) {
                                *up += scale * w_out[row + j];
                            }
                        }
                    }
                    let mut h_plus = Vec::with_capacity(self.config.top_k);
                    self.encoder.select_k(&u_plus, self.config.top_k, self.config.mode, &mut h_plus);
                    update_encoder(
                        &mut self.encoder,
                        f,
                        norm_x,
                        &active_x,
                        &h_minus,
                        &h_plus,
                        self.config.ablations.positive_only,
                    );
                }
                if any_delta {
                    self.models[m].update_from_delta(
                        h,
                        f,
                        self.config.top_k,
                        ETA_O,
                        norm_x,
                        &h_minus,
                        &active_x,
                        &delta,
                    );
                }
                if self.models.len() == 1 || self.config.ablations.plastic_shared_win {
                    let rho = self.config.top_k as f32 / h as f32;
                    let mut hm_dense = vec![0.0f32; h];
                    for &(j, hv) in &h_minus {
                        hm_dense[j] = hv;
                    }
                    for j in 0..h {
                        self.encoder.theta[j] =
                            (self.encoder.theta[j] + ETA_THETA * (hm_dense[j] - rho))
                                .clamp(-THETA_MAX, THETA_MAX);
                    }
                }
            }

            // Record into block prequential evaluator (always with pre-block frozen snapshot).
            if !is_dup && self.config.effective_max_slots() > 1 {
                self.record_block_transition(a, s_curr, &active_x, norm_x, learn);
                if self.block_count >= BLOCK_LEN {
                    self.settle_block();
                    block_settled = true;
                }
            }
        } else {
            self.last_tx = None;
        }

        // Advance peak-1 spike traces with current observation s_curr.
        let alphas = self.config.alphas();
        for (level, &alpha) in alphas.iter().enumerate() {
            let decay = 1.0 - alpha;
            let base = level * d;
            for i in 0..d {
                let s_val = f32::from(s_curr[i]);
                let prev = if transition_valid { decay * self.traces[base + i] } else { 0.0 };
                self.traces[base + i] = prev.max(s_val);
            }
        }
        self.prev_obs.copy_from_slice(s_curr);
        self.has_prev = true;

        // Decoupled utility readout on instantaneous [s_curr, 0, ..., 0] (zero effect on sensory/context).
        let mut obs_x = Vec::with_capacity(d);
        for (i, &b) in s_curr.iter().enumerate() {
            if b == 1 {
                obs_x.push((i, 1.0));
            }
        }
        let mut u_obs = vec![0.0f32; h];
        self.encoder.preact(h, f, &obs_x, &mut u_obs);
        let mut h_obs = Vec::with_capacity(self.config.top_k);
        self.encoder.select_k(&u_obs, self.config.top_k, self.config.mode, &mut h_obs);
        let predicted_utility = if learn {
            self.value.update(s_curr, &h_obs, utility)
        } else {
            let obs_f: Vec<f32> = s_curr.iter().map(|&b| f32::from(b)).collect();
            self.value.predict(&obs_f, &h_obs)
        };

        Ok(GraphStepOut {
            tick: self.tick,
            transition_valid,
            action_transition_valid,
            block_settled,
            context: self.context,
            paused: self.paused,
            num_slots: self.models.len(),
            active_slot_used: active_slot,
            spikes,
            edge_visits,
            predicted_probs: pred_probs,
            predicted_utility,
        })
    }

    /// Strictly read-only 1-step or K-step prospective rollout (`&self` guarantees zero side effects).
    pub fn query_depth(&self, first_action: u16, depth: usize) -> Result<GraphQueryOut, CoreError> {
        if first_action >= self.config.num_actions {
            return Err(CoreError::InvalidAction {
                action: first_action,
                num_actions: self.config.num_actions,
            });
        }
        if depth == 0 {
            return Err(CoreError::InvalidHoldLength);
        }
        let slot = self.readout_slot_index();
        let (step1_probs, total_u) = self.rollout_step(&self.traces, first_action, depth, slot);
        Ok(GraphQueryOut {
            first_action,
            depth,
            predicted_utility: total_u,
            step1_probs,
            context: self.context,
            slot_used: slot,
        })
    }

    /// Read-only 1-step sensory prediction for a specific slot (used for retention checks).
    pub fn predict_slot(&self, slot: usize, action: u16) -> Result<Vec<f32>, CoreError> {
        if action >= self.config.num_actions {
            return Err(CoreError::InvalidAction { action, num_actions: self.config.num_actions });
        }
        let s = self
            .models
            .get(slot)
            .ok_or(CoreError::InvalidAction { action: slot as u16, num_actions: self.models.len() as u16 })?;
        let d = self.config.input_dim;
        let h = self.config.hidden_dim;
        let f = self.config.feature_dim();
        let mut active_x = Vec::with_capacity(self.traces.len() + 1);
        collect_active_features(&self.traces, action, &mut active_x);
        let mut u = vec![0.0f32; h];
        self.encoder.preact(h, f, &active_x, &mut u);
        let mut hm = Vec::with_capacity(self.config.top_k);
        self.encoder.select_k(&u, self.config.top_k, self.config.mode, &mut hm);
        let mut out = vec![0.0f32; d];
        s.predict_into(d, h, f, &hm, &active_x, &mut out);
        Ok(out)
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let g: Self =
            serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        g.config.validate()?;
        if g.prev_obs.len() != g.config.input_dim {
            return Err(CoreError::LengthMismatch {
                expected: g.config.input_dim,
                got: g.prev_obs.len(),
            });
        }
        Ok(g)
    }

    fn validate_obs(&self, obs: &[u8]) -> Result<(), CoreError> {
        if obs.len() != self.config.input_dim {
            return Err(CoreError::LengthMismatch {
                expected: self.config.input_dim,
                got: obs.len(),
            });
        }
        for (index, &value) in obs.iter().enumerate() {
            if value > 1 {
                return Err(CoreError::NonBinaryCell { index, value });
            }
        }
        Ok(())
    }

    fn writable_slot_index(&self) -> Option<usize> {
        if self.paused {
            return None;
        }
        match self.context {
            ContextState::ProvisionalInitial => Some(0),
            ContextState::Provisional(m) | ContextState::Confirmed(m) => Some(usize::from(m)),
            ContextState::Unknown => None,
        }
    }

    fn readout_slot_index(&self) -> usize {
        match self.context {
            ContextState::ProvisionalInitial => 0,
            ContextState::Provisional(m) | ContextState::Confirmed(m) => usize::from(m),
            ContextState::Unknown => self.best_slot_by_windows().map(|(b, _)| b).unwrap_or(0),
        }
    }

    fn rollout_step(
        &self,
        traces: &[f32],
        action: u16,
        depth: usize,
        slot: usize,
    ) -> (Vec<f32>, f32) {
        let d = self.config.input_dim;
        let h = self.config.hidden_dim;
        let f = self.config.feature_dim();
        let mut active_x = Vec::with_capacity(traces.len() + 1);
        collect_active_features(traces, action, &mut active_x);
        let mut u = vec![0.0f32; h];
        self.encoder.preact(h, f, &active_x, &mut u);
        let mut hm = Vec::with_capacity(self.config.top_k);
        self.encoder.select_k(&u, self.config.top_k, self.config.mode, &mut hm);
        let mut probs = vec![0.0f32; d];
        self.models[slot].predict_into(d, h, f, &hm, &active_x, &mut probs);

        let next_obs: Vec<f32> = if self.config.ablations.soft_marginal_rollout {
            probs.clone()
        } else {
            probs.iter().map(|&p| if p >= 0.5 { 1.0 } else { 0.0 }).collect()
        };

        let mut obs_x = Vec::with_capacity(d);
        for (i, &v) in next_obs.iter().enumerate() {
            if v > ACTIVE_EPS {
                obs_x.push((i, v));
            }
        }
        let mut u_obs = vec![0.0f32; h];
        self.encoder.preact(h, f, &obs_x, &mut u_obs);
        let mut h_obs = Vec::with_capacity(self.config.top_k);
        self.encoder.select_k(&u_obs, self.config.top_k, self.config.mode, &mut h_obs);
        let immediate = self.value.predict(&next_obs, &h_obs);

        if depth <= 1 {
            return (probs, immediate);
        }

        let alphas = self.config.alphas();
        let mut next_traces = vec![0.0f32; traces.len()];
        for (level, &alpha) in alphas.iter().enumerate() {
            let decay = 1.0 - alpha;
            let base = level * d;
            for i in 0..d {
                next_traces[base + i] = (decay * traces[base + i]).max(next_obs[i]);
            }
        }

        let mut best_future = f32::NEG_INFINITY;
        for a_next in 0..self.config.num_actions {
            let (_, val) = self.rollout_step(&next_traces, a_next, depth - 1, slot);
            if val > best_future {
                best_future = val;
            }
        }
        (probs, immediate + GAMMA * best_future)
    }

    fn record_block_transition(
        &mut self,
        executed: u16,
        target: &[u8],
        active_x_exec: &[(usize, f32)],
        norm_x_exec: f32,
        learn: bool,
    ) {
        let d = self.config.input_dim;
        let h = self.config.hidden_dim;
        let f = self.config.feature_dim();
        let n_act = usize::from(self.config.num_actions);
        let m_cnt = self.block_snap.models.len();
        let total_p = m_cnt + 1; // models[0..M] + recent

        let mut min_p = vec![f32::INFINITY; total_p * d];
        let mut max_p = vec![f32::NEG_INFINITY; total_p * d];
        let mut exec_p = vec![0.0f32; total_p * d];
        let mut ax = Vec::with_capacity(self.traces.len() + 1);
        let mut u = vec![0.0f32; h];
        let mut hm = Vec::with_capacity(self.config.top_k);
        let mut probs = vec![0.0f32; d];

        for a_idx in 0..n_act {
            collect_active_features(&self.traces, a_idx as u16, &mut ax);
            self.block_snap.encoder.preact(h, f, &ax, &mut u);
            self.block_snap.encoder.select_k(&u, self.config.top_k, self.config.mode, &mut hm);
            let is_exec = a_idx as u16 == executed;

            for m in 0..m_cnt {
                self.block_snap.models[m].predict_into(d, h, f, &hm, &ax, &mut probs);
                let base = m * d;
                for i in 0..d {
                    let pv = probs[i];
                    if pv < min_p[base + i] {
                        min_p[base + i] = pv;
                    }
                    if pv > max_p[base + i] {
                        max_p[base + i] = pv;
                    }
                    if is_exec {
                        exec_p[base + i] = pv;
                    }
                }
            }
            self.block_snap.recent.predict_into(d, h, f, &hm, &ax, &mut probs);
            let base = m_cnt * d;
            for i in 0..d {
                let pv = probs[i];
                if pv < min_p[base + i] {
                    min_p[base + i] = pv;
                }
                if pv > max_p[base + i] {
                    max_p[base + i] = pv;
                }
                if is_exec {
                    exec_p[base + i] = pv;
                }
            }
        }

        // Strict pre-state action-sensitivity mask w^{act}_d = max(0, g_d - 0.15).
        let mut w_act = vec![0.0f64; d];
        let mut w_sum = 0.0f64;
        for i in 0..d {
            let mut g = 0.0f32;
            for p in 0..total_p {
                let spread = max_p[p * d + i] - min_p[p * d + i];
                if spread > g {
                    g = spread;
                }
            }
            let w = (g - ACT_DEADZONE).max(0.0) as f64;
            w_act[i] = w;
            w_sum += w;
        }

        if w_sum > 0.0 {
            let denom = w_sum.max(1e-3);
            self.block_weight_sum += 1.0;
            for m in 0..m_cnt {
                let mut loss = 0.0f64;
                let base = m * d;
                for i in 0..d {
                    if w_act[i] > 0.0 {
                        loss += w_act[i] * bce(target[i], exec_p[base + i]);
                    }
                }
                self.block_loss_sum[m] += loss / denom;
            }
            let mut rec_loss = 0.0f64;
            let base = m_cnt * d;
            for i in 0..d {
                if w_act[i] > 0.0 {
                    rec_loss += w_act[i] * bce(target[i], exec_p[base + i]);
                }
            }
            self.block_rec_loss_sum += rec_loss / denom;
        }

        // Strict per-tick learn mask: frozen ticks never enter learn_buf.
        if learn {
            self.learn_buf.push(LearnSample {
                active_x: active_x_exec.to_vec(),
                norm_x: norm_x_exec,
                target: target.to_vec(),
            });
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
                for q in 0..m_cnt {
                    if p != q {
                        push_capped(&mut self.pair_wins[p][q], mean_m[q] - mean_m[p], WIN_LEN);
                    }
                }
            }

            if self.recent_blocks >= REC_WARM {
                let mut all_pos = true;
                for m in 0..m_cnt {
                    let b = mean_m[m] - mean_rec;
                    push_capped(&mut self.rec_wins[m], b, WIN_LEN);
                    if b <= 0.0 {
                        all_pos = false;
                    }
                }
                if all_pos && !self.learn_buf.is_empty() {
                    push_capped(&mut self.pure_new_blocks, self.learn_buf.clone(), 2);
                }
            }

            // 1. Check recruitment first (only if learn_buf is non-empty and M < max_slots).
            if !self.learn_buf.is_empty()
                && m_cnt < self.config.effective_max_slots()
                && self.recent_blocks >= REC_WARM
                && (0..m_cnt).all(|m| passes_recruit(&self.rec_wins[m], DELTA_REC))
                && !self.pure_new_blocks.is_empty()
            {
                self.recruit_new_slot();
                recruited = true;
            } else {
                // 2. Context transitions / contradiction withdrawal.
                self.update_context_state();
            }
        }

        if !recruited && !self.learn_buf.is_empty() {
            let samples = std::mem::take(&mut self.learn_buf);
            fit_readout_samples(
                &self.encoder,
                &self.config,
                &mut self.recent,
                &samples,
                ETA_REC,
            );
            self.recent_blocks = self.recent_blocks.saturating_add(1);
        }

        self.reset_block_accumulators();
        self.refresh_block_snapshot();
    }

    fn update_context_state(&mut self) {
        let m_cnt = self.models.len();
        if m_cnt == 1 {
            if self.recent_refutes(0) {
                self.paused = true;
            } else if self.paused
                && self.recent_blocks >= REC_WARM
                && self.rec_wins[0].len() >= 2
                && self.rec_wins[0].iter().rev().take(2).all(|&v| v <= 0.0)
            {
                self.paused = false;
            }
            return;
        }

        match self.context {
            ContextState::Unknown => {
                if let Some((best, second)) = self.best_slot_by_windows()
                    && passes_confirm(&self.pair_wins[best][second], DELTA_SW)
                    && !self.recent_refutes(best)
                {
                    self.context = ContextState::Confirmed(best as u16);
                    self.paused = false;
                }
            }
            ContextState::ProvisionalInitial
            | ContextState::Provisional(_)
            | ContextState::Confirmed(_) => {
                let cur = match self.context {
                    ContextState::ProvisionalInitial => 0,
                    ContextState::Provisional(m) | ContextState::Confirmed(m) => usize::from(m),
                    ContextState::Unknown => unreachable!(),
                };
                if let Some((best, _)) = self.best_slot_by_windows()
                    && best != cur
                    && passes_switch(&self.pair_wins[best][cur], DELTA_SW)
                    && !self.recent_refutes(best)
                {
                    self.context = ContextState::Confirmed(best as u16);
                    self.paused = false;
                    return;
                }
                if self.recent_refutes(cur) {
                    let rec_mean = window_stats(&self.rec_wins[cur]).2;
                    let min_margin = (0..m_cnt)
                        .filter(|&j| j != cur)
                        .map(|j| window_stats(&self.pair_wins[cur][j]).2)
                        .fold(f64::INFINITY, f64::min);
                    let gate = 0.5 * min_margin.max(0.0);
                    if !min_margin.is_finite() || rec_mean >= gate {
                        self.context = ContextState::Unknown;
                    }
                }
            }
        }
    }

    fn recruit_new_slot(&mut self) {
        let d = self.config.input_dim;
        let h = self.config.hidden_dim;
        let f = self.config.feature_dim();
        let mut slot = ReadoutSlot::new(d, h, f);
        for blk in &self.pure_new_blocks {
            fit_readout_samples(&self.encoder, &self.config, &mut slot, blk, ETA_REC);
        }
        let new_idx = self.models.len();
        self.models.push(slot);

        // Expand pairwise window matrix and clear fast slot-vs-slot histories.
        let m_new = self.models.len();
        self.pair_wins = vec![vec![VecDeque::with_capacity(WIN_LEN); m_new]; m_new];
        self.rec_wins = vec![VecDeque::with_capacity(WIN_LEN); m_new];
        self.pure_new_blocks.clear();
        self.recent.clear();
        self.recent_blocks = 0;
        self.paused = false;
        self.context = ContextState::Confirmed(new_idx as u16);
    }

    fn recent_refutes(&self, slot: usize) -> bool {
        self.recent_blocks >= REC_WARM && passes_switch(&self.rec_wins[slot], DELTA_REC)
    }

    fn best_slot_by_windows(&self) -> Option<(usize, usize)> {
        let m_cnt = self.models.len();
        if m_cnt < 2 {
            return None;
        }
        // Score each slot by mean pairwise advantage against all other slots (exact monotone of mean loss).
        let mut scores = Vec::with_capacity(m_cnt);
        for p in 0..m_cnt {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for q in 0..m_cnt {
                if p != q && !self.pair_wins[p][q].is_empty() {
                    sum += window_stats(&self.pair_wins[p][q]).2;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                return None;
            }
            scores.push((p, sum / cnt as f64));
        }
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Some((scores[0].0, scores[1].0))
    }

    fn reset_block_accumulators(&mut self) {
        self.block_count = 0;
        self.block_weight_sum = 0.0;
        self.block_loss_sum.clear();
        self.block_loss_sum.resize(self.models.len(), 0.0);
        self.block_rec_loss_sum = 0.0;
        self.learn_buf.clear();
    }

    fn refresh_block_snapshot(&mut self) {
        self.block_snap = BlockSnapshot {
            encoder: self.encoder.clone(),
            models: self.models.clone(),
            recent: self.recent.clone(),
        };
    }
}

fn fit_readout_samples(
    encoder: &SharedEncoder,
    config: &GraphConfig,
    slot: &mut ReadoutSlot,
    samples: &[LearnSample],
    eta: f32,
) {
    let d = config.input_dim;
    let h = config.hidden_dim;
    let f = config.feature_dim();
    let mut u = vec![0.0f32; h];
    let mut hm = Vec::with_capacity(config.top_k);
    let mut probs = vec![0.0f32; d];
    let mut delta = vec![0.0f32; d];
    for s in samples {
        encoder.preact(h, f, &s.active_x, &mut u);
        encoder.select_k(&u, config.top_k, config.mode, &mut hm);
        slot.predict_into(d, h, f, &hm, &s.active_x, &mut probs);
        for i in 0..d {
            delta[i] = f32::from(s.target[i]) - probs[i];
        }
        slot.update_from_delta(h, f, config.top_k, eta, s.norm_x, &hm, &s.active_x, &delta);
    }
}

fn update_encoder(
    encoder: &mut SharedEncoder,
    f_dim: usize,
    norm_x: f32,
    active_x: &[(usize, f32)],
    h_minus: &[(usize, f32)],
    h_plus: &[(usize, f32)],
    positive_only: bool,
) {
    // Sparse difference dh = h^+ - h^- (zero write when h^+ == h^-).
    let mut diffs: Vec<(usize, f32)> = Vec::with_capacity(h_minus.len() + h_plus.len());
    for &(j, vp) in h_plus {
        diffs.push((j, vp));
    }
    for &(j, vm) in h_minus {
        if let Some(entry) = diffs.iter_mut().find(|e| e.0 == j) {
            entry.1 -= vm;
        } else {
            diffs.push((j, -vm));
        }
    }
    let step_w = ETA_H / norm_x;
    let keep = 1.0 - WEIGHT_DECAY;
    let lo = if positive_only { 0.0 } else { -W_MAX };
    for (j, dh) in diffs {
        if dh == 0.0 {
            continue;
        }
        encoder.bias[j] = (encoder.bias[j] * keep + ETA_H * dh).clamp(-W_MAX, W_MAX);
        let row = j * f_dim;
        for &(i, xv) in active_x {
            let idx = row + i;
            encoder.w_in[idx] = (encoder.w_in[idx] * keep + step_w * dh * xv).clamp(lo, W_MAX);
        }
    }
}

fn collect_active_features(traces: &[f32], action: u16, out: &mut Vec<(usize, f32)>) -> f32 {
    out.clear();
    let mut norm2 = 0.0f32;
    for (i, &v) in traces.iter().enumerate() {
        if v > ACTIVE_EPS {
            out.push((i, v));
            norm2 += v * v;
        }
    }
    let a_idx = traces.len() + usize::from(action);
    out.push((a_idx, 1.0));
    1.0 + norm2 + 1.0
}

#[inline]
fn bce(target: u8, pred: f32) -> f64 {
    let p = f64::from(pred).clamp(PROB_EPS, 1.0 - PROB_EPS);
    if target == 1 { -p.ln() } else { -(1.0 - p).ln() }
}

fn push_capped<T>(q: &mut VecDeque<T>, item: T, cap: usize) {
    if q.len() >= cap {
        q.pop_front();
    }
    q.push_back(item);
}

fn window_stats(buf: &VecDeque<f64>) -> (usize, usize, f64, f64) {
    let k = buf.len();
    if k == 0 {
        return (0, 0, 0.0, 0.0);
    }
    let mut sum = 0.0;
    let mut k_pos = 0usize;
    for &v in buf {
        sum += v;
        if v > 0.0 {
            k_pos += 1;
        }
    }
    let mean = sum / k as f64;
    if k < 2 {
        return (k, k_pos, mean, 0.0);
    }
    let mut var_sum = 0.0;
    for &v in buf {
        let diff = v - mean;
        var_sum += diff * diff;
    }
    let se = (var_sum / ((k - 1) as f64 * k as f64)).sqrt();
    let r = mean / (se + 1e-9);
    (k, k_pos, mean, r)
}

fn passes_confirm(buf: &VecDeque<f64>, delta: f64) -> bool {
    let (k, k_pos, mean, r) = window_stats(buf);
    if k < 2 || mean < delta {
        return false;
    }
    if k == 2 {
        k_pos == 2
    } else {
        k_pos * 4 >= k * 3 && r >= 2.0
    }
}

fn passes_switch(buf: &VecDeque<f64>, delta: f64) -> bool {
    let (k, k_pos, mean, r) = window_stats(buf);
    k >= 3 && k_pos * 4 >= k * 3 && mean >= delta && r >= 2.5
}

fn passes_recruit(buf: &VecDeque<f64>, delta: f64) -> bool {
    let (k, k_pos, mean, r) = window_stats(buf);
    if k < 4 || mean < delta || r < 3.0 {
        return false;
    }
    if k == 4 { k_pos == 4 } else { k_pos * 5 >= k * 4 }
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32_unit(&mut self) -> f32 {
        // Uniform in [0, 1) using top 24 bits.
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_inputs_without_mutating_state() {
        let mut g = SparseGraph::new(GraphConfig::new(4, 2, 2340, Mode::SpikingBinary)).unwrap();
        let snap = g.save_bytes().unwrap();

        assert!(matches!(g.reconnect(&[0, 1, 2, 0]), Err(CoreError::NonBinaryCell { index: 2, value: 2 })));
        assert_eq!(g.save_bytes().unwrap(), snap);

        assert!(matches!(
            g.step(Some(&[0, 1]), None, 0.0, 0.0, true),
            Err(CoreError::LengthMismatch { expected: 4, got: 2 })
        ));
        assert_eq!(g.save_bytes().unwrap(), snap);

        assert!(matches!(
            g.step(Some(&[0, 1, 0, 1]), Some(2), 0.0, 0.0, true),
            Err(CoreError::InvalidAction { action: 2, num_actions: 2 })
        ));
        assert_eq!(g.save_bytes().unwrap(), snap);

        assert!(matches!(
            g.step(Some(&[0, 1, 0, 1]), None, f32::NAN, 0.0, true),
            Err(CoreError::NonFiniteScalar { field: "utility" })
        ));
        assert!(matches!(
            g.step(Some(&[0, 1, 0, 1]), None, 0.0, f32::INFINITY, true),
            Err(CoreError::NonFiniteScalar { field: "effort" })
        ));
        assert_eq!(g.save_bytes().unwrap(), snap);
    }

    #[test]
    fn query_is_read_only_and_mid_block_checkpoint_continues_identically() {
        let cfg = GraphConfig::new(6, 2, 2341, Mode::SpikingBinary);
        let mut a = SparseGraph::new(cfg).unwrap();
        a.reconnect(&[1, 0, 0, 0, 0, 0]).unwrap();

        let mut prev = None;
        // Stop strictly mid-block (19 < BLOCK_LEN = 32).
        for t in 0..51usize {
            let mut obs = [0u8; 6];
            obs[t % 4] = 1;
            obs[4 + (t / 7) % 2] = 1;
            let is_miss = t == 23;
            let _ = a
                .step(
                    if is_miss { None } else { Some(&obs) },
                    prev,
                    if t % 9 == 0 { 1.0 } else { 0.0 },
                    0.05,
                    t % 5 != 0,
                )
                .unwrap();
            prev = if is_miss { None } else { Some((t % 2) as u16) };
        }
        assert!(a.block_count > 0 && a.block_count < BLOCK_LEN);

        let snap = a.save_bytes().unwrap();
        for d in 1..=3 {
            for act in 0..2 {
                let q = a.query_depth(act, d).unwrap();
                assert_eq!(q.depth, d);
                assert_eq!(q.first_action, act);
            }
        }
        assert!(a.query_depth(2, 1).is_err());
        assert!(a.query_depth(0, 0).is_err());
        assert_eq!(a.save_bytes().unwrap(), snap);

        let mut b = SparseGraph::load_bytes(&snap).unwrap();
        assert_eq!(a, b);
        for t in 51..140usize {
            if t == 99 {
                let re = [0, 1, 0, 0, 1, 0];
                a.reconnect(&re).unwrap();
                b.reconnect(&re).unwrap();
                prev = None;
            }
            let mut obs = [0u8; 6];
            obs[(t * 3) % 4] = 1;
            obs[4 + (t / 5) % 2] = 1;
            let is_miss = t == 77;
            let inp = if is_miss { None } else { Some(obs.as_slice()) };
            let ra = a.step(inp, prev, if t % 11 == 0 { -1.0 } else { 0.0 }, 0.0, t % 3 != 0).unwrap();
            let rb = b.step(inp, prev, if t % 11 == 0 { -1.0 } else { 0.0 }, 0.0, t % 3 != 0).unwrap();
            assert_eq!(ra, rb);
            prev = if is_miss { None } else { Some(((t + 1) % 2) as u16) };
        }
        assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());
    }

    #[test]
    fn mixed_frozen_and_learn_ticks_inside_same_block_do_not_leak() {
        let mut g = SparseGraph::new(GraphConfig::new(4, 2, 2342, Mode::SpikingBinary)).unwrap();
        g.reconnect(&[1, 0, 0, 0]).unwrap();
        // Run 20 frozen ticks inside the first block: zero writes, empty learn_buf.
        let before_slot = g.slot_weights_bytes(0).unwrap();
        let before_enc = serde_json::to_vec(&g.encoder).unwrap();
        for t in 0..20usize {
            let mut obs = [0u8; 4];
            obs[(t + 1) % 4] = 1;
            g.step(Some(&obs), Some((t % 2) as u16), 1.0, 0.2, false).unwrap();
        }
        assert_eq!(g.slot_write_count(0), Some(0));
        assert_eq!(g.slot_weights_bytes(0).unwrap(), before_slot);
        assert_eq!(serde_json::to_vec(&g.encoder).unwrap(), before_enc);
        assert_eq!(g.learn_buf.len(), 0);
        assert_eq!(g.block_count, 20);

        // Next 11 ticks with learn=true enter learn_buf; last tick (32nd) with learn=false settles
        // block without leaking the 21 frozen ticks into learn_buf.
        for t in 20..31usize {
            let mut obs = [0u8; 4];
            obs[(t + 1) % 4] = 1;
            g.step(Some(&obs), Some((t % 2) as u16), 0.0, 0.0, true).unwrap();
        }
        assert_eq!(g.learn_buf.len(), 11);
        let before_last_frozen = g.slot_weights_bytes(0).unwrap();
        let out = g.step(Some(&[1, 0, 0, 0]), Some(1), 0.0, 0.0, false).unwrap();
        assert!(out.block_settled);
        assert_eq!(g.slot_weights_bytes(0).unwrap(), before_last_frozen);
        assert_eq!(g.recent_blocks, 1);

        // Full frozen block leaves all mature weights & recent untouched.
        let snap_slot = g.slot_weights_bytes(0).unwrap();
        let snap_rec = serde_json::to_vec(&g.recent).unwrap();
        for t in 0..BLOCK_LEN {
            let mut obs = [0u8; 4];
            obs[(t + 1) % 4] = 1;
            g.step(Some(&obs), Some((t % 2) as u16), -1.0, 0.5, false).unwrap();
        }
        assert_eq!(g.slot_weights_bytes(0).unwrap(), snap_slot);
        assert_eq!(serde_json::to_vec(&g.recent).unwrap(), snap_rec);
        assert_eq!(g.recent_blocks, 1);
    }

    #[test]
    fn utility_and_effort_flips_never_affect_sensory_or_context_state() {
        let cfg = GraphConfig::new(5, 2, 2343, Mode::SpikingBinary);
        let mut g1 = SparseGraph::new(cfg).unwrap();
        let mut g2 = g1.clone();
        g1.reconnect(&[1, 0, 0, 0, 0]).unwrap();
        g2.reconnect(&[1, 0, 0, 0, 0]).unwrap();

        for t in 0..96usize {
            let mut obs = [0u8; 5];
            obs[(t + 1) % 5] = 1;
            let a = Some((t % 2) as u16);
            let o1 = g1.step(Some(&obs), a, if t % 3 == 0 { 1.0 } else { -1.0 }, 0.0, true).unwrap();
            let o2 = g2.step(Some(&obs), a, if t % 3 == 0 { -1.0 } else { 1.0 }, 0.75, true).unwrap();
            assert_eq!(o1.predicted_probs, o2.predicted_probs);
            assert_eq!(o1.context, o2.context);
            assert_eq!(o1.paused, o2.paused);
        }
        assert_eq!(g1.sensory_context_bytes().unwrap(), g2.sensory_context_bytes().unwrap());
    }
}
