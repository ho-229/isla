//! Opt-in isomorphic multi-zone sparse spiking graph (`Stage 3.1`: `Zone` + emergent `Assembly`).
//!
//! Terminology:
//! - [`Zone`]: fixed neuron pool sharing local `top-k` inhibition and decay timescales (`Z1, Z2, ...`).
//! - `Assembly`: transient sparse subset of `k` co-firing neurons emerging dynamically for an input
//!   and temporal history (overlapping, distributed, reusable across inputs).
//!
//! Zero backpropagation, zero external ML dependencies, `Mode::SpikingBinary` (1-bit sparse spikes)
//! primary line alongside isomorphic `Mode::SparseScalar` reference.

use crate::CoreError;
use crate::graph::Mode;
use serde::{Deserialize, Serialize};

const ALPHA_BG: f32 = 1.0 / 256.0;
const ALPHA_SKILL: f64 = 1.0 / 256.0;
const ALPHA_PERSIST: f32 = 1.0 / 64.0;
const DEADZONE: f32 = 0.08;
const WEBER_SLOPE: f32 = 0.15;
const RAW_EPS: f32 = 1e-3;
const PROB_EPS: f64 = 1e-4;
const BASE_EPS: f32 = 1e-3;
const SKILL_WARMUP: u64 = 64;
const SKILL_DEADZONE: f64 = 0.005;
const SKILL_RAMP: f64 = 0.045;
const BETA_FB: f32 = 0.75;
const BETA_Z: f32 = 0.50;
const FB_CAP: f32 = 0.50;
const TD_CAP: f32 = 0.50;
const ETA_H: f32 = 0.20;
const ETA_REC_H: f32 = 0.16;
const ETA_TD: f32 = 0.12;
const ETA_HEBB: f32 = 0.02;
const ETA_O: f32 = 0.20;
const ETA_THETA: f32 = 0.01;
const LAMBDA_IN: f32 = 3e-3;
const LAMBDA_REC: f32 = 5e-3;
const LAMBDA_O: f32 = 5e-4;
const W_MAX: f32 = 6.0;
const W_REC_MAX: f32 = 0.80;
const W_TD_MAX: f32 = 1.50;
const THETA_MAX: f32 = 2.0;
const HEBB_DRIVE_MIN: f32 = 1.5;

/// Declarative per-zone configuration (all zones instantiate the same isomorphic [`Zone`] logic).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneSpec {
    pub dim: usize,
    pub top_k: usize,
    pub alphas: Vec<f32>,
    /// Intra-zone horizontal recurrent trace decay (`0.0` disables `w_rec`).
    pub rec_alpha: f32,
    pub plastic: bool,
    pub hebb_rec: bool,
    pub init_scale: f32,
}

/// Pre-registered causal ablation mask for [`ZoneGraph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZoneAblations {
    pub no_rec: bool,
    pub no_hebb_rec: bool,
    pub fixed_upper: bool,
    pub no_upper_fb: bool,
    pub no_td_ctx: bool,
}

/// Complete configuration for an `N`-zone [`ZoneGraph`] (not hardcoded to 2 zones).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneGraphConfig {
    pub input_dim: usize,
    pub num_actions: u16,
    pub seed: u64,
    pub mode: Mode,
    pub zones: Vec<ZoneSpec>,
    pub ablations: ZoneAblations,
}

impl ZoneGraphConfig {
    /// Default Stage 3.1 two-zone hierarchy: fast sensory `Z1` + slow recurrent relational `Z2`.
    pub fn two_zone(input_dim: usize, num_actions: u16, seed: u64, mode: Mode) -> Self {
        Self {
            input_dim,
            num_actions,
            seed,
            mode,
            zones: vec![
                ZoneSpec { dim: 64, top_k: 8, alphas: vec![1.0, 0.5], rec_alpha: 0.0, plastic: true, hebb_rec: false, init_scale: 0.25 },
                ZoneSpec { dim: 64, top_k: 8, alphas: vec![1.0, 0.25, 0.0625], rec_alpha: 0.20, plastic: true, hebb_rec: true, init_scale: 0.18 },
            ],
            ablations: ZoneAblations::default(),
        }
    }

    /// Single-zone comparator (`z1_only` fast or `z1_4trace` slow strong baseline).
    pub fn single_zone(input_dim: usize, num_actions: u16, seed: u64, mode: Mode, alphas: Vec<f32>) -> Self {
        Self {
            input_dim,
            num_actions,
            seed,
            mode,
            zones: vec![ZoneSpec { dim: 64, top_k: 8, alphas, rec_alpha: 0.0, plastic: true, hebb_rec: false, init_scale: 0.25 }],
            ablations: ZoneAblations::default(),
        }
    }

    pub fn with_ablations(mut self, ablations: ZoneAblations) -> Self { self.ablations = ablations; self }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.input_dim == 0 || self.input_dim > usize::from(u16::MAX) {
            return Err(CoreError::InvalidDimensions { width: self.input_dim as u16, height: 1 });
        }
        if self.num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: self.num_actions }); }
        if self.zones.is_empty() { return Err(CoreError::InvalidHoldLength); }
        for z in &self.zones {
            if z.dim == 0 || z.top_k == 0 || z.top_k > z.dim || z.alphas.is_empty() {
                return Err(CoreError::InvalidDimensions { width: z.dim as u16, height: z.top_k as u16 });
            }
        }
        Ok(())
    }
}

/// Snapshot of a single zone's transient dynamic state (for frozen counterfactual swap probes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneDynamicState {
    pub in_traces: Vec<f32>,
    pub rec_trace: Vec<f32>,
    pub last_spikes: Vec<(usize, f32)>,
    pub cached: ZonePassCache,
}

/// Cached minus-phase forward pass for a zone (ensures `query` and next-tick `step` match exactly).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ZonePassCache {
    pub u_minus: Vec<f32>,
    pub h_minus: Vec<(usize, f32)>,
    pub ax_ff: Vec<(usize, f32)>,
    pub nx_ff: f32,
    pub ax_rec: Vec<(usize, f32)>,
    pub nx_rec: f32,
    pub td_in: Vec<(usize, f32)>,
    pub td_dim: usize,
}

/// Isomorphic sparse neuron pool with feedforward, optional zero-diagonal horizontal recurrence,
/// optional bounded top-down apical modulation, and local homeostatic threshold adaptation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Zone {
    pub spec: ZoneSpec,
    pub in_dim: usize,
    pub td_dim: usize,
    pub muted: bool,
    w_ff: Vec<f32>,
    w_rec: Vec<f32>,
    w_td: Vec<f32>,
    bias: Vec<f32>,
    theta: Vec<f32>,
    in_traces: Vec<f32>,
    in_mean: Vec<f32>,
    raw_mean: Vec<f32>,
    rec_trace: Vec<f32>,
    rec_mean: Vec<f32>,
    last_spikes: Vec<(usize, f32)>,
    cached: ZonePassCache,
}

impl Zone {
    fn new(spec: ZoneSpec, in_dim: usize, td_dim: usize, rng: &mut SplitMix64) -> Self {
        let feat = spec.alphas.len() * in_dim;
        let d = spec.dim;
        let sc = spec.init_scale;
        let w_ff = (0..d * feat).map(|_| sc * (2.0 * rng.unit() - 1.0)).collect();
        let has_rec = spec.rec_alpha > 0.0;
        let w_rec = if has_rec { vec![0.0; d * d] } else { Vec::new() };
        let w_td = if td_dim > 0 { vec![0.0; d * td_dim] } else { Vec::new() };
        Self {
            spec, in_dim, td_dim, muted: false, w_ff, w_rec, w_td,
            bias: vec![0.0; d], theta: vec![0.0; d],
            in_traces: vec![0.0; feat], in_mean: vec![0.0; feat], raw_mean: vec![0.0; in_dim],
            rec_trace: vec![0.0; d], rec_mean: vec![0.0; d],
            last_spikes: Vec::new(), cached: ZonePassCache::default(),
        }
    }

    #[inline]
    fn feat_dim(&self) -> usize { self.spec.alphas.len() * self.in_dim }

    fn clear_dynamic(&mut self) {
        self.in_traces.fill(0.0);
        self.rec_trace.fill(0.0);
        self.last_spikes.clear();
        self.cached = ZonePassCache::default();
    }

    fn export_dynamic(&self) -> ZoneDynamicState {
        ZoneDynamicState {
            in_traces: self.in_traces.clone(),
            rec_trace: self.rec_trace.clone(),
            last_spikes: self.last_spikes.clone(),
            cached: self.cached.clone(),
        }
    }

    fn import_dynamic(&mut self, st: ZoneDynamicState) {
        self.in_traces = st.in_traces;
        self.rec_trace = st.rec_trace;
        self.last_spikes = st.last_spikes;
        self.cached = st.cached;
    }

    fn advance(
        &mut self, raw_in: &[f32], had_prev: bool, td_spikes: &[(usize, f32)],
        use_rec: bool, use_td: bool, use_hebb: bool, learn_bg: bool, mode: Mode,
    ) -> u32 {
        let (d, h) = (self.in_dim, self.spec.dim);
        for (lv, &al) in self.spec.alphas.iter().enumerate() {
            let (dec, base) = (1.0 - al, lv * d);
            for i in 0..d {
                let r = (if had_prev { dec * self.in_traces[base + i] } else { 0.0 }).max(raw_in[i]);
                self.in_traces[base + i] = r;
                if learn_bg { self.in_mean[base + i] += ALPHA_BG * (r - self.in_mean[base + i]); }
            }
        }
        if learn_bg {
            for i in 0..d { self.raw_mean[i] += ALPHA_BG * (raw_in[i] - self.raw_mean[i]); }
        }

        let mut ax_ff = Vec::with_capacity(self.feat_dim());
        let mut n2_ff = 0.0f32;
        for lv in 0..self.spec.alphas.len() {
            let base = lv * d;
            for i in 0..d {
                let idx = base + i;
                let q = self.in_traces[idx] - self.in_mean[idx];
                let dz = if lv == 0 { DEADZONE } else { DEADZONE + WEBER_SLOPE * self.in_mean[idx] };
                if q.abs() >= dz {
                    let gain = 1.0 + 2.0 * (1.0 - 2.0 * self.raw_mean[i]).max(0.0);
                    let qv = (q * gain).clamp(-1.5, 1.5);
                    ax_ff.push((idx, qv));
                    n2_ff += qv * qv;
                }
            }
        }
        let nx_ff = 1.0 + n2_ff;

        let mut ax_rec = Vec::new();
        let mut n2_rec = 0.0f32;
        let rec_on = use_rec && !self.w_rec.is_empty() && had_prev;
        if rec_on {
            for i in 0..h {
                let q = self.rec_trace[i] - self.rec_mean[i];
                if q.abs() >= DEADZONE {
                    ax_rec.push((i, q));
                    n2_rec += q * q;
                }
            }
        }
        let nx_rec = 1.0 + n2_rec;

        let f = self.feat_dim();
        let mut u = self.bias.clone();
        let mut visits = (h * ax_ff.len()) as u32;
        for (j, dst) in u.iter_mut().enumerate() {
            let row = j * f;
            for &(i, xv) in &ax_ff { *dst += self.w_ff[row + i] * xv; }
        }
        if rec_on && !ax_rec.is_empty() {
            visits += (h * ax_rec.len()) as u32;
            for (j, dst) in u.iter_mut().enumerate() {
                let row = j * h;
                for &(i, rv) in &ax_rec { if i != j { *dst += self.w_rec[row + i] * rv; } }
            }
        }
        let td_in = if use_td && !self.w_td.is_empty() && !td_spikes.is_empty() {
            visits += (h * td_spikes.len()) as u32;
            for (j, dst) in u.iter_mut().enumerate() {
                let row = j * self.td_dim;
                let mut acc = 0.0f32;
                for &(i, tv) in td_spikes { acc += self.w_td[row + i] * tv; }
                *dst += acc.clamp(-TD_CAP, TD_CAP);
            }
            td_spikes.to_vec()
        } else { Vec::new() };

        let mut hm = Vec::with_capacity(self.spec.top_k);
        select_k(&u, &self.theta, self.spec.top_k, mode, &mut hm);

        // Optional bounded zero-diagonal Hebbian co-activity consolidation for pattern completion.
        if learn_bg && use_hebb && rec_on && self.spec.hebb_rec && self.spec.plastic && n2_ff >= HEBB_DRIVE_MIN {
            let keep = 1.0 - LAMBDA_REC;
            for &(j, vj) in &hm {
                let row = j * h;
                for w in &mut self.w_rec[row..row + h] { *w *= keep; }
                for &(m, vm) in &hm {
                    if m != j {
                        self.w_rec[row + m] = (self.w_rec[row + m] + ETA_HEBB * vj * vm).clamp(-W_REC_MAX, W_REC_MAX);
                    }
                }
            }
            visits += (hm.len() * (h + hm.len())) as u32;
        }

        // Advance intra-zone recurrent trace AFTER computing current spikes (no zero-lag self-loop).
        if !self.w_rec.is_empty() {
            let dec = 1.0 - self.spec.rec_alpha;
            for r in &mut self.rec_trace { *r = if had_prev { *r * dec } else { 0.0 }; }
            for &(j, v) in &hm { self.rec_trace[j] = self.rec_trace[j].max(v); }
            if learn_bg {
                for i in 0..h { self.rec_mean[i] += ALPHA_BG * (self.rec_trace[i] - self.rec_mean[i]); }
            }
        }

        self.last_spikes = hm.clone();
        self.cached = ZonePassCache { u_minus: u, h_minus: hm, ax_ff, nx_ff, ax_rec, nx_rec, td_in, td_dim: self.td_dim };
        visits
    }

    fn apply_contrastive(
        &mut self, du: &[f32], mode: Mode, plastic: bool, use_rec: bool, use_td: bool,
    ) -> (Vec<(usize, f32)>, u32, u32) {
        let (h, f) = (self.spec.dim, self.feat_dim());
        let mut u_plus = self.cached.u_minus.clone();
        for (up, &dv) in u_plus.iter_mut().zip(du) { *up += dv.clamp(-FB_CAP, FB_CAP); }
        let mut hp = Vec::with_capacity(self.spec.top_k);
        select_k(&u_plus, &self.theta, self.spec.top_k, mode, &mut hp);
        let mut diffs = hp;
        for &(j, vm) in &self.cached.h_minus {
            if let Some(e) = diffs.iter_mut().find(|e| e.0 == j) { e.1 -= vm; } else { diffs.push((j, -vm)); }
        }
        diffs.retain(|&(_, dh)| dh != 0.0);
        let flipped = diffs.len() as u32;
        let mut visits = 0u32;
        if plastic && self.spec.plastic {
            let (sw, keep) = (ETA_H / self.cached.nx_ff, 1.0 - LAMBDA_IN);
            let sr = ETA_REC_H / self.cached.nx_rec;
            let st = ETA_TD / (1.0 + self.cached.td_in.len() as f32);
            for &(j, dh) in &diffs {
                self.bias[j] = (self.bias[j] * keep + ETA_H * dh).clamp(-W_MAX, W_MAX);
                let row = j * f;
                for w in &mut self.w_ff[row..row + f] { *w *= keep; }
                for &(i, xv) in &self.cached.ax_ff {
                    self.w_ff[row + i] = (self.w_ff[row + i] + sw * dh * xv).clamp(-W_MAX, W_MAX);
                }
                visits += (f + self.cached.ax_ff.len()) as u32;
                if use_rec && !self.w_rec.is_empty() && !self.cached.ax_rec.is_empty() {
                    let rrow = j * h;
                    for &(i, rv) in &self.cached.ax_rec {
                        if i != j { self.w_rec[rrow + i] = (self.w_rec[rrow + i] + sr * dh * rv).clamp(-W_REC_MAX, W_REC_MAX); }
                    }
                    visits += self.cached.ax_rec.len() as u32;
                }
                if use_td && !self.w_td.is_empty() && !self.cached.td_in.is_empty() {
                    let trow = j * self.cached.td_dim;
                    for &(i, tv) in &self.cached.td_in {
                        self.w_td[trow + i] = (self.w_td[trow + i] + st * dh * tv).clamp(-W_TD_MAX, W_TD_MAX);
                    }
                    visits += self.cached.td_in.len() as u32;
                }
            }
            let rho = self.spec.top_k as f32 / h as f32;
            let mut hd = vec![0.0f32; h];
            for &(j, v) in &self.cached.h_minus { hd[j] = v; }
            for j in 0..h { self.theta[j] = (self.theta[j] + ETA_THETA * (hd[j] - rho)).clamp(-THETA_MAX, THETA_MAX); }
        }
        (diffs, flipped, visits)
    }

    /// Project a zone's contrastive flips back into its immediate input space (for `Z2 -> Z1`).
    fn project_flips_back(&self, diffs: &[(usize, f32)], out: &mut [f32]) -> u32 {
        let (d, f) = (self.in_dim, self.feat_dim());
        for &(j, dh) in diffs {
            let row = j * f;
            // Level 0 corresponds directly to the previous zone's instantaneous spikes.
            for (dst, &w) in out.iter_mut().take(d).zip(&self.w_ff[row..row + d]) {
                *dst += BETA_Z * dh * w;
            }
        }
        (diffs.len() * d) as u32
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ActionReadout {
    w_zones: Vec<Vec<f32>>, // per zone z: [input_dim * zone_dim]
    w_skip: Vec<f32>,       // [input_dim * input_dim] instantaneous lv0 skip only
    bias: Vec<f32>,
}

/// Per-tick diagnostic receipt returned by [`ZoneGraph::step`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneStepOut {
    pub tick: u64,
    pub predicted_probs: Vec<f32>,
    pub flipped_by_zone: Vec<u32>,
    pub edge_visits: u32,
}

/// Extensible `N`-zone sparse spiking graph (`zones: Vec<Zone>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneGraph {
    config: ZoneGraphConfig,
    tick: u64,
    has_prev: bool,
    prev_obs: Vec<u8>,
    obs_mean: Vec<f32>,
    p01: Vec<f32>,
    p11: Vec<f32>,
    l_base: Vec<f64>,
    l_persist: Vec<f64>,
    l_model: Vec<f64>,
    skill_steps: u64,
    zones: Vec<Zone>,
    heads: Vec<ActionReadout>,
}

impl ZoneGraph {
    pub fn new(config: ZoneGraphConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let (d, na, nz) = (config.input_dim, usize::from(config.num_actions), config.zones.len());
        let mut rng = SplitMix64(config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
        let mut zones = Vec::with_capacity(nz);
        for zi in 0..nz {
            let in_dim = if zi == 0 { d } else { config.zones[zi - 1].dim };
            let td_dim = if zi + 1 < nz { config.zones[zi + 1].dim } else { 0 };
            zones.push(Zone::new(config.zones[zi].clone(), in_dim, td_dim, &mut rng));
        }
        let heads = (0..na).map(|_| ActionReadout {
            w_zones: config.zones.iter().map(|z| vec![0.0; d * z.dim]).collect(),
            w_skip: vec![0.0; d * d],
            bias: vec![0.0; d],
        }).collect();
        let ln2 = 2.0f64.ln();
        Ok(Self {
            config, tick: 0, has_prev: false, prev_obs: vec![0; d], obs_mean: vec![0.0; d],
            p01: vec![0.5; d], p11: vec![0.5; d],
            l_base: vec![ln2; d], l_persist: vec![ln2; d], l_model: vec![ln2; d], skill_steps: 0,
            zones, heads,
        })
    }

    pub fn num_zones(&self) -> usize { self.zones.len() }
    pub fn zone_dim(&self, z: usize) -> usize { self.zones[z].spec.dim }
    pub fn zone_spikes(&self, z: usize) -> &[(usize, f32)] { &self.zones[z].last_spikes }
    pub fn set_zone_muted(&mut self, z: usize, muted: bool) { self.zones[z].muted = muted; }
    pub fn zone_state(&self, z: usize) -> ZoneDynamicState { self.zones[z].export_dynamic() }
    pub fn set_zone_state(&mut self, z: usize, st: ZoneDynamicState) { self.zones[z].import_dynamic(st); }
    pub fn skill_gates(&self) -> Vec<f32> { (0..self.config.input_dim).map(|i| self.skill_gate(i)).collect() }

    fn skill_gate(&self, i: usize) -> f32 {
        if self.skill_steps < SKILL_WARMUP { return 0.0; }
        let lref = self.l_base[i].min(self.l_persist[i]);
        let rel = (lref - self.l_model[i]) / lref.max(0.01);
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

    pub fn missing(&mut self) {
        self.has_prev = false;
        self.prev_obs.fill(0);
        for z in &mut self.zones { z.clear_dynamic(); }
    }

    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> {
        self.validate_obs(opening)?;
        self.missing();
        self.advance_all(opening, false, false);
        self.prev_obs.copy_from_slice(opening);
        self.has_prev = true;
        Ok(())
    }

    /// Strictly read-only 1-step prediction from the current emergent zone assemblies (`&self`).
    pub fn query(&self, action: u16) -> Result<Vec<f32>, CoreError> {
        if action >= self.config.num_actions {
            return Err(CoreError::InvalidAction { action, num_actions: self.config.num_actions });
        }
        let mut out = vec![0.5f32; self.config.input_dim];
        if self.has_prev { self.predict_cached(action, &mut out); }
        Ok(out)
    }

    fn predict_cached(&self, action: u16, out: &mut [f32]) -> u32 {
        let d = self.config.input_dim;
        let hd = &self.heads[usize::from(action)];
        let mut visits = 0u32;
        let skip_act: Vec<(usize, f32)> = self.prev_obs.iter().enumerate()
            .filter_map(|(i, &b)| {
                let q = f32::from(b) - self.obs_mean[i];
                (q.abs() >= DEADZONE).then_some((i, q))
            }).collect();
        for (di, dst) in out.iter_mut().enumerate().take(d) {
            let mut logit = hd.bias[di];
            for (zi, z) in self.zones.iter().enumerate() {
                if z.muted { continue; }
                let row = di * z.spec.dim;
                for &(j, hv) in &z.cached.h_minus { logit += hd.w_zones[zi][row + j] * hv; }
            }
            let srow = di * d;
            for &(i, sv) in &skip_act { logit += hd.w_skip[srow + i] * sv; }
            *dst = sigmoid(logit);
        }
        for z in &self.zones { if !z.muted { visits += (d * z.cached.h_minus.len()) as u32; } }
        visits + (d * skip_act.len()) as u32
    }

    fn advance_all(&mut self, obs: &[u8], had_prev: bool, learn_bg: bool) -> u32 {
        let (nz, abl, mode) = (self.zones.len(), self.config.ablations, self.config.mode);
        let prev_top: Vec<Vec<(usize, f32)>> = (0..nz)
            .map(|zi| if zi + 1 < nz && !self.zones[zi + 1].muted { self.zones[zi + 1].last_spikes.clone() } else { Vec::new() })
            .collect();
        let mut cur_in: Vec<f32> = obs.iter().map(|&b| f32::from(b)).collect();
        let mut visits = 0u32;
        for zi in 0..nz {
            let use_rec = !abl.no_rec;
            let use_hebb = !abl.no_hebb_rec && !(zi > 0 && abl.fixed_upper);
            let use_td = !abl.no_td_ctx;
            visits += self.zones[zi].advance(&cur_in, had_prev, &prev_top[zi], use_rec, use_td, use_hebb, learn_bg, mode);
            let mut next_in = vec![0.0f32; self.zones[zi].spec.dim];
            if !self.zones[zi].muted {
                for &(j, v) in &self.zones[zi].last_spikes { next_in[j] = v; }
            }
            cur_in = next_in;
        }
        visits
    }

    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) -> Result<ZoneStepOut, CoreError> {
        if let Some(a) = prev_action && a >= self.config.num_actions {
            return Err(CoreError::InvalidAction { action: a, num_actions: self.config.num_actions });
        }
        let Some(s_curr) = obs else {
            self.tick += 1;
            self.missing();
            return Ok(ZoneStepOut {
                tick: self.tick, predicted_probs: vec![0.5; self.config.input_dim],
                flipped_by_zone: vec![0; self.zones.len()], edge_visits: 0,
            });
        };
        self.validate_obs(s_curr)?;
        self.tick += 1;
        let (d, nz, abl, mode) = (self.config.input_dim, self.zones.len(), self.config.ablations, self.config.mode);
        let mut pred = vec![0.5f32; d];
        let mut flipped = vec![0u32; nz];
        let mut visits = 0u32;
        let atv = self.has_prev && prev_action.is_some();

        if let (true, Some(a)) = (self.has_prev, prev_action) {
            visits += self.predict_cached(a, &mut pred);
            if learn {
                for i in 0..d {
                    let pb = self.obs_mean[i].clamp(BASE_EPS, 1.0 - BASE_EPS);
                    let pp = (if self.prev_obs[i] == 1 { self.p11[i] } else { self.p01[i] }).clamp(BASE_EPS, 1.0 - BASE_EPS);
                    self.l_base[i] += ALPHA_SKILL * (bce(s_curr[i], pb) - self.l_base[i]);
                    self.l_persist[i] += ALPHA_SKILL * (bce(s_curr[i], pp) - self.l_persist[i]);
                    self.l_model[i] += ALPHA_SKILL * (bce(s_curr[i], pred[i]) - self.l_model[i]);
                    if self.prev_obs[i] == 1 { self.p11[i] += ALPHA_PERSIST * (f32::from(s_curr[i]) - self.p11[i]); }
                    else { self.p01[i] += ALPHA_PERSIST * (f32::from(s_curr[i]) - self.p01[i]); }
                }
                self.skill_steps += 1;

                let mut delta = vec![0.0f32; d];
                let (mut any_d, mut any_fb) = (false, false);
                for i in 0..d {
                    delta[i] = f32::from(s_curr[i]) - pred[i];
                    if delta[i].abs() > RAW_EPS { any_d = true; if self.skill_gate(i) > 0.0 { any_fb = true; } }
                }

                // Local top-down contrastive phase (`Z_{N-1} -> ... -> Z_0`, zero global autodiff).
                if any_fb {
                    let mut carry: Vec<f32> = Vec::new();
                    for zi in (0..nz).rev() {
                        let h = self.zones[zi].spec.dim;
                        let mut du = vec![0.0f32; h];
                        if !self.zones[zi].muted {
                            let wz = &self.heads[usize::from(a)].w_zones[zi];
                            for (di, &dd) in delta.iter().enumerate() {
                                let gd = self.skill_gate(di);
                                if dd == 0.0 || gd == 0.0 { continue; }
                                let sc = BETA_FB * gd * dd;
                                let row = di * h;
                                for (dst, &w) in du.iter_mut().zip(&wz[row..row + h]) { *dst += sc * w; }
                                visits += h as u32;
                            }
                        }
                        if carry.len() == h {
                            for (dst, &c) in du.iter_mut().zip(&carry) { *dst += c; }
                        }
                        let plastic = !(zi > 0 && abl.fixed_upper);
                        let (diffs, fl, ev) = self.zones[zi].apply_contrastive(&du, mode, plastic, !abl.no_rec, !abl.no_td_ctx);
                        flipped[zi] = fl;
                        visits += ev;
                        carry = if zi > 0 && !abl.no_upper_fb && !diffs.is_empty() {
                            let mut back = vec![0.0f32; self.zones[zi - 1].spec.dim];
                            visits += self.zones[zi].project_flips_back(&diffs, &mut back);
                            back
                        } else { Vec::new() };
                    }
                }

                if any_d {
                    let skip_act: Vec<(usize, f32)> = self.prev_obs.iter().enumerate()
                        .filter_map(|(i, &b)| { let q = f32::from(b) - self.obs_mean[i]; (q.abs() >= DEADZONE).then_some((i, q)) })
                        .collect();
                    let n_skip = 1.0 + skip_act.iter().map(|&(_, v)| v * v).sum::<f32>();
                    let tot_k: f32 = self.zones.iter().filter(|z| !z.muted).map(|z| z.spec.top_k as f32).sum();
                    let (sh, ss, keep) = (ETA_O / (1.0 + tot_k), ETA_O / n_skip, 1.0 - LAMBDA_O);
                    let hd = &mut self.heads[usize::from(a)];
                    for (di, &dd) in delta.iter().enumerate() {
                        if dd == 0.0 { continue; }
                        hd.bias[di] = (hd.bias[di] * keep + ETA_O * dd).clamp(-W_MAX, W_MAX);
                        for (zi, z) in self.zones.iter().enumerate() {
                            if z.muted { continue; }
                            let row = di * z.spec.dim;
                            for &(j, hv) in &z.cached.h_minus {
                                hd.w_zones[zi][row + j] = (hd.w_zones[zi][row + j] * keep + sh * dd * hv).clamp(-W_MAX, W_MAX);
                            }
                        }
                        let srow = di * d;
                        for &(i, sv) in &skip_act {
                            hd.w_skip[srow + i] = (hd.w_skip[srow + i] * keep + ss * dd * sv).clamp(-W_MAX, W_MAX);
                        }
                    }
                    visits += (d * (skip_act.len() + tot_k as usize)) as u32;
                }
            }
        }

        let learn_bg = learn && (atv || !self.has_prev);
        if learn && atv {
            for i in 0..d { self.obs_mean[i] += ALPHA_BG * (f32::from(s_curr[i]) - self.obs_mean[i]); }
        }
        visits += self.advance_all(s_curr, self.has_prev, learn_bg);
        self.prev_obs.copy_from_slice(s_curr);
        self.has_prev = true;

        Ok(ZoneStepOut { tick: self.tick, predicted_probs: pred, flipped_by_zone: flipped, edge_visits: visits })
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string()))
    }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let g: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        g.config.validate()?;
        Ok(g)
    }
}

fn select_k(u: &[f32], theta: &[f32], k: usize, mode: Mode, out: &mut Vec<(usize, f32)>) {
    out.clear();
    let mut best = [(0usize, f32::NEG_INFINITY); 17];
    if k < best.len() {
        let mut len = 0usize;
        for (j, (&uj, &tj)) in u.iter().zip(theta).enumerate() {
            let c = (j, uj - tj);
            if len < k { best[len] = c; len += 1; }
            else if better(c, best[len - 1]) { best[len - 1] = c; }
            else { continue; }
            let mut p = len - 1;
            while p > 0 && better(best[p], best[p - 1]) { best.swap(p, p - 1); p -= 1; }
        }
        for &(j, sc) in &best[..len] { out.push((j, if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(sc) })); }
    } else {
        let mut sc: Vec<(usize, f32)> = u.iter().zip(theta).enumerate().map(|(j, (&uj, &tj))| (j, uj - tj)).collect();
        sc.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(j, v) in sc.iter().take(k) { out.push((j, if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(v) })); }
    }
}

#[inline] fn better(a: (usize, f32), b: (usize, f32)) -> bool { a.1 > b.1 || (a.1 == b.1 && a.0 < b.0) }
#[inline] fn sigmoid(x: f32) -> f32 { if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) } }
#[inline] fn bce(y: u8, p: f32) -> f64 { let pc = f64::from(p).clamp(PROB_EPS, 1.0 - PROB_EPS); if y == 1 { -pc.ln() } else { -(1.0 - pc).ln() } }

struct SplitMix64(u64);
impl SplitMix64 {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_is_read_only_and_checkpoint_continues_identically() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut a = ZoneGraph::new(ZoneGraphConfig::two_zone(8, 2, 3440, mode)).unwrap();
            a.reconnect(&[1, 0, 0, 0, 1, 0, 1, 0]).unwrap();
            for t in 0..40usize {
                let mut obs = [0u8; 8];
                obs[t % 3] = 1; obs[4 + (t % 3)] = 1;
                a.step(if t == 17 { None } else { Some(&obs) }, if t == 18 { None } else { Some((t % 2) as u16) }, true).unwrap();
            }
            let snap = a.save_bytes().unwrap();
            let _ = a.query(0).unwrap();
            let _ = a.query(1).unwrap();
            assert_eq!(a.save_bytes().unwrap(), snap);
            let mut b = ZoneGraph::load_bytes(&snap).unwrap();
            for t in 40..90usize {
                let mut obs = [0u8; 8];
                obs[(t * 2) % 3] = 1; obs[7] = (t % 2) as u8;
                assert_eq!(a.step(Some(&obs), Some((t % 2) as u16), t % 2 == 0).unwrap(),
                           b.step(Some(&obs), Some((t % 2) as u16), t % 2 == 0).unwrap());
            }
        }
    }

    #[test]
    fn horizontal_recurrence_diagonal_stays_zero_and_missing_clears_traces() {
        let mut g = ZoneGraph::new(ZoneGraphConfig::two_zone(6, 2, 7, Mode::SpikingBinary)).unwrap();
        g.reconnect(&[1, 1, 0, 0, 0, 0]).unwrap();
        for t in 0..80usize {
            let obs = [u8::from(t % 2 == 0), 1, 0, 0, 0, u8::from(t % 3 == 0)];
            g.step(Some(&obs), Some((t % 2) as u16), true).unwrap();
        }
        let z2 = &g.zones[1];
        for i in 0..z2.spec.dim { assert_eq!(z2.w_rec[i * z2.spec.dim + i], 0.0); }
        g.missing();
        assert!(g.zones[1].rec_trace.iter().all(|&v| v == 0.0));
        assert!(g.zones[0].in_traces.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn supports_three_or_more_isomorphic_zones() {
        let mut cfg = ZoneGraphConfig::two_zone(6, 2, 99, Mode::SpikingBinary);
        cfg.zones.push(ZoneSpec { dim: 32, top_k: 4, alphas: vec![1.0, 0.125], rec_alpha: 0.1, plastic: true, hebb_rec: false, init_scale: 0.15 });
        let mut g = ZoneGraph::new(cfg).unwrap();
        assert_eq!(g.num_zones(), 3);
        g.reconnect(&[1, 0, 1, 0, 0, 0]).unwrap();
        let o = g.step(Some(&[0, 1, 0, 1, 0, 1]), Some(1), true).unwrap();
        assert_eq!(o.flipped_by_zone.len(), 3);
        assert_eq!(g.zone_spikes(2).len(), 4);
    }
}
