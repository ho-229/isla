//! Opt-in isomorphic multi-zone sparse spiking graph (`Stage 3.1 v4`: `Zone` + emergent `Assembly`).
//!
//! - [`Zone`]: fixed neuron pool sharing local thresholded `top-k` competition, adaptation, and timescales.
//! - `Assembly`: transient sparse subset of co-firing neurons emerging dynamically for input + history.
//!
//! Zero backprop, zero external ML deps; `Mode::SpikingBinary` primary, `Mode::SparseScalar` reference.

use crate::CoreError;
use crate::graph::Mode;
use crate::percept::{AuthorityGate, sm_unit, sparse_topk};
use serde::{Deserialize, Serialize};

const ALPHA_BG: f32 = 1.0 / 256.0; const ALPHA_SKILL: f64 = 1.0 / 256.0; const ALPHA_PERSIST: f32 = 1.0 / 64.0;
const DEADZONE: f32 = 0.04; const WEBER_SLOPE: f32 = 0.08; const GAIN_CAP: f32 = 2.5;
const FIRE_THRESH: f32 = 0.15; const ADAPT_DECAY: f32 = 0.85; const ADAPT_INC: f32 = 0.15; const ADAPT_GAIN: f32 = 0.65;
const SKILL_WARMUP: u64 = 64; const BETA_FB: f32 = 0.75; const BETA_Z: f32 = 0.50;
const FB_CAP: f32 = 0.50; const TD_CAP: f32 = 0.50; const HEBB_DRIVE_MIN: f32 = 2.0; const FB_ERR_MIN: f32 = 0.08;
const ETA_H: f32 = 0.40; const ETA_REC_H: f32 = 0.40; const ETA_TD: f32 = 0.12;
const ETA_HEBB: f32 = 0.02; const ETA_O: f32 = 0.60; const ETA_THETA: f32 = 0.015;
const LAMBDA_IN: f32 = 3e-3; const LAMBDA_REC: f32 = 5e-3; const LAMBDA_O: f32 = 1e-4;
const W_MAX: f32 = 6.0; const W_REC_MAX: f32 = 0.80; const W_TD_MAX: f32 = 1.50; const THETA_MAX: f32 = 4.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneSpec {
    pub dim: usize, pub top_k: usize, pub alphas: Vec<f32>,
    pub delays: Vec<usize>, pub delay_alpha: f32, pub rec_alpha: f32,
    pub plastic: bool, pub hebb_rec: bool, pub init_scale: f32, pub dend_gain: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZoneAblations {
    pub no_rec: bool, pub no_hebb_rec: bool, pub no_delay: bool, pub no_dend_gate: bool,
    pub fixed_upper: bool, pub with_upper_fb: bool, pub no_td_ctx: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneGraphConfig {
    pub input_dim: usize, pub num_actions: u16, pub seed: u64,
    pub mode: Mode, pub zones: Vec<ZoneSpec>, pub ablations: ZoneAblations,
}

impl ZoneGraphConfig {
    pub fn two_zone(input_dim: usize, num_actions: u16, seed: u64, mode: Mode) -> Self {
        Self {
            input_dim, num_actions, seed, mode, ablations: ZoneAblations::default(),
            zones: vec![
                ZoneSpec { dim: 64, top_k: 8, alphas: vec![1.0, 0.5], delays: Vec::new(), delay_alpha: 0.0, rec_alpha: 0.0, plastic: true, hebb_rec: false, init_scale: 0.25, dend_gain: 0.0 },
                ZoneSpec { dim: 64, top_k: 8, alphas: vec![1.0, 0.25, 0.0625], delays: vec![0, 2, 4, 8], delay_alpha: 0.25, rec_alpha: 0.20, plastic: true, hebb_rec: false, init_scale: 0.18, dend_gain: 1.0 },
            ],
        }
    }

    pub fn single_zone(input_dim: usize, num_actions: u16, seed: u64, mode: Mode, alphas: Vec<f32>) -> Self {
        Self {
            input_dim, num_actions, seed, mode, ablations: ZoneAblations::default(),
            zones: vec![ZoneSpec { dim: 64, top_k: 8, alphas, delays: Vec::new(), delay_alpha: 0.0, rec_alpha: 0.0, plastic: true, hebb_rec: false, init_scale: 0.25, dend_gain: 0.0 }],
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

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ZonePassCache {
    pub u_minus: Vec<f32>, pub h_minus: Vec<(usize, f32)>,
    pub ax_ff: Vec<(usize, f32)>, pub nx_ff: f32,
    pub ax_rec: Vec<(usize, f32)>, pub nx_rec: f32, pub td_in: Vec<(usize, f32)>,
    pub u_fast: Vec<f32>, pub u_hist: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneDynamicState {
    pub in_traces: Vec<f32>, pub delay_ring: Vec<f32>, pub delay_head: usize,
    pub rec_trace: Vec<f32>, pub adapt: Vec<f32>,
    pub last_spikes: Vec<(usize, f32)>, pub cached: ZonePassCache,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Zone {
    pub spec: ZoneSpec, pub in_dim: usize, pub td_dim: usize, pub use_delay: bool, pub muted: bool,
    w_ff: Vec<f32>, w_rec: Vec<f32>, w_td: Vec<f32>, bias: Vec<f32>, theta: Vec<f32>,
    in_mean: Vec<f32>, raw_mean: Vec<f32>, rec_mean: Vec<f32>, dyn_st: ZoneDynamicState,
}

impl Zone {
    fn new(spec: ZoneSpec, in_dim: usize, td_dim: usize, no_delay: bool, rng: &mut SplitMix64) -> Self {
        let use_delay = !spec.delays.is_empty() && !no_delay;
        let levels = if use_delay { spec.delays.len() + 1 } else { spec.alphas.len() };
        let (feat, d, sc) = (levels * in_dim, spec.dim, spec.init_scale);
        let ring_len = if use_delay { spec.delays.iter().copied().max().unwrap_or(0) + 1 } else { 0 };
        Self {
            w_ff: (0..d * feat).map(|_| sc * (2.0 * rng.unit() - 1.0)).collect(),
            w_rec: if spec.rec_alpha > 0.0 { vec![0.0; d * d] } else { Vec::new() },
            w_td: if td_dim > 0 { vec![0.0; d * td_dim] } else { Vec::new() },
            bias: vec![0.0; d], theta: vec![0.0; d],
            in_mean: vec![0.0; feat], raw_mean: vec![0.0; in_dim], rec_mean: vec![0.0; d],
            dyn_st: ZoneDynamicState {
                in_traces: vec![0.0; feat], delay_ring: vec![0.0; ring_len * in_dim], delay_head: 0,
                rec_trace: vec![0.0; d], adapt: vec![0.0; d], last_spikes: Vec::new(), cached: ZonePassCache::default(),
            },
            spec, in_dim, td_dim, use_delay, muted: false,
        }
    }

    #[inline] fn levels(&self) -> usize { if self.use_delay { self.spec.delays.len() + 1 } else { self.spec.alphas.len() } }
    #[inline] fn feat_dim(&self) -> usize { self.levels() * self.in_dim }

    fn clear_dynamic(&mut self) {
        let s = &mut self.dyn_st;
        s.in_traces.fill(0.0); s.delay_ring.fill(0.0); s.delay_head = 0;
        s.rec_trace.fill(0.0); s.adapt.fill(0.0); s.last_spikes.clear(); s.cached = ZonePassCache::default();
    }

    fn advance(&mut self, raw_in: &[f32], had_prev: bool, td_spikes: &[(usize, f32)],
               use_rec: bool, use_td: bool, use_hebb: bool, use_dend: bool, learn_bg: bool, mode: Mode) -> u32 {
        let (d, h, lv_cnt) = (self.in_dim, self.spec.dim, self.levels());
        let st = &mut self.dyn_st;
        let (rlen, prev) = if self.use_delay { (st.delay_ring.len() / d, st.delay_head) } else { (0, 0) };
        if self.use_delay {
            if had_prev { st.delay_head = (st.delay_head + 1) % rlen; } else { st.delay_ring.fill(0.0); st.delay_head = 0; }
            let (dec, cur_off) = (1.0 - self.spec.delay_alpha, st.delay_head * d);
            for (i, &ri) in raw_in.iter().enumerate() {
                st.delay_ring[cur_off + i] = ((if had_prev { dec * st.delay_ring[prev * d + i] } else { 0.0 }) + ri).min(1.0);
            }
        }
        for lv in 0..lv_cnt {
            let dst = lv * d;
            for (i, &ri) in raw_in.iter().enumerate() {
                let r = if self.use_delay && lv < self.spec.delays.len() {
                    st.delay_ring[((st.delay_head + rlen - self.spec.delays[lv]) % rlen) * d + i]
                } else {
                    let al = if self.use_delay { *self.spec.alphas.last().unwrap() } else { self.spec.alphas[lv] };
                    ((if had_prev { (1.0 - al) * st.in_traces[dst + i] } else { 0.0 }) + ri).min(1.0)
                };
                st.in_traces[dst + i] = r;
                if learn_bg { self.in_mean[dst + i] += ALPHA_BG * (r - self.in_mean[dst + i]); }
            }
        }
        if learn_bg { for i in 0..d { self.raw_mean[i] += ALPHA_BG * (raw_in[i] - self.raw_mean[i]); } }

        let (f, mut ax_ff, mut n2_ff) = (lv_cnt * d, Vec::with_capacity(lv_cnt * d), 0.0f32);
        for lv in 0..lv_cnt {
            for i in 0..d {
                let idx = lv * d + i;
                let q = st.in_traces[idx] - self.in_mean[idx];
                let dz = if lv == 0 && !self.use_delay { DEADZONE } else { DEADZONE + WEBER_SLOPE * self.in_mean[idx] };
                if q.abs() >= dz {
                    let qv = (q * (1.0 + 2.0 * (1.0 - 2.0 * self.raw_mean[i]).max(0.0))).clamp(-GAIN_CAP, GAIN_CAP);
                    ax_ff.push((idx, qv));
                    n2_ff += qv * qv;
                }
            }
        }
        let rec_on = use_rec && !self.w_rec.is_empty() && had_prev;
        let (mut ax_rec, mut n2_rec) = (Vec::new(), 0.0f32);
        if rec_on {
            for i in 0..h {
                let q = st.rec_trace[i] - self.rec_mean[i];
                if q.abs() >= DEADZONE { ax_rec.push((i, q)); n2_rec += q * q; }
            }
        }

        let (dend_g, mut u_fast, mut u_hist) = (if use_dend && lv_cnt > 1 { self.spec.dend_gain } else { 0.0 }, vec![0.0f32; h], vec![0.0f32; h]);
        let mut visits = if dend_g > 0.0 {
            let sp = ax_ff.partition_point(|&(idx, _)| idx < d);
            add_sparse_mv(&mut u_fast, &self.w_ff, f, &ax_ff[..sp], false, None) + add_sparse_mv(&mut u_hist, &self.w_ff, f, &ax_ff[sp..], false, None)
        } else { add_sparse_mv(&mut u_fast, &self.w_ff, f, &ax_ff, false, None) };
        if rec_on && !ax_rec.is_empty() { visits += add_sparse_mv(&mut u_hist, &self.w_rec, h, &ax_rec, true, None); }
        let mut u: Vec<f32> = (0..h).map(|j| self.bias[j] - ADAPT_GAIN * st.adapt[j] + u_fast[j] + u_hist[j] + if dend_g > 0.0 { dend_g * u_fast[j].clamp(-2.0, 2.0) * u_hist[j].clamp(-2.0, 2.0) } else { 0.0 }).collect();
        let td_in = if use_td && !self.w_td.is_empty() && !td_spikes.is_empty() {
            visits += add_sparse_mv(&mut u, &self.w_td, self.td_dim, td_spikes, false, Some(TD_CAP));
            td_spikes.to_vec()
        } else { Vec::new() };

        let mut hm = Vec::with_capacity(self.spec.top_k);
        select_k(&u, &self.theta, self.spec.top_k, mode, &mut hm);

        // Centered covariance zero-diagonal horizontal Hebb rule (co-active +, rival -).
        if learn_bg && use_hebb && rec_on && self.spec.hebb_rec && self.spec.plastic && n2_ff >= HEBB_DRIVE_MIN && !hm.is_empty() {
            let (keep, rho) = (1.0 - LAMBDA_REC, self.spec.top_k as f32 / h as f32);
            let mut act = vec![0.0f32; h];
            for &(m, vm) in &hm { act[m] = vm; }
            for &(j, vj) in &hm {
                let row = j * h;
                for (m, &am) in act.iter().enumerate() {
                    if m != j {
                        let dw = if am > 0.0 { (1.0 - rho) * vj * am } else { -rho * vj };
                        self.w_rec[row + m] = (self.w_rec[row + m] * keep + ETA_HEBB * dw).clamp(-W_REC_MAX, W_REC_MAX);
                    }
                }
            }
            visits += (hm.len() * h) as u32;
        }

        for a in &mut st.adapt { *a = if had_prev { *a * ADAPT_DECAY } else { 0.0 }; }
        for &(j, v) in &hm { st.adapt[j] = (st.adapt[j] + ADAPT_INC * v).min(1.0); }
        if !self.w_rec.is_empty() {
            let dec = 1.0 - self.spec.rec_alpha;
            for r in &mut st.rec_trace { *r = if had_prev { *r * dec } else { 0.0 }; }
            for &(j, v) in &hm { st.rec_trace[j] = (st.rec_trace[j] + v).min(1.0); }
            if learn_bg { for i in 0..h { self.rec_mean[i] += ALPHA_BG * (st.rec_trace[i] - self.rec_mean[i]); } }
        }
        st.last_spikes = hm.clone();
        st.cached = ZonePassCache { u_minus: u, h_minus: hm, ax_ff, nx_ff: 1.0 + n2_ff, ax_rec, nx_rec: 1.0 + n2_rec, td_in, u_fast, u_hist };
        visits
    }

    fn apply_contrastive(&mut self, du: &[f32], mode: Mode, plastic: bool, use_rec: bool, use_td: bool, use_dend: bool) -> (Vec<(usize, f32)>, u32, u32) {
        let (h, f, c) = (self.spec.dim, self.feat_dim(), &self.dyn_st.cached);
        let u_plus: Vec<f32> = c.u_minus.iter().zip(du).map(|(&u, &d)| u + d.clamp(-FB_CAP, FB_CAP)).collect();
        let mut diffs = Vec::with_capacity(self.spec.top_k);
        select_k(&u_plus, &self.theta, self.spec.top_k, mode, &mut diffs);
        for &(j, vm) in &c.h_minus {
            if let Some(e) = diffs.iter_mut().find(|e| e.0 == j) { e.1 -= vm; } else { diffs.push((j, -vm)); }
        }
        diffs.retain(|&(_, dh)| dh != 0.0);
        let (flipped, mut visits) = (diffs.len() as u32, 0u32);
        if plastic && self.spec.plastic {
            let (sw, keep, sr, st) = (ETA_H / c.nx_ff, 1.0 - LAMBDA_IN, ETA_REC_H / c.nx_rec, ETA_TD / (1.0 + c.td_in.len() as f32));
            for &(j, dh) in &diffs {
                self.bias[j] = (self.bias[j] * keep + sw * dh).clamp(-1.0, 1.0);
                let row = j * f;
                for w in &mut self.w_ff[row..row + f] { *w *= keep; }
                let dg = if use_dend && self.levels() > 1 { self.spec.dend_gain } else { 0.0 };
                let (mf, mh) = if dg > 0.0 { ((1.0 + dg * c.u_hist[j].clamp(-2.0, 2.0)).clamp(-2.5, 2.5), (1.0 + dg * c.u_fast[j].clamp(-2.0, 2.0)).clamp(-2.5, 2.5)) } else { (1.0, 1.0) };
                for &(i, xv) in &c.ax_ff { self.w_ff[row + i] = (self.w_ff[row + i] + sw * dh * if i < self.in_dim { mf } else { mh } * xv).clamp(-W_MAX, W_MAX); }
                visits += (f + c.ax_ff.len()) as u32;
                if use_rec && !self.w_rec.is_empty() && !c.ax_rec.is_empty() {
                    for &(i, rv) in &c.ax_rec { if i != j { self.w_rec[j * h + i] = (self.w_rec[j * h + i] + sr * dh * mh * rv).clamp(-W_REC_MAX, W_REC_MAX); } }
                    visits += c.ax_rec.len() as u32;
                }
                if use_td && !self.w_td.is_empty() && !c.td_in.is_empty() {
                    for &(i, tv) in &c.td_in { self.w_td[j * self.td_dim + i] = (self.w_td[j * self.td_dim + i] + st * dh * tv).clamp(-W_TD_MAX, W_TD_MAX); }
                    visits += c.td_in.len() as u32;
                }
            }
        }
        (diffs, flipped, visits)
    }

    fn update_theta(&mut self) {
        let (h, rho, mut hd) = (self.spec.dim, self.spec.top_k as f32 / self.spec.dim as f32, vec![0.0f32; self.spec.dim]);
        for &(j, v) in &self.dyn_st.cached.h_minus { hd[j] = v; }
        for j in 0..h { self.theta[j] = (self.theta[j] + ETA_THETA * (hd[j] - rho)).clamp(0.0, THETA_MAX); }
    }

    fn project_flips_back(&self, diffs: &[(usize, f32)], out: &mut [f32]) -> u32 {
        let (d, f) = (self.in_dim, self.feat_dim());
        for &(j, dh) in diffs {
            for (dst, &w) in out.iter_mut().take(d).zip(&self.w_ff[j * f..j * f + d]) { *dst += BETA_Z * dh * w; }
        }
        (diffs.len() * d) as u32
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ActionReadout { w_zones: Vec<Vec<f32>>, w_skip: Vec<f32>, bias: Vec<f32> }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneStepOut { pub tick: u64, pub predicted_probs: Vec<f32>, pub flipped_by_zone: Vec<u32>, pub edge_visits: u32 }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneGraph {
    config: ZoneGraphConfig, tick: u64, has_prev: bool, prev_obs: Vec<u8>, obs_mean: Vec<f32>,
    p01: Vec<f32>, p11: Vec<f32>, l_base: Vec<f64>, l_persist: Vec<f64>, l_model: Vec<f64>,
    skill_steps: u64, zones: Vec<Zone>, heads: Vec<ActionReadout>,
}

impl ZoneGraph {
    pub fn new(config: ZoneGraphConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let (d, na, nz, ln2) = (config.input_dim, usize::from(config.num_actions), config.zones.len(), 2.0f64.ln());
        let mut rng = SplitMix64(config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
        let zones = (0..nz).map(|zi| Zone::new(
            config.zones[zi].clone(),
            if zi == 0 { d } else { config.zones[zi - 1].dim },
            if zi + 1 < nz { config.zones[zi + 1].dim } else { 0 },
            config.ablations.no_delay, &mut rng,
        )).collect();
        let heads = (0..na).map(|_| ActionReadout {
            w_zones: config.zones.iter().map(|z| vec![0.0; d * z.dim]).collect(),
            w_skip: vec![0.0; d * d], bias: vec![0.0; d],
        }).collect();
        Ok(Self {
            config, tick: 0, has_prev: false, prev_obs: vec![0; d], obs_mean: vec![0.0; d],
            p01: vec![0.5; d], p11: vec![0.5; d], l_base: vec![ln2; d], l_persist: vec![ln2; d],
            l_model: vec![ln2; d], skill_steps: 0, zones, heads,
        })
    }

    pub fn num_zones(&self) -> usize { self.zones.len() }
    pub fn zone_dim(&self, z: usize) -> usize { self.zones[z].spec.dim }
    pub fn zone_spikes(&self, z: usize) -> &[(usize, f32)] { &self.zones[z].dyn_st.last_spikes }
    pub fn set_zone_muted(&mut self, z: usize, muted: bool) { self.zones[z].muted = muted; }
    pub fn zone_state(&self, z: usize) -> ZoneDynamicState { self.zones[z].dyn_st.clone() }
    pub fn set_zone_state(&mut self, z: usize, st: ZoneDynamicState) { self.zones[z].dyn_st = st; }
    pub fn skill_gates(&self) -> Vec<f32> { (0..self.config.input_dim).map(|i| self.skill_gate(i)).collect() }

    fn skill_gate(&self, i: usize) -> f32 {
        if self.skill_steps < SKILL_WARMUP { return 0.0; }
        let lref = self.l_base[i].min(self.l_persist[i]);
        (((lref - self.l_model[i]) / lref.max(0.01) - 0.005) / 0.045).clamp(0.0, 1.0) as f32
    }

    fn validate_obs(&self, obs: &[u8]) -> Result<(), CoreError> {
        if obs.len() != self.config.input_dim { return Err(CoreError::LengthMismatch { expected: self.config.input_dim, got: obs.len() }); }
        for (index, &value) in obs.iter().enumerate() { if value > 1 { return Err(CoreError::NonBinaryCell { index, value }); } }
        Ok(())
    }

    pub fn missing(&mut self) { self.has_prev = false; self.prev_obs.fill(0); for z in &mut self.zones { z.clear_dynamic(); } }

    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> {
        self.validate_obs(opening)?;
        self.missing();
        self.advance_all(opening, false, false);
        self.prev_obs.copy_from_slice(opening);
        self.has_prev = true;
        Ok(())
    }

    pub fn query(&self, action: u16) -> Result<Vec<f32>, CoreError> {
        if action >= self.config.num_actions { return Err(CoreError::InvalidAction { action, num_actions: self.config.num_actions }); }
        let mut out = vec![0.5f32; self.config.input_dim];
        if self.has_prev { self.predict_cached(action, &mut out); }
        Ok(out)
    }

    fn skip_active(&self) -> Vec<(usize, f32)> {
        self.prev_obs.iter().enumerate().filter_map(|(i, &b)| { let q = f32::from(b) - self.obs_mean[i]; (q.abs() >= DEADZONE).then_some((i, q)) }).collect()
    }

    fn predict_cached(&self, action: u16, out: &mut [f32]) -> u32 {
        let (d, hd, skip) = (self.config.input_dim, &self.heads[usize::from(action)], self.skip_active());
        out[..d].copy_from_slice(&hd.bias[..d]);
        let mut visits = add_sparse_mv(&mut out[..d], &hd.w_skip, d, &skip, false, None);
        for (zi, z) in self.zones.iter().enumerate().filter(|(_, z)| !z.muted) {
            visits += add_sparse_mv(&mut out[..d], &hd.w_zones[zi], z.spec.dim, &z.dyn_st.cached.h_minus, false, None);
        }
        for dst in &mut out[..d] { *dst = sigmoid(*dst); }
        visits
    }

    fn advance_all(&mut self, obs: &[u8], had_prev: bool, learn_bg: bool) -> u32 {
        let (nz, abl, mode) = (self.zones.len(), self.config.ablations, self.config.mode);
        let prev_top: Vec<Vec<(usize, f32)>> = (0..nz)
            .map(|zi| if zi + 1 < nz && !self.zones[zi + 1].muted { self.zones[zi + 1].dyn_st.last_spikes.clone() } else { Vec::new() }).collect();
        let (mut cur_in, mut visits): (Vec<f32>, u32) = (obs.iter().map(|&b| f32::from(b)).collect(), 0);
        for zi in 0..nz {
            let use_hebb = !abl.no_hebb_rec && !(zi > 0 && abl.fixed_upper);
            visits += self.zones[zi].advance(&cur_in, had_prev, &prev_top[zi], !abl.no_rec, !abl.no_td_ctx, use_hebb, !abl.no_dend_gate, learn_bg, mode);
            let mut next_in = vec![0.0f32; self.zones[zi].spec.dim];
            if !self.zones[zi].muted { for &(j, v) in &self.zones[zi].dyn_st.last_spikes { next_in[j] = v; } }
            cur_in = next_in;
        }
        visits
    }

    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) -> Result<ZoneStepOut, CoreError> {
        if let Some(a) = prev_action && a >= self.config.num_actions { return Err(CoreError::InvalidAction { action: a, num_actions: self.config.num_actions }); }
        let Some(s_curr) = obs else {
            self.tick += 1; self.missing();
            return Ok(ZoneStepOut { tick: self.tick, predicted_probs: vec![0.5; self.config.input_dim], flipped_by_zone: vec![0; self.zones.len()], edge_visits: 0 });
        };
        self.validate_obs(s_curr)?;
        self.tick += 1;
        let (d, nz, abl, mode) = (self.config.input_dim, self.zones.len(), self.config.ablations, self.config.mode);
        let (mut pred, mut flipped, mut visits, atv) = (vec![0.5f32; d], vec![0u32; nz], 0u32, self.has_prev && prev_action.is_some());

        if let (true, Some(a)) = (self.has_prev, prev_action) {
            visits += self.predict_cached(a, &mut pred);
            if learn {
                for i in 0..d {
                    let pb = self.obs_mean[i].clamp(1e-3, 1.0 - 1e-3);
                    let pp = (if self.prev_obs[i] == 1 { self.p11[i] } else { self.p01[i] }).clamp(1e-3, 1.0 - 1e-3);
                    self.l_base[i] += ALPHA_SKILL * (bce(s_curr[i], pb) - self.l_base[i]);
                    self.l_persist[i] += ALPHA_SKILL * (bce(s_curr[i], pp) - self.l_persist[i]);
                    self.l_model[i] += ALPHA_SKILL * (bce(s_curr[i], pred[i]) - self.l_model[i]);
                    let p_slot = if self.prev_obs[i] == 1 { &mut self.p11[i] } else { &mut self.p01[i] };
                    *p_slot += ALPHA_PERSIST * (f32::from(s_curr[i]) - *p_slot);
                }
                self.skill_steps += 1;
                let (mut delta, mut any_d, mut any_fb) = (vec![0.0f32; d], false, false);
                for i in 0..d {
                    delta[i] = f32::from(s_curr[i]) - pred[i];
                    if delta[i].abs() > 1e-3 { any_d = true; if self.skill_gate(i) > 0.0 && delta[i].abs() >= FB_ERR_MIN { any_fb = true; } }
                }
                if any_fb {
                    let mut carry: Vec<f32> = Vec::new();
                    for zi in (0..nz).rev() {
                        let (h, mut du) = (self.zones[zi].spec.dim, vec![0.0f32; self.zones[zi].spec.dim]);
                        if !self.zones[zi].muted {
                            let wz = &self.heads[usize::from(a)].w_zones[zi];
                            for (di, &dd) in delta.iter().enumerate() {
                                let gd = self.skill_gate(di);
                                if dd.abs() >= FB_ERR_MIN && gd != 0.0 {
                                    let sc = BETA_FB * gd * dd;
                                    for (dst, &w) in du.iter_mut().zip(&wz[di * h..di * h + h]) { *dst += sc * w; }
                                    visits += h as u32;
                                }
                            }
                        }
                        if carry.len() == h { for (dst, &c) in du.iter_mut().zip(&carry) { *dst += c; } }
                        let (diffs, fl, ev) = self.zones[zi].apply_contrastive(&du, mode, !(zi > 0 && abl.fixed_upper), !abl.no_rec, !abl.no_td_ctx, !abl.no_dend_gate);
                        flipped[zi] = fl; visits += ev;
                        carry = if zi > 0 && abl.with_upper_fb && !diffs.is_empty() {
                            let mut back = vec![0.0f32; self.zones[zi - 1].spec.dim];
                            visits += self.zones[zi].project_flips_back(&diffs, &mut back);
                            back
                        } else { Vec::new() };
                    }
                }
                for (zi, z) in self.zones.iter_mut().enumerate() { if z.spec.plastic && !(zi > 0 && abl.fixed_upper) { z.update_theta(); } }
                if any_d {
                    let skip = self.skip_active();
                    let n_skip = 1.0 + skip.iter().map(|&(_, v)| v * v).sum::<f32>();
                    let tot_k: f32 = self.zones.iter().filter(|z| !z.muted).map(|z| z.spec.top_k as f32).sum();
                    let (sh, ss, keep, hd) = (ETA_O / (1.0 + tot_k), ETA_O / n_skip, 1.0 - LAMBDA_O, &mut self.heads[usize::from(a)]);
                    for (di, &dd) in delta.iter().enumerate() {
                        if dd == 0.0 { continue; }
                        hd.bias[di] = (hd.bias[di] * keep + ETA_O * dd).clamp(-W_MAX, W_MAX);
                        for (zi, z) in self.zones.iter().enumerate().filter(|(_, z)| !z.muted) {
                            let row = di * z.spec.dim;
                            for &(j, hv) in &z.dyn_st.cached.h_minus { hd.w_zones[zi][row + j] = (hd.w_zones[zi][row + j] * keep + sh * dd * hv).clamp(-W_MAX, W_MAX); }
                        }
                        for &(i, sv) in &skip { hd.w_skip[di * d + i] = (hd.w_skip[di * d + i] * keep + ss * dd * sv).clamp(-W_MAX, W_MAX); }
                    }
                    visits += (d * (skip.len() + tot_k as usize)) as u32;
                }
            }
        }
        if learn && atv { for i in 0..d { self.obs_mean[i] += ALPHA_BG * (f32::from(s_curr[i]) - self.obs_mean[i]); } }
        visits += self.advance_all(s_curr, self.has_prev, learn && (atv || !self.has_prev));
        self.prev_obs.copy_from_slice(s_curr);
        self.has_prev = true;
        Ok(ZoneStepOut { tick: self.tick, predicted_probs: pred, flipped_by_zone: flipped, edge_visits: visits })
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let g: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        g.config.validate()?;
        Ok(g)
    }
}

fn add_sparse_mv(out: &mut [f32], w: &[f32], cols: usize, xs: &[(usize, f32)], skip_diag: bool, cap: Option<f32>) -> u32 {
    if xs.is_empty() { return 0; }
    for (j, dst) in out.iter_mut().enumerate() {
        let (row, mut acc) = (j * cols, 0.0f32);
        for &(i, xv) in xs { if !skip_diag || i != j { acc += w[row + i] * xv; } }
        *dst += match cap { Some(c) => acc.clamp(-c, c), None => acc };
    }
    (out.len() * xs.len()) as u32
}

fn select_k(u: &[f32], theta: &[f32], k: usize, mode: Mode, out: &mut Vec<(usize, f32)>) {
    out.clear();
    let better = |a: (usize, f32), b: (usize, f32)| a.1 > b.1 || (a.1 == b.1 && a.0 < b.0);
    for (j, (&uj, &tj)) in u.iter().zip(theta).enumerate() {
        let sc = uj - tj;
        if sc <= FIRE_THRESH { continue; }
        let c = (j, sc);
        if out.len() < k { out.push(c); } else if better(c, out[k - 1]) { out[k - 1] = c; } else { continue; }
        let mut p = out.len() - 1;
        while p > 0 && better(out[p], out[p - 1]) { out.swap(p, p - 1); p -= 1; }
    }
    for &mut (_, ref mut v) in out.iter_mut() { *v = if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(*v) }; }
}

#[inline] fn sigmoid(x: f32) -> f32 { if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) } }
#[inline] fn bce(y: u8, p: f32) -> f64 { let pc = f64::from(p).clamp(1e-4, 1.0 - 1e-4); if y == 1 { -pc.ln() } else { -(1.0 - pc).ln() } }

struct SplitMix64(u64);
impl SplitMix64 {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Minimal interpretable C1 slow working-memory maintenance zone (engineering persistent-activity
/// buffer with feed-forward lateral-inhibition reset on non-empty cue and exponential decay;
/// clears on `missing()` / `reconnect()` — not claimed as biological PFC equivalence).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextMemoryZone { dim: usize, gamma: f32, thresh: f32, mode: Mode, #[serde(default)] event_gated: bool, mem: Vec<f32>, age: u32, updates: u64 }
impl ContextMemoryZone {
    pub fn new(dim: usize, gamma: f32, thresh: f32, mode: Mode) -> Self { Self { dim, gamma, thresh, mode, event_gated: false, mem: vec![0.0; dim], age: 0, updates: 0 } }
    /// Enable event-gated bistable maintenance (hold active bits across blank ticks until next cue or `clear`).
    pub fn with_event_gate(mut self, enabled: bool) -> Self { self.event_gated = enabled; self }
    pub fn clear(&mut self) { self.mem.fill(0.0); self.age = 0; }
    pub fn step(&mut self, ctx_in: &[u8]) {
        if ctx_in.len() != self.dim { return; }
        if ctx_in.iter().any(|&b| b != 0) { for (m, &b) in self.mem.iter_mut().zip(ctx_in) { *m = if b != 0 { 1.0 } else { 0.0 }; } self.age = 0; self.updates = self.updates.saturating_add(1); }
        else { if !self.event_gated { for m in &mut self.mem { *m *= self.gamma; if *m < 1e-4 { *m = 0.0; } } } if self.is_active() { self.age = self.age.saturating_add(1); } }
    }
    #[inline] pub fn is_active(&self) -> bool { self.mem.iter().any(|&m| m >= self.thresh) }
    #[inline] pub fn active_count(&self) -> usize { self.mem.iter().filter(|&&m| m >= self.thresh).count() }
    #[inline] pub fn age(&self) -> u32 { self.age }
    #[inline] pub fn updates(&self) -> u64 { self.updates }
    pub fn write_bits_into(&self, dst: &mut [u8]) { for (d, &m) in dst.iter_mut().zip(&self.mem) { *d = u8::from(m >= self.thresh); } }
    pub fn active_bits(&self) -> Vec<u8> { self.mem.iter().map(|&m| u8::from(m >= self.thresh)).collect() }
    pub fn spikes(&self) -> Vec<(usize, f32)> { self.mem.iter().enumerate().filter(|&(_, &m)| m >= self.thresh).map(|(i, &m)| (i, if self.mode == Mode::SpikingBinary { 1.0 } else { sigmoid(4.0 * m - 1.0) })).collect() }
}

const CONJ_K: usize = 4; pub(crate) const CONJ_HW: usize = 64; pub(crate) const CONJ_KW: usize = 8;
pub(crate) const CONJ_LR_W: f32 = 0.28; pub(crate) const CONJ_LR_S: f32 = 0.08; const CONJ_LR_C: f32 = 0.10;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct CoincMap { mode: Mode, slots: Vec<usize>, w_in: Vec<f32>, w_out: Vec<f32> }
impl CoincMap {
    pub(crate) fn new(classes: usize, seed: u64, mode: Mode) -> Self { Self::new_init(classes, 0.5, seed, mode) }
    pub(crate) fn new_init(classes: usize, init_p: f32, seed: u64, mode: Mode) -> Self {
        let (mut s, h) = (seed.wrapping_add(0x9e37_79b9_7f4a_7c15), classes * CONJ_K);
        let mut slots: Vec<usize> = (0..h).collect();
        for i in (1..h).rev() { slots.swap(i, (sm_unit(&mut s) * (i + 1) as f32) as usize % (i + 1)); }
        let (w_in, mut w_out): (Vec<f32>, Vec<f32>) = ((0..h).map(|_| 0.8 + 0.4 * sm_unit(&mut s)).collect(), vec![0.0; h]);
        for c in 0..classes { let sl = &slots[c * CONJ_K..(c + 1) * CONJ_K]; let w0 = init_p / sl.iter().map(|&j| Self::av(mode, w_in[j])).sum::<f32>().max(1e-6); for &j in sl { w_out[j] = w0; } }
        Self { mode, slots, w_in, w_out }
    }
    #[inline] fn av(mode: Mode, w: f32) -> f32 { if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(w) } }
    #[inline] pub(crate) fn predict(&self, class: usize) -> f32 { self.slots[class * CONJ_K..(class + 1) * CONJ_K].iter().map(|&j| self.w_out[j] * Self::av(self.mode, self.w_in[j])).sum::<f32>().clamp(0.0, 1.0) }
    pub(crate) fn update(&mut self, class: usize, y: f32, lr: f32) {
        let (pred, base) = (self.predict(class), class * CONJ_K);
        let norm: f32 = (0..CONJ_K).map(|t| Self::av(self.mode, self.w_in[self.slots[base + t]]).powi(2)).sum();
        let step = (lr / norm.max(1e-6)) * (y - pred);
        for t in 0..CONJ_K { let j = self.slots[base + t]; self.w_out[j] = (self.w_out[j] + step * Self::av(self.mode, self.w_in[j])).clamp(-0.5, 1.5); }
    }
}

pub(crate) fn world_pred(w_in: &[f32], w_out: &[f32], hist: u8, ew_hist: f32, ew_base: f32, base_p: f32, mode: Mode) -> (f32, f32, f32, Vec<(usize, f32)>) {
    let mut x = [0u8; 12]; for b in 0..6 { x[b * 2 + usize::from((hist >> b) & 1)] = 1; }
    let act = sparse_topk(w_in, &x, CONJ_HW, 12, CONJ_KW, mode);
    let ph = act.iter().map(|&(j, v)| w_out[j] * v).sum::<f32>().clamp(0.0, 1.0);
    if ew_hist <= ew_base { (ph, ew_hist, ph, act) } else { (base_p, ew_base, ph, act) }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ConjUnit {
    w_in: Vec<f32>, w_out: Vec<f32>, base_p: f32, ew_hist: f32, ew_base: f32, hist: u8,
    s_p: Vec<f32>, s_eb: Vec<f32>, add_eb: Vec<f32>, c_maps: Vec<CoincMap>, gates: Vec<AuthorityGate>,
}
impl ConjUnit {
    fn new(na: usize, ml: usize, np: usize, seed: u64, mode: Mode) -> Self {
        let mut s = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        let w0 = 0.5 / (CONJ_KW as f32 * if mode == Mode::SpikingBinary { 1.0 } else { 0.75 });
        let c_maps = (0..np).map(|pi| CoincMap::new(na * na, seed.wrapping_mul(193).wrapping_add(pi as u64 + 31), mode)).collect();
        Self { w_in: (0..CONJ_HW * 12).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect(), w_out: vec![w0; CONJ_HW], base_p: 0.5, ew_hist: 0.25, ew_base: 0.25, hist: 0, s_p: vec![0.5; ml * na], s_eb: vec![0.25; ml], add_eb: vec![0.25; np], c_maps, gates: (0..np).map(|_| AuthorityGate::new(2)).collect() }
    }
    fn predict_world(&self, mode: Mode) -> (f32, f32, f32, Vec<(usize, f32)>) { world_pred(&self.w_in, &self.w_out, self.hist, self.ew_hist, self.ew_base, self.base_p, mode) }
}

/// Minimal interpretable C1 pairwise dendritic-coincidence spiking zone over axonal action delays
/// `1 <= l1 < l2 <= max_lag`. Competes against causal lower-order alternative `{H_world, H_single, p_add}`
/// so simple single-lag channels stay silent (Occam's razor) while non-linear `XOR / EQ / AND` mature.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConjunctiveDelayZone {
    channels: u16, num_actions: u16, max_lag: u8, mode: Mode, tick: u64, action_updates: u64,
    has_prev: bool, act_hist: Vec<Option<u16>>, pairs: Vec<(usize, usize)>, units: Vec<ConjUnit>,
}
pub(crate) fn val_bin_obs(obs: &[u8], expected: usize) -> Result<(), CoreError> { if obs.len() != expected { Err(CoreError::LengthMismatch { expected, got: obs.len() }) } else { obs.iter().enumerate().find(|&(_, &v)| v > 1).map_or(Ok(()), |(index, &value)| Err(CoreError::NonBinaryCell { index, value })) } }
pub(crate) fn val_act_id(a: u16, num_actions: u16) -> Result<(), CoreError> { if a >= num_actions { Err(CoreError::InvalidAction { action: a, num_actions }) } else { Ok(()) } }

impl ConjunctiveDelayZone {
    pub fn new(channels: u16, num_actions: u16, max_lag: u8, seed: u64, mode: Mode) -> Result<Self, CoreError> {
        if channels == 0 { return Err(CoreError::LengthMismatch { expected: 1, got: 0 }); }
        if num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: num_actions }); }
        if !(2..=12).contains(&max_lag) { return Err(CoreError::InvalidHoldLength); }
        let (na, ml) = (usize::from(num_actions), usize::from(max_lag));
        let mut pairs = Vec::with_capacity(ml * (ml - 1) / 2);
        for i in 0..ml { for j in (i + 1)..ml { pairs.push((i, j)); } }
        let units = (0..usize::from(channels)).map(|c| ConjUnit::new(na, ml, pairs.len(), seed.wrapping_add((c as u64 + 1).wrapping_mul(0x9e37_79b9)), mode)).collect();
        Ok(Self { channels, num_actions, max_lag, mode, tick: 0, action_updates: 0, has_prev: false, act_hist: vec![None; ml], pairs, units })
    }
    fn pair_idx(&self, l1: usize, l2: usize) -> Option<usize> { (l1 >= 1 && l1 < l2 && l2 <= usize::from(self.max_lag)).then(|| self.pairs.iter().position(|&(i, j)| i + 1 == l1 && j + 1 == l2)).flatten() }
    pub fn clear_continuity(&mut self) { self.has_prev = false; self.act_hist.fill(None); for u in &mut self.units { u.hist = 0; } }
    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> { val_bin_obs(opening, self.units.len())?; self.clear_continuity(); for (u, &b) in self.units.iter_mut().zip(opening) { u.hist = b; } self.has_prev = true; Ok(()) }
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.num_actions)?; }
        if let Some(o) = obs { val_bin_obs(o, self.units.len())?; }
        self.tick = self.tick.saturating_add(1);
        let Some(o) = obs else { self.clear_continuity(); return Ok(()); };
        if !self.has_prev { for (u, &b) in self.units.iter_mut().zip(o) { u.hist = b; } self.has_prev = true; return Ok(()); }
        self.act_hist.rotate_right(1); self.act_hist[0] = prev_action;
        let (na, ml, mode, has_act) = (usize::from(self.num_actions), usize::from(self.max_lag), self.mode, prev_action.is_some());
        if learn && has_act { self.action_updates = self.action_updates.saturating_add(1); }
        for (u, &b) in self.units.iter_mut().zip(o) {
            if learn {
                let (y, (pw, we, ph, act_w)) = (f32::from(b), u.predict_world(mode));
                let (mut bp, mut be) = (pw, we);
                for l in 0..ml { if let Some(al) = self.act_hist[l] && u.s_eb[l] < be { be = u.s_eb[l]; bp = u.s_p[l * na + usize::from(al)]; } }
                if has_act {
                    for (pi, &(i, j)) in self.pairs.iter().enumerate() {
                        let (Some(ai), Some(aj)) = (self.act_hist[i], self.act_hist[j]) else { continue; };
                        let p_add = (u.s_p[i * na + usize::from(ai)] + u.s_p[j * na + usize::from(aj)] - u.base_p).clamp(0.0, 1.0);
                        let alt_p = if u.add_eb[pi] < be { p_add } else { bp };
                        let (cls, ea) = (usize::from(ai) * na + usize::from(aj), (2.0 * (alt_p - y).powi(2)).min(1.0));
                        let pc = u.c_maps[pi].predict(cls);
                        u.gates[pi].observe(self.tick, (2.0 * (pc - y).powi(2)).min(1.0), ea, (2.0 * pc - 1.0).abs(), (pc >= 0.5) != (b == 1), Some(f64::from((pc - y).powi(2))));
                        u.c_maps[pi].update(cls, y, CONJ_LR_C);
                        u.add_eb[pi] = 0.96 * u.add_eb[pi] + 0.04 * (p_add - y).powi(2);
                    }
                    for l in 0..ml { if let Some(al) = self.act_hist[l] { let idx = l * na + usize::from(al); let ps = u.s_p[idx]; u.s_eb[l] = 0.96 * u.s_eb[l] + 0.04 * (ps - y).powi(2); u.s_p[idx] = (ps + CONJ_LR_S * (y - ps)).clamp(0.0, 1.0); } }
                }
                u.ew_hist = 0.96 * u.ew_hist + 0.04 * (ph - y).powi(2); u.ew_base = 0.96 * u.ew_base + 0.04 * (u.base_p - y).powi(2); u.base_p = 0.85 * u.base_p + 0.15 * y;
                let sw = (CONJ_LR_W / act_w.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6)) * (y - ph);
                for &(j, v) in &act_w { u.w_out[j] = (u.w_out[j] + sw * v).clamp(-0.5, 1.5); }
            }
            u.hist = ((u.hist << 1) | b) & 0x3F;
        }
        Ok(())
    }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    pub fn conj_gate(&self, ch: usize, l1: usize, l2: usize) -> Option<&AuthorityGate> { Some(&self.units.get(ch)?.gates[self.pair_idx(l1, l2)?]) }
    pub fn max_authority(&self, ch: usize) -> f32 { self.units.get(ch).map_or(0.0, |u| u.gates.iter().map(AuthorityGate::authority).fold(0.0, f32::max)) }
    pub fn best_pair(&self, ch: usize) -> Option<(usize, usize, f32)> { let (mut bi, mut ba) = (usize::MAX, 0.0f32); for (pi, g) in self.units.get(ch)?.gates.iter().enumerate() { let a = g.authority(); if a > ba { ba = a; bi = pi; } } (bi != usize::MAX).then(|| (self.pairs[bi].0 + 1, self.pairs[bi].1 + 1, ba)) }
    pub fn query_pair(&self, ch: usize, l1: usize, l2: usize, u: u16, v: u16) -> Result<f32, CoreError> { val_act_id(u, self.num_actions)?; val_act_id(v, self.num_actions)?; let pi = self.pair_idx(l1, l2).ok_or(CoreError::InvalidHoldLength)?; Ok(self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?.c_maps[pi].predict(usize::from(u) * usize::from(self.num_actions) + usize::from(v))) }
    /// Read-only next-tick prediction combining candidate `a_now` (at `l1 == 1`) with live buffered `act_hist[l2 - 2]`.
    pub fn query_conj(&self, ch: usize, l1: usize, l2: usize, a_now: u16) -> Result<f32, CoreError> { val_act_id(a_now, self.num_actions)?; let pi = self.pair_idx(l1, l2).ok_or(CoreError::InvalidHoldLength)?; let cu = self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?; Ok(if l1 != 1 { 0.5 } else { self.act_hist[l2 - 2].map_or(0.5, |prev| cu.c_maps[pi].predict(usize::from(a_now) * usize::from(self.num_actions) + usize::from(prev))) }) }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; if s.channels == 0 || s.units.len() != usize::from(s.channels) { Err(CoreError::LengthMismatch { expected: usize::from(s.channels), got: s.units.len() }) } else { Ok(s) } }
}

const CROSS_LR_ST: f32 = 0.12; const CROSS_LR_C: f32 = 0.12;
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct CrossUnit { w_in: Vec<f32>, w_out: Vec<f32>, base_p: f32, ew_hist: f32, ew_base: f32, hist: u8, a_p: Vec<f32>, a_eb: Vec<f32>, #[serde(default)] sa_p: Vec<f32>, #[serde(default)] sa_eb: Vec<f32>, s_p: Vec<f32>, s_eb: Vec<f32>, add_eb: Vec<f32>, c_maps: Vec<CoincMap>, gates: Vec<AuthorityGate> }
impl CrossUnit {
    fn new(ns: usize, na: usize, msl: usize, mal: usize, seed: u64, mode: Mode) -> Self {
        let (mut s, nt, w0) = (seed.wrapping_add(0x243f_6a88_85a3_08d3), ns * msl * mal, 0.5 / (CONJ_KW as f32 * if mode == Mode::SpikingBinary { 1.0 } else { 0.75 }));
        let c_maps = (0..nt).map(|ti| CoincMap::new(4 * na, seed.wrapping_mul(257).wrapping_add(ti as u64 + 17), mode)).collect();
        Self { w_in: (0..CONJ_HW * 12).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect(), w_out: vec![w0; CONJ_HW], base_p: 0.5, ew_hist: 0.25, ew_base: 0.25, hist: 0, a_p: vec![0.5; mal * na], a_eb: vec![0.25; mal], sa_p: vec![0.5; mal * 2 * na], sa_eb: vec![0.25; mal], s_p: vec![0.5; ns * msl * 2], s_eb: vec![0.25; ns * msl], add_eb: vec![0.25; nt], c_maps, gates: (0..nt).map(|_| AuthorityGate::new(2)).collect() }
    }
}

/// Pairwise cross-channel `(self_prev, state(src, t - ls), action(t - la))` coincidence zone (`src != ch`);
/// competes causally against `{H_world, H_act, H_self(self_prev, act), H_state, p_add}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossChannelConjZone { channels: u16, num_actions: u16, max_s_lag: u8, max_a_lag: u8, mode: Mode, tick: u64, action_updates: u64, valid_hist: usize, state_hist: Vec<Vec<u8>>, act_hist: Vec<Option<u16>>, units: Vec<CrossUnit> }
impl CrossChannelConjZone {
    pub fn new(channels: u16, num_actions: u16, max_s_lag: u8, max_a_lag: u8, seed: u64, mode: Mode) -> Result<Self, CoreError> {
        if channels < 2 { return Err(CoreError::LengthMismatch { expected: 2, got: usize::from(channels) }); }
        if num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: num_actions }); }
        if !(1..=6).contains(&max_s_lag) || !(1..=8).contains(&max_a_lag) { return Err(CoreError::InvalidHoldLength); }
        let (nc, na, msl, mal) = (usize::from(channels), usize::from(num_actions), usize::from(max_s_lag), usize::from(max_a_lag));
        let units = (0..nc).map(|c| CrossUnit::new(nc - 1, na, msl, mal, seed.wrapping_add((c as u64 + 1).wrapping_mul(0x9e37_79b9)), mode)).collect();
        Ok(Self { channels, num_actions, max_s_lag, max_a_lag, mode, tick: 0, action_updates: 0, valid_hist: 0, state_hist: vec![vec![0u8; nc]; msl], act_hist: vec![None; mal], units })
    }
    #[inline] fn triple_idx(&self, ch: usize, src: usize, ls: usize, la: usize) -> Option<usize> { let (nc, msl, mal) = (self.units.len(), usize::from(self.max_s_lag), usize::from(self.max_a_lag)); (ch < nc && src < nc && src != ch && ls >= 1 && ls <= msl && la >= 1 && la <= mal).then(|| ((if src < ch { src } else { src - 1 }) * msl + (ls - 1)) * mal + (la - 1)) }
    #[inline] fn decode_triple(&self, ch: usize, ti: usize) -> (usize, usize, usize) { let (msl, mal) = (usize::from(self.max_s_lag), usize::from(self.max_a_lag)); let (la, r) = (ti % mal, ti / mal); let (ls, si) = (r % msl, r / msl); (if si < ch { si } else { si + 1 }, ls + 1, la + 1) }
    pub fn clear_continuity(&mut self) { self.valid_hist = 0; self.act_hist.fill(None); for u in &mut self.units { u.hist = 0; } }
    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> { val_bin_obs(opening, self.units.len())?; self.clear_continuity(); self.state_hist[0].copy_from_slice(opening); self.valid_hist = 1; for (u, &b) in self.units.iter_mut().zip(opening) { u.hist = b; } Ok(()) }
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.num_actions)?; }
        if let Some(o) = obs { val_bin_obs(o, self.units.len())?; }
        self.tick = self.tick.saturating_add(1);
        let Some(o) = obs else { self.clear_continuity(); return Ok(()); };
        if self.valid_hist == 0 { self.state_hist[0].copy_from_slice(o); self.valid_hist = 1; for (u, &b) in self.units.iter_mut().zip(o) { u.hist = b; } return Ok(()); }
        self.act_hist.rotate_right(1); self.act_hist[0] = prev_action;
        let (nc, na, msl, mal, mode, has_act, vh) = (self.units.len(), usize::from(self.num_actions), usize::from(self.max_s_lag), usize::from(self.max_a_lag), self.mode, prev_action.is_some(), self.valid_hist);
        let avail_s = msl.min(vh);
        if learn && has_act { self.action_updates = self.action_updates.saturating_add(1); }
        for (ch, (u, &b)) in self.units.iter_mut().zip(o).enumerate() {
            if learn {
                let (y, pv, (pw, we, ph, act_w)) = (f32::from(b), usize::from(self.state_hist[0][ch]), world_pred(&u.w_in, &u.w_out, u.hist, u.ew_hist, u.ew_base, u.base_p, mode));
                let (mut bp, mut be) = (pw, we);
                for la in 0..mal { if let Some(al) = self.act_hist[la] {
                    if u.a_eb[la] < be { be = u.a_eb[la]; bp = u.a_p[la * na + usize::from(al)]; }
                    if u.sa_eb[la] < be { be = u.sa_eb[la]; bp = u.sa_p[(la * 2 + pv) * na + usize::from(al)]; }
                } }
                for si in 0..(nc - 1) { let src = if si < ch { si } else { si + 1 }; for ls in 0..avail_s { let sk = si * msl + ls; if u.s_eb[sk] < be { be = u.s_eb[sk]; bp = u.s_p[sk * 2 + usize::from(self.state_hist[ls][src])]; } } }
                if has_act {
                    for si in 0..(nc - 1) { let src = if si < ch { si } else { si + 1 }; for ls in 0..avail_s {
                        let (sk, sv) = (si * msl + ls, usize::from(self.state_hist[ls][src])); let ps = u.s_p[sk * 2 + sv];
                        for la in 0..mal { let Some(al) = self.act_hist[la] else { continue; };
                            let (ti, cls, p_add) = (sk * mal + la, (pv * 2 + sv) * na + usize::from(al), (ps + u.a_p[la * na + usize::from(al)] - u.base_p).clamp(0.0, 1.0));
                            let (alt_p, pc) = (if u.add_eb[ti] < be { p_add } else { bp }, u.c_maps[ti].predict(cls));
                            u.gates[ti].observe(self.tick, (2.0 * (pc - y).powi(2)).min(1.0), (2.0 * (alt_p - y).powi(2)).min(1.0), (2.0 * pc - 1.0).abs(), (pc >= 0.5) != (b == 1), Some(f64::from((pc - y).powi(2))));
                            u.c_maps[ti].update(cls, y, CROSS_LR_C); u.add_eb[ti] = 0.96 * u.add_eb[ti] + 0.04 * (p_add - y).powi(2);
                        }
                    } }
                    for la in 0..mal { if let Some(al) = self.act_hist[la] {
                        let (ia, isa) = (la * na + usize::from(al), (la * 2 + pv) * na + usize::from(al));
                        let (pa, psa) = (u.a_p[ia], u.sa_p[isa]);
                        u.a_eb[la] = 0.96 * u.a_eb[la] + 0.04 * (pa - y).powi(2); u.a_p[ia] = (pa + CONJ_LR_S * (y - pa)).clamp(0.0, 1.0);
                        u.sa_eb[la] = 0.96 * u.sa_eb[la] + 0.04 * (psa - y).powi(2); u.sa_p[isa] = (psa + CONJ_LR_S * (y - psa)).clamp(0.0, 1.0);
                    } }
                }
                for si in 0..(nc - 1) { let src = if si < ch { si } else { si + 1 }; for ls in 0..avail_s { let sk = si * msl + ls; let idx = sk * 2 + usize::from(self.state_hist[ls][src]); let ps = u.s_p[idx]; u.s_eb[sk] = 0.96 * u.s_eb[sk] + 0.04 * (ps - y).powi(2); u.s_p[idx] = (ps + CROSS_LR_ST * (y - ps)).clamp(0.0, 1.0); } }
                u.ew_hist = 0.96 * u.ew_hist + 0.04 * (ph - y).powi(2); u.ew_base = 0.96 * u.ew_base + 0.04 * (u.base_p - y).powi(2); u.base_p = 0.96 * u.base_p + 0.04 * y;
                let sw = (CONJ_LR_W / act_w.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6)) * (y - ph);
                for &(j, v) in &act_w { u.w_out[j] = (u.w_out[j] + sw * v).clamp(-0.5, 1.5); }
            }
            u.hist = ((u.hist << 1) | b) & 0x3F;
        }
        self.state_hist.rotate_right(1); self.state_hist[0].copy_from_slice(o); self.valid_hist = (vh + 1).min(msl);
        Ok(())
    }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    #[inline] pub fn state_bit(&self, ch: usize, ls: usize) -> Option<u8> { (ls >= 1 && ls <= self.valid_hist && ls <= self.state_hist.len()).then(|| self.state_hist[ls - 1].get(ch).copied()).flatten() }
    #[inline] pub fn base_prob(&self, ch: usize) -> f32 { self.units.get(ch).map_or(0.5, |u| u.base_p) }
    pub fn cross_gate(&self, ch: usize, src: usize, ls: usize, la: usize) -> Option<&AuthorityGate> { Some(&self.units.get(ch)?.gates[self.triple_idx(ch, src, ls, la)?]) }
    pub fn max_authority(&self, ch: usize) -> f32 { self.units.get(ch).map_or(0.0, |u| u.gates.iter().map(AuthorityGate::authority).fold(0.0, f32::max)) }
    pub fn best_triple(&self, ch: usize) -> Option<(usize, usize, usize, f32)> { let (mut bi, mut ba) = (usize::MAX, 0.0f32); for (ti, g) in self.units.get(ch)?.gates.iter().enumerate() { let a = g.authority(); if a > ba { ba = a; bi = ti; } } (bi != usize::MAX).then(|| { let (s, ls, la) = self.decode_triple(ch, bi); (s, ls, la, ba) }) }
    /// Lowest-Brier mature `la == 1` proximal parent `(src, ls, auth, brier_ema)` for read-only causal planning.
    pub fn best_plan_edge(&self, ch: usize, min_auth: f32) -> Option<(usize, usize, f32, f32)> {
        let (u, nc, msl, mal, mut best) = (self.units.get(ch)?, self.units.len(), usize::from(self.max_s_lag), usize::from(self.max_a_lag), None::<(f32, usize, usize, f32, f32)>);
        for si in 0..(nc - 1) { let src = if si < ch { si } else { si + 1 }; for ls in 0..msl { let g = &u.gates[(si * msl + ls) * mal]; let a = g.authority(); if a >= min_auth { let be = g.brier_ema(); let sc = be + 0.001 * (ls + 1) as f32; if best.is_none_or(|b| sc < b.0 || ((sc - b.0).abs() <= 1e-6 && a > b.3)) { best = Some((sc, src, ls + 1, a, be)); } } } }
        best.map(|(_, s, ls, a, be)| (s, ls, a, be))
    }
    /// Read-only pure passive cross-channel relay `(src, p_when_0, p_when_1)` when markedly below self/world error.
    pub fn best_state_relay(&self, ch: usize, ls: usize) -> Option<(usize, f32, f32)> {
        let (u, nc, msl) = (self.units.get(ch)?, self.units.len(), usize::from(self.max_s_lag));
        if ls == 0 || ls > msl { return None; }
        let (limit, mut best) = (0.08f32.min(u.ew_base.min(u.ew_hist) - 0.08), None::<(f32, usize, f32, f32)>);
        for si in 0..(nc - 1) { let sk = si * msl + (ls - 1); let eb = u.s_eb[sk]; if eb < limit && best.is_none_or(|b| eb < b.0) { best = Some((eb, if si < ch { si } else { si + 1 }, u.s_p[sk * 2], u.s_p[sk * 2 + 1])); } }
        best.map(|(_, s, p0, p1)| (s, p0, p1))
    }
    /// Read-only next-tick prediction combining live buffered `(self_prev, state_hist[ls - 1][src])` with candidate `a_now` (at `la == 1`).
    pub fn query_cross(&self, ch: usize, src: usize, ls: usize, a_now: u16) -> Result<f32, CoreError> { val_act_id(a_now, self.num_actions)?; if ch >= self.units.len() { return Err(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 }); } if self.triple_idx(ch, src, ls, 1).is_none() { return Err(CoreError::InvalidHoldLength); } if self.valid_hist < ls { Ok(0.5) } else { self.query_cross_from(ch, src, ls, self.state_hist[0][ch], self.state_hist[ls - 1][src], a_now) } }
    pub fn query_cross_from(&self, ch: usize, src: usize, ls: usize, prev_ch: u8, src_val: u8, action: u16) -> Result<f32, CoreError> { val_act_id(action, self.num_actions)?; if prev_ch > 1 { return Err(CoreError::NonBinaryCell { index: ch, value: prev_ch }); } if src_val > 1 { return Err(CoreError::NonBinaryCell { index: src, value: src_val }); } let u = self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?; let ti = self.triple_idx(ch, src, ls, 1).ok_or(CoreError::InvalidHoldLength)?; Ok(u.c_maps[ti].predict((usize::from(prev_ch) * 2 + usize::from(src_val)) * usize::from(self.num_actions) + usize::from(action))) }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; if s.channels < 2 || s.units.len() != usize::from(s.channels) { Err(CoreError::LengthMismatch { expected: usize::from(s.channels), got: s.units.len() }) } else { Ok(s) } }
}

/// Online leave-one-out Rescorla-Wagner utility attribution + realized per-action effort tracker (`AuthorityGate(1)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamGoalZone { channels: u16, num_actions: u16, mode: Mode, tick: u64, action_updates: u64, base_u: f32, w_u: Vec<f32>, gates: Vec<AuthorityGate>, act_effort: Vec<f32> }
impl StreamGoalZone {
    pub fn new(channels: u16, num_actions: u16, mode: Mode) -> Result<Self, CoreError> {
        if channels == 0 { return Err(CoreError::LengthMismatch { expected: 1, got: 0 }); }
        if num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: num_actions }); }
        Ok(Self { channels, num_actions, mode, tick: 0, action_updates: 0, base_u: 0.0, w_u: vec![0.0; usize::from(channels)], gates: (0..usize::from(channels)).map(|_| AuthorityGate::new(1)).collect(), act_effort: vec![0.0; usize::from(num_actions)] })
    }
    #[inline] fn av(&self) -> f32 { if self.mode == Mode::SpikingBinary { 1.0 } else { sigmoid(1.0) } }
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, utility: f32, effort: f32, learn: bool) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.num_actions)?; }
        if !utility.is_finite() { return Err(CoreError::NonFiniteScalar { field: "utility" }); }
        if !effort.is_finite() { return Err(CoreError::NonFiniteScalar { field: "effort" }); }
        if let Some(o) = obs { val_bin_obs(o, self.w_u.len())?; }
        self.tick = self.tick.saturating_add(1);
        let Some(o) = obs else { return Ok(()); };
        if !learn { return Ok(()); }
        let (av, u) = (self.av(), utility.clamp(-1.0, 1.0));
        let u_hat = self.base_u + o.iter().enumerate().filter(|&(_, &b)| b != 0).map(|(c, _)| self.w_u[c] * av).sum::<f32>();
        let pw = u_hat.clamp(-1.0, 1.0);
        for (c, &b) in o.iter().enumerate() { if b == 0 { continue; } let eff_w = self.w_u[c] * av; let pwo = (u_hat - eff_w).clamp(-1.0, 1.0); let (ew, ea) = (((pw - u).powi(2)).min(1.0), ((pwo - u).powi(2)).min(1.0)); if (ea - ew).abs() > 0.05 { self.gates[c].observe(self.tick, ew, ea, eff_w.abs().min(1.0), eff_w.abs() >= 0.45 && ew > 0.25, Some(f64::from(ew))); } else if eff_w.abs() < 0.25 { self.gates[c].decay_absent(0.90); } }
        let (ka, err) = (o.iter().filter(|&&b| b != 0).count(), u - pw);
        self.base_u = (self.base_u + 0.03 * err).clamp(-1.0, 1.0);
        if ka > 0 { let st = 0.25 * err / ((1.0 + ka as f32) * av); for (c, &b) in o.iter().enumerate() { if b == 0 { continue; } let (ow, nw) = (self.w_u[c], (self.w_u[c] + st).clamp(-1.5 / av, 1.5 / av)); self.w_u[c] = nw; if ow * nw < 0.0 && self.gates[c].authority() >= 0.30 { self.gates[c].reset_for_transfer(); } } }
        if let Some(a) = prev_action { self.action_updates = self.action_updates.saturating_add(1); let i = usize::from(a); self.act_effort[i] = 0.85 * self.act_effort[i] + 0.15 * effort.max(0.0); }
        Ok(())
    }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    #[inline] pub fn utility_weight(&self, ch: usize) -> f32 { self.w_u.get(ch).map_or(0.0, |&w| w * self.av()) }
    #[inline] pub fn base_utility(&self) -> f32 { self.base_u }
    pub fn gate(&self, ch: usize) -> Option<&AuthorityGate> { self.gates.get(ch) }
    pub fn max_authority(&self) -> f32 { self.gates.iter().map(AuthorityGate::authority).fold(0.0, f32::max) }
    #[inline] pub fn action_effort(&self, a: u16) -> f32 { self.act_effort.get(usize::from(a)).copied().unwrap_or(0.0) }
    pub fn query_utility(&self, obs: &[u8]) -> Result<f32, CoreError> { val_bin_obs(obs, self.w_u.len())?; let av = self.av(); Ok((self.base_u + obs.iter().enumerate().filter(|&(_, &b)| b != 0).map(|(c, _)| self.w_u[c] * av).sum::<f32>()).clamp(-1.0, 1.0)) }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; if s.channels == 0 || s.w_u.len() != usize::from(s.channels) { Err(CoreError::LengthMismatch { expected: usize::from(s.channels), got: s.w_u.len() }) } else { Ok(s) } }
}

#[derive(Clone, Copy)]
enum PlanEdge { Base(f32), Single, Relay(usize, f32, f32), Cross(usize, usize), RecruitSSA(usize, usize) }

/// Strictly read-only depth-bounded (`1..=5`) multilinear-expectation rollout over mature learned causal edges.
pub fn plan_stream_action(stream: &crate::stream::ChannelAgency, cross: Option<&CrossChannelConjZone>, recruit: Option<&crate::recruit::ResidualRecruitZone>, goal: &StreamGoalZone, depth: u8, use_cost: bool) -> Option<(u16, f32, f32, Vec<f32>)> {
    if !(1..=5).contains(&depth) { return None; }
    let (nc, na, gamma) = (usize::from(stream.config().channels), usize::from(stream.config().num_actions), 0.88f32);
    let goals: Vec<(usize, f32, f32)> = (0..nc).filter_map(|c| { let (ga, w) = (goal.gate(c)?.authority(), goal.utility_weight(c)); (ga >= 0.50 && w.abs() >= 0.15).then_some((c, w, ga)) }).collect();
    if goals.is_empty() { return None; }
    let g_auth = goals.iter().map(|g| g.2).fold(0.0f32, f32::max);
    let edges: Vec<PlanEdge> = (0..nc).map(|c| if let Some(rc) = recruit && let Some((s1, s2, _, _, _)) = rc.best_ssa_edge(c, 0.50) { PlanEdge::RecruitSSA(s1, s2) } else if let Some(xc) = cross && let Some((s, ls, _, _)) = xc.best_plan_edge(c, 0.50) { PlanEdge::Cross(s, ls) } else if stream.gate(c, 1).is_some_and(|g| g.authority() >= 0.50) { PlanEdge::Single } else if let Some(xc) = cross && let Some((s, p0, p1)) = xc.best_state_relay(c, 1) { PlanEdge::Relay(s, p0, p1) } else { PlanEdge::Base(cross.map_or_else(|| stream.query_world(c).unwrap_or(0.5), |xc| xc.base_prob(c))) }).collect();
    let mut active = vec![false; nc]; for &(c, _, _) in &goals { active[c] = true; }
    for _ in 0..nc { let mut chg = false; for c in 0..nc { if active[c] { match edges[c] { PlanEdge::Cross(s, _) | PlanEdge::Relay(s, _, _) => if !active[s] { active[s] = true; chg = true; }, PlanEdge::RecruitSSA(s1, s2) => { if !active[s1] { active[s1] = true; chg = true; } if !active[s2] { active[s2] = true; chg = true; } } _ => {} } } } if !chg { break; } }
    let act_idx: Vec<usize> = (0..nc).filter(|&c| active[c]).collect();
    let p_cur: Vec<f32> = (0..nc).map(|c| f32::from(cross.and_then(|x| x.state_bit(c, 1)).unwrap_or_else(|| stream.prev_bit(c)))).collect();
    let p_prev: Vec<f32> = (0..nc).map(|c| f32::from(cross.and_then(|x| x.state_bit(c, 2)).unwrap_or(0))).collect();
    let step_p = |pc: &[f32], pp: &[f32], a: u16, dst: &mut [f32]| {
        for &c in &act_idx { dst[c] = match edges[c] {
            PlanEdge::Base(b) => b,
            PlanEdge::Single => { let p1 = pc[c]; (1.0 - p1) * stream.query_channel_from(c, 1, 0, a).unwrap_or(0.5) + p1 * stream.query_channel_from(c, 1, 1, a).unwrap_or(0.5) }
            PlanEdge::Relay(s, p0, p1) => (1.0 - pc[s]) * p0 + pc[s] * p1,
            PlanEdge::Cross(s, ls) => { let xc = cross.unwrap(); let (p1, q1) = (pc[c], if ls == 1 { pc[s] } else { pp[s] }); (1.0 - p1) * ((1.0 - q1) * xc.query_cross_from(c, s, ls, 0, 0, a).unwrap_or(0.5) + q1 * xc.query_cross_from(c, s, ls, 0, 1, a).unwrap_or(0.5)) + p1 * ((1.0 - q1) * xc.query_cross_from(c, s, ls, 1, 0, a).unwrap_or(0.5) + q1 * xc.query_cross_from(c, s, ls, 1, 1, a).unwrap_or(0.5)) }
            PlanEdge::RecruitSSA(s1, s2) => { let rc = recruit.unwrap(); let (p1, p2) = (pc[s1], pc[s2]); (1.0 - p1) * ((1.0 - p2) * rc.query_ssa_from(c, s1, s2, 0, 0, a).unwrap_or(0.5) + p2 * rc.query_ssa_from(c, s1, s2, 0, 1, a).unwrap_or(0.5)) + p1 * ((1.0 - p2) * rc.query_ssa_from(c, s1, s2, 1, 0, a).unwrap_or(0.5) + p2 * rc.query_ssa_from(c, s1, s2, 1, 1, a).unwrap_or(0.5)) }
        }; }
    };
    fn rec(pc: &[f32], pp: &[f32], d: u8, na: usize, gamma: f32, use_cost: bool, goal: &StreamGoalZone, goals: &[(usize, f32, f32)], step_p: &impl Fn(&[f32], &[f32], u16, &mut [f32])) -> f32 {
        let (mut best, mut nxt) = (f32::NEG_INFINITY, vec![0.0f32; pc.len()]);
        for a in 0..na as u16 { step_p(pc, pp, a, &mut nxt); let r = goals.iter().map(|&(c, w, _)| w * nxt[c]).sum::<f32>() - if use_cost { goal.action_effort(a) } else { 0.0 }; best = best.max(r + if d > 1 { gamma * rec(&nxt, pc, d - 1, na, gamma, use_cost, goal, goals, step_p) } else { 0.0 }); }
        best
    }
    let (mut qs, mut nxt) = (Vec::with_capacity(na), vec![0.0f32; nc]);
    for a in 0..na as u16 { step_p(&p_cur, &p_prev, a, &mut nxt); let r = goals.iter().map(|&(c, w, _)| w * nxt[c]).sum::<f32>() - if use_cost { goal.action_effort(a) } else { 0.0 }; qs.push(r + if depth > 1 { gamma * rec(&nxt, &p_cur, depth - 1, na, gamma, use_cost, goal, &goals, &step_p) } else { 0.0 }); }
    let (mut bi, mut mx, mut mn) = (0usize, f32::NEG_INFINITY, f32::INFINITY);
    for (i, &q) in qs.iter().enumerate() { if q > mx { mx = q; bi = i; } if q < mn { mn = q; } }
    (mx - mn > 0.02).then_some((bi as u16, mx, g_auth, qs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_is_read_only_and_checkpoint_continues_identically() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut a = ZoneGraph::new(ZoneGraphConfig::two_zone(8, 2, 3540, mode)).unwrap();
            a.reconnect(&[1, 0, 0, 0, 1, 0, 1, 0]).unwrap();
            for t in 0..40usize {
                let mut obs = [0u8; 8]; obs[t % 3] = 1; obs[4 + (t % 3)] = 1;
                a.step(if t == 17 { None } else { Some(&obs) }, if t == 18 { None } else { Some((t % 2) as u16) }, true).unwrap();
            }
            let snap = a.save_bytes().unwrap();
            let (_p0, _p1) = (a.query(0).unwrap(), a.query(1).unwrap());
            assert_eq!(a.save_bytes().unwrap(), snap);
            let mut b = ZoneGraph::load_bytes(&snap).unwrap();
            for t in 40..90usize {
                let mut obs = [0u8; 8]; obs[(t * 2) % 3] = 1; obs[7] = (t % 2) as u8;
                assert_eq!(a.step(Some(&obs), Some((t % 2) as u16), t % 2 == 0).unwrap(),
                           b.step(Some(&obs), Some((t % 2) as u16), t % 2 == 0).unwrap());
            }
        }
    }

    #[test]
    fn dark_silence_zero_diagonal_and_missing_clears_dynamic() {
        let mut g = ZoneGraph::new(ZoneGraphConfig::two_zone(6, 2, 7, Mode::SpikingBinary)).unwrap();
        g.reconnect(&[0; 6]).unwrap();
        assert!(g.zone_spikes(0).is_empty() && g.zone_spikes(1).is_empty());
        for t in 0..80usize { g.step(Some(&[u8::from(t % 2 == 0), 1, 0, 0, 0, u8::from(t % 3 == 0)]), Some((t % 2) as u16), true).unwrap(); }
        let z2 = &g.zones[1];
        for i in 0..z2.spec.dim { assert_eq!(z2.w_rec[i * z2.spec.dim + i], 0.0); }
        assert!(z2.theta.iter().all(|&t| t >= 0.0));
        g.missing();
        assert!(g.zones[1].dyn_st.rec_trace.iter().all(|&v| v == 0.0) && g.zones[1].dyn_st.delay_ring.iter().all(|&v| v == 0.0));
        assert!(g.zones[1].dyn_st.adapt.iter().all(|&v| v == 0.0) && g.zones[0].dyn_st.in_traces.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn supports_three_or_more_isomorphic_zones() {
        let mut cfg = ZoneGraphConfig::two_zone(6, 2, 99, Mode::SpikingBinary);
        cfg.zones.push(ZoneSpec { dim: 32, top_k: 4, alphas: vec![1.0, 0.125], delays: Vec::new(), delay_alpha: 0.0, rec_alpha: 0.1, plastic: true, hebb_rec: false, init_scale: 0.25, dend_gain: 0.0 });
        let mut g = ZoneGraph::new(cfg).unwrap();
        g.reconnect(&[1, 0, 1, 0, 0, 0]).unwrap();
        let o = g.step(Some(&[0, 1, 0, 1, 0, 1]), Some(1), true).unwrap();
        assert_eq!((g.num_zones(), o.flipped_by_zone.len()), (3, 3));
        assert!(!g.zone_spikes(2).is_empty() && g.zone_spikes(2).len() <= 4);
    }

    #[test]
    fn context_memory_and_conjunctive_delay_zones_invariants() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut wm = ContextMemoryZone::new(8, 0.975, 0.25, mode);
            wm.step(&[1, 0, 1, 0, 0, 0, 0, 0]);
            for _ in 0..20 { wm.step(&[0; 8]); }
            assert_eq!(wm.active_bits(), vec![1, 0, 1, 0, 0, 0, 0, 0]);
            assert_eq!(wm.spikes().len(), 2);
            wm.step(&[0, 1, 0, 0, 0, 0, 0, 0]); // lateral-inhibition reset
            assert_eq!(wm.active_bits(), vec![0, 1, 0, 0, 0, 0, 0, 0]);
            for _ in 0..60 { wm.step(&[0; 8]); } // passive expiry
            assert!(!wm.is_active());
            wm.step(&[1, 0, 0, 0, 0, 0, 0, 0]); wm.clear(); assert!(!wm.is_active());
            let mut eg = ContextMemoryZone::new(8, 0.975, 0.25, mode).with_event_gate(true);
            eg.step(&[1, 0, 1, 0, 0, 0, 0, 0]); for _ in 0..180 { eg.step(&[0; 8]); }
            assert_eq!((eg.active_bits(), eg.age()), (vec![1, 0, 1, 0, 0, 0, 0, 0], 180));
            eg.step(&[0, 1, 0, 0, 0, 0, 0, 0]); assert_eq!((eg.active_bits(), eg.age()), (vec![0, 1, 0, 0, 0, 0, 0, 0], 0));
            eg.clear(); assert!(!eg.is_active());

            let mut cz = ConjunctiveDelayZone::new(2, 4, 5, 9500, mode).unwrap();
            cz.reconnect(&[0, 0]).unwrap();
            for t in 0..16u8 { cz.step(Some(&[t & 1, 0]), None, true).unwrap(); }
            assert_eq!(cz.action_updates(), 0);
            for t in 0..48usize { cz.step(Some(&[(t & 1) as u8, 0]), Some((t % 4) as u16), true).unwrap(); }
            let snap = cz.save_bytes().unwrap();
            for a in 0..4 { assert!((0.0..=1.0).contains(&cz.query_conj(0, 1, 4, a).unwrap())); }
            assert!(cz.query_pair(0, 4, 1, 0, 0).is_err() && cz.save_bytes().unwrap() == snap);
            let mut b = ConjunctiveDelayZone::load_bytes(&snap).unwrap();
            for t in 48..80usize {
                let o = if t == 60 { None } else { Some([(t % 2) as u8, 1]) };
                let pa = if t == 60 { None } else { Some((t % 4) as u16) };
                cz.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap(); b.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap();
            }
            assert_eq!(cz.save_bytes().unwrap(), b.save_bytes().unwrap());

            let mut xc = CrossChannelConjZone::new(3, 4, 2, 4, 9501, mode).unwrap();
            xc.reconnect(&[0, 0, 0]).unwrap();
            for t in 0..16u8 { xc.step(Some(&[t & 1, 1 - (t & 1), 0]), None, true).unwrap(); }
            assert_eq!(xc.action_updates(), 0);
            for t in 0..48usize { xc.step(Some(&[(t & 1) as u8, ((t / 2) & 1) as u8, 0]), Some((t % 4) as u16), true).unwrap(); }
            let xs = xc.save_bytes().unwrap();
            for a in 0..4 { assert!((0.0..=1.0).contains(&xc.query_cross(1, 0, 1, a).unwrap()) && (0.0..=1.0).contains(&xc.query_cross(1, 0, 2, a).unwrap())); }
            assert!(xc.query_cross(1, 1, 1, 0).is_err() && xc.query_cross(1, 0, 3, 0).is_err() && xc.save_bytes().unwrap() == xs);
            let mut xb = CrossChannelConjZone::load_bytes(&xs).unwrap();
            for t in 48..76usize { let (o, pa) = if t == 60 { (None, None) } else { (Some([(t % 2) as u8, 1, u8::from(t % 3 == 0)]), Some((t % 4) as u16)) }; xc.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap(); xb.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap(); }
            assert_eq!(xc.save_bytes().unwrap(), xb.save_bytes().unwrap());
            let mut gz = StreamGoalZone::new(3, 4, mode).unwrap();
            for t in 0..12usize { gz.step(Some(&[u8::from(t % 2 == 0), 0, 1]), None, 0.0, 0.2, true).unwrap(); }
            assert_eq!((gz.action_updates(), gz.max_authority()), (0, 0.0));
            for t in 0..64usize { let y = u8::from(t % 3 == 0); gz.step(Some(&[u8::from(t % 2 == 0), y, 0]), Some((t % 4) as u16), f32::from(y), 0.1, true).unwrap(); }
            let gs = gz.save_bytes().unwrap();
            assert!(gz.query_utility(&[0, 1, 0]).unwrap() > 0.5 && gz.step(Some(&[0, 2, 0]), None, 0.0, 0.0, true).is_err() && gz.save_bytes().unwrap() == gs);
            let mut gb = StreamGoalZone::load_bytes(&gs).unwrap();
            gz.step(Some(&[1, 1, 0]), Some(2), 1.0, 0.05, true).unwrap(); gb.step(Some(&[1, 1, 0]), Some(2), 1.0, 0.05, true).unwrap();
            assert_eq!(gz.save_bytes().unwrap(), gb.save_bytes().unwrap());
            let st = crate::stream::ChannelAgency::new(crate::stream::StreamConfig::new(3, 4, 2, 9502, mode)).unwrap();
            assert!(plan_stream_action(&st, Some(&xc), None, &gz, 3, true).is_none());
        }
    }
}
