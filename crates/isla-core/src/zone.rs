//! Opt-in isomorphic multi-zone sparse spiking graph (`Stage 3.1 v4`: `Zone` + emergent `Assembly`).
//!
//! - [`Zone`]: fixed neuron pool sharing local thresholded `top-k` competition, adaptation, and timescales.
//! - `Assembly`: transient sparse subset of co-firing neurons emerging dynamically for input + history.
//!
//! Zero backprop, zero external ML deps; `Mode::SpikingBinary` primary, `Mode::SparseScalar` reference.

use crate::CoreError;
use crate::graph::Mode;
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
}
