//! Opt-in Stage 8 domain-agnostic cortical latent-state assembly layer (`LatentAssemblyZone`).
//!
//! Learns compact, sparse, transferable, and revocable binary intermediate states `z_t in {0, 1}^M`
//! directly from an anonymous high-dimensional binary spike stream `x_t in {0, 1}^D` (zero
//! coordinates, zero object labels, zero backprop, zero external ML deps):
//! - Per-wire developmental controllability salience gate (`WireUnit` reusing `L3 AuthorityGate`),
//!   silencing random noise and deterministic uncontrollable distractors while unsilencing
//!   action-predictable wires (`Mode::SpikingBinary` 1-bit spikes primary; `SparseScalar` ref);
//! - Resonance-threshold competitive prototype recruitment (ART-style sparse WTA) preventing
//!   cluster splitting under bit dropout/salt noise and recycling denervated slots after remaps.

use crate::CoreError;
use crate::graph::Mode;
use crate::ops::{sm_unit, val_act_id, val_bin_obs};
#[inline] fn wire_err(p: f32, y: f32) -> f32 { (2.0 * (p - y).powi(2)).min(1.0) }
use crate::percept::AuthorityGate;
use serde::{Deserialize, Serialize};

const LR_W: f32 = 0.08;
const LR_HIST: f32 = 0.15;
const LR_ACT: f32 = 0.15;
const LR_Z: f32 = 0.15;
const EB_ALPHA: f32 = 0.04;
const SAL_THRESH: f32 = 0.30;
const MIN_SAL_OVERLAP: f32 = 0.20;
const MIN_PRED_SEP: f32 = 0.18;
const HIST_LEN: usize = 64;
const DARK_LOG_CAP: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentConfig {
    pub in_dim: u16,
    pub num_latents: u16,
    pub num_actions: u16,
    pub seed: u64,
    pub mode: Mode,
    #[serde(default)] pub use_event_driven: bool,
    #[serde(default = "default_true")] pub use_salience_gate: bool,
    #[serde(default)] pub frozen_random: bool,
    #[serde(default = "default_vigilance")] pub vigilance: f32,
    #[serde(default)] pub use_lateral_salience: bool,
}

fn default_true() -> bool { true }
fn default_vigilance() -> f32 { 0.68 }
fn default_eb() -> f32 { 0.25 }

impl LatentConfig {
    pub fn new(in_dim: u16, num_latents: u16, num_actions: u16, seed: u64, mode: Mode) -> Self {
        Self { in_dim, num_latents, num_actions, seed, mode, use_event_driven: false, use_salience_gate: true, frozen_random: false, vigilance: default_vigilance(), use_lateral_salience: false }
    }
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.in_dim < 2 || self.in_dim > 1024 || self.num_latents < 2 || self.num_latents > 64 {
            return Err(CoreError::InvalidDimensions { width: self.in_dim, height: self.num_latents });
        }
        if self.use_lateral_salience && self.in_dim > 256 {
            return Err(CoreError::InvalidDimensions { width: self.in_dim, height: self.num_latents });
        }
        if self.num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: self.num_actions }); }
        if !self.vigilance.is_finite() || !(0.05..=0.98).contains(&self.vigilance) { return Err(CoreError::NonFiniteScalar { field: "vigilance" }); }
        Ok(())
    }
}

/// Optional sparse lateral onset predictor for wide continuous anonymous bodies (zero 2D coordinates).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LateralState {
    base_p: Vec<f32>,
    no_p: Vec<f32>,
    no_eb: Vec<f32>,
    ac_p: Vec<f32>,
    ac_eb: Vec<f32>,
    vis: Vec<u16>,
    ac_vis: Vec<u16>,
    #[serde(default)] gates: Vec<AuthorityGate>,
}

impl LateralState {
    fn new(d: usize, na: usize) -> Self {
        Self {
            base_p: vec![0.0; d], no_p: vec![0.0; d * d], no_eb: vec![0.25; d * d],
            ac_p: vec![0.0; d * d * na], ac_eb: vec![0.25; d * d],
            vis: vec![0; d * d], ac_vis: vec![0; d * d * na],
            gates: (0..d).map(|_| AuthorityGate::with_window(1, 0.99, 7.0)).collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct WireUnit {
    w_p: [f32; 2], w_eb: f32,
    #[serde(default)] hist: u8, #[serde(default)] hist_valid: u8,
    #[serde(default)] hist_p: Vec<f32>, #[serde(default)] hist_vis: Vec<u8>, #[serde(default = "default_eb")] hist_eb: f32,
    a_p: Vec<f32>, a_vis: Vec<u8>, a_eb: f32,
    z_no_p: Vec<f32>, z_no_vis: Vec<u8>, z_no_eb: f32,
    z_ac_p: Vec<f32>, z_ac_vis: Vec<u8>, z_ac_eb: f32,
    gate: AuthorityGate, seen_mask: u8, ever_active: bool,
}

impl WireUnit {
    fn new(na: usize, m: usize) -> Self {
        Self {
            w_p: [0.5, 0.5], w_eb: 0.25,
            hist: 0, hist_valid: 0, hist_p: vec![0.5; HIST_LEN], hist_vis: vec![0; HIST_LEN], hist_eb: 0.25,
            a_p: vec![0.5; 2 * na], a_vis: vec![0; 2 * na], a_eb: 0.25,
            z_no_p: vec![0.5; m], z_no_vis: vec![0; m], z_no_eb: 0.25,
            z_ac_p: vec![0.5; m * na], z_ac_vis: vec![0; m * na], z_ac_eb: 0.25,
            gate: AuthorityGate::with_window(1, 0.99, 7.0), seen_mask: 0, ever_active: false,
        }
    }
    fn step_obs(&mut self, tick: u64, pb: usize, b: u8, prev_z: Option<usize>, prev_action: Option<u16>, na: usize) {
        let (y, had_var) = (f32::from(b), self.seen_mask == 3);
        let pw = self.w_p[pb];
        let (mut alt_p, mut alt_eb) = (pw, self.w_eb);
        let h_idx = usize::from(self.hist & 0x3F);
        let use_h = self.hist_valid >= 6 && self.hist_p.len() == HIST_LEN;
        let mut ph_pre = pw;
        if use_h {
            if self.hist_vis[h_idx] == 0 { self.hist_p[h_idx] = pw; }
            ph_pre = self.hist_p[h_idx];
            if self.hist_vis[h_idx] >= 4 && self.hist_eb < alt_eb { alt_eb = self.hist_eb; alt_p = ph_pre; }
        }
        if let Some(jz) = prev_z {
            let pzn = if self.z_no_vis[jz] == 0 { self.z_no_p[jz] = pw; self.z_no_vis[jz] = 1; pw } else { self.z_no_p[jz] };
            if self.z_no_eb < alt_eb { alt_p = pzn; }
        }
        if let Some(a) = prev_action {
            let ai = usize::from(a);
            let ia = pb * na + ai;
            let first_a = self.a_vis[ia] == 0;
            let pa = if first_a { self.a_p[ia] = pw; self.a_vis[ia] = 1; pw } else { self.a_p[ia] };
            let (mut mod_p, mut first_m, mut use_z) = (pa, first_a, false);
            let mut z_pair: Option<(usize, f32)> = None;
            if let Some(jz) = prev_z {
                let iza = jz * na + ai;
                let first_za = self.z_ac_vis[iza] == 0;
                let pza = if first_za { self.z_ac_p[iza] = alt_p; self.z_ac_vis[iza] = 1; alt_p } else { self.z_ac_p[iza] };
                z_pair = Some((iza, pza));
                if !first_za && (first_a || self.z_ac_eb < self.a_eb) { mod_p = pza; first_m = false; use_z = true; }
            }
            let br = Some(f64::from((mod_p - y).powi(2)));
            let comparable = (pb == 1 || (use_z && (mod_p >= 0.40 || alt_p >= 0.40))) && (mod_p - alt_p).abs() >= MIN_PRED_SEP;
            if had_var && !first_m && comparable {
                self.gate.observe(tick, wire_err(mod_p, y), wire_err(alt_p, y), (2.0 * mod_p - 1.0).abs(), (mod_p >= 0.5) != (b == 1), br);
            } else {
                self.gate.observe_uncomparable((2.0 * mod_p - 1.0).abs(), (mod_p >= 0.5) != (b == 1), br);
            }
            if pb == 1 { self.a_eb = (1.0 - EB_ALPHA) * self.a_eb + EB_ALPHA * (pa - y).powi(2); }
            self.a_p[ia] = (pa + LR_ACT * (y - pa)).clamp(0.0, 1.0);
            if let Some((iza, pza)) = z_pair {
                self.z_ac_eb = (1.0 - EB_ALPHA) * self.z_ac_eb + EB_ALPHA * (pza - y).powi(2);
                self.z_ac_p[iza] = (pza + LR_Z * (y - pza)).clamp(0.0, 1.0);
            }
        }
        if use_h {
            if self.hist_vis[h_idx] >= 4 { self.hist_eb = (1.0 - EB_ALPHA) * self.hist_eb + EB_ALPHA * (ph_pre - y).powi(2); }
            self.hist_p[h_idx] = (ph_pre + LR_HIST * (y - ph_pre)).clamp(0.0, 1.0);
            self.hist_vis[h_idx] = self.hist_vis[h_idx].saturating_add(1).min(4);
        }
        if let Some(jz) = prev_z {
            let pzn = self.z_no_p[jz];
            self.z_no_eb = (1.0 - EB_ALPHA) * self.z_no_eb + EB_ALPHA * (pzn - y).powi(2);
            self.z_no_p[jz] = (pzn + LR_Z * (y - pzn)).clamp(0.0, 1.0);
        }
        self.w_eb = (1.0 - EB_ALPHA) * self.w_eb + EB_ALPHA * (pw - y).powi(2);
        self.w_p[pb] = (pw + LR_W * (y - pw)).clamp(0.0, 1.0);
        self.hist = ((self.hist << 1) | (b & 1)) & 0x3F;
        self.hist_valid = self.hist_valid.saturating_add(1).min(6);
        self.seen_mask |= (1u8 << pb) | (1u8 << b);
    }
    fn replay_dark(&mut self, log: &[(u64, Option<usize>, Option<u16>)], na: usize) {
        for &(tk, pz, pa) in log { self.step_obs(tk, 0, 0, pz, pa, na); }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LatentProto {
    allocated: bool,
    w: Vec<f32>,
    norm: f32,
    hits: u64,
    #[serde(default)] peak_k: u16,
    act_ema: f32,
    last_tick: u64,
}

impl LatentProto {
    fn empty(d: usize) -> Self { Self { allocated: false, w: vec![0.0; d], norm: 0.0, hits: 0, peak_k: 0, act_ema: 0.0, last_tick: 0 } }
    fn set_from(&mut self, gx: &[(usize, f32)], tick: u64) {
        self.w.fill(0.0);
        let mut n2 = 0.0f32;
        for &(i, v) in gx { self.w[i] = v; n2 += v * v; }
        let inv = 1.0 / n2.sqrt().max(1e-6);
        for &(i, _) in gx { self.w[i] *= inv; }
        self.norm = 1.0; self.allocated = true; self.hits = 1; self.peak_k = gx.len() as u16; self.act_ema = 0.1; self.last_tick = tick;
    }
    fn update_toward(&mut self, gx: &[(usize, f32)], gx_norm: f32, tick: u64, grow: bool) {
        self.hits = self.hits.saturating_add(1);
        let lr = if grow { 0.35 } else { (1.0 / (self.hits as f32 + 3.0)).max(0.03) };
        if (gx.len() as u16) > self.peak_k { self.peak_k = gx.len() as u16; }
        let inv_x = 1.0 / gx_norm.max(1e-6);
        for w in &mut self.w { *w *= 1.0 - lr; }
        for &(i, v) in gx { self.w[i] += lr * (v * inv_x); }
        let n2: f32 = self.w.iter().map(|&v| v * v).sum();
        if n2 > 1e-12 { let inv = 1.0 / n2.sqrt(); for w in &mut self.w { *w *= inv; } self.norm = 1.0; }
        self.last_tick = tick;
    }
}

/// Autonomous sparse predictive latent-state assembly zone (`x_t in {0, 1}^D -> z_t in {0, 1}^M`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentAssemblyZone {
    config: LatentConfig,
    tick: u64,
    action_updates: u64,
    recruits: u64,
    recycles: u64,
    has_prev: bool,
    prev_obs: Vec<u8>,
    prev_winner: Option<usize>,
    last_out: Vec<u8>,
    wires: Vec<WireUnit>,
    protos: Vec<LatentProto>,
    #[serde(default)] dark_log: Vec<(u64, Option<usize>, Option<u16>)>,
    #[serde(default)] lateral: Option<LateralState>,
    #[serde(default)] last_cleared_mask: u64,
}

impl LatentAssemblyZone {
    pub fn new(config: LatentConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let (d, m, na) = (usize::from(config.in_dim), usize::from(config.num_latents), usize::from(config.num_actions));
        let mut protos: Vec<LatentProto> = (0..m).map(|_| LatentProto::empty(d)).collect();
        if config.frozen_random {
            let mut rng = config.seed.wrapping_add(0x88a1_5e3d_2b1c_9f07);
            for p in &mut protos {
                let mut n2 = 0.0f32;
                for wi in &mut p.w { let v = 2.0 * sm_unit(&mut rng) - 1.0; *wi = v; n2 += v * v; }
                let inv = 1.0 / n2.sqrt().max(1e-6);
                for wi in &mut p.w { *wi *= inv; }
                p.norm = 1.0; p.allocated = true;
            }
        }
        let lateral = config.use_lateral_salience.then(|| LateralState::new(d, na));
        Ok(Self {
            config, tick: 0, action_updates: 0, recruits: 0, recycles: 0,
            has_prev: false, prev_obs: vec![0; d], prev_winner: None, last_out: vec![0; m],
            wires: (0..d).map(|_| WireUnit::new(na, m)).collect(), protos, dark_log: Vec::new(),
            lateral, last_cleared_mask: 0,
        })
    }

    #[inline] pub fn config(&self) -> LatentConfig { self.config }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    #[inline] pub fn recruits(&self) -> u64 { self.recruits }
    #[inline] pub fn recycles(&self) -> u64 { self.recycles }
    #[inline] pub fn last_out(&self) -> &[u8] { &self.last_out }
    #[inline] pub fn last_winner(&self) -> Option<usize> { self.prev_winner }
    #[inline] pub fn last_cleared_mask(&self) -> u64 { self.last_cleared_mask }
    pub fn is_proto_supported(&self, slot: usize) -> bool { self.protos.get(slot).is_some_and(|p| p.allocated && self.proto_supported(p)) }
    pub fn is_wire_in_winner(&self, i: usize) -> bool { self.prev_winner.is_some_and(|z| self.protos[z].w.get(i).is_some_and(|&w| w >= 0.12)) }
    pub fn wire_seen_both(&self, i: usize) -> bool { self.wires.get(i).is_some_and(|w| w.seen_mask == 3) }
    pub fn allocated_units(&self) -> usize { self.protos.iter().filter(|p| p.allocated).count() }
    pub fn active_supported_units(&self) -> usize { self.protos.iter().filter(|p| p.allocated && self.proto_supported(p)).count() }
    pub fn wire_authority(&self, i: usize) -> f32 {
        let wa = self.wires.get(i).map_or(0.0, |w| w.gate.authority());
        let la = self.lateral.as_ref().and_then(|l| l.gates.get(i)).map_or(0.0, AuthorityGate::authority);
        wa.max(la)
    }
    pub fn wire_retractions(&self, i: usize) -> u64 {
        let wr = self.wires.get(i).map_or(0, |w| w.gate.retractions);
        let lr = self.lateral.as_ref().and_then(|l| l.gates.get(i)).map_or(0, |g| g.retractions);
        wr.saturating_add(lr)
    }
    pub fn max_wire_authority(&self) -> f32 { (0..self.wires.len()).map(|i| self.wire_authority(i)).fold(0.0, f32::max) }
    pub fn mean_wire_authority(&self, indices: &[usize]) -> f32 {
        if indices.is_empty() { return 0.0; }
        indices.iter().map(|&i| self.wire_authority(i)).sum::<f32>() / indices.len() as f32
    }

    fn clear_proto_slot(&mut self, slot: usize) {
        if slot < 64 { self.last_cleared_mask |= 1u64 << slot; }
        let p = &mut self.protos[slot];
        p.allocated = false; p.w.fill(0.0); p.norm = 0.0; p.hits = 0; p.peak_k = 0; p.act_ema = 0.0; p.last_tick = 0;
        let na = usize::from(self.config.num_actions);
        for w in &mut self.wires {
            w.z_no_vis[slot] = 0; w.z_no_p[slot] = 0.5;
            for ai in 0..na { w.z_ac_vis[slot * na + ai] = 0; w.z_ac_p[slot * na + ai] = 0.5; }
        }
    }
    pub fn clear_continuity(&mut self) {
        if !self.dark_log.is_empty() {
            let na = usize::from(self.config.num_actions);
            for w in &mut self.wires { if !w.ever_active { w.replay_dark(&self.dark_log, na); } }
            self.dark_log.clear();
        }
        for w in &mut self.wires { w.hist = 0; w.hist_valid = 0; }
        self.has_prev = false;
        self.prev_obs.fill(0);
        self.prev_winner = None;
        self.last_out.fill(0);
    }

    fn proto_supported(&self, p: &LatentProto) -> bool {
        if self.config.frozen_random || !self.config.use_salience_gate { return true; }
        let mut sup = 0.0f32;
        for (i, &wi) in p.w.iter().enumerate() {
            if wi > 0.0 && self.wire_authority(i) >= SAL_THRESH { sup += wi * wi; }
        }
        sup >= MIN_SAL_OVERLAP
    }

    fn build_gated(&self, obs: &[u8]) -> (Vec<(usize, f32)>, f32) {
        let mut gx = Vec::new();
        let mut n2 = 0.0f32;
        let gated = self.config.use_salience_gate && !self.config.frozen_random;
        for (i, &b) in obs.iter().enumerate() {
            if b == 0 { continue; }
            let v = if !gated { 1.0 } else {
                let auth = self.wire_authority(i);
                if auth < SAL_THRESH { continue; }
                if self.config.mode == Mode::SpikingBinary { 1.0 } else { auth }
            };
            gx.push((i, v));
            n2 += v * v;
        }
        (gx, n2.sqrt())
    }

    fn match_best(&self, gx: &[(usize, f32)], gx_norm: f32) -> (Option<usize>, f32, bool, bool) {
        if gx.is_empty() || gx_norm <= 1e-6 { return (None, 0.0, false, false); }
        let gx_e2 = (gx_norm * gx_norm).max(1e-6);
        let cont_pz = (self.config.use_lateral_salience && !self.config.frozen_random).then_some(self.prev_winner).flatten();
        let (mut best_j, mut best_sim, mut best_score, mut grow_match, mut sub_match) = (None::<usize>, f32::NEG_INFINITY, f32::NEG_INFINITY, false, false);
        for (j, p) in self.protos.iter().enumerate() {
            if !p.allocated || !self.proto_supported(p) { continue; }
            let (mut dot, mut sub_e, mut cov_e) = (0.0f32, 0.0f32, 0.0f32);
            for &(i, v) in gx {
                let wi = p.w[i];
                dot += wi * v;
                sub_e += wi * wi;
                if wi >= 0.15 { cov_e += v * v; }
            }
            if dot <= 1e-6 { continue; }
            let sim = dot / (p.norm.max(1e-6) * gx_norm);
            let cont_bonus = if let Some(pz) = cont_pz && self.protos[pz].allocated {
                let ov: f32 = p.w.iter().zip(&self.protos[pz].w).map(|(&a, &b)| a * b).sum();
                0.15 * ov.max(0.0)
            } else { 0.0 };
            let score = sim + cont_bonus;
            let discrete = !self.config.frozen_random && !self.config.use_lateral_salience;
            let is_grow = discrete && (gx.len() as u16) > p.peak_k && sub_e >= 0.70 * p.norm * p.norm;
            let is_sub = discrete && sim >= 0.50 && cov_e >= 0.75 * gx_e2;
            if score > best_score { best_score = score; best_sim = sim; best_j = Some(j); grow_match = is_grow; sub_match = is_sub; }
        }
        (best_j, best_sim, grow_match, sub_match)
    }

    /// Strictly read-only encoding of an anonymous binary spike vector `x_t` into `z_t in {0, 1}^M`.
    pub fn encode_readonly(&self, obs: &[u8]) -> Result<Vec<u8>, CoreError> {
        val_bin_obs(obs, usize::from(self.config.in_dim))?;
        let m = usize::from(self.config.num_latents);
        let mut out = vec![0u8; m];
        let (gx, gx_norm) = self.build_gated(obs);
        let (best_j, best_sim, grow, sub) = self.match_best(&gx, gx_norm);
        if let Some(j) = best_j && (self.config.frozen_random || best_sim >= self.config.vigilance || grow || sub) {
            out[j] = 1;
        }
        Ok(out)
    }

    /// Read-only snapshot of learned parameters (wires + prototypes + counters) for frozen-learn invariance checks.
    pub fn learned_fingerprint_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(&self.action_updates, &self.recruits, &self.recycles, &self.wires, &self.protos, &self.lateral))
            .map_err(|e| CoreError::Serialization(e.to_string()))
    }

    pub fn reconnect(&mut self, opening: &[u8]) -> Result<&[u8], CoreError> {
        val_bin_obs(opening, usize::from(self.config.in_dim))?;
        self.clear_continuity();
        self.prev_obs.copy_from_slice(opening);
        for (w, &b) in self.wires.iter_mut().zip(opening) { w.hist = b & 1; w.hist_valid = 1; }
        self.has_prev = true;
        let (gx, gx_norm) = self.build_gated(opening);
        let (best_j, best_sim, grow, sub) = self.match_best(&gx, gx_norm);
        if let Some(j) = best_j && (self.config.frozen_random || best_sim >= self.config.vigilance || grow || sub) {
            self.last_out[j] = 1;
            self.prev_winner = Some(j);
        }
        Ok(&self.last_out)
    }

    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) -> Result<&[u8], CoreError> {
        self.step_causal(obs, prev_action, learn, true)
    }

    /// Step with explicit unconfounded-action flag for lateral causal onset estimation
    /// (prevents reverse-causal policy confounding `exog_velocity -> policy -> action` from
    /// leaking exogenous objects into self salience once closed-loop control matures).
    pub fn step_causal(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool, lateral_unconfounded: bool) -> Result<&[u8], CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.config.num_actions)?; }
        if let Some(o) = obs { val_bin_obs(o, usize::from(self.config.in_dim))?; }
        self.tick = self.tick.saturating_add(1);
        self.last_cleared_mask = 0;
        let Some(o) = obs else { self.clear_continuity(); return Ok(&self.last_out); };
        let (na, ed) = (usize::from(self.config.num_actions), self.config.use_event_driven);
        if !self.has_prev { return self.reconnect(o); }
        let pz = self.prev_winner.filter(|&j| self.protos[j].hits >= 16);
        if learn {
            if prev_action.is_some() { self.action_updates = self.action_updates.saturating_add(1); }
            let mut any_dark = false;
            for (i, (w, &b)) in self.wires.iter_mut().zip(o).enumerate() {
                let pb = usize::from(self.prev_obs[i]);
                if ed && !w.ever_active {
                    if b == 0 && pb == 0 { any_dark = true; continue; }
                    w.replay_dark(&self.dark_log, na);
                    w.ever_active = true;
                }
                w.step_obs(self.tick, pb, b, pz, prev_action, na);
            }
            if ed {
                if any_dark {
                    self.dark_log.push((self.tick, pz, prev_action));
                    if self.dark_log.len() >= DARK_LOG_CAP {
                        for w in &mut self.wires { if !w.ever_active { w.replay_dark(&self.dark_log, na); } }
                        self.dark_log.clear();
                    }
                } else if !self.dark_log.is_empty() {
                    self.dark_log.clear();
                }
            }
            if lateral_unconfounded && let Some(lat) = self.lateral.as_mut() {
                let d = self.wires.len();
                let active_prev: Vec<usize> = (0..d).filter(|&j| self.prev_obs[j] == 1 && lat.base_p[j] < 0.65).collect();
                for (i, &b) in o.iter().enumerate() {
                    let (pb, y) = (self.prev_obs[i], f32::from(b));
                    lat.base_p[i] = 0.99 * lat.base_p[i] + 0.01 * y;
                    if pb != 0 || lat.base_p[i] >= 0.65 { continue; }
                    if let Some(a) = prev_action {
                        let ai = usize::from(a);
                        let mut best_j: Option<(f32, f32, f32)> = None;
                        for &j in &active_prev {
                            if j == i { continue; }
                            let ij = i * d + j;
                            if lat.vis[ij] < 12 { continue; }
                            let ija = ij * na + ai;
                            if lat.ac_vis[ija] < 4 { continue; }
                            let gain = lat.no_eb[ij] - lat.ac_eb[ij];
                            let (p_ac, p_no) = (lat.ac_p[ija], lat.no_p[ij]);
                            if gain > 0.03 && (p_ac - 0.5).abs() >= 0.20 && (p_ac - p_no).abs() >= MIN_PRED_SEP && best_j.is_none_or(|(bg, _, _)| gain > bg) {
                                best_j = Some((gain, p_ac, p_no));
                            }
                        }
                        if self.wires[i].seen_mask == 3 && let Some((_, p_ac, p_no)) = best_j {
                            let br = Some(f64::from((p_ac - y).powi(2)));
                            lat.gates[i].observe(self.tick, wire_err(p_ac, y), wire_err(p_no, y), (2.0 * p_ac - 1.0).abs(), (p_ac >= 0.5) != (b == 1), br);
                        }
                        for &j in &active_prev {
                            if j == i { continue; }
                            let ij = i * d + j;
                            let ija = ij * na + ai;
                            let (pno, pac) = (lat.no_p[ij], lat.ac_p[ija]);
                            if lat.vis[ij] >= 4 { lat.no_eb[ij] = 0.96 * lat.no_eb[ij] + 0.04 * (pno - y).powi(2); }
                            if lat.ac_vis[ija] >= 2 { lat.ac_eb[ij] = 0.96 * lat.ac_eb[ij] + 0.04 * (pac - y).powi(2); }
                            lat.no_p[ij] = if lat.vis[ij] == 0 { y } else { pno + 0.12 * (y - pno) };
                            lat.vis[ij] = lat.vis[ij].saturating_add(1);
                            lat.ac_p[ija] = if lat.ac_vis[ija] == 0 { lat.no_p[ij] } else { pac + 0.18 * (y - pac) };
                            lat.ac_vis[ija] = lat.ac_vis[ija].saturating_add(1);
                        }
                    } else {
                        for &j in &active_prev {
                            if j == i { continue; }
                            let ij = i * d + j;
                            let pno = lat.no_p[ij];
                            if lat.vis[ij] >= 4 { lat.no_eb[ij] = 0.96 * lat.no_eb[ij] + 0.04 * (pno - y).powi(2); }
                            lat.no_p[ij] = if lat.vis[ij] == 0 { y } else { pno + 0.12 * (y - pno) };
                            lat.vis[ij] = lat.vis[ij].saturating_add(1);
                        }
                    }
                }
            }
        }
        let (gx, gx_norm) = self.build_gated(o);
        let (best_j, best_sim, grow, sub) = self.match_best(&gx, gx_norm);
        let winner = if gx.is_empty() || gx_norm <= 1e-6 {
            None
        } else if self.config.frozen_random {
            best_j
        } else if let Some(j) = best_j && (best_sim >= self.config.vigilance || grow || sub) {
            if learn {
                if best_sim >= self.config.vigilance || grow {
                    self.protos[j].update_toward(&gx, gx_norm, self.tick, grow);
                } else {
                    self.protos[j].hits = self.protos[j].hits.saturating_add(1);
                    self.protos[j].last_tick = self.tick;
                }
                // Consolidate redundant or subset early fragments absorbed into a stronger prototype
                // (disabled for continuous lateral spatial sheets where adjacent body positions overlap).
                if !self.config.use_lateral_salience {
                    let mut remove = Vec::new();
                    for k in 0..self.protos.len() {
                        if k == j || !self.protos[k].allocated || !self.proto_supported(&self.protos[k]) { continue; }
                        let dot: f32 = self.protos[j].w.iter().zip(&self.protos[k].w).map(|(&a, &b)| a * b).sum();
                        let sub_k: f32 = self.protos[j].w.iter().zip(&self.protos[k].w).filter(|&(&a, _)| a >= 0.12).map(|(_, &b)| b * b).sum();
                        if dot >= 0.60 {
                            let rm = if self.protos[j].hits >= self.protos[k].hits { k } else { j };
                            remove.push(rm);
                            if rm == j { break; }
                        } else if sub_k >= 0.70 * self.protos[k].norm * self.protos[k].norm && self.protos[j].hits >= self.protos[k].hits.saturating_add(4) {
                            remove.push(k);
                        }
                    }
                    let mut removed_self = false;
                    for rm in remove {
                        self.clear_proto_slot(rm);
                        if rm == j { removed_self = true; }
                    }
                    if removed_self {
                        let (nj, _, _, _) = self.match_best(&gx, gx_norm);
                        if let Some(nk) = nj { self.protos[nk].last_tick = self.tick; }
                        return self.finish_step(o, nj, learn);
                    }
                }
            }
            Some(j)
        } else if learn {
            // Allocate an unused slot first; otherwise recycle a denervated or stale slot.
            let free = self.protos.iter().position(|p| !p.allocated);
            if let Some(slot) = free {
                self.protos[slot].set_from(&gx, self.tick);
                self.recruits = self.recruits.saturating_add(1);
                Some(slot)
            } else {
                let denerv = self.protos.iter().enumerate()
                    .filter(|(_, p)| !self.proto_supported(p))
                    .min_by_key(|(_, p)| p.last_tick)
                    .map(|(j, _)| j);
                let stale = denerv.or_else(|| {
                    self.protos.iter().enumerate()
                        .filter(|(_, p)| self.tick.saturating_sub(p.last_tick) >= 240 && p.act_ema < 0.005)
                        .min_by_key(|(_, p)| p.last_tick)
                        .map(|(j, _)| j)
                });
                if let Some(slot) = stale {
                    self.clear_proto_slot(slot);
                    self.protos[slot].set_from(&gx, self.tick);
                    self.recycles = self.recycles.saturating_add(1);
                    Some(slot)
                } else if let Some(j) = best_j && (!self.config.use_lateral_salience || best_sim >= 0.30) {
                    self.protos[j].update_toward(&gx, gx_norm, self.tick, false);
                    Some(j)
                } else {
                    best_j
                }
            }
        } else {
            None
        };
        self.finish_step(o, winner, learn)
    }

    fn finish_step(&mut self, o: &[u8], winner: Option<usize>, learn: bool) -> Result<&[u8], CoreError> {
        if learn && !self.config.frozen_random {
            let mut prune = Vec::new();
            for (j, p) in self.protos.iter().enumerate() {
                if !p.allocated { continue; }
                let idle = self.tick.saturating_sub(p.last_tick);
                let supported = self.proto_supported(p);
                let act_next = 0.99 * p.act_ema + if winner == Some(j) { 0.01 } else { 0.0 };
                let prune_stale = !supported || !self.config.use_lateral_salience;
                if winner != Some(j) && ((p.hits <= 4 && idle >= 120) || (prune_stale && idle >= 240 && act_next < 0.005)) {
                    prune.push(j);
                }
            }
            for (j, p) in self.protos.iter_mut().enumerate() {
                if p.allocated { p.act_ema = 0.99 * p.act_ema + if winner == Some(j) { 0.01 } else { 0.0 }; }
            }
            for j in prune { self.clear_proto_slot(j); }
        }
        self.last_out.fill(0);
        if let Some(j) = winner { self.last_out[j] = 1; }
        self.prev_winner = winner;
        self.prev_obs.copy_from_slice(o);
        Ok(&self.last_out)
    }

    pub fn validate_state(&self) -> Result<(), CoreError> {
        self.config.validate()?;
        let (d, m, na) = (usize::from(self.config.in_dim), usize::from(self.config.num_latents), usize::from(self.config.num_actions));
        if self.prev_obs.len() != d || self.last_out.len() != m || self.wires.len() != d || self.protos.len() != m {
            return Err(CoreError::Serialization("LatentAssemblyZone dimension mismatch".into()));
        }
        if self.prev_winner.is_some_and(|j| j >= m) { return Err(CoreError::Serialization("LatentAssemblyZone prev_winner out of bounds".into())); }
        for w in &self.wires {
            if w.a_p.len() != 2 * na || w.a_vis.len() != 2 * na || w.z_no_p.len() != m || w.z_no_vis.len() != m || w.z_ac_p.len() != m * na || w.z_ac_vis.len() != m * na || (!w.hist_p.is_empty() && (w.hist_p.len() != HIST_LEN || w.hist_vis.len() != HIST_LEN)) {
                return Err(CoreError::Serialization("LatentAssemblyZone WireUnit dimension mismatch".into()));
            }
        }
        for p in &self.protos { if p.w.len() != d { return Err(CoreError::Serialization("LatentAssemblyZone proto dimension mismatch".into())); } }
        if let Some(lat) = &self.lateral {
            if lat.base_p.len() != d || lat.no_p.len() != d * d || lat.no_eb.len() != d * d || lat.ac_p.len() != d * d * na || lat.ac_eb.len() != d * d || lat.vis.len() != d * d || lat.ac_vis.len() != d * d * na || lat.gates.len() != d {
                return Err(CoreError::Serialization("LatentAssemblyZone LateralState dimension mismatch".into()));
            }
        }
        Ok(())
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; s.validate_state()?; Ok(s) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render_4state(st: usize, rng: &mut u64, perm: &[usize; 64], clock: usize, swap: bool) -> [u8; 64] {
        let mut raw = [0u8; 64];
        let nu = |r: &mut u64| -> u32 { *r = r.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*r >> 32) as u32 };
        let (ctrl_off, dist_off) = if swap { (32, 0) } else { (0, 32) };
        for i in 0..32 {
            let on = i / 8 == st;
            let bit = if on { u8::from(nu(rng) % 100 >= 15) } else { u8::from(nu(rng) % 100 < 3) };
            raw[ctrl_off + i] = bit;
        }
        for i in 0..16 { raw[dist_off + i] = (nu(rng) & 1) as u8; }
        for i in 0..16 { raw[dist_off + 16 + i] = u8::from(i / 4 == clock); }
        let mut out = [0u8; 64];
        for i in 0..64 { out[perm[i]] = raw[i]; }
        out
    }

    #[test] fn latent_zone_salience_ed_parity_actionless_noise_and_remap_both_modes() {
        let mut perm = [0usize; 64];
        for (i, p) in perm.iter_mut().enumerate() { *p = (i * 17 + 5) % 64; }
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            // 1. Exact ED vs dense parity + noise/clock silence + 4-state discovery + remap retraction.
            let c0 = LatentConfig::new(64, 10, 4, 9700, mode);
            let mut c1 = c0; c1.use_event_driven = true;
            let (mut z0, mut z1) = (LatentAssemblyZone::new(c0).unwrap(), LatentAssemblyZone::new(c1).unwrap());
            let (mut rng, mut st, mut pa) = (9700u64, 0usize, None::<u16>);
            let open = render_4state(st, &mut rng, &perm, 0, false);
            assert_eq!(z0.reconnect(&open).unwrap(), z1.reconnect(&open).unwrap());
            for t in 1..=1600usize {
                let swap = t > 800;
                let obs = (t != 200).then(|| render_4state(st, &mut rng, &perm, t % 4, swap));
                let o0 = z0.step(obs.as_ref().map(|x| &x[..]), pa, true).unwrap().to_vec();
                let o1 = z1.step(obs.as_ref().map(|x| &x[..]), pa, true).unwrap().to_vec();
                assert_eq!(o0, o1, "ED parity mismatch at tick {t}");
                if t == 800 {
                    let ctrl_idx: Vec<usize> = (0..32).map(|i| perm[i]).collect();
                    let dist_idx: Vec<usize> = (32..64).map(|i| perm[i]).collect();
                    let cs = z0.mean_wire_authority(&ctrl_idx);
                    let w0 = &z0.wires[perm[0]];
                    let mut auths: Vec<f32> = ctrl_idx.iter().map(|&i| z0.wire_authority(i)).collect();
                    auths.sort_by(|a, b| a.total_cmp(b));
                    let rets: u64 = ctrl_idx.iter().map(|&i| z0.wire_retractions(i)).sum();
                    let gt30 = auths.iter().filter(|&&a| a >= 0.30).count();
                    assert!(cs >= 0.55, "ctrl sal too low: cs={cs:.4} gt30={gt30}/32 rets={rets} q=[{:.2},{:.2},{:.2}] units={} w0=(auth={:.3} w={} l={} ret={} vol={:.2} ev={:.2})",
                        auths[0], auths[16], auths[31], z0.active_supported_units(), w0.gate.authority(), w0.gate.wins, w0.gate.losses, w0.gate.retractions, w0.gate.volatility(), w0.gate.evidence());
                    assert!(dist_idx.iter().map(|&i| z0.wire_authority(i)).fold(0.0f32, f32::max) <= 0.05, "distractor leaked!");
                    assert!((3..=7).contains(&z0.active_supported_units()), "units={}", z0.active_supported_units());
                    // Frozen learn=false and read-only query invariance + checkpoint roundtrip.
                    let snap = z0.save_bytes().unwrap();
                    let fp = z0.learned_fingerprint_bytes().unwrap();
                    let _ = z0.encode_readonly(&open).unwrap();
                    assert_eq!(z0.save_bytes().unwrap(), snap);
                    let mut z_ro = LatentAssemblyZone::load_bytes(&snap).unwrap();
                    z_ro.step(Some(&open), Some(0), false).unwrap();
                    assert_eq!(z_ro.learned_fingerprint_bytes().unwrap(), fp);
                }
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = ((rng >> 32) % 4) as u16;
                let (mut x, mut y) = (st % 2, st / 2);
                match a { 0 => x = 0, 1 => x = 1, 2 => y = 0, _ => y = 1 }
                st = y * 2 + x;
                pa = obs.map(|_| a);
            }
            let old_idx: Vec<usize> = (0..32).map(|i| perm[i]).collect();
            let new_idx: Vec<usize> = (32..64).map(|i| perm[i]).collect();
            assert!(z0.mean_wire_authority(&old_idx) <= 0.10, "old wires must retract: {}", z0.mean_wire_authority(&old_idx));
            assert!(z0.mean_wire_authority(&new_idx) >= 0.60, "new wires must adapt: {}", z0.mean_wire_authority(&new_idx));
            assert!(old_idx.iter().filter(|&&i| z0.wire_retractions(i) > 0).count() >= 24);

            // 2. Actionless & pure noise walls -> zero authority, zero recruits.
            let mut za = LatentAssemblyZone::new(LatentConfig::new(64, 10, 4, 9701, mode)).unwrap();
            let mut zn = LatentAssemblyZone::new(LatentConfig::new(64, 10, 4, 9702, mode)).unwrap();
            let mut r2 = 9701u64;
            let o0 = render_4state(0, &mut r2, &perm, 0, false);
            za.reconnect(&o0).unwrap(); zn.reconnect(&o0).unwrap();
            for t in 1..=300usize {
                let ob = render_4state(t % 4, &mut r2, &perm, t % 4, false);
                za.step(Some(&ob), None, true).unwrap();
                let mut nobs = [0u8; 64];
                for x in &mut nobs { r2 = r2.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1); *x = ((r2 >> 32) & 1) as u8; }
                zn.step(Some(&nobs), Some((t % 4) as u16), true).unwrap();
            }
            assert_eq!((za.action_updates(), za.max_wire_authority(), za.allocated_units()), (0, 0.0, 0));
            assert_eq!((zn.max_wire_authority(), zn.allocated_units()), (0.0, 0));

            // 3. Lockstep period-4 motor policy synchronized with period-4 external clock must stay at 0.0 salience!
            let mut zc = LatentAssemblyZone::new(LatentConfig::new(16, 6, 4, 9703, mode)).unwrap();
            let mk_clk = |ph: usize| -> [u8; 16] { let mut v = [0u8; 16]; for k in 0..4 { v[ph * 4 + k] = 1; } v };
            zc.reconnect(&mk_clk(0)).unwrap();
            for t in 1..=500usize {
                let x = mk_clk(t % 4);
                // Exact lockstep: action == (t - 1) % 4 is 100% correlated with the uncontrollable 4-phase clock!
                zc.step(Some(&x), Some(((t - 1) % 4) as u16), true).unwrap();
            }
            assert_eq!((zc.max_wire_authority(), zc.allocated_units()), (0.0, 0), "6-bit wire history must reject lockstep period-4 clock!");

            // 4. Policy-locked 92%-deterministic loop on 15%-dropout controllable wires must hold high salience without false collapse.
            let mut zp = LatentAssemblyZone::new(LatentConfig::new(64, 10, 4, 9704, mode)).unwrap();
            let (mut rp, mut stp, mut pap) = (9704u64, 0usize, None::<u16>);
            let op0 = render_4state(stp, &mut rp, &perm, 0, false);
            zp.reconnect(&op0).unwrap();
            for t in 1..=2000usize {
                let obs = render_4state(stp, &mut rp, &perm, t % 4, false);
                zp.step(Some(&obs), pap, true).unwrap();
                rp = rp.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = if t <= 700 || (rp >> 32) % 100 < 8 { ((rp >> 40) % 4) as u16 } else {
                    match stp { 0 => 1, 1 => 3, 3 => 2, _ => 0 }
                };
                let (mut x, mut y) = (stp % 2, stp / 2);
                match a { 0 => x = 0, 1 => x = 1, 2 => y = 0, _ => y = 1 }
                stp = y * 2 + x; pap = Some(a);
            }
            let cidx: Vec<usize> = (0..32).map(|i| perm[i]).collect();
            let didx: Vec<usize> = (32..64).map(|i| perm[i]).collect();
            assert!(zp.mean_wire_authority(&cidx) >= 0.65, "policy-locked ctrl sal collapsed: {:.3}", zp.mean_wire_authority(&cidx));
            assert!(didx.iter().map(|&i| zp.wire_authority(i)).fold(0.0f32, f32::max) <= 0.05, "policy-locked distractor leaked!");
        }
    }
}
