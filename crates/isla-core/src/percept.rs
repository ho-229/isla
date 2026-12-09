//! Reusable perception, episodic memory, external rollout, and `L3` developmental authority primitives.
//!
//! No duplicate player structs live here; the single closed-loop [`crate::Agent`] composes these.

use crate::graph::{Mode, SparseGraph};
pub use crate::ops::argmax;
use crate::ops::{sm_unit, sparse_topk_inner, sparse_topk_theta};
use crate::{CoreError, SensoryInput};
use serde::{Deserialize, Serialize};

pub const PATCH_DIM: usize = 16;
const VAL_HIDDEN: usize = 64; const VAL_K: usize = 8; const ETA_VAL: f32 = 0.65;
const H_DG: usize = 512; const K_DG: usize = 8;

/// Receipt returned by [`MotionCompLayer::observe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotionCompOut { pub transition_valid: bool, pub shift: (i8, i8), pub raw_interior_changes: u32, pub residual_changes: u32 }

/// Pluggable 2D global integer `[-1, 1]^2` shift estimator + compensated residual event extractor.
/// Applies a physical multi-pixel gate (`raw >= 10`, residual reduction `>= 60%`, matched lit `>= 8`)
/// so a single small moving body never triggers a false camera-saccade shift.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionCompLayer {
    width: u16, height: u16, has_prev: bool, prev: Vec<u8>,
    pub last_shift: (i8, i8), pub residual_onset: Vec<u16>, pub residual_offset: Vec<u16>,
}

impl MotionCompLayer {
    pub fn new(width: u16, height: u16) -> Result<Self, CoreError> {
        let n = usize::from(width) * usize::from(height);
        if n == 0 || n > usize::from(u16::MAX) { return Err(CoreError::InvalidDimensions { width, height }); }
        Ok(Self { width, height, has_prev: false, prev: vec![0; n], last_shift: (0, 0), residual_onset: Vec::with_capacity(n), residual_offset: Vec::with_capacity(n) })
    }
    pub fn validate(&self, frame: SensoryInput<'_>) -> Result<(), CoreError> {
        if frame.width != self.width || frame.height != self.height { return Err(CoreError::DimensionMismatch { expected: (self.width, self.height), got: (frame.width, frame.height) }); }
        if frame.cells.len() != self.prev.len() { return Err(CoreError::LengthMismatch { expected: self.prev.len(), got: frame.cells.len() }); }
        frame.cells.iter().enumerate().find(|(_, v)| **v > 1).map_or(Ok(()), |(index, &value)| Err(CoreError::NonBinaryCell { index, value }))
    }
    pub fn clear_continuity(&mut self) { self.has_prev = false; self.last_shift = (0, 0); self.residual_onset.clear(); self.residual_offset.clear(); }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> { self.validate(opening)?; self.prev.copy_from_slice(opening.cells); self.clear_continuity(); self.has_prev = true; Ok(()) }

    pub fn observe(&mut self, frame: SensoryInput<'_>, enabled: bool) -> Result<MotionCompOut, CoreError> { self.observe_ed(frame, enabled, false) }
    pub fn observe_ed(&mut self, frame: SensoryInput<'_>, enabled: bool, ed: bool) -> Result<MotionCompOut, CoreError> {
        self.validate(frame)?;
        self.residual_onset.clear(); self.residual_offset.clear();
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        if !self.has_prev || w < 3 || h < 3 {
            self.prev.copy_from_slice(frame.cells); self.has_prev = true; self.last_shift = (0, 0);
            return Ok(MotionCompOut { transition_valid: false, shift: (0, 0), raw_interior_changes: 0, residual_changes: 0 });
        }
        let (prev, curr) = (&self.prev, frame.cells);
        if ed && prev.as_slice() == curr { self.last_shift = (0, 0); return Ok(MotionCompOut { transition_valid: true, shift: (0, 0), raw_interior_changes: 0, residual_changes: 0 }); }
        let eval_shift = |gx: i8, gy: i8| -> (u32, u32) {
            let (mut mis, mut matched_on) = (0u32, 0u32);
            for y in 1..(h - 1) {
                let (cy, py) = (y * w, (y as isize - gy as isize) as usize * w);
                for x in 1..(w - 1) {
                    let (a, b) = (curr[cy + x], prev[py + (x as isize - gx as isize) as usize]);
                    if a != b { mis += 1; } else if a == 1 { matched_on += 1; }
                }
            }
            (mis, matched_on)
        };
        let (raw, _) = eval_shift(0, 0);
        let mut best = (raw, 0u8, 0i8, 0i8, 0u32);
        if enabled && raw >= 10 {
            for gy in -1i8..=1 { for gx in -1i8..=1 {
                if gx == 0 && gy == 0 { continue; }
                let (mis, mon) = eval_shift(gx, gy);
                if mon >= 8 && mis * 10 <= raw * 4 {
                    let cand = (mis, gx.unsigned_abs() + gy.unsigned_abs(), gx, gy, mon);
                    if cand < best { best = cand; }
                }
            } }
        }
        let (gx, gy) = (best.2, best.3);
        for y in 1..(h - 1) {
            let (cy, py) = (y * w, (y as isize - gy as isize) as usize * w);
            for x in 1..(w - 1) {
                let (a, b) = (curr[cy + x], prev[py + (x as isize - gx as isize) as usize]);
                if a != b { if a == 1 { self.residual_onset.push((cy + x) as u16); } else { self.residual_offset.push((cy + x) as u16); } }
            }
        }
        self.prev.copy_from_slice(curr); self.last_shift = (gx, gy);
        Ok(MotionCompOut { transition_valid: true, shift: (gx, gy), raw_interior_changes: raw, residual_changes: best.0 })
    }
}

/// Online sparse `top-k` appearance-to-utility predictor over generic `4x4` binary contour patches.
/// Opt-in `plastic` mode enables backprop-free local competitive Hebbian receptive-field alignment,
/// firing-rate homeostasis (`theta`), and third-factor opposite-valence repulsion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AppearanceValenceNet {
    mode: Mode, w_in: Vec<f32>, w_out: Vec<f32>, vis: Vec<f32>, last_hit: Vec<u64>, hits: u64,
    #[serde(default)] use_event_driven: bool, #[serde(default)] replay_hits: u64,
    #[serde(default)] plastic: bool, #[serde(default)] no_homeo: bool, #[serde(default)] no_third: bool,
    #[serde(default)] rate: Vec<f32>, #[serde(default)] theta: Vec<f32>, #[serde(default)] rf_updates: u64,
}

impl AppearanceValenceNet {
    pub fn new(seed: u64, mode: Mode) -> Self {
        let mut s = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        Self { mode, w_in: (0..VAL_HIDDEN * PATCH_DIM).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect(), w_out: vec![0.0; VAL_HIDDEN], vis: vec![0.0; VAL_HIDDEN], last_hit: vec![0; VAL_HIDDEN], hits: 0, use_event_driven: false, replay_hits: 0, plastic: false, no_homeo: false, no_third: false, rate: Vec::new(), theta: Vec::new(), rf_updates: 0 }
    }
    pub fn with_event_driven(mut self, ed: bool) -> Self { self.use_event_driven = ed; self }
    pub fn with_plastic_cortex(mut self, enabled: bool, no_homeo: bool, no_third: bool) -> Self {
        self.plastic = enabled; self.no_homeo = no_homeo; self.no_third = no_third;
        if enabled {
            self.rate = vec![VAL_K as f32 / VAL_HIDDEN as f32; VAL_HIDDEN];
            self.theta = vec![0.0; VAL_HIDDEN];
            for j in 0..VAL_HIDDEN {
                let row = &mut self.w_in[j * PATCH_DIM..(j + 1) * PATCH_DIM];
                let nrm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
                if nrm > 1e-6 { for v in row { *v /= nrm; } }
            }
        }
        self
    }
    fn encode(&self, patch: &[u8; PATCH_DIM]) -> Vec<(usize, f32)> {
        if self.plastic && !self.no_homeo && self.theta.len() == VAL_HIDDEN {
            sparse_topk_theta(&self.w_in, &self.theta, patch, VAL_HIDDEN, PATCH_DIM, VAL_K, self.mode, self.use_event_driven)
        } else {
            sparse_topk_inner(&self.w_in, None, patch, VAL_HIDDEN, PATCH_DIM, VAL_K, self.mode, false, self.use_event_driven)
        }
    }
    /// Strictly read-only active cortical unit indices for representation diagnostics.
    pub fn encode_indices(&self, patch: &[u8; PATCH_DIM]) -> Vec<usize> { self.encode(patch).into_iter().map(|(j, _)| j).collect() }
    #[inline] pub fn w_in(&self) -> &[f32] { &self.w_in }
    #[inline] pub fn theta(&self) -> &[f32] { &self.theta }
    #[inline] pub fn rf_updates(&self) -> u64 { self.rf_updates }
    /// Read-only `(expected_utility in [-1, 1], confidence in [0, 1], staleness)`.
    pub fn migrate_and_validate(&mut self) -> Result<(), CoreError> {
        if self.w_in.len() != VAL_HIDDEN * PATCH_DIM || self.w_out.len() != VAL_HIDDEN || self.vis.len() != VAL_HIDDEN || self.last_hit.len() != VAL_HIDDEN {
            return Err(CoreError::Serialization("AppearanceValenceNet dimension mismatch".into()));
        }
        if self.plastic {
            if self.theta.is_empty() { self.theta = vec![0.0; VAL_HIDDEN]; }
            else if self.theta.len() != VAL_HIDDEN { return Err(CoreError::Serialization("AppearanceValenceNet theta mismatch".into())); }
            if self.rate.is_empty() { self.rate = vec![VAL_K as f32 / VAL_HIDDEN as f32; VAL_HIDDEN]; }
            else if self.rate.len() != VAL_HIDDEN { return Err(CoreError::Serialization("AppearanceValenceNet rate mismatch".into())); }
        } else {
            if !self.theta.is_empty() && self.theta.len() != VAL_HIDDEN { return Err(CoreError::Serialization("AppearanceValenceNet theta mismatch".into())); }
            if !self.rate.is_empty() && self.rate.len() != VAL_HIDDEN { return Err(CoreError::Serialization("AppearanceValenceNet rate mismatch".into())); }
        }
        Ok(())
    }
    pub fn predict(&self, patch: &[u8; PATCH_DIM]) -> (f32, f32, f32) {
        if self.use_event_driven && self.hits == 0 && self.replay_hits == 0 { return (0.0, 0.0, 0.0); }
        let act = self.encode(patch);
        if act.is_empty() { return (0.0, 0.0, 0.0); }
        let (mut sum, mut conf, mut stale, n) = (0.0f32, 0.0f32, 0.0f32, act.len() as f32);
        for &(j, v) in &act { sum += self.w_out[j] * v; conf += self.vis[j] / (self.vis[j] + 1.5); stale += self.hits.saturating_sub(self.last_hit[j]).min(24) as f32; }
        (sum.clamp(-1.0, 1.0), conf / n, stale / n)
    }
    pub fn update(&mut self, patch: &[u8; PATCH_DIM], utility: f32) -> (f32, f32, bool) { self.update_with_lr(patch, utility, ETA_VAL, false) }
    pub fn update_replay(&mut self, patch: &[u8; PATCH_DIM], utility: f32, lr: f32) { let _ = self.update_with_lr(patch, utility, lr, true); }
    fn update_with_lr(&mut self, patch: &[u8; PATCH_DIM], utility: f32, lr: f32, is_replay: bool) -> (f32, f32, bool) {
        let act = self.encode(patch); if act.is_empty() { return (0.0, 0.0, false); }
        let (mut sum, mut conf, n) = (0.0f32, 0.0f32, act.len() as f32);
        for &(j, v) in &act { sum += self.w_out[j] * v; conf += self.vis[j] / (self.vis[j] + 1.5); }
        let (pred, conf, target) = (sum.clamp(-1.0, 1.0), conf / n, utility.clamp(-1.0, 1.0));
        let hce = !is_replay && pred.abs() >= 0.5 && pred * target < 0.0;
        if is_replay { self.replay_hits = self.replay_hits.saturating_add(1); } else { self.hits = self.hits.saturating_add(1); }
        let step = (lr / act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1.0)) * (target - pred);
        if self.plastic && target.abs() >= 1e-6 {
            self.rf_updates = self.rf_updates.saturating_add(1);
            if !self.no_homeo && self.theta.len() == VAL_HIDDEN && self.rate.len() == VAL_HIDDEN {
                let (alpha, target_rate) = (if is_replay { 0.024 } else { 0.040 }, VAL_K as f32 / VAL_HIDDEN as f32);
                let mut fired = [false; VAL_HIDDEN];
                for &(j, _) in &act { fired[j] = true; }
                for j in 0..VAL_HIDDEN {
                    let f = if fired[j] { 1.0 } else { 0.0 };
                    self.rate[j] = (1.0 - alpha) * self.rate[j] + alpha * f;
                    self.theta[j] = (2.0 * (self.rate[j] - target_rate)).clamp(0.0, 0.45);
                }
            }
            let base_eta = if is_replay { 0.14 } else { 0.24 };
            for &(j, _) in &act {
                let opp = !self.no_third && !hce && self.vis[j] >= 0.5 && self.w_out[j] * target < -0.02;
                let row = &mut self.w_in[j * PATCH_DIM..(j + 1) * PATCH_DIM];
                if opp {
                    let rep = if is_replay { 0.10 } else { 0.22 };
                    for (w, &b) in row.iter_mut().zip(patch) { if b != 0 { *w -= rep; } }
                } else if !hce {
                    let eta = base_eta / (1.0 + 0.18 * self.vis[j]);
                    for (w, &b) in row.iter_mut().zip(patch) { let tgt_w = if b != 0 { 1.0 } else { -0.35 }; *w += eta * (tgt_w - *w); }
                }
                let nrm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
                if nrm > 1e-6 { for w in row { *w /= nrm; } }
            }
        }
        for &(j, v) in &act {
            if hce { self.vis[j] *= 0.25; }
            self.w_out[j] = (self.w_out[j] + step * v).clamp(-1.0, 1.0);
            self.vis[j] = (self.vis[j] + if is_replay { 0.35 } else { 1.0 }).min(100.0);
            if !is_replay { self.last_hit[j] = self.hits; }
        }
        (pred, conf, hce)
    }
}

/// Graph-native 1-shot sparse episodic memory (zero host-side history list; all state in `w_mem`, `fam`, `conflict`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpisodicMemory {
    key_dim: usize, out_dim: usize, feat_dim: usize, use_dg_sep: bool, mode: Mode,
    w_in: Vec<f32>, w_mem: Vec<f32>, fam: Vec<f32>, conflict: Vec<f32>,
    #[serde(default)] writes: u64, #[serde(default)] use_event_driven: bool, #[serde(default)] enable_replay: bool,
    #[serde(default)] w_rec: Vec<f32>, #[serde(default)] replay_cd: Vec<u16>, #[serde(default)] replay_rng: u64,
    #[serde(default)] pub replay_pulses: u64, #[serde(default)] pub replay_accepted: u64, #[serde(default)] pub replay_rejected: u64,
    #[serde(default)] pub high_conf_errors: u64,
}

impl EpisodicMemory {
    pub fn new(key_dim: usize, out_dim: usize, seed: u64, mode: Mode, use_dg_sep: bool) -> Self {
        let feat_dim = if use_dg_sep { H_DG } else { key_dim };
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let w_in = if use_dg_sep { (0..H_DG * key_dim).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect() } else { Vec::new() };
        Self { key_dim, out_dim, feat_dim, use_dg_sep, mode, w_in, w_mem: vec![0.0; out_dim * feat_dim], fam: vec![0.0; feat_dim], conflict: vec![0.0; feat_dim], writes: 0, use_event_driven: false, enable_replay: false, w_rec: Vec::new(), replay_cd: Vec::new(), replay_rng: seed ^ 0x2e01_a5a5, replay_pulses: 0, replay_accepted: 0, replay_rejected: 0, high_conf_errors: 0 }
    }
    pub fn with_event_driven(mut self, ed: bool) -> Self { self.use_event_driven = ed; self }
    pub fn with_replay(mut self, enabled: bool) -> Self { if enabled && self.use_dg_sep { self.enable_replay = true; self.w_rec = vec![0.0; self.feat_dim * self.key_dim]; self.replay_cd = vec![0; self.feat_dim]; } self }
    fn encode(&self, key: &[u8]) -> Vec<(usize, f32)> {
        if self.use_dg_sep { sparse_topk_inner(&self.w_in, None, key, H_DG, self.key_dim, K_DG, self.mode, true, self.use_event_driven) }
        else { key.iter().enumerate().filter(|&(_, &b)| b != 0).map(|(i, _)| (i, 1.0)).collect() }
    }
    fn query_from(&self, act: &[(usize, f32)]) -> (Vec<f32>, f32) {
        let mut scores = vec![0.0f32; self.out_dim]; if act.is_empty() { return (scores, 0.0); }
        let mut cf = 0.0f32;
        for &(j, v) in act {
            for (o, dst) in scores.iter_mut().enumerate() { *dst += self.w_mem[o * self.feat_dim + j] * v; }
            cf += (self.fam[j] / (self.fam[j] + 0.25 + 2.0 * self.conflict[j]) + 0.02).ln();
        }
        let m = ((cf / act.len() as f32).exp() - 0.02).max(0.0); (scores, m * m)
    }
    pub fn query(&self, key: &[u8]) -> (Vec<f32>, f32) { if self.use_event_driven && self.writes == 0 { (vec![0.0; self.out_dim], 0.0) } else { let act = self.encode(key); self.query_from(&act) } }
    pub fn write(&mut self, key: &[u8], target: usize) -> (usize, f32, bool) {
        let act = self.encode(key); let (scores, pre_conf) = self.query_from(&act);
        let (pre_arg, hce) = (argmax(&scores), pre_conf >= 0.45 && argmax(&scores) != target);
        if act.is_empty() { return (pre_arg, pre_conf, false); }
        self.writes = self.writes.saturating_add(1);
        let norm = act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1.0);
        for (o, &sc) in scores.iter().enumerate() { let (step, row) = ((if o == target { 1.0 } else { 0.0 } - sc) / norm, o * self.feat_dim); for &(j, v) in &act { self.w_mem[row + j] = (self.w_mem[row + j] + step * v).clamp(-2.0, 2.0); } }
        for &(j, _) in &act { if hce { self.conflict[j] += 1.0; self.fam[j] *= 0.5; } else { self.conflict[j] *= 0.7; } self.fam[j] = (self.fam[j] + 1.0).min(100.0); }
        if hce { self.high_conf_errors += 1; } (pre_arg, pre_conf, hce)
    }
    pub fn query_signed(&self, key: &[u8]) -> (f32, f32) { if self.out_dim < 2 || key.len() != self.key_dim || (self.use_event_driven && self.writes == 0) { (0.0, 0.0) } else { let (sc, cf) = self.query(key); ((sc[1] - sc[0]).clamp(-1.0, 1.0), cf) } }
    pub fn write_signed(&mut self, key: &[u8], value: f32) -> (f32, f32, bool) {
        if self.out_dim < 2 || key.len() != self.key_dim { return (0.0, 0.0, false); }
        let act = self.encode(key); let ((sc, pc), val) = (self.query_from(&act), value.clamp(-1.0, 1.0));
        let pv = (sc[1] - sc[0]).clamp(-1.0, 1.0);
        let hce = pc >= 0.45 && pv.abs() >= 0.25 && pv * val < 0.0;
        let ch = hce || (pc >= 0.45 && (pv - val).abs() >= 0.55);
        if act.is_empty() { return (pv, pc, false); }
        self.writes = self.writes.saturating_add(1);
        let (norm, tgts) = (act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6), [(-val).max(0.0), val.max(0.0)]);
        for (o, &tgt) in tgts.iter().enumerate() { let (step, row) = ((tgt - sc[o]) / norm, o * self.feat_dim); for &(j, v) in &act { self.w_mem[row + j] = (self.w_mem[row + j] + step * v).clamp(-2.0, 2.0); } }
        for &(j, _) in &act {
            if ch { self.conflict[j] += 1.0; self.fam[j] *= 0.5; if self.enable_replay { self.replay_cd[j] = 1000; } }
            else { self.conflict[j] *= 0.7; if self.enable_replay { let base = j * self.key_dim; for (i, &b) in key.iter().enumerate() { self.w_rec[base + i] += 0.65 * (f32::from(b) - self.w_rec[base + i]); } } }
            self.fam[j] = (self.fam[j] + 1.0).min(100.0);
        }
        if hce { self.high_conf_errors += 1; } (pv, pc, hce)
    }
    /// Strictly graph-native spontaneous hippocampal reactivation (`j* -> w_rec -> key_hat -> DG self-consistency`).
    pub fn reactivate_one(&mut self) -> Option<(Vec<u8>, f32, f32)> {
        if !self.enable_replay || !self.use_dg_sep || self.out_dim < 2 || self.writes == 0 { return None; }
        for cd in &mut self.replay_cd { *cd = cd.saturating_sub(1); }
        let mut best: Option<(usize, f32)> = None;
        for j in 0..self.feat_dim {
            if self.fam[j] < 0.80 || self.conflict[j] >= 0.40 || self.replay_cd[j] > 0 { continue; }
            let mag = (self.w_mem[self.feat_dim + j] - self.w_mem[j]).abs(); if mag < 0.04 { continue; }
            let sc = (self.fam[j] / (1.0 + 3.0 * self.conflict[j])) * mag + 0.25 * sm_unit(&mut self.replay_rng);
            if best.is_none_or(|(_, bs)| sc > bs) { best = Some((j, sc)); }
        }
        let (j_star, _) = best?; self.replay_pulses = self.replay_pulses.saturating_add(1); self.replay_cd[j_star] = 14;
        let key_hat: Vec<u8> = (0..self.key_dim).map(|i| u8::from(self.w_rec[j_star * self.key_dim + i] >= 0.35)).collect();
        let act_hat = self.encode(&key_hat); let (sc, conf) = self.query_from(&act_hat); let val = (sc[1] - sc[0]).clamp(-1.0, 1.0);
        if act_hat.is_empty() || !act_hat.iter().any(|&(k, _)| k == j_star) || conf < 0.35 || val.abs() < 0.25 { self.replay_rejected = self.replay_rejected.saturating_add(1); return None; }
        for &(k, _) in &act_hat { self.replay_cd[k] = self.replay_cd[k].max(12); }
        self.replay_accepted = self.replay_accepted.saturating_add(1); Some((key_hat, val, conf))
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string())) }
}

const GATE_GAMMA: f32 = 0.97; const GATE_PRIOR: f32 = 1.2; const GATE_Z_LCB: f32 = 1.96;
const GATE_LCB_SPAN: f32 = 0.22; const GATE_P1: f32 = 0.68; const GATE_H_VOL: f32 = 4.5; const GATE_BRIER_ALPHA: f32 = 0.05;
fn default_gate_gamma() -> f32 { GATE_GAMMA }
fn default_gate_h_vol() -> f32 { GATE_H_VOL }

/// `L3` developmental revocable authority gate competing against an explicit alternative explanation.
/// Starts at `0.0` (silent observer), adds **zero** credit on equal predictions (`|adv| <= 0.05`),
/// separates stationary expected noise (discounted Beta posterior + 2nd-order residual variance) from
/// clustered unexpected regime shifts (Page-CUSUM LLR), and tracks online Brier calibration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuthorityGate {
    evidence: f32, win_m: f32, loss_m: f32, err_m: f32, var_m: f32, cnt_m: f32, cusum: f32, authority: f32,
    armed: bool, was_mature: bool, first_order: bool, last_ev_tick: u64, min_gap: u64,
    pub distinguishable: u64, pub wins: u64, pub losses: u64, pub passive_wins: u64, pub active_wins: u64,
    pub high_conf_errors: u64, pub retractions: u64, pub handbacks: u64, pub unknown_judgments: u64,
    #[serde(default)] pub uncomparable_obs: u64,
    #[serde(default)] pub transfer_proposals: u64,
    brier_sum: f64, brier_n: u64, brier_ema: f32,
    #[serde(default = "default_gate_gamma")] gamma: f32,
    #[serde(default = "default_gate_h_vol")] h_vol: f32,
}

impl AuthorityGate {
    pub fn new(min_gap: u64) -> Self { Self::with_mode(min_gap, false) }
    pub fn new_first_order(min_gap: u64) -> Self { Self::with_mode(min_gap, true) }
    /// Second-order gate with explicit effective sample decay `gamma` and Page-CUSUM threshold `h_vol`
    /// (for high-variance individual sensory wires; default `new()` keeps `0.97` / `4.5`).
    pub fn with_window(min_gap: u64, gamma: f32, h_vol: f32) -> Self {
        let mut g = Self::with_mode(min_gap, false);
        g.gamma = gamma.clamp(0.80, 0.998);
        g.h_vol = h_vol.clamp(1.5, 20.0);
        g
    }
    fn with_mode(min_gap: u64, first_order: bool) -> Self {
        Self { evidence: 0.0, win_m: 0.0, loss_m: 0.0, err_m: 0.0, var_m: 0.0, cnt_m: 0.0, cusum: 0.0, authority: 0.0, armed: false, was_mature: false, first_order, last_ev_tick: 0, min_gap, distinguishable: 0, wins: 0, losses: 0, passive_wins: 0, active_wins: 0, high_conf_errors: 0, retractions: 0, handbacks: 0, unknown_judgments: 0, uncomparable_obs: 0, transfer_proposals: 0, brier_sum: 0.0, brier_n: 0, brier_ema: 0.25, gamma: GATE_GAMMA, h_vol: GATE_H_VOL }
    }
    #[inline] pub fn authority(&self) -> f32 { self.authority }
    #[inline] pub fn evidence(&self) -> f32 { if self.first_order { self.evidence } else { self.win_m - self.loss_m } }
    #[inline] pub fn is_first_order(&self) -> bool { self.first_order }
    #[inline] pub fn mean_brier(&self) -> f64 { if self.brier_n == 0 { 0.25 } else { self.brier_sum / self.brier_n as f64 } }
    #[inline] pub fn brier_ema(&self) -> f32 { self.brier_ema }
    #[inline] pub fn expected_err(&self) -> f32 { (self.err_m + 0.25) / (self.cnt_m + 0.5) }
    #[inline] pub fn err_var(&self) -> f32 { (self.var_m + 0.0625) / (self.cnt_m + 0.5) }
    #[inline] pub fn volatility(&self) -> f32 { (self.cusum / self.h_vol.max(1e-6)).clamp(0.0, 1.0) }
    #[inline] pub fn epistemic_se(&self) -> f32 { let (a, b) = (self.win_m + GATE_PRIOR, self.loss_m + GATE_PRIOR); let mu = a / (a + b); (mu * (1.0 - mu) / (a + b + 1.0)).sqrt() }
    #[inline] fn compute_auth(&self) -> f32 {
        let (a, b) = (self.win_m + GATE_PRIOR, self.loss_m + GATE_PRIOR);
        let mu = a / (a + b);
        let base = (((mu - GATE_Z_LCB * (mu * (1.0 - mu) / (a + b + 1.0)).sqrt()) - 0.50) / GATE_LCB_SPAN).clamp(0.0, 1.0);
        let r = self.volatility();
        base * (1.0 - 0.40 * r * r).max(0.0)
    }
    #[inline] fn update_latch(&mut self, prev: f32) {
        if self.authority >= 0.50 { self.armed = true; }
        if self.armed && self.authority < 0.30 { self.retractions += 1; self.armed = false; self.was_mature = true; }
        else if self.was_mature && prev < 0.65 && self.authority >= 0.65 { self.handbacks += 1; self.was_mature = false; }
    }

    pub fn decay_absent(&mut self, factor: f32) {
        let prev = self.authority;
        if self.first_order {
            self.evidence = (self.evidence * factor).max(0.0);
            self.authority = ((self.evidence - 2.0) / 5.0).clamp(0.0, 1.0);
            if prev >= 0.50 && self.authority < 0.30 { self.retractions += 1; self.was_mature = true; }
            return;
        }
        for v in [&mut self.win_m, &mut self.loss_m, &mut self.cusum] { *v *= factor; }
        self.authority = self.compute_auth(); self.update_latch(prev);
    }

    /// Reset epistemic mass to tentative `0.0` when re-anchoring onto a distant candidate source,
    /// keeping empirical baseline error moments intact so the new source must confirm itself.
    pub fn reset_for_transfer(&mut self) {
        let prev = self.authority;
        self.transfer_proposals += 1;
        self.evidence = 0.0; self.win_m = 0.0; self.loss_m = 0.0; self.cusum = 0.0;
        self.authority = 0.0;
        if self.first_order { if prev >= 0.50 { self.retractions += 1; self.was_mature = true; } }
        else { self.update_latch(prev); }
    }

    /// Records an explicitly uncomparable cold-start or zero-variance observation (tracks Brier & calibration without fabricating wins/losses).
    pub fn observe_uncomparable(&mut self, conf: f32, wrong: bool, brier: Option<f64>) {
        if let Some(b) = brier { self.brier_sum += b; self.brier_n += 1; self.brier_ema = self.brier_ema * (1.0 - GATE_BRIER_ALPHA) + GATE_BRIER_ALPHA * b as f32; }
        let c = conf.clamp(0.0, 1.0);
        if c < 0.25 { self.unknown_judgments += 1; }
        if wrong && c >= 0.50 { self.high_conf_errors += 1; }
        self.uncomparable_obs = self.uncomparable_obs.saturating_add(1);
    }
    pub fn observe(&mut self, tick: u64, model_err: f32, alt_err: f32, conf: f32, wrong: bool, brier: Option<f64>) {
        if let Some(b) = brier { self.brier_sum += b; self.brier_n += 1; self.brier_ema = self.brier_ema * (1.0 - GATE_BRIER_ALPHA) + GATE_BRIER_ALPHA * b as f32; }
        let c = conf.clamp(0.0, 1.0);
        if c < 0.25 { self.unknown_judgments += 1; }
        if wrong && c >= 0.50 { self.high_conf_errors += 1; }
        let adv = alt_err - model_err;
        if adv.abs() <= 0.05 || (self.last_ev_tick > 0 && tick.saturating_sub(self.last_ev_tick) < self.min_gap) { return; }
        self.last_ev_tick = tick; self.distinguishable += 1;
        let prev = self.authority;
        if self.first_order {
            if adv > 0.05 { self.wins += 1; if prev < 0.50 { self.passive_wins += 1; } else { self.active_wins += 1; } self.evidence = (self.evidence * 0.96 + 0.35 + 0.65 * c).clamp(0.0, 12.0); }
            else { self.losses += 1; self.evidence = (self.evidence - 2.5 * (1.0 + c)).max(0.0); if wrong && c >= 0.50 { self.evidence *= 0.4; } }
            self.authority = ((self.evidence - 2.0) / 5.0).clamp(0.0, 1.0);
            if prev >= 0.50 && self.authority < 0.30 { self.retractions += 1; self.was_mature = true; }
            else if self.was_mature && prev < 0.65 && self.authority >= 0.65 { self.handbacks += 1; self.was_mature = false; }
            return;
        }
        let (m, is_loss, mu_pre) = (adv.abs().clamp(0.0, 1.0), adv < 0.0, (self.err_m + 0.5) / (self.cnt_m + 1.0));
        let p0 = mu_pre.clamp(0.04, 0.35);
        let (y, llr) = if is_loss {
            self.losses += 1;
            (1.0f32, m * (0.75 + 0.45 * c) * (GATE_P1 / p0).ln())
        } else {
            self.wins += 1; if prev < 0.50 { self.passive_wins += 1; } else { self.active_wins += 1; }
            (0.0f32, m * ((1.0 - GATE_P1) / (1.0 - p0)).ln())
        };
        let gam = self.gamma;
        self.cusum = (self.cusum + llr).max(0.0);
        self.err_m = self.err_m * gam + m * y;
        self.var_m = self.var_m * gam + m * (y - mu_pre).powi(2);
        self.cnt_m = self.cnt_m * gam + m;
        self.win_m *= gam; self.loss_m *= gam;
        if is_loss { self.loss_m += m * (0.65 + 0.35 * c); } else { self.win_m += m * (0.35 + 0.65 * c); }
        if self.win_m > self.loss_m && self.cusum >= self.h_vol {
            self.win_m = 0.0; self.loss_m = 0.0; self.err_m *= 0.5; self.var_m *= 0.5; self.cnt_m *= 0.5; self.cusum = 0.0;
        } else if self.win_m <= self.loss_m { self.cusum = 0.0; }
        self.authority = self.compute_auth(); self.update_latch(prev);
    }
}

fn default_mem_gate() -> AuthorityGate { AuthorityGate::new(1) }

/// Functional self-monitoring bundle owning independent developmental authority gates
/// (`body`, `valence`, `ext`, `memory`) plus an explicit evidence-source and real-cost ledger.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfMonitor {
    pub body: AuthorityGate, pub valence: AuthorityGate, pub ext: AuthorityGate, #[serde(default = "default_mem_gate")] pub memory: AuthorityGate, pub verify_ticks: u64,
    #[serde(default)] pub verify_episodes: u64, #[serde(default)] pub verify_handbacks: u64, #[serde(default)] pub verify_aborts: u64,
    #[serde(default)] pub verify_distinguishable: u64, #[serde(default)] pub verify_equal_ties: u64,
    #[serde(default)] pub verify_self_sampled_wins: u64, #[serde(default)] pub verify_effort: f64, #[serde(default)] pub verify_utility: f64,
}
impl SelfMonitor {
    pub fn with_first_order(first_order: bool) -> Self {
        let mk = |gap| if first_order { AuthorityGate::new_first_order(gap) } else { AuthorityGate::new(gap) };
        Self { body: mk(2), valence: mk(1), ext: mk(4), memory: mk(1), verify_ticks: 0, verify_episodes: 0, verify_handbacks: 0, verify_aborts: 0, verify_distinguishable: 0, verify_equal_ties: 0, verify_self_sampled_wins: 0, verify_effort: 0.0, verify_utility: 0.0 }
    }
    #[inline] pub fn verify_info_ratio(&self) -> f64 {
        let tot = self.verify_distinguishable + self.verify_equal_ties;
        if tot == 0 { 0.0 } else { self.verify_distinguishable as f64 / tot as f64 }
    }
}
impl Default for SelfMonitor { fn default() -> Self { Self::with_first_order(false) } }

/// Strictly read-only multi-step trajectory rollout over an anonymous static binary retina
/// using an online-trained `&SparseGraph` (handles both diagonal & arbitrary subpixel slopes, 0 bounce equations).
pub fn rollout_external_target(
    graph: &SparseGraph, static_frame: &[u8], width: usize, height: usize,
    start_x: f32, start_y: f32, vx_in: f32, vy_in: f32,
    stop_x: Option<f32>, stop_y: Option<f32>, max_steps: usize,
) -> (f32, f32, usize) {
    if max_steps == 0 || (vx_in.abs() < 1e-4 && vy_in.abs() < 1e-4) { return (start_x, start_y, 0); }
    let mut sim = graph.clone();
    let scale = vx_in.abs().max(vy_in.abs()).max(1e-4);
    let (mut fx, mut fy, mut vx, mut vy) = (start_x, start_y, vx_in / scale, vy_in / scale);
    let (mut sx, mut sy) = (if vx >= 0.0 { 1 } else { -1 }, if vy >= 0.0 { 1 } else { -1 });
    const OFFS: [(i32, i32); 8] = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)];
    for step in 1..=max_steps {
        let (rx, ry) = (fx.round() as i32, fy.round() as i32);
        let mut obs = [u8::from(sx < 0), u8::from(sx > 0), u8::from(sy < 0), u8::from(sy > 0), 0,0,0,0,0,0,0,0];
        for (i, &(ox, oy)) in OFFS.iter().enumerate() {
            let (nx, ny) = (rx + ox, ry + oy);
            obs[4 + i] = if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 { 1 } else { static_frame[ny as usize * width + nx as usize] };
        }
        if sim.reconnect(&obs).is_err() { break; }
        let Ok(q) = sim.query_passive() else { break; };
        let (nsx, nsy) = (if q.step1_probs[1] >= q.step1_probs[0] { 1 } else { -1 }, if q.step1_probs[3] >= q.step1_probs[2] { 1 } else { -1 });
        if nsx != sx { vx = -vx; sx = nsx; }
        if nsy != sy { vy = -vy; sy = nsy; }
        let (nfx, nfy) = (fx + vx, fy + vy);
        let (nrx, nry) = (nfx.round() as i32, nfy.round() as i32);
        if nrx >= 0 && nry >= 0 && nrx < width as i32 && nry < height as i32 && static_frame[nry as usize * width + nrx as usize] == 0 {
            fx = nfx; fy = nfy;
        }
        if let Some(tx) = stop_x && (fx - tx).abs() <= 0.6 && (tx - start_x) * vx >= 0.0 { return (fx, fy, step); }
        if let Some(ty) = stop_y && (fy - ty).abs() <= 0.6 && (ty - start_y) * vy >= 0.0 { return (fx, fy, step); }
    }
    (fx, fy, max_steps)
}

/// Convenience integer-grid wrapper for diagonal bounce interception.
pub fn rollout_external_landing(
    graph: &SparseGraph, static_frame: &[u8], width: usize, height: usize,
    start_x: i32, start_y: i32, init_dx: i32, init_dy: i32, land_y: i32, max_steps: usize,
) -> (i32, usize) {
    let (fx, _, st) = rollout_external_target(graph, static_frame, width, height, start_x as f32, start_y as f32, init_dx as f32, init_dy as f32, None, Some(land_y as f32), max_steps);
    (fx.round() as i32, st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test] fn motion_comp_recovers_global_shift_and_ignores_small_body() {
        let (mut f0, mut f1) = (vec![0u8; 160], vec![0u8; 160]);
        for (x, y) in [(3,2),(4,2),(5,2),(6,2),(10,3),(10,4),(10,5),(10,6),(4,6),(5,6)] { f0[y*16+x]=1; f1[(y+1)*16+(x-1)]=1; }
        let mut mc = MotionCompLayer::new(16, 10).unwrap();
        mc.reconnect(SensoryInput::new(16, 10, &f0)).unwrap();
        let o = mc.observe(SensoryInput::new(16, 10, &f1), true).unwrap();
        assert_eq!((o.shift, o.residual_changes), ((-1, 1), 0));
        // Small 3-px single paddle move must NOT trigger a false camera shift.
        let (mut p0, mut p1) = (vec![0u8; 160], vec![0u8; 160]);
        for y in 2..=4 { p0[y*16+2]=1; p1[(y+1)*16+2]=1; }
        mc.reconnect(SensoryInput::new(16, 10, &p0)).unwrap();
        assert_eq!(mc.observe(SensoryInput::new(16, 10, &p1), true).unwrap().shift, (0, 0));
    }

    #[test] fn authority_gate_equal_prediction_zero_gain_and_retraction() {
        let mut g = AuthorityGate::new(4);
        for t in 1..=200 { g.observe(t, 0.0, 0.0, 0.9, false, Some(0.0)); }
        assert_eq!((g.authority(), g.distinguishable), (0.0, 0));
        // Burst within < min_gap counts only once.
        for t in 201..=204 { g.observe(t, 0.0, 1.0, 0.9, false, Some(0.0)); }
        assert_eq!(g.distinguishable, 1);
        for i in 0..12 { g.observe(220 + i * 5, 0.0, 1.0, 0.9, false, Some(0.0)); }
        assert!(g.authority() >= 0.95 && g.passive_wins >= 4);
        // Contradictions retract sharply and then spaced wins hand back.
        g.observe(400, 1.0, 0.0, 0.9, true, Some(1.0));
        g.observe(405, 1.0, 0.0, 0.9, true, Some(1.0));
        assert!(g.authority() < 0.30 && g.retractions == 1 && g.high_conf_errors >= 1);
        for i in 0..12 { g.observe(420 + i * 5, 0.0, 1.0, 0.9, false, Some(0.0)); }
        assert!(g.authority() >= 0.90 && g.handbacks == 1);
    }

    #[test] fn second_order_gate_tolerates_isolated_slip_and_retracts_on_shift() {
        let (mut g2, mut g1) = (AuthorityGate::new(4), AuthorityGate::new_first_order(4));
        for i in 0..60u64 {
            let t = 1 + i * 5;
            g2.observe(t, 0.0, 1.0, 0.85, false, Some(0.005));
            g1.observe(t, 0.0, 1.0, 0.85, false, Some(0.005));
        }
        assert!(g2.expected_err() < 0.05 && g2.err_var() < 0.03 && g2.brier_ema() < 0.05 && g2.epistemic_se() < 0.06);
        // Single isolated slip: 2nd-order stays confident (>0.70, 0 retractions), 1st-order collapses (<0.30).
        g2.observe(400, 1.0, 0.0, 0.85, true, Some(0.85));
        g1.observe(400, 1.0, 0.0, 0.85, true, Some(0.85));
        assert!(g2.authority() >= 0.70 && g2.retractions == 0 && g2.volatility() > 0.40);
        assert!(g1.authority() < 0.30 && g1.retractions == 1 && g1.is_first_order());
        // Consecutive second loss: unexpected regime shift triggers immediate retraction.
        g2.observe(405, 1.0, 0.0, 0.85, true, Some(0.85));
        assert!(g2.authority() < 0.30 && g2.retractions == 1);
        // Sustained absence retracts via epistemic forgetting without erasing learned expected_err.
        let mut ga = AuthorityGate::new(4);
        for i in 0..40u64 { ga.observe(1 + i * 5, 0.0, 1.0, 0.85, false, Some(0.005)); }
        for _ in 0..160 { ga.decay_absent(0.92f32.powf(1.0 / 6.0)); }
        assert!(ga.authority() < 0.30 && ga.retractions == 1 && ga.expected_err() < 0.05);
        // Equal-error high-confidence wrongs and uncomparable cold-start samples are audited honestly.
        let mut gh = AuthorityGate::new(2);
        gh.observe(10, 1.0, 1.0, 0.85, true, Some(1.0));
        assert_eq!((gh.wins, gh.losses, gh.high_conf_errors), (0, 0, 1));
        gh.observe_uncomparable(0.10, false, Some(0.0));
        assert_eq!((gh.wins, gh.losses, gh.uncomparable_obs), (0, 0, 1));
    }

    #[test] fn appearance_and_episodic_memory_work_both_modes() {
        let (mut hb, mut vb) = ([0u8; 16], [0u8; 16]); hb[0]=1; hb[1]=1; vb[0]=1; vb[4]=1;
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut vn = AppearanceValenceNet::new(4040, mode);
            for _ in 0..4 { vn.update(&hb, 1.0); vn.update(&vb, -1.0); }
            assert!(vn.predict(&hb).0 > 0.6 && vn.predict(&vb).0 < -0.6 && vn.update(&hb, -1.0).2);
            let mut em = EpisodicMemory::new(7, 4, 4040, mode, true);
            for c in 0..4 { let (mut ka, mut kb) = ([0u8; 7], [0u8; 7]); ka[0]=1; ka[3+c]=1; kb[1]=1; kb[3+c]=1; em.write(&ka, c); em.write(&kb, (c+1)%4); }
            let mut kn = [0u8; 7]; kn[2]=1; kn[3]=1;
            assert!(em.query(&kn).1 < 0.25);
            let mut k0 = [0u8; 7]; k0[0]=1; k0[3]=1;
            assert!(em.write(&k0, 2).2 && argmax(&em.query(&k0).0) == 2);
            let mut es = EpisodicMemory::new(7, 2, 4041, mode, true); es.write_signed(&k0, 0.35);
            let (v0, c0) = es.query_signed(&k0); assert!((v0 - 0.35).abs() < 0.05 && c0 > 0.55);
            assert!(es.write_signed(&k0, -0.90).2 && es.query_signed(&k0).0 < -0.75 && es.query_signed(&k0).1 < 0.5 * c0 && es.high_conf_errors == 1);
            // E/I-balanced DG preserves subset V (+0.30) after superset L3 (-0.85) write and stays silent on all-zero key.
            let (mut el, mut kl) = (EpisodicMemory::new(16, 2, 4042, mode, true), vb); kl[1] = 1;
            el.write_signed(&vb, 0.30); el.write_signed(&kl, -0.85);
            assert!(el.query_signed(&vb).0 >= 0.20 && el.query_signed(&[0; 16]) == (0.0, 0.0));
        }
    }
    #[test] fn episodic_replay_blank_retracted_and_self_consistency_both_modes() {
        let (mut k1, mut k2) = ([0u8; 16], [0u8; 16]); k1[0]=1; k1[1]=1; k1[2]=1; k1[4]=1; k2[0]=1; k2[4]=1; k2[8]=1; k2[9]=1;
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut em = EpisodicMemory::new(16, 2, 7440, mode, true).with_event_driven(true).with_replay(true);
            assert!(em.reactivate_one().is_none() && em.replay_accepted == 0);
            em.write_signed(&k1, 1.0); em.write_signed(&k2, -1.0);
            let (mut saw1, mut saw2) = (false, false);
            for _ in 0..32 { if let Some((kh, v, _)) = em.reactivate_one() { if kh == k1 && v > 0.5 { saw1 = true; } if kh == k2 && v < -0.5 { saw2 = true; } } }
            assert!(saw1 && saw2 && em.replay_accepted >= 2);
            // Contradicted/retracted memory suppressed from replay.
            let mut er = EpisodicMemory::new(16, 2, 7441, mode, true).with_replay(true);
            er.write_signed(&k1, 1.0); er.write_signed(&k1, -1.0);
            for _ in 0..20 { assert!(er.reactivate_one().is_none()); }
            assert_eq!(er.replay_accepted, 0);
        }
    }
    #[test] fn plastic_cortex_parity_homeo_third_and_zero_drift_both_modes() {
        let (mut p1, mut p2) = ([0u8; PATCH_DIM], [0u8; PATCH_DIM]);
        for k in [0, 1, 2, 4] { p1[k] = 1; }
        for k in [0, 1, 2, 5] { p2[k] = 1; }
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut a = AppearanceValenceNet::new(9500, mode).with_plastic_cortex(true, false, false);
            let mut b = AppearanceValenceNet::new(9500, mode).with_event_driven(true).with_plastic_cortex(true, false, false);
            let (w0, t0) = (a.w_in().to_vec(), a.theta().to_vec());
            let _ = (a.predict(&p1), a.encode_indices(&p1));
            assert_eq!((a.w_in(), a.theta(), a.rf_updates()), (w0.as_slice(), t0.as_slice(), 0));
            a.update(&p1, 0.0); b.update(&p1, 0.0);
            assert_eq!((a.w_in(), a.theta(), a.rf_updates()), (w0.as_slice(), t0.as_slice(), 0));
            for _ in 0..8 {
                a.update(&p1, 1.0); b.update(&p1, 1.0);
                a.update(&p2, -1.0); b.update(&p2, -1.0);
            }
            assert_eq!(a.w_in(), b.w_in());
            assert_eq!(a.theta(), b.theta());
            assert_eq!(a.encode_indices(&p1), b.encode_indices(&p1));
            assert_eq!(a.predict(&p1), b.predict(&p1));
            assert!(a.predict(&p1).0 > 0.5 && a.predict(&p2).0 < -0.5 && a.rf_updates() == 16);
            // Reversal must not be locked in by maturity.
            for _ in 0..4 { a.update(&p1, -1.0); }
            assert!(a.predict(&p1).0 < -0.2);
        }
    }
}
