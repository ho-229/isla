//! Domain-agnostic sparse memory primitives:
//! - [`PlasticValenceNet`]: backprop-free local competitive Hebbian + firing-rate homeostasis +
//!   3rd-factor opposite-valence repulsion cortical valence network over binary patterns;
//! - [`EpisodicMemory`]: graph-native 1-shot DG/CA3 sparse pattern separation + `w_rec`
//!   spontaneous hippocampal neural replay (zero host history list);
//! - [`ContextMemoryZone`]: event-gated slow persistent working-memory maintenance zone.

use crate::authority::AuthorityGate;
use crate::ops::{argmax, sigmoid, sm_unit, sparse_topk_inner, sparse_topk_theta};
use crate::{CoreError, Mode};
use serde::{Deserialize, Serialize};

pub const PATCH_DIM: usize = 16;
fn default_patch_dim() -> usize {
    PATCH_DIM
}
const VAL_HIDDEN: usize = 64;
const VAL_K: usize = 8;
const ETA_VAL: f32 = 0.65;
const H_DG: usize = 512;
const K_DG: usize = 8;

/// Online sparse `top-k` binary-pattern-to-utility predictor over arbitrary input dimension `in_dim`.
/// Opt-in `plastic` mode enables backprop-free local competitive Hebbian receptive-field alignment,
/// firing-rate homeostasis (`theta`), and third-factor opposite-valence repulsion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlasticValenceNet {
    #[serde(default = "default_patch_dim")]
    in_dim: usize,
    mode: Mode,
    w_in: Vec<f32>,
    w_out: Vec<f32>,
    vis: Vec<f32>,
    last_hit: Vec<u64>,
    hits: u64,
    #[serde(default)]
    use_event_driven: bool,
    #[serde(default)]
    replay_hits: u64,
    #[serde(default)]
    plastic: bool,
    #[serde(default)]
    no_homeo: bool,
    #[serde(default)]
    no_third: bool,
    #[serde(default)]
    rate: Vec<f32>,
    #[serde(default)]
    theta: Vec<f32>,
    #[serde(default)]
    rf_updates: u64,
}

impl PlasticValenceNet {
    pub fn new(seed: u64, mode: Mode) -> Self {
        Self::new_dim(PATCH_DIM, seed, mode)
    }
    pub fn new_dim(in_dim: usize, seed: u64, mode: Mode) -> Self {
        let d = in_dim.max(1);
        let mut s = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        Self {
            in_dim: d,
            mode,
            w_in: (0..VAL_HIDDEN * d)
                .map(|_| 2.0 * sm_unit(&mut s) - 1.0)
                .collect(),
            w_out: vec![0.0; VAL_HIDDEN],
            vis: vec![0.0; VAL_HIDDEN],
            last_hit: vec![0; VAL_HIDDEN],
            hits: 0,
            use_event_driven: false,
            replay_hits: 0,
            plastic: false,
            no_homeo: false,
            no_third: false,
            rate: Vec::new(),
            theta: Vec::new(),
            rf_updates: 0,
        }
    }
    #[inline]
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }
    pub fn with_event_driven(mut self, ed: bool) -> Self {
        self.use_event_driven = ed;
        self
    }
    pub fn with_plastic_cortex(mut self, enabled: bool, no_homeo: bool, no_third: bool) -> Self {
        self.plastic = enabled;
        self.no_homeo = no_homeo;
        self.no_third = no_third;
        if enabled {
            self.rate = vec![VAL_K as f32 / VAL_HIDDEN as f32; VAL_HIDDEN];
            self.theta = vec![0.0; VAL_HIDDEN];
            let d = self.in_dim;
            for j in 0..VAL_HIDDEN {
                let row = &mut self.w_in[j * d..(j + 1) * d];
                let nrm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
                if nrm > 1e-6 {
                    for v in row {
                        *v /= nrm;
                    }
                }
            }
        }
        self
    }
    fn encode(&self, patch: &[u8]) -> Vec<(usize, f32)> {
        if patch.len() != self.in_dim {
            return Vec::new();
        }
        if self.plastic && !self.no_homeo && self.theta.len() == VAL_HIDDEN {
            sparse_topk_theta(
                &self.w_in,
                &self.theta,
                patch,
                VAL_HIDDEN,
                self.in_dim,
                VAL_K,
                self.mode,
                self.use_event_driven,
            )
        } else {
            sparse_topk_inner(
                &self.w_in,
                None,
                patch,
                VAL_HIDDEN,
                self.in_dim,
                VAL_K,
                self.mode,
                false,
                self.use_event_driven,
            )
        }
    }
    /// Strictly read-only active cortical unit indices for representation diagnostics.
    pub fn encode_indices(&self, patch: &[u8]) -> Vec<usize> {
        self.encode(patch).into_iter().map(|(j, _)| j).collect()
    }
    #[inline]
    pub fn w_in(&self) -> &[f32] {
        &self.w_in
    }
    #[inline]
    pub fn theta(&self) -> &[f32] {
        &self.theta
    }
    #[inline]
    pub fn rf_updates(&self) -> u64 {
        self.rf_updates
    }
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.in_dim == 0
            || self.w_in.len() != VAL_HIDDEN * self.in_dim
            || self.w_out.len() != VAL_HIDDEN
            || self.vis.len() != VAL_HIDDEN
            || self.last_hit.len() != VAL_HIDDEN
        {
            return Err(CoreError::Serialization(
                "PlasticValenceNet dimension mismatch".into(),
            ));
        }
        if !self.theta.is_empty() && self.theta.len() != VAL_HIDDEN {
            return Err(CoreError::Serialization(
                "PlasticValenceNet theta mismatch".into(),
            ));
        }
        if !self.rate.is_empty() && self.rate.len() != VAL_HIDDEN {
            return Err(CoreError::Serialization(
                "PlasticValenceNet rate mismatch".into(),
            ));
        }
        Ok(())
    }
    /// Read-only `(expected_utility in [-1, 1], confidence in [0, 1], staleness)`.
    pub fn predict(&self, patch: &[u8]) -> (f32, f32, f32) {
        if self.use_event_driven && self.hits == 0 && self.replay_hits == 0 {
            return (0.0, 0.0, 0.0);
        }
        let act = self.encode(patch);
        if act.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let (mut sum, mut conf, mut stale, n) = (0.0f32, 0.0f32, 0.0f32, act.len() as f32);
        for &(j, v) in &act {
            sum += self.w_out[j] * v;
            conf += self.vis[j] / (self.vis[j] + 1.5);
            stale += self.hits.saturating_sub(self.last_hit[j]).min(24) as f32;
        }
        (sum.clamp(-1.0, 1.0), conf / n, stale / n)
    }
    pub fn update(&mut self, patch: &[u8], utility: f32) -> (f32, f32, bool) {
        self.update_with_lr(patch, utility, ETA_VAL, false)
    }
    pub fn update_replay(&mut self, patch: &[u8], utility: f32, lr: f32) {
        let _ = self.update_with_lr(patch, utility, lr, true);
    }
    fn update_with_lr(
        &mut self,
        patch: &[u8],
        utility: f32,
        lr: f32,
        is_replay: bool,
    ) -> (f32, f32, bool) {
        let act = self.encode(patch);
        if act.is_empty() {
            return (0.0, 0.0, false);
        }
        let (mut sum, mut conf, n) = (0.0f32, 0.0f32, act.len() as f32);
        for &(j, v) in &act {
            sum += self.w_out[j] * v;
            conf += self.vis[j] / (self.vis[j] + 1.5);
        }
        let (pred, conf, target) = (sum.clamp(-1.0, 1.0), conf / n, utility.clamp(-1.0, 1.0));
        let hce = !is_replay && pred.abs() >= 0.5 && pred * target < 0.0;
        if is_replay {
            self.replay_hits = self.replay_hits.saturating_add(1);
        } else {
            self.hits = self.hits.saturating_add(1);
        }
        let step = (lr / act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1.0)) * (target - pred);
        if self.plastic && target.abs() >= 1e-6 {
            self.rf_updates = self.rf_updates.saturating_add(1);
            if !self.no_homeo && self.theta.len() == VAL_HIDDEN && self.rate.len() == VAL_HIDDEN {
                let (alpha, target_rate) = (
                    if is_replay { 0.024 } else { 0.040 },
                    VAL_K as f32 / VAL_HIDDEN as f32,
                );
                let mut fired = [false; VAL_HIDDEN];
                for &(j, _) in &act {
                    fired[j] = true;
                }
                for j in 0..VAL_HIDDEN {
                    let f = if fired[j] { 1.0 } else { 0.0 };
                    self.rate[j] = (1.0 - alpha) * self.rate[j] + alpha * f;
                    self.theta[j] = (2.0 * (self.rate[j] - target_rate)).clamp(0.0, 0.45);
                }
            }
            let base_eta = if is_replay { 0.14 } else { 0.24 };
            let d = self.in_dim;
            for &(j, _) in &act {
                let opp =
                    !self.no_third && !hce && self.vis[j] >= 0.5 && self.w_out[j] * target < -0.02;
                let row = &mut self.w_in[j * d..(j + 1) * d];
                if opp {
                    let rep = if is_replay { 0.10 } else { 0.22 };
                    for (w, &b) in row.iter_mut().zip(patch) {
                        if b != 0 {
                            *w -= rep;
                        }
                    }
                } else if !hce {
                    let eta = base_eta / (1.0 + 0.18 * self.vis[j]);
                    for (w, &b) in row.iter_mut().zip(patch) {
                        let tgt_w = if b != 0 { 1.0 } else { -0.35 };
                        *w += eta * (tgt_w - *w);
                    }
                }
                let nrm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
                if nrm > 1e-6 {
                    for w in row {
                        *w /= nrm;
                    }
                }
            }
        }
        for &(j, v) in &act {
            if hce {
                self.vis[j] *= 0.25;
            }
            self.w_out[j] = (self.w_out[j] + step * v).clamp(-1.0, 1.0);
            self.vis[j] = (self.vis[j] + if is_replay { 0.35 } else { 1.0 }).min(100.0);
            if !is_replay {
                self.last_hit[j] = self.hits;
            }
        }
        (pred, conf, hce)
    }
}

/// Graph-native 1-shot sparse episodic memory (zero host-side history list; all state in `w_mem`, `fam`, `conflict`, `w_rec`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpisodicMemory {
    key_dim: usize,
    out_dim: usize,
    feat_dim: usize,
    use_dg_sep: bool,
    mode: Mode,
    w_in: Vec<f32>,
    w_mem: Vec<f32>,
    fam: Vec<f32>,
    conflict: Vec<f32>,
    #[serde(default)]
    writes: u64,
    #[serde(default)]
    last_write: Vec<u64>,
    #[serde(default)]
    use_event_driven: bool,
    #[serde(default)]
    enable_replay: bool,
    #[serde(default)]
    w_rec: Vec<f32>,
    #[serde(default)]
    replay_cd: Vec<u16>,
    #[serde(default)]
    replay_rng: u64,
    #[serde(default)]
    pub replay_pulses: u64,
    #[serde(default)]
    pub replay_accepted: u64,
    #[serde(default)]
    pub replay_rejected: u64,
    #[serde(default)]
    pub high_conf_errors: u64,
}

impl EpisodicMemory {
    pub fn new(key_dim: usize, out_dim: usize, seed: u64, mode: Mode, use_dg_sep: bool) -> Self {
        let feat_dim = if use_dg_sep { H_DG } else { key_dim };
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let w_in = if use_dg_sep {
            (0..H_DG * key_dim)
                .map(|_| 2.0 * sm_unit(&mut s) - 1.0)
                .collect()
        } else {
            Vec::new()
        };
        Self {
            key_dim,
            out_dim,
            feat_dim,
            use_dg_sep,
            mode,
            w_in,
            w_mem: vec![0.0; out_dim * feat_dim],
            fam: vec![0.0; feat_dim],
            conflict: vec![0.0; feat_dim],
            writes: 0,
            last_write: vec![0; feat_dim],
            use_event_driven: false,
            enable_replay: false,
            w_rec: Vec::new(),
            replay_cd: Vec::new(),
            replay_rng: seed ^ 0x2e01_a5a5,
            replay_pulses: 0,
            replay_accepted: 0,
            replay_rejected: 0,
            high_conf_errors: 0,
        }
    }
    pub fn with_event_driven(mut self, ed: bool) -> Self {
        self.use_event_driven = ed;
        self
    }
    pub fn with_replay(mut self, enabled: bool) -> Self {
        if enabled && self.use_dg_sep {
            self.enable_replay = true;
            self.w_rec = vec![0.0; self.feat_dim * self.key_dim];
            self.replay_cd = vec![0; self.feat_dim];
        }
        self
    }
    fn encode(&self, key: &[u8]) -> Vec<(usize, f32)> {
        if self.use_dg_sep {
            sparse_topk_inner(
                &self.w_in,
                None,
                key,
                H_DG,
                self.key_dim,
                K_DG,
                self.mode,
                true,
                self.use_event_driven,
            )
        } else {
            key.iter()
                .enumerate()
                .filter(|&(_, &b)| b != 0)
                .map(|(i, _)| (i, 1.0))
                .collect()
        }
    }
    fn query_from(&self, act: &[(usize, f32)]) -> (Vec<f32>, f32) {
        let mut scores = vec![0.0f32; self.out_dim];
        if act.is_empty() {
            return (scores, 0.0);
        }
        let mut cf = 0.0f32;
        for &(j, v) in act {
            for (o, dst) in scores.iter_mut().enumerate() {
                *dst += self.w_mem[o * self.feat_dim + j] * v;
            }
            cf += (self.fam[j] / (self.fam[j] + 0.25 + 2.0 * self.conflict[j]) + 0.02).ln();
        }
        let m = ((cf / act.len() as f32).exp() - 0.02).max(0.0);
        (scores, m * m)
    }
    pub fn query(&self, key: &[u8]) -> (Vec<f32>, f32) {
        if self.use_event_driven && self.writes == 0 {
            (vec![0.0; self.out_dim], 0.0)
        } else {
            let act = self.encode(key);
            self.query_from(&act)
        }
    }
    pub fn write(&mut self, key: &[u8], target: usize) -> (usize, f32, bool) {
        let act = self.encode(key);
        let (scores, pre_conf) = self.query_from(&act);
        let (pre_arg, hce) = (
            argmax(&scores),
            pre_conf >= 0.45 && argmax(&scores) != target,
        );
        if act.is_empty() {
            return (pre_arg, pre_conf, false);
        }
        self.writes = self.writes.saturating_add(1);
        let norm = act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1.0);
        for (o, &sc) in scores.iter().enumerate() {
            let (step, row) = (
                (if o == target { 1.0 } else { 0.0 } - sc) / norm,
                o * self.feat_dim,
            );
            for &(j, v) in &act {
                self.w_mem[row + j] = (self.w_mem[row + j] + step * v).clamp(-2.0, 2.0);
            }
        }
        if self.last_write.len() != self.feat_dim {
            self.last_write = vec![0; self.feat_dim];
        }
        for &(j, _) in &act {
            if hce {
                self.conflict[j] += 1.0;
                self.fam[j] *= 0.5;
            } else {
                self.conflict[j] *= 0.7;
            }
            self.fam[j] = (self.fam[j] + 1.0).min(100.0);
            self.last_write[j] = self.writes;
        }
        if hce {
            self.high_conf_errors += 1;
        }
        (pre_arg, pre_conf, hce)
    }
    pub fn query_signed(&self, key: &[u8]) -> (f32, f32) {
        if self.out_dim < 2
            || key.len() != self.key_dim
            || (self.use_event_driven && self.writes == 0)
        {
            (0.0, 0.0)
        } else {
            let (sc, cf) = self.query(key);
            ((sc[1] - sc[0]).clamp(-1.0, 1.0), cf)
        }
    }
    /// Strictly read-only staleness (writes elapsed since active DG units for `key` were last written).
    pub fn query_staleness(&self, key: &[u8]) -> f32 {
        if key.len() != self.key_dim || self.writes == 0 || self.last_write.len() != self.feat_dim {
            return 0.0;
        }
        let act = self.encode(key);
        if act.is_empty() {
            return 0.0;
        }
        let sum: f32 = act
            .iter()
            .map(|&(j, _)| self.writes.saturating_sub(self.last_write[j]).min(32) as f32)
            .sum();
        sum / act.len() as f32
    }
    pub fn write_signed(&mut self, key: &[u8], value: f32) -> (f32, f32, bool) {
        if self.out_dim < 2 || key.len() != self.key_dim {
            return (0.0, 0.0, false);
        }
        let act = self.encode(key);
        let ((sc, pc), val) = (self.query_from(&act), value.clamp(-1.0, 1.0));
        let pv = (sc[1] - sc[0]).clamp(-1.0, 1.0);
        let hce = pc >= 0.45 && pv.abs() >= 0.25 && pv * val < 0.0;
        let ch = hce || (pc >= 0.45 && (pv - val).abs() >= 0.55);
        if act.is_empty() {
            return (pv, pc, false);
        }
        self.writes = self.writes.saturating_add(1);
        let (norm, tgts) = (
            act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6),
            [(-val).max(0.0), val.max(0.0)],
        );
        for (o, &tgt) in tgts.iter().enumerate() {
            let (step, row) = ((tgt - sc[o]) / norm, o * self.feat_dim);
            for &(j, v) in &act {
                self.w_mem[row + j] = (self.w_mem[row + j] + step * v).clamp(-2.0, 2.0);
            }
        }
        if self.last_write.len() != self.feat_dim {
            self.last_write = vec![0; self.feat_dim];
        }
        for &(j, _) in &act {
            if ch {
                self.conflict[j] += 1.0;
                self.fam[j] *= 0.5;
                if self.enable_replay {
                    self.replay_cd[j] = 1000;
                }
            } else {
                self.conflict[j] *= 0.7;
                if self.enable_replay {
                    let base = j * self.key_dim;
                    for (i, &b) in key.iter().enumerate() {
                        self.w_rec[base + i] += 0.65 * (f32::from(b) - self.w_rec[base + i]);
                    }
                }
            }
            self.fam[j] = (self.fam[j] + 1.0).min(100.0);
            self.last_write[j] = self.writes;
        }
        if hce {
            self.high_conf_errors += 1;
        }
        (pv, pc, hce)
    }
    /// Strictly graph-native spontaneous hippocampal reactivation (`j* -> w_rec -> key_hat -> DG self-consistency`).
    pub fn reactivate_one(&mut self) -> Option<(Vec<u8>, f32, f32)> {
        if !self.enable_replay || !self.use_dg_sep || self.out_dim < 2 || self.writes == 0 {
            return None;
        }
        for cd in &mut self.replay_cd {
            *cd = cd.saturating_sub(1);
        }
        let mut best: Option<(usize, f32)> = None;
        for j in 0..self.feat_dim {
            if self.fam[j] < 0.80 || self.conflict[j] >= 0.40 || self.replay_cd[j] > 0 {
                continue;
            }
            let mag = (self.w_mem[self.feat_dim + j] - self.w_mem[j]).abs();
            if mag < 0.04 {
                continue;
            }
            let sc = (self.fam[j] / (1.0 + 3.0 * self.conflict[j])) * mag
                + 0.25 * sm_unit(&mut self.replay_rng);
            if best.is_none_or(|(_, bs)| sc > bs) {
                best = Some((j, sc));
            }
        }
        let (j_star, _) = best?;
        self.replay_pulses = self.replay_pulses.saturating_add(1);
        self.replay_cd[j_star] = 14;
        let key_hat: Vec<u8> = (0..self.key_dim)
            .map(|i| u8::from(self.w_rec[j_star * self.key_dim + i] >= 0.35))
            .collect();
        let act_hat = self.encode(&key_hat);
        let (sc, conf) = self.query_from(&act_hat);
        let val = (sc[1] - sc[0]).clamp(-1.0, 1.0);
        if act_hat.is_empty()
            || !act_hat.iter().any(|&(k, _)| k == j_star)
            || conf < 0.35
            || val.abs() < 0.25
        {
            self.replay_rejected = self.replay_rejected.saturating_add(1);
            return None;
        }
        for &(k, _) in &act_hat {
            self.replay_cd[k] = self.replay_cd[k].max(12);
        }
        self.replay_accepted = self.replay_accepted.saturating_add(1);
        Some((key_hat, val, conf))
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string()))
    }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))
    }
}

/// Minimal interpretable C1 slow working-memory maintenance zone (engineering persistent-activity
/// buffer with feed-forward lateral-inhibition reset on non-empty cue and exponential decay;
/// clears on `missing()` / `reconnect()` — not claimed as biological PFC equivalence).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextMemoryZone {
    dim: usize,
    gamma: f32,
    thresh: f32,
    mode: Mode,
    #[serde(default)]
    event_gated: bool,
    mem: Vec<f32>,
    age: u32,
    updates: u64,
}
impl ContextMemoryZone {
    pub fn new(dim: usize, gamma: f32, thresh: f32, mode: Mode) -> Self {
        Self {
            dim,
            gamma,
            thresh,
            mode,
            event_gated: false,
            mem: vec![0.0; dim],
            age: 0,
            updates: 0,
        }
    }
    /// Enable event-gated bistable maintenance (hold active bits across blank ticks until next cue or `clear`).
    pub fn with_event_gate(mut self, enabled: bool) -> Self {
        self.event_gated = enabled;
        self
    }
    pub fn clear(&mut self) {
        self.mem.fill(0.0);
        self.age = 0;
    }
    pub fn step(&mut self, ctx_in: &[u8]) {
        if ctx_in.len() != self.dim {
            return;
        }
        if ctx_in.iter().any(|&b| b != 0) {
            for (m, &b) in self.mem.iter_mut().zip(ctx_in) {
                *m = if b != 0 { 1.0 } else { 0.0 };
            }
            self.age = 0;
            self.updates = self.updates.saturating_add(1);
        } else {
            if !self.event_gated {
                for m in &mut self.mem {
                    *m *= self.gamma;
                    if *m < 1e-4 {
                        *m = 0.0;
                    }
                }
            }
            if self.is_active() {
                self.age = self.age.saturating_add(1);
            }
        }
    }
    #[inline]
    pub fn is_active(&self) -> bool {
        self.mem.iter().any(|&m| m >= self.thresh)
    }
    #[inline]
    pub fn active_count(&self) -> usize {
        self.mem.iter().filter(|&&m| m >= self.thresh).count()
    }
    #[inline]
    pub fn age(&self) -> u32 {
        self.age
    }
    #[inline]
    pub fn updates(&self) -> u64 {
        self.updates
    }
    pub fn write_bits_into(&self, dst: &mut [u8]) {
        for (d, &m) in dst.iter_mut().zip(&self.mem) {
            *d = u8::from(m >= self.thresh);
        }
    }
    pub fn active_bits(&self) -> Vec<u8> {
        self.mem
            .iter()
            .map(|&m| u8::from(m >= self.thresh))
            .collect()
    }
    pub fn spikes(&self) -> Vec<(usize, f32)> {
        self.mem
            .iter()
            .enumerate()
            .filter(|&(_, &m)| m >= self.thresh)
            .map(|(i, &m)| {
                (
                    i,
                    if self.mode == Mode::SpikingBinary {
                        1.0
                    } else {
                        sigmoid(4.0 * m - 1.0)
                    },
                )
            })
            .collect()
    }
}

/// Reusable developmental context-modulation channel combining event-gated persistent working memory
/// ([`ContextMemoryZone`]), conjunctive `[wm || content]` episodic memory ([`EpisodicMemory`]), and
/// competitive falsification gating ([`AuthorityGate`]) against an unconditional baseline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextChannel {
    wm: ContextMemoryZone,
    mem: EpisodicMemory,
    gate: AuthorityGate,
    ctx_dim: usize,
    content_dim: usize,
}

impl ContextChannel {
    pub fn new(
        ctx_dim: usize,
        content_dim: usize,
        seed: u64,
        mode: Mode,
        use_event_driven: bool,
    ) -> Self {
        Self::new_with_gate(
            ctx_dim,
            content_dim,
            seed,
            mode,
            use_event_driven,
            AuthorityGate::with_window(1, 0.985, 5.5),
        )
    }

    pub fn new_with_gate(
        ctx_dim: usize,
        content_dim: usize,
        seed: u64,
        mode: Mode,
        use_event_driven: bool,
        gate: AuthorityGate,
    ) -> Self {
        Self {
            wm: ContextMemoryZone::new(ctx_dim, 0.975, 0.25, mode).with_event_gate(true),
            mem: EpisodicMemory::new(ctx_dim + content_dim, 2, seed, mode, true)
                .with_event_driven(use_event_driven),
            gate,
            ctx_dim,
            content_dim,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.wm.is_active()
    }
    #[inline]
    pub fn clear(&mut self) {
        self.wm.clear();
    }
    #[inline]
    pub fn step_context(&mut self, ctx_in: &[u8]) {
        self.wm.step(ctx_in);
    }
    #[inline]
    pub fn authority(&self) -> f32 {
        self.gate.authority()
    }
    #[inline]
    pub fn retractions(&self) -> u64 {
        self.gate.retractions
    }
    #[inline]
    pub fn active_bits(&self) -> Vec<u8> {
        self.wm.active_bits()
    }

    /// Learned-only fingerprint (excludes transient working memory `wm`) for frozen checks.
    pub fn learned_fingerprint_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(&(&self.mem, &self.gate))
            .map_err(|e| CoreError::Serialization(e.to_string()))
    }

    /// Strictly read-only context-modulated `(valence, confidence, staleness)` blended with the
    /// unconditional baseline `(pv, pc, p_stale)` according to developmental `gate.authority()`.
    pub fn query_modulated(
        &self,
        content: &[u8],
        pv: f32,
        pc: f32,
        p_stale: f32,
    ) -> (f32, f32, f32) {
        if !self.wm.is_active() || content.len() != self.content_dim {
            return (pv, pc, p_stale);
        }
        let mut key = vec![0u8; self.ctx_dim + self.content_dim];
        self.wm.write_bits_into(&mut key[..self.ctx_dim]);
        key[self.ctx_dim..].copy_from_slice(content);
        let (cv, cc) = self.mem.query_signed(&key);
        let c_stale = self.mem.query_staleness(&key);
        let ca = self.gate.authority();
        let distrust = self.gate.losses >= 3 && ca < 0.15 && self.gate.expected_err() > 0.35;
        if !distrust && cc >= 0.20 {
            let plain_ambig = pc < 0.20 || pv.abs() < 0.15;
            let alpha = if ca >= 0.25 {
                ca
            } else if plain_ambig && self.gate.retractions == 0 {
                0.65 * cc
            } else {
                0.0
            };
            if alpha > 0.0 {
                return (alpha * cv + (1.0 - alpha) * pv, cc.max(pc), c_stale);
            }
        }
        (pv, pc, p_stale)
    }

    /// Competitively compare active context prediction against `plain_pre` BEFORE updating weights.
    /// Returns `high_conf_error`.
    pub fn observe_outcome(
        &mut self,
        tick: u64,
        content: &[u8],
        plain_pre: f32,
        utility: f32,
        learn: bool,
    ) -> bool {
        if !self.wm.is_active() || content.len() != self.content_dim {
            return false;
        }
        let mut key = vec![0u8; self.ctx_dim + self.content_dim];
        self.wm.write_bits_into(&mut key[..self.ctx_dim]);
        key[self.ctx_dim..].copy_from_slice(content);
        let (ctx_pre, ctx_conf) = self.mem.query_signed(&key);
        if !learn {
            return ctx_conf >= 0.45 && ctx_pre.abs() >= 0.25 && ctx_pre * utility < 0.0;
        }
        let u_cl = utility.clamp(-1.0, 1.0);
        let err_ctx = ((ctx_pre - u_cl).powi(2) * 0.5).min(1.0);
        let err_plain = ((plain_pre - u_cl).powi(2) * 0.5).min(1.0);
        let wrong_ctx = ctx_conf >= 0.45 && ctx_pre.abs() >= 0.25 && ctx_pre * u_cl < 0.0;
        if ctx_conf >= 0.20 || (self.gate.authority() >= 0.30 && err_ctx > err_plain + 0.05) {
            self.gate.observe(
                tick,
                err_ctx,
                err_plain,
                ctx_conf.max(0.50),
                wrong_ctx,
                Some(f64::from(err_ctx)),
            );
            if wrong_ctx
                && err_ctx >= 0.65
                && (err_plain - err_ctx).abs() <= 0.05
                && self.gate.authority() >= 0.30
            {
                self.gate.decay_absent(0.75);
            }
        } else {
            self.gate
                .observe_uncomparable(ctx_conf, wrong_ctx, Some(f64::from(err_ctx)));
            if self.gate.authority() >= 0.30 && ctx_conf < 0.15 && err_ctx >= 0.35 {
                self.gate.decay_absent(0.82);
            }
        }
        let (_, _, c_hce) = self.mem.write_signed(&key, u_cl);
        c_hce
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valence_episodic_and_wm_work_both_modes() {
        let (mut hb, mut vb) = ([0u8; 16], [0u8; 16]);
        hb[0] = 1;
        hb[1] = 1;
        vb[0] = 1;
        vb[4] = 1;
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut vn = PlasticValenceNet::new(4040, mode);
            for _ in 0..4 {
                vn.update(&hb, 1.0);
                vn.update(&vb, -1.0);
            }
            assert!(vn.predict(&hb).0 > 0.6 && vn.predict(&vb).0 < -0.6 && vn.update(&hb, -1.0).2);
            let mut em = EpisodicMemory::new(7, 4, 4040, mode, true);
            for c in 0..4 {
                let (mut ka, mut kb) = ([0u8; 7], [0u8; 7]);
                ka[0] = 1;
                ka[3 + c] = 1;
                kb[1] = 1;
                kb[3 + c] = 1;
                em.write(&ka, c);
                em.write(&kb, (c + 1) % 4);
            }
            let mut kn = [0u8; 7];
            kn[2] = 1;
            kn[3] = 1;
            assert!(em.query(&kn).1 < 0.25);
            let mut k0 = [0u8; 7];
            k0[0] = 1;
            k0[3] = 1;
            assert!(em.write(&k0, 2).2 && argmax(&em.query(&k0).0) == 2);
            let mut es = EpisodicMemory::new(7, 2, 4041, mode, true);
            es.write_signed(&k0, 0.35);
            let (v0, c0) = es.query_signed(&k0);
            assert!((v0 - 0.35).abs() < 0.05 && c0 > 0.55);
            assert!(
                es.write_signed(&k0, -0.90).2
                    && es.query_signed(&k0).0 < -0.75
                    && es.query_signed(&k0).1 < 0.5 * c0
                    && es.high_conf_errors == 1
            );
            let (mut el, mut kl) = (EpisodicMemory::new(16, 2, 4042, mode, true), vb);
            kl[1] = 1;
            el.write_signed(&vb, 0.30);
            el.write_signed(&kl, -0.85);
            assert!(el.query_signed(&vb).0 >= 0.20 && el.query_signed(&[0; 16]) == (0.0, 0.0));

            let mut wm = ContextMemoryZone::new(8, 0.975, 0.25, mode);
            wm.step(&[1, 0, 1, 0, 0, 0, 0, 0]);
            for _ in 0..20 {
                wm.step(&[0; 8]);
            }
            assert_eq!(wm.active_bits(), vec![1, 0, 1, 0, 0, 0, 0, 0]);
            assert_eq!(wm.spikes().len(), 2);
            wm.step(&[0, 1, 0, 0, 0, 0, 0, 0]);
            assert_eq!(wm.active_bits(), vec![0, 1, 0, 0, 0, 0, 0, 0]);
            for _ in 0..60 {
                wm.step(&[0; 8]);
            }
            assert!(!wm.is_active());
            let mut eg = ContextMemoryZone::new(8, 0.975, 0.25, mode).with_event_gate(true);
            eg.step(&[1, 0, 1, 0, 0, 0, 0, 0]);
            for _ in 0..180 {
                eg.step(&[0; 8]);
            }
            assert_eq!(
                (eg.active_bits(), eg.age()),
                (vec![1, 0, 1, 0, 0, 0, 0, 0], 180)
            );
            eg.clear();
            assert!(!eg.is_active());
        }
    }

    #[test]
    fn episodic_replay_blank_retracted_and_self_consistency_both_modes() {
        let (mut k1, mut k2) = ([0u8; 16], [0u8; 16]);
        k1[0] = 1;
        k1[1] = 1;
        k1[2] = 1;
        k1[4] = 1;
        k2[0] = 1;
        k2[4] = 1;
        k2[8] = 1;
        k2[9] = 1;
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut em = EpisodicMemory::new(16, 2, 7440, mode, true)
                .with_event_driven(true)
                .with_replay(true);
            assert!(em.reactivate_one().is_none() && em.replay_accepted == 0);
            em.write_signed(&k1, 1.0);
            em.write_signed(&k2, -1.0);
            let (mut saw1, mut saw2) = (false, false);
            for _ in 0..32 {
                if let Some((kh, v, _)) = em.reactivate_one() {
                    if kh == k1 && v > 0.5 {
                        saw1 = true;
                    }
                    if kh == k2 && v < -0.5 {
                        saw2 = true;
                    }
                }
            }
            assert!(saw1 && saw2 && em.replay_accepted >= 2);
            let mut er = EpisodicMemory::new(16, 2, 7441, mode, true).with_replay(true);
            er.write_signed(&k1, 1.0);
            er.write_signed(&k1, -1.0);
            for _ in 0..20 {
                assert!(er.reactivate_one().is_none());
            }
            assert_eq!(er.replay_accepted, 0);
        }
    }

    #[test]
    fn plastic_cortex_parity_homeo_third_and_zero_drift_both_modes() {
        let (mut p1, mut p2) = ([0u8; PATCH_DIM], [0u8; PATCH_DIM]);
        for k in [0, 1, 2, 4] {
            p1[k] = 1;
        }
        for k in [0, 1, 2, 5] {
            p2[k] = 1;
        }
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut a = PlasticValenceNet::new(9500, mode).with_plastic_cortex(true, false, false);
            let mut b = PlasticValenceNet::new(9500, mode)
                .with_event_driven(true)
                .with_plastic_cortex(true, false, false);
            let (w0, t0) = (a.w_in().to_vec(), a.theta().to_vec());
            let _ = (a.predict(&p1), a.encode_indices(&p1));
            assert_eq!(
                (a.w_in(), a.theta(), a.rf_updates()),
                (w0.as_slice(), t0.as_slice(), 0)
            );
            a.update(&p1, 0.0);
            b.update(&p1, 0.0);
            assert_eq!(
                (a.w_in(), a.theta(), a.rf_updates()),
                (w0.as_slice(), t0.as_slice(), 0)
            );
            for _ in 0..8 {
                a.update(&p1, 1.0);
                b.update(&p1, 1.0);
                a.update(&p2, -1.0);
                b.update(&p2, -1.0);
            }
            assert_eq!(a.w_in(), b.w_in());
            assert_eq!(a.theta(), b.theta());
            assert_eq!(a.encode_indices(&p1), b.encode_indices(&p1));
            assert_eq!(a.predict(&p1), b.predict(&p1));
            assert!(a.predict(&p1).0 > 0.5 && a.predict(&p2).0 < -0.5 && a.rf_updates() == 16);
            for _ in 0..4 {
                a.update(&p1, -1.0);
            }
            assert!(a.predict(&p1).0 < -0.2);
        }
    }

    #[test]
    fn episodic_write_updates_staleness_both_modes() {
        let (mut k1, mut k2) = ([0u8; 16], [0u8; 16]);
        k1[0] = 1;
        k1[2] = 1;
        k1[4] = 1;
        k1[6] = 1;
        k2[1] = 1;
        k2[3] = 1;
        k2[5] = 1;
        k2[7] = 1;
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut em = EpisodicMemory::new(16, 3, 7442, mode, true).with_event_driven(true);
            em.write(&k1, 1);
            assert_eq!(em.query_staleness(&k1), 0.0);
            for _ in 0..5 {
                em.write(&k2, 2);
            }
            assert!(em.query_staleness(&k1) >= 4.0);
            em.write(&k1, 1);
            assert_eq!(em.query_staleness(&k1), 0.0);
        }
    }
}
