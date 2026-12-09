//! Shared internal math, RNG, validation, sparse top-k projection, labeled-line readout,
//! and 6-bit history world-predictor primitives reused across `isla-core` modules.

use crate::CoreError;
use crate::graph::Mode;
use serde::{Deserialize, Serialize};

pub(crate) const DISJOINT_K: usize = 4;
const HIST_BITS: usize = 6; const HIST_DIM: usize = HIST_BITS * 2;
const H_WORLD: usize = 64; const K_WORLD: usize = 8; const LR_WORLD: f32 = 0.28; const ERR_ALPHA: f32 = 0.04;

#[inline] pub(crate) fn sigmoid(x: f32) -> f32 { if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) } }
#[inline] pub(crate) fn brier_scaled(p: f32, y: f32) -> f32 { (2.0 * (p - y).powi(2)).min(1.0) }
pub fn argmax(v: &[f32]) -> usize { v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0))).map_or(0, |(i, _)| i) }

#[inline]
pub(crate) fn sm_unit(s: &mut u64) -> f32 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (*s ^ (*s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 16_777_216.0)
}

pub(crate) struct SplitMix64(pub(crate) u64);
impl SplitMix64 { #[inline] pub(crate) fn unit(&mut self) -> f32 { sm_unit(&mut self.0) } }

#[inline] pub(crate) fn check_bin(cells: &[u8]) -> Result<(), CoreError> { cells.iter().enumerate().find(|&(_, &v)| v > 1).map_or(Ok(()), |(index, &value)| Err(CoreError::NonBinaryCell { index, value })) }
#[inline] pub(crate) fn val_bin_obs(obs: &[u8], expected: usize) -> Result<(), CoreError> { if obs.len() != expected { Err(CoreError::LengthMismatch { expected, got: obs.len() }) } else { check_bin(obs) } }
#[inline] pub(crate) fn val_act_id(action: u16, num_actions: u16) -> Result<(), CoreError> { if action >= num_actions { Err(CoreError::InvalidAction { action, num_actions }) } else { Ok(()) } }

pub(crate) fn sparse_topk(w_in: &[f32], x: &[u8], h: usize, d: usize, k: usize, mode: Mode) -> Vec<(usize, f32)> { sparse_topk_inner(w_in, None, x, h, d, k, mode, false, false) }
pub(crate) fn sparse_topk_ed(w_in: &[f32], x: &[u8], h: usize, d: usize, k: usize, mode: Mode, ed: bool) -> Vec<(usize, f32)> { sparse_topk_inner(w_in, None, x, h, d, k, mode, false, ed) }
pub(crate) fn sparse_topk_theta(w_in: &[f32], theta: &[f32], x: &[u8], h: usize, d: usize, k: usize, mode: Mode, ed: bool) -> Vec<(usize, f32)> { sparse_topk_inner(w_in, Some(theta), x, h, d, k, mode, false, ed) }
pub(crate) fn sparse_topk_inner(w_in: &[f32], theta: Option<&[f32]>, x: &[u8], h: usize, d: usize, k: usize, mode: Mode, ei_balanced: bool, ed: bool) -> Vec<(usize, f32)> {
    let (mut act_idx, mut n_act, mut extra) = ([0usize; 64], 0usize, Vec::new());
    let ones = if ed { for (i, &b) in x.iter().enumerate() { if b != 0 { if n_act < 64 { act_idx[n_act] = i; n_act += 1; } else { extra.push(i); } } } n_act + extra.len() } else { x.iter().map(|&b| usize::from(b != 0)).sum() };
    if ones == 0 { return Vec::new(); }
    let (inv, mut best) = (1.0 / (ones as f32).sqrt(), Vec::with_capacity(k));
    let better = |a: (usize, f32, f32), b: (usize, f32, f32)| a.1 > b.1 || (a.1 == b.1 && a.0 < b.0);
    for j in 0..h {
        let row = j * d;
        let acc: f32 = if ed { let mut a = 0.0f32; for &i in &act_idx[..n_act] { a += w_in[row + i]; } for &i in &extra { a += w_in[row + i]; } a } else { x.iter().enumerate().filter(|&(_, &b)| b != 0).map(|(i, _)| w_in[row + i]).sum() };
        let raw = if ei_balanced { 1.0 - (acc * inv).abs() } else { acc * inv };
        let sel = theta.map_or(raw, |th| raw - th[j]);
        let c = (j, sel, raw);
        if best.len() < k { best.push(c); } else if better(c, best[k - 1]) { best[k - 1] = c; } else { continue; }
        let mut p = best.len() - 1;
        while p > 0 && better(best[p], best[p - 1]) { best.swap(p, p - 1); p -= 1; }
    }
    best.into_iter().map(|(j, _, raw)| (j, if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(raw) })).collect()
}

/// Disjoint labeled-line sparse spiking readout (`DISJOINT_K` non-overlapping neurons per class; zero crosstalk).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct DisjointReadout { mode: Mode, slots: Vec<usize>, w_in: Vec<f32>, w_out: Vec<f32> }

impl DisjointReadout {
    pub(crate) fn new(classes: usize, out_dim: usize, init_p: f32, seed: u64, mode: Mode) -> Self {
        let (mut s, h) = (seed.wrapping_add(0x9e37_79b9_7f4a_7c15), classes * DISJOINT_K);
        let mut slots: Vec<usize> = (0..h).collect();
        for i in (1..h).rev() { slots.swap(i, (sm_unit(&mut s) * (i + 1) as f32) as usize % (i + 1)); }
        let (w_in, mut w_out): (Vec<f32>, Vec<f32>) = ((0..h).map(|_| 0.8 + 0.4 * sm_unit(&mut s)).collect(), vec![0.0; out_dim * h]);
        if init_p != 0.0 {
            for c in 0..classes {
                let sl = &slots[c * DISJOINT_K..(c + 1) * DISJOINT_K];
                let w0 = init_p / sl.iter().map(|&j| Self::av(mode, w_in[j])).sum::<f32>().max(1e-6);
                for o in 0..out_dim { for &j in sl { w_out[o * h + j] = w0; } }
            }
        }
        Self { mode, slots, w_in, w_out }
    }
    pub(crate) fn new_scalar(classes: usize, init_p: f32, seed: u64, mode: Mode) -> Self { Self::new(classes, 1, init_p, seed, mode) }
    #[inline] fn av(mode: Mode, w: f32) -> f32 { if mode == Mode::SpikingBinary { 1.0 } else { sigmoid(w) } }
    #[inline] pub(crate) fn predict(&self, class: usize, out: usize) -> f32 {
        let (row, sl) = (out * self.w_in.len(), &self.slots[class * DISJOINT_K..(class + 1) * DISJOINT_K]);
        sl.iter().map(|&j| self.w_out[row + j] * Self::av(self.mode, self.w_in[j])).sum::<f32>().clamp(0.0, 1.0)
    }
    #[inline] pub(crate) fn predict1(&self, class: usize) -> f32 { self.predict(class, 0) }
    pub(crate) fn set_class(&mut self, class: usize, out: usize, p: f32) {
        let (h, sl) = (self.w_in.len(), &self.slots[class * DISJOINT_K..(class + 1) * DISJOINT_K]);
        let w0 = p / sl.iter().map(|&j| Self::av(self.mode, self.w_in[j])).sum::<f32>().max(1e-6);
        for &j in sl { self.w_out[out * h + j] = w0; }
    }
    pub(crate) fn update(&mut self, class: usize, out: usize, target: f32, lr: f32) {
        let (pred, h, base) = (self.predict(class, out), self.w_in.len(), class * DISJOINT_K);
        let norm: f32 = (0..DISJOINT_K).map(|t| Self::av(self.mode, self.w_in[self.slots[base + t]]).powi(2)).sum();
        let (step, row) = ((lr / norm.max(1e-6)) * (target - pred), out * h);
        for t in 0..DISJOINT_K { let j = self.slots[base + t]; self.w_out[row + j] = (self.w_out[row + j] + step * Self::av(self.mode, self.w_in[j])).clamp(-0.5, 1.5); }
    }
    #[inline] pub(crate) fn update1(&mut self, class: usize, target: f32, lr: f32) { self.update(class, 0, target, lr); }
}

/// Shared 6-bit sparse history world-predictor competing against action-conditioned stream pathways.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct HistoryWorldPred {
    w_in: Vec<f32>, w_out: Vec<f32>,
    pub(crate) base_p: f32, pub(crate) ew_hist: f32, pub(crate) ew_base: f32, pub(crate) hist: u8,
}

impl HistoryWorldPred {
    pub(crate) fn new_with_rng(seed: u64, salt: u64, mode: Mode) -> (Self, u64) {
        let mut s = seed.wrapping_add(salt);
        let w_in = (0..H_WORLD * HIST_DIM).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect();
        let w0 = 0.5 / (K_WORLD as f32 * if mode == Mode::SpikingBinary { 1.0 } else { 0.75 });
        (Self { w_in, w_out: vec![w0; H_WORLD], base_p: 0.5, ew_hist: 0.25, ew_base: 0.25, hist: 0 }, s)
    }
    pub(crate) fn new(seed: u64, salt: u64, mode: Mode) -> Self { Self::new_with_rng(seed, salt, mode).0 }
    pub(crate) fn predict(&self, mode: Mode) -> (f32, f32, f32, Vec<(usize, f32)>) {
        let mut x = [0u8; HIST_DIM];
        for b in 0..HIST_BITS { x[b * 2 + usize::from((self.hist >> b) & 1)] = 1; }
        let act = sparse_topk(&self.w_in, &x, H_WORLD, HIST_DIM, K_WORLD, mode);
        let ph = act.iter().map(|&(j, v)| self.w_out[j] * v).sum::<f32>().clamp(0.0, 1.0);
        if self.ew_hist <= self.ew_base { (ph, self.ew_hist, ph, act) } else { (self.base_p, self.ew_base, ph, act) }
    }
    pub(crate) fn update(&mut self, y: f32, ph: f32, act: &[(usize, f32)], base_alpha: f32) {
        self.ew_hist = (1.0 - ERR_ALPHA) * self.ew_hist + ERR_ALPHA * (ph - y).powi(2);
        self.ew_base = (1.0 - ERR_ALPHA) * self.ew_base + ERR_ALPHA * (self.base_p - y).powi(2);
        self.base_p = (1.0 - base_alpha) * self.base_p + base_alpha * y;
        let sw = (LR_WORLD / act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1e-6)) * (y - ph);
        for &(j, v) in act { self.w_out[j] = (self.w_out[j] + sw * v).clamp(-0.5, 1.5); }
    }
    pub(crate) fn update_dark(&mut self, base_alpha: f32) {
        self.ew_base = (1.0 - ERR_ALPHA) * self.ew_base + ERR_ALPHA * self.base_p * self.base_p;
        self.ew_hist = self.ew_base;
        self.base_p *= 1.0 - base_alpha;
    }
    #[inline] pub(crate) fn push_bit(&mut self, b: u8) { self.hist = ((self.hist << 1) | b) & 0x3F; }
    #[inline] pub(crate) fn clear_hist(&mut self) { self.hist = 0; }
}
