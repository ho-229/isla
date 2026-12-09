//! Live working-memory and abstract-stream causal zones (`ContextMemoryZone`,
//! `ConjunctiveDelayZone`, `CrossChannelConjZone`, `StreamGoalZone`, `plan_stream_action`)
//! plus the unified [`StreamStack`] subsystem facade composed by [`crate::Agent`].

use crate::graph::Mode;
use crate::ops::{DisjointReadout, HistoryWorldPred, brier_scaled, sigmoid, val_act_id, val_bin_obs};
use crate::percept::AuthorityGate;
use crate::recruit::{DEFAULT_RECRUIT_SLOTS, ResidualRecruitZone};
use crate::stream::{ChannelAgency, StreamConfig};
use crate::{CoreConfig, CoreError};
use serde::{Deserialize, Serialize};

const CONJ_LR_S: f32 = 0.08;
const CONJ_LR_C: f32 = 0.10;
const CROSS_LR_ST: f32 = 0.12;
const CROSS_LR_C: f32 = 0.12;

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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ConjUnit {
    world: HistoryWorldPred,
    s_p: Vec<f32>, s_eb: Vec<f32>, add_eb: Vec<f32>, c_maps: Vec<DisjointReadout>, gates: Vec<AuthorityGate>,
}
impl ConjUnit {
    fn new(na: usize, ml: usize, np: usize, seed: u64, mode: Mode) -> Self {
        let world = HistoryWorldPred::new(seed, 0x517c_c1b7_2722_0a95, mode);
        let c_maps = (0..np).map(|pi| DisjointReadout::new_scalar(na * na, 0.5, seed.wrapping_mul(193).wrapping_add(pi as u64 + 31), mode)).collect();
        Self { world, s_p: vec![0.5; ml * na], s_eb: vec![0.25; ml], add_eb: vec![0.25; np], c_maps, gates: (0..np).map(|_| AuthorityGate::new(2)).collect() }
    }
}

/// Minimal interpretable C1 pairwise dendritic-coincidence spiking zone over axonal action delays
/// `1 <= l1 < l2 <= max_lag`. Competes against causal lower-order alternative `{H_world, H_single, p_add}`
/// so simple single-lag channels stay silent (Occam's razor) while non-linear `XOR / EQ / AND` mature.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConjunctiveDelayZone {
    channels: u16, num_actions: u16, max_lag: u8, mode: Mode, tick: u64, action_updates: u64,
    has_prev: bool, act_hist: Vec<Option<u16>>, pairs: Vec<(usize, usize)>, units: Vec<ConjUnit>,
}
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
    pub fn clear_continuity(&mut self) { self.has_prev = false; self.act_hist.fill(None); for u in &mut self.units { u.world.clear_hist(); } }
    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> { self.reconnect_masked(opening, opening.len()) }
    pub fn reconnect_masked(&mut self, opening: &[u8], valid_len: usize) -> Result<(), CoreError> { val_bin_obs(opening, self.units.len())?; self.clear_continuity(); let vl = valid_len.min(self.units.len()); for (ch, (u, &b)) in self.units.iter_mut().zip(opening).enumerate() { if ch < vl { u.world.hist = b; } else { u.world.clear_hist(); } } self.has_prev = true; Ok(()) }
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) -> Result<(), CoreError> { self.step_masked(obs, obs.map_or(0, <[u8]>::len), prev_action, learn) }
    pub fn step_masked(&mut self, obs: Option<&[u8]>, valid_len: usize, prev_action: Option<u16>, learn: bool) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.num_actions)?; }
        if let Some(o) = obs { val_bin_obs(o, self.units.len())?; }
        self.tick = self.tick.saturating_add(1);
        let Some(o) = obs else { self.clear_continuity(); return Ok(()); };
        let vl = valid_len.min(self.units.len());
        if !self.has_prev { for (ch, (u, &b)) in self.units.iter_mut().zip(o).enumerate() { if ch < vl { u.world.hist = b; } else { u.world.clear_hist(); } } self.has_prev = true; return Ok(()); }
        self.act_hist.rotate_right(1); self.act_hist[0] = prev_action;
        let (na, ml, mode, has_act) = (usize::from(self.num_actions), usize::from(self.max_lag), self.mode, prev_action.is_some());
        if learn && has_act { self.action_updates = self.action_updates.saturating_add(1); }
        for (ch, (u, &b)) in self.units.iter_mut().zip(o).enumerate() {
            if ch >= vl { u.world.clear_hist(); continue; }
            if learn {
                let (y, (pw, we, ph, act_w)) = (f32::from(b), u.world.predict(mode));
                let (mut bp, mut be) = (pw, we);
                for l in 0..ml { if let Some(al) = self.act_hist[l] && u.s_eb[l] < be { be = u.s_eb[l]; bp = u.s_p[l * na + usize::from(al)]; } }
                if has_act {
                    for (pi, &(i, j)) in self.pairs.iter().enumerate() {
                        let (Some(ai), Some(aj)) = (self.act_hist[i], self.act_hist[j]) else { continue; };
                        let p_add = (u.s_p[i * na + usize::from(ai)] + u.s_p[j * na + usize::from(aj)] - u.world.base_p).clamp(0.0, 1.0);
                        let alt_p = if u.add_eb[pi] < be { p_add } else { bp };
                        let (cls, ea) = (usize::from(ai) * na + usize::from(aj), brier_scaled(alt_p, y));
                        let pc = u.c_maps[pi].predict1(cls);
                        u.gates[pi].observe(self.tick, brier_scaled(pc, y), ea, (2.0 * pc - 1.0).abs(), (pc >= 0.5) != (b == 1), Some(f64::from((pc - y).powi(2))));
                        u.c_maps[pi].update1(cls, y, CONJ_LR_C);
                        u.add_eb[pi] = 0.96 * u.add_eb[pi] + 0.04 * (p_add - y).powi(2);
                    }
                    for l in 0..ml { if let Some(al) = self.act_hist[l] { let idx = l * na + usize::from(al); let ps = u.s_p[idx]; u.s_eb[l] = 0.96 * u.s_eb[l] + 0.04 * (ps - y).powi(2); u.s_p[idx] = (ps + CONJ_LR_S * (y - ps)).clamp(0.0, 1.0); } }
                }
                u.world.update(y, ph, &act_w, 0.15);
            }
            u.world.push_bit(b);
        }
        Ok(())
    }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    pub fn conj_gate(&self, ch: usize, l1: usize, l2: usize) -> Option<&AuthorityGate> { Some(&self.units.get(ch)?.gates[self.pair_idx(l1, l2)?]) }
    pub fn max_authority(&self, ch: usize) -> f32 { self.units.get(ch).map_or(0.0, |u| u.gates.iter().map(AuthorityGate::authority).fold(0.0, f32::max)) }
    pub fn best_pair(&self, ch: usize) -> Option<(usize, usize, f32)> { let (mut bi, mut ba) = (usize::MAX, 0.0f32); for (pi, g) in self.units.get(ch)?.gates.iter().enumerate() { let a = g.authority(); if a > ba { ba = a; bi = pi; } } (bi != usize::MAX).then(|| (self.pairs[bi].0 + 1, self.pairs[bi].1 + 1, ba)) }
    pub fn query_pair(&self, ch: usize, l1: usize, l2: usize, u: u16, v: u16) -> Result<f32, CoreError> { val_act_id(u, self.num_actions)?; val_act_id(v, self.num_actions)?; let pi = self.pair_idx(l1, l2).ok_or(CoreError::InvalidHoldLength)?; Ok(self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?.c_maps[pi].predict1(usize::from(u) * usize::from(self.num_actions) + usize::from(v))) }
    /// Read-only next-tick prediction combining candidate `a_now` (at `l1 == 1`) with live buffered `act_hist[l2 - 2]`.
    pub fn query_conj(&self, ch: usize, l1: usize, l2: usize, a_now: u16) -> Result<f32, CoreError> { val_act_id(a_now, self.num_actions)?; let pi = self.pair_idx(l1, l2).ok_or(CoreError::InvalidHoldLength)?; let cu = self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?; Ok(if l1 != 1 { 0.5 } else { self.act_hist[l2 - 2].map_or(0.5, |prev| cu.c_maps[pi].predict1(usize::from(a_now) * usize::from(self.num_actions) + usize::from(prev))) }) }
    pub fn validate_state(&self) -> Result<(), CoreError> {
        let (nc, na, ml) = (usize::from(self.channels), usize::from(self.num_actions), usize::from(self.max_lag));
        if self.channels == 0 || self.num_actions < 2 || !(2..=12).contains(&self.max_lag) || self.units.len() != nc || self.act_hist.len() != ml {
            return Err(CoreError::LengthMismatch { expected: nc, got: self.units.len() });
        }
        let np = self.pairs.len();
        for u in &self.units { if u.s_p.len() != ml * na || u.s_eb.len() != ml || u.add_eb.len() != np || u.c_maps.len() != np || u.gates.len() != np { return Err(CoreError::Serialization("ConjUnit dimension mismatch".into())); } }
        Ok(())
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; s.validate_state()?; Ok(s) }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct CrossUnit {
    world: HistoryWorldPred,
    a_p: Vec<f32>, a_eb: Vec<f32>, #[serde(default)] sa_p: Vec<f32>, #[serde(default)] sa_eb: Vec<f32>,
    s_p: Vec<f32>, s_eb: Vec<f32>, add_eb: Vec<f32>, c_maps: Vec<DisjointReadout>, gates: Vec<AuthorityGate>,
    #[serde(default)] seen_mask: u8, #[serde(default)] sa_vis: Vec<u8>, #[serde(default)] s_vis: Vec<u8>, #[serde(default)] c_vis: Vec<u8>,
}
impl CrossUnit {
    fn new(ns: usize, na: usize, msl: usize, mal: usize, seed: u64, mode: Mode) -> Self {
        let (world, nt) = (HistoryWorldPred::new(seed, 0x243f_6a88_85a3_08d3, mode), ns * msl * mal);
        let c_maps = (0..nt).map(|ti| DisjointReadout::new_scalar(4 * na, 0.5, seed.wrapping_mul(257).wrapping_add(ti as u64 + 17), mode)).collect();
        Self { world, a_p: vec![0.5; mal * na], a_eb: vec![0.25; mal], sa_p: vec![0.5; mal * 2 * na], sa_eb: vec![0.25; mal], s_p: vec![0.5; ns * msl * 2], s_eb: vec![0.25; ns * msl], add_eb: vec![0.25; nt], c_maps, gates: (0..nt).map(|_| AuthorityGate::new(2)).collect(), seen_mask: 0, sa_vis: vec![0u8; mal * 2 * na], s_vis: vec![0u8; ns * msl * 2], c_vis: vec![0u8; nt * 4 * na] }
    }
}

/// Pairwise cross-channel `(self_prev, state(src, t - ls), action(t - la))` coincidence zone (`src != ch`);
/// competes causally against `{H_world, H_act, H_self(self_prev, act), H_state, p_add}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossChannelConjZone {
    channels: u16, num_actions: u16, max_s_lag: u8, max_a_lag: u8, mode: Mode, tick: u64, action_updates: u64,
    valid_hist: usize, state_hist: Vec<Vec<u8>>, #[serde(default)] valid_ch_hist: Vec<usize>, act_hist: Vec<Option<u16>>, units: Vec<CrossUnit>,
}
impl CrossChannelConjZone {
    pub fn new(channels: u16, num_actions: u16, max_s_lag: u8, max_a_lag: u8, seed: u64, mode: Mode) -> Result<Self, CoreError> {
        if channels < 2 { return Err(CoreError::LengthMismatch { expected: 2, got: usize::from(channels) }); }
        if num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: num_actions }); }
        if !(1..=6).contains(&max_s_lag) || !(1..=8).contains(&max_a_lag) { return Err(CoreError::InvalidHoldLength); }
        let (nc, na, msl, mal) = (usize::from(channels), usize::from(num_actions), usize::from(max_s_lag), usize::from(max_a_lag));
        let units = (0..nc).map(|c| CrossUnit::new(nc - 1, na, msl, mal, seed.wrapping_add((c as u64 + 1).wrapping_mul(0x9e37_79b9)), mode)).collect();
        Ok(Self { channels, num_actions, max_s_lag, max_a_lag, mode, tick: 0, action_updates: 0, valid_hist: 0, state_hist: vec![vec![0u8; nc]; msl], valid_ch_hist: vec![0; msl], act_hist: vec![None; mal], units })
    }
    #[inline] fn triple_idx(&self, ch: usize, src: usize, ls: usize, la: usize) -> Option<usize> { let (nc, msl, mal) = (self.units.len(), usize::from(self.max_s_lag), usize::from(self.max_a_lag)); (ch < nc && src < nc && src != ch && ls >= 1 && ls <= msl && la >= 1 && la <= mal).then(|| ((if src < ch { src } else { src - 1 }) * msl + (ls - 1)) * mal + (la - 1)) }
    #[inline] fn decode_triple(&self, ch: usize, ti: usize) -> (usize, usize, usize) { let (msl, mal) = (usize::from(self.max_s_lag), usize::from(self.max_a_lag)); let (la, r) = (ti % mal, ti / mal); let (ls, si) = (r % msl, r / msl); (if si < ch { si } else { si + 1 }, ls + 1, la + 1) }
    pub fn clear_continuity(&mut self) { self.valid_hist = 0; self.valid_ch_hist.fill(0); self.act_hist.fill(None); for u in &mut self.units { u.world.clear_hist(); } }
    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> { self.reconnect_masked(opening, opening.len()) }
    pub fn reconnect_masked(&mut self, opening: &[u8], valid_len: usize) -> Result<(), CoreError> {
        val_bin_obs(opening, self.units.len())?; self.clear_continuity();
        let vl = valid_len.min(self.units.len());
        self.state_hist[0].copy_from_slice(opening); self.valid_ch_hist[0] = vl; self.valid_hist = 1;
        for (ch, (u, &b)) in self.units.iter_mut().zip(opening).enumerate() { if ch < vl { u.world.hist = b; } else { u.world.clear_hist(); } }
        Ok(())
    }
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) -> Result<(), CoreError> { self.step_masked(obs, obs.map_or(0, <[u8]>::len), prev_action, learn) }
    pub fn step_masked(&mut self, obs: Option<&[u8]>, valid_len: usize, prev_action: Option<u16>, learn: bool) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.num_actions)?; }
        if let Some(o) = obs { val_bin_obs(o, self.units.len())?; }
        self.tick = self.tick.saturating_add(1);
        let Some(o) = obs else { self.clear_continuity(); return Ok(()); };
        let (nc, na, msl, mal, mode, has_act, vh) = (self.units.len(), usize::from(self.num_actions), usize::from(self.max_s_lag), usize::from(self.max_a_lag), self.mode, prev_action.is_some(), self.valid_hist);
        let cur_vlen = valid_len.min(nc);
        if self.valid_ch_hist.len() != msl { self.valid_ch_hist = vec![nc; msl]; }
        if vh == 0 {
            self.state_hist[0].copy_from_slice(o); self.valid_ch_hist[0] = cur_vlen; self.valid_hist = 1;
            for (ch, (u, &b)) in self.units.iter_mut().zip(o).enumerate() { if ch < cur_vlen { u.world.hist = b; } else { u.world.clear_hist(); } }
            return Ok(());
        }
        self.act_hist.rotate_right(1); self.act_hist[0] = prev_action;
        let avail_s = msl.min(vh);
        let prev_vlen = self.valid_ch_hist[0].min(nc);
        if learn && has_act { self.action_updates = self.action_updates.saturating_add(1); }
        for (ch, (u, &b)) in self.units.iter_mut().zip(o).enumerate() {
            if ch >= cur_vlen { u.world.clear_hist(); continue; }
            if ch >= prev_vlen { u.world.hist = b; continue; }
            if learn {
                let pv = usize::from(self.state_hist[0][ch]);
                let had_var = u.seen_mask == 3;
                let (y, (pw, we, ph, act_w)) = (f32::from(b), u.world.predict(mode));
                let (mut bp, mut be) = (pw, we);
                if has_act {
                    for la in 0..mal { if let Some(al) = self.act_hist[la] {
                        let isa = (la * 2 + pv) * na + usize::from(al);
                        if u.sa_vis.get(isa).is_some_and(|&v| v == 0) { u.sa_p[isa] = pw; if let Some(slot) = u.sa_vis.get_mut(isa) { *slot = 1; } }
                        if u.a_eb[la] < be { be = u.a_eb[la]; bp = u.a_p[la * na + usize::from(al)]; }
                        if u.sa_eb[la] < be { be = u.sa_eb[la]; bp = u.sa_p[isa]; }
                    } }
                }
                for si in 0..(nc - 1) { let src = if si < ch { si } else { si + 1 }; for ls in 0..avail_s { if src >= self.valid_ch_hist[ls] { continue; } let sk = si * msl + ls; let idx = sk * 2 + usize::from(self.state_hist[ls][src]); if u.s_vis.get(idx).is_some_and(|&v| v == 0) { u.s_p[idx] = pw; if let Some(slot) = u.s_vis.get_mut(idx) { *slot = 1; } } if u.s_eb[sk] < be { be = u.s_eb[sk]; bp = u.s_p[idx]; } } }
                if has_act {
                    for si in 0..(nc - 1) { let src = if si < ch { si } else { si + 1 }; for ls in 0..avail_s {
                        if src >= self.valid_ch_hist[ls] { continue; }
                        let (sk, sv) = (si * msl + ls, usize::from(self.state_hist[ls][src])); let ps = u.s_p[sk * 2 + sv];
                        for la in 0..mal { let Some(al) = self.act_hist[la] else { continue; };
                            let (ti, cls, p_add) = (sk * mal + la, (pv * 2 + sv) * na + usize::from(al), (ps + u.a_p[la * na + usize::from(al)] - u.world.base_p).clamp(0.0, 1.0));
                            let vi = ti * 4 * na + cls;
                            let first = u.c_vis.get(vi).is_some_and(|&v| v == 0);
                            let (alt_p, pc) = (if u.add_eb[ti] < be { p_add } else { bp }, if first { pw } else { u.c_maps[ti].predict1(cls) });
                            let br = Some(f64::from((pc - y).powi(2)));
                            if had_var && !first { u.gates[ti].observe(self.tick, brier_scaled(pc, y), brier_scaled(alt_p, y), (2.0 * pc - 1.0).abs(), (pc >= 0.5) != (b == 1), br); }
                            else { u.gates[ti].observe_uncomparable((2.0 * pc - 1.0).abs(), (pc >= 0.5) != (b == 1), br); }
                            if first { u.c_maps[ti].set_class(cls, 0, pw); if let Some(slot) = u.c_vis.get_mut(vi) { *slot = 1; } }
                            u.c_maps[ti].update1(cls, y, CROSS_LR_C); u.add_eb[ti] = 0.96 * u.add_eb[ti] + 0.04 * (p_add - y).powi(2);
                        }
                    } }
                    for la in 0..mal { if let Some(al) = self.act_hist[la] {
                        let (ia, isa) = (la * na + usize::from(al), (la * 2 + pv) * na + usize::from(al));
                        let (pa, psa) = (u.a_p[ia], u.sa_p[isa]);
                        u.a_eb[la] = 0.96 * u.a_eb[la] + 0.04 * (pa - y).powi(2); u.a_p[ia] = (pa + CONJ_LR_S * (y - pa)).clamp(0.0, 1.0);
                        u.sa_eb[la] = 0.96 * u.sa_eb[la] + 0.04 * (psa - y).powi(2); u.sa_p[isa] = (psa + CONJ_LR_S * (y - psa)).clamp(0.0, 1.0);
                    } }
                }
                for si in 0..(nc - 1) { let src = if si < ch { si } else { si + 1 }; for ls in 0..avail_s { if src >= self.valid_ch_hist[ls] { continue; } let sk = si * msl + ls; let idx = sk * 2 + usize::from(self.state_hist[ls][src]); let ps = u.s_p[idx]; u.s_eb[sk] = 0.96 * u.s_eb[sk] + 0.04 * (ps - y).powi(2); u.s_p[idx] = (ps + CROSS_LR_ST * (y - ps)).clamp(0.0, 1.0); } }
                u.world.update(y, ph, &act_w, 0.04);
                u.seen_mask |= (1u8 << pv) | (1u8 << b);
            }
            u.world.push_bit(b);
        }
        self.state_hist.rotate_right(1); self.state_hist[0].copy_from_slice(o);
        self.valid_ch_hist.rotate_right(1); self.valid_ch_hist[0] = cur_vlen;
        self.valid_hist = (vh + 1).min(msl);
        Ok(())
    }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    #[inline] pub fn state_bit(&self, ch: usize, ls: usize) -> Option<u8> { (ls >= 1 && ls <= self.valid_hist && ls <= self.state_hist.len()).then(|| self.state_hist[ls - 1].get(ch).copied()).flatten() }
    #[inline] pub fn base_prob(&self, ch: usize) -> f32 { self.units.get(ch).map_or(0.5, |u| u.world.base_p) }
    pub fn cross_gate(&self, ch: usize, src: usize, ls: usize, la: usize) -> Option<&AuthorityGate> { Some(&self.units.get(ch)?.gates[self.triple_idx(ch, src, ls, la)?]) }
    pub fn max_authority(&self, ch: usize) -> f32 { self.units.get(ch).map_or(0.0, |u| u.gates.iter().map(AuthorityGate::authority).fold(0.0, f32::max)) }
    pub fn best_triple(&self, ch: usize) -> Option<(usize, usize, usize, f32)> { let (mut bi, mut ba) = (usize::MAX, 0.0f32); for (ti, g) in self.units.get(ch)?.gates.iter().enumerate() { let a = g.authority(); if a > ba { ba = a; bi = ti; } } (bi != usize::MAX).then(|| { let (s, ls, la) = self.decode_triple(ch, bi); (s, ls, la, ba) }) }
    /// Lowest-Brier mature `la == 1` proximal parent `(src, ls, auth, brier_ema)` for read-only causal planning.
    pub fn best_plan_edge(&self, ch: usize, min_auth: f32) -> Option<(usize, usize, f32, f32)> {
        let (u, nc, msl, mal, mut best) = (self.units.get(ch)?, self.units.len(), usize::from(self.max_s_lag), usize::from(self.max_a_lag), None::<(f32, usize, usize, f32, f32)>);
        for si in 0..(nc - 1) { let src = if si < ch { si } else { si + 1 }; for ls in 0..msl { let g = &u.gates[(si * msl + ls) * mal]; let a = g.authority(); if a >= min_auth { let be = g.brier_ema(); let sc = be + 0.001 * (ls + 1) as f32; if best.is_none_or(|b| sc < b.0 || ((sc - b.0).abs() <= 1e-6 && a > b.3)) { best = Some((sc, src, ls + 1, a, be)); } } } }
        best.map(|(_, s, ls, a, be)| (s, ls, a, be))
    }
    /// All mature `la == 1` proximal parents `(src, ls, auth, brier_ema)` sorted by lowest Brier for AND/OR subgoal planning.
    pub fn mature_plan_edges(&self, ch: usize, min_auth: f32) -> Vec<(usize, usize, f32, f32)> {
        let Some(u) = self.units.get(ch) else { return Vec::new(); };
        let (nc, msl, mal, mut out) = (self.units.len(), usize::from(self.max_s_lag), usize::from(self.max_a_lag), Vec::new());
        for si in 0..(nc - 1) { let src = if si < ch { si } else { si + 1 }; for ls in 0..msl { let g = &u.gates[(si * msl + ls) * mal]; let a = g.authority(); if a >= min_auth { out.push((src, ls + 1, a, g.brier_ema())); } } }
        out.sort_by(|a, b| (a.3 + 0.001 * a.1 as f32).total_cmp(&(b.3 + 0.001 * b.1 as f32)).then_with(|| b.2.total_cmp(&a.2))); out
    }
    /// Read-only pure passive cross-channel relay `(src, p_when_0, p_when_1)` when markedly below self/world error.
    pub fn best_state_relay(&self, ch: usize, ls: usize) -> Option<(usize, f32, f32)> {
        let (u, nc, msl) = (self.units.get(ch)?, self.units.len(), usize::from(self.max_s_lag));
        if ls == 0 || ls > msl { return None; }
        let (limit, mut best) = (0.08f32.min(u.world.ew_base.min(u.world.ew_hist) - 0.08), None::<(f32, usize, f32, f32)>);
        for si in 0..(nc - 1) { let sk = si * msl + (ls - 1); let eb = u.s_eb[sk]; if eb < limit && best.is_none_or(|b| eb < b.0) { best = Some((eb, if si < ch { si } else { si + 1 }, u.s_p[sk * 2], u.s_p[sk * 2 + 1])); } }
        best.map(|(_, s, p0, p1)| (s, p0, p1))
    }
    /// Returns whether exact cell `(prev_ch, src_val, action)` has been observed at least once (`la == 1`).
    pub fn cross_visited(&self, ch: usize, src: usize, ls: usize, prev_ch: u8, src_val: u8, action: u16) -> bool {
        if prev_ch > 1 || src_val > 1 || action >= self.num_actions { return false; }
        let (Some(u), Some(ti)) = (self.units.get(ch), self.triple_idx(ch, src, ls, 1)) else { return false; };
        let cls = (usize::from(prev_ch) * 2 + usize::from(src_val)) * usize::from(self.num_actions) + usize::from(action);
        u.c_vis.get(ti * 4 * usize::from(self.num_actions) + cls).is_some_and(|&v| v != 0)
    }
    /// Read-only next-tick prediction combining live buffered `(self_prev, state_hist[ls - 1][src])` with candidate `a_now` (at `la == 1`).
    pub fn query_cross(&self, ch: usize, src: usize, ls: usize, a_now: u16) -> Result<f32, CoreError> { val_act_id(a_now, self.num_actions)?; if ch >= self.units.len() { return Err(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 }); } if self.triple_idx(ch, src, ls, 1).is_none() { return Err(CoreError::InvalidHoldLength); } if self.valid_hist < ls { Ok(0.5) } else { self.query_cross_from(ch, src, ls, self.state_hist[0][ch], self.state_hist[ls - 1][src], a_now) } }
    pub fn query_cross_from(&self, ch: usize, src: usize, ls: usize, prev_ch: u8, src_val: u8, action: u16) -> Result<f32, CoreError> { val_act_id(action, self.num_actions)?; if prev_ch > 1 { return Err(CoreError::NonBinaryCell { index: ch, value: prev_ch }); } if src_val > 1 { return Err(CoreError::NonBinaryCell { index: src, value: src_val }); } let u = self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?; let ti = self.triple_idx(ch, src, ls, 1).ok_or(CoreError::InvalidHoldLength)?; let cls = (usize::from(prev_ch) * 2 + usize::from(src_val)) * usize::from(self.num_actions) + usize::from(action); if u.c_vis.get(ti * 4 * usize::from(self.num_actions) + cls).is_some_and(|&v| v == 0) { if self.valid_hist > 0 && prev_ch == (u.world.hist & 1) { Ok(u.world.predict(self.mode).0) } else { Ok(0.5) } } else { Ok(u.c_maps[ti].predict1(cls)) } }
    pub fn migrate_and_validate(&mut self) -> Result<(), CoreError> {
        let (nc, na, msl, mal) = (usize::from(self.channels), usize::from(self.num_actions), usize::from(self.max_s_lag), usize::from(self.max_a_lag));
        if self.channels < 2 || self.num_actions < 2 || !(1..=6).contains(&self.max_s_lag) || !(1..=8).contains(&self.max_a_lag) || self.units.len() != nc || self.state_hist.len() != msl || self.act_hist.len() != mal || self.state_hist.iter().any(|r| r.len() != nc) {
            return Err(CoreError::LengthMismatch { expected: nc, got: self.units.len() });
        }
        if self.valid_ch_hist.is_empty() { self.valid_ch_hist = vec![nc; msl]; }
        else if self.valid_ch_hist.len() != msl { return Err(CoreError::Serialization("CrossChannelConjZone valid_ch_hist mismatch".into())); }
        let (ns, nt) = (nc - 1, (nc - 1) * msl * mal);
        for u in &mut self.units {
            if u.a_p.len() != mal * na || u.a_eb.len() != mal || u.s_p.len() != ns * msl * 2 || u.s_eb.len() != ns * msl || u.add_eb.len() != nt || u.c_maps.len() != nt || u.gates.len() != nt {
                return Err(CoreError::Serialization("CrossUnit dimension mismatch".into()));
            }
            if u.sa_p.is_empty() { u.sa_p = vec![0.5; mal * 2 * na]; } else if u.sa_p.len() != mal * 2 * na { return Err(CoreError::Serialization("CrossUnit sa_p mismatch".into())); }
            if u.sa_eb.is_empty() { u.sa_eb = vec![0.25; mal]; } else if u.sa_eb.len() != mal { return Err(CoreError::Serialization("CrossUnit sa_eb mismatch".into())); }
            let (mig, legacy_vis) = (u8::from(self.tick > 0), u.c_vis.is_empty());
            if u.sa_vis.is_empty() { u.sa_vis = vec![mig; mal * 2 * na]; } else if u.sa_vis.len() != mal * 2 * na { return Err(CoreError::Serialization("CrossUnit sa_vis mismatch".into())); }
            if u.s_vis.is_empty() { u.s_vis = vec![mig; ns * msl * 2]; } else if u.s_vis.len() != ns * msl * 2 { return Err(CoreError::Serialization("CrossUnit s_vis mismatch".into())); }
            if u.c_vis.is_empty() { u.c_vis = vec![mig; nt * 4 * na]; } else if u.c_vis.len() != nt * 4 * na { return Err(CoreError::Serialization("CrossUnit c_vis mismatch".into())); }
            if legacy_vis && self.tick > 0 && u.seen_mask == 0 { u.seen_mask = 3; }
        }
        Ok(())
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let mut s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; s.migrate_and_validate()?; Ok(s) }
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
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, utility: f32, effort: f32, learn: bool) -> Result<(), CoreError> { self.step_masked(obs, obs.map_or(0, <[u8]>::len), prev_action, utility, effort, learn) }
    pub fn step_masked(&mut self, obs: Option<&[u8]>, valid_len: usize, prev_action: Option<u16>, utility: f32, effort: f32, learn: bool) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.num_actions)?; }
        if !utility.is_finite() { return Err(CoreError::NonFiniteScalar { field: "utility" }); }
        if !effort.is_finite() { return Err(CoreError::NonFiniteScalar { field: "effort" }); }
        if let Some(o) = obs { val_bin_obs(o, self.w_u.len())?; }
        self.tick = self.tick.saturating_add(1);
        let Some(o) = obs else { return Ok(()); };
        if !learn { return Ok(()); }
        let vl = valid_len.min(self.w_u.len());
        let (av, u) = (self.av(), utility.clamp(-1.0, 1.0));
        let u_hat = self.base_u + o[..vl].iter().enumerate().filter(|&(_, &b)| b != 0).map(|(c, _)| self.w_u[c] * av).sum::<f32>();
        let pw = u_hat.clamp(-1.0, 1.0);
        for (c, &b) in o[..vl].iter().enumerate() { if b == 0 { continue; } let eff_w = self.w_u[c] * av; let pwo = (u_hat - eff_w).clamp(-1.0, 1.0); let (ew, ea) = (((pw - u).powi(2)).min(1.0), ((pwo - u).powi(2)).min(1.0)); if (ea - ew).abs() > 0.05 { self.gates[c].observe(self.tick, ew, ea, eff_w.abs().min(1.0), eff_w.abs() >= 0.45 && ew > 0.25, Some(f64::from(ew))); } else if eff_w.abs() < 0.25 { self.gates[c].decay_absent(0.90); } }
        let (ka, err) = (o[..vl].iter().filter(|&&b| b != 0).count(), u - pw);
        self.base_u = (self.base_u + 0.03 * err).clamp(-1.0, 1.0);
        if ka > 0 { let st = 0.25 * err / ((1.0 + ka as f32) * av); for (c, &b) in o[..vl].iter().enumerate() { if b == 0 { continue; } let (ow, nw) = (self.w_u[c], (self.w_u[c] + st).clamp(-1.5 / av, 1.5 / av)); self.w_u[c] = nw; if ow * nw < 0.0 && self.gates[c].authority() >= 0.30 { self.gates[c].reset_for_transfer(); } } }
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
    pub fn validate_state(&self) -> Result<(), CoreError> {
        let (nc, na) = (usize::from(self.channels), usize::from(self.num_actions));
        if self.channels == 0 || self.num_actions < 2 || self.w_u.len() != nc || self.gates.len() != nc || self.act_effort.len() != na {
            return Err(CoreError::LengthMismatch { expected: nc, got: self.w_u.len() });
        }
        Ok(())
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; s.validate_state()?; Ok(s) }
}

#[derive(Clone, Copy)]
enum PlanEdge { Base(f32), Single, Relay(usize, f32, f32), Cross(usize, usize), RecruitSSA(usize, usize) }

/// Strictly read-only depth-bounded (`1..=5`) multilinear-expectation rollout over mature learned causal edges.
pub fn plan_stream_action(stream: &ChannelAgency, cross: Option<&CrossChannelConjZone>, recruit: Option<&ResidualRecruitZone>, goal: &StreamGoalZone, depth: u8, use_cost: bool) -> Option<(u16, f32, f32, Vec<f32>)> {
    if !(1..=5).contains(&depth) { return None; }
    let (nc, na, gamma) = (usize::from(stream.config().channels), usize::from(stream.config().num_actions), 0.88f32);
    let goals: Vec<(usize, f32, f32)> = (0..nc).filter_map(|c| { let (ga, w) = (goal.gate(c)?.authority(), goal.utility_weight(c)); (ga >= 0.50 && w.abs() >= 0.15).then_some((c, w, ga)) }).collect();
    if goals.is_empty() { return None; }
    let g_auth = goals.iter().map(|g| g.2).fold(0.0f32, f32::max);
    let ed = stream.config().use_event_driven;
    let edges: Vec<PlanEdge> = (0..nc).map(|c| if let Some(rc) = recruit && let Some((s1, s2, _, _, _)) = rc.best_ssa_edge(c, 0.50) { PlanEdge::RecruitSSA(s1, s2) } else if let Some(xc) = cross && let Some((s, ls, _, _)) = xc.best_plan_edge(c, 0.50) { PlanEdge::Cross(s, ls) } else if (!ed || stream.is_ever_active(c)) && stream.gate(c, 1).is_some_and(|g| g.authority() >= 0.50) { PlanEdge::Single } else if let Some(xc) = cross && let Some((s, p0, p1)) = xc.best_state_relay(c, 1) { PlanEdge::Relay(s, p0, p1) } else { PlanEdge::Base(cross.map_or_else(|| stream.query_world(c).unwrap_or(0.5), |xc| xc.base_prob(c))) }).collect();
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

/// Unified abstract-stream subsystem owned by [`crate::Agent`], composing 1st/2nd/3rd-order
/// stream causal pathways and goal-directed planning behind one clean lifecycle interface.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamStack {
    pub(crate) agency: ChannelAgency,
    pub(crate) conj: Option<ConjunctiveDelayZone>,
    pub(crate) cross: Option<CrossChannelConjZone>,
    pub(crate) recruit: Option<ResidualRecruitZone>,
    pub(crate) goal: Option<StreamGoalZone>,
    #[serde(default)] pub(crate) curiosity: Option<crate::subgoal::CuriosityMemory>,
}

impl StreamStack {
    pub fn new(total_channels: u16, cfg: &CoreConfig) -> Result<Self, CoreError> {
        let mut sc = StreamConfig::new(total_channels, cfg.num_actions, cfg.stream_max_lag, cfg.seed ^ 0x57ea_0001, cfg.graph_mode);
        sc.use_event_driven = cfg.use_event_driven;
        let agency = ChannelAgency::new(sc)?;
        let conj = if cfg.use_stream_conj && cfg.stream_max_lag >= 2 { Some(ConjunctiveDelayZone::new(total_channels, cfg.num_actions, cfg.stream_max_lag, cfg.seed ^ 0x57ea_0002, cfg.graph_mode)?) } else { None };
        let cross = if total_channels >= 2 && cfg.use_stream_cross { Some(CrossChannelConjZone::new(total_channels, cfg.num_actions, 2, cfg.stream_max_lag.min(4), cfg.seed ^ 0x57ea_0003, cfg.graph_mode)?) } else { None };
        let recruit = if total_channels >= 2 && cfg.use_stream_recruit { Some(ResidualRecruitZone::new(total_channels, cfg.num_actions, cfg.stream_max_lag.min(6), DEFAULT_RECRUIT_SLOTS as u16, cfg.seed ^ 0x57ea_0004, cfg.graph_mode)?.with_event_driven(cfg.use_event_driven)) } else { None };
        let goal = if cfg.use_stream_planner || cfg.use_subgoal_planner { Some(StreamGoalZone::new(total_channels, cfg.num_actions, cfg.graph_mode)?) } else { None };
        let curiosity = cfg.use_curiosity_planner.then(|| crate::subgoal::CuriosityMemory::new(total_channels, cfg.num_actions));
        Ok(Self { agency, conj, cross, recruit, goal, curiosity })
    }
    pub fn clear_continuity(&mut self) {
        self.agency.clear_continuity();
        if let Some(z) = self.conj.as_mut() { z.clear_continuity(); }
        if let Some(x) = self.cross.as_mut() { x.clear_continuity(); }
        if let Some(r) = self.recruit.as_mut() { r.clear_continuity(); }
        if let Some(cm) = self.curiosity.as_mut() { cm.clear_continuity(); }
    }
    pub fn reconnect_masked(&mut self, opening: &[u8], valid_len: usize) -> Result<(), CoreError> {
        self.agency.reconnect_masked(opening, valid_len)?;
        if let Some(z) = self.conj.as_mut() { z.reconnect_masked(opening, valid_len)?; }
        if let Some(x) = self.cross.as_mut() { x.reconnect_masked(opening, valid_len)?; }
        if let Some(r) = self.recruit.as_mut() { r.reconnect_masked(opening, valid_len)?; }
        if let Some(cm) = self.curiosity.as_mut() { cm.reconnect_masked(opening, valid_len); }
        Ok(())
    }
    /// Advances every active stream zone; returns `(transition_valid, action_transition_valid, agency_action_updates_inc)`.
    pub fn step_masked(&mut self, obs: Option<&[u8]>, valid_len: usize, prev_action: Option<u16>, utility: f32, effort: f32, max_lag: u8, learn: bool) -> Result<(bool, bool, bool), CoreError> {
        let (had_prev, prev_au) = (self.agency.has_prev(), self.agency.action_updates());
        let stream_tv = obs.is_some() && had_prev;
        let stream_atv = stream_tv && prev_action.is_some();
        self.agency.step_masked(obs, valid_len, prev_action, learn)?;
        if let Some(cz) = self.conj.as_mut() { cz.step_masked(obs, valid_len, prev_action, learn)?; }
        if let Some(xc) = self.cross.as_mut() { xc.step_masked(obs, valid_len, prev_action, learn)?; }
        if self.recruit.is_some() {
            let (s_len, ed) = (obs.map_or(0, <[u8]>::len), self.agency.config().use_event_driven);
            let solved: Vec<bool> = (0..s_len).map(|c| {
                ((!ed || self.agency.is_ever_active(c)) && (1..=usize::from(max_lag)).any(|l| self.agency.gate(c, l).is_some_and(|g| g.authority() >= 0.70 && g.brier_ema() < 0.005 && g.expected_err() < 0.025)))
                    || self.cross.as_ref().is_some_and(|xc| xc.best_plan_edge(c, 0.70).is_some_and(|(s, ls, _, be)| be < 0.005 && xc.cross_gate(c, s, ls, 1).is_some_and(|g| g.expected_err() < 0.025)))
            }).collect();
            if let Some(rc) = self.recruit.as_mut() { rc.step_with_solved_masked(obs, valid_len, prev_action, obs.map(|_| &solved[..]), learn)?; }
        }
        if let Some(sg) = self.goal.as_mut() { sg.step_masked(obs, valid_len, prev_action, utility, effort, learn)?; }
        if let Some(cm) = self.curiosity.as_mut() { cm.step_masked(obs, valid_len, prev_action, learn); }
        Ok((stream_tv, stream_atv, self.agency.action_updates() > prev_au))
    }
    pub fn migrate_and_validate(&mut self, expected_channels: u16, expected_actions: u16) -> Result<(), CoreError> {
        self.agency.validate_state()?;
        if self.agency.config().channels != expected_channels || self.agency.config().num_actions != expected_actions {
            return Err(CoreError::LengthMismatch { expected: usize::from(expected_channels), got: usize::from(self.agency.config().channels) });
        }
        if let Some(z) = self.conj.as_ref() { z.validate_state()?; }
        if let Some(x) = self.cross.as_mut() { x.migrate_and_validate()?; }
        if let Some(r) = self.recruit.as_mut() { r.migrate_and_validate()?; }
        if let Some(g) = self.goal.as_ref() { g.validate_state()?; }
        if let Some(cm) = self.curiosity.as_mut() { cm.migrate_and_validate(usize::from(expected_channels), usize::from(expected_actions))?; }
        Ok(())
    }
    pub fn counts(&self, raw_channels: u16, max_lag: u8) -> (u64, u64) {
        let (mut d, mut w) = (0, 0);
        for c in 0..usize::from(raw_channels) {
            for l in 1..=usize::from(max_lag) { if let Some(g) = self.agency.gate(c, l) { d += g.distinguishable; w += g.wins; } }
        }
        (d, w)
    }
    pub fn max_auth(&self, raw_channels: u16) -> f32 {
        let ch = usize::from(raw_channels);
        (0..ch).map(|c| self.agency.max_authority(c)).fold(0.0f32, f32::max)
            .max(self.conj.as_ref().map_or(0.0f32, |z| (0..ch).map(|c| z.max_authority(c)).fold(0.0, f32::max)))
            .max(self.cross.as_ref().map_or(0.0f32, |x| (0..ch).map(|c| x.max_authority(c)).fold(0.0, f32::max)))
            .max(self.recruit.as_ref().map_or(0.0f32, |r| (0..ch).map(|c| r.max_authority(c)).fold(0.0, f32::max)))
    }
    pub fn query_plan(&self, depth: u8, use_cost: bool) -> Option<(u16, f32, f32, Vec<f32>)> {
        plan_stream_action(&self.agency, self.cross.as_ref(), self.recruit.as_ref(), self.goal.as_ref()?, depth, use_cost)
    }
    pub fn query_subgoal_plan(&self, use_cost: bool, bridge: Option<crate::subgoal::BridgeMotor<'_>>) -> Option<crate::subgoal::SubgoalPlan> {
        crate::subgoal::plan_subgoal_action(&self.agency, self.cross.as_ref(), self.recruit.as_ref(), self.goal.as_ref()?, use_cost, bridge)
    }
    pub fn query_curiosity_plan(&self, bridge: Option<crate::subgoal::BridgeMotor<'_>>) -> Option<crate::subgoal::CuriosityPlan> {
        crate::subgoal::plan_curiosity_action(&self.agency, self.cross.as_ref(), self.recruit.as_ref(), self.goal.as_ref(), self.curiosity.as_ref()?, bridge)
    }
    pub fn needs_verify(&self, raw_channels: u16, max_lag: u8, use_planner: bool) -> bool {
        let ed = self.agency.config().use_event_driven;
        (0..usize::from(raw_channels)).any(|c| {
            if ed && !self.agency.is_ever_active(c) { return false; }
            let calm_x = use_planner && (self.cross.as_ref().is_some_and(|x| x.best_plan_edge(c, 0.50).is_some_and(|(s, ls, _, _)| x.cross_gate(c, s, ls, 1).is_some_and(|xg| xg.volatility() < 0.45))) || self.recruit.as_ref().is_some_and(|r| r.best_ssa_edge(c, 0.50).is_some_and(|(_, _, _, _, v)| v < 0.45)));
            !calm_x && (1..=usize::from(max_lag)).any(|l| self.agency.gate(c, l).is_some_and(|g| if use_planner { g.authority() >= 0.30 && g.volatility() >= 0.45 } else { g.volatility() >= 0.45 || (g.retractions > 0 && g.authority() < 0.50) }))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_memory_and_stream_zones_invariants() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut wm = ContextMemoryZone::new(8, 0.975, 0.25, mode);
            wm.step(&[1, 0, 1, 0, 0, 0, 0, 0]);
            for _ in 0..20 { wm.step(&[0; 8]); }
            assert_eq!(wm.active_bits(), vec![1, 0, 1, 0, 0, 0, 0, 0]);
            assert_eq!(wm.spikes().len(), 2);
            wm.step(&[0, 1, 0, 0, 0, 0, 0, 0]);
            assert_eq!(wm.active_bits(), vec![0, 1, 0, 0, 0, 0, 0, 0]);
            for _ in 0..60 { wm.step(&[0; 8]); }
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
            // Dark-channel cold-start invariance: 120 dark ticks accrue zero false cold-start losses before first pulse.
            let mut xd = CrossChannelConjZone::new(2, 4, 1, 1, 9505, mode).unwrap(); xd.reconnect(&[0, 0]).unwrap();
            for t in 0..120usize { xd.step(Some(&[u8::from(t % 2 == 0), 0]), Some((t % 4) as u16), true).unwrap(); }
            let gd = xd.cross_gate(1, 0, 1, 1).unwrap();
            assert!(gd.losses == 0 && gd.brier_ema() < 0.05 && gd.uncomparable_obs > 0, "dark cold-start gate={gd:?}");
            // Action -> None sequence must NOT mutate sa_p/sa_vis or action_updates.
            let mut xa = CrossChannelConjZone::new(2, 4, 1, 2, 9506, mode).unwrap(); xa.reconnect(&[0, 0]).unwrap();
            xa.step(Some(&[1, 0]), Some(1), true).unwrap();
            let (au_pre, sa_pre) = (xa.action_updates(), xa.units[1].sa_vis.clone());
            xa.step(Some(&[0, 0]), None, true).unwrap();
            assert_eq!((xa.action_updates(), xa.units[1].sa_vis.clone()), (au_pre, sa_pre));
            // Legacy checkpoint missing *_vis/valid_ch_hist migrates cleanly on load_bytes.
            let mut v: serde_json::Value = serde_json::from_slice(&xs).unwrap();
            v.as_object_mut().unwrap().remove("valid_ch_hist");
            for u in v["units"].as_array_mut().unwrap() { for k in ["sa_vis", "s_vis", "c_vis"] { u.as_object_mut().unwrap().remove(k); } }
            assert!(CrossChannelConjZone::load_bytes(&serde_json::to_vec(&v).unwrap()).is_ok());
            let mut rx = 9505u64;
            for _ in 0..320usize { rx = rx.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1); let a = ((rx >> 32) % 4) as u16; let p0 = xd.state_bit(0, 1).unwrap(); xd.step(Some(&[u8::from(a == 0), u8::from(p0 == 1 && a == 1)]), Some(a), true).unwrap(); }
            let g = xd.cross_gate(1, 0, 1, 1).unwrap();
            assert!(g.authority() >= 0.55 && g.losses <= 2 && g.brier_ema() < 0.02, "cold-start gate={g:?}");

            let mut gz = StreamGoalZone::new(3, 4, mode).unwrap();
            for t in 0..12usize { gz.step(Some(&[u8::from(t % 2 == 0), 0, 1]), None, 0.0, 0.2, true).unwrap(); }
            assert_eq!((gz.action_updates(), gz.max_authority()), (0, 0.0));
            for t in 0..64usize { let y = u8::from(t % 3 == 0); gz.step(Some(&[u8::from(t % 2 == 0), y, 0]), Some((t % 4) as u16), f32::from(y), 0.1, true).unwrap(); }
            let gs = gz.save_bytes().unwrap();
            assert!(gz.query_utility(&[0, 1, 0]).unwrap() > 0.5 && gz.step(Some(&[0, 2, 0]), None, 0.0, 0.0, true).is_err() && gz.save_bytes().unwrap() == gs);
            let mut gb = StreamGoalZone::load_bytes(&gs).unwrap();
            gz.step(Some(&[1, 1, 0]), Some(2), 1.0, 0.05, true).unwrap(); gb.step(Some(&[1, 1, 0]), Some(2), 1.0, 0.05, true).unwrap();
            assert_eq!(gz.save_bytes().unwrap(), gb.save_bytes().unwrap());
            let st = ChannelAgency::new(StreamConfig::new(3, 4, 2, 9502, mode)).unwrap();
            assert!(plan_stream_action(&st, Some(&xc), None, &gz, 3, true).is_none());
        }
    }
}
