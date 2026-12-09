//! Domain-agnostic non-2D multi-lag causal agency ([`ChannelAgency`]) and anonymous 2D
//! conditional-contact indirect tool tracking ([`ContactToolTracker`]).
//! Zero 2D coupling in [`ChannelAgency`]; zero object IDs/labels in [`ContactToolTracker`];
//! reuses the unmodified 2nd-order [`AuthorityGate`] from [`crate::percept`].

use crate::graph::Mode;
use crate::ops::{DisjointReadout, HistoryWorldPred, brier_scaled, check_bin, val_act_id, val_bin_obs};
use crate::percept::AuthorityGate;
use crate::{CoreError, SensoryInput};
use serde::{Deserialize, Serialize};

const LR_SELF: f32 = 0.05; const BASE_ALPHA: f32 = 0.15;
const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

#[inline] fn dir_to_5(dx: i32, dy: i32) -> usize { match (dx, dy) { (-1, 0) => 0, (1, 0) => 1, (0, -1) => 2, (0, 1) => 3, _ => 4 } }

/// Online-inferred causal role of an anonymous sensory channel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CausalRole { #[default] UnknownOrStatic, ExternalWorld, DirectSelf, DelayedOrIndirect }

/// Configuration for [`ChannelAgency`] (1D unordered binary stream, zero 2D fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamConfig { pub channels: u16, pub num_actions: u16, pub max_lag: u8, pub seed: u64, pub mode: Mode, #[serde(default)] pub use_event_driven: bool }
impl StreamConfig {
    pub fn new(channels: u16, num_actions: u16, max_lag: u8, seed: u64, mode: Mode) -> Self { Self { channels, num_actions, max_lag, seed, mode, use_event_driven: false } }
    pub fn validate(&self) -> Result<(), CoreError> { if self.channels == 0 { Err(CoreError::LengthMismatch { expected: 1, got: 0 }) } else if self.num_actions < 2 { Err(CoreError::InvalidActionCount { actions: self.num_actions }) } else if self.max_lag == 0 || self.max_lag > 16 { Err(CoreError::InvalidHoldLength) } else { Ok(()) } }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ChannelUnit {
    world: HistoryWorldPred,
    self_maps: Vec<DisjointReadout>, gates: Vec<AuthorityGate>, prev: u8, flips: u64,
    #[serde(default)] ever_active: bool,
    #[serde(default = "default_true_s")] unit_valid: bool,
}
impl ChannelUnit {
    fn new(na: usize, max_lag: usize, seed: u64, mode: Mode) -> Self {
        let world = HistoryWorldPred::new(seed, 0x517c_c1b7_2722_0a95, mode);
        let self_maps = (0..max_lag).map(|l| DisjointReadout::new_scalar(2 * na, 0.5, seed.wrapping_mul(131).wrapping_add(l as u64 + 17), mode)).collect();
        Self { world, self_maps, gates: (0..max_lag).map(|_| AuthorityGate::new(2)).collect(), prev: 0, flips: 0, ever_active: false, unit_valid: true }
    }
    fn step_exact(&mut self, tick: u64, b: u8, has_act: bool, act_hist: &[Option<u16>], mode: Mode, na: usize, learn: bool) {
        if learn {
            let (y, (pw, _, ph, act_w)) = (f32::from(b), self.world.predict(mode));
            let ew = brier_scaled(pw, y);
            if has_act {
                for (l, &ao) in act_hist.iter().enumerate() {
                    let Some(al) = ao else { continue; };
                    let idx = usize::from(self.prev) * na + usize::from(al);
                    let ps = self.self_maps[l].predict1(idx);
                    self.gates[l].observe(tick, brier_scaled(ps, y), ew, (2.0 * ps - 1.0).abs(), (ps >= 0.5) != (b == 1), Some(f64::from((ps - y).powi(2))));
                    self.self_maps[l].update1(idx, y, LR_SELF);
                }
            }
            self.world.update(y, ph, &act_w, BASE_ALPHA);
        }
        self.prev = b; self.world.push_bit(b);
    }
    fn replay_dark(&mut self, log: &[(u64, bool, Vec<Option<u16>>)], mode: Mode, na: usize) {
        for (tk, ha, ah) in log { self.step_exact(*tk, 0, *ha, ah, mode, na, true); }
    }
}

/// Non-2D multi-lag causal agency over an unordered binary sensory stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelAgency { config: StreamConfig, tick: u64, action_updates: u64, has_prev: bool, act_hist: Vec<Option<u16>>, units: Vec<ChannelUnit>, #[serde(default)] dark_log: Vec<(u64, bool, Vec<Option<u16>>)> }
impl ChannelAgency {
    pub fn new(config: StreamConfig) -> Result<Self, CoreError> {
        config.validate()?;
        let (na, ml) = (usize::from(config.num_actions), usize::from(config.max_lag));
        let units = (0..usize::from(config.channels)).map(|i| ChannelUnit::new(na, ml, config.seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9e37_79b9)), config.mode)).collect();
        Ok(Self { config, tick: 0, action_updates: 0, has_prev: false, act_hist: vec![None; ml], units, dark_log: Vec::new() })
    }
    pub fn clear_continuity(&mut self) { self.has_prev = false; self.act_hist.fill(None); for u in &mut self.units { u.world.clear_hist(); u.prev = 0; u.unit_valid = false; } }
    fn seed_opening(&mut self, opening: &[u8], valid_len: usize) {
        let (ed, mode, na) = (self.config.use_event_driven, self.config.mode, usize::from(self.config.num_actions));
        for (ch, (u, &b)) in self.units.iter_mut().zip(opening).enumerate() {
            if ch >= valid_len {
                if ed && !u.ever_active { u.replay_dark(&self.dark_log, mode, na); u.ever_active = true; }
                u.unit_valid = false; u.prev = 0; u.world.clear_hist(); continue;
            }
            if ed && !u.ever_active && b != 0 { u.replay_dark(&self.dark_log, mode, na); u.ever_active = true; }
            u.prev = b; u.world.hist = b; u.unit_valid = true;
        }
        if ed && !self.dark_log.is_empty() && self.units.iter().all(|u| u.ever_active) { self.dark_log.clear(); }
        self.has_prev = true;
    }
    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> { self.reconnect_masked(opening, opening.len()) }
    pub fn reconnect_masked(&mut self, opening: &[u8], valid_len: usize) -> Result<(), CoreError> { val_bin_obs(opening, self.units.len())?; self.clear_continuity(); self.seed_opening(opening, valid_len); Ok(()) }
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) -> Result<(), CoreError> { self.step_masked(obs, obs.map_or(0, <[u8]>::len), prev_action, learn) }
    pub fn step_masked(&mut self, obs: Option<&[u8]>, valid_len: usize, prev_action: Option<u16>, learn: bool) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.config.num_actions)?; }
        if let Some(o) = obs { val_bin_obs(o, self.units.len())?; }
        self.tick = self.tick.saturating_add(1);
        let Some(o) = obs else { self.clear_continuity(); return Ok(()); };
        if !self.has_prev { self.seed_opening(o, valid_len); return Ok(()); }
        self.act_hist.rotate_right(1); self.act_hist[0] = prev_action;
        let (ed, mode, na, has_act) = (self.config.use_event_driven, self.config.mode, usize::from(self.config.num_actions), prev_action.is_some());
        if learn && has_act { self.action_updates = self.action_updates.saturating_add(1); }
        let mut any_dark = false;
        for (ch, (u, &b)) in self.units.iter_mut().zip(o).enumerate() {
            if ch >= valid_len {
                if ed && !u.ever_active { u.replay_dark(&self.dark_log, mode, na); u.ever_active = true; }
                u.unit_valid = false; u.prev = 0; u.world.clear_hist(); continue;
            }
            if !u.unit_valid {
                if ed && !u.ever_active && b != 0 { u.replay_dark(&self.dark_log, mode, na); u.ever_active = true; }
                u.prev = b; u.world.hist = b; u.unit_valid = true; continue;
            }
            if b != u.prev { u.flips = u.flips.saturating_add(1); }
            if ed && !u.ever_active {
                if b == 0 { any_dark = true; continue; }
                u.replay_dark(&self.dark_log, mode, na); u.ever_active = true;
            }
            u.step_exact(self.tick, b, has_act, &self.act_hist, mode, na, learn);
        }
        if ed && learn {
            if any_dark {
                self.dark_log.push((self.tick, has_act, self.act_hist.clone()));
                if self.dark_log.len() >= 4096 {
                    for u in &mut self.units { if !u.ever_active { u.replay_dark(&self.dark_log, mode, na); } }
                    self.dark_log.clear();
                }
            } else if !self.dark_log.is_empty() { self.dark_log.clear(); }
        }
        Ok(())
    }
    #[inline] pub fn config(&self) -> StreamConfig { self.config }
    #[inline] pub fn tick(&self) -> u64 { self.tick }
    #[inline] pub fn has_prev(&self) -> bool { self.has_prev }
    #[inline] pub fn is_ever_active(&self, ch: usize) -> bool { self.units.get(ch).is_some_and(|u| u.ever_active) }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    pub fn gate(&self, ch: usize, lag_1based: usize) -> Option<std::borrow::Cow<'_, AuthorityGate>> {
        if lag_1based == 0 { return None; }
        let u = self.units.get(ch)?;
        if lag_1based > u.gates.len() { return None; }
        if self.config.use_event_driven && !u.ever_active && !self.dark_log.is_empty() {
            Some(std::borrow::Cow::Owned(self.unit_exact(u).gates[lag_1based - 1].clone()))
        } else { Some(std::borrow::Cow::Borrowed(&u.gates[lag_1based - 1])) }
    }
    pub fn max_authority(&self, ch: usize) -> f32 {
        let Some(raw) = self.units.get(ch) else { return 0.0; };
        if self.config.use_event_driven && !raw.ever_active { return 0.0; }
        raw.gates.iter().map(AuthorityGate::authority).fold(0.0, f32::max)
    }
    pub fn best_lag(&self, ch: usize) -> Option<(usize, f32)> {
        let raw = self.units.get(ch)?;
        if self.config.use_event_driven && !raw.ever_active { return None; }
        let (mut bl, mut ba) = (0usize, 0.0f32);
        for (i, g) in raw.gates.iter().enumerate() { let a = g.authority(); if a > ba { ba = a; bl = i + 1; } }
        (bl > 0).then_some((bl, ba))
    }
    pub fn channel_role(&self, ch: usize) -> CausalRole {
        let Some(raw) = self.units.get(ch) else { return CausalRole::UnknownOrStatic; };
        if self.config.use_event_driven && !raw.ever_active { return CausalRole::UnknownOrStatic; }
        if let Some((lag, auth)) = self.best_lag(ch) && auth >= 0.50 { return if lag == 1 || raw.gates[0].authority() >= 0.30 { CausalRole::DirectSelf } else { CausalRole::DelayedOrIndirect }; }
        if raw.flips >= 4 { CausalRole::ExternalWorld } else { CausalRole::UnknownOrStatic }
    }
    fn unit_exact<'a>(&self, u: &'a ChannelUnit) -> std::borrow::Cow<'a, ChannelUnit> {
        if self.config.use_event_driven && !u.ever_active && !self.dark_log.is_empty() { let mut c = u.clone(); c.replay_dark(&self.dark_log, self.config.mode, usize::from(self.config.num_actions)); std::borrow::Cow::Owned(c) } else { std::borrow::Cow::Borrowed(u) }
    }
    pub fn query_world(&self, ch: usize) -> Result<f32, CoreError> { let u = self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?; Ok(self.unit_exact(u).world.predict(self.config.mode).0) }
    #[inline] pub fn prev_bit(&self, ch: usize) -> u8 { self.units.get(ch).map_or(0, |u| u.prev) }
    pub fn query_channel(&self, ch: usize, lag_1based: usize, action: u16) -> Result<f32, CoreError> {
        let pv = self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?.prev;
        self.query_channel_from(ch, lag_1based, pv, action)
    }
    pub fn query_channel_from(&self, ch: usize, lag_1based: usize, prev_bit: u8, action: u16) -> Result<f32, CoreError> {
        val_act_id(action, self.config.num_actions)?; if prev_bit > 1 { return Err(CoreError::NonBinaryCell { index: ch, value: prev_bit }); }
        let u = self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?;
        if lag_1based == 0 || lag_1based > u.self_maps.len() { return Err(CoreError::InvalidHoldLength); }
        Ok(self.unit_exact(u).self_maps[lag_1based - 1].predict1(usize::from(prev_bit) * usize::from(self.config.num_actions) + usize::from(action)))
    }
    /// Strictly read-only hypothesis-disagreement score (`|P_self - P_world|`) weighted by uncertainty/volatility.
    pub fn query_disagreement(&self, action: u16) -> Result<f32, CoreError> {
        val_act_id(action, self.config.num_actions)?; let (na, mode, mut sum) = (usize::from(self.config.num_actions), self.config.mode, 0.0f32);
        for raw in &self.units { let u = self.unit_exact(raw); let (pw, idx) = (u.world.predict(mode).0, usize::from(u.prev) * na + usize::from(action)); for (l, g) in u.gates.iter().enumerate() { if l == 0 || g.authority() >= 0.30 || g.volatility() > 0.05 { sum += (u.self_maps[l].predict1(idx) - pw).abs() * (0.25 + g.volatility() + g.epistemic_se()); } } }
        Ok(sum)
    }
    pub fn validate_state(&self) -> Result<(), CoreError> {
        self.config.validate()?;
        let (nc, ml) = (usize::from(self.config.channels), usize::from(self.config.max_lag));
        if self.units.len() != nc || self.act_hist.len() != ml { return Err(CoreError::LengthMismatch { expected: nc, got: self.units.len() }); }
        for u in &self.units { if u.gates.len() != ml || u.self_maps.len() != ml { return Err(CoreError::Serialization("ChannelUnit lag mismatch".into())); } }
        Ok(())
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; s.validate_state()?; Ok(s) }
}

/// Anonymous 2D conditional-contact indirect tool tracker with causal detachability & rigid-follow falsification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactToolTracker {
    width: u16, height: u16, num_actions: u16, tick: u64, action_updates: u64, has_prev: bool,
    #[serde(default = "default_true_s")] use_detach_gate: bool,
    prev: Vec<u8>, auto_moved: Vec<u8>, detached: Vec<u8>, belief: Vec<f32>, prev_self: Option<(i32, i32)>,
    contact_net: DisjointReadout, pub gate: AuthorityGate,
}
fn default_true_s() -> bool { true }
impl ContactToolTracker {
    pub fn new(width: u16, height: u16, num_actions: u16, seed: u64, mode: Mode) -> Result<Self, CoreError> {
        let n = usize::from(width) * usize::from(height);
        if n == 0 || n > usize::from(u16::MAX) { return Err(CoreError::InvalidDimensions { width, height }); }
        if num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: num_actions }); }
        Ok(Self { width, height, num_actions, tick: 0, action_updates: 0, has_prev: false, use_detach_gate: true, prev: vec![0; n], auto_moved: vec![0; n], detached: vec![0; n], belief: vec![0.0; n], prev_self: None, contact_net: DisjointReadout::new(usize::from(num_actions), 5, 0.0, seed ^ 0x7001_c0de, mode), gate: AuthorityGate::new(2) })
    }
    #[inline] pub fn set_detach_gate(&mut self, enabled: bool) { self.use_detach_gate = enabled; }
    #[inline] pub fn detached_mask(&self) -> &[u8] { &self.detached }
    #[inline] fn idx(&self, x: i32, y: i32) -> Option<usize> { (x >= 0 && y >= 0 && x < i32::from(self.width) && y < i32::from(self.height)).then(|| y as usize * usize::from(self.width) + x as usize) }
    fn validate(&self, fr: SensoryInput<'_>) -> Result<(), CoreError> {
        if fr.width != self.width || fr.height != self.height { return Err(CoreError::DimensionMismatch { expected: (self.width, self.height), got: (fr.width, fr.height) }); }
        if fr.cells.len() != self.prev.len() { return Err(CoreError::LengthMismatch { expected: self.prev.len(), got: fr.cells.len() }); }
        check_bin(fr.cells)
    }
    pub fn clear_continuity(&mut self) { self.has_prev = false; self.prev_self = None; self.auto_moved.fill(0); self.detached.fill(0); self.belief.fill(0.0); }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>, self_pos: Option<(i32, i32)>) -> Result<(), CoreError> { self.validate(opening)?; self.clear_continuity(); self.prev.copy_from_slice(opening.cells); self.prev_self = self_pos; self.has_prev = true; Ok(()) }
    pub fn step(&mut self, frame: Option<SensoryInput<'_>>, prev_action: Option<u16>, self_pos: Option<(i32, i32)>, self_dir: Option<(i32, i32)>, learn: bool) -> Result<(), CoreError> {
        self.step_shifted(frame, (0, 0), prev_action, self_pos, self_dir, learn)
    }
    pub fn step_shifted(&mut self, frame: Option<SensoryInput<'_>>, global_shift: (i8, i8), prev_action: Option<u16>, self_pos: Option<(i32, i32)>, self_dir: Option<(i32, i32)>, learn: bool) -> Result<(), CoreError> {
        if let Some(a) = prev_action && a >= self.num_actions { return Err(CoreError::InvalidAction { action: a, num_actions: self.num_actions }); }
        if let Some(fr) = frame { self.validate(fr)?; }
        self.tick = self.tick.saturating_add(1);
        let Some(fr) = frame else { self.clear_continuity(); return Ok(()); };
        if !self.has_prev || global_shift != (0, 0) { self.clear_continuity(); self.prev.copy_from_slice(fr.cells); self.prev_self = self_pos; self.has_prev = true; return Ok(()); }
        let (curr, w, n) = (fr.cells, usize::from(self.width), self.prev.len());
        let (mut p_from, mut p_to, mut w_from, mut w_to) = (None, None, None, None);
        if learn && let (Some(pa), Some((px, py)), Some((sdx, sdy))) = (prev_action, self.prev_self, self_dir) && sdx.abs() + sdy.abs() == 1
            && let (Some(qi), Some(q2i)) = (self.idx(px + sdx, py + sdy), self.idx(px + 2 * sdx, py + 2 * sdy))
            && self.prev[qi] == 1 && self.auto_moved[qi] == 0 && self.prev[q2i] == 0
        {
            let (d_cls, a, bq) = (dir_to_5(sdx, sdy), usize::from(pa), self.belief[qi]);
            let (ps, p_stay) = (self.contact_net.predict(a, d_cls), self.contact_net.predict(a, 4));
            if curr[q2i] == 1 && (curr[qi] == 0 || self_pos == Some((px + sdx, py + sdy))) {
                if !self.use_detach_gate || self.detached[qi] != 0 {
                    self.action_updates = self.action_updates.saturating_add(1);
                    let err_t = (1.0 - ps).powi(2);
                    self.gate.observe(self.tick, err_t, 1.0, (ps - p_stay).abs().clamp(0.0, 1.0), false, Some(f64::from(err_t)));
                    for o in 0..5 { self.contact_net.update(a, o, if o == d_cls { 1.0 } else { 0.0 }, 0.35); }
                    for v in &mut self.belief { *v *= 0.85; }
                    self.belief[qi] = 0.0; self.belief[q2i] = (bq + 0.45).clamp(0.45, 1.0);
                    if self.use_detach_gate { self.detached[qi] = 0; self.detached[q2i] = 1; }
                    p_from = Some(qi); p_to = Some(q2i);
                }
            } else if curr[qi] == 1 && bq >= 0.30 {
                self.action_updates = self.action_updates.saturating_add(1);
                self.gate.observe(self.tick, (2.0 * ps * ps).min(1.0), 0.0, ps.clamp(0.0, 1.0), ps >= 0.5, Some(f64::from(ps * ps)));
                for o in 0..5 { self.contact_net.update(a, o, if o == 4 { 1.0 } else { 0.0 }, 0.06); }
                self.belief[qi] *= 0.88;
            } else if curr[qi] == 0 { self.belief[qi] = 0.0; }
        }
        // Physical detachability & welded-follow falsification on verified 1-step self motion.
        if prev_action.is_some() && let (Some((px, py)), Some((sx, sy))) = (self.prev_self, self_pos)
            && (sx - px).abs() + (sy - py).abs() == 1 && let Some(pi) = self.idx(px, py) && self.prev[pi] == 1
        {
            let (dx, dy) = (sx - px, sy - py);
            let (mut in_c, mut comp, mut stk) = (vec![false; n], Vec::new(), vec![pi]); in_c[pi] = true;
            while let Some(ci) = stk.pop() {
                comp.push(ci); let (cx, cy) = ((ci % w) as i32, (ci / w) as i32);
                for &(ox, oy) in &CARD4 { if let Some(ni) = self.idx(cx + ox, cy + oy) && self.prev[ni] == 1 && !in_c[ni] { in_c[ni] = true; stk.push(ni); } }
            }
            if comp.iter().any(|&ci| curr[ci] == 0) {
                let rigid = comp.iter().all(|&ci| self.idx((ci % w) as i32 + dx, (ci / w) as i32 + dy).is_some_and(|ni| curr[ni] == 1));
                for i in 0..n { if !in_c[i] && self.prev[i] == 1 && curr[i] == 1 && self.auto_moved[i] == 0 { self.detached[i] = 1; } }
                for &(ox, oy) in &CARD4 {
                    if (ox, oy) == (dx, dy) { continue; }
                    if let Some(qi) = self.idx(px + ox, py + oy) && self.prev[qi] == 1 && self.auto_moved[qi] == 0 {
                        if curr[qi] == 1 && !rigid && self.idx(px + ox + dx, py + oy + dy).is_some_and(|ni| curr[ni] == 0) { self.detached[qi] = 1; }
                        else if curr[qi] == 0 && let Some(qni) = self.idx(px + ox + dx, py + oy + dy) && curr[qni] == 1 && (self.prev[qni] == 0 || qni == pi) {
                            self.detached[qi] = 0; self.detached[qni] = 0;
                            if learn && self.belief[qi] >= 0.30 {
                                let bq = self.belief[qi]; self.action_updates = self.action_updates.saturating_add(1);
                                self.gate.observe(self.tick, 1.0, 0.0, self.gate.authority().max(0.65), true, Some(1.0));
                                self.belief[qi] = 0.0; self.belief[qni] = if self.gate.authority() >= 0.30 { (bq * 0.70).max(0.35) } else { 0.0 };
                                w_from = Some(qi); w_to = Some(qni);
                            }
                        }
                    }
                }
            }
        }
        // Fallback rigid-follow falsification using `self_dir` when `belief_peak` transiently stays on `prev_self` (`A B -> A' B'`).
        if w_from.is_none() && prev_action.is_some() && let (Some((px, py)), Some((dx, dy))) = (self.prev_self, self_dir)
            && dx.abs() + dy.abs() == 1 && let Some(pi) = self.idx(px, py) && self.prev[pi] == 1
            && self.idx(px + dx, py + dy).is_some_and(|ni| self.prev[ni] == 0 && curr[ni] == 1)
        {
            for &(ox, oy) in &CARD4 {
                if (ox, oy) != (dx, dy) && let Some(qi) = self.idx(px + ox, py + oy) && self.prev[qi] == 1 && curr[qi] == 0 && self.auto_moved[qi] == 0
                    && let Some(qni) = self.idx(px + ox + dx, py + oy + dy) && curr[qni] == 1 && (self.prev[qni] == 0 || qni == pi)
                {
                    self.detached[qi] = 0; self.detached[qni] = 0;
                    if learn && self.belief[qi] >= 0.30 {
                        let bq = self.belief[qi]; self.action_updates = self.action_updates.saturating_add(1);
                        self.gate.observe(self.tick, 1.0, 0.0, self.gate.authority().max(0.65), true, Some(1.0));
                        self.belief[qi] = 0.0; self.belief[qni] = if self.gate.authority() >= 0.30 { (bq * 0.70).max(0.35) } else { 0.0 };
                        w_from = Some(qi); w_to = Some(qni);
                    }
                }
            }
        }
        for (i, &c) in curr.iter().enumerate() {
            if c == 0 { self.detached[i] = 0; if self.belief[i] > 0.0 && p_from != Some(i) && w_from != Some(i) && self_pos.is_some() { self.belief[i] = 0.0; } }
            self.auto_moved[i] = if self.prev[i] == 0 && c == 1 && p_to != Some(i) && w_to != Some(i) && self_pos != Some(((i % w) as i32, (i / w) as i32)) { 3 } else { self.auto_moved[i].saturating_sub(1) };
        }
        if let Some((sx, sy)) = self_pos && let Some(si) = self.idx(sx, sy) { self.detached[si] = 0; }
        self.prev.copy_from_slice(curr); self.prev_self = self_pos; Ok(())
    }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    pub fn tool_auth_at(&self, x: i32, y: i32) -> f32 { self.idx(x, y).map_or(0.0, |i| self.gate.authority() * self.belief[i]) }
    pub fn max_tool_auth(&self) -> f32 { self.gate.authority() * self.belief.iter().copied().fold(0.0f32, f32::max) }
    pub fn tool_peak(&self) -> Option<(i32, i32, f32)> { let (mut bi, mut bv) = (0usize, 0.0f32); for (i, &v) in self.belief.iter().enumerate() { if v > bv { bv = v; bi = i; } } (bv >= 0.25).then_some(((bi % usize::from(self.width)) as i32, (bi / usize::from(self.width)) as i32, bv)) }
    pub fn query_push(&self, action: u16) -> Result<[f32; 5], CoreError> { if action >= self.num_actions { return Err(CoreError::InvalidAction { action, num_actions: self.num_actions }); } let mut out = [0.0f32; 5]; for (o, dst) in out.iter_mut().enumerate() { *dst = self.contact_net.predict(usize::from(action), o); } Ok(out) }
    pub fn query_push_dir(&self, action: u16) -> Result<(i32, i32, f32), CoreError> { let (p, mut bi, mut bv) = (self.query_push(action)?, 0usize, 0.0f32); for (i, &v) in p[..4].iter().enumerate() { if v > bv { bv = v; bi = i; } } Ok(if bv > p[4] { (CARD4[bi].0, CARD4[bi].1, bv) } else { (0, 0, p[4]) }) }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; let n = usize::from(s.width) * usize::from(s.height); if n == 0 || s.prev.len() != n || s.belief.len() != n || s.detached.len() != n { Err(CoreError::LengthMismatch { expected: n, got: s.prev.len() }) } else { Ok(s) } }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn channel_agency_readonly_missing_and_checkpoint_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut ca = ChannelAgency::new(StreamConfig::new(4, 4, 4, 9100, mode)).unwrap();
            ca.reconnect(&[0, 1, 0, 1]).unwrap();
            for t in 0..24u8 { ca.step(Some(&[t & 1, 1, 0, (t + 1) & 1]), None, true).unwrap(); }
            assert_eq!(ca.action_updates(), 0);
            for t in 0..64usize { let a = (t % 4) as u16; ca.step(Some(&[u8::from(a == 0), u8::from(t % 2 == 0), 0, 1]), Some(a), true).unwrap(); }
            let snap = ca.save_bytes().unwrap();
            for a in 0..4 { assert!(ca.query_disagreement(a).unwrap() >= 0.0 && (0.0..=1.0).contains(&ca.query_channel(0, 1, a).unwrap())); }
            assert!(ca.query_channel(0, 5, 0).is_err() && ca.query_disagreement(4).is_err() && ca.save_bytes().unwrap() == snap);
            let mut b = ChannelAgency::load_bytes(&snap).unwrap();
            for t in 64..120usize {
                let (o, pa) = if t == 80 { (None, None) } else { (Some([u8::from(t % 4 == 0), 0, 1, 0]), Some((t % 4) as u16)) };
                ca.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap(); b.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap();
            }
            assert_eq!(ca.save_bytes().unwrap(), b.save_bytes().unwrap());
            // Delayed-wakeup exact ED parity: channel 2 stays dark for 32 ticks (+ missing gap), then flips.
            let (c0, mut c1) = (StreamConfig::new(3, 4, 2, 9105, mode), StreamConfig::new(3, 4, 2, 9105, mode));
            c1.use_event_driven = true;
            let (mut e0, mut e1) = (ChannelAgency::new(c0).unwrap(), ChannelAgency::new(c1).unwrap());
            e0.reconnect(&[0, 0, 0]).unwrap(); e1.reconnect(&[0, 0, 0]).unwrap();
            for t in 0..80usize {
                let (o, pa) = if t == 18 { (None, None) } else { (Some([(t & 1) as u8, u8::from(t >= 12 && t % 3 == 0), u8::from(t >= 32 && t % 4 == 0)]), Some((t % 4) as u16)) };
                e0.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap(); e1.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap();
                for ch in 0..3 {
                    assert_eq!(e0.query_world(ch).unwrap().to_bits(), e1.query_world(ch).unwrap().to_bits());
                    assert_eq!(e0.gate(ch, 1).unwrap().as_ref(), e1.gate(ch, 1).unwrap().as_ref());
                    assert_eq!((e0.max_authority(ch).to_bits(), e0.best_lag(ch), e0.channel_role(ch)), (e1.max_authority(ch).to_bits(), e1.best_lag(ch), e1.channel_role(ch)));
                    for a in 0..4u16 { assert_eq!(e0.query_channel(ch, 1, a).unwrap().to_bits(), e1.query_channel(ch, 1, a).unwrap().to_bits()); }
                }
                for a in 0..4u16 { assert_eq!(e0.query_disagreement(a).unwrap().to_bits(), e1.query_disagreement(a).unwrap().to_bits()); }
            }
            // Verify dark_log 4096-entry flush preserves bit-exact parity.
            for t in 80..4_200usize {
                let a = (t % 4) as u16;
                let o = [u8::from(a == 0), u8::from(t % 3 == 0), 0u8];
                e0.step(Some(&o), Some(a), true).unwrap(); e1.step(Some(&o), Some(a), true).unwrap();
            }
            for ch in 0..3 {
                assert_eq!(e0.gate(ch, 1).unwrap().as_ref(), e1.gate(ch, 1).unwrap().as_ref());
                assert_eq!(e0.query_world(ch).unwrap().to_bits(), e1.query_world(ch).unwrap().to_bits());
            }
        }
    }
    #[test] fn contact_tool_tracker_learns_push_ignores_wall_and_retracts_on_nail() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut tr = ContactToolTracker::new(8, 5, 4, 9200, mode).unwrap();
            let mk = |ax: usize, bx: usize, wx: usize| { let mut f = vec![0u8; 40]; f[16+ax]=1; f[16+bx]=1; f[wx]=1; f };
            tr.reconnect(SensoryInput::new(8, 5, &mk(1, 2, 4)), Some((1, 2))).unwrap();
            assert_eq!(tr.action_updates(), 0);
            for r in 0..50usize {
                let st = r % 5;
                if st == 0 { tr.reconnect(SensoryInput::new(8, 5, &mk(0, 2, 4)), Some((0, 2))).unwrap(); continue; }
                let (ax, bx) = if st == 1 { (1, 2) } else { (st, st + 1) };
                tr.step(Some(SensoryInput::new(8, 5, &mk(ax, bx, 4))), Some(1), Some((ax as i32, 2)), Some((1, 0)), true).unwrap();
            }
            assert!(tr.gate.authority() >= 0.70 && tr.tool_auth_at(4, 0) == 0.0 && tr.query_push_dir(1).unwrap().0 == 1);
            let snap = tr.save_bytes().unwrap();
            for a in 0..4 { let _ = tr.query_push(a).unwrap(); }
            assert_eq!(tr.save_bytes().unwrap(), snap);
            let mut tw = ContactToolTracker::load_bytes(&snap).unwrap();
            for nx in (0..4usize).rev() { tw.step(Some(SensoryInput::new(8, 5, &mk(nx, nx + 1, 4))), Some(0), Some((nx as i32, 2)), Some((-1, 0)), true).unwrap(); }
            assert!(tw.gate.authority() < 0.30 && tw.gate.retractions >= 1);
            let mut wr = ContactToolTracker::new(8, 5, 4, 9201, mode).unwrap();
            wr.reconnect(SensoryInput::new(8, 5, &mk(2, 3, 4)), Some((2, 2))).unwrap();
            for r in 0..32usize {
                let (ax, dir, a) = if r % 4 < 2 { (3 + (r % 4), (1, 0), 1) } else { (3 - ((r % 4) - 2), (-1, 0), 0) };
                wr.step(Some(SensoryInput::new(8, 5, &mk(ax, ax + 1, 4))), Some(a), Some((ax as i32, 2)), Some(dir), true).unwrap();
            }
            assert_eq!(wr.max_tool_auth(), 0.0);
            for _ in 0..16 { tr.step(Some(SensoryInput::new(8, 5, &mk(4, 5, 4))), Some(1), Some((4, 2)), Some((1, 0)), true).unwrap(); }
            assert!(tr.gate.authority() < 0.30 && tr.gate.retractions >= 1);
        }
    }
}
