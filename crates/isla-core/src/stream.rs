//! Domain-agnostic non-2D multi-lag causal agency ([`ChannelAgency`]).
//! Zero 2D/vision/coordinate coupling; reuses the unmodified 2nd-order [`AuthorityGate`].

use crate::CoreError;
use crate::authority::AuthorityGate;
use crate::graph::Mode;
use crate::ops::{DisjointReadout, HistoryWorldPred, brier_scaled, val_act_id, val_bin_obs};
use serde::{Deserialize, Serialize};

const LR_SELF: f32 = 0.05; const BASE_ALPHA: f32 = 0.15;
fn default_true_s() -> bool { true }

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
}
