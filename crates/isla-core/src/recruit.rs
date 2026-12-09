//! Fixed-budget residual-driven on-demand sparse 3-way recruitment zone ([`ResidualRecruitZone`]).
//! Recruits candidate 3-way [`CoincMap`] slots (`SStateAct(s1, s2, la=0)` or `ActActAct(l1, l2, l3)`)
//! ONLY on channels with persistent unexplained residual error, with internal pairwise sub-tables `(p12, p13, p23)` for 2-way Occam silence.

use crate::{CoreError, authority::AuthorityGate, graph::Mode, ops::{DisjointReadout, HistoryWorldPred, brier_scaled, sm_unit, val_act_id, val_bin_obs}};
use serde::{Deserialize, Serialize};
pub const DEFAULT_RECRUIT_SLOTS: usize = 24;
const LR_ACT: f32 = 0.08;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)] pub enum RecruitKind { SStateAct, ActActAct }
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)] struct RecruitSlot { kind: RecruitKind, i: u16, j: u16, k: u16, age: u32, last_be: f32, map: DisjointReadout, p12: Vec<f32>, p13: Vec<f32>, p23: Vec<f32>, eb: [f32; 3], gate: AuthorityGate }
impl RecruitSlot {
    fn new(kind: RecruitKind, i: u16, j: u16, k: u16, na: usize, bp0: f32, seed: u64, mode: Mode) -> Self {
        let ssa = kind == RecruitKind::SStateAct;
        let (eb0, nc, n12, n13) = (0.01f32.max(bp0 * (1.0 - bp0)), if ssa { 4 * na } else { na * na * na }, if ssa { 4 } else { na * na }, if ssa { 2 * na } else { na * na });
        let mut gate = AuthorityGate::new(3); gate.observe(0, eb0, eb0, 0.0, false, Some(f64::from(eb0)));
        Self { kind, i, j, k, age: 0, last_be: 0.25, map: DisjointReadout::new_scalar(nc, bp0, seed, mode), p12: vec![bp0; n12], p13: vec![bp0; n13], p23: vec![bp0; n13], eb: [eb0; 3], gate }
    }
    #[inline] fn key(&self) -> (RecruitKind, u16, u16, u16) { (self.kind, self.i, self.j, self.k) }
    #[inline] fn prune_age(&self) -> u32 { if self.kind == RecruitKind::SStateAct { 160 } else { 420 } }
    fn step(&mut self, tick: u64, po: &[u8], ah: &[Option<u16>], na: usize, b: u8, be1: f32, bp1: f32) {
        let (cls, i12, i13, i23, lr, lr2, warm) = match self.kind {
            RecruitKind::SStateAct => { let Some(al) = ah[usize::from(self.k)] else { return; }; let (v1, v2, v3) = (usize::from(po[usize::from(self.i)]), usize::from(po[usize::from(self.j)]), usize::from(al)); ((v1 * 2 + v2) * na + v3, v1 * 2 + v2, v1 * na + v3, v2 * na + v3, 0.18f32, 0.15f32, 72u32) }
            RecruitKind::ActActAct => { let (Some(a1), Some(a2), Some(a3)) = (ah[usize::from(self.i)], ah[usize::from(self.j)], ah[usize::from(self.k)]) else { return; }; let (u1, u2, u3) = (usize::from(a1), usize::from(a2), usize::from(a3)); ((u1 * na + u2) * na + u3, u1 * na + u2, u1 * na + u3, u2 * na + u3, 0.24f32, 0.14f32, 160u32) }
        };
        self.age = self.age.saturating_add(1);
        let (y, pr, mut be, mut bp) = (f32::from(b), [self.p12[i12], self.p13[i13], self.p23[i23]], be1, bp1);
        for m in 0..3 { if self.eb[m] < be { be = self.eb[m]; bp = pr[m]; } }
        self.last_be = be;
        let pc = self.map.predict1(cls); let br = (pc - y).powi(2);
        if self.age > warm { self.gate.observe(tick, brier_scaled(pc, y), brier_scaled(bp, y), (2.0 * pc - 1.0).abs(), (pc >= 0.5) != (b == 1), Some(f64::from(br))); } else { self.gate.observe(tick, 0.0, 0.0, 0.0, false, Some(f64::from(br))); }
        self.map.update1(cls, y, lr);
        for (m, (t, idx)) in [(&mut self.p12, i12), (&mut self.p13, i13), (&mut self.p23, i23)].into_iter().enumerate() { self.eb[m] = 0.96 * self.eb[m] + 0.04 * (pr[m] - y).powi(2); t[idx] = (pr[m] + lr2 * (y - pr[m])).clamp(0.0, 1.0); }
    }
}

fn default_half() -> f32 { 0.5 }
fn default_quarter() -> f32 { 0.25 }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct RecruitUnit {
    world: HistoryWorldPred, flips: u64,
    a_p: Vec<f32>, a_eb: Vec<f32>, s_p: Vec<f32>, s_eb: Vec<f32>, pos_err: f32, pos_cnt: u64, co_on: Vec<f32>, co_stage: u8,
    slots: Vec<RecruitSlot>, queue: Option<Vec<(RecruitKind, u16, u16, u16)>>, qpos: usize, recruits: u64, pruned: u64, retractions_acc: u64, rng: u64,
    #[serde(default)] ever_active: bool, #[serde(default = "default_half")] dark_s_p: f32, #[serde(default = "default_quarter")] dark_s_eb: f32,
}
impl RecruitUnit {
    fn new(nc: usize, na: usize, mal: usize, seed: u64, mode: Mode) -> Self {
        let (world, rng) = HistoryWorldPred::new_with_rng(seed, 0x6a09_e667_f3bc_c908, mode);
        Self { world, flips: 0, a_p: vec![0.5; mal * na], a_eb: vec![0.25; mal], s_p: vec![0.5; nc * 2], s_eb: vec![0.25; nc], pos_err: 0.0, pos_cnt: 0, co_on: vec![0.0; nc], co_stage: 0, slots: Vec::new(), queue: None, qpos: 0, recruits: 0, pruned: 0, retractions_acc: 0, rng, ever_active: false, dark_s_p: 0.5, dark_s_eb: 0.25 }
    }
    fn replay_dark(&mut self, ch: usize, nc: usize, na: usize, mal: usize, log: &[(bool, Vec<Option<u16>>, Vec<u16>, usize)]) {
        for (has_act, ah, prev_ones, pvlen) in log {
            if *has_act {
                for l in 0..mal { if let Some(al) = ah[l] { let i = l * na + usize::from(al); let pa = self.a_p[i]; self.a_eb[l] = 0.96 * self.a_eb[l] + 0.04 * pa * pa; self.a_p[i] = (pa * (1.0 - LR_ACT)).clamp(0.0, 1.0); } }
            }
            for s in 0..nc.min(*pvlen) {
                if s == ch { continue; }
                let sv = usize::from(prev_ones.binary_search(&(s as u16)).is_ok());
                let i = s * 2 + sv; let ps = self.s_p[i];
                self.s_eb[s] = 0.96 * self.s_eb[s] + 0.04 * ps * ps;
                self.s_p[i] = (ps * 0.88).clamp(0.0, 1.0);
            }
            self.dark_s_eb = 0.96 * self.dark_s_eb + 0.04 * self.dark_s_p * self.dark_s_p;
            self.dark_s_p = (self.dark_s_p * 0.88).clamp(0.0, 1.0);
        }
    }
    fn build_queue(&mut self, ch: usize, nc: usize, na: usize, mal: usize, act: &[bool]) {
        let mut q = Vec::new();
        if mal >= 3 && na <= 4 { for l1 in 0..mal { for l2 in (l1 + 1)..mal { for l3 in (l2 + 1)..mal { q.push((RecruitKind::ActActAct, l1 as u16, l2 as u16, l3 as u16)); } } } }
        let mut ssa = Vec::new();
        for s1 in 0..nc { if s1 != ch && act[s1] { for s2 in (s1 + 1)..nc { if s2 != ch && act[s2] { ssa.push((RecruitKind::SStateAct, s1 as u16, s2 as u16, 0)); } } } }
        for i in (1..ssa.len()).rev() { let j = (sm_unit(&mut self.rng) * (i + 1) as f32) as usize % (i + 1); ssa.swap(i, j); }
        q.extend(ssa); self.queue = Some(q); self.qpos = 0;
    }
    fn spawn(&mut self, cd: (RecruitKind, u16, u16, u16), na: usize, mode: Mode) {
        if self.slots.iter().any(|s| s.key() == cd) { return; }
        self.recruits = self.recruits.saturating_add(1);
        self.slots.push(RecruitSlot::new(cd.0, cd.1, cd.2, cd.3, na, self.world.base_p.clamp(0.02, 0.98), self.rng.wrapping_add(self.recruits.wrapping_mul(0x9e37_79b9)), mode));
    }
    fn maintain(&mut self, ch: usize, nc: usize, na: usize, mal: usize, ms: usize, mode: Mode, be1: f32, sol: bool, ext_ok: bool, act: &[bool], bps: &[f32]) {
        let mut kept = Vec::with_capacity(self.slots.len());
        for sl in self.slots.drain(..) { let ed = ext_ok && !sol && sl.gate.authority() < 0.50; if ed { self.qpos = 0; self.co_stage = 0; } if ed || (sol && sl.gate.authority() < 0.50) || (sl.age >= sl.prune_age() && sl.gate.authority() < 0.10 && sl.gate.evidence() <= 0.5 && (sl.gate.brier_ema() >= sl.last_be * 0.82 || sl.age >= sl.prune_age() * 3)) { self.retractions_acc = self.retractions_acc.saturating_add(sl.gate.retractions); self.pruned = self.pruned.saturating_add(1); } else { kept.push(sl); } }
        self.slots = kept;
        if sol || ext_ok || (be1 < 0.08 && !(self.pos_cnt >= 5 && self.pos_err >= 0.14)) || self.slots.len() >= ms { return; }
        if self.queue.is_none() { self.build_queue(ch, nc, na, mal, act); }
        if (self.co_stage == 0 && self.pos_cnt >= 12) || (self.co_stage == 1 && self.pos_cnt >= 40) {
            self.co_stage += 1;
            let mut ord: Vec<(f32, usize)> = (0..nc).filter(|&s| s != ch && act[s]).map(|s| ((self.co_on[s] - bps[s]).abs(), s)).collect();
            ord.sort_by(|a, b| b.0.total_cmp(&a.0));
            let top: Vec<usize> = ord.into_iter().take(5).map(|x| x.1).collect();
            for ai in 0..top.len() { for bi in (ai + 1)..top.len() { if self.slots.len() < ms { self.spawn((RecruitKind::SStateAct, top[ai].min(top[bi]) as u16, top[ai].max(top[bi]) as u16, 0), na, mode); } } }
        }
        while self.slots.len() < ms && let Some(cd) = self.queue.as_ref().and_then(|q| q.get(self.qpos).copied()) { self.qpos += 1; self.spawn(cd, na, mode); }
    }
}

/// Residual-driven bounded-slot sparse 3-way coincidence zone (`O(C + max_slots)` per unexplained channel).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidualRecruitZone {
    channels: u16, num_actions: u16, max_a_lag: u8, max_slots: u16, mode: Mode, tick: u64, obs_ticks: u64, action_updates: u64,
    has_prev: bool, prev_obs: Vec<u8>, act_hist: Vec<Option<u16>>, units: Vec<RecruitUnit>,
    #[serde(default)] use_event_driven: bool,
    #[serde(default)] prev_valid_len: usize,
    #[serde(default)] src_ever_on: Vec<bool>,
    #[serde(default)] dark_log: Vec<(bool, Vec<Option<u16>>, Vec<u16>, usize)>,
}
impl ResidualRecruitZone {
    pub fn new(channels: u16, num_actions: u16, max_a_lag: u8, max_slots: u16, seed: u64, mode: Mode) -> Result<Self, CoreError> {
        if channels < 2 { return Err(CoreError::LengthMismatch { expected: 2, got: usize::from(channels) }); }
        if num_actions < 2 { return Err(CoreError::InvalidActionCount { actions: num_actions }); }
        if !(1..=8).contains(&max_a_lag) || max_slots == 0 { return Err(CoreError::InvalidHoldLength); }
        let (nc, na, mal) = (usize::from(channels), usize::from(num_actions), usize::from(max_a_lag));
        Ok(Self { channels, num_actions, max_a_lag, max_slots, mode, tick: 0, obs_ticks: 0, action_updates: 0, has_prev: false, prev_obs: vec![0; nc], act_hist: vec![None; mal], units: (0..nc).map(|c| RecruitUnit::new(nc, na, mal, seed.wrapping_add((c as u64 + 1).wrapping_mul(0x517c_c1b7)), mode)).collect(), use_event_driven: false, prev_valid_len: nc, src_ever_on: vec![false; nc], dark_log: Vec::new() })
    }
    pub fn with_event_driven(mut self, ed: bool) -> Self { self.use_event_driven = ed; self }
    pub fn clear_continuity(&mut self) { self.has_prev = false; self.prev_valid_len = 0; self.act_hist.fill(None); for u in &mut self.units { u.world.clear_hist(); } }
    pub fn reconnect(&mut self, opening: &[u8]) -> Result<(), CoreError> { self.reconnect_masked(opening, opening.len()) }
    pub fn reconnect_masked(&mut self, opening: &[u8], valid_len: usize) -> Result<(), CoreError> {
        val_bin_obs(opening, self.units.len())?; self.clear_continuity();
        let (nc, na, mal, ed) = (self.units.len(), usize::from(self.num_actions), usize::from(self.max_a_lag), self.use_event_driven);
        self.prev_obs.copy_from_slice(opening); self.prev_valid_len = valid_len.min(nc);
        for (ch, (u, &b)) in self.units.iter_mut().zip(opening).enumerate() {
            if ch < self.prev_valid_len {
                if ed && !u.ever_active && b != 0 { u.replay_dark(ch, nc, na, mal, &self.dark_log); u.ever_active = true; }
                u.world.hist = b;
            } else {
                if ed && !u.ever_active { u.replay_dark(ch, nc, na, mal, &self.dark_log); u.ever_active = true; }
                u.world.clear_hist();
            }
        }
        if ed && !self.dark_log.is_empty() && self.units.iter().all(|u| u.ever_active) { self.dark_log.clear(); }
        self.sync_new_sources(opening, self.prev_valid_len);
        self.has_prev = true; Ok(())
    }
    fn sync_new_sources(&mut self, obs: &[u8], vlen: usize) {
        if !self.use_event_driven { return; }
        let nc = self.units.len();
        if self.src_ever_on.len() != nc { self.src_ever_on = vec![true; nc]; return; }
        for s in 0..nc {
            if (s < vlen && obs[s] != 0) || s >= vlen {
                if !self.src_ever_on[s] {
                    self.src_ever_on[s] = true;
                    for (ch, u) in self.units.iter_mut().enumerate() {
                        if ch != s && u.ever_active { u.s_p[s * 2] = u.dark_s_p; u.s_eb[s] = u.dark_s_eb; }
                    }
                }
            }
        }
    }
    pub fn step(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, learn: bool) -> Result<(), CoreError> { self.step_with_solved(obs, prev_action, None, learn) }
    pub fn step_with_solved(&mut self, obs: Option<&[u8]>, prev_action: Option<u16>, ext_solved: Option<&[bool]>, learn: bool) -> Result<(), CoreError> { self.step_with_solved_masked(obs, obs.map_or(0, <[u8]>::len), prev_action, ext_solved, learn) }
    pub fn step_with_solved_masked(&mut self, obs: Option<&[u8]>, valid_len: usize, prev_action: Option<u16>, ext_solved: Option<&[bool]>, learn: bool) -> Result<(), CoreError> {
        if let Some(a) = prev_action { val_act_id(a, self.num_actions)?; }
        if let Some(o) = obs { val_bin_obs(o, self.units.len())?; }
        self.tick = self.tick.saturating_add(1);
        let Some(o) = obs else { self.clear_continuity(); return Ok(()); };
        let (nc, na, mal, ms, mode, has_act, ed) = (self.units.len(), usize::from(self.num_actions), usize::from(self.max_a_lag), usize::from(self.max_slots), self.mode, prev_action.is_some(), self.use_event_driven);
        let cur_vlen = valid_len.min(nc);
        if !self.has_prev { self.reconnect_masked(o, cur_vlen)?; return Ok(()); }
        let prev_vlen = self.prev_valid_len.min(nc);
        self.act_hist.rotate_right(1); self.act_hist[0] = prev_action;
        if learn { self.obs_ticks = self.obs_ticks.saturating_add(1); if has_act { self.action_updates = self.action_updates.saturating_add(1); } }
        if ed && self.src_ever_on.len() != nc { self.src_ever_on = vec![true; nc]; }
        if ed {
            for s in 0..prev_vlen {
                if (self.prev_obs[s] != 0 || self.units[s].flips > 0) && !self.src_ever_on[s] {
                    self.src_ever_on[s] = true;
                    for (ch, u) in self.units.iter_mut().enumerate() { if ch != s && u.ever_active { u.s_p[s * 2] = u.dark_s_p; u.s_eb[s] = u.dark_s_eb; } }
                }
            }
        }
        let (bps, act): (Vec<f32>, Vec<bool>) = (self.units.iter().map(|u| u.world.base_p).collect(), self.units.iter().map(|u| u.flips > 0).collect());
        let act_srcs: Vec<usize> = if ed { (0..prev_vlen).filter(|&s| self.src_ever_on[s]).collect() } else { Vec::new() };
        let dark_src_cnt = if ed { prev_vlen.saturating_sub(act_srcs.len()) } else { 0 };
        let do_m = learn && has_act && self.obs_ticks >= 220 && self.obs_ticks % 20 == 0;
        let mut any_dark_tgt = false;
        for (ch, (u, &b)) in self.units.iter_mut().zip(o).enumerate() {
            if ch >= cur_vlen {
                if ed && !u.ever_active { u.replay_dark(ch, nc, na, mal, &self.dark_log); u.ever_active = true; }
                u.world.clear_hist(); continue;
            }
            if ch >= prev_vlen {
                if ed && !u.ever_active && b != 0 { u.replay_dark(ch, nc, na, mal, &self.dark_log); u.ever_active = true; }
                u.world.hist = b; continue;
            }
            if b != self.prev_obs[ch] { u.flips = u.flips.saturating_add(1); }
            if ed && !u.ever_active {
                if b == 0 {
                    if learn { u.world.update_dark(0.04); }
                    u.world.push_bit(0); any_dark_tgt = true; continue;
                }
                u.replay_dark(ch, nc, na, mal, &self.dark_log); u.ever_active = true;
            }
            if learn {
                let (y, (pw, we, ph, aw)) = (f32::from(b), u.world.predict(mode));
                let (mut be1, mut bp1) = (we, pw);
                for l in 0..mal { if let Some(al) = self.act_hist[l] && u.a_eb[l] < be1 { be1 = u.a_eb[l]; bp1 = u.a_p[l * na + usize::from(al)]; } }
                if ed {
                    let has_dark_other = dark_src_cnt > usize::from(ch < prev_vlen && !self.src_ever_on[ch]);
                    for &s in &act_srcs { if s != ch && u.s_eb[s] < be1 { be1 = u.s_eb[s]; bp1 = u.s_p[s * 2 + usize::from(self.prev_obs[s])]; } }
                    if has_dark_other && u.dark_s_eb < be1 { be1 = u.dark_s_eb; bp1 = u.dark_s_p; }
                } else {
                    for s in 0..prev_vlen { if s != ch && u.s_eb[s] < be1 { be1 = u.s_eb[s]; bp1 = u.s_p[s * 2 + usize::from(self.prev_obs[s])]; } }
                }
                if b == 1 {
                    u.pos_cnt = u.pos_cnt.saturating_add(1); let ca = 1.0 / (u.pos_cnt as f32).min(40.0);
                    if self.obs_ticks >= 120 { u.pos_err = 0.85 * u.pos_err + 0.15 * (1.0 - bp1).powi(2); }
                    if ed { for &s in &act_srcs { if s != ch { u.co_on[s] += ca * (f32::from(self.prev_obs[s]) - u.co_on[s]); } } }
                    else { for s in 0..prev_vlen { if s != ch { u.co_on[s] += ca * (f32::from(self.prev_obs[s]) - u.co_on[s]); } } }
                }
                let (mut sol, mut ret) = (false, false);
                if has_act {
                    for sl in &mut u.slots {
                        if sl.kind == RecruitKind::SStateAct && (usize::from(sl.i) >= prev_vlen || usize::from(sl.j) >= prev_vlen) { continue; }
                        let pr = sl.gate.retractions; sl.step(self.tick, &self.prev_obs, &self.act_hist, na, b, be1, bp1); if sl.gate.retractions > pr { ret = true; } if sl.gate.authority() >= 0.70 && sl.gate.brier_ema() < 0.04 { sol = true; }
                    }
                    for l in 0..mal { if let Some(al) = self.act_hist[l] { let i = l * na + usize::from(al); let pa = u.a_p[i]; u.a_eb[l] = 0.96 * u.a_eb[l] + 0.04 * (pa - y).powi(2); u.a_p[i] = (pa + LR_ACT * (y - pa)).clamp(0.0, 1.0); } }
                }
                if ed {
                    for &s in &act_srcs { if s != ch { let i = s * 2 + usize::from(self.prev_obs[s]); let ps = u.s_p[i]; u.s_eb[s] = 0.96 * u.s_eb[s] + 0.04 * (ps - y).powi(2); u.s_p[i] = (ps + 0.12 * (y - ps)).clamp(0.0, 1.0); } }
                    u.dark_s_eb = 0.96 * u.dark_s_eb + 0.04 * (u.dark_s_p - y).powi(2);
                    u.dark_s_p = (u.dark_s_p + 0.12 * (y - u.dark_s_p)).clamp(0.0, 1.0);
                } else {
                    for s in 0..prev_vlen { if s != ch { let i = s * 2 + usize::from(self.prev_obs[s]); let ps = u.s_p[i]; u.s_eb[s] = 0.96 * u.s_eb[s] + 0.04 * (ps - y).powi(2); u.s_p[i] = (ps + 0.12 * (y - ps)).clamp(0.0, 1.0); } }
                }
                u.world.update(y, ph, &aw, 0.04);
                if ret { u.qpos = 0; u.co_stage = 0; }
                if do_m { u.maintain(ch, prev_vlen, na, mal, ms, mode, be1, sol, ext_solved.and_then(|m| m.get(ch).copied()).unwrap_or(false), &act, &bps); }
            }
            u.world.push_bit(b);
        }
        if ed && learn {
            if any_dark_tgt {
                let prev_ones: Vec<u16> = (0..prev_vlen).filter(|&s| self.prev_obs[s] != 0).map(|s| s as u16).collect();
                self.dark_log.push((has_act, self.act_hist.clone(), prev_ones, prev_vlen));
                if self.dark_log.len() >= 4096 {
                    for (ch, u) in self.units.iter_mut().enumerate() { if !u.ever_active { u.replay_dark(ch, nc, na, mal, &self.dark_log); } }
                    self.dark_log.clear();
                }
            } else if !self.dark_log.is_empty() { self.dark_log.clear(); }
        }
        self.prev_obs.copy_from_slice(o); self.prev_valid_len = cur_vlen; self.sync_new_sources(o, cur_vlen); Ok(())
    }
    #[inline] pub fn action_updates(&self) -> u64 { self.action_updates }
    #[inline] pub fn channel_recruits(&self, ch: usize) -> u64 { self.units.get(ch).map_or(0, |u| u.recruits) }
    #[inline] pub fn channel_active_slots(&self, ch: usize) -> usize { self.units.get(ch).map_or(0, |u| u.slots.len()) }
    #[inline] pub fn channel_retractions(&self, ch: usize) -> u64 { self.units.get(ch).map_or(0, |u| u.retractions_acc + u.slots.iter().map(|s| s.gate.retractions).sum::<u64>()) }
    pub fn max_authority(&self, ch: usize) -> f32 { self.units.get(ch).map_or(0.0, |u| u.slots.iter().map(|s| s.gate.authority()).fold(0.0, f32::max)) }
    pub fn best_slot(&self, ch: usize) -> Option<(RecruitKind, usize, usize, usize, f32)> { let s = self.units.get(ch)?.slots.iter().max_by(|a, b| a.gate.authority().total_cmp(&b.gate.authority()))?; (s.gate.authority() > 0.0).then_some(match s.kind { RecruitKind::SStateAct => (s.kind, usize::from(s.i), usize::from(s.j), usize::from(s.k) + 1, s.gate.authority()), RecruitKind::ActActAct => (s.kind, usize::from(s.i) + 1, usize::from(s.j) + 1, usize::from(s.k) + 1, s.gate.authority()) }) }
    pub fn best_ssa_edge(&self, ch: usize, min_auth: f32) -> Option<(usize, usize, f32, f32, f32)> { let s = self.units.get(ch)?.slots.iter().filter(|s| s.kind == RecruitKind::SStateAct && s.k == 0 && s.gate.authority() >= min_auth).min_by(|a, b| a.gate.brier_ema().total_cmp(&b.gate.brier_ema()))?; Some((usize::from(s.i), usize::from(s.j), s.gate.authority(), s.gate.brier_ema(), s.gate.volatility())) }
    /// All mature `la == 1` 3-way `SStateAct` edges `(s1, s2, auth, brier_ema)` for read-only subgoal planning.
    pub fn mature_ssa_edges(&self, ch: usize, min_auth: f32) -> Vec<(usize, usize, f32, f32)> {
        let Some(u) = self.units.get(ch) else { return Vec::new(); };
        let mut out: Vec<(usize, usize, f32, f32)> = u.slots.iter().filter(|s| s.kind == RecruitKind::SStateAct && s.k == 0 && s.gate.authority() >= min_auth).map(|s| (usize::from(s.i), usize::from(s.j), s.gate.authority(), s.gate.brier_ema())).collect();
        out.sort_by(|a, b| a.3.total_cmp(&b.3).then_with(|| b.2.total_cmp(&a.2))); out
    }
    /// Active `la == 1` 3-way `SStateAct` slots `(s1, s2, auth, wins, losses, age)` for read-only epistemic frontier inspection.
    pub fn candidate_ssa_edges(&self, ch: usize) -> Vec<(usize, usize, f32, u64, u64, u32)> {
        self.units.get(ch).map_or_else(Vec::new, |u| u.slots.iter().filter(|s| s.kind == RecruitKind::SStateAct && s.k == 0).map(|s| (usize::from(s.i), usize::from(s.j), s.gate.authority(), s.gate.wins, s.gate.losses, s.age)).collect())
    }
    pub fn query_ssa_from(&self, ch: usize, s1: usize, s2: usize, v1: u8, v2: u8, action: u16) -> Result<f32, CoreError> { val_act_id(action, self.num_actions)?; if v1 > 1 { return Err(CoreError::NonBinaryCell { index: s1, value: v1 }); } if v2 > 1 { return Err(CoreError::NonBinaryCell { index: s2, value: v2 }); } let u = self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?; let (lo, hi, b1, b2) = if s1 <= s2 { (s1 as u16, s2 as u16, v1, v2) } else { (s2 as u16, s1 as u16, v2, v1) }; Ok(u.slots.iter().find(|s| s.kind == RecruitKind::SStateAct && s.i == lo && s.j == hi && s.k == 0).map_or(u.world.base_p, |s| s.map.predict1((usize::from(b1) * 2 + usize::from(b2)) * usize::from(self.num_actions) + usize::from(action)))) }
    pub fn query_ssa(&self, ch: usize, s1: usize, s2: usize, a_now: u16) -> Result<f32, CoreError> { if s1 >= self.units.len() || s2 >= self.units.len() || s1 == s2 || s1 == ch || s2 == ch { return Err(CoreError::InvalidHoldLength); } if !self.has_prev { val_act_id(a_now, self.num_actions)?; Ok(0.5) } else { self.query_ssa_from(ch, s1, s2, self.prev_obs[s1], self.prev_obs[s2], a_now) } }
    pub fn query_aaa(&self, ch: usize, l1: usize, l2: usize, l3: usize, a_now: u16) -> Result<f32, CoreError> { val_act_id(a_now, self.num_actions)?; let mal = usize::from(self.max_a_lag); if !(1..=mal).contains(&l1) || !(1..=mal).contains(&l2) || !(1..=mal).contains(&l3) || !(l1 < l2 && l2 < l3) { return Err(CoreError::InvalidHoldLength); } let u = self.units.get(ch).ok_or(CoreError::LengthMismatch { expected: self.units.len(), got: ch + 1 })?; let (Some(u1), Some(u2), Some(u3)) = (if l1 == 1 { Some(a_now) } else { self.act_hist[l1 - 2] }, self.act_hist[l2 - 2], self.act_hist[l3 - 2]) else { return Ok(u.world.base_p); }; let na = usize::from(self.num_actions); Ok(u.slots.iter().find(|s| s.key() == (RecruitKind::ActActAct, (l1 - 1) as u16, (l2 - 1) as u16, (l3 - 1) as u16)).map_or(u.world.base_p, |s| s.map.predict1((usize::from(u1) * na + usize::from(u2)) * na + usize::from(u3)))) }
    pub fn migrate_and_validate(&mut self) -> Result<(), CoreError> {
        let (nc, na, mal) = (usize::from(self.channels), usize::from(self.num_actions), usize::from(self.max_a_lag));
        if self.channels < 2 || self.units.len() != nc || self.prev_obs.len() != nc || self.act_hist.len() != mal || self.num_actions < 2 || !(1..=8).contains(&self.max_a_lag) || self.max_slots == 0 {
            return Err(CoreError::LengthMismatch { expected: nc, got: self.units.len() });
        }
        if self.prev_valid_len == 0 && self.has_prev { self.prev_valid_len = nc; }
        if self.src_ever_on.is_empty() { self.src_ever_on = vec![true; nc]; }
        else if self.src_ever_on.len() != nc { return Err(CoreError::Serialization("ResidualRecruitZone src_ever_on mismatch".into())); }
        for u in &mut self.units {
            if u.a_p.len() != mal * na || u.a_eb.len() != mal || u.s_p.len() != nc * 2 || u.s_eb.len() != nc || u.co_on.len() != nc {
                return Err(CoreError::Serialization("RecruitUnit dimension mismatch".into()));
            }
            if self.use_event_driven && u.flips > 0 { u.ever_active = true; }
        }
        Ok(())
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { let mut s: Self = serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?; s.migrate_and_validate()?; Ok(s) }
}

#[cfg(test)] mod tests { use super::*;
    #[test] fn recruit_zone_readonly_actionless_and_checkpoint_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut r = ResidualRecruitZone::new(4, 4, 5, 8, 9200, mode).unwrap(); r.reconnect(&[0, 0, 0, 0]).unwrap();
            let s0 = r.save_bytes().unwrap(); assert!(r.step(Some(&[0, 2, 0, 0]), None, true).is_err() && r.step(Some(&[0, 1]), None, true).is_err() && r.save_bytes().unwrap() == s0);
            for t in 0..16u8 { r.step(Some(&[t & 1, (t >> 1) & 1, 0, 1]), None, true).unwrap(); } assert_eq!(r.action_updates(), 0);
            for t in 0..240usize { r.step(Some(&[(t & 1) as u8, ((t >> 1) & 1) as u8, ((t * 7) & 1) as u8, 0]), Some((t % 4) as u16), true).unwrap(); } assert_eq!(r.channel_recruits(3), 0);
            let snap = r.save_bytes().unwrap(); for a in 0..4 { assert!((0.0..=1.0).contains(&r.query_ssa(2, 0, 1, a).unwrap()) && (0.0..=1.0).contains(&r.query_aaa(2, 1, 3, 5, a).unwrap())); }
            assert!(r.query_ssa(2, 2, 1, 0).is_err() && r.query_aaa(2, 2, 2, 4, 0).is_err() && r.save_bytes().unwrap() == snap);
            let mut b = ResidualRecruitZone::load_bytes(&snap).unwrap();
            for t in 240..272usize { let (o, pa) = if t == 255 { (None, None) } else { (Some([(t & 1) as u8, 1, ((t * 3) & 1) as u8, 0]), Some((t % 4) as u16)) }; r.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap(); b.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap(); }
            assert_eq!(r.save_bytes().unwrap(), b.save_bytes().unwrap());
            // Bit-exact ED vs dense parity across dark targets, dark sources waking mid-run, and missing gap.
            let mut d0 = ResidualRecruitZone::new(5, 4, 3, 8, 9211, mode).unwrap();
            let mut d1 = ResidualRecruitZone::new(5, 4, 3, 8, 9211, mode).unwrap().with_event_driven(true);
            d0.reconnect(&[0; 5]).unwrap(); d1.reconnect(&[0; 5]).unwrap();
            let mut rng = 9211u64;
            for t in 0..420usize {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = ((rng >> 32) % 4) as u16;
                let (o, pa) = if t == 150 { (None, None) } else {
                    let s0 = ((rng >> 40) & 1) as u8;
                    let s1 = u8::from(t >= 60 && ((rng >> 41) & 1) == 1);
                    let s2 = u8::from(t >= 90 && ((s0 ^ s1) == (a as u8 & 1)));
                    let s3 = u8::from(t >= 200 && a == 2);
                    (Some([s0, s1, s2, s3, 0]), Some(a))
                };
                d0.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap();
                d1.step(o.as_ref().map(|x| &x[..]), pa, true).unwrap();
                if t == 50 || t == 95 || t == 250 || t == 419 {
                    for ch in 0..5 {
                        assert_eq!((d0.max_authority(ch).to_bits(), d0.channel_recruits(ch), d0.channel_active_slots(ch)), (d1.max_authority(ch).to_bits(), d1.channel_recruits(ch), d1.channel_active_slots(ch)));
                        for act in 0..4u16 {
                            assert_eq!(d0.query_ssa(ch, (ch + 1) % 5, (ch + 2) % 5, act).unwrap().to_bits(), d1.query_ssa(ch, (ch + 1) % 5, (ch + 2) % 5, act).unwrap().to_bits());
                        }
                    }
                }
            }
        }
    }
}
