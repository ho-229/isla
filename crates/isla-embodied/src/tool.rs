//! Anonymous 2D conditional-contact indirect tool tracking ([`ContactToolTracker`]).
//! Zero object IDs or labels; reuses `isla_core::authority::AuthorityGate` and `DisjointReadout`.

use crate::SensoryInput;
use isla_core::CoreError;
use isla_core::authority::AuthorityGate;
use isla_core::graph::Mode;
use isla_core::ops::{DisjointReadout, check_bin};
use serde::{Deserialize, Serialize};

const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
#[inline] fn dir_to_5(dx: i32, dy: i32) -> usize { match (dx, dy) { (-1, 0) => 0, (1, 0) => 1, (0, -1) => 2, (0, 1) => 3, _ => 4 } }
fn default_true_s() -> bool { true }

/// Anonymous 2D conditional-contact indirect tool tracker with causal detachability & rigid-follow falsification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactToolTracker {
    width: u16, height: u16, num_actions: u16, tick: u64, action_updates: u64, has_prev: bool,
    #[serde(default = "default_true_s")] use_detach_gate: bool,
    prev: Vec<u8>, auto_moved: Vec<u8>, detached: Vec<u8>, belief: Vec<f32>, prev_self: Option<(i32, i32)>,
    contact_net: DisjointReadout, pub gate: AuthorityGate,
}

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
