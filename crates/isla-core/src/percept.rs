//! Stage 3.2 opt-in `sensory_2d` perception & appearance-driven agent (`ZERO valence_respawn`).
//!
//! 1. [`MotionCompLayer`]: global `[-1, 1]^2` integer shift estimation + compensated residual spikes.
//! 2. [`AppearanceValenceNet`]: sparse `top-k` online predictor (`SpikingBinary` primary,
//!    `SparseScalar` reference) mapping generic `4x4` binary patches to expected utility + confidence.
//! 3. [`Stage32Agent`]: closed-loop agent pairing `MotionCompLayer` + `AppearanceValenceNet` +
//!    unmodified [`SparseGraph`] (`valence_respawn` strictly absent).

use crate::graph::{GraphConfig, Mode, SparseGraph};
use crate::vision::{VISUAL_FEAT_DIM, quantize_step};
use crate::{CoreError, SensoryInput, StepInput};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const PATCH_DIM: usize = 16; const VAL_HIDDEN: usize = 64; const VAL_K: usize = 8;
const ETA_VAL: f32 = 0.65; const MAX_TRACKS: usize = 32; const CTRL_DECAY: f32 = 0.94;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotionCompOut { pub transition_valid: bool, pub shift: (i8, i8), pub raw_interior_changes: u32, pub residual_changes: u32 }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionCompLayer {
    width: u16, height: u16, has_prev: bool, prev: Vec<u8>,
    pub last_shift: (i8, i8), pub residual_onset: Vec<u16>, pub residual_offset: Vec<u16>,
}

impl MotionCompLayer {
    pub fn new(width: u16, height: u16) -> Result<Self, CoreError> {
        let n = usize::from(width) * usize::from(height);
        if width < 3 || height < 3 || n > usize::from(u16::MAX) { return Err(CoreError::InvalidDimensions { width, height }); }
        Ok(Self { width, height, has_prev: false, prev: vec![0; n], last_shift: (0, 0), residual_onset: Vec::with_capacity(n), residual_offset: Vec::with_capacity(n) })
    }
    pub fn validate(&self, frame: SensoryInput<'_>) -> Result<(), CoreError> {
        if frame.width != self.width || frame.height != self.height { return Err(CoreError::DimensionMismatch { expected: (self.width, self.height), got: (frame.width, frame.height) }); }
        if frame.cells.len() != self.prev.len() { return Err(CoreError::LengthMismatch { expected: self.prev.len(), got: frame.cells.len() }); }
        frame.cells.iter().enumerate().find(|(_, v)| **v > 1).map_or(Ok(()), |(index, &value)| Err(CoreError::NonBinaryCell { index, value }))
    }
    pub fn clear_continuity(&mut self) { self.has_prev = false; self.last_shift = (0, 0); self.residual_onset.clear(); self.residual_offset.clear(); }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> { self.validate(opening)?; self.prev.copy_from_slice(opening.cells); self.clear_continuity(); self.has_prev = true; Ok(()) }
    pub fn observe(&mut self, frame: SensoryInput<'_>, enabled: bool) -> Result<MotionCompOut, CoreError> {
        self.validate(frame)?;
        self.residual_onset.clear(); self.residual_offset.clear();
        if !self.has_prev {
            self.prev.copy_from_slice(frame.cells); self.has_prev = true; self.last_shift = (0, 0);
            return Ok(MotionCompOut { transition_valid: false, shift: (0, 0), raw_interior_changes: 0, residual_changes: 0 });
        }
        let (w, h, prev, curr) = (usize::from(self.width), usize::from(self.height), &self.prev, frame.cells);
        let mismatch = |gx: i8, gy: i8| -> u32 {
            let mut m = 0u32;
            for y in 1..(h - 1) {
                let (cy, py) = (y * w, (y as isize - gy as isize) as usize * w);
                for x in 1..(w - 1) { if curr[cy + x] != prev[py + (x as isize - gx as isize) as usize] { m += 1; } }
            }
            m
        };
        let raw = mismatch(0, 0);
        let mut best = (raw, 0u8, 0i8, 0i8);
        if enabled {
            for gy in -1i8..=1 { for gx in -1i8..=1 {
                if gx == 0 && gy == 0 { continue; }
                let c = (mismatch(gx, gy), gx.unsigned_abs() + gy.unsigned_abs(), gx, gy); if c < best { best = c; }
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AppearanceValenceNet {
    mode: Mode, w_in: Vec<f32>, w_out: Vec<f32>, vis: Vec<f32>, last_hit: Vec<u64>, hits: u64,
}

impl AppearanceValenceNet {
    pub fn new(seed: u64, mode: Mode) -> Self {
        let mut s = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        let w_in = (0..VAL_HIDDEN * PATCH_DIM).map(|_| 2.0 * splitmix_unit(&mut s) - 1.0).collect();
        Self { mode, w_in, w_out: vec![0.0; VAL_HIDDEN], vis: vec![0.0; VAL_HIDDEN], last_hit: vec![0; VAL_HIDDEN], hits: 0 }
    }
    fn encode(&self, patch: &[u8; PATCH_DIM]) -> Vec<(usize, f32)> {
        let ones: u32 = patch.iter().map(|&b| u32::from(b)).sum();
        if ones == 0 { return Vec::new(); }
        let (inv, mut best) = (1.0 / (ones as f32).sqrt(), Vec::with_capacity(VAL_K));
        let better = |a: (usize, f32), b: (usize, f32)| a.1 > b.1 || (a.1 == b.1 && a.0 < b.0);
        for j in 0..VAL_HIDDEN {
            let acc: f32 = patch.iter().enumerate().filter(|&(_, &b)| b != 0).map(|(i, _)| self.w_in[j * PATCH_DIM + i]).sum();
            let c = (j, acc * inv);
            if best.len() < VAL_K { best.push(c); } else if better(c, best[VAL_K - 1]) { best[VAL_K - 1] = c; } else { continue; }
            let mut p = best.len() - 1;
            while p > 0 && better(best[p], best[p - 1]) { best.swap(p, p - 1); p -= 1; }
        }
        for &mut (_, ref mut v) in &mut best { *v = if self.mode == Mode::SpikingBinary { 1.0 } else { sigmoid(*v) }; }
        best
    }
    pub fn predict(&self, patch: &[u8; PATCH_DIM]) -> (f32, f32, f32) {
        let act = self.encode(patch);
        if act.is_empty() { return (0.0, 0.0, 0.0); }
        let (mut sum, mut conf, mut stale, n) = (0.0f32, 0.0f32, 0.0f32, act.len() as f32);
        for &(j, v) in &act { sum += self.w_out[j] * v; conf += self.vis[j] / (self.vis[j] + 1.5); stale += self.hits.saturating_sub(self.last_hit[j]).min(24) as f32; }
        (sum.clamp(-1.0, 1.0), conf / n, stale / n)
    }
    pub fn update(&mut self, patch: &[u8; PATCH_DIM], utility: f32) -> (f32, f32, bool) {
        let ((pred, conf, _), act) = (self.predict(patch), self.encode(patch));
        if act.is_empty() { return (pred, conf, false); }
        let target = utility.clamp(-1.0, 1.0);
        let hce = pred.abs() >= 0.5 && pred * target < 0.0;
        self.hits = self.hits.saturating_add(1);
        let step = (ETA_VAL / act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1.0)) * (target - pred);
        for &(j, v) in &act {
            if hce { self.vis[j] *= 0.25; }
            self.w_out[j] = (self.w_out[j] + step * v).clamp(-1.0, 1.0); self.vis[j] = (self.vis[j] + 1.0).min(100.0); self.last_hit[j] = self.hits;
        }
        (pred, conf, hce)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage32Config {
    pub width: u16, pub height: u16, pub num_actions: u16, pub seed: u64,
    pub mode: Mode, pub use_motion_comp: bool, pub use_appearance: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage32StepOut {
    pub action: u16, pub shift: (i8, i8), pub raw_changes: u32, pub residual_changes: u32,
    pub contact_pre_pred: Option<f32>, pub high_conf_error: bool, pub edge_visits: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ShapeTrack {
    id: u32, cx2: i16, cy2: i16, min_x: u16, max_x: u16, min_y: u16, max_y: u16, area: u16,
    patch: [u8; PATCH_DIM], cells: Vec<u16>,
    act_dx: Vec<f32>, act_dy: Vec<f32>, act_cnt: Vec<f32>, blocked_hits: u16,
}

impl ShapeTrack {
    fn controllability(&self) -> f32 {
        let tot: f32 = self.act_cnt.iter().sum();
        if tot < 3.0 { return 0.0; }
        let ms: Vec<(f32, f32)> = (0..self.act_cnt.len()).filter(|&a| self.act_cnt[a] >= 1.0)
            .map(|a| (self.act_dx[a] / self.act_cnt[a], self.act_dy[a] / self.act_cnt[a])).collect();
        let mut sp = 0.0f32;
        for i in 0..ms.len() { for j in (i + 1)..ms.len() { sp = sp.max((ms[i].0 - ms[j].0).abs() + (ms[i].1 - ms[j].1).abs()); } }
        sp * (tot / (tot + 3.0))
    }
    fn contains(&self, x: u16, y: u16) -> bool { x >= self.min_x && x <= self.max_x && y >= self.min_y && y <= self.max_y }
}

struct Blob { cx2: i16, cy2: i16, min_x: u16, max_x: u16, min_y: u16, max_y: u16, area: u16, patch: [u8; PATCH_DIM], cells: Vec<u16> }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage32Agent {
    cfg: Stage32Config, mc: MotionCompLayer, graph: SparseGraph, val_net: AppearanceValenceNet,
    has_prev: bool, next_id: u32, tick: u64, rng: u64,
    on_streak: Vec<u16>, prev_owner: Vec<u32>, blocked: Vec<u8>,
    tracks: Vec<ShapeTrack>, self_id: Option<u32>,
    last_pred_dir: Option<(i32, i32)>, action_obs: Vec<u16>, rr_cursor: u16, stall: u16,
    pub respawn_triggers: u64,
}

impl Stage32Agent {
    pub fn new(cfg: Stage32Config) -> Result<Self, CoreError> {
        let (mc, n) = (MotionCompLayer::new(cfg.width, cfg.height)?, usize::from(cfg.width) * usize::from(cfg.height));
        let graph = SparseGraph::new(GraphConfig::new(VISUAL_FEAT_DIM, cfg.num_actions, cfg.seed, cfg.mode))?;
        Ok(Self {
            val_net: AppearanceValenceNet::new(cfg.seed, cfg.mode), mc, graph,
            has_prev: false, next_id: 1, tick: 0, rng: cfg.seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            on_streak: vec![0; n], prev_owner: vec![0; n], blocked: vec![0; n], tracks: Vec::new(), self_id: None,
            last_pred_dir: None, action_obs: vec![0; usize::from(cfg.num_actions)], rr_cursor: 0, stall: 0, respawn_triggers: 0, cfg,
        })
    }
    pub fn query(&self, action: u16) -> Result<Vec<f32>, CoreError> { self.graph.query_depth(action, 1).map(|q| q.step1_probs) }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string())) }

    fn reset_tracker(&mut self) {
        self.has_prev = false; self.on_streak.fill(0); self.prev_owner.fill(0); self.blocked.fill(0);
        self.tracks.clear(); self.self_id = None; self.last_pred_dir = None; self.stall = 0;
    }
    pub fn missing(&mut self) { self.mc.clear_continuity(); self.graph.missing(); self.reset_tracker(); }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        self.mc.reconnect(opening)?; self.reset_tracker();
        for (i, &c) in opening.cells.iter().enumerate() { self.on_streak[i] = u16::from(c); }
        let blobs = self.extract_blobs(opening.cells);
        self.seed_blobs(&blobs);
        self.graph.reconnect(&[0; VISUAL_FEAT_DIM])
    }
    fn seed_blobs(&mut self, blobs: &[Blob]) {
        self.tracks.clear(); self.prev_owner.fill(0);
        for b in blobs.iter().take(MAX_TRACKS) {
            let tr = self.make_track(b);
            for &i in &b.cells { self.prev_owner[usize::from(i)] = tr.id; }
            self.tracks.push(tr);
        }
        self.has_prev = true;
    }
    fn make_track(&mut self, b: &Blob) -> ShapeTrack {
        let (id, na) = (self.next_id, usize::from(self.cfg.num_actions));
        self.next_id = self.next_id.wrapping_add(1).max(1);
        ShapeTrack {
            id, cx2: b.cx2, cy2: b.cy2, min_x: b.min_x, max_x: b.max_x, min_y: b.min_y, max_y: b.max_y,
            area: b.area, patch: b.patch, cells: b.cells.clone(),
            act_dx: vec![0.0; na], act_dy: vec![0.0; na], act_cnt: vec![0.0; na], blocked_hits: 0,
        }
    }
    fn warp_state(&mut self, gx: i8, gy: i8) {
        if gx == 0 && gy == 0 { return; }
        let (w, h) = (usize::from(self.cfg.width), usize::from(self.cfg.height));
        let (mut ns, mut no, mut nb) = (vec![0u16; w * h], vec![0u32; w * h], vec![0u8; w * h]);
        for y in 0..h {
            let sy = y as isize - gy as isize; if sy < 0 || sy >= h as isize { continue; }
            for x in 0..w {
                let sx = x as isize - gx as isize; if sx < 0 || sx >= w as isize { continue; }
                let (di, si) = (y * w + x, sy as usize * w + sx as usize);
                ns[di] = self.on_streak[si]; no[di] = self.prev_owner[si]; nb[di] = self.blocked[si];
            }
        }
        self.on_streak = ns; self.prev_owner = no; self.blocked = nb;
        let (wi, hi, dx, dy) = (w as i32, h as i32, i32::from(gx), i32::from(gy));
        self.tracks.retain_mut(|t| {
            let (x0, x1, y0, y1) = (i32::from(t.min_x) + dx, i32::from(t.max_x) + dx, i32::from(t.min_y) + dy, i32::from(t.max_y) + dy);
            if x0 < 0 || y0 < 0 || x1 >= wi || y1 >= hi { return false; }
            t.min_x = x0 as u16; t.max_x = x1 as u16; t.min_y = y0 as u16; t.max_y = y1 as u16;
            t.cx2 += i16::from(gx) * 2; t.cy2 += i16::from(gy) * 2;
            for c in &mut t.cells { *c = (((usize::from(*c) / w) as i32 + dy) as usize * w + ((usize::from(*c) % w) as i32 + dx) as usize) as u16; }
            true
        });
    }

    pub fn step(&mut self, input: StepInput<'_>, learn: bool) -> Result<Stage32StepOut, CoreError> {
        self.tick += 1;
        let Some(frame) = input.frame else {
            self.missing();
            return Ok(Stage32StepOut { action: self.next_rr(), shift: (0, 0), raw_changes: 0, residual_changes: 0, contact_pre_pred: None, high_conf_error: false, edge_visits: 0 });
        };
        let mco = self.mc.observe(frame, self.cfg.use_motion_comp)?;
        self.warp_state(mco.shift.0, mco.shift.1);
        let (w, h) = (usize::from(self.cfg.width), usize::from(self.cfg.height));
        for i in 0..(w * h) {
            if frame.cells[i] == 1 { self.on_streak[i] = self.on_streak[i].saturating_add(1); } else { self.on_streak[i] = 0; self.blocked[i] = 0; }
        }
        let blobs = self.extract_blobs(frame.cells);
        if !self.has_prev {
            self.seed_blobs(&blobs);
            return Ok(Stage32StepOut { action: self.next_rr(), shift: mco.shift, raw_changes: mco.raw_interior_changes, residual_changes: mco.residual_changes, contact_pre_pred: None, high_conf_error: false, edge_visits: 0 });
        }

        let mut pairs = Vec::new();
        for (ti, tr) in self.tracks.iter().enumerate() {
            for (bi, bl) in blobs.iter().enumerate() {
                let l1 = (i32::from(tr.cx2) - i32::from(bl.cx2)).abs() + (i32::from(tr.cy2) - i32::from(bl.cy2)).abs();
                if l1 > 6 { continue; }
                let da = (i32::from(tr.area) - i32::from(bl.area)).abs();
                let mut cost = l1 + 2 * da;
                if self.self_id == Some(tr.id) && frame.cells[(i32::from(tr.cy2) / 2).clamp(0, h as i32 - 1) as usize * w + (i32::from(tr.cx2) / 2).clamp(0, w as i32 - 1) as usize] == 0 {
                    if let Some((pdx, pdy)) = self.last_pred_dir && (i32::from(bl.cx2) - (i32::from(tr.cx2) + pdx * 2)).abs() + (i32::from(bl.cy2) - (i32::from(tr.cy2) + pdy * 2)).abs() <= 1 { cost -= 4; }
                    else if input.utility != 0.0 && l1 <= 2 && da == 0 { cost -= 3; }
                }
                pairs.push((cost, ti, bi));
            }
        }
        pairs.sort_unstable();
        let (mut tu, mut bu, mut next_tr, mut next_own) = (vec![false; self.tracks.len()], vec![false; blobs.len()], Vec::new(), vec![0u32; w * h]);
        let (mut sdx2, mut sdy2, mut sda) = (0i16, 0i16, 0i32);
        for (_, ti, bi) in pairs {
            if tu[ti] || bu[bi] { continue; }
            tu[ti] = true; bu[bi] = true;
            let (mut tr, bl) = (self.tracks[ti].clone(), &blobs[bi]);
            let (dx2, dy2, da) = (bl.cx2 - tr.cx2, bl.cy2 - tr.cy2, (i32::from(bl.area) - i32::from(tr.area)).abs());
            if self.self_id == Some(tr.id) { sdx2 = dx2; sdy2 = dy2; sda = da; }
            tr.cx2 = bl.cx2; tr.cy2 = bl.cy2; tr.area = bl.area; tr.patch = bl.patch; tr.cells = bl.cells.clone();
            tr.min_x = bl.min_x; tr.max_x = bl.max_x; tr.min_y = bl.min_y; tr.max_y = bl.max_y;
            if learn && let Some(a) = input.prev_action {
                if (dx2 != 0 || dy2 != 0) && da == 0 {
                    for k in 0..tr.act_cnt.len() { tr.act_dx[k] *= CTRL_DECAY; tr.act_dy[k] *= CTRL_DECAY; tr.act_cnt[k] *= CTRL_DECAY; }
                    let ai = usize::from(a);
                    tr.act_dx[ai] += f32::from(dx2).signum(); tr.act_dy[ai] += f32::from(dy2).signum(); tr.act_cnt[ai] += 1.0;
                } else if dx2 == 0 && dy2 == 0 {
                    for k in 0..tr.act_cnt.len() { tr.act_dx[k] *= 0.999; tr.act_dy[k] *= 0.999; tr.act_cnt[k] *= 0.999; }
                }
            }
            for &c in &bl.cells { next_own[usize::from(c)] = tr.id; }
            next_tr.push(tr);
        }
        let vanished: Vec<ShapeTrack> = self.tracks.iter().enumerate().filter(|&(i, _)| !tu[i]).map(|(_, t)| t.clone()).collect();
        for (bi, bl) in blobs.iter().enumerate() {
            if !bu[bi] && next_tr.len() < MAX_TRACKS {
                let tr = self.make_track(bl);
                for &c in &bl.cells { next_own[usize::from(c)] = tr.id; }
                next_tr.push(tr);
            }
        }
        self.tracks = next_tr; self.prev_owner = next_own;
        if self.self_id.is_some_and(|id| !self.tracks.iter().any(|t| t.id == id)) { self.self_id = None; }
        let best = self.tracks.iter().map(|t| (t.id, t.controllability() * if Some(t.id) == self.self_id { 1.25 } else { 1.0 }))
            .filter(|&(_, sc)| sc >= 0.45).max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((bid, bsc)) = best && (self.self_id.is_none() || self.self_id == Some(bid) || bsc >= 0.90) { self.self_id = Some(bid); }

        let (mut contact_pre, mut hce, self_moved) = (None, false, sdx2 != 0 || sdy2 != 0);
        if let Some(st) = self.self_track().cloned() {
            for &c in &st.cells { self.blocked[usize::from(c)] = 0; }
            let (sx, sy) = (st.min_x, st.min_y);
            if learn && !self_moved && input.utility == 0.0 && let Some((pdx, pdy)) = self.last_pred_dir {
                let (bx, by) = (i32::from(sx) + pdx, i32::from(sy) + pdy);
                if bx >= 0 && by >= 0 && bx < w as i32 && by < h as i32 {
                    let bi = by as usize * w + bx as usize;
                    let oid = self.prev_owner[bi];
                    if frame.cells[bi] == 1 && oid != 0 && oid != st.id {
                        self.blocked[bi] = self.blocked[bi].saturating_add(1).min(10);
                        if let Some(t) = self.tracks.iter_mut().find(|t| t.id == oid) { t.blocked_hits = t.blocked_hits.saturating_add(1).min(10); }
                    }
                }
            }
            if input.utility != 0.0 && let Some(vt) = vanished.iter().find(|vt| vt.id != st.id && (vt.contains(sx, sy) || (i32::from(vt.cx2) - i32::from(st.cx2)).abs() + (i32::from(vt.cy2) - i32::from(st.cy2)).abs() <= 4)) {
                if self.cfg.use_appearance {
                    let (pre, _, err) = if learn { self.val_net.update(&vt.patch, input.utility) } else { let (p, c, _) = self.val_net.predict(&vt.patch); (p, c, p.abs() >= 0.5 && p * input.utility < 0.0) };
                    contact_pre = Some(pre); hce = err;
                } else { contact_pre = Some(0.0); }
            }
            self.stall = if self_moved { 0 } else { self.stall.saturating_add(1) };
        }
        let mut bits = [u8::from(sdx2 < 0), u8::from(sdx2 > 0), u8::from(sdy2 < 0), u8::from(sdy2 > 0), 0, 0];
        if let Some(st) = self.self_track() { bits[4] = ((st.cx2 + st.cy2) & 1) as u8; bits[5] = (((st.cx2 >> 1) + (st.cy2 >> 1)) & 1) as u8; }
        let clean_move = self.self_id.is_some() && self_moved && sda == 0 && (i32::from(sdx2).abs() + i32::from(sdy2).abs()) <= 2;
        if learn && clean_move && let Some(a) = input.prev_action { self.action_obs[usize::from(a)] = self.action_obs[usize::from(a)].saturating_add(1); }
        let g_out = self.graph.step(Some(&bits), if clean_move { input.prev_action } else { None }, 0.0, input.effort, learn && clean_move)?;
        Ok(Stage32StepOut { action: self.choose_action(), shift: mco.shift, raw_changes: mco.raw_interior_changes, residual_changes: mco.residual_changes, contact_pre_pred: contact_pre, high_conf_error: hce, edge_visits: g_out.edge_visits })
    }

    fn choose_action(&mut self) -> u16 {
        let na = self.cfg.num_actions;
        if self.self_id.is_none() || self.action_obs.iter().any(|&c| c < 6) || self.stall >= 4 {
            self.stall = 0; self.last_pred_dir = None;
            return if splitmix_unit(&mut self.rng) < 0.35 { (splitmix_unit(&mut self.rng) * f32::from(na)) as u16 % na } else { self.next_rr() };
        }
        let Some(st) = self.self_track() else { self.last_pred_dir = None; return self.next_rr(); };
        let (sid, sx, sy, target) = (st.id, i32::from(st.min_x), i32::from(st.min_y), self.pick_target(st));
        let dir = target.and_then(|(tx, ty)| self.bfs_dir(sid, sx, sy, tx, ty, true).or_else(|| self.bfs_dir(sid, sx, sy, tx, ty, false)));
        let (mut best_a, mut best_sc, mut best_d) = (0u16, f32::NEG_INFINITY, None);
        for a in 0..na {
            let p = self.graph.query_depth(a, 1).map_or_else(|_| vec![0.5; VISUAL_FEAT_DIM], |q| q.step1_probs);
            let (dx, dy) = (p[1] - p[0], p[3] - p[2]);
            let (qx, qy) = quantize_step(dx, dy);
            let mut sc = dir.map_or(0.0, |(wx, wy)| wx as f32 * dx + wy as f32 * dy) + 1e-4 * splitmix_unit(&mut self.rng);
            if qx != 0 || qy != 0 {
                let (nx, ny) = (sx + qx, sy + qy);
                if self.is_solid(nx, ny) { sc -= 4.0; }
                else if self.is_hazard_cell(sid, nx, ny) && target != Some((nx, ny)) { sc -= 12.0; }
            }
            if sc > best_sc { best_sc = sc; best_a = a; best_d = (qx != 0 || qy != 0).then_some((qx, qy)); }
        }
        self.last_pred_dir = best_d; best_a
    }

    fn pick_target(&self, st: &ShapeTrack) -> Option<(i32, i32)> {
        let (w, sx, sy) = (usize::from(self.cfg.width), i32::from(st.min_x), i32::from(st.min_y));
        let cands: Vec<((i32, i32), f32, f32, f32, i32)> = self.tracks.iter().filter(|t| t.id != st.id && t.blocked_hits == 0).map(|t| {
            let (v, c, stale) = if self.cfg.use_appearance { self.val_net.predict(&t.patch) } else { (0.0, 0.0, 0.0) };
            let (pt, d) = t.cells.iter().map(|&ci| { let (x, y) = ((usize::from(ci) % w) as i32, (usize::from(ci) / w) as i32); ((x, y), (x - sx).abs() + (y - sy).abs()) })
                .min_by_key(|&(_, d)| d).unwrap_or(((i32::from(t.min_x), i32::from(t.min_y)), 99));
            (pt, v, c, stale, d)
        }).collect();
        if let Some(b) = cands.iter().filter(|x| x.1 >= -0.15)
            .max_by(|a, b| (3.0 * a.1 + 0.4 * (1.0 - a.2) - 0.06 * a.4 as f32).total_cmp(&(3.0 * b.1 + 0.4 * (1.0 - b.2) - 0.06 * b.4 as f32)))
        { return Some(b.0); }
        cands.iter().max_by(|a, b| (a.1 + 0.08 * a.3 - 0.02 * a.4 as f32).total_cmp(&(b.1 + 0.08 * b.3 - 0.02 * b.4 as f32))).map(|x| x.0)
    }

    fn bfs_dir(&self, sid: u32, sx: i32, sy: i32, tx: i32, ty: i32, avoid_haz: bool) -> Option<(i32, i32)> {
        if (sx, sy) == (tx, ty) { return None; }
        let (w, h) = (usize::from(self.cfg.width), usize::from(self.cfg.height));
        let (mut dist, mut q, si) = (vec![u16::MAX; w * h], VecDeque::with_capacity(w * h), sy as usize * w + sx as usize);
        dist[ty as usize * w + tx as usize] = 0; q.push_back((tx, ty));
        while let Some((x, y)) = q.pop_front() {
            let d0 = dist[y as usize * w + x as usize]; if d0 >= dist[si] { break; }
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 { continue; }
                let ni = ny as usize * w + nx as usize;
                if dist[ni] == u16::MAX && ((nx, ny) == (sx, sy) || (!self.is_solid(nx, ny) && (!avoid_haz || !self.is_hazard_cell(sid, nx, ny)))) {
                    dist[ni] = d0 + 1; q.push_back((nx, ny));
                }
            }
        }
        let dc = dist[si]; if dc == u16::MAX { return None; }
        [(-1, 0), (1, 0), (0, -1), (0, 1)].into_iter().find(|&(dx, dy)| {
            let (nx, ny) = (sx + dx, sy + dy);
            nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 && dist[ny as usize * w + nx as usize] < dc
        })
    }

    fn is_solid(&self, x: i32, y: i32) -> bool {
        let (w, h) = (i32::from(self.cfg.width), i32::from(self.cfg.height));
        x < 0 || y < 0 || x >= w || y >= h || self.blocked[y as usize * w as usize + x as usize] >= 1
    }
    fn is_hazard_cell(&self, sid: u32, x: i32, y: i32) -> bool {
        if !self.cfg.use_appearance { return false; }
        let (w, h) = (i32::from(self.cfg.width), i32::from(self.cfg.height));
        if x < 0 || y < 0 || x >= w || y >= h { return false; }
        let oid = self.prev_owner[y as usize * w as usize + x as usize];
        oid != 0 && oid != sid && self.tracks.iter().any(|t| t.id == oid && self.val_net.predict(&t.patch).0 < -0.15)
    }
    fn self_track(&self) -> Option<&ShapeTrack> { self.self_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) }
    fn next_rr(&mut self) -> u16 { let a = self.rr_cursor; self.rr_cursor = (self.rr_cursor + 1) % self.cfg.num_actions; a }

    fn extract_blobs(&self, cells: &[u8]) -> Vec<Blob> {
        let (w, h) = (usize::from(self.cfg.width), usize::from(self.cfg.height));
        let (n, mut seed) = (w * h, vec![0u32; w * h]);
        for i in 0..n {
            if cells[i] == 0 { continue; }
            if self.on_streak[i] >= 2 { seed[i] = self.prev_owner[i]; continue; }
            let (x, y) = (i % w, i / w);
            seed[i] = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)]
                .into_iter().flatten().filter(|&ni| cells[ni] == 0 && self.prev_owner[ni] != 0).map(|ni| self.prev_owner[ni]).min().unwrap_or(0);
        }
        let (mut seen, mut stack, mut out) = (vec![false; n], Vec::with_capacity(32), Vec::new());
        for s in 0..n {
            if cells[s] == 0 || seen[s] { continue; }
            let own = seed[s]; seen[s] = true; stack.push(s);
            let (mut sx, mut sy, mut pix, mut x0, mut x1, mut y0, mut y1) = (0u32, 0u32, Vec::new(), w as u16, 0u16, h as u16, 0u16);
            while let Some(i) = stack.pop() {
                let (x, y) = (i % w, i / w); sx += x as u32; sy += y as u32;
                x0 = x0.min(x as u16); x1 = x1.max(x as u16); y0 = y0.min(y as u16); y1 = y1.max(y as u16); pix.push(i as u16);
                for ni in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
                    if cells[ni] == 1 && !seen[ni] && seed[ni] == own { seen[ni] = true; stack.push(ni); }
                }
            }
            let mut patch = [0u8; PATCH_DIM];
            for &c in &pix { let (rx, ry) = ((usize::from(c) % w) - usize::from(x0), (usize::from(c) / w) - usize::from(y0)); if rx < 4 && ry < 4 { patch[ry * 4 + rx] = 1; } }
            let a = pix.len() as u32;
            out.push(Blob { cx2: ((sx * 2 + a / 2) / a) as i16, cy2: ((sy * 2 + a / 2) / a) as i16, min_x: x0, max_x: x1, min_y: y0, max_y: y1, area: a as u16, patch, cells: pix });
        }
        out
    }
}

#[inline] fn sigmoid(x: f32) -> f32 { if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) } }
fn splitmix_unit(s: &mut u64) -> f32 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (*s ^ (*s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 16_777_216.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test] fn motion_comp_recovers_shift_and_zeroes_static_residual() {
        let (mut f0, mut f1) = (vec![0u8; 96], vec![0u8; 96]);
        for (x, y) in [(3, 3), (4, 3), (5, 3), (8, 4), (8, 5)] { f0[y * 12 + x] = 1; f1[(y + 1) * 12 + (x - 1)] = 1; }
        let mut mc = MotionCompLayer::new(12, 8).unwrap(); mc.reconnect(SensoryInput::new(12, 8, &f0)).unwrap();
        let o = mc.observe(SensoryInput::new(12, 8, &f1), true).unwrap();
        assert_eq!((o.shift, o.residual_changes), ((-1, 1), 0)); assert!(o.raw_interior_changes >= 8);
    }
    #[test] fn appearance_net_separates_equal_area_shapes_and_retracts_reversal() {
        let (mut hbar, mut vbar) = ([0u8; 16], [0u8; 16]); hbar[0] = 1; hbar[1] = 1; vbar[0] = 1; vbar[4] = 1;
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut net = AppearanceValenceNet::new(3840, mode);
            for _ in 0..4 { net.update(&hbar, 1.0); net.update(&vbar, -1.0); }
            assert!(net.predict(&hbar).0 > 0.6 && net.predict(&vbar).0 < -0.6 && net.update(&hbar, -1.0).2);
            net.update(&hbar, -1.0); assert!(net.predict(&hbar).0 < -0.3);
        }
    }
    #[test] fn stage32_agent_query_is_read_only_and_checkpoint_exact() {
        let cfg = Stage32Config { width: 12, height: 8, num_actions: 4, seed: 3840, mode: Mode::SpikingBinary, use_motion_comp: true, use_appearance: true };
        let (mut a, mut f) = (Stage32Agent::new(cfg).unwrap(), vec![0u8; 96]);
        f[3 * 12 + 3] = 1; f[5 * 12 + 7] = 1; f[5 * 12 + 8] = 1; a.reconnect(SensoryInput::new(12, 8, &f)).unwrap();
        let snap = a.save_bytes().unwrap(); for c in 0..4 { let _ = a.query(c).unwrap(); } assert_eq!(a.save_bytes().unwrap(), snap);
        let mut b = Stage32Agent::load_bytes(&snap).unwrap();
        for t in 0..16usize {
            let inp = StepInput { frame: (t != 7).then_some(SensoryInput::new(12, 8, &f)), prev_action: (t != 8).then_some((t % 4) as u16), utility: 0.0, effort: 0.001 };
            assert_eq!(a.step(inp, true).unwrap(), b.step(inp, true).unwrap());
        }
        assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());
    }
}
