//! Explicit pluggable 2D isotropic visual/physical prior frontend (`sensory_2d`).
//!
//! Declared priors (strictly domain-agnostic within 2D binary retinas):
//! 1. M/P transient vs sustained splitting (`on_streak < 24` vs `>= 24`) to prevent moving
//!    bodies from fusing with long-lived static background on contact.
//! 2. Isotropic 4-connected contour grouping and nearest-neighbor cross-frame continuity.
//! 3. Simultaneous 1-vanish / 1-spawn tentative valence correspondence (ablatable via
//!    `valence_respawn = false`).
//! 4. Local recency heat map for detouring when a direct 2D step is blocked.
//!
//! Zero 1D paddle assumptions, zero bounce/collision equations, zero object/referee labels.

use crate::SensoryInput;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const VISUAL_FEAT_DIM: usize = 20;
const SUSTAINED_AGE: u16 = 24;
const MAX_TRACKS: usize = 24;
const MATCH_MAX_L1_2X: i32 = 6; // 3 full retina cells
const CTRL_DECAY: f32 = 0.94;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub id: u32,
    /// Twice-scaled centroid `(2*x, 2*y)` giving half-cell resolution on multi-pixel contours.
    pub cx2: i16,
    pub cy2: i16,
    pub min_x: u16,
    pub max_x: u16,
    pub min_y: u16,
    pub max_y: u16,
    pub area: u16,
    pub sustained: bool,
    pub vx2: i16,
    pub vy2: i16,
    pub motion_ema: f32,
    pub total_moves: u32,
    pub age: u32,
    pub act_dx: Vec<f32>,
    pub act_dy: Vec<f32>,
    pub act_cnt: Vec<f32>,
    pub valence: f32,
    pub blocked_hits: u16,
}

impl Track {
    fn controllability(&self) -> f32 {
        let total: f32 = self.act_cnt.iter().sum();
        if total < 2.0 { return 0.0; }
        let mut means = Vec::new();
        for a in 0..self.act_cnt.len() {
            if self.act_cnt[a] >= 1.0 {
                means.push((self.act_dx[a] / self.act_cnt[a], self.act_dy[a] / self.act_cnt[a]));
            }
        }
        if means.len() < 2 { return 0.0; }
        let mut spread = 0.0f32;
        for i in 0..means.len() {
            for j in (i + 1)..means.len() {
                let d = (means[i].0 - means[j].0).abs() + (means[i].1 - means[j].1).abs();
                if d > spread { spread = d; }
            }
        }
        spread * (total / (total + 4.0))
    }

    fn box_l1_cells(&self, other: &Self) -> i32 {
        let dx = if self.max_x < other.min_x { i32::from(other.min_x - self.max_x) }
                 else if other.max_x < self.min_x { i32::from(self.min_x - other.max_x) } else { 0 };
        let dy = if self.max_y < other.min_y { i32::from(other.min_y - self.max_y) }
                 else if other.max_y < self.min_y { i32::from(self.min_y - other.max_y) } else { 0 };
        dx + dy
    }

    fn contains_cell(&self, x: i32, y: i32) -> bool {
        x >= i32::from(self.min_x) && x <= i32::from(self.max_x)
            && y >= i32::from(self.min_y) && y <= i32::from(self.max_y)
    }
}

struct Blob {
    cx2: i16, cy2: i16, min_x: u16, max_x: u16, min_y: u16, max_y: u16, area: u16, sustained: bool,
}

/// Summary emitted on each observed frame to feed the domain-agnostic [`crate::graph::SparseGraph`].
#[derive(Clone, Copy, Debug)]
pub struct VisionStep {
    pub bits: [u8; VISUAL_FEAT_DIM],
    pub self_moved: bool,
    pub clean_self_move: bool,
    pub self_found: bool,
    pub controllability: f32,
}

/// Persistent isotropic 2D visual tracker state owned by [`crate::Agent`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualFrontend {
    width: u16,
    height: u16,
    num_actions: u16,
    valence_respawn: bool,
    has_prev: bool,
    next_id: u32,
    on_streak: Vec<u16>,
    tracks: Vec<Track>,
    self_id: Option<u32>,
    self_ctrl: f32,
    focus_id: Option<u32>,
    last_pred_dir: Option<(i32, i32)>,
}

impl VisualFrontend {
    pub fn new(width: u16, height: u16, num_actions: u16, valence_respawn: bool) -> Self {
        let n = usize::from(width) * usize::from(height);
        Self {
            width, height, num_actions, valence_respawn,
            has_prev: false, next_id: 1, on_streak: vec![0; n],
            tracks: Vec::new(), self_id: None, self_ctrl: 0.0, focus_id: None, last_pred_dir: None,
        }
    }

    pub fn self_found(&self) -> bool { self.self_id.is_some() }
    pub fn controllability(&self) -> f32 { self.self_ctrl }
    pub fn trying_to_move(&self) -> bool { self.last_pred_dir.is_some() }
    pub fn set_last_pred_dir(&mut self, dir: Option<(i32, i32)>) { self.last_pred_dir = dir; }

    pub fn clear_continuity(&mut self) {
        self.has_prev = false;
        self.on_streak.fill(0);
        self.tracks.clear();
        self.self_id = None;
        self.self_ctrl = 0.0;
        self.focus_id = None;
        self.last_pred_dir = None;
    }

    pub fn reconnect(&mut self, opening: SensoryInput<'_>) {
        self.clear_continuity();
        for (i, &c) in opening.cells.iter().enumerate() {
            self.on_streak[i] = u16::from(c);
        }
        let blobs = self.extract_blobs(opening.cells);
        for b in blobs.into_iter().take(MAX_TRACKS) {
            let tr = self.make_track(b); self.tracks.push(tr);
        }
        self.has_prev = true;
    }

    /// Update anonymous 2D contours, online controllability, obstacle bumps, and utility valence.
    pub fn observe(
        &mut self,
        frame: SensoryInput<'_>,
        prev_action: Option<u16>,
        utility: f32,
        learn: bool,
    ) -> VisionStep {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        for i in 0..(w * h) {
            self.on_streak[i] = if frame.cells[i] == 1 { self.on_streak[i].saturating_add(1) } else { 0 };
        }
        let blobs = self.extract_blobs(frame.cells);
        if !self.has_prev {
            self.tracks.clear();
            for b in blobs.into_iter().take(MAX_TRACKS) {
                let tr = self.make_track(b); self.tracks.push(tr);
            }
            self.has_prev = true;
            return VisionStep { bits: self.encode_bits(0, 0), self_moved: false, clean_self_move: false, self_found: false, controllability: 0.0 };
        }

        // Greedy nearest-neighbor matching minimizing L1_2x + 2 * |delta_area|.
        let mut pairs: Vec<(i32, usize, usize)> = Vec::new();
        for (ti, tr) in self.tracks.iter().enumerate() {
            for (bi, bl) in blobs.iter().enumerate() {
                let l1 = (i32::from(tr.cx2) - i32::from(bl.cx2)).abs() + (i32::from(tr.cy2) - i32::from(bl.cy2)).abs();
                if l1 <= MATCH_MAX_L1_2X {
                    let da = (i32::from(tr.area) - i32::from(bl.area)).abs();
                    let mut cost = l1 + 2 * da;
                    // Efference-predicted self-continuity: if self stepped onto an occupied cell and its
                    // previous cell cleared, keep self attached rather than letting the replaced object steal it.
                    if self.self_id == Some(tr.id) && let Some((pdx, pdy)) = self.last_pred_dir {
                        let ex2 = i32::from(tr.cx2) + pdx * 2;
                        let ey2 = i32::from(tr.cy2) + pdy * 2;
                        let ox = (i32::from(tr.cx2) / 2).clamp(0, w as i32 - 1) as usize;
                        let oy = (i32::from(tr.cy2) / 2).clamp(0, h as i32 - 1) as usize;
                        if frame.cells[oy * w + ox] == 0 && (i32::from(bl.cx2) - ex2).abs() + (i32::from(bl.cy2) - ey2).abs() <= 1 {
                            cost -= 4;
                        }
                    }
                    pairs.push((cost, ti, bi));
                }
            }
        }
        pairs.sort_by_key(|&(cost, ti, bi)| (cost, ti, bi));

        let (mut t_used, mut b_used) = (vec![false; self.tracks.len()], vec![false; blobs.len()]);
        let mut next_tracks: Vec<Track> = Vec::with_capacity(blobs.len().min(MAX_TRACKS));
        let (mut self_dx2, mut self_dy2, mut self_da) = (0i16, 0i16, 0i32);

        for (_, ti, bi) in pairs {
            if t_used[ti] || b_used[bi] { continue; }
            t_used[ti] = true;
            b_used[bi] = true;
            let mut tr = self.tracks[ti].clone();
            let bl = &blobs[bi];
            let dx2 = bl.cx2 - tr.cx2;
            let dy2 = bl.cy2 - tr.cy2;
            let da = (i32::from(bl.area) - i32::from(tr.area)).abs();
            let moved = dx2 != 0 || dy2 != 0;
            if self.self_id == Some(tr.id) {
                self_dx2 = dx2; self_dy2 = dy2; self_da = da;
            }
            tr.cx2 = bl.cx2; tr.cy2 = bl.cy2;
            tr.min_x = bl.min_x; tr.max_x = bl.max_x; tr.min_y = bl.min_y; tr.max_y = bl.max_y;
            tr.area = bl.area; tr.sustained = bl.sustained;
            tr.vx2 = dx2; tr.vy2 = dy2;
            tr.motion_ema = tr.motion_ema * 0.90 + if moved { 0.10 } else { 0.0 };
            if moved && da < 2 { tr.total_moves = tr.total_moves.saturating_add(1); }
            tr.age = tr.age.saturating_add(1);
            if learn && moved && da < 2 && let Some(a) = prev_action {
                let ai = usize::from(a);
                for k in 0..tr.act_cnt.len() {
                    tr.act_dx[k] *= CTRL_DECAY; tr.act_dy[k] *= CTRL_DECAY; tr.act_cnt[k] *= CTRL_DECAY;
                }
                tr.act_dx[ai] += f32::from(dx2).signum();
                tr.act_dy[ai] += f32::from(dy2).signum();
                tr.act_cnt[ai] += 1.0;
            }
            next_tracks.push(tr);
        }

        let vanished: Vec<Track> = self.tracks.iter().enumerate().filter(|&(i, _)| !t_used[i]).map(|(_, t)| t.clone()).collect();
        let mut spawned_indices = Vec::new();
        for (bi, bl) in blobs.into_iter().enumerate() {
            if !b_used[bi] && next_tracks.len() < MAX_TRACKS {
                spawned_indices.push(next_tracks.len());
                next_tracks.push(self.make_track(bl));
            }
        }
        self.tracks = next_tracks;

        // Update online self discovery (purely from action-contingent 2D displacement).
        let cur_self = self.self_id;
        let cur_alive = cur_self.is_some_and(|id| self.tracks.iter().any(|t| t.id == id));
        if !cur_alive { self.self_id = None; self.self_ctrl = 0.0; }
        let mut best: Option<(u32, f32)> = None;
        for tr in &self.tracks {
            let mut sc = tr.controllability();
            if Some(tr.id) == self.self_id { sc *= 1.25; }
            if sc >= 0.45 && best.is_none_or(|(_, bs)| sc > bs) {
                best = Some((tr.id, sc));
            }
        }
        if let Some((bid, bsc)) = best {
            // Keep existing self through temporary polarity/rotation reversal unless rival is very strong.
            if self.self_id.is_none() || self.self_id == Some(bid) || bsc >= 0.90 {
                self.self_id = Some(bid);
                self.self_ctrl = self.tracks.iter().find(|t| t.id == bid).map_or(0.0, Track::controllability);
            }
        }

        // Learned solid obstacle bumps (no sustained delay) and utility valence attribution.
        if let Some(self_tr) = self.self_track().cloned() {
            let (sx, sy) = (usize::from(self_tr.cx2.max(0) as u16 / 2).min(w - 1), usize::from(self_tr.cy2.max(0) as u16 / 2).min(h - 1));

            if learn && self_dx2 == 0 && self_dy2 == 0 && utility == 0.0 && let Some((pdx, pdy)) = self.last_pred_dir {
                let (bx, by) = (
                    if pdx > 0 { i32::from(self_tr.max_x) + 1 } else if pdx < 0 { i32::from(self_tr.min_x) - 1 } else { sx as i32 },
                    if pdy > 0 { i32::from(self_tr.max_y) + 1 } else if pdy < 0 { i32::from(self_tr.min_y) - 1 } else { sy as i32 },
                );
                for tr in &mut self.tracks {
                    if tr.id != self_tr.id && tr.motion_ema < 0.05 && tr.valence <= 0.0 && tr.contains_cell(bx, by) {
                        tr.blocked_hits = tr.blocked_hits.saturating_add(1).min(10);
                    }
                }
            }

            if learn && utility != 0.0 {
                let sign = utility.signum();
                let vanished_near = vanished.iter().any(|vt| vt.id != self_tr.id && vt.box_l1_cells(&self_tr) <= 2);
                if vanished_near && self.valence_respawn && spawned_indices.len() == 1 {
                    let si = spawned_indices[0];
                    if self.tracks[si].id != self_tr.id {
                        self.tracks[si].valence = 0.6 * sign;
                    }
                } else if !vanished_near {
                    let radius = if utility > 0.0 { 4 } else { 2 };
                    if let Some((ni, _)) = self.tracks.iter().enumerate()
                        .filter(|(_, t)| t.id != self_tr.id && t.box_l1_cells(&self_tr) <= radius)
                        .min_by_key(|(_, t)| t.box_l1_cells(&self_tr))
                    {
                        self.tracks[ni].valence = (self.tracks[ni].valence * 0.5 + 0.5 * sign).clamp(-1.0, 1.0);
                    }
                }
            }
        }

        // Select active focus track (exclude learned solid obstacles & learned hazards).
        self.focus_id = self.pick_focus();
        let self_moved = self_dx2 != 0 || self_dy2 != 0;
        let clean_self_move = self.self_id.is_some() && self_moved && self_da < 2
            && (i32::from(self_dx2).abs() + i32::from(self_dy2).abs()) <= 4;
        VisionStep {
            bits: self.encode_bits(self_dx2, self_dy2),
            self_moved,
            clean_self_move,
            self_found: self.self_id.is_some(),
            controllability: self.self_ctrl,
        }
    }

    /// Score a candidate action's predicted 2D motion `(dx_hat, dy_hat)` against the active focus,
    /// using an isotropic 2D wavefront ONLY over agent-learned passable cells when the direct step is blocked.
    pub fn score_motion(&self, dx_hat: f32, dy_hat: f32) -> f32 {
        let Some(st) = self.self_track() else { return 0.0; };
        let Some(ft) = self.focus_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) else {
            return 0.0;
        };
        let (tx, ty) = (f32::from(ft.cx2 - st.cx2), f32::from(ft.cy2 - st.cy2));
        let dir_x = if tx.abs() >= 2.0 { tx.signum() as i32 } else { 0 };
        let dir_y = if ty.abs() >= 2.0 { ty.signum() as i32 } else { 0 };
        let blocked_direct = (dir_x != 0 && self.is_blocked_or_hazard(st, dir_x, 0))
            || (dir_y != 0 && self.is_blocked_or_hazard(st, 0, dir_y));

        let (sx_u, sy_u) = if blocked_direct && let Some((wx, wy)) = self.wavefront_dir(st, ft) {
            (wx as f32, wy as f32)
        } else {
            (if tx.abs() >= 1.0 { tx.signum() } else { 0.0 }, if ty.abs() >= 1.0 { ty.signum() } else { 0.0 })
        };
        let mut score = sx_u * dx_hat + sy_u * dy_hat - 0.03 * (dx_hat.abs() + dy_hat.abs());

        let (step_x, step_y) = quantize_step(dx_hat, dy_hat);
        if step_x != 0 || step_y != 0 {
            let (nx, ny) = self.neighbor_cell(st, step_x, step_y);
            if self.is_oob_or_solid(st.id, nx, ny) { score -= 3.0; }
            if self.is_hazard(st.id, nx, ny) { score -= 10.0; }
        }
        score
    }

    fn wavefront_dir(&self, st: &Track, ft: &Track) -> Option<(i32, i32)> {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let (sx, sy) = ((i32::from(st.cx2) / 2).clamp(0, w as i32 - 1), (i32::from(st.cy2) / 2).clamp(0, h as i32 - 1));
        let (fx, fy) = ((i32::from(ft.cx2) / 2).clamp(0, w as i32 - 1), (i32::from(ft.cy2) / 2).clamp(0, h as i32 - 1));
        if (sx, sy) == (fx, fy) { return None; }
        let mut dist = vec![u16::MAX; w * h];
        let mut q = VecDeque::with_capacity(w * h);
        let fi = fy as usize * w + fx as usize;
        dist[fi] = 0;
        q.push_back((fx, fy));
        let si = sy as usize * w + sx as usize;
        while let Some((x, y)) = q.pop_front() {
            let d0 = dist[y as usize * w + x as usize];
            if d0 >= dist[si] { break; }
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 { continue; }
                let ni = ny as usize * w + nx as usize;
                if dist[ni] != u16::MAX { continue; }
                if (nx, ny) != (sx, sy) && (self.is_oob_or_solid(st.id, nx, ny) || self.is_hazard(st.id, nx, ny)) {
                    continue;
                }
                dist[ni] = d0 + 1;
                q.push_back((nx, ny));
            }
        }
        let d_cur = dist[si];
        if d_cur == u16::MAX { return None; }
        let mut best: Option<((i32, i32), u16)> = None;
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let (nx, ny) = (sx + dx, sy + dy);
            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 { continue; }
            let nd = dist[ny as usize * w + nx as usize];
            if nd < d_cur && best.is_none_or(|(_, bd)| nd < bd) { best = Some(((dx, dy), nd)); }
        }
        best.map(|(dir, _)| dir)
    }

    fn self_track(&self) -> Option<&Track> {
        self.self_id.and_then(|id| self.tracks.iter().find(|t| t.id == id))
    }

    fn pick_focus(&self) -> Option<u32> {
        let st = self.self_track()?;
        let mut best: Option<(u32, f32)> = None;
        for tr in &self.tracks {
            if tr.id == st.id { continue; }
            if tr.blocked_hits >= 1 && tr.valence <= 0.0 { continue; }
            if tr.valence < -0.15 { continue; }
            let dist = ((i32::from(tr.cx2) - i32::from(st.cx2)).abs() + (i32::from(tr.cy2) - i32::from(st.cy2)).abs()) as f32;
            let ever_moved = if tr.total_moves >= 1 { 3.0 } else { 0.0 };
            let sc = 4.0 * tr.valence + ever_moved + 2.5 * tr.motion_ema - 0.04 * dist;
            if best.is_none_or(|(_, bs)| sc > bs) { best = Some((tr.id, sc)); }
        }
        best.map(|(id, _)| id)
    }

    fn neighbor_cell(&self, st: &Track, dx: i32, dy: i32) -> (i32, i32) {
        let cx = i32::from(st.cx2) / 2;
        let cy = i32::from(st.cy2) / 2;
        let nx = if dx > 0 { i32::from(st.max_x) + 1 } else if dx < 0 { i32::from(st.min_x) - 1 } else { cx };
        let ny = if dy > 0 { i32::from(st.max_y) + 1 } else if dy < 0 { i32::from(st.min_y) - 1 } else { cy };
        (nx, ny)
    }

    fn is_oob_or_solid(&self, self_id: u32, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || x >= i32::from(self.width) || y >= i32::from(self.height) { return true; }
        self.tracks.iter().any(|t| t.id != self_id && t.blocked_hits >= 1 && t.valence <= 0.0 && t.contains_cell(x, y))
    }

    fn is_hazard(&self, self_id: u32, x: i32, y: i32) -> bool {
        self.tracks.iter().any(|t| t.id != self_id && t.valence < -0.15 && t.contains_cell(x, y))
    }

    fn is_blocked_or_hazard(&self, st: &Track, dx: i32, dy: i32) -> bool {
        let (nx, ny) = self.neighbor_cell(st, dx, dy);
        self.is_oob_or_solid(st.id, nx, ny) || self.is_hazard(st.id, nx, ny)
    }

    fn encode_bits(&self, dx2: i16, dy2: i16) -> [u8; VISUAL_FEAT_DIM] {
        let mut b = [0u8; VISUAL_FEAT_DIM];
        b[0] = u8::from(dx2 < 0);
        b[1] = u8::from(dx2 > 0);
        b[2] = u8::from(dy2 < 0);
        b[3] = u8::from(dy2 > 0);
        if let Some(st) = self.self_track() {
            if let Some(ft) = self.focus_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) {
                let (rx, ry) = (ft.cx2 - st.cx2, ft.cy2 - st.cy2);
                b[4] = u8::from(rx < 0);
                b[5] = u8::from(rx > 0);
                b[6] = u8::from(ry < 0);
                b[7] = u8::from(ry > 0);
                b[8] = u8::from(rx.abs() <= 2);
                b[9] = u8::from(ry.abs() <= 2);
                b[10] = u8::from(ft.vx2 < 0);
                b[11] = u8::from(ft.vx2 > 0);
                b[12] = u8::from(ft.vy2 < 0);
                b[13] = u8::from(ft.vy2 > 0);
            }
            for (k, (dx, dy)) in [(-1, 0), (1, 0), (0, -1), (0, 1)].into_iter().enumerate() {
                let (nx, ny) = self.neighbor_cell(st, dx, dy);
                b[14 + k] = u8::from(self.is_oob_or_solid(st.id, nx, ny));
            }
            // 2-bit isotropic grid parity (toggles on every ±1 half-cell and ±2 full-cell shift)
            // so straight-line movement is never falsely collapsed by adjacent duplicate merging.
            b[18] = ((st.cx2 + st.cy2) & 1) as u8;
            b[19] = (((st.cx2 >> 1) + (st.cy2 >> 1)) & 1) as u8;
        }
        b
    }

    fn make_track(&mut self, b: Blob) -> Track {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let a = usize::from(self.num_actions);
        Track {
            id, cx2: b.cx2, cy2: b.cy2, min_x: b.min_x, max_x: b.max_x, min_y: b.min_y, max_y: b.max_y,
            area: b.area, sustained: b.sustained, vx2: 0, vy2: 0, motion_ema: 0.0, total_moves: 0, age: 1,
            act_dx: vec![0.0; a], act_dy: vec![0.0; a], act_cnt: vec![0.0; a], valence: 0.0, blocked_hits: 0,
        }
    }

    fn extract_blobs(&self, cells: &[u8]) -> Vec<Blob> {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let mut seen = vec![false; w * h];
        let mut stack = Vec::with_capacity(32);
        let mut out = Vec::new();
        for start in 0..(w * h) {
            if cells[start] == 0 || seen[start] { continue; }
            let sust = self.on_streak[start] >= SUSTAINED_AGE;
            seen[start] = true;
            stack.push(start);
            let (mut sx, mut sy, mut area) = (0u32, 0u32, 0u32);
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (w as u16, 0u16, h as u16, 0u16);
            while let Some(idx) = stack.pop() {
                let (x, y) = (idx % w, idx / w);
                sx += x as u32; sy += y as u32; area += 1;
                let (xu, yu) = (x as u16, y as u16);
                min_x = min_x.min(xu); max_x = max_x.max(xu); min_y = min_y.min(yu); max_y = max_y.max(yu);
                if x > 0 { let ni = idx - 1; if cells[ni] == 1 && !seen[ni] && (self.on_streak[ni] >= SUSTAINED_AGE) == sust { seen[ni] = true; stack.push(ni); } }
                if x + 1 < w { let ni = idx + 1; if cells[ni] == 1 && !seen[ni] && (self.on_streak[ni] >= SUSTAINED_AGE) == sust { seen[ni] = true; stack.push(ni); } }
                if y > 0 { let ni = idx - w; if cells[ni] == 1 && !seen[ni] && (self.on_streak[ni] >= SUSTAINED_AGE) == sust { seen[ni] = true; stack.push(ni); } }
                if y + 1 < h { let ni = idx + w; if cells[ni] == 1 && !seen[ni] && (self.on_streak[ni] >= SUSTAINED_AGE) == sust { seen[ni] = true; stack.push(ni); } }
            }
            out.push(Blob {
                cx2: ((sx * 2 + area / 2) / area) as i16,
                cy2: ((sy * 2 + area / 2) / area) as i16,
                min_x, max_x, min_y, max_y, area: area as u16, sustained: sust,
            });
        }
        out
    }
}

pub fn quantize_step(dx_hat: f32, dy_hat: f32) -> (i32, i32) {
    if dx_hat.abs() >= dy_hat.abs() {
        if dx_hat.abs() >= 0.35 { (dx_hat.signum() as i32, 0) } else { (0, 0) }
    } else if dy_hat.abs() >= 0.35 {
        (0, dy_hat.signum() as i32)
    } else {
        (0, 0)
    }
}
