//! Explicit pluggable 2D isotropic visual/physical prior frontend (`sensory_2d`).
//!
//! Declared priors (strictly domain-agnostic within 2D binary retinas):
//! 1. Pixel-owner transport + residual birth (`prev_owner`): continuing pixels retain identity,
//!    newly lit pixels adjacent to a vanished pixel inherit its owner (1-cell motion transport),
//!    and new pixels beside unmoving/1-px contours spawn as independent residuals.
//! 2. Isotropic 4-connected contour grouping, nearest-neighbor continuity, and smooth 2D velocity EMA.
//! 3. Centroid-absorption tentative valence correspondence (`valence_respawn`, ablatable).
//! 4. Per-pixel learned solid obstacle memory (`blocked_cells`) and local wavefront BFS detouring
//!    over ONLY agent-learned passable cells.
//!
//! Zero 1D paddle assumptions, zero bounce/collision equations, zero object/referee labels.

use crate::SensoryInput;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Pure proprioceptive body motion + 2-bit isotropic grid parity:
/// `[dx<0, dx>0, dy<0, dy>0, (cx2+cy2)&1, ((cx2>>1)+(cy2>>1))&1]`.
pub const VISUAL_FEAT_DIM: usize = 6;
const MAX_TRACKS: usize = 24;
const MATCH_MAX_L1_2X: i32 = 6;
const CTRL_DECAY: f32 = 0.94;
const VEL_LEAD_TICKS: f32 = 6.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub id: u32,
    pub cx2: i16, pub cy2: i16,
    pub min_x: u16, pub max_x: u16, pub min_y: u16, pub max_y: u16, pub area: u16,
    pub vx2: i16, pub vy2: i16, pub vx_ema: f32, pub vy_ema: f32,
    pub motion_ema: f32, pub total_moves: u32, pub age: u32,
    pub act_dx: Vec<f32>, pub act_dy: Vec<f32>, pub act_cnt: Vec<f32>,
    pub valence: f32, pub blocked_hits: u16,
}

impl Track {
    fn controllability(&self) -> f32 {
        let total: f32 = self.act_cnt.iter().sum();
        if total < 4.0 { return 0.0; }
        let means: Vec<(f32, f32)> = (0..self.act_cnt.len())
            .filter(|&a| self.act_cnt[a] >= 1.0)
            .map(|a| (self.act_dx[a] / self.act_cnt[a], self.act_dy[a] / self.act_cnt[a]))
            .collect();
        if means.len() < 2 { return 0.0; }
        let mut spread = 0.0f32;
        for i in 0..means.len() {
            for j in (i + 1)..means.len() {
                spread = spread.max((means[i].0 - means[j].0).abs() + (means[i].1 - means[j].1).abs());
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
}

struct Blob {
    cx2: i16, cy2: i16, min_x: u16, max_x: u16, min_y: u16, max_y: u16, area: u16, cells: Vec<u16>,
}

/// Summary emitted on each observed frame to feed the domain-agnostic [`crate::graph::SparseGraph`].
#[derive(Clone, Copy, Debug)]
pub struct VisionStep {
    pub bits: [u8; VISUAL_FEAT_DIM],
    pub self_moved: bool,
    pub clean_self_move: bool,
    pub unobstructed_stay: bool,
    pub self_found: bool,
    pub controllability: f32,
}

/// Persistent isotropic 2D visual tracker state owned by [`crate::Agent`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualFrontend {
    width: u16, height: u16, num_actions: u16, valence_respawn: bool,
    has_prev: bool, next_id: u32,
    on_streak: Vec<u16>, prev_owner: Vec<u32>, blocked_cells: Vec<u8>,
    tracks: Vec<Track>,
    self_id: Option<u32>, self_ctrl: f32,
    ever_moved_x: bool, ever_moved_y: bool,
    focus_id: Option<u32>, focus_cell: Option<(i16, i16)>,
    last_pred_dir: Option<(i32, i32)>,
}

impl VisualFrontend {
    pub fn new(width: u16, height: u16, num_actions: u16, valence_respawn: bool) -> Self {
        let n = usize::from(width) * usize::from(height);
        Self {
            width, height, num_actions, valence_respawn, has_prev: false, next_id: 1,
            on_streak: vec![0; n], prev_owner: vec![0; n], blocked_cells: vec![0; n],
            tracks: Vec::new(), self_id: None, self_ctrl: 0.0,
            ever_moved_x: false, ever_moved_y: false,
            focus_id: None, focus_cell: None, last_pred_dir: None,
        }
    }

    pub fn self_found(&self) -> bool { self.self_id.is_some() }
    pub fn has_focus(&self) -> bool { self.focus_cell.is_some() }
    pub fn controllability(&self) -> f32 { self.self_ctrl }
    pub fn trying_to_move(&self) -> bool { self.last_pred_dir.is_some() }
    pub fn set_last_pred_dir(&mut self, dir: Option<(i32, i32)>) { self.last_pred_dir = dir; }

    pub fn clear_blocked(&mut self) {
        self.blocked_cells.fill(0);
        for tr in &mut self.tracks { tr.blocked_hits = 0; }
    }

    pub fn clear_continuity(&mut self) {
        self.has_prev = false;
        self.on_streak.fill(0);
        self.prev_owner.fill(0);
        self.blocked_cells.fill(0);
        self.tracks.clear();
        self.self_id = None;
        self.self_ctrl = 0.0;
        self.ever_moved_x = false;
        self.ever_moved_y = false;
        self.focus_id = None;
        self.focus_cell = None;
        self.last_pred_dir = None;
    }

    fn seed_from_blobs(&mut self, blobs: &[Blob]) {
        self.tracks.clear();
        self.prev_owner.fill(0);
        for b in blobs.iter().take(MAX_TRACKS) {
            let tr = self.make_track(b);
            for &idx in &b.cells { self.prev_owner[usize::from(idx)] = tr.id; }
            self.tracks.push(tr);
        }
        self.has_prev = true;
    }

    pub fn reconnect(&mut self, opening: SensoryInput<'_>) {
        self.clear_continuity();
        for (i, &c) in opening.cells.iter().enumerate() { self.on_streak[i] = u16::from(c); }
        let blobs = self.extract_blobs(opening.cells);
        self.seed_from_blobs(&blobs);
    }

    /// True if `self` is aligned with active focus (or pinned at the boundary toward it).
    pub fn aligned_with_focus(&self) -> bool {
        let (Some(st), Some((fx, fy))) = (self.self_track(), self.focus_target_f32()) else { return false; };
        let (tx, ty) = (fx - f32::from(st.cx2), fy - f32::from(st.cy2));
        let ok_x = tx.abs() < 1.0 || (tx < 0.0 && self.is_blocked_dir(st, -1, 0)) || (tx > 0.0 && self.is_blocked_dir(st, 1, 0));
        let ok_y = ty.abs() < 1.0 || (ty < 0.0 && self.is_blocked_dir(st, 0, -1)) || (ty > 0.0 && self.is_blocked_dir(st, 0, 1));
        if self.ever_moved_x && !self.ever_moved_y { ok_x }
        else if self.ever_moved_y && !self.ever_moved_x { ok_y }
        else { tx.abs() < 1.0 && ty.abs() < 1.0 }
    }

    /// Update anonymous 2D contours, online controllability, pixel obstacles, and utility valence.
    pub fn observe(
        &mut self, frame: SensoryInput<'_>, prev_action: Option<u16>,
        utility: f32, learn: bool, graph_uncertain: bool,
    ) -> VisionStep {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        for i in 0..(w * h) {
            if frame.cells[i] == 1 { self.on_streak[i] = self.on_streak[i].saturating_add(1); }
            else { self.on_streak[i] = 0; self.blocked_cells[i] = 0; }
        }
        let blobs = self.extract_blobs(frame.cells);
        if !self.has_prev {
            self.seed_from_blobs(&blobs);
            return VisionStep {
                bits: self.encode_bits(0, 0), self_moved: false, clean_self_move: false,
                unobstructed_stay: false, self_found: false, controllability: 0.0,
            };
        }

        let mut pairs: Vec<(i32, usize, usize)> = Vec::new();
        for (ti, tr) in self.tracks.iter().enumerate() {
            for (bi, bl) in blobs.iter().enumerate() {
                let l1 = (i32::from(tr.cx2) - i32::from(bl.cx2)).abs() + (i32::from(tr.cy2) - i32::from(bl.cy2)).abs();
                if l1 > MATCH_MAX_L1_2X { continue; }
                let da = (i32::from(tr.area) - i32::from(bl.area)).abs();
                let mut cost = l1 + 2 * da;
                if self.self_id == Some(tr.id) {
                    let ox = (i32::from(tr.cx2) / 2).clamp(0, w as i32 - 1) as usize;
                    let oy = (i32::from(tr.cy2) / 2).clamp(0, h as i32 - 1) as usize;
                    if frame.cells[oy * w + ox] == 0 {
                        if let Some((pdx, pdy)) = self.last_pred_dir
                            && (i32::from(bl.cx2) - (i32::from(tr.cx2) + pdx * 2)).abs()
                                + (i32::from(bl.cy2) - (i32::from(tr.cy2) + pdy * 2)).abs() <= 1
                        {
                            cost -= 4;
                        } else if utility != 0.0 && l1 <= 2 && da == 0 {
                            cost -= 3;
                        }
                    }
                }
                pairs.push((cost, ti, bi));
            }
        }
        pairs.sort_by_key(|&(cost, ti, bi)| (cost, ti, bi));

        let (mut t_used, mut b_used) = (vec![false; self.tracks.len()], vec![false; blobs.len()]);
        let mut next_tracks = Vec::with_capacity(blobs.len().min(MAX_TRACKS));
        let mut next_owner = vec![0u32; w * h];
        let (mut self_dx2, mut self_dy2, mut self_da) = (0i16, 0i16, 0i32);

        for (_, ti, bi) in pairs {
            if t_used[ti] || b_used[bi] { continue; }
            t_used[ti] = true; b_used[bi] = true;
            let (mut tr, bl) = (self.tracks[ti].clone(), &blobs[bi]);
            let (dx2, dy2) = (bl.cx2 - tr.cx2, bl.cy2 - tr.cy2);
            let da = (i32::from(bl.area) - i32::from(tr.area)).abs();
            let moved = dx2 != 0 || dy2 != 0;
            if self.self_id == Some(tr.id) {
                self_dx2 = dx2; self_dy2 = dy2; self_da = da;
                if da == 0 { self.ever_moved_x |= dx2 != 0; self.ever_moved_y |= dy2 != 0; }
            }
            tr.cx2 = bl.cx2; tr.cy2 = bl.cy2; tr.area = bl.area;
            tr.min_x = bl.min_x; tr.max_x = bl.max_x; tr.min_y = bl.min_y; tr.max_y = bl.max_y;
            tr.vx2 = dx2; tr.vy2 = dy2;
            if da < 2 {
                tr.vx_ema = tr.vx_ema * 0.90 + 0.10 * f32::from(dx2);
                tr.vy_ema = tr.vy_ema * 0.90 + 0.10 * f32::from(dy2);
                if moved { tr.total_moves = tr.total_moves.saturating_add(1); }
            } else {
                tr.vx_ema *= 0.90; tr.vy_ema *= 0.90;
            }
            tr.motion_ema = tr.motion_ema * 0.90 + if moved { 0.10 } else { 0.0 };
            tr.age = tr.age.saturating_add(1);
            if learn && let Some(a) = prev_action {
                if moved && da < 2 {
                    for k in 0..tr.act_cnt.len() {
                        tr.act_dx[k] *= CTRL_DECAY; tr.act_dy[k] *= CTRL_DECAY; tr.act_cnt[k] *= CTRL_DECAY;
                    }
                    let ai = usize::from(a);
                    tr.act_dx[ai] += f32::from(dx2).signum();
                    tr.act_dy[ai] += f32::from(dy2).signum();
                    tr.act_cnt[ai] += 1.0;
                } else if !moved {
                    for k in 0..tr.act_cnt.len() {
                        tr.act_dx[k] *= 0.999; tr.act_dy[k] *= 0.999; tr.act_cnt[k] *= 0.999;
                    }
                }
            }
            for &idx in &bl.cells { next_owner[usize::from(idx)] = tr.id; }
            next_tracks.push(tr);
        }

        let vanished: Vec<Track> = self.tracks.iter().enumerate()
            .filter(|&(i, _)| !t_used[i]).map(|(_, t)| t.clone()).collect();
        let mut spawned = Vec::new();
        for (bi, bl) in blobs.iter().enumerate() {
            if !b_used[bi] && next_tracks.len() < MAX_TRACKS {
                let tr = self.make_track(bl);
                for &idx in &bl.cells { next_owner[usize::from(idx)] = tr.id; }
                spawned.push(next_tracks.len());
                next_tracks.push(tr);
            }
        }
        self.tracks = next_tracks;
        self.prev_owner = next_owner;

        let prev_self = self.self_id;
        if prev_self.is_some_and(|id| !self.tracks.iter().any(|t| t.id == id)) {
            self.self_id = None; self.self_ctrl = 0.0;
        }
        let mut best: Option<(u32, f32)> = None;
        for tr in &self.tracks {
            let sc = tr.controllability() * if Some(tr.id) == self.self_id { 1.25 } else { 1.0 };
            if sc >= 0.45 && best.is_none_or(|(_, bs)| sc > bs) { best = Some((tr.id, sc)); }
        }
        if let Some((bid, bsc)) = best && (self.self_id.is_none() || self.self_id == Some(bid) || bsc >= 0.90) {
            self.self_id = Some(bid);
            self.self_ctrl = self.tracks.iter().find(|t| t.id == bid).map_or(0.0, Track::controllability);
        }
        if self.self_id != prev_self {
            self.ever_moved_x = self.self_track().is_some_and(|s| s.act_dx.iter().any(|&v| v.abs() >= 0.5));
            self.ever_moved_y = self.self_track().is_some_and(|s| s.act_dy.iter().any(|&v| v.abs() >= 0.5));
        }

        let self_moved = self_dx2 != 0 || self_dy2 != 0;
        if let Some(self_tr) = self.self_track().cloned() {
            for (i, &oid) in self.prev_owner.iter().enumerate() {
                if oid == self_tr.id { self.blocked_cells[i] = 0; }
            }
            if learn && !graph_uncertain && !self_moved && utility == 0.0 && let Some((pdx, pdy)) = self.last_pred_dir {
                let (bx, by) = self.neighbor_cell(&self_tr, pdx, pdy);
                if bx >= 0 && by >= 0 && bx < w as i32 && by < h as i32 {
                    let bi = by as usize * w + bx as usize;
                    let oid = self.prev_owner[bi];
                    if frame.cells[bi] == 1 && oid != 0 && oid != self_tr.id
                        && let Some(tr) = self.tracks.iter_mut().find(|t| t.id == oid)
                        && tr.motion_ema < 0.05
                    {
                        self.blocked_cells[bi] = self.blocked_cells[bi].saturating_add(1).min(10);
                        tr.blocked_hits = tr.blocked_hits.saturating_add(1).min(10);
                        tr.valence = tr.valence.min(0.0);
                    }
                }
            }
            if learn && utility != 0.0 {
                let sign = utility.signum();
                let absorbed = self_moved && vanished.iter().any(|vt| {
                    vt.id != self_tr.id
                        && (i32::from(vt.cx2) - i32::from(self_tr.cx2)).abs()
                            + (i32::from(vt.cy2) - i32::from(self_tr.cy2)).abs() <= 1
                });
                if absorbed && self.valence_respawn && spawned.len() == 1 {
                    let si = spawned[0];
                    if self.tracks[si].id != self_tr.id { self.tracks[si].valence = 0.6 * sign; }
                } else if !absorbed {
                    let radius = if utility > 0.0 { 4 } else { 0 };
                    if let Some((ni, _)) = self.tracks.iter().enumerate()
                        .filter(|(_, t)| t.id != self_tr.id && t.blocked_hits == 0 && t.box_l1_cells(&self_tr) <= radius)
                        .min_by_key(|(_, t)| t.box_l1_cells(&self_tr))
                    {
                        self.tracks[ni].valence = (self.tracks[ni].valence * 0.5 + 0.5 * sign).clamp(-1.0, 1.0);
                    }
                }
            }
        }

        (self.focus_id, self.focus_cell) = self.pick_focus(frame.cells);
        let clean_self_move = self.self_id.is_some() && self_moved && self_da == 0
            && (i32::from(self_dx2).abs() + i32::from(self_dy2).abs()) <= 4;
        let unobstructed_stay = self.self_track().is_some_and(|st| {
            !self_moved && self_da == 0 && (self.ever_moved_x || self.ever_moved_y)
                && !(self.ever_moved_x && (self.is_blocked_dir(st, -1, 0) || self.is_blocked_dir(st, 1, 0)))
                && !(self.ever_moved_y && (self.is_blocked_dir(st, 0, -1) || self.is_blocked_dir(st, 0, 1)))
        });
        VisionStep {
            bits: self.encode_bits(self_dx2, self_dy2), self_moved, clean_self_move,
            unobstructed_stay, self_found: self.self_id.is_some(), controllability: self.self_ctrl,
        }
    }

    fn focus_target_f32(&self) -> Option<(f32, f32)> {
        let (bx, by) = self.focus_cell?;
        if let Some(ft) = self.focus_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) {
            let lx = (f32::from(ft.cx2) + VEL_LEAD_TICKS * ft.vx_ema).clamp(0.0, f32::from(self.width - 1) * 2.0);
            let ly = (f32::from(ft.cy2) + VEL_LEAD_TICKS * ft.vy_ema).clamp(0.0, f32::from(self.height - 1) * 2.0);
            Some((lx, ly))
        } else { Some((f32::from(bx), f32::from(by))) }
    }

    /// Score a candidate action's predicted 2D motion `(dx_hat, dy_hat)` against the active focus,
    /// using an isotropic 2D wavefront ONLY over agent-learned passable cells when directly blocked.
    pub fn score_motion(&self, dx_hat: f32, dy_hat: f32) -> f32 {
        let (Some(st), Some((fx, fy))) = (self.self_track(), self.focus_target_f32()) else { return 0.0; };
        let (tx, ty) = (fx - f32::from(st.cx2), fy - f32::from(st.cy2));
        let (fx_c, fy_c) = ((fx.round() as i32) / 2, (fy.round() as i32) / 2);
        let (sx_u, sy_u) = if let Some((wx, wy)) = self.wavefront_dir(st, fx_c, fy_c) {
            let ex = if wx != 0 { wx as f32 } else if fx_c == i32::from(st.cx2) / 2 && tx.abs() >= 1.0 { tx.signum() } else { 0.0 };
            let ey = if wy != 0 { wy as f32 } else if fy_c == i32::from(st.cy2) / 2 && ty.abs() >= 1.0 { ty.signum() } else { 0.0 };
            (ex, ey)
        } else {
            (if tx.abs() >= 1.0 { tx.signum() } else { 0.0 }, if ty.abs() >= 1.0 { ty.signum() } else { 0.0 })
        };
        let mut score = sx_u * dx_hat + sy_u * dy_hat - 0.03 * (dx_hat.abs() + dy_hat.abs());
        let (step_x, step_y) = quantize_step(dx_hat, dy_hat);
        if step_x != 0 || step_y != 0 {
            let (nx, ny) = self.neighbor_cell(st, step_x, step_y);
            let axis_known = (!self.ever_moved_x && !self.ever_moved_y)
                || (step_x != 0 && self.ever_moved_x)
                || (step_y != 0 && self.ever_moved_y);
            if axis_known && self.is_oob_or_solid(nx, ny) { score -= 3.0; }
            if self.is_hazard(st.id, nx, ny) { score -= 10.0; }
        }
        score
    }

    fn wavefront_dir(&self, st: &Track, fx_raw: i32, fy_raw: i32) -> Option<(i32, i32)> {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let (sx, sy) = ((i32::from(st.cx2) / 2).clamp(0, w as i32 - 1), (i32::from(st.cy2) / 2).clamp(0, h as i32 - 1));
        let (fx, fy) = (fx_raw.clamp(0, w as i32 - 1), fy_raw.clamp(0, h as i32 - 1));
        if (sx, sy) == (fx, fy) { return None; }
        let (mut dist, mut q, si) = (vec![u16::MAX; w * h], VecDeque::with_capacity(w * h), sy as usize * w + sx as usize);
        dist[fy as usize * w + fx as usize] = 0;
        q.push_back((fx, fy));
        while let Some((x, y)) = q.pop_front() {
            let d0 = dist[y as usize * w + x as usize];
            if d0 >= dist[si] { break; }
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 { continue; }
                let ni = ny as usize * w + nx as usize;
                if dist[ni] == u16::MAX && ((nx, ny) == (sx, sy) || (!self.is_oob_or_solid(nx, ny) && !self.is_hazard(st.id, nx, ny))) {
                    dist[ni] = d0 + 1; q.push_back((nx, ny));
                }
            }
        }
        let d_cur = dist[si];
        if d_cur == u16::MAX { return None; }
        let (mut wx, mut wy, mut first) = (0i32, 0i32, None::<(i32, i32)>);
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let (nx, ny) = (sx + dx, sy + dy);
            if nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 && dist[ny as usize * w + nx as usize] < d_cur {
                wx += dx; wy += dy; if first.is_none() { first = Some((dx, dy)); }
            }
        }
        if wx == 0 && wy == 0 { first } else { Some((wx.signum(), wy.signum())) }
    }

    fn self_track(&self) -> Option<&Track> { self.self_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) }

    fn pick_focus(&self, cells: &[u8]) -> (Option<u32>, Option<(i16, i16)>) {
        let Some(st) = self.self_track() else { return (None, None); };
        let mut best: Option<(u32, (i16, i16), f32)> = None;
        for tr in &self.tracks {
            if tr.id == st.id || tr.valence < -0.15 || tr.blocked_hits >= 1 { continue; }
            let dist = ((i32::from(tr.cx2) - i32::from(st.cx2)).abs() + (i32::from(tr.cy2) - i32::from(st.cy2)).abs()) as f32;
            let sc = 4.0 * tr.valence + if tr.total_moves >= 1 { 3.0 } else { 0.0 } + 2.5 * tr.motion_ema - 0.04 * dist;
            if best.is_none_or(|(_, _, bs)| sc > bs) { best = Some((tr.id, (tr.cx2, tr.cy2), sc)); }
        }
        if let Some((id, c, _)) = best { return (Some(id), Some(c)); }
        let (w, mut cell_best) = (usize::from(self.width), None::<((i16, i16), i32)>);
        for (i, &v) in cells.iter().enumerate() {
            if v == 0 || self.blocked_cells[i] >= 1 { continue; }
            let oid = self.prev_owner[i];
            if oid == st.id || (oid != 0 && self.tracks.iter().any(|t| t.id == oid && t.valence < -0.15)) { continue; }
            let (cx2, cy2) = (((i % w) as i16) * 2, ((i / w) as i16) * 2);
            let d = (i32::from(cx2) - i32::from(st.cx2)).abs() + (i32::from(cy2) - i32::from(st.cy2)).abs();
            if cell_best.is_none_or(|(_, bd)| d < bd) { cell_best = Some(((cx2, cy2), d)); }
        }
        (None, cell_best.map(|(c, _)| c))
    }

    fn neighbor_cell(&self, st: &Track, dx: i32, dy: i32) -> (i32, i32) {
        let nx = if dx > 0 { i32::from(st.max_x) + 1 } else if dx < 0 { i32::from(st.min_x) - 1 } else { i32::from(st.cx2) / 2 };
        let ny = if dy > 0 { i32::from(st.max_y) + 1 } else if dy < 0 { i32::from(st.min_y) - 1 } else { i32::from(st.cy2) / 2 };
        (nx, ny)
    }

    fn is_oob_or_solid(&self, x: i32, y: i32) -> bool {
        let (w, h) = (i32::from(self.width), i32::from(self.height));
        x < 0 || y < 0 || x >= w || y >= h || self.blocked_cells[y as usize * w as usize + x as usize] >= 1
    }

    fn is_hazard(&self, self_id: u32, x: i32, y: i32) -> bool {
        let (w, h) = (i32::from(self.width), i32::from(self.height));
        if x < 0 || y < 0 || x >= w || y >= h { return false; }
        let oid = self.prev_owner[y as usize * w as usize + x as usize];
        oid != 0 && oid != self_id && self.tracks.iter().any(|t| t.id == oid && t.valence < -0.15)
    }

    fn is_blocked_dir(&self, st: &Track, dx: i32, dy: i32) -> bool {
        let (nx, ny) = self.neighbor_cell(st, dx, dy); self.is_oob_or_solid(nx, ny)
    }

    fn encode_bits(&self, dx2: i16, dy2: i16) -> [u8; VISUAL_FEAT_DIM] {
        let mut b = [u8::from(dx2 < 0), u8::from(dx2 > 0), u8::from(dy2 < 0), u8::from(dy2 > 0), 0, 0];
        if let Some(st) = self.self_track() {
            b[4] = ((st.cx2 + st.cy2) & 1) as u8;
            b[5] = (((st.cx2 >> 1) + (st.cy2 >> 1)) & 1) as u8;
        }
        b
    }

    fn make_track(&mut self, b: &Blob) -> Track {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let a = usize::from(self.num_actions);
        Track {
            id, cx2: b.cx2, cy2: b.cy2, min_x: b.min_x, max_x: b.max_x, min_y: b.min_y, max_y: b.max_y,
            area: b.area, vx2: 0, vy2: 0, vx_ema: 0.0, vy_ema: 0.0, motion_ema: 0.0, total_moves: 0, age: 1,
            act_dx: vec![0.0; a], act_dy: vec![0.0; a], act_cnt: vec![0.0; a], valence: 0.0, blocked_hits: 0,
        }
    }

    fn extract_blobs(&self, cells: &[u8]) -> Vec<Blob> {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let n = w * h;
        let mut offset_ids = Vec::new();
        for i in 0..n {
            if cells[i] == 0 && self.prev_owner[i] != 0 && !offset_ids.contains(&self.prev_owner[i]) {
                offset_ids.push(self.prev_owner[i]);
            }
        }
        let mut seed_owner = vec![0u32; n];
        for i in 0..n {
            if cells[i] == 0 { continue; }
            if self.on_streak[i] >= 2 { seed_owner[i] = self.prev_owner[i]; continue; }
            let (x, y) = (i % w, i / w);
            let nbrs = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
            let off_best = nbrs.into_iter().flatten()
                .filter(|&ni| cells[ni] == 0 && self.prev_owner[ni] != 0)
                .map(|ni| self.prev_owner[ni]).min().unwrap_or(0);
            if off_best != 0 { seed_owner[i] = off_best; continue; }
            let mut cont_best: Option<(bool, u32)> = None;
            for ni in nbrs.into_iter().flatten() {
                let oid = self.prev_owner[ni];
                if cells[ni] == 1 && self.on_streak[ni] >= 2 && oid != 0
                    && let Some(tr) = self.tracks.iter().find(|t| t.id == oid)
                {
                    let had_off = offset_ids.contains(&oid);
                    if tr.area >= 2 && (tr.total_moves >= 1 || had_off)
                        && cont_best.is_none_or(|(bh, bi)| had_off > bh || (had_off == bh && oid < bi))
                    { cont_best = Some((had_off, oid)); }
                }
            }
            seed_owner[i] = cont_best.map_or(0, |(_, id)| id);
        }
        let (mut seen, mut stack, mut out) = (vec![false; n], Vec::with_capacity(32), Vec::new());
        for start in 0..n {
            if cells[start] == 0 || seen[start] { continue; }
            let owner = seed_owner[start];
            seen[start] = true; stack.push(start);
            let (mut sx, mut sy, mut pix) = (0u32, 0u32, Vec::new());
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (w as u16, 0u16, h as u16, 0u16);
            while let Some(idx) = stack.pop() {
                let (x, y) = (idx % w, idx / w);
                sx += x as u32; sy += y as u32;
                min_x = min_x.min(x as u16); max_x = max_x.max(x as u16);
                min_y = min_y.min(y as u16); max_y = max_y.max(y as u16);
                pix.push(idx as u16);
                for ni in [(x > 0).then(|| idx - 1), (x + 1 < w).then(|| idx + 1), (y > 0).then(|| idx - w), (y + 1 < h).then(|| idx + w)].into_iter().flatten() {
                    if cells[ni] == 1 && !seen[ni] && seed_owner[ni] == owner { seen[ni] = true; stack.push(ni); }
                }
            }
            let area = pix.len() as u32;
            out.push(Blob { cx2: ((sx * 2 + area / 2) / area) as i16, cy2: ((sy * 2 + area / 2) / area) as i16, min_x, max_x, min_y, max_y, area: area as u16, cells: pix });
        }
        out
    }
}

pub fn quantize_step(dx_hat: f32, dy_hat: f32) -> (i32, i32) {
    if dx_hat.abs() >= dy_hat.abs() {
        if dx_hat.abs() >= 0.25 { (dx_hat.signum() as i32, 0) } else { (0, 0) }
    } else if dy_hat.abs() >= 0.25 { (0, dy_hat.signum() as i32) } else { (0, 0) }
}
