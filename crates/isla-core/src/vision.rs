//! Single unified pluggable 2D isotropic visual/physical prior frontend (`sensory_2d`).
//!
//! Eliminates all duplicate per-stage trackers; owned exclusively by [`crate::Agent`].
//! Combines:
//! 1. [`MotionCompLayer`]: global `[-1, 1]^2` shift compensation (physical multi-pixel gate).
//! 2. Pixel-owner 4-connected contour extraction (`extract_blobs`, single implementation!) + `4x4` patch crop.
//! 3. Controllability-based `self` identification (distractor-resistant sample/spread thresholds).
//! 4. Learned obstacle memory (`blocked_cells`) + [`AppearanceValenceNet`] (default ON; `valence_respawn` legacy opt-in).
//! 5. Persistent multi-goal local 4-neighbor value-wave relaxation (`val_field`) + `visit_adapt`
//!    (plus ablatable `wavefront_dir` BFS and `td_trace_only` modes).
//! 6. Event-driven autonomous external-object observation (`ExtMoveEvent`) for `ext_graph` bounce rollout.

use crate::graph::Mode;
use crate::percept::{AppearanceValenceNet, MotionCompLayer, PATCH_DIM};
use crate::{CoreError, SensoryInput};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const VISUAL_FEAT_DIM: usize = 6;
const MAX_TRACKS: usize = 32;
const MATCH_MAX_L1_2X: i32 = 6;
const CTRL_DECAY: f32 = 0.95;
const VEL_LEAD_TICKS: f32 = 6.0;
const WAVE_GAMMA: f32 = 0.88;
const WAVE_SWEEPS: usize = 14;
const WAVE_KEEP: f32 = 0.25;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub id: u32,
    pub cx2: i16, pub cy2: i16,
    pub min_x: u16, pub max_x: u16, pub min_y: u16, pub max_y: u16, pub area: u16,
    pub patch: [u8; PATCH_DIM], pub cells: Vec<u16>,
    pub vx2: i16, pub vy2: i16, pub vx_ema: f32, pub vy_ema: f32,
    pub motion_ema: f32, pub total_moves: u32, pub age: u32,
    pub act_dx: Vec<f32>, pub act_dy: Vec<f32>, pub act_cnt: Vec<f32>,
    pub last_act: Option<u16>, pub last_dir: (i8, i8),
    pub diff_chg: f32, pub diff_tot: f32, pub same_chg: f32, pub same_tot: f32,
    pub valence: f32, pub blocked_hits: u16,
}

impl Track {
    fn controllability(&self) -> f32 {
        let total: f32 = self.act_cnt.iter().sum();
        if total < 5.0 || self.diff_tot < 4.0 { return 0.0; }
        let means: Vec<(f32, f32)> = (0..self.act_cnt.len()).filter(|&a| self.act_cnt[a] >= 1.25)
            .map(|a| (self.act_dx[a] / self.act_cnt[a], self.act_dy[a] / self.act_cnt[a])).collect();
        if means.len() < 2 { return 0.0; }
        let mut spread = 0.0f32;
        for i in 0..means.len() {
            for j in (i + 1)..means.len() {
                spread = spread.max((means[i].0 - means[j].0).abs() + (means[i].1 - means[j].1).abs());
            }
        }
        let p_diff = self.diff_chg / self.diff_tot;
        let p_same = if self.same_tot >= 0.5 { self.same_chg / self.same_tot } else { 0.0 };
        spread * (total / (total + 4.0)) * (p_diff - p_same).clamp(0.0, 1.0)
    }
    fn box_l1(&self, other: &Self) -> i32 {
        let dx = if self.max_x < other.min_x { i32::from(other.min_x - self.max_x) } else if other.max_x < self.min_x { i32::from(self.min_x - other.max_x) } else { 0 };
        let dy = if self.max_y < other.min_y { i32::from(other.min_y - self.max_y) } else if other.max_y < self.min_y { i32::from(self.min_y - other.max_y) } else { 0 };
        dx + dy
    }
}

struct Blob { cx2: i16, cy2: i16, min_x: u16, max_x: u16, min_y: u16, max_y: u16, area: u16, patch: [u8; PATCH_DIM], cells: Vec<u16> }

#[derive(Clone, Debug)]
pub struct ExtObs {
    pub track_id: u32, pub cx: i32, pub cy: i32, pub fx: f32, pub fy: f32,
    pub vx_ema: f32, pub vy_ema: f32, pub moved_cell: bool, pub dx_cell: i32, pub dy_cell: i32,
    pub local8: [u8; 8],
}

#[derive(Clone, Debug)]
pub struct VisionStep {
    pub bits: [u8; VISUAL_FEAT_DIM],
    pub shift: (i8, i8),
    pub raw_changes: u32,
    pub residual_changes: u32,
    pub self_moved: bool,
    pub clean_self_move: bool,
    pub unobstructed_stay: bool,
    pub self_found: bool,
    pub controllability: f32,
    pub contact_pre: Option<(f32, f32, bool)>, // (pre_pred, pre_conf, high_conf_err)
    pub ext: Option<ExtObs>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualFrontend {
    width: u16, height: u16, num_actions: u16,
    valence_respawn: bool, use_motion_comp: bool, use_appearance: bool, use_value_wave: bool, td_trace_only: bool,
    mc: MotionCompLayer, val_net: AppearanceValenceNet,
    has_prev: bool, next_id: u32,
    on_streak: Vec<u16>, prev_owner: Vec<u32>, blocked_cells: Vec<u8>,
    val_field: Vec<f32>, haz_mask: Vec<bool>, visit_adapt: Vec<f32>, td_val: Vec<f32>, td_elig: Vec<f32>,
    last_static: Vec<u8>,
    tracks: Vec<Track>,
    self_id: Option<u32>, self_ctrl: f32,
    ever_moved_x: bool, ever_moved_y: bool,
    focus_id: Option<u32>, focus_cell: Option<(i16, i16)>,
    ext_override_f32: Option<(f32, f32)>,
    last_pred_dir: Option<(i32, i32)>,
    last_ext: Option<(u32, i32, i32)>,
    pub respawn_triggers: u64,
}

impl VisualFrontend {
    #[allow(clippy::too_many_arguments)]
    pub fn new(width: u16, height: u16, num_actions: u16, seed: u64, mode: Mode,
               valence_respawn: bool, use_motion_comp: bool, use_appearance: bool, use_value_wave: bool, td_trace_only: bool) -> Result<Self, CoreError> {
        let (mc, n) = (MotionCompLayer::new(width, height)?, usize::from(width) * usize::from(height));
        Ok(Self {
            width, height, num_actions, valence_respawn, use_motion_comp, use_appearance, use_value_wave, td_trace_only,
            mc, val_net: AppearanceValenceNet::new(seed, mode), has_prev: false, next_id: 1,
            on_streak: vec![0; n], prev_owner: vec![0; n], blocked_cells: vec![0; n],
            val_field: vec![0.0; n], haz_mask: vec![false; n], visit_adapt: vec![0.0; n], td_val: vec![0.0; n], td_elig: vec![0.0; n],
            last_static: vec![0; n], tracks: Vec::new(), self_id: None, self_ctrl: 0.0,
            ever_moved_x: false, ever_moved_y: false, focus_id: None, focus_cell: None,
            ext_override_f32: None, last_pred_dir: None, last_ext: None, respawn_triggers: 0,
        })
    }

    pub fn self_found(&self) -> bool { self.self_id.is_some() }
    pub fn self_center_2x(&self) -> Option<(i16, i16)> { self.self_track().map(|s| (s.cx2, s.cy2)) }
    pub fn has_focus(&self) -> bool { self.focus_cell.is_some() || self.tracks.iter().any(|t| Some(t.id) != self.self_id && t.blocked_hits == 0) }
    pub fn controllability(&self) -> f32 { self.self_ctrl }
    pub fn trying_to_move(&self) -> bool { self.last_pred_dir.is_some() }
    pub fn set_last_pred_dir(&mut self, dir: Option<(i32, i32)>) { self.last_pred_dir = dir; }
    pub fn set_ext_override(&mut self, tgt: Option<(f32, f32)>) { self.ext_override_f32 = tgt; }
    pub fn static_frame(&self) -> &[u8] { &self.last_static }
    pub fn self_axes(&self) -> (bool, bool, Option<(f32, f32)>) {
        (self.ever_moved_x, self.ever_moved_y, self.self_track().map(|s| (f32::from(s.cx2) * 0.5, f32::from(s.cy2) * 0.5)))
    }
    pub fn clear_blocked(&mut self) { self.blocked_cells.fill(0); for tr in &mut self.tracks { tr.blocked_hits = 0; } }

    pub fn clear_continuity(&mut self) {
        self.mc.clear_continuity(); self.has_prev = false;
        self.on_streak.fill(0); self.prev_owner.fill(0); self.blocked_cells.fill(0);
        self.val_field.fill(0.0); self.haz_mask.fill(false); self.visit_adapt.fill(0.0); self.td_elig.fill(0.0);
        self.last_static.fill(0); self.tracks.clear(); self.self_id = None; self.self_ctrl = 0.0;
        self.ever_moved_x = false; self.ever_moved_y = false; self.focus_id = None; self.focus_cell = None;
        self.ext_override_f32 = None; self.last_pred_dir = None; self.last_ext = None;
    }

    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        self.mc.reconnect(opening)?;
        self.has_prev = false;
        self.on_streak.fill(0); self.prev_owner.fill(0); self.blocked_cells.fill(0);
        self.val_field.fill(0.0); self.haz_mask.fill(false); self.visit_adapt.fill(0.0); self.td_elig.fill(0.0);
        self.last_static.fill(0); self.tracks.clear(); self.self_id = None; self.self_ctrl = 0.0;
        self.ever_moved_x = false; self.ever_moved_y = false; self.focus_id = None; self.focus_cell = None;
        self.ext_override_f32 = None; self.last_pred_dir = None; self.last_ext = None;
        for (i, &c) in opening.cells.iter().enumerate() { self.on_streak[i] = u16::from(c); }
        let blobs = self.extract_blobs(opening.cells);
        self.seed_from_blobs(&blobs);
        Ok(())
    }

    fn seed_from_blobs(&mut self, blobs: &[Blob]) {
        self.tracks.clear(); self.prev_owner.fill(0);
        for b in blobs.iter().take(MAX_TRACKS) {
            let tr = self.make_track(b);
            for &idx in &b.cells { self.prev_owner[usize::from(idx)] = tr.id; }
            self.tracks.push(tr);
        }
        self.has_prev = true;
    }

    fn warp(&mut self, gx: i8, gy: i8) {
        if gx == 0 && gy == 0 { return; }
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let (n, dx, dy) = (w * h, i32::from(gx), i32::from(gy));
        let (mut ns, mut no, mut nb, mut nv, mut na, mut nt, mut ne) = (vec![0u16; n], vec![0u32; n], vec![0u8; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        for y in 0..h {
            let sy = y as i32 - dy; if sy < 0 || sy >= h as i32 { continue; }
            for x in 0..w {
                let sx = x as i32 - dx; if sx < 0 || sx >= w as i32 { continue; }
                let (di, si) = (y * w + x, sy as usize * w + sx as usize);
                ns[di] = self.on_streak[si]; no[di] = self.prev_owner[si]; nb[di] = self.blocked_cells[si];
                nv[di] = self.val_field[si]; na[di] = self.visit_adapt[si]; nt[di] = self.td_val[si]; ne[di] = self.td_elig[si];
            }
        }
        self.on_streak = ns; self.prev_owner = no; self.blocked_cells = nb;
        self.val_field = nv; self.visit_adapt = na; self.td_val = nt; self.td_elig = ne;
        self.tracks.retain_mut(|t| {
            let (x0, x1, y0, y1) = (i32::from(t.min_x) + dx, i32::from(t.max_x) + dx, i32::from(t.min_y) + dy, i32::from(t.max_y) + dy);
            if x0 < 0 || y0 < 0 || x1 >= w as i32 || y1 >= h as i32 { return false; }
            t.min_x = x0 as u16; t.max_x = x1 as u16; t.min_y = y0 as u16; t.max_y = y1 as u16;
            t.cx2 += i16::from(gx) * 2; t.cy2 += i16::from(gy) * 2;
            for c in &mut t.cells { *c = (((usize::from(*c) / w) as i32 + dy) as usize * w + ((usize::from(*c) % w) as i32 + dx) as usize) as u16; }
            true
        });
        if let Some((_, ref mut ex, ref mut ey)) = self.last_ext { *ex += dx; *ey += dy; }
    }

    pub fn aligned_with_focus(&self) -> bool {
        let (Some(st), Some((fx, fy))) = (self.self_track(), self.focus_target_f32()) else { return false; };
        let (tx, ty) = (fx - f32::from(st.cx2), fy - f32::from(st.cy2));
        let ok_x = tx.abs() < 1.0 || (tx < 0.0 && self.is_blocked_dir(st, -1, 0)) || (tx > 0.0 && self.is_blocked_dir(st, 1, 0));
        let ok_y = ty.abs() < 1.0 || (ty < 0.0 && self.is_blocked_dir(st, 0, -1)) || (ty > 0.0 && self.is_blocked_dir(st, 0, 1));
        if self.ever_moved_x && !self.ever_moved_y { ok_x } else if self.ever_moved_y && !self.ever_moved_x { ok_y } else { tx.abs() < 1.0 && ty.abs() < 1.0 }
    }

    pub fn observe(&mut self, frame: SensoryInput<'_>, prev_action: Option<u16>, utility: f32, learn: bool, graph_uncertain: bool) -> Result<VisionStep, CoreError> {
        let mco = self.mc.observe(frame, self.use_motion_comp)?;
        self.warp(mco.shift.0, mco.shift.1);
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        for i in 0..(w * h) {
            if frame.cells[i] == 1 { self.on_streak[i] = self.on_streak[i].saturating_add(1); } else { self.on_streak[i] = 0; self.blocked_cells[i] = 0; }
        }
        let blobs = self.extract_blobs(frame.cells);
        if !self.has_prev {
            self.seed_from_blobs(&blobs);
            return Ok(VisionStep { bits: self.encode_bits(0, 0), shift: mco.shift, raw_changes: mco.raw_interior_changes, residual_changes: mco.residual_changes, self_moved: false, clean_self_move: false, unobstructed_stay: false, self_found: false, controllability: 0.0, contact_pre: None, ext: None });
        }

        let mut pairs = Vec::new();
        for (ti, tr) in self.tracks.iter().enumerate() {
            for (bi, bl) in blobs.iter().enumerate() {
                let l1 = (i32::from(tr.cx2) - i32::from(bl.cx2)).abs() + (i32::from(tr.cy2) - i32::from(bl.cy2)).abs();
                if l1 > MATCH_MAX_L1_2X { continue; }
                let da = (i32::from(tr.area) - i32::from(bl.area)).abs();
                let mut cost = l1 + 2 * da;
                if self.self_id == Some(tr.id) {
                    let (ox, oy) = ((i32::from(tr.cx2) / 2).clamp(0, w as i32 - 1) as usize, (i32::from(tr.cy2) / 2).clamp(0, h as i32 - 1) as usize);
                    if frame.cells[oy * w + ox] == 0 {
                        if let Some((pdx, pdy)) = self.last_pred_dir && (i32::from(bl.cx2) - (i32::from(tr.cx2) + pdx * 2)).abs() + (i32::from(bl.cy2) - (i32::from(tr.cy2) + pdy * 2)).abs() <= 1 { cost -= 4; }
                        else if utility != 0.0 && l1 <= 2 && da == 0 { cost -= 3; }
                    }
                }
                pairs.push((cost, ti, bi));
            }
        }
        pairs.sort_unstable();
        let (mut tu, mut bu, mut next_tr, mut next_own) = (vec![false; self.tracks.len()], vec![false; blobs.len()], Vec::with_capacity(blobs.len().min(MAX_TRACKS)), vec![0u32; w * h]);
        let (mut sdx2, mut sdy2, mut sda) = (0i16, 0i16, 0i32);
        for (_, ti, bi) in pairs {
            if tu[ti] || bu[bi] { continue; }
            tu[ti] = true; bu[bi] = true;
            let (mut tr, bl) = (self.tracks[ti].clone(), &blobs[bi]);
            let (dx2, dy2, da) = (bl.cx2 - tr.cx2, bl.cy2 - tr.cy2, (i32::from(bl.area) - i32::from(tr.area)).abs());
            let moved = dx2 != 0 || dy2 != 0;
            if self.self_id == Some(tr.id) { sdx2 = dx2; sdy2 = dy2; sda = da; if da == 0 { self.ever_moved_x |= dx2 != 0; self.ever_moved_y |= dy2 != 0; } }
            tr.cx2 = bl.cx2; tr.cy2 = bl.cy2; tr.area = bl.area; tr.patch = bl.patch; tr.cells = bl.cells.clone();
            tr.min_x = bl.min_x; tr.max_x = bl.max_x; tr.min_y = bl.min_y; tr.max_y = bl.max_y;
            tr.vx2 = dx2; tr.vy2 = dy2;
            if da < 2 {
                tr.vx_ema = tr.vx_ema * 0.90 + 0.10 * f32::from(dx2);
                tr.vy_ema = tr.vy_ema * 0.90 + 0.10 * f32::from(dy2);
                if moved { tr.total_moves = tr.total_moves.saturating_add(1); }
            } else { tr.vx_ema *= 0.90; tr.vy_ema *= 0.90; }
            tr.motion_ema = tr.motion_ema * 0.90 + if moved { 0.10 } else { 0.0 };
            tr.age = tr.age.saturating_add(1);
            if learn && let Some(a) = prev_action {
                if moved && da < 2 {
                    for k in 0..tr.act_cnt.len() { tr.act_dx[k] *= CTRL_DECAY; tr.act_dy[k] *= CTRL_DECAY; tr.act_cnt[k] *= CTRL_DECAY; }
                    let (sx, sy) = (dx2.signum() as i8, dy2.signum() as i8);
                    if let Some(la) = tr.last_act {
                        let chg = if (sx, sy) != tr.last_dir { 1.0 } else { 0.0 };
                        if a != la { tr.diff_chg = tr.diff_chg * 0.94 + chg; tr.diff_tot = tr.diff_tot * 0.94 + 1.0; }
                        else { tr.same_chg = tr.same_chg * 0.94 + chg; tr.same_tot = tr.same_tot * 0.94 + 1.0; }
                    }
                    tr.last_act = Some(a); tr.last_dir = (sx, sy);
                    let ai = usize::from(a); tr.act_dx[ai] += f32::from(sx); tr.act_dy[ai] += f32::from(sy); tr.act_cnt[ai] += 1.0;
                } else if !moved {
                    for k in 0..tr.act_cnt.len() { tr.act_dx[k] *= 0.999; tr.act_dy[k] *= 0.999; tr.act_cnt[k] *= 0.999; }
                }
            }
            for &idx in &bl.cells { next_own[usize::from(idx)] = tr.id; }
            next_tr.push(tr);
        }
        let vanished: Vec<Track> = self.tracks.iter().enumerate().filter(|&(i, _)| !tu[i]).map(|(_, t)| t.clone()).collect();
        let mut spawned = Vec::new();
        for (bi, bl) in blobs.iter().enumerate() {
            if !bu[bi] && next_tr.len() < MAX_TRACKS {
                let tr = self.make_track(bl);
                for &idx in &bl.cells { next_own[usize::from(idx)] = tr.id; }
                spawned.push(next_tr.len()); next_tr.push(tr);
            }
        }
        self.tracks = next_tr; self.prev_owner = next_own;

        let prev_self = self.self_id;
        if prev_self.is_some_and(|id| !self.tracks.iter().any(|t| t.id == id)) { self.self_id = None; self.self_ctrl = 0.0; }
        let best = self.tracks.iter().map(|t| (t.id, t.controllability() * if Some(t.id) == self.self_id { 1.25 } else { 1.0 }))
            .filter(|&(_, sc)| sc >= 0.65).max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((bid, bsc)) = best && (self.self_id.is_none() || self.self_id == Some(bid) || bsc >= 1.05) {
            self.self_id = Some(bid);
            self.self_ctrl = self.tracks.iter().find(|t| t.id == bid).map_or(0.0, Track::controllability);
        } else if self.self_id.is_some() && self.self_track().is_none_or(|t| t.controllability() < 0.30) {
            self.self_id = None; self.self_ctrl = 0.0;
        }
        if self.self_id != prev_self {
            self.ever_moved_x = self.self_track().is_some_and(|s| s.act_dx.iter().any(|&v| v.abs() >= 0.5));
            self.ever_moved_y = self.self_track().is_some_and(|s| s.act_dy.iter().any(|&v| v.abs() >= 0.5));
        }

        for a in &mut self.visit_adapt { *a *= 0.80; }
        for e in &mut self.td_elig { *e *= 0.85; }
        let (self_moved, mut contact_pre) = (sdx2 != 0 || sdy2 != 0, None);
        if let Some(st) = self.self_track().cloned() {
            for &c in &st.cells { self.blocked_cells[usize::from(c)] = 0; }
            let si = usize::from(st.min_y) * w + usize::from(st.min_x);
            self.visit_adapt[si] = (self.visit_adapt[si] + 0.30).min(2.0);
            self.td_elig[si] = 1.0;
            if learn && utility != 0.0 {
                for i in 0..(w * h) { if self.td_elig[i] > 0.01 { self.td_val[i] = (self.td_val[i] * 0.95 + 0.25 * utility * self.td_elig[i]).clamp(-1.0, 1.0); } }
            }
            if learn && !graph_uncertain && !self_moved && utility == 0.0 && let Some((pdx, pdy)) = self.last_pred_dir {
                let (bx, by) = self.neighbor_cell(&st, pdx, pdy);
                if bx >= 0 && by >= 0 && bx < w as i32 && by < h as i32 {
                    let (bi, oid) = (by as usize * w + bx as usize, self.prev_owner[by as usize * w + bx as usize]);
                    if frame.cells[bi] == 1 && oid != 0 && oid != st.id && let Some(tr) = self.tracks.iter_mut().find(|t| t.id == oid) && tr.motion_ema < 0.05 {
                        self.blocked_cells[bi] = self.blocked_cells[bi].saturating_add(1).min(10);
                        tr.blocked_hits = tr.blocked_hits.saturating_add(1).min(10);
                        tr.valence = tr.valence.min(0.0);
                    }
                }
            }
            if utility != 0.0 {
                let sign = utility.signum();
                let hit_vt = vanished.iter().find(|vt| vt.id != st.id && vt.total_moves == 0 && st.cells.iter().any(|c| vt.cells.contains(c)));
                if let Some(vt) = hit_vt {
                    if self.use_appearance && !self.valence_respawn {
                        contact_pre = Some(if learn { self.val_net.update(&vt.patch, utility) } else { let (p, c, _) = self.val_net.predict(&vt.patch); (p, c, p.abs() >= 0.5 && p * utility < 0.0) });
                    } else if learn && self_moved && self.valence_respawn && spawned.len() == 1 {
                        let si_t = spawned[0];
                        if self.tracks[si_t].id != st.id { self.tracks[si_t].valence = 0.6 * sign; self.respawn_triggers += 1; }
                    } else { contact_pre = Some((0.0, 0.0, false)); }
                } else if learn {
                    let radius = if utility > 0.0 { 4 } else { 0 };
                    if let Some((ni, _)) = self.tracks.iter().enumerate().filter(|(_, t)| t.id != st.id && t.blocked_hits == 0 && t.box_l1(&st) <= radius).min_by_key(|(_, t)| t.box_l1(&st)) {
                        self.tracks[ni].valence = (self.tracks[ni].valence * 0.5 + 0.5 * sign).clamp(-1.0, 1.0);
                    }
                }
            }
        }

        // Update static mask + event-driven external moving object observation.
        let ext = self.extract_ext(frame.cells);
        (self.focus_id, self.focus_cell) = self.pick_focus(frame.cells);
        if self.use_value_wave || self.td_trace_only { self.relax_value_field(); }
        let clean_self_move = self.self_id.is_some() && self_moved && sda == 0 && (i32::from(sdx2).abs() + i32::from(sdy2).abs()) <= 4;
        let unobstructed_stay = self.self_track().is_some_and(|st| {
            !self_moved && sda == 0 && (self.ever_moved_x || self.ever_moved_y)
                && !(self.ever_moved_x && (self.is_blocked_dir(st, -1, 0) || self.is_blocked_dir(st, 1, 0)))
                && !(self.ever_moved_y && (self.is_blocked_dir(st, 0, -1) || self.is_blocked_dir(st, 0, 1)))
        });
        Ok(VisionStep { bits: self.encode_bits(sdx2, sdy2), shift: mco.shift, raw_changes: mco.raw_interior_changes, residual_changes: mco.residual_changes, self_moved, clean_self_move, unobstructed_stay, self_found: self.self_id.is_some(), controllability: self.self_ctrl, contact_pre, ext })
    }

    fn extract_ext(&mut self, cells: &[u8]) -> Option<ExtObs> {
        let (w, h, sid) = (usize::from(self.width), usize::from(self.height), self.self_id.unwrap_or(0));
        let mt = self.tracks.iter().filter(|t| t.id != sid && t.total_moves >= 1).max_by(|a, b| a.motion_ema.total_cmp(&b.motion_ema).then_with(|| a.total_moves.cmp(&b.total_moves)))?;
        self.last_static.copy_from_slice(cells);
        for &c in &mt.cells { self.last_static[usize::from(c)] = 0; }
        if let Some(st) = self.tracks.iter().find(|t| t.id == sid) { for &c in &st.cells { self.last_static[usize::from(c)] = 0; } }
        let (fx, fy) = (f32::from(mt.cx2) * 0.5, f32::from(mt.cy2) * 0.5);
        let (cx, cy) = (fx.round() as i32, fy.round() as i32);
        let (moved_cell, dx_cell, dy_cell) = match self.last_ext {
            Some((pid, px, py)) if pid == mt.id => ((cx != px || cy != py), cx - px, cy - py),
            _ => (false, 0, 0),
        };
        self.last_ext = Some((mt.id, cx, cy));
        const OFFS: [(i32, i32); 8] = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)];
        let mut local8 = [0u8; 8];
        for (i, &(ox, oy)) in OFFS.iter().enumerate() {
            let (nx, ny) = (cx + ox, cy + oy);
            local8[i] = if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 { 1 } else { self.last_static[ny as usize * w + nx as usize] };
        }
        Some(ExtObs { track_id: mt.id, cx, cy, fx, fy, vx_ema: mt.vx_ema * 0.5, vy_ema: mt.vy_ema * 0.5, moved_cell, dx_cell, dy_cell, local8 })
    }

    fn track_val(&self, t: &Track) -> (f32, f32, f32) {
        if self.use_appearance && !self.valence_respawn && t.total_moves == 0 { self.val_net.predict(&t.patch) }
        else { (t.valence, if t.valence != 0.0 { 0.8 } else { 0.0 }, 0.0) }
    }

    fn relax_value_field(&mut self) {
        let (w, h, sid) = (usize::from(self.width), usize::from(self.height), self.self_id.unwrap_or(0));
        let (n, mut src) = (w * h, vec![0.0f32; w * h]);
        self.haz_mask.fill(false);
        let vals: Vec<(usize, f32, f32, f32)> = self.tracks.iter().enumerate().filter(|(_, t)| t.id != sid && t.blocked_hits == 0).map(|(ti, t)| { let (v, c, st) = self.track_val(t); (ti, v, c, st) }).collect();
        let any_good = vals.iter().any(|x| x.1 >= -0.15);
        let max_stale = vals.iter().map(|x| x.3).fold(0.0f32, f32::max);
        for (ti, v, c, stale) in vals {
            if any_good {
                if v >= -0.15 { let d = (v.max(0.0) + 0.35 * (1.0 - c)).max(0.15); for &ci in &self.tracks[ti].cells { src[usize::from(ci)] = d; } }
                else { for &ci in &self.tracks[ti].cells { self.haz_mask[usize::from(ci)] = true; } }
            } else if stale + 1.0 < max_stale { for &ci in &self.tracks[ti].cells { self.haz_mask[usize::from(ci)] = true; } }
            else { let d = (0.25 + 0.04 * stale + 0.15 * (v + 1.0)).max(0.10); for &ci in &self.tracks[ti].cells { src[usize::from(ci)] = d; } }
        }
        if self.td_trace_only {
            for i in 0..n { self.val_field[i] = if self.blocked_cells[i] >= 1 || self.haz_mask[i] { 0.0 } else { src[i] + 0.5 * self.td_val[i].max(0.0) }; }
            return;
        }
        for v in &mut self.val_field { *v *= WAVE_KEEP; }
        let mut buf = vec![0.0f32; n];
        for _ in 0..WAVE_SWEEPS {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let i = row + x;
                    if self.blocked_cells[i] >= 1 || self.haz_mask[i] { buf[i] = 0.0; continue; }
                    let mut mx = 0.0f32;
                    if x > 0 { mx = mx.max(self.val_field[i - 1]); }
                    if x + 1 < w { mx = mx.max(self.val_field[i + 1]); }
                    if y > 0 { mx = mx.max(self.val_field[i - w]); }
                    if y + 1 < h { mx = mx.max(self.val_field[i + w]); }
                    buf[i] = src[i].max(WAVE_GAMMA * mx);
                }
            }
            std::mem::swap(&mut self.val_field, &mut buf);
        }
    }

    pub fn focus_target_f32(&self) -> Option<(f32, f32)> {
        if let Some((ox, oy)) = self.ext_override_f32 { return Some((ox * 2.0, oy * 2.0)); }
        let (bx, by) = self.focus_cell?;
        if let Some(ft) = self.focus_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) {
            Some(((f32::from(ft.cx2) + VEL_LEAD_TICKS * ft.vx_ema).clamp(0.0, f32::from(self.width - 1) * 2.0),
                  (f32::from(ft.cy2) + VEL_LEAD_TICKS * ft.vy_ema).clamp(0.0, f32::from(self.height - 1) * 2.0)))
        } else { Some((f32::from(bx), f32::from(by))) }
    }

    pub fn has_moving_external(&self) -> bool { self.tracks.iter().any(|t| Some(t.id) != self.self_id && t.total_moves >= 1) }

    pub fn score_motion(&self, dx_hat: f32, dy_hat: f32) -> f32 {
        let Some(st) = self.self_track() else { return 0.0; };
        let (step_x, step_y) = quantize_step(dx_hat, dy_hat);
        // Use multi-goal local value field for stationary 2D arenas (ZERO pick_target / ZERO bfs_dir!).
        if (self.use_value_wave || self.td_trace_only) && !self.has_moving_external() && st.area == 1 {
            if step_x == 0 && step_y == 0 { return -0.01; }
            let (nx, ny) = (i32::from(st.min_x) + step_x, i32::from(st.min_y) + step_y);
            if self.is_oob_or_solid(nx, ny) { return -4.0; }
            let ni = ny as usize * usize::from(self.width) + nx as usize;
            return if self.haz_mask[ni] { -12.0 } else { self.val_field[ni] - 0.02 * self.visit_adapt[ni] };
        }
        let Some((fx, fy)) = self.focus_target_f32() else { return 0.0; };
        let (tx, ty) = (fx - f32::from(st.cx2), fy - f32::from(st.cy2));
        let (fx_c, fy_c) = ((fx.round() as i32) / 2, (fy.round() as i32) / 2);
        let (sx_u, sy_u) = if let Some((wx, wy)) = self.wavefront_dir(st, fx_c, fy_c) {
            (if wx != 0 { wx as f32 } else if fx_c == i32::from(st.cx2) / 2 && tx.abs() >= 1.0 { tx.signum() } else { 0.0 },
             if wy != 0 { wy as f32 } else if fy_c == i32::from(st.cy2) / 2 && ty.abs() >= 1.0 { ty.signum() } else { 0.0 })
        } else { (if tx.abs() >= 1.0 { tx.signum() } else { 0.0 }, if ty.abs() >= 1.0 { ty.signum() } else { 0.0 }) };
        let mut sc = sx_u * dx_hat + sy_u * dy_hat - 0.03 * (dx_hat.abs() + dy_hat.abs());
        if step_x != 0 || step_y != 0 {
            let (nx, ny) = self.neighbor_cell(st, step_x, step_y);
            let axis_ok = (!self.ever_moved_x && !self.ever_moved_y) || (step_x != 0 && self.ever_moved_x) || (step_y != 0 && self.ever_moved_y);
            if axis_ok && self.is_oob_or_solid(nx, ny) { sc -= 3.0; }
            if self.is_hazard(st.id, nx, ny) { sc -= 10.0; }
        }
        sc
    }

    fn wavefront_dir(&self, st: &Track, fx_raw: i32, fy_raw: i32) -> Option<(i32, i32)> {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let (sx, sy) = ((i32::from(st.cx2) / 2).clamp(0, w as i32 - 1), (i32::from(st.cy2) / 2).clamp(0, h as i32 - 1));
        let (fx, fy) = (fx_raw.clamp(0, w as i32 - 1), fy_raw.clamp(0, h as i32 - 1));
        if (sx, sy) == (fx, fy) { return None; }
        let (mut dist, mut q, si) = (vec![u16::MAX; w * h], VecDeque::with_capacity(w * h), sy as usize * w + sx as usize);
        dist[fy as usize * w + fx as usize] = 0; q.push_back((fx, fy));
        while let Some((x, y)) = q.pop_front() {
            let d0 = dist[y as usize * w + x as usize]; if d0 >= dist[si] { break; }
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 { continue; }
                let ni = ny as usize * w + nx as usize;
                if dist[ni] == u16::MAX && ((nx, ny) == (sx, sy) || (!self.is_oob_or_solid(nx, ny) && !self.is_hazard(st.id, nx, ny))) { dist[ni] = d0 + 1; q.push_back((nx, ny)); }
            }
        }
        let dc = dist[si]; if dc == u16::MAX { return None; }
        let (mut wx, mut wy, mut first) = (0i32, 0i32, None);
        for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let (nx, ny) = (sx + dx, sy + dy);
            if nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 && dist[ny as usize * w + nx as usize] < dc { wx += dx; wy += dy; if first.is_none() { first = Some((dx, dy)); } }
        }
        if wx == 0 && wy == 0 { first } else { Some((wx.signum(), wy.signum())) }
    }

    fn pick_focus(&self, cells: &[u8]) -> (Option<u32>, Option<(i16, i16)>) {
        let Some(st) = self.self_track() else { return (None, None); };
        let w = usize::from(self.width);
        let mut best: Option<(u32, (i16, i16), f32)> = None;
        let mut fallback_neg: Option<(u32, (i16, i16), f32)> = None;
        for tr in &self.tracks {
            if tr.id == st.id || tr.blocked_hits >= 1 { continue; }
            let (v, c, stale) = self.track_val(tr);
            let ((px, py), d) = tr.cells.iter().map(|&ci| { let (x, y) = ((usize::from(ci) % w) as i16 * 2, (usize::from(ci) / w) as i16 * 2); ((x, y), (i32::from(x) - i32::from(st.cx2)).abs() + (i32::from(y) - i32::from(st.cy2)).abs()) }).min_by_key(|&(_, d)| d).unwrap_or(((tr.cx2, tr.cy2), 99));
            let pt = if tr.total_moves >= 1 { (tr.cx2, tr.cy2) } else { (px, py) };
            if v < -0.15 {
                let fs = v + 0.08 * stale - 0.02 * d as f32;
                if fallback_neg.is_none_or(|(_, _, bs)| fs > bs) { fallback_neg = Some((tr.id, pt, fs)); }
                continue;
            }
            let sc = 4.0 * v + 0.3 * (1.0 - c) + if tr.total_moves >= 1 { 3.0 } else { 0.0 } + 2.5 * tr.motion_ema - 0.04 * d as f32;
            if best.is_none_or(|(_, _, bs)| sc > bs) { best = Some((tr.id, pt, sc)); }
        }
        if let Some((id, c, _)) = best { return (Some(id), Some(c)); }
        if self.use_appearance && !self.valence_respawn && let Some((id, c, _)) = fallback_neg { return (Some(id), Some(c)); }
        let mut cb = None::<((i16, i16), i32)>;
        for (i, &v) in cells.iter().enumerate() {
            if v == 0 || self.blocked_cells[i] >= 1 { continue; }
            let oid = self.prev_owner[i];
            if oid == st.id || (oid != 0 && self.tracks.iter().any(|t| t.id == oid && self.track_val(t).0 < -0.15)) { continue; }
            let (cx2, cy2) = (((i % w) as i16) * 2, ((i / w) as i16) * 2);
            let d = (i32::from(cx2) - i32::from(st.cx2)).abs() + (i32::from(cy2) - i32::from(st.cy2)).abs();
            if cb.is_none_or(|(_, bd)| d < bd) { cb = Some(((cx2, cy2), d)); }
        }
        (None, cb.map(|(c, _)| c))
    }

    fn self_track(&self) -> Option<&Track> { self.self_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) }
    fn neighbor_cell(&self, st: &Track, dx: i32, dy: i32) -> (i32, i32) {
        (if dx > 0 { i32::from(st.max_x) + 1 } else if dx < 0 { i32::from(st.min_x) - 1 } else { i32::from(st.cx2) / 2 },
         if dy > 0 { i32::from(st.max_y) + 1 } else if dy < 0 { i32::from(st.min_y) - 1 } else { i32::from(st.cy2) / 2 })
    }
    fn is_oob_or_solid(&self, x: i32, y: i32) -> bool {
        let (w, h) = (i32::from(self.width), i32::from(self.height));
        x < 0 || y < 0 || x >= w || y >= h || self.blocked_cells[y as usize * w as usize + x as usize] >= 1
    }
    fn is_hazard(&self, sid: u32, x: i32, y: i32) -> bool {
        let (w, h) = (i32::from(self.width), i32::from(self.height));
        if x < 0 || y < 0 || x >= w || y >= h { return false; }
        let oid = self.prev_owner[y as usize * w as usize + x as usize];
        oid != 0 && oid != sid && self.tracks.iter().any(|t| t.id == oid && self.track_val(t).0 < -0.15)
    }
    fn is_blocked_dir(&self, st: &Track, dx: i32, dy: i32) -> bool { let (nx, ny) = self.neighbor_cell(st, dx, dy); self.is_oob_or_solid(nx, ny) }
    fn encode_bits(&self, dx2: i16, dy2: i16) -> [u8; VISUAL_FEAT_DIM] {
        let mut b = [u8::from(dx2 < 0), u8::from(dx2 > 0), u8::from(dy2 < 0), u8::from(dy2 > 0), 0, 0];
        if let Some(st) = self.self_track() { b[4] = ((st.cx2 + st.cy2) & 1) as u8; b[5] = (((st.cx2 >> 1) + (st.cy2 >> 1)) & 1) as u8; }
        b
    }
    fn make_track(&mut self, b: &Blob) -> Track {
        let (id, a) = (self.next_id, usize::from(self.num_actions));
        self.next_id = self.next_id.wrapping_add(1).max(1);
        Track { id, cx2: b.cx2, cy2: b.cy2, min_x: b.min_x, max_x: b.max_x, min_y: b.min_y, max_y: b.max_y, area: b.area, patch: b.patch, cells: b.cells.clone(), vx2: 0, vy2: 0, vx_ema: 0.0, vy_ema: 0.0, motion_ema: 0.0, total_moves: 0, age: 1, act_dx: vec![0.0; a], act_dy: vec![0.0; a], act_cnt: vec![0.0; a], last_act: None, last_dir: (0, 0), diff_chg: 0.0, diff_tot: 0.0, same_chg: 0.0, same_tot: 0.0, valence: 0.0, blocked_hits: 0 }
    }

    /// Single canonical pixel-owner 4-connected contour extractor across the entire crate.
    fn extract_blobs(&self, cells: &[u8]) -> Vec<Blob> {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let (n, mut offset_ids) = (w * h, Vec::new());
        for i in 0..n { if cells[i] == 0 && self.prev_owner[i] != 0 && !offset_ids.contains(&self.prev_owner[i]) { offset_ids.push(self.prev_owner[i]); } }
        let mut seed = vec![0u32; n];
        for i in 0..n {
            if cells[i] == 0 { continue; }
            if self.on_streak[i] >= 2 { seed[i] = self.prev_owner[i]; continue; }
            let (x, y) = (i % w, i / w);
            let nbrs = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
            let off_best = nbrs.into_iter().flatten().filter(|&ni| cells[ni] == 0 && self.prev_owner[ni] != 0).map(|ni| self.prev_owner[ni]).min().unwrap_or(0);
            if off_best != 0 { seed[i] = off_best; continue; }
            let mut cont: Option<(bool, u32)> = None;
            for ni in nbrs.into_iter().flatten() {
                let oid = self.prev_owner[ni];
                if cells[ni] == 1 && self.on_streak[ni] >= 2 && oid != 0 && let Some(tr) = self.tracks.iter().find(|t| t.id == oid) {
                    let had = offset_ids.contains(&oid);
                    if tr.area >= 2 && (tr.total_moves >= 1 || had) && cont.is_none_or(|(bh, bi)| had > bh || (had == bh && oid < bi)) { cont = Some((had, oid)); }
                }
            }
            seed[i] = cont.map_or(0, |(_, id)| id);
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

pub fn quantize_step(dx_hat: f32, dy_hat: f32) -> (i32, i32) {
    if dx_hat.abs() >= dy_hat.abs() { if dx_hat.abs() >= 0.25 { (dx_hat.signum() as i32, 0) } else { (0, 0) } }
    else if dy_hat.abs() >= 0.25 { (0, dy_hat.signum() as i32) } else { (0, 0) }
}
