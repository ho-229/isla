//! Pluggable 2D isotropic visual contour frontend (`VisualFrontend`) for `RelGraph`.
//!
//! Pure sensory-extraction layer (zero value/valence/memory duplication, zero planning):
//! 1. Receives global shift & `self_hint` strictly from [`crate::agency::ReafferenceField`];
//! 2. Topological anti-shatter 4-connected contour extraction (`extract_blobs`) with Gestalt
//!    common-fate healing and multi-source Voronoi contact separation;
//! 3. Track continuity + leading-edge solid obstacle cache (`blocked_cells`);
//! 4. Resolution-invariant foveal log-scale entity-relation coding (`REL_OBS_DIM = 25`),
//!    scale-normalized `4x4` shape patches (`PATCH_DIM = 16`), and proprioceptive self-flow.

use crate::SensoryInput;
use isla_core::CoreError;
use isla_core::memory::PATCH_DIM;
use isla_core::relation::{EntityObs, PairRelObs};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const REL_OBS_DIM: usize = 25;
pub const PROPRIO_DIM: usize = 4;
const MAX_TRACKS: usize = 32;
const MATCH_MAX_L1_2X: i32 = 6;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub id: u32,
    pub cx2: i32,
    pub cy2: i32,
    pub min_x: u16,
    pub max_x: u16,
    pub min_y: u16,
    pub max_y: u16,
    pub area: u16,
    pub patch: [u8; PATCH_DIM],
    pub cells: Vec<u16>,
    pub vx2: i32,
    pub vy2: i32,
    pub vx_ema: f32,
    pub vy_ema: f32,
    pub motion_ema: f32,
    pub total_moves: u32,
    pub age: u32,
}

struct Blob {
    cx2: i32,
    cy2: i32,
    min_x: u16,
    max_x: u16,
    min_y: u16,
    max_y: u16,
    area: u16,
    patch: [u8; PATCH_DIM],
    cells: Vec<u16>,
}

#[derive(Clone, Copy, Debug)]
pub struct VisionStep {
    pub move_dir: (i8, i8),
    pub self_moved: bool,
    pub clean_self_move: bool,
    pub unobstructed_stay: bool,
    pub self_found: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualFrontend {
    width: u16,
    height: u16,
    use_event_driven: bool,
    #[serde(default = "default_true")]
    use_push_prior: bool,
    prev_frame: Vec<u8>,
    prev_self_hint: Option<(i32, i32)>,
    quiet_ticks: u8,
    has_prev: bool,
    next_id: u32,
    on_streak: Vec<u16>,
    prev_owner: Vec<u32>,
    blocked_cells: Vec<u8>,
    tracks: Vec<Track>,
    self_id: Option<u32>,
    ever_moved_x: bool,
    ever_moved_y: bool,
    last_pred_dir: Option<(i32, i32)>,
}

fn default_true() -> bool {
    true
}

impl VisualFrontend {
    pub fn new(width: u16, height: u16, use_event_driven: bool) -> Result<Self, CoreError> {
        let n = usize::from(width) * usize::from(height);
        if n == 0 || n > usize::from(u16::MAX) {
            return Err(CoreError::InvalidDimensions { width, height });
        }
        Ok(Self {
            width,
            height,
            use_event_driven,
            use_push_prior: true,
            prev_frame: vec![0; n],
            prev_self_hint: None,
            quiet_ticks: 0,
            has_prev: false,
            next_id: 1,
            on_streak: vec![0; n],
            prev_owner: vec![0; n],
            blocked_cells: vec![0; n],
            tracks: Vec::new(),
            self_id: None,
            ever_moved_x: false,
            ever_moved_y: false,
            last_pred_dir: None,
        })
    }

    #[inline]
    pub fn with_push_prior(mut self, enabled: bool) -> Self {
        self.use_push_prior = enabled;
        self
    }

    #[inline]
    pub fn has_prev(&self) -> bool {
        self.has_prev
    }
    #[inline]
    pub fn self_id(&self) -> Option<u32> {
        self.self_id
    }
    #[inline]
    pub fn self_found(&self) -> bool {
        self.self_id.is_some()
    }
    #[inline]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }
    #[inline]
    pub fn clear_blocked(&mut self) {
        self.blocked_cells.fill(0);
    }

    pub fn validate_state(&self, width: u16, height: u16) -> Result<(), CoreError> {
        let n = usize::from(width) * usize::from(height);
        if self.width != width
            || self.height != height
            || self.prev_frame.len() != n
            || self.on_streak.len() != n
            || self.prev_owner.len() != n
            || self.blocked_cells.len() != n
        {
            return Err(CoreError::DimensionMismatch {
                expected: (width, height),
                got: (self.width, self.height),
            });
        }
        Ok(())
    }

    pub fn clear_continuity(&mut self) {
        self.has_prev = false;
        self.on_streak.fill(0);
        self.prev_owner.fill(0);
        self.blocked_cells.fill(0);
        self.prev_frame.fill(0);
        self.prev_self_hint = None;
        self.quiet_ticks = 0;
        self.tracks.clear();
        self.self_id = None;
        self.ever_moved_x = false;
        self.ever_moved_y = false;
        self.last_pred_dir = None;
    }

    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        opening.validate(self.width, self.height)?;
        self.clear_continuity();
        for (i, &c) in opening.cells.iter().enumerate() {
            self.on_streak[i] = u16::from(c);
        }
        let blobs = self.extract_blobs(opening.cells);
        self.seed_from_blobs(&blobs);
        self.prev_frame.copy_from_slice(opening.cells);
        Ok(())
    }

    /// Scale-tolerant proprioceptive self-displacement flow (`[vx<0, vx>0, vy<0, vy>0]`).
    pub fn self_proprio_bits_with_hint(
        &self,
        self_hint: Option<(i32, i32)>,
        last_self_id: Option<u32>,
    ) -> Option<[u8; PROPRIO_DIM]> {
        let st = self.resolve_rel_self(self_hint, last_self_id)?;
        Some([
            u8::from(st.vx2 < 0),
            u8::from(st.vx2 > 0),
            u8::from(st.vy2 < 0),
            u8::from(st.vy2 > 0),
        ])
    }

    #[inline]
    fn rel_scale(&self) -> f32 {
        (f32::from(self.width.max(self.height)) / 16.0).max(1.0)
    }

    fn resolve_rel_self(
        &self,
        self_hint: Option<(i32, i32)>,
        last_self_id: Option<u32>,
    ) -> Option<&Track> {
        if let Some(st) = self.self_track() {
            return Some(st);
        }
        if let Some((hx, hy)) = self_hint {
            let max_gap = (2.0 * self.rel_scale()).round() as i32;
            let best = self
                .tracks
                .iter()
                .map(|t| {
                    let gx = if hx < i32::from(t.min_x) {
                        i32::from(t.min_x) - hx
                    } else if hx > i32::from(t.max_x) {
                        hx - i32::from(t.max_x)
                    } else {
                        0
                    };
                    let gy = if hy < i32::from(t.min_y) {
                        i32::from(t.min_y) - hy
                    } else if hy > i32::from(t.max_y) {
                        hy - i32::from(t.max_y)
                    } else {
                        0
                    };
                    (gx + gy, (t.cx2 - hx * 2).abs() + (t.cy2 - hy * 2).abs(), t)
                })
                .filter(|&(g, _, _)| g <= max_gap)
                .min_by_key(|&(g, c, _)| (g, c))
                .map(|(_, _, t)| t);
            if best.is_some() {
                return best;
            }
        }
        last_self_id.and_then(|id| self.tracks.iter().find(|t| t.id == id))
    }

    /// Pure resolution-invariant 25-bit foveal log-scale spatial relation code (~5 active bits):
    /// crisp foveal center (`|u| <= 0.55`) + 1-canonical-unit midfield rings transitioning to
    /// logarithmic periphery, ensuring sharp centering across `16x9`, `32x18`, `64x36`, and beyond.
    pub fn encode_rel_log_scale(ux: f32, uy: f32, cardinal_contact: bool) -> Vec<u8> {
        let ax = ux.abs();
        let ay = uy.abs();
        let r_l1 = ax + ay;
        vec![
            u8::from(ux < -0.55),
            u8::from(ax <= 0.55),
            u8::from(ux > 0.55),
            u8::from(uy < -0.55),
            u8::from(ay <= 0.55),
            u8::from(uy > 0.55),
            u8::from(cardinal_contact),
            u8::from(!cardinal_contact && r_l1 <= 2.10),
            u8::from(!cardinal_contact && r_l1 > 2.10 && r_l1 <= 4.10),
            u8::from(!cardinal_contact && r_l1 > 4.10 && r_l1 <= 7.10),
            u8::from(!cardinal_contact && r_l1 > 7.10),
            u8::from(ax > 0.55 && ax <= 1.55),
            u8::from(ax > 1.55 && ax <= 2.55),
            u8::from(ax > 2.55 && ax <= 3.55),
            u8::from(ax > 3.55 && ax <= 4.55),
            u8::from(ax > 4.55 && ax <= 5.55),
            u8::from(ax > 5.55 && ax <= 7.10),
            u8::from(ax > 7.10),
            u8::from(ay > 0.55 && ay <= 1.55),
            u8::from(ay > 1.55 && ay <= 2.55),
            u8::from(ay > 2.55 && ay <= 3.55),
            u8::from(ay > 3.55 && ay <= 4.55),
            u8::from(ay > 4.55 && ay <= 5.55),
            u8::from(ay > 5.55 && ay <= 7.10),
            u8::from(ay > 7.10),
        ]
    }

    fn scale_norm_patch(&self, tr: &Track) -> Vec<u8> {
        let bw = usize::from(tr.max_x - tr.min_x) + 1;
        let bh = usize::from(tr.max_y - tr.min_y) + 1;
        if bw <= 4 && bh <= 4 {
            return tr.patch.to_vec();
        }
        let w = usize::from(self.width);
        let span = bw.max(bh).max(4);
        let mut patch = vec![0u8; PATCH_DIM];
        for &c in &tr.cells {
            let rx = (usize::from(c) % w) - usize::from(tr.min_x);
            let ry = (usize::from(c) / w) - usize::from(tr.min_y);
            let px = (rx * 4 / span).min(3);
            let py = (ry * 4 / span).min(3);
            patch[py * 4 + px] = 1;
        }
        patch
    }

    fn encode_track_pair_rel(src: &Track, dst: &Track, scale: f32) -> Vec<u8> {
        let ux_raw = (dst.cx2 - src.cx2) as f32 * 0.5 / scale;
        let uy_raw = (dst.cy2 - src.cy2) as f32 * 0.5 / scale;
        let sep_x = dst.min_x > src.max_x || src.min_x > dst.max_x;
        let sep_y = dst.min_y > src.max_y || src.min_y > dst.max_y;
        let cont_gx = if dst.min_x > src.max_x {
            (f32::from(dst.min_x) - f32::from(src.max_x) - 1.0).max(0.0) / scale
        } else if src.min_x > dst.max_x {
            (f32::from(src.min_x) - f32::from(dst.max_x) - 1.0).max(0.0) / scale
        } else {
            0.0
        };
        let cont_gy = if dst.min_y > src.max_y {
            (f32::from(dst.min_y) - f32::from(src.max_y) - 1.0).max(0.0) / scale
        } else if src.min_y > dst.max_y {
            (f32::from(src.min_y) - f32::from(dst.max_y) - 1.0).max(0.0) / scale
        } else {
            0.0
        };
        let cardinal_contact = cont_gx <= 0.15 && cont_gy <= 0.15 && !(sep_x && sep_y);
        Self::encode_rel_log_scale(ux_raw, uy_raw, cardinal_contact)
    }

    /// Strictly read-only anonymous entity-relation extraction returning `(resolved_self_id, entities)`.
    pub fn extract_rel_entities_with_hint(
        &self,
        self_hint: Option<(i32, i32)>,
        last_self_id: Option<u32>,
    ) -> (Option<u32>, Vec<EntityObs>) {
        let Some(st) = self.resolve_rel_self(self_hint, last_self_id) else {
            return (None, Vec::new());
        };
        let scale = self.rel_scale();
        let mut out = Vec::new();
        for tr in &self.tracks {
            if tr.id == st.id {
                continue;
            }
            let rel = Self::encode_track_pair_rel(st, tr, scale);
            out.push(EntityObs {
                id: tr.id,
                content: self.scale_norm_patch(tr),
                rel,
            });
        }
        (Some(st.id), out)
    }

    /// Strictly read-only anonymous directed pairwise relations `rel(src, dst)` among non-self
    /// tracks, reusing the exact same resolution-invariant `REL_OBS_DIM = 25` coding space.
    pub fn extract_pair_rels(
        &self,
        self_hint: Option<(i32, i32)>,
        last_self_id: Option<u32>,
    ) -> Vec<PairRelObs> {
        let self_id = self.resolve_rel_self(self_hint, last_self_id).map(|t| t.id);
        let scale = self.rel_scale();
        let mut out = Vec::new();
        for src in &self.tracks {
            if Some(src.id) == self_id {
                continue;
            }
            for dst in &self.tracks {
                if dst.id == src.id || Some(dst.id) == self_id {
                    continue;
                }
                out.push(PairRelObs {
                    src_id: src.id,
                    dst_id: dst.id,
                    rel: Self::encode_track_pair_rel(src, dst, scale),
                });
            }
        }
        out
    }

    pub fn track_center_cell(&self, id: u32) -> Option<(i32, i32)> {
        self.tracks
            .iter()
            .find(|t| t.id == id)
            .map(|t| (t.cx2 / 2, t.cy2 / 2))
    }

    /// True when the resolved self body is unobstructed along `pred_dir` (always true when
    /// `pred_dir` is `None`, e.g., a passive/stay action that exerts no directional thrust).
    pub fn rel_action_unobstructed(
        &self,
        self_hint: Option<(i32, i32)>,
        last_self_id: Option<u32>,
        pred_dir: Option<(i32, i32)>,
    ) -> bool {
        let Some(st) = self.resolve_rel_self(self_hint, last_self_id) else {
            return false;
        };
        match pred_dir {
            Some((dx, dy)) if dx != 0 || dy != 0 => !self.is_blocked_dir(st, dx, dy),
            _ => true,
        }
    }

    fn seed_from_blobs(&mut self, blobs: &[Blob]) {
        self.tracks.clear();
        self.prev_owner.fill(0);
        for b in blobs.iter().take(MAX_TRACKS) {
            let tr = self.make_track(b);
            for &idx in &b.cells {
                self.prev_owner[usize::from(idx)] = tr.id;
            }
            self.tracks.push(tr);
        }
        self.has_prev = true;
    }

    fn warp(&mut self, gx: i8, gy: i8) {
        if gx == 0 && gy == 0 {
            return;
        }
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let (n, dx, dy) = (w * h, i32::from(gx), i32::from(gy));
        let (mut ns, mut no, mut nb) = (vec![0u16; n], vec![0u32; n], vec![0u8; n]);
        for y in 0..h {
            let sy = y as i32 - dy;
            if sy < 0 || sy >= h as i32 {
                continue;
            }
            for x in 0..w {
                let sx = x as i32 - dx;
                if sx < 0 || sx >= w as i32 {
                    continue;
                }
                let (di, si) = (y * w + x, sy as usize * w + sx as usize);
                ns[di] = self.on_streak[si];
                no[di] = self.prev_owner[si];
                nb[di] = self.blocked_cells[si];
            }
        }
        self.on_streak = ns;
        self.prev_owner = no;
        self.blocked_cells = nb;
        self.tracks.retain_mut(|t| {
            let (x0, x1, y0, y1) = (
                i32::from(t.min_x) + dx,
                i32::from(t.max_x) + dx,
                i32::from(t.min_y) + dy,
                i32::from(t.max_y) + dy,
            );
            if x0 < 0 || y0 < 0 || x1 >= w as i32 || y1 >= h as i32 {
                return false;
            }
            t.min_x = x0 as u16;
            t.max_x = x1 as u16;
            t.min_y = y0 as u16;
            t.max_y = y1 as u16;
            t.cx2 += i32::from(gx) * 2;
            t.cy2 += i32::from(gy) * 2;
            for c in &mut t.cells {
                *c = (((usize::from(*c) / w) as i32 + dy) as usize * w
                    + ((usize::from(*c) % w) as i32 + dx) as usize) as u16;
            }
            true
        });
    }

    pub fn observe(
        &mut self,
        frame: SensoryInput<'_>,
        shift: (i8, i8),
        self_hint: Option<(i32, i32)>,
        pred_dir: Option<(i32, i32)>,
        outcome_silent: bool,
        learn: bool,
        motor_uncertain: bool,
    ) -> Result<VisionStep, CoreError> {
        self.last_pred_dir = pred_dir;
        self.warp(shift.0, shift.1);
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        for i in 0..(w * h) {
            if frame.cells[i] == 1 {
                self.on_streak[i] = self.on_streak[i].saturating_add(1);
            } else {
                self.on_streak[i] = 0;
                self.blocked_cells[i] = 0;
            }
        }
        if self.use_event_driven
            && self.has_prev
            && shift == (0, 0)
            && outcome_silent
            && frame.cells == self.prev_frame.as_slice()
            && self_hint == self.prev_self_hint
            && self.last_pred_dir.is_none()
            && self.quiet_ticks >= 2
        {
            for tr in &mut self.tracks {
                tr.vx2 = 0;
                tr.vy2 = 0;
                tr.vx_ema *= 0.90;
                tr.vy_ema *= 0.90;
                tr.motion_ema *= 0.90;
                tr.age = tr.age.saturating_add(1);
            }
            let unobstructed_stay = self.self_track().is_some_and(|st| {
                (self.ever_moved_x || self.ever_moved_y)
                    && !(self.ever_moved_x
                        && (self.is_blocked_dir(st, -1, 0) || self.is_blocked_dir(st, 1, 0)))
                    && !(self.ever_moved_y
                        && (self.is_blocked_dir(st, 0, -1) || self.is_blocked_dir(st, 0, 1)))
            });
            return Ok(VisionStep {
                move_dir: (0, 0),
                self_moved: false,
                clean_self_move: false,
                unobstructed_stay,
                self_found: self.self_id.is_some(),
            });
        }
        self.quiet_ticks = if self.has_prev
            && shift == (0, 0)
            && outcome_silent
            && frame.cells == self.prev_frame.as_slice()
            && self_hint == self.prev_self_hint
        {
            self.quiet_ticks.saturating_add(1)
        } else {
            0
        };

        let blobs = self.extract_blobs(frame.cells);
        if !self.has_prev {
            self.seed_from_blobs(&blobs);
            self.prev_frame.copy_from_slice(frame.cells);
            self.prev_self_hint = self_hint;
            return Ok(VisionStep {
                move_dir: (0, 0),
                self_moved: false,
                clean_self_move: false,
                unobstructed_stay: false,
                self_found: false,
            });
        }
        self.prev_frame.copy_from_slice(frame.cells);
        self.prev_self_hint = self_hint;

        let match_max_l1 = if w > 24 || h > 24 {
            ((w.max(h) as i32) * 6 / 16).max(MATCH_MAX_L1_2X)
        } else {
            MATCH_MAX_L1_2X
        };
        let mut pairs = Vec::new();
        for (ti, tr) in self.tracks.iter().enumerate() {
            for (bi, bl) in blobs.iter().enumerate() {
                let l1 = (tr.cx2 - bl.cx2).abs() + (tr.cy2 - bl.cy2).abs();
                if l1 > match_max_l1 {
                    continue;
                }
                let da = (i32::from(tr.area) - i32::from(bl.area)).abs();
                let mut cost = l1 + 2 * da;
                if self.self_id == Some(tr.id) {
                    let (ox, oy) = (
                        (tr.cx2 / 2).clamp(0, w as i32 - 1) as usize,
                        (tr.cy2 / 2).clamp(0, h as i32 - 1) as usize,
                    );
                    if frame.cells[oy * w + ox] == 0 {
                        if let Some((pdx, pdy)) = self.last_pred_dir
                            && (bl.cx2 - (tr.cx2 + pdx * 2)).abs()
                                + (bl.cy2 - (tr.cy2 + pdy * 2)).abs()
                                <= 1
                        {
                            cost -= 4;
                        }
                    }
                }
                pairs.push((cost, ti, bi));
            }
        }
        pairs.sort_unstable();
        let (mut tu, mut bu, mut next_tr, mut next_own) = (
            vec![false; self.tracks.len()],
            vec![false; blobs.len()],
            Vec::with_capacity(blobs.len().min(MAX_TRACKS)),
            vec![0u32; w * h],
        );
        let (mut sdx2, mut sdy2, mut sda) = (0i32, 0i32, 0i32);
        for (_, ti, bi) in pairs {
            if tu[ti] || bu[bi] {
                continue;
            }
            tu[ti] = true;
            bu[bi] = true;
            let (mut tr, bl) = (self.tracks[ti].clone(), &blobs[bi]);
            let (dx2, dy2, da) = (
                bl.cx2 - tr.cx2,
                bl.cy2 - tr.cy2,
                (i32::from(bl.area) - i32::from(tr.area)).abs(),
            );
            let moved = dx2 != 0 || dy2 != 0;
            if self.self_id == Some(tr.id) {
                sdx2 = dx2;
                sdy2 = dy2;
                sda = da;
                if da == 0 {
                    self.ever_moved_x |= dx2 != 0;
                    self.ever_moved_y |= dy2 != 0;
                }
            }
            tr.cx2 = bl.cx2;
            tr.cy2 = bl.cy2;
            tr.area = bl.area;
            tr.patch = bl.patch;
            tr.cells = bl.cells.clone();
            tr.min_x = bl.min_x;
            tr.max_x = bl.max_x;
            tr.min_y = bl.min_y;
            tr.max_y = bl.max_y;
            tr.vx2 = dx2;
            tr.vy2 = dy2;
            if da < 2 {
                tr.vx_ema = tr.vx_ema * 0.90 + 0.10 * dx2 as f32;
                tr.vy_ema = tr.vy_ema * 0.90 + 0.10 * dy2 as f32;
                if moved {
                    tr.total_moves = tr.total_moves.saturating_add(1);
                }
            } else {
                tr.vx_ema *= 0.90;
                tr.vy_ema *= 0.90;
            }
            tr.motion_ema = tr.motion_ema * 0.90 + if moved { 0.10 } else { 0.0 };
            tr.age = tr.age.saturating_add(1);
            for &idx in &bl.cells {
                next_own[usize::from(idx)] = tr.id;
            }
            next_tr.push(tr);
        }
        for (bi, bl) in blobs.iter().enumerate() {
            if !bu[bi] && next_tr.len() < MAX_TRACKS {
                let tr = self.make_track(bl);
                for &idx in &bl.cells {
                    next_own[usize::from(idx)] = tr.id;
                }
                next_tr.push(tr);
            }
        }
        self.tracks = next_tr;
        self.prev_owner = next_own;

        // Self binding strictly supplied by `ReafferenceField` (`ZERO` hand-coded controllability heuristic).
        let hint_rad2 = if w > 24 || h > 24 {
            ((w.max(h) as i32) * 2 / 16).max(2) * 2
        } else {
            2
        };
        self.self_id = self_hint.and_then(|(hx, hy)| {
            if hx < 0 || hy < 0 || hx >= w as i32 || hy >= h as i32 {
                return None;
            }
            let hi = (hy as usize * w + hx as usize) as u16;
            self.tracks
                .iter()
                .find(|t| t.cells.contains(&hi))
                .or_else(|| {
                    self.tracks
                        .iter()
                        .filter(|t| (t.cx2 - hx * 2).abs() + (t.cy2 - hy * 2).abs() <= hint_rad2)
                        .min_by_key(|t| (t.cx2 - hx * 2).abs() + (t.cy2 - hy * 2).abs())
                })
                .map(|t| t.id)
        });

        let self_moved = sdx2 != 0 || sdy2 != 0;
        if let Some(st) = self.self_track().cloned() {
            for &c in &st.cells {
                self.blocked_cells[usize::from(c)] = 0;
            }
            if learn
                && !motor_uncertain
                && !self_moved
                && outcome_silent
                && let Some((pdx, pdy)) = self.last_pred_dir
            {
                for (bx, by) in self.leading_edge_cells(&st, pdx, pdy) {
                    if bx >= 0 && by >= 0 && bx < w as i32 && by < h as i32 {
                        let (bi, oid) = (
                            by as usize * w + bx as usize,
                            self.prev_owner[by as usize * w + bx as usize],
                        );
                        if frame.cells[bi] == 1
                            && oid != 0
                            && oid != st.id
                            && self
                                .tracks
                                .iter()
                                .any(|t| t.id == oid && t.motion_ema < 0.05)
                        {
                            self.blocked_cells[bi] =
                                self.blocked_cells[bi].saturating_add(1).min(10);
                        }
                    }
                }
            }
        }

        let clean_self_move = if w > 24 || h > 24 {
            let sc = ((w.max(h) as i32) / 16).max(1);
            self.self_id.is_some()
                && self_moved
                && sda <= sc * 2
                && (sdx2.abs() + sdy2.abs()) <= 4 * sc
        } else {
            self.self_id.is_some() && self_moved && sda == 0 && (sdx2.abs() + sdy2.abs()) <= 4
        };
        let unobstructed_stay = self.self_track().is_some_and(|st| {
            !self_moved
                && sda == 0
                && (self.ever_moved_x || self.ever_moved_y)
                && !(self.ever_moved_x
                    && (self.is_blocked_dir(st, -1, 0) || self.is_blocked_dir(st, 1, 0)))
                && !(self.ever_moved_y
                    && (self.is_blocked_dir(st, 0, -1) || self.is_blocked_dir(st, 0, 1)))
        });
        let move_dir = (sdx2.signum() as i8, sdy2.signum() as i8);
        Ok(VisionStep {
            move_dir,
            self_moved,
            clean_self_move,
            unobstructed_stay,
            self_found: self.self_id.is_some(),
        })
    }

    fn self_track(&self) -> Option<&Track> {
        self.self_id
            .and_then(|id| self.tracks.iter().find(|t| t.id == id))
    }

    fn leading_edge_cells(&self, st: &Track, dx: i32, dy: i32) -> Vec<(i32, i32)> {
        let (w, h) = (i32::from(self.width), i32::from(self.height));
        let mut out = Vec::new();
        for &c in &st.cells {
            let (nx, ny) = (i32::from(c) % w + dx, i32::from(c) / w + dy);
            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                out.push((nx, ny));
            } else {
                let ni = (ny * w + nx) as u16;
                if !st.cells.contains(&ni) {
                    out.push((nx, ny));
                }
            }
        }
        out
    }

    fn is_oob_or_solid(&self, x: i32, y: i32) -> bool {
        let (w, h) = (i32::from(self.width), i32::from(self.height));
        x < 0
            || y < 0
            || x >= w
            || y >= h
            || self.blocked_cells[y as usize * w as usize + x as usize] >= 1
    }

    fn is_blocked_dir(&self, st: &Track, dx: i32, dy: i32) -> bool {
        self.leading_edge_cells(st, dx, dy)
            .into_iter()
            .any(|(nx, ny)| self.is_oob_or_solid(nx, ny))
    }

    fn make_track(&mut self, b: &Blob) -> Track {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        Track {
            id,
            cx2: b.cx2,
            cy2: b.cy2,
            min_x: b.min_x,
            max_x: b.max_x,
            min_y: b.min_y,
            max_y: b.max_y,
            area: b.area,
            patch: b.patch,
            cells: b.cells.clone(),
            vx2: 0,
            vy2: 0,
            vx_ema: 0.0,
            vy_ema: 0.0,
            motion_ema: 0.0,
            total_moves: 0,
            age: 1,
        }
    }

    fn make_blob(&self, pix: Vec<u16>) -> Blob {
        let w = usize::from(self.width);
        let (mut sx, mut sy, mut x0, mut x1, mut y0, mut y1) =
            (0u32, 0u32, self.width, 0u16, self.height, 0u16);
        for &c in &pix {
            let (x, y) = (usize::from(c) % w, usize::from(c) / w);
            sx += x as u32;
            sy += y as u32;
            x0 = x0.min(x as u16);
            x1 = x1.max(x as u16);
            y0 = y0.min(y as u16);
            y1 = y1.max(y as u16);
        }
        let mut patch = [0u8; PATCH_DIM];
        for &c in &pix {
            let (rx, ry) = (
                (usize::from(c) % w) - usize::from(x0),
                (usize::from(c) / w) - usize::from(y0),
            );
            if rx < 4 && ry < 4 {
                patch[ry * 4 + rx] = 1;
            }
        }
        let a = pix.len() as u32;
        Blob {
            cx2: ((sx * 2 + a / 2) / a) as i32,
            cy2: ((sy * 2 + a / 2) / a) as i32,
            min_x: x0,
            max_x: x1,
            min_y: y0,
            max_y: y1,
            area: a as u16,
            patch,
            cells: pix,
        }
    }

    /// Topological anti-shatter 4-connected contour extractor: preserves any 4-connected region
    /// containing `<= 1` prior owner as ONE intact body (eliminating moving-edge splinter artifacts
    /// across resolutions), heals co-moving fragments by Gestalt common fate, and partitions
    /// multi-owner physical contacts cleanly via multi-source Voronoi BFS.
    fn extract_blobs(&self, cells: &[u8]) -> Vec<Blob> {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let n = w * h;
        let mut seed = vec![0u32; n];
        if let Some(st) = self.self_track()
            && st.cells.iter().any(|&c| cells[usize::from(c)] == 0)
        {
            let mut dirs = Vec::with_capacity(5);
            if let Some(pd) = self.last_pred_dir
                && pd != (0, 0)
            {
                dirs.push(pd);
            }
            for d in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                if !dirs.contains(&d) {
                    dirs.push(d);
                }
            }
            let shifted_track_lit = |oid: u32, dx: i32, dy: i32| -> Option<Vec<usize>> {
                let ot = self.tracks.iter().find(|t| t.id == oid)?;
                let mut dst = Vec::with_capacity(ot.cells.len());
                for &oc in &ot.cells {
                    let (ox, oy) = (
                        (usize::from(oc) % w) as i32 + dx,
                        (usize::from(oc) / w) as i32 + dy,
                    );
                    if ox < 0 || oy < 0 || ox >= w as i32 || oy >= h as i32 {
                        return None;
                    }
                    let oi = oy as usize * w + ox as usize;
                    if cells[oi] == 0 {
                        return None;
                    }
                    dst.push(oi);
                }
                Some(dst)
            };
            'self_shift: for allow_blocked in [false, true] {
                for &(dx, dy) in &dirs {
                    let mut shifted = Vec::with_capacity(st.cells.len());
                    let mut pushed_owners: Vec<(u32, Vec<usize>)> = Vec::new();
                    let mut ok = true;
                    for &c in &st.cells {
                        let (nx, ny) = (
                            (usize::from(c) % w) as i32 + dx,
                            (usize::from(c) / w) as i32 + dy,
                        );
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                            ok = false;
                            break;
                        }
                        let ni = ny as usize * w + nx as usize;
                        if cells[ni] == 0 {
                            ok = false;
                            break;
                        }
                        let oid = self.prev_owner[ni];
                        let pushed_ok = if self.use_push_prior && oid != 0 && oid != st.id {
                            if let Some((_, existing)) =
                                pushed_owners.iter().find(|(id, _)| *id == oid)
                            {
                                !existing.is_empty()
                            } else if let Some(dst) = shifted_track_lit(oid, dx, dy)
                                && dst.iter().any(|&oi| {
                                    self.prev_owner[oi] != oid && self.prev_owner[oi] != st.id
                                })
                            {
                                pushed_owners.push((oid, dst));
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if self.blocked_cells[ni] >= 1 && !pushed_ok {
                            let intact_blocked_owner = oid != 0
                                && oid != st.id
                                && self.tracks.iter().find(|t| t.id == oid).is_some_and(|ot| {
                                    ot.cells.iter().all(|&oc| cells[usize::from(oc)] != 0)
                                });
                            if !allow_blocked || intact_blocked_owner {
                                ok = false;
                                break;
                            }
                        }
                        shifted.push(ni);
                    }
                    if ok {
                        for ni in shifted {
                            seed[ni] = st.id;
                        }
                        for (oid, dst) in pushed_owners {
                            for oi in dst {
                                if seed[oi] == 0 {
                                    seed[oi] = oid;
                                }
                            }
                        }
                        break 'self_shift;
                    }
                }
            }
        }
        for i in 0..n {
            if cells[i] == 1 && seed[i] == 0 && self.on_streak[i] >= 2 {
                seed[i] = self.prev_owner[i];
            }
        }
        for i in 0..n {
            if cells[i] == 0 || seed[i] != 0 {
                continue;
            }
            let (x, y) = (i % w, i / w);
            let off_best = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ]
            .into_iter()
            .flatten()
            .filter(|&ni| cells[ni] == 0 && self.prev_owner[ni] != 0)
            .map(|ni| self.prev_owner[ni])
            .min()
            .unwrap_or(0);
            if off_best != 0 {
                seed[i] = off_best;
            }
        }
        let mut seen = vec![false; n];
        let mut owner_map = vec![0u32; n];
        let mut stack = Vec::with_capacity(64);
        let mut q = VecDeque::with_capacity(64);
        let mut out = Vec::new();
        for s in 0..n {
            if cells[s] == 0 || seen[s] {
                continue;
            }
            seen[s] = true;
            stack.push(s);
            let mut comp = Vec::new();
            let mut owners: Vec<u32> = Vec::new();
            while let Some(i) = stack.pop() {
                comp.push(i);
                let sd = seed[i];
                if sd != 0 && !owners.contains(&sd) {
                    owners.push(sd);
                }
                let (x, y) = (i % w, i / w);
                for ni in [
                    (x > 0).then(|| i - 1),
                    (x + 1 < w).then(|| i + 1),
                    (y > 0).then(|| i - w),
                    (y + 1 < h).then(|| i + w),
                ]
                .into_iter()
                .flatten()
                {
                    if cells[ni] == 1 && !seen[ni] {
                        seen[ni] = true;
                        stack.push(ni);
                    }
                }
            }
            if owners.len() <= 1 {
                out.push(self.make_blob(comp.into_iter().map(|i| i as u16).collect()));
                continue;
            }
            owners.sort_unstable();
            let mut remap: Vec<u32> = owners.clone();
            let tr_of = |id: u32| self.tracks.iter().find(|t| t.id == id);
            for i in 0..owners.len() {
                if tr_of(owners[i]).is_none()
                    && let Some(&live) = owners.iter().find(|&&id| tr_of(id).is_some())
                {
                    remap[i] = live;
                }
            }
            for i in 0..owners.len() {
                let Some(ti) = tr_of(owners[i]) else {
                    continue;
                };
                let inst_mv = ti.vx2 != 0 || ti.vy2 != 0;
                let ema_spd = ti.vx_ema.hypot(ti.vy_ema);
                let ti_static = ti.total_moves == 0 && ti.age >= 2 && self.self_id != Some(ti.id);
                if !inst_mv && ema_spd < 0.08 && !ti_static {
                    continue;
                }
                for j in (i + 1)..owners.len() {
                    let Some(tj) = tr_of(owners[j]) else {
                        continue;
                    };
                    let tj_static =
                        tj.total_moves == 0 && tj.age >= 2 && self.self_id != Some(tj.id);
                    let both_static = ti_static && tj_static;
                    let same_inst = inst_mv && ti.vx2 == tj.vx2 && ti.vy2 == tj.vy2;
                    let same_ema = ema_spd >= 0.08
                        && tj.vx_ema.hypot(tj.vy_ema) >= 0.08
                        && (ti.vx_ema - tj.vx_ema).abs() <= 0.06
                        && (ti.vy_ema - tj.vy_ema).abs() <= 0.06;
                    let distinct_self_pair = (self.self_id == Some(ti.id)
                        || self.self_id == Some(tj.id))
                        && ti.age >= 3
                        && tj.age >= 3;
                    if (both_static || same_inst || same_ema) && !distinct_self_pair {
                        let dst = remap[i];
                        let src = remap[j];
                        for r in &mut remap {
                            if *r == src {
                                *r = dst;
                            }
                        }
                    }
                }
            }
            let mut uniq_owners: Vec<u32> = remap.clone();
            uniq_owners.sort_unstable();
            uniq_owners.dedup();
            if uniq_owners.len() <= 1 {
                out.push(self.make_blob(comp.into_iter().map(|i| i as u16).collect()));
                continue;
            }
            let map_owner = |id: u32| -> u32 {
                if id == 0 {
                    0
                } else {
                    owners.binary_search(&id).map_or(id, |idx| remap[idx])
                }
            };
            let mut seeds_in: Vec<(u32, usize)> = Vec::new();
            for &i in &comp {
                let mo = map_owner(seed[i]);
                owner_map[i] = mo;
                if mo != 0 {
                    seeds_in.push((mo, i));
                }
            }
            seeds_in.sort_unstable();
            q.clear();
            for (_, i) in seeds_in {
                q.push_back(i);
            }
            while let Some(u) = q.pop_front() {
                let own = owner_map[u];
                let (x, y) = (u % w, u / w);
                for ni in [
                    (x > 0).then(|| u - 1),
                    (x + 1 < w).then(|| u + 1),
                    (y > 0).then(|| u - w),
                    (y + 1 < h).then(|| u + w),
                ]
                .into_iter()
                .flatten()
                {
                    if cells[ni] == 1 && owner_map[ni] == 0 {
                        owner_map[ni] = own;
                        q.push_back(ni);
                    }
                }
            }
            let mut parts: Vec<Vec<u16>> = vec![Vec::new(); uniq_owners.len()];
            for &i in &comp {
                let own = owner_map[i];
                if let Ok(pi) = uniq_owners.binary_search(&own) {
                    parts[pi].push(i as u16);
                }
                owner_map[i] = 0;
            }
            for pix in parts {
                if !pix.is_empty() {
                    out.push(self.make_blob(pix));
                }
            }
        }
        out
    }
}
