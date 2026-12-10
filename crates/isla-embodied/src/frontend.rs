//! Single unified pluggable 2D isotropic visual/physical prior frontend (`sensory_2d`).
//!
//! Eliminates all duplicate per-stage trackers; owned exclusively by [`crate::EmbodiedAgent`].
//! Combines:
//! 1. Receives global shift & `self_hint` strictly from [`crate::agency::ReafferenceField`]
//!    (ZERO hand-coded `Track::controllability`, ZERO duplicate `MotionCompLayer`!).
//! 2. Pixel-owner 4-connected contour extraction (`extract_blobs`, single implementation!) + `4x4` patch crop.
//! 3. Learned obstacle memory (`blocked_cells`) + [`AppearanceValenceNet`] (default ON; `valence_respawn` legacy opt-in).
//! 4. Persistent multi-goal local 4-neighbor value-wave relaxation (`val_field`) + `visit_adapt`
//!    (plus ablatable `wavefront_dir` BFS and `td_trace_only` modes).
//! 5. Event-driven autonomous external-object observation (`ExtObs`) for `ext_graph` bounce rollout.

use crate::SensoryInput;
use isla_core::CoreError;
use isla_core::graph::Mode;
use isla_core::memory::{AppearanceValenceNet, ContextMemoryZone, EpisodicMemory, PATCH_DIM};
use isla_core::relation::EntityObs;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const VISUAL_FEAT_DIM: usize = 6;
pub const EPI_KEY_DIM: usize = 48;
pub const REL_OBS_DIM: usize = 25;
pub const PROPRIO_DIM: usize = 4;
const MAX_TRACKS: usize = 32;
const MATCH_MAX_L1_2X: i32 = 6;
const VEL_LEAD_TICKS: f32 = 6.0;
const WAVE_GAMMA: f32 = 0.88;
const WAVE_SWEEPS: usize = 14;
const WAVE_KEEP: f32 = 0.25;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub id: u32,
    pub cx2: i32, pub cy2: i32,
    pub min_x: u16, pub max_x: u16, pub min_y: u16, pub max_y: u16, pub area: u16,
    pub patch: [u8; PATCH_DIM], pub cells: Vec<u16>,
    pub vx2: i32, pub vy2: i32, pub vx_ema: f32, pub vy_ema: f32,
    pub motion_ema: f32, pub total_moves: u32, pub age: u32,
    pub valence: f32, pub blocked_hits: u16,
}

impl Track {
    fn box_l1(&self, other: &Self) -> i32 {
        let dx = if self.max_x < other.min_x { i32::from(other.min_x - self.max_x) } else if other.max_x < self.min_x { i32::from(self.min_x - other.max_x) } else { 0 };
        let dy = if self.max_y < other.min_y { i32::from(other.min_y - self.max_y) } else if other.max_y < self.min_y { i32::from(self.min_y - other.max_y) } else { 0 };
        dx + dy
    }
}

struct Blob { cx2: i32, cy2: i32, min_x: u16, max_x: u16, min_y: u16, max_y: u16, area: u16, patch: [u8; PATCH_DIM], cells: Vec<u16> }

#[derive(Clone, Debug)]
pub struct ExtObs {
    pub track_id: u32, pub cx: i32, pub cy: i32, pub fx: f32, pub fy: f32,
    pub vx_ema: f32, pub vy_ema: f32, pub moved_cell: bool, pub dx_cell: i32, pub dy_cell: i32,
    pub local8: [u8; 8],
}

#[derive(Clone, Debug)]
pub struct VisionStep {
    pub bits: [u8; VISUAL_FEAT_DIM],
    pub self_moved: bool,
    pub clean_self_move: bool,
    pub unobstructed_stay: bool,
    pub self_found: bool,
    pub contact_pre: Option<(f32, f32, bool)>,
    pub contact_epi: Option<(f32, f32, bool, f32)>,
    pub ext: Option<ExtObs>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualFrontend {
    width: u16, height: u16,
    valence_respawn: bool, use_appearance: bool, use_value_wave: bool, td_trace_only: bool,
    #[serde(default)] use_episodic: bool, #[serde(default)] use_cost_gate: bool, #[serde(default)] use_wm_zone: bool, #[serde(default)] wm_relevance_gated: bool,
    val_net: AppearanceValenceNet, epi_mem: EpisodicMemory, ctx_rel: EpisodicMemory, wm_zone: ContextMemoryZone,
    #[serde(default)] wm_cand: [u8; 32], #[serde(default)] wm_cand_active: bool, #[serde(default)] wm_rejected: u64, #[serde(default)] wm_promotions: u64,
    #[serde(default)] mem_auth: f32, #[serde(default)] mem_distrust: bool,
    #[serde(default)] use_event_driven: bool, #[serde(default)] use_neural_replay: bool, #[serde(default)] no_shatter_blobs: bool,
    #[serde(default)] prev_frame: Vec<u8>, #[serde(default)] prev_self_hint: Option<(i32, i32)>, #[serde(default)] quiet_val_ticks: u8, #[serde(default)] sham_rng: u64,
    has_prev: bool, next_id: u32,
    on_streak: Vec<u16>, prev_owner: Vec<u32>, blocked_cells: Vec<u8>,
    val_field: Vec<f32>, #[serde(default)] cell_effort: Vec<f32>, haz_mask: Vec<bool>, visit_adapt: Vec<f32>, td_val: Vec<f32>, td_elig: Vec<f32>,
    last_static: Vec<u8>,
    tracks: Vec<Track>,
    self_id: Option<u32>, self_ctrl: f32,
    ever_moved_x: bool, ever_moved_y: bool,
    focus_id: Option<u32>, focus_cell: Option<(i32, i32)>,
    ext_override_f32: Option<(f32, f32)>,
    last_pred_dir: Option<(i32, i32)>,
    last_ext: Option<(u32, i32, i32)>,
    pub respawn_triggers: u64,
}

impl VisualFrontend {
    #[allow(clippy::too_many_arguments)]
    pub fn new(width: u16, height: u16, seed: u64, mode: Mode,
               valence_respawn: bool, use_appearance: bool, use_value_wave: bool, td_trace_only: bool,
               use_episodic: bool, use_dg_sep: bool, use_cost_gate: bool, use_wm_zone: bool, wm_event_gated: bool, wm_relevance_gated: bool) -> Result<Self, CoreError> {
        let n = usize::from(width) * usize::from(height);
        if n == 0 || n > usize::from(u16::MAX) { return Err(CoreError::InvalidDimensions { width, height }); }
        Ok(Self {
            width, height, valence_respawn, use_appearance, use_value_wave, td_trace_only, use_episodic, use_cost_gate, use_wm_zone, wm_relevance_gated,
            val_net: AppearanceValenceNet::new(seed, mode), epi_mem: EpisodicMemory::new(EPI_KEY_DIM, 2, seed ^ 0x41e0_a5a5, mode, use_dg_sep),
            ctx_rel: EpisodicMemory::new(32, 2, seed ^ 0x41e0_c7e1, mode, use_dg_sep),
            wm_zone: ContextMemoryZone::new(32, 0.975, 0.25, mode).with_event_gate(wm_event_gated),
            wm_cand: [0u8; 32], wm_cand_active: false, wm_rejected: 0, wm_promotions: 0,
            mem_auth: 0.0, mem_distrust: false, use_event_driven: false, use_neural_replay: false, no_shatter_blobs: false, prev_frame: vec![0; n], prev_self_hint: None, quiet_val_ticks: 0, sham_rng: seed ^ 0x54a0_1234, has_prev: false, next_id: 1,
            on_streak: vec![0; n], prev_owner: vec![0; n], blocked_cells: vec![0; n],
            val_field: vec![0.0; n], cell_effort: vec![0.0; n], haz_mask: vec![false; n], visit_adapt: vec![0.0; n], td_val: vec![0.0; n], td_elig: vec![0.0; n],
            last_static: vec![0; n], tracks: Vec::new(), self_id: None, self_ctrl: 0.0,
            ever_moved_x: false, ever_moved_y: false, focus_id: None, focus_cell: None,
            ext_override_f32: None, last_pred_dir: None, last_ext: None, respawn_triggers: 0,
        })
    }

    pub fn self_found(&self) -> bool { self.self_id.is_some() }
    pub fn tracks(&self) -> &[Track] { &self.tracks }
    /// Strictly read-only camera-compensated proprioceptive self-displacement flow (`[vx<0, vx>0, vy<0, vy>0]`).
    pub fn self_proprio_bits(&self) -> Option<[u8; PROPRIO_DIM]> {
        self.self_proprio_bits_with_hint(None, None)
    }
    /// Opt-in scale-tolerant proprioceptive self-displacement flow for `RelGraph` (never alters legacy `observe`).
    pub fn self_proprio_bits_with_hint(&self, self_hint: Option<(i32, i32)>, last_self_id: Option<u32>) -> Option<[u8; PROPRIO_DIM]> {
        let st = self.resolve_rel_self(self_hint, last_self_id)?;
        Some([u8::from(st.vx2 < 0), u8::from(st.vx2 > 0), u8::from(st.vy2 < 0), u8::from(st.vy2 > 0)])
    }
    #[inline]
    fn rel_scale(&self) -> f32 {
        (f32::from(self.width.max(self.height)) / 16.0).max(1.0)
    }
    fn resolve_rel_self(&self, self_hint: Option<(i32, i32)>, last_self_id: Option<u32>) -> Option<&Track> {
        if let Some(st) = self.self_track() {
            return Some(st);
        }
        if let Some((hx, hy)) = self_hint {
            let max_gap = (2.0 * self.rel_scale()).round() as i32;
            let best = self.tracks.iter()
                .map(|t| {
                    let gx = if hx < i32::from(t.min_x) { i32::from(t.min_x) - hx } else if hx > i32::from(t.max_x) { hx - i32::from(t.max_x) } else { 0 };
                    let gy = if hy < i32::from(t.min_y) { i32::from(t.min_y) - hy } else if hy > i32::from(t.max_y) { hy - i32::from(t.max_y) } else { 0 };
                    (gx + gy, (t.cx2 - hx * 2).abs() + (t.cy2 - hy * 2).abs(), t)
                })
                .filter(|&(g, _, _)| g <= max_gap)
                .min_by_key(|&(g, c, _)| (g, c))
                .map(|(_, _, t)| t);
            if best.is_some() { return best; }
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
    /// Strictly read-only anonymous entity-relation observations relative to the online-discovered
    /// `self_track` (resolution-invariant foveal log-scale coding, zero object labels/absolute coords).
    pub fn extract_rel_entities(&self) -> Vec<EntityObs> {
        self.extract_rel_entities_with_hint(None, None).1
    }
    /// Opt-in scale-tolerant entity-relation extraction returning `(resolved_self_id, resolved_self_hint, entities)`.
    pub fn extract_rel_entities_with_hint(&self, self_hint: Option<(i32, i32)>, last_self_id: Option<u32>) -> (Option<u32>, Vec<EntityObs>) {
        let Some(st) = self.resolve_rel_self(self_hint, last_self_id) else {
            return (None, Vec::new());
        };
        let scale = self.rel_scale();
        let mut out = Vec::new();
        for tr in &self.tracks {
            if tr.id == st.id { continue; }
            let ux_raw = (tr.cx2 - st.cx2) as f32 * 0.5 / scale;
            let uy_raw = (tr.cy2 - st.cy2) as f32 * 0.5 / scale;
            let sep_x = tr.min_x > st.max_x || st.min_x > tr.max_x;
            let sep_y = tr.min_y > st.max_y || st.min_y > tr.max_y;
            let cont_gx = if tr.min_x > st.max_x {
                (f32::from(tr.min_x) - f32::from(st.max_x) - 1.0).max(0.0) / scale
            } else if st.min_x > tr.max_x {
                (f32::from(st.min_x) - f32::from(tr.max_x) - 1.0).max(0.0) / scale
            } else {
                0.0
            };
            let cont_gy = if tr.min_y > st.max_y {
                (f32::from(tr.min_y) - f32::from(st.max_y) - 1.0).max(0.0) / scale
            } else if st.min_y > tr.max_y {
                (f32::from(st.min_y) - f32::from(tr.max_y) - 1.0).max(0.0) / scale
            } else {
                0.0
            };
            let cardinal_contact = cont_gx <= 0.15 && cont_gy <= 0.15 && !(sep_x && sep_y);
            let rel = Self::encode_rel_log_scale(ux_raw, uy_raw, cardinal_contact);
            out.push(EntityObs { id: tr.id, content: self.scale_norm_patch(tr), rel });
        }
        (Some(st.id), out)
    }
    pub fn blocked_cells(&self) -> &[u8] { &self.blocked_cells }
    pub fn on_streak(&self) -> &[u16] { &self.on_streak }
    pub fn haz_mask(&self) -> &[bool] { &self.haz_mask }
    pub fn cell_effort(&self) -> &[f32] { &self.cell_effort }
    pub fn track_center_cell(&self, id: u32) -> Option<(i32, i32)> {
        self.tracks.iter().find(|t| t.id == id).map(|t| (t.cx2 / 2, t.cy2 / 2))
    }
    /// True when the resolved self body is unobstructed along `pred_dir` (always true when
    /// `pred_dir` is `None`, e.g., a passive/stay action that exerts no directional thrust).
    pub fn rel_action_unobstructed(&self, self_hint: Option<(i32, i32)>, last_self_id: Option<u32>, pred_dir: Option<(i32, i32)>) -> bool {
        let Some(st) = self.resolve_rel_self(self_hint, last_self_id) else { return false; };
        match pred_dir {
            Some((dx, dy)) if dx != 0 || dy != 0 => !self.is_blocked_dir(st, dx, dy),
            _ => true,
        }
    }
    pub fn self_id(&self) -> Option<u32> { self.self_id }
    pub fn track_valence(&self, t: &Track) -> (f32, f32, f32) { self.track_val(t) }
    pub fn has_focus(&self) -> bool { self.focus_cell.is_some() || self.tracks.iter().any(|t| Some(t.id) != self.self_id && t.blocked_hits == 0) }
    pub fn self_ctrl(&self) -> f32 { self.self_ctrl }
    pub fn trying_to_move(&self) -> bool { self.last_pred_dir.is_some() }
    pub fn set_last_pred_dir(&mut self, dir: Option<(i32, i32)>) { self.last_pred_dir = dir; }
    pub fn set_ext_override(&mut self, tgt: Option<(f32, f32)>) { self.ext_override_f32 = tgt; }
    pub fn set_memory_gate(&mut self, auth: f32, distrust: bool) { self.mem_auth = auth; self.mem_distrust = distrust; }
    pub fn with_stage64(mut self, event_driven: bool, neural_replay: bool) -> Self { self.use_event_driven = event_driven; self.use_neural_replay = neural_replay; self.val_net = self.val_net.with_event_driven(event_driven); self.epi_mem = self.epi_mem.with_event_driven(event_driven).with_replay(neural_replay); self.ctx_rel = self.ctx_rel.with_event_driven(event_driven); self }
    pub fn with_stage65(mut self, plastic: bool, no_homeo: bool, no_third: bool) -> Self { self.val_net = self.val_net.with_plastic_cortex(plastic, no_homeo, no_third); self }
    pub fn with_no_shatter_blobs(mut self, enabled: bool) -> Self { self.no_shatter_blobs = enabled; self }
    pub fn episodic(&self) -> &EpisodicMemory { &self.epi_mem }
    pub fn val_net(&self) -> &AppearanceValenceNet { &self.val_net }
    pub fn val_net_predict(&self, patch: &[u8; PATCH_DIM]) -> (f32, f32, f32) { self.val_net.predict(patch) }
    pub fn set_use_episodic(&mut self, enabled: bool) { self.use_episodic = enabled; }
    pub fn replay_consolidate(&mut self, pulses: usize, sham_random: bool) -> u64 {
        if !self.use_neural_replay && !sham_random { return 0; }
        let mut accepted = 0u64;
        for _ in 0..pulses {
            if sham_random {
                let mut ph = [0u8; PATCH_DIM];
                for b in &mut ph { self.sham_rng = self.sham_rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1); *b = u8::from((self.sham_rng >> 62) == 0); }
                self.val_net.update_replay(&ph, if (self.sham_rng >> 61) & 1 == 0 { 1.0 } else { -1.0 }, 0.30); accepted += 1;
            } else if let Some((kh, vh, _)) = self.epi_mem.reactivate_one() {
                let mut ph = [0u8; PATCH_DIM]; ph.copy_from_slice(&kh[32..48]); self.val_net.update_replay(&ph, vh, 0.30); accepted += 1;
            }
        }
        if accepted > 0 { self.quiet_val_ticks = 0; }
        accepted
    }
    pub fn wm_zone(&self) -> &ContextMemoryZone { &self.wm_zone }
    pub fn wm_rejected_writes(&self) -> u64 { self.wm_rejected }
    pub fn wm_promotions(&self) -> u64 { self.wm_promotions }
    pub fn wm_cue_relevance(&self, ctx32: &[u8]) -> f32 { if ctx32.len() == 32 { self.ctx_rel.query_signed(ctx32).1 } else { 0.0 } }
    pub fn self_adjacent_object(&self) -> bool { self.self_track().is_some_and(|s| s.area > 1 || self.tracks.iter().any(|t| t.id != s.id && t.box_l1(s) <= 1)) }
    pub fn query_episode(&self, key: &[u8]) -> (f32, f32) { self.epi_mem.query_signed(key) }
    pub fn cell_effort_at(&self, x: usize, y: usize) -> f32 { let (w, h) = (usize::from(self.width), usize::from(self.height)); if x < w && y < h { self.cell_effort[y * w + x] } else { 0.0 } }
    fn raw_scene_context_32(&self) -> [u8; 32] {
        let (w, h, mut ctx) = (usize::from(self.width), usize::from(self.height), [0u8; 32]);
        for tr in &self.tracks {
            if Some(tr.id) == self.self_id || tr.total_moves != 0 || tr.area < 4 { continue; }
            for &ci in &tr.cells { let (gx, gy) = (((usize::from(ci) % w) * 4) / w, ((usize::from(ci) / w) * 4) / h); ctx[gy * 4 + gx] = 1; }
            for i in 0..PATCH_DIM { ctx[16 + i] |= tr.patch[i]; }
        }
        ctx
    }
    pub fn epi_key_for_patch(&self, patch: &[u8; PATCH_DIM]) -> [u8; EPI_KEY_DIM] {
        let mut key = [0u8; EPI_KEY_DIM];
        if self.use_wm_zone { self.wm_zone.write_bits_into(&mut key[..32]); }
        else { key[..32].copy_from_slice(&self.raw_scene_context_32()); }
        key[32..48].copy_from_slice(patch); key
    }
    pub fn migrate_and_validate(&mut self, width: u16, height: u16) -> Result<(), CoreError> {
        let n = usize::from(width) * usize::from(height);
        if self.width != width || self.height != height || self.on_streak.len() != n || self.prev_owner.len() != n || self.blocked_cells.len() != n || self.val_field.len() != n || self.haz_mask.len() != n || self.visit_adapt.len() != n || self.td_val.len() != n || self.td_elig.len() != n || self.last_static.len() != n {
            return Err(CoreError::DimensionMismatch { expected: (width, height), got: (self.width, self.height) });
        }
        if self.prev_frame.is_empty() { self.prev_frame = vec![0; n]; } else if self.prev_frame.len() != n { return Err(CoreError::Serialization("VisualFrontend prev_frame mismatch".into())); }
        if self.cell_effort.is_empty() { self.cell_effort = vec![0.0; n]; } else if self.cell_effort.len() != n { return Err(CoreError::Serialization("VisualFrontend cell_effort mismatch".into())); }
        self.val_net.migrate_and_validate()
    }
    pub fn static_frame(&self) -> &[u8] { &self.last_static }
    pub fn self_axes(&self) -> (bool, bool, Option<(f32, f32)>) {
        (self.ever_moved_x, self.ever_moved_y, self.self_track().map(|s| (s.cx2 as f32 * 0.5, s.cy2 as f32 * 0.5)))
    }
    pub fn clear_blocked(&mut self) { self.blocked_cells.fill(0); for tr in &mut self.tracks { tr.blocked_hits = 0; } }

    fn step_wm_gated(&mut self, c: &[u8; 32]) {
        if c.iter().all(|&b| b == 0) { self.wm_zone.step(c); return; }
        let cur = self.wm_zone.active_bits();
        if !self.wm_relevance_gated || !self.wm_zone.is_active() || cur.as_slice() == c { self.wm_zone.step(c); return; }
        if self.ctx_rel.query_signed(&cur).1 < 0.25 || self.ctx_rel.query_signed(c).1 >= 0.25 { self.wm_zone.step(c); self.wm_cand.fill(0); self.wm_cand_active = false; }
        else { self.wm_zone.step(&[0u8; 32]); self.wm_cand.copy_from_slice(c); self.wm_cand_active = true; self.wm_rejected = self.wm_rejected.saturating_add(1); }
    }
    pub fn clear_continuity(&mut self) {
        self.has_prev = false;
        self.on_streak.fill(0); self.prev_owner.fill(0); self.blocked_cells.fill(0);
        self.val_field.fill(0.0); self.haz_mask.fill(false); self.visit_adapt.fill(0.0); self.td_elig.fill(0.0);
        self.last_static.fill(0); self.prev_frame.fill(0); self.prev_self_hint = None; self.quiet_val_ticks = 0; self.tracks.clear(); self.self_id = None; self.self_ctrl = 0.0;
        self.ever_moved_x = false; self.ever_moved_y = false; self.focus_id = None; self.focus_cell = None;
        self.ext_override_f32 = None; self.last_pred_dir = None; self.last_ext = None; self.wm_zone.clear(); self.wm_cand.fill(0); self.wm_cand_active = false;
    }

    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        self.has_prev = false;
        self.on_streak.fill(0); self.prev_owner.fill(0); self.blocked_cells.fill(0);
        self.val_field.fill(0.0); self.haz_mask.fill(false); self.visit_adapt.fill(0.0); self.td_elig.fill(0.0);
        self.last_static.fill(0); self.prev_frame.fill(0); self.prev_self_hint = None; self.quiet_val_ticks = 0; self.tracks.clear(); self.self_id = None; self.self_ctrl = 0.0;
        self.ever_moved_x = false; self.ever_moved_y = false; self.focus_id = None; self.focus_cell = None;
        self.ext_override_f32 = None; self.last_pred_dir = None; self.last_ext = None; self.wm_zone.clear(); self.wm_cand.fill(0); self.wm_cand_active = false;
        for (i, &c) in opening.cells.iter().enumerate() { self.on_streak[i] = u16::from(c); }
        let blobs = self.extract_blobs(opening.cells);
        self.seed_from_blobs(&blobs); self.prev_frame.copy_from_slice(opening.cells);
        if self.use_wm_zone { let c = self.raw_scene_context_32(); self.step_wm_gated(&c); }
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
            t.cx2 += i32::from(gx) * 2; t.cy2 += i32::from(gy) * 2;
            for c in &mut t.cells { *c = (((usize::from(*c) / w) as i32 + dy) as usize * w + ((usize::from(*c) % w) as i32 + dx) as usize) as u16; }
            true
        });
        if let Some((_, ref mut ex, ref mut ey)) = self.last_ext { *ex += dx; *ey += dy; }
    }

    pub fn aligned_with_focus(&self) -> bool {
        let (Some(st), Some((fx, fy))) = (self.self_track(), self.focus_target_f32()) else { return false; };
        let (tx, ty) = (fx - st.cx2 as f32, fy - st.cy2 as f32);
        let ok_x = tx.abs() < 1.0 || (tx < 0.0 && self.is_blocked_dir(st, -1, 0)) || (tx > 0.0 && self.is_blocked_dir(st, 1, 0));
        let ok_y = ty.abs() < 1.0 || (ty < 0.0 && self.is_blocked_dir(st, 0, -1)) || (ty > 0.0 && self.is_blocked_dir(st, 0, 1));
        if self.ever_moved_x && !self.ever_moved_y { ok_x } else if self.ever_moved_y && !self.ever_moved_x { ok_y } else { tx.abs() < 1.0 && ty.abs() < 1.0 }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe(&mut self, frame: SensoryInput<'_>, shift: (i8, i8), self_hint: Option<(i32, i32)>, self_ctrl: f32, utility: f32, effort: f32, learn: bool, graph_uncertain: bool) -> Result<VisionStep, CoreError> {
        self.warp(shift.0, shift.1);
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        for i in 0..(w * h) {
            if frame.cells[i] == 1 { self.on_streak[i] = self.on_streak[i].saturating_add(1); } else { self.on_streak[i] = 0; self.blocked_cells[i] = 0; }
        }
        if self.use_event_driven && self.has_prev && shift == (0, 0) && utility == 0.0 && effort == 0.0 && frame.cells == self.prev_frame.as_slice() && self_hint == self.prev_self_hint && self.last_pred_dir.is_none() && self.quiet_val_ticks >= 2 {
            if self.use_wm_zone { let c = self.raw_scene_context_32(); self.step_wm_gated(&c); }
            for tr in &mut self.tracks { tr.vx2 = 0; tr.vy2 = 0; tr.vx_ema *= 0.90; tr.vy_ema *= 0.90; tr.motion_ema *= 0.90; tr.age = tr.age.saturating_add(1); }
            for a in &mut self.visit_adapt { *a *= 0.80; }
            for e in &mut self.td_elig { *e *= 0.85; }
            if learn && self.use_cost_gate { for ce in &mut self.cell_effort { if *ce > 0.0 { *ce *= 0.9996; if *ce < 1e-5 { *ce = 0.0; } } } }
            if let Some(st) = self.self_track().cloned() { let si = usize::from(st.min_y) * w + usize::from(st.min_x); self.visit_adapt[si] = (self.visit_adapt[si] + 0.30).min(2.0); self.td_elig[si] = 1.0; }
            let ext = self.extract_ext(frame.cells);
            (self.focus_id, self.focus_cell) = self.pick_focus(frame.cells);
            let unobstructed_stay = self.self_track().is_some_and(|st| (self.ever_moved_x || self.ever_moved_y) && !(self.ever_moved_x && (self.is_blocked_dir(st, -1, 0) || self.is_blocked_dir(st, 1, 0))) && !(self.ever_moved_y && (self.is_blocked_dir(st, 0, -1) || self.is_blocked_dir(st, 0, 1))));
            return Ok(VisionStep { bits: self.encode_bits(0, 0), self_moved: false, clean_self_move: false, unobstructed_stay, self_found: self.self_id.is_some(), contact_pre: None, contact_epi: None, ext });
        }
        self.quiet_val_ticks = if self.has_prev && shift == (0, 0) && utility == 0.0 && effort == 0.0 && frame.cells == self.prev_frame.as_slice() && self_hint == self.prev_self_hint { self.quiet_val_ticks.saturating_add(1) } else { 0 };
        let blobs = self.extract_blobs(frame.cells);
        if !self.has_prev {
            self.seed_from_blobs(&blobs); self.prev_frame.copy_from_slice(frame.cells); self.prev_self_hint = self_hint;
            return Ok(VisionStep { bits: self.encode_bits(0, 0), self_moved: false, clean_self_move: false, unobstructed_stay: false, self_found: false, contact_pre: None, contact_epi: None, ext: None });
        }
        self.prev_frame.copy_from_slice(frame.cells); self.prev_self_hint = self_hint;

        let match_max_l1 = if w > 24 || h > 24 { ((w.max(h) as i32) * 6 / 16).max(MATCH_MAX_L1_2X) } else { MATCH_MAX_L1_2X };
        let mut pairs = Vec::new();
        for (ti, tr) in self.tracks.iter().enumerate() {
            for (bi, bl) in blobs.iter().enumerate() {
                let l1 = (tr.cx2 - bl.cx2).abs() + (tr.cy2 - bl.cy2).abs();
                if l1 > match_max_l1 { continue; }
                let da = (i32::from(tr.area) - i32::from(bl.area)).abs();
                let mut cost = l1 + 2 * da;
                if self.self_id == Some(tr.id) {
                    let (ox, oy) = ((tr.cx2 / 2).clamp(0, w as i32 - 1) as usize, (tr.cy2 / 2).clamp(0, h as i32 - 1) as usize);
                    if frame.cells[oy * w + ox] == 0 {
                        if let Some((pdx, pdy)) = self.last_pred_dir && (bl.cx2 - (tr.cx2 + pdx * 2)).abs() + (bl.cy2 - (tr.cy2 + pdy * 2)).abs() <= 1 { cost -= 4; }
                        else if utility != 0.0 && l1 <= 2 && da == 0 { cost -= 3; }
                    }
                }
                pairs.push((cost, ti, bi));
            }
        }
        pairs.sort_unstable();
        let (mut tu, mut bu, mut next_tr, mut next_own) = (vec![false; self.tracks.len()], vec![false; blobs.len()], Vec::with_capacity(blobs.len().min(MAX_TRACKS)), vec![0u32; w * h]);
        let (mut sdx2, mut sdy2, mut sda) = (0i32, 0i32, 0i32);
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
                tr.vx_ema = tr.vx_ema * 0.90 + 0.10 * dx2 as f32;
                tr.vy_ema = tr.vy_ema * 0.90 + 0.10 * dy2 as f32;
                if moved { tr.total_moves = tr.total_moves.saturating_add(1); }
            } else { tr.vx_ema *= 0.90; tr.vy_ema *= 0.90; }
            tr.motion_ema = tr.motion_ema * 0.90 + if moved { 0.10 } else { 0.0 };
            tr.age = tr.age.saturating_add(1);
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

        // Self binding strictly supplied by `ReafferenceField` (`ZERO` hand-coded controllability heuristic).
        let hint_rad2 = if w > 24 || h > 24 { ((w.max(h) as i32) * 2 / 16).max(2) * 2 } else { 2 };
        self.self_id = self_hint.and_then(|(hx, hy)| {
            if hx < 0 || hy < 0 || hx >= w as i32 || hy >= h as i32 { return None; }
            let hi = (hy as usize * w + hx as usize) as u16;
            self.tracks.iter().find(|t| t.cells.contains(&hi))
                .or_else(|| self.tracks.iter().filter(|t| (t.cx2 - hx * 2).abs() + (t.cy2 - hy * 2).abs() <= hint_rad2)
                    .min_by_key(|t| (t.cx2 - hx * 2).abs() + (t.cy2 - hy * 2).abs()))
                .map(|t| t.id)
        });
        self.self_ctrl = if self.self_id.is_some() { self_ctrl } else { 0.0 };
        if self.use_wm_zone { let c = self.raw_scene_context_32(); self.step_wm_gated(&c); }

        for a in &mut self.visit_adapt { *a *= 0.80; }
        for e in &mut self.td_elig { *e *= 0.85; }
        if learn && self.use_cost_gate { for ce in &mut self.cell_effort { if *ce > 0.0 { *ce *= 0.9996; if *ce < 1e-5 { *ce = 0.0; } } } }
        let (self_moved, mut contact_pre, mut contact_epi) = (sdx2 != 0 || sdy2 != 0, None, None);
        if let Some(st) = self.self_track().cloned() {
            for &c in &st.cells { self.blocked_cells[usize::from(c)] = 0; }
            let si = usize::from(st.min_y) * w + usize::from(st.min_x);
            self.visit_adapt[si] = (self.visit_adapt[si] + 0.30).min(2.0);
            self.td_elig[si] = 1.0;
            if learn && self.use_cost_gate && (self_moved || effort > 0.0) { self.cell_effort[si] = 0.25 * self.cell_effort[si] + 0.75 * effort.clamp(0.0, 2.0); }
            if learn && utility != 0.0 {
                for i in 0..(w * h) { if self.td_elig[i] > 0.01 { self.td_val[i] = (self.td_val[i] * 0.95 + 0.25 * utility * self.td_elig[i]).clamp(-1.0, 1.0); } }
            }
            if learn && !graph_uncertain && !self_moved && utility == 0.0 && let Some((pdx, pdy)) = self.last_pred_dir {
                for (bx, by) in self.leading_edge_cells(&st, pdx, pdy) {
                    if bx >= 0 && by >= 0 && bx < w as i32 && by < h as i32 {
                        let (bi, oid) = (by as usize * w + bx as usize, self.prev_owner[by as usize * w + bx as usize]);
                        if frame.cells[bi] == 1 && oid != 0 && oid != st.id && let Some(tr) = self.tracks.iter_mut().find(|t| t.id == oid) && tr.motion_ema < 0.05 {
                            self.blocked_cells[bi] = self.blocked_cells[bi].saturating_add(1).min(10);
                            tr.blocked_hits = tr.blocked_hits.saturating_add(1).min(10);
                            tr.valence = tr.valence.min(0.0);
                        }
                    }
                }
            }
            if utility != 0.0 {
                let sign = utility.signum();
                let hit_vt = vanished.iter().find(|vt| vt.id != st.id && st.cells.iter().any(|c| vt.cells.contains(c)))
                    .or_else(|| vanished.iter().find(|vt| vt.id != st.id && vt.box_l1(&st) <= 1));
                if let Some(vt) = hit_vt {
                    if self.use_appearance && !self.valence_respawn {
                        let sem_pre = self.val_net.predict(&vt.patch).0;
                        if self.use_episodic {
                            let key = self.epi_key_for_patch(&vt.patch);
                            let (pv, pc) = self.epi_mem.query_signed(&key);
                            let cand_surp = learn && self.use_wm_zone && self.wm_relevance_gated && self.wm_cand_active && pc >= 0.45 && pv.abs() >= 0.25 && pv * utility < 0.0;
                            let (ev, ec, eh) = if cand_surp {
                                self.ctx_rel.write_signed(&self.wm_cand, 1.0);
                                let mut ck = [0u8; EPI_KEY_DIM]; ck[..32].copy_from_slice(&self.wm_cand); ck[32..48].copy_from_slice(&vt.patch);
                                self.epi_mem.write_signed(&ck, utility);
                                self.wm_promotions = self.wm_promotions.saturating_add(1);
                                (pv, pc, true)
                            } else if learn {
                                let out = self.epi_mem.write_signed(&key, utility);
                                if self.use_wm_zone && self.wm_relevance_gated && self.wm_zone.is_active() { let wb = self.wm_zone.active_bits(); self.ctx_rel.write_signed(&wb, 1.0); }
                                out
                            } else { (pv, pc, pc >= 0.45 && pv.abs() >= 0.25 && pv * utility < 0.0) };
                            contact_epi = Some((ev, ec, eh, sem_pre));
                        }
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
        let clean_self_move = if w > 24 || h > 24 {
            let sc = ((w.max(h) as i32) / 16).max(1);
            self.self_id.is_some() && self_moved && sda <= sc * 2 && (sdx2.abs() + sdy2.abs()) <= 4 * sc
        } else {
            self.self_id.is_some() && self_moved && sda == 0 && (sdx2.abs() + sdy2.abs()) <= 4
        };
        let unobstructed_stay = self.self_track().is_some_and(|st| {
            !self_moved && sda == 0 && (self.ever_moved_x || self.ever_moved_y)
                && !(self.ever_moved_x && (self.is_blocked_dir(st, -1, 0) || self.is_blocked_dir(st, 1, 0)))
                && !(self.ever_moved_y && (self.is_blocked_dir(st, 0, -1) || self.is_blocked_dir(st, 0, 1)))
        });
        Ok(VisionStep { bits: self.encode_bits(sdx2, sdy2), self_moved, clean_self_move, unobstructed_stay, self_found: self.self_id.is_some(), contact_pre, contact_epi, ext })
    }

    fn extract_ext(&mut self, cells: &[u8]) -> Option<ExtObs> {
        let (w, h, sid) = (usize::from(self.width), usize::from(self.height), self.self_id.unwrap_or(0));
        let mt = self.tracks.iter().filter(|t| t.id != sid && t.total_moves >= 1).max_by(|a, b| a.motion_ema.total_cmp(&b.motion_ema).then_with(|| a.total_moves.cmp(&b.total_moves)))?;
        self.last_static.copy_from_slice(cells);
        for &c in &mt.cells { self.last_static[usize::from(c)] = 0; }
        if let Some(st) = self.tracks.iter().find(|t| t.id == sid) { for &c in &st.cells { self.last_static[usize::from(c)] = 0; } }
        let (fx, fy) = (mt.cx2 as f32 * 0.5, mt.cy2 as f32 * 0.5);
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
        if self.use_appearance && !self.valence_respawn {
            let (sv, sc, st) = self.val_net.predict(&t.patch);
            let app = if !self.use_episodic {
                (sv, sc, st)
            } else {
                let (ev, ec) = self.epi_mem.query_signed(&self.epi_key_for_patch(&t.patch));
                if ec < 0.05 { (sv, sc, st) } else {
                    let (ew, sw) = (ec * if self.mem_distrust { 0.20 } else { 1.0 }, sc * (0.15 * (1.0 - 0.70 * self.mem_auth)));
                    let w = ew / (ew + sw + 1e-4);
                    (w * ev + (1.0 - w) * sv, sc.max(ec), st)
                }
            };
            if t.total_moves == 0 || app.1 >= 0.15 { return app; }
        }
        (t.valence, if t.valence != 0.0 { 0.8 } else { 0.0 }, 0.0)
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
                    let eff = if self.use_cost_gate { self.cell_effort[i] } else { 0.0 };
                    buf[i] = src[i].max((WAVE_GAMMA * mx - eff).max(0.0));
                }
            }
            std::mem::swap(&mut self.val_field, &mut buf);
        }
    }

    pub fn focus_target_f32(&self) -> Option<(f32, f32)> {
        if let Some((ox, oy)) = self.ext_override_f32 { return Some((ox * 2.0, oy * 2.0)); }
        let (bx, by) = self.focus_cell?;
        if let Some(ft) = self.focus_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) {
            Some(((ft.cx2 as f32 + VEL_LEAD_TICKS * ft.vx_ema).clamp(0.0, f32::from(self.width - 1) * 2.0),
                  (ft.cy2 as f32 + VEL_LEAD_TICKS * ft.vy_ema).clamp(0.0, f32::from(self.height - 1) * 2.0)))
        } else { Some((bx as f32, by as f32)) }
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
        let (tx, ty) = (fx - st.cx2 as f32, fy - st.cy2 as f32);
        let (fx_c, fy_c) = ((fx.round() as i32) / 2, (fy.round() as i32) / 2);
        let (sx_u, sy_u) = if let Some((wx, wy)) = self.wavefront_dir(st, fx_c, fy_c) {
            (if wx != 0 { wx as f32 } else if fx_c == st.cx2 / 2 && tx.abs() >= 1.0 { tx.signum() } else { 0.0 },
             if wy != 0 { wy as f32 } else if fy_c == st.cy2 / 2 && ty.abs() >= 1.0 { ty.signum() } else { 0.0 })
        } else { (if tx.abs() >= 1.0 { tx.signum() } else { 0.0 }, if ty.abs() >= 1.0 { ty.signum() } else { 0.0 }) };
        let mut sc = sx_u * dx_hat + sy_u * dy_hat - 0.03 * (dx_hat.abs() + dy_hat.abs());
        if step_x != 0 || step_y != 0 {
            let edge = self.leading_edge_cells(st, step_x, step_y);
            let axis_ok = (!self.ever_moved_x && !self.ever_moved_y) || (step_x != 0 && self.ever_moved_x) || (step_y != 0 && self.ever_moved_y);
            if axis_ok && edge.iter().any(|&(nx, ny)| self.is_oob_or_solid(nx, ny)) { sc -= 3.0; }
            if edge.iter().any(|&(nx, ny)| self.is_hazard(st.id, nx, ny)) { sc -= 10.0; }
        }
        sc
    }

    fn wavefront_dir(&self, st: &Track, fx_raw: i32, fy_raw: i32) -> Option<(i32, i32)> {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let (sx, sy) = ((st.cx2 / 2).clamp(0, w as i32 - 1), (st.cy2 / 2).clamp(0, h as i32 - 1));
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

    fn pick_focus(&self, cells: &[u8]) -> (Option<u32>, Option<(i32, i32)>) {
        let Some(st) = self.self_track() else { return (None, None); };
        let w = usize::from(self.width);
        let mut best: Option<(u32, (i32, i32), f32)> = None;
        let mut fallback_neg: Option<(u32, (i32, i32), f32)> = None;
        for tr in &self.tracks {
            if tr.id == st.id || tr.blocked_hits >= 1 { continue; }
            let (v, c, stale) = self.track_val(tr);
            let ((px, py), d) = tr.cells.iter().map(|&ci| { let (x, y) = ((usize::from(ci) % w) as i32 * 2, (usize::from(ci) / w) as i32 * 2); ((x, y), (x - st.cx2).abs() + (y - st.cy2).abs()) }).min_by_key(|&(_, d)| d).unwrap_or(((tr.cx2, tr.cy2), 99));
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
        let mut cb = None::<((i32, i32), i32)>;
        for (i, &v) in cells.iter().enumerate() {
            if v == 0 || self.blocked_cells[i] >= 1 { continue; }
            let oid = self.prev_owner[i];
            if oid == st.id || (oid != 0 && self.tracks.iter().any(|t| t.id == oid && self.track_val(t).0 < -0.15)) { continue; }
            let (cx2, cy2) = (((i % w) as i32) * 2, ((i / w) as i32) * 2);
            let d = (cx2 - st.cx2).abs() + (cy2 - st.cy2).abs();
            if cb.is_none_or(|(_, bd)| d < bd) { cb = Some(((cx2, cy2), d)); }
        }
        (None, cb.map(|(c, _)| c))
    }

    fn self_track(&self) -> Option<&Track> { self.self_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) }
    fn leading_edge_cells(&self, st: &Track, dx: i32, dy: i32) -> Vec<(i32, i32)> {
        let (w, h) = (i32::from(self.width), i32::from(self.height));
        let mut out = Vec::new();
        for &c in &st.cells {
            let (nx, ny) = (i32::from(c) % w + dx, i32::from(c) / w + dy);
            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                out.push((nx, ny));
            } else {
                let ni = (ny * w + nx) as u16;
                if !st.cells.contains(&ni) { out.push((nx, ny)); }
            }
        }
        out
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
    fn is_blocked_dir(&self, st: &Track, dx: i32, dy: i32) -> bool {
        self.leading_edge_cells(st, dx, dy).into_iter().any(|(nx, ny)| self.is_oob_or_solid(nx, ny))
    }
    fn encode_bits(&self, dx2: i32, dy2: i32) -> [u8; VISUAL_FEAT_DIM] {
        let mut b = [u8::from(dx2 < 0), u8::from(dx2 > 0), u8::from(dy2 < 0), u8::from(dy2 > 0), 0, 0];
        if let Some(st) = self.self_track() { b[4] = ((st.cx2 + st.cy2) & 1) as u8; b[5] = (((st.cx2 >> 1) + (st.cy2 >> 1)) & 1) as u8; }
        b
    }
    fn make_track(&mut self, b: &Blob) -> Track {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        Track { id, cx2: b.cx2, cy2: b.cy2, min_x: b.min_x, max_x: b.max_x, min_y: b.min_y, max_y: b.max_y, area: b.area, patch: b.patch, cells: b.cells.clone(), vx2: 0, vy2: 0, vx_ema: 0.0, vy_ema: 0.0, motion_ema: 0.0, total_moves: 0, age: 1, valence: 0.0, blocked_hits: 0 }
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
            let (rx, ry) = ((usize::from(c) % w) - usize::from(x0), (usize::from(c) / w) - usize::from(y0));
            if rx < 4 && ry < 4 {
                patch[ry * 4 + rx] = 1;
            }
        }
        let a = pix.len() as u32;
        Blob {
            cx2: ((sx * 2 + a / 2) / a) as i32,
            cy2: ((sy * 2 + a / 2) / a) as i32,
            min_x: x0, max_x: x1, min_y: y0, max_y: y1,
            area: a as u16, patch, cells: pix,
        }
    }

    /// Topological anti-shatter 4-connected contour extractor (`no_shatter_blobs == true`):
    /// preserves any 4-connected region containing <= 1 prior owner as ONE intact body (eliminating
    /// all moving-edge `1x1` splinter artifacts across resolutions), and partitions multi-owner
    /// physical contacts cleanly via multi-source Voronoi BFS strictly among prior owners.
    fn extract_blobs_no_shatter(&self, cells: &[u8]) -> Vec<Blob> {
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let n = w * h;
        let mut seed = vec![0u32; n];
        if let Some(st) = self.self_track() && st.cells.iter().any(|&c| cells[usize::from(c)] == 0) {
            let mut dirs = Vec::with_capacity(5);
            if let Some(pd) = self.last_pred_dir && pd != (0, 0) { dirs.push(pd); }
            for d in [(-1, 0), (1, 0), (0, -1), (0, 1)] { if !dirs.contains(&d) { dirs.push(d); } }
            for (dx, dy) in dirs {
                let mut shifted = Vec::with_capacity(st.cells.len());
                let mut ok = true;
                for &c in &st.cells {
                    let (nx, ny) = ((usize::from(c) % w) as i32 + dx, (usize::from(c) / w) as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 { ok = false; break; }
                    let ni = ny as usize * w + nx as usize;
                    if cells[ni] == 0 || self.blocked_cells[ni] >= 1 { ok = false; break; }
                    shifted.push(ni);
                }
                if ok {
                    for ni in shifted { seed[ni] = st.id; }
                    break;
                }
            }
        }
        for i in 0..n {
            if cells[i] == 1 && seed[i] == 0 && self.on_streak[i] >= 2 {
                seed[i] = self.prev_owner[i];
            }
        }
        for i in 0..n {
            if cells[i] == 0 || seed[i] != 0 { continue; }
            let (x, y) = (i % w, i / w);
            let off_best = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)]
                .into_iter()
                .flatten()
                .filter(|&ni| cells[ni] == 0 && self.prev_owner[ni] != 0)
                .map(|ni| self.prev_owner[ni])
                .min()
                .unwrap_or(0);
            if off_best != 0 { seed[i] = off_best; }
        }
        let mut seen = vec![false; n];
        let mut owner_map = vec![0u32; n];
        let mut stack = Vec::with_capacity(64);
        let mut q = VecDeque::with_capacity(64);
        let mut out = Vec::new();
        for s in 0..n {
            if cells[s] == 0 || seen[s] { continue; }
            seen[s] = true;
            stack.push(s);
            let mut comp = Vec::new();
            let mut owners: Vec<u32> = Vec::new();
            while let Some(i) = stack.pop() {
                comp.push(i);
                let sd = seed[i];
                if sd != 0 && !owners.contains(&sd) { owners.push(sd); }
                let (x, y) = (i % w, i / w);
                for ni in [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)].into_iter().flatten() {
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
            // Gestalt law of common fate: inside a single 4-connected region, stale vanished-track
            // tattoos or co-moving rigid fragments sharing identical non-zero velocity heal back
            // into one intact body (never merges a moving object with a static wall or colliding body).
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
                let Some(ti) = tr_of(owners[i]) else { continue; };
                let inst_mv = ti.vx2 != 0 || ti.vy2 != 0;
                let ema_spd = ti.vx_ema.hypot(ti.vy_ema);
                if !inst_mv && ema_spd < 0.08 { continue; }
                for j in (i + 1)..owners.len() {
                    let Some(tj) = tr_of(owners[j]) else { continue; };
                    let same_inst = inst_mv && ti.vx2 == tj.vx2 && ti.vy2 == tj.vy2;
                    let same_ema = ema_spd >= 0.08
                        && tj.vx_ema.hypot(tj.vy_ema) >= 0.08
                        && (ti.vx_ema - tj.vx_ema).abs() <= 0.06
                        && (ti.vy_ema - tj.vy_ema).abs() <= 0.06;
                    if same_inst || same_ema {
                        let dst = remap[i];
                        let src = remap[j];
                        for r in &mut remap { if *r == src { *r = dst; } }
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
                if id == 0 { 0 } else { owners.binary_search(&id).map_or(id, |idx| remap[idx]) }
            };
            let mut seeds_in: Vec<(u32, usize)> = Vec::new();
            for &i in &comp {
                let mo = map_owner(seed[i]);
                owner_map[i] = mo;
                if mo != 0 { seeds_in.push((mo, i)); }
            }
            seeds_in.sort_unstable();
            q.clear();
            for (_, i) in seeds_in { q.push_back(i); }
            while let Some(u) = q.pop_front() {
                let own = owner_map[u];
                let (x, y) = (u % w, u / w);
                for ni in [(x > 0).then(|| u - 1), (x + 1 < w).then(|| u + 1), (y > 0).then(|| u - w), (y + 1 < h).then(|| u + w)].into_iter().flatten() {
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

    /// Single canonical pixel-owner 4-connected contour extractor across the entire crate.
    fn extract_blobs(&self, cells: &[u8]) -> Vec<Blob> {
        if self.no_shatter_blobs {
            return self.extract_blobs_no_shatter(cells);
        }
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        let (n, mut offset_ids) = (w * h, Vec::new());
        for i in 0..n { if cells[i] == 0 && self.prev_owner[i] != 0 && !offset_ids.contains(&self.prev_owner[i]) { offset_ids.push(self.prev_owner[i]); } }
        let mut seed = vec![0u32; n];
        // Preserve rigid unity of a moving self-body stepping onto/consuming another object.
        if let Some(st) = self.self_track() && st.cells.iter().any(|&c| cells[usize::from(c)] == 0) {
            let mut dirs = Vec::with_capacity(5);
            if let Some(pd) = self.last_pred_dir && pd != (0, 0) { dirs.push(pd); }
            for d in [(-1, 0), (1, 0), (0, -1), (0, 1)] { if !dirs.contains(&d) { dirs.push(d); } }
            for (dx, dy) in dirs {
                let mut shifted = Vec::with_capacity(st.cells.len());
                let mut ok = true;
                for &c in &st.cells {
                    let (nx, ny) = ((usize::from(c) % w) as i32 + dx, (usize::from(c) / w) as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 { ok = false; break; }
                    let ni = ny as usize * w + nx as usize;
                    if cells[ni] == 0 || self.blocked_cells[ni] >= 1 { ok = false; break; }
                    shifted.push(ni);
                }
                if ok {
                    for ni in shifted { seed[ni] = st.id; }
                    break;
                }
            }
        }
        for i in 0..n {
            if cells[i] == 0 || seed[i] != 0 { continue; }
            if self.on_streak[i] >= 2 { seed[i] = self.prev_owner[i]; continue; }
            let (x, y) = (i % w, i / w);
            let nbrs = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
            let mut cont_had: Option<u32> = None;
            let mut cont_mv: Option<u32> = None;
            for ni in nbrs.into_iter().flatten() {
                let oid = if seed[ni] != 0 { seed[ni] } else { self.prev_owner[ni] };
                if cells[ni] == 1 && (seed[ni] != 0 || self.on_streak[ni] >= 2) && oid != 0
                    && let Some(tr) = self.tracks.iter().find(|t| t.id == oid) && tr.area >= 2
                {
                    if offset_ids.contains(&oid) {
                        if cont_had.is_none_or(|bi| oid < bi) { cont_had = Some(oid); }
                    } else if tr.total_moves >= 1 && cont_mv.is_none_or(|bi| oid < bi) {
                        cont_mv = Some(oid);
                    }
                }
            }
            if let Some(id) = cont_had { seed[i] = id; continue; }
            let off_best = nbrs.into_iter().flatten().filter(|&ni| cells[ni] == 0 && self.prev_owner[ni] != 0).map(|ni| self.prev_owner[ni]).min().unwrap_or(0);
            if off_best != 0 { seed[i] = off_best; continue; }
            seed[i] = cont_mv.unwrap_or(0);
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
            out.push(Blob { cx2: ((sx * 2 + a / 2) / a) as i32, cy2: ((sy * 2 + a / 2) / a) as i32, min_x: x0, max_x: x1, min_y: y0, max_y: y1, area: a as u16, patch, cells: pix });
        }
        out
    }
}

pub fn quantize_step(dx_hat: f32, dy_hat: f32) -> (i32, i32) {
    if dx_hat.abs() >= dy_hat.abs() { if dx_hat.abs() >= 0.25 { (dx_hat.signum() as i32, 0) } else { (0, 0) } }
    else if dy_hat.abs() >= 0.25 { (0, dy_hat.signum() as i32) } else { (0, 0) }
}
