//! Stage 3.3 opt-in graph-native episodic memory & utility-driven local value field.
//!
//! 1. [`EpisodicMemory`]: zero-host-history 1-shot sparse associative memory (`H_dg=256, top_k=8`,
//!    `SpikingBinary` primary / `SparseScalar` reference) storing bindings strictly in synaptic
//!    weights `w_mem` + per-unit familiarity/conflict traces (`fam`, `conflict`).
//! 2. [`Stage33GoalAgent`]: closed-loop agent with **ZERO `valence_respawn`**, **ZERO `pick_target`**,
//!    and **ZERO `bfs_dir`**, using persistent local 4-neighbor value-wave relaxation (`val_field`)
//!    + local node visit adaptation (`visit_adapt`) + unmodified [`SparseGraph`] read-only queries.
//! 3. [`rollout_external_landing`]: strictly read-only (`&SparseGraph`) multi-step trajectory
//!    prediction over anonymous static binary retina frames (zero collision/bounce equations).

use crate::graph::{GraphConfig, Mode, SparseGraph};
use crate::percept::{AppearanceValenceNet, MotionCompLayer};
use crate::vision::{VISUAL_FEAT_DIM, quantize_step};
use crate::{CoreError, SensoryInput, StepInput};
use serde::{Deserialize, Serialize};

const H_DG: usize = 256; const K_DG: usize = 8; const PATCH_DIM: usize = 16;
const MAX_TRACKS: usize = 32; const CTRL_DECAY: f32 = 0.94;
const WAVE_GAMMA: f32 = 0.88; const WAVE_SWEEPS: usize = 14; const WAVE_KEEP: f32 = 0.25;

/// Graph-native 1-shot sparse episodic memory (zero host-side history list).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpisodicMemory {
    key_dim: usize, out_dim: usize, feat_dim: usize, use_dg_sep: bool, mode: Mode,
    w_in: Vec<f32>, w_mem: Vec<f32>, fam: Vec<f32>, conflict: Vec<f32>,
}

impl EpisodicMemory {
    pub fn new(key_dim: usize, out_dim: usize, seed: u64, mode: Mode, use_dg_sep: bool) -> Self {
        let feat_dim = if use_dg_sep { H_DG } else { key_dim };
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let w_in = if use_dg_sep { (0..H_DG * key_dim).map(|_| 2.0 * sm_unit(&mut s) - 1.0).collect() } else { Vec::new() };
        Self { key_dim, out_dim, feat_dim, use_dg_sep, mode, w_in, w_mem: vec![0.0; out_dim * feat_dim], fam: vec![0.0; feat_dim], conflict: vec![0.0; feat_dim] }
    }

    fn encode(&self, key: &[u8]) -> Vec<(usize, f32)> {
        if !self.use_dg_sep {
            return key.iter().enumerate().filter(|&(_, &b)| b != 0).map(|(i, _)| (i, 1.0)).collect();
        }
        let ones: u32 = key.iter().map(|&b| u32::from(b)).sum();
        if ones == 0 { return Vec::new(); }
        let (inv, mut best) = (1.0 / (ones as f32).sqrt(), Vec::with_capacity(K_DG));
        let better = |a: (usize, f32), b: (usize, f32)| a.1 > b.1 || (a.1 == b.1 && a.0 < b.0);
        for j in 0..H_DG {
            let row = j * self.key_dim;
            let acc: f32 = key.iter().enumerate().filter(|&(_, &b)| b != 0).map(|(i, _)| self.w_in[row + i]).sum();
            let c = (j, acc * inv);
            if best.len() < K_DG { best.push(c); } else if better(c, best[K_DG - 1]) { best[K_DG - 1] = c; } else { continue; }
            let mut p = best.len() - 1;
            while p > 0 && better(best[p], best[p - 1]) { best.swap(p, p - 1); p -= 1; }
        }
        for &mut (_, ref mut v) in &mut best { *v = if self.mode == Mode::SpikingBinary { 1.0 } else { sigmoid(*v) }; }
        best
    }

    /// Strictly read-only retrieval returning `(outcome_scores, conjunctive_confidence in [0, 1])`.
    pub fn query(&self, key: &[u8]) -> (Vec<f32>, f32) {
        let act = self.encode(key);
        let mut scores = vec![0.0f32; self.out_dim];
        if act.is_empty() { return (scores, 0.0); }
        let mut cf = 0.0f32;
        for &(j, v) in &act {
            for (o, dst) in scores.iter_mut().enumerate() { *dst += self.w_mem[o * self.feat_dim + j] * v; }
            cf += self.fam[j] / (self.fam[j] + 0.25 + 2.0 * self.conflict[j]);
        }
        let m = cf / act.len() as f32;
        (scores, m * m)
    }

    /// 1-shot synaptic write. Returns `(pre_argmax, pre_conf, high_conf_error)`.
    pub fn write(&mut self, key: &[u8], target: usize) -> (usize, f32, bool) {
        let (scores, pre_conf) = self.query(key);
        let pre_arg = argmax(&scores);
        let hce = pre_conf >= 0.45 && pre_arg != target;
        let act = self.encode(key);
        if act.is_empty() { return (pre_arg, pre_conf, false); }
        let norm = act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1.0);
        for (o, &sc) in scores.iter().enumerate() {
            let step = (if o == target { 1.0 } else { 0.0 } - sc) / norm;
            let row = o * self.feat_dim;
            for &(j, v) in &act { self.w_mem[row + j] = (self.w_mem[row + j] + step * v).clamp(-2.0, 2.0); }
        }
        for &(j, _) in &act {
            if hce { self.conflict[j] += 1.0; self.fam[j] *= 0.5; } else { self.conflict[j] *= 0.7; }
            self.fam[j] = (self.fam[j] + 1.0).min(100.0);
        }
        (pre_arg, pre_conf, hce)
    }

    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string())) }
}

/// Strictly read-only multi-step trajectory rollout using an online-trained `&SparseGraph`
/// over an anonymous static binary retina frame (`0` bounce/collision equations).
pub fn rollout_external_landing(
    graph: &SparseGraph, static_frame: &[u8], width: usize, height: usize,
    start_x: i32, start_y: i32, init_dx: i32, init_dy: i32, land_y: i32, max_steps: usize,
) -> (i32, usize) {
    if max_steps == 0 { return (start_x, 0); }
    let mut sim = graph.clone();
    let (mut x, mut y, mut dx, mut dy) = (start_x, start_y, init_dx, init_dy);
    const OFFS: [(i32, i32); 8] = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)];
    for step in 1..=max_steps {
        let mut obs = [u8::from(dx < 0), u8::from(dx > 0), u8::from(dy < 0), u8::from(dy > 0), 0, 0, 0, 0, 0, 0, 0, 0];
        for (i, &(ox, oy)) in OFFS.iter().enumerate() {
            let (nx, ny) = (x + ox, y + oy);
            obs[4 + i] = if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 { 1 } else { static_frame[ny as usize * width + nx as usize] };
        }
        if sim.reconnect(&obs).is_err() { break; }
        let Ok(q) = sim.query_depth(0, 1) else { break; };
        dx = if q.step1_probs[1] >= q.step1_probs[0] { 1 } else { -1 };
        dy = if q.step1_probs[3] >= q.step1_probs[2] { 1 } else { -1 };
        let (nx, ny) = (x + dx, y + dy);
        if nx >= 0 && ny >= 0 && nx < width as i32 && ny < height as i32 && static_frame[ny as usize * width + nx as usize] == 0 {
            x = nx; y = ny;
        }
        if y == land_y && dy > 0 { return (x, step); }
    }
    (x, max_steps)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalAgentConfig {
    pub width: u16, pub height: u16, pub num_actions: u16, pub seed: u64,
    pub mode: Mode, pub use_motion_comp: bool, pub use_appearance: bool, pub use_value_wave: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GoalStepOut { pub action: u16, pub shift: (i8, i8), pub contact_pre_pred: Option<f32>, pub high_conf_error: bool }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Track33 {
    id: u32, cx2: i16, cy2: i16, x0: u16, x1: u16, y0: u16, y1: u16, area: u16,
    patch: [u8; PATCH_DIM], cells: Vec<u16>,
    act_dx: Vec<f32>, act_dy: Vec<f32>, act_cnt: Vec<f32>, blocked_hits: u16,
}

impl Track33 {
    fn ctrl(&self) -> f32 {
        let tot: f32 = self.act_cnt.iter().sum(); if tot < 3.0 { return 0.0; }
        let ms: Vec<(f32, f32)> = (0..self.act_cnt.len()).filter(|&a| self.act_cnt[a] >= 1.0)
            .map(|a| (self.act_dx[a] / self.act_cnt[a], self.act_dy[a] / self.act_cnt[a])).collect();
        let mut sp = 0.0f32;
        for i in 0..ms.len() { for j in (i + 1)..ms.len() { sp = sp.max((ms[i].0 - ms[j].0).abs() + (ms[i].1 - ms[j].1).abs()); } }
        sp * (tot / (tot + 3.0))
    }
}

struct Blob33 { cx2: i16, cy2: i16, x0: u16, x1: u16, y0: u16, y1: u16, area: u16, patch: [u8; PATCH_DIM], cells: Vec<u16> }

/// Utility-driven multi-goal local value-field agent (`ZERO valence_respawn`, `ZERO pick_target`, `ZERO bfs_dir`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stage33GoalAgent {
    cfg: GoalAgentConfig, mc: MotionCompLayer, graph: SparseGraph, val_net: AppearanceValenceNet,
    has_prev: bool, next_id: u32, rng: u64,
    on_streak: Vec<u16>, prev_owner: Vec<u32>, blocked: Vec<u8>,
    val_field: Vec<f32>, haz_mask: Vec<bool>, visit_adapt: Vec<f32>, td_val: Vec<f32>, td_elig: Vec<f32>,
    tracks: Vec<Track33>, self_id: Option<u32>,
    last_pred_dir: Option<(i32, i32)>, action_obs: Vec<u16>, rr_cursor: u16, stall: u16,
    pub respawn_triggers: u64,
}

impl Stage33GoalAgent {
    pub fn new(cfg: GoalAgentConfig) -> Result<Self, CoreError> {
        let (mc, n) = (MotionCompLayer::new(cfg.width, cfg.height)?, usize::from(cfg.width) * usize::from(cfg.height));
        let graph = SparseGraph::new(GraphConfig::new(VISUAL_FEAT_DIM, cfg.num_actions, cfg.seed, cfg.mode))?;
        Ok(Self {
            val_net: AppearanceValenceNet::new(cfg.seed, cfg.mode), mc, graph,
            has_prev: false, next_id: 1, rng: cfg.seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            on_streak: vec![0; n], prev_owner: vec![0; n], blocked: vec![0; n],
            val_field: vec![0.0; n], haz_mask: vec![false; n], visit_adapt: vec![0.0; n], td_val: vec![0.0; n], td_elig: vec![0.0; n],
            tracks: Vec::new(), self_id: None, last_pred_dir: None,
            action_obs: vec![0; usize::from(cfg.num_actions)], rr_cursor: 0, stall: 0, respawn_triggers: 0, cfg,
        })
    }
    pub fn query(&self, action: u16) -> Result<Vec<f32>, CoreError> { self.graph.query_depth(action, 1).map(|q| q.step1_probs) }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string())) }

    fn clear_spatial(&mut self) {
        self.has_prev = false; self.on_streak.fill(0); self.prev_owner.fill(0); self.blocked.fill(0);
        self.val_field.fill(0.0); self.haz_mask.fill(false); self.visit_adapt.fill(0.0); self.td_elig.fill(0.0);
        self.tracks.clear(); self.self_id = None; self.last_pred_dir = None; self.stall = 0;
    }
    pub fn missing(&mut self) { self.mc.clear_continuity(); self.graph.missing(); self.clear_spatial(); }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        self.mc.reconnect(opening)?; self.clear_spatial();
        for (i, &c) in opening.cells.iter().enumerate() { self.on_streak[i] = u16::from(c); }
        let blobs = self.extract_blobs(opening.cells); self.seed_blobs(&blobs);
        self.graph.reconnect(&[0; VISUAL_FEAT_DIM])
    }
    fn seed_blobs(&mut self, blobs: &[Blob33]) {
        self.tracks.clear(); self.prev_owner.fill(0);
        for b in blobs.iter().take(MAX_TRACKS) {
            let tr = self.mk_track(b); for &i in &b.cells { self.prev_owner[usize::from(i)] = tr.id; } self.tracks.push(tr);
        }
        self.has_prev = true;
    }
    fn mk_track(&mut self, b: &Blob33) -> Track33 {
        let (id, na) = (self.next_id, usize::from(self.cfg.num_actions)); self.next_id = self.next_id.wrapping_add(1).max(1);
        Track33 { id, cx2: b.cx2, cy2: b.cy2, x0: b.x0, x1: b.x1, y0: b.y0, y1: b.y1, area: b.area, patch: b.patch, cells: b.cells.clone(), act_dx: vec![0.0; na], act_dy: vec![0.0; na], act_cnt: vec![0.0; na], blocked_hits: 0 }
    }
    fn warp(&mut self, gx: i8, gy: i8) {
        if gx == 0 && gy == 0 { return; }
        let (w, h) = (usize::from(self.cfg.width), usize::from(self.cfg.height));
        let (n, dx, dy) = (w * h, i32::from(gx), i32::from(gy));
        let (mut ns, mut no, mut nb, mut nv, mut na, mut nt, mut ne) = (vec![0u16; n], vec![0u32; n], vec![0u8; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        for y in 0..h {
            let sy = y as i32 - dy; if sy < 0 || sy >= h as i32 { continue; }
            for x in 0..w {
                let sx = x as i32 - dx; if sx < 0 || sx >= w as i32 { continue; }
                let (di, si) = (y * w + x, sy as usize * w + sx as usize);
                ns[di] = self.on_streak[si]; no[di] = self.prev_owner[si]; nb[di] = self.blocked[si];
                nv[di] = self.val_field[si]; na[di] = self.visit_adapt[si]; nt[di] = self.td_val[si]; ne[di] = self.td_elig[si];
            }
        }
        self.on_streak = ns; self.prev_owner = no; self.blocked = nb;
        self.val_field = nv; self.visit_adapt = na; self.td_val = nt; self.td_elig = ne;
        self.tracks.retain_mut(|t| {
            let (x0, x1, y0, y1) = (i32::from(t.x0) + dx, i32::from(t.x1) + dx, i32::from(t.y0) + dy, i32::from(t.y1) + dy);
            if x0 < 0 || y0 < 0 || x1 >= w as i32 || y1 >= h as i32 { return false; }
            t.x0 = x0 as u16; t.x1 = x1 as u16; t.y0 = y0 as u16; t.y1 = y1 as u16;
            t.cx2 += i16::from(gx) * 2; t.cy2 += i16::from(gy) * 2;
            for c in &mut t.cells { *c = (((usize::from(*c) / w) as i32 + dy) as usize * w + ((usize::from(*c) % w) as i32 + dx) as usize) as u16; }
            true
        });
    }

    pub fn step(&mut self, input: StepInput<'_>, learn: bool) -> Result<GoalStepOut, CoreError> {
        let Some(frame) = input.frame else {
            self.missing(); return Ok(GoalStepOut { action: self.next_rr(), shift: (0, 0), contact_pre_pred: None, high_conf_error: false });
        };
        let mco = self.mc.observe(frame, self.cfg.use_motion_comp)?;
        self.warp(mco.shift.0, mco.shift.1);
        let (w, h) = (usize::from(self.cfg.width), usize::from(self.cfg.height));
        for i in 0..(w * h) {
            if frame.cells[i] == 1 { self.on_streak[i] = self.on_streak[i].saturating_add(1); } else { self.on_streak[i] = 0; self.blocked[i] = 0; }
        }
        let blobs = self.extract_blobs(frame.cells);
        if !self.has_prev {
            self.seed_blobs(&blobs); return Ok(GoalStepOut { action: self.next_rr(), shift: mco.shift, contact_pre_pred: None, high_conf_error: false });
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
        let (mut tu, mut bu, mut ntr, mut nown) = (vec![false; self.tracks.len()], vec![false; blobs.len()], Vec::new(), vec![0u32; w * h]);
        let (mut sdx2, mut sdy2, mut sda) = (0i16, 0i16, 0i32);
        for (_, ti, bi) in pairs {
            if tu[ti] || bu[bi] { continue; }
            tu[ti] = true; bu[bi] = true;
            let (mut tr, bl) = (self.tracks[ti].clone(), &blobs[bi]);
            let (dx2, dy2, da) = (bl.cx2 - tr.cx2, bl.cy2 - tr.cy2, (i32::from(bl.area) - i32::from(tr.area)).abs());
            if self.self_id == Some(tr.id) { sdx2 = dx2; sdy2 = dy2; sda = da; }
            tr.cx2 = bl.cx2; tr.cy2 = bl.cy2; tr.area = bl.area; tr.patch = bl.patch; tr.cells = bl.cells.clone();
            tr.x0 = bl.x0; tr.x1 = bl.x1; tr.y0 = bl.y0; tr.y1 = bl.y1;
            if learn && let Some(a) = input.prev_action {
                if (dx2 != 0 || dy2 != 0) && da == 0 {
                    for k in 0..tr.act_cnt.len() { tr.act_dx[k] *= CTRL_DECAY; tr.act_dy[k] *= CTRL_DECAY; tr.act_cnt[k] *= CTRL_DECAY; }
                    let ai = usize::from(a); tr.act_dx[ai] += f32::from(dx2).signum(); tr.act_dy[ai] += f32::from(dy2).signum(); tr.act_cnt[ai] += 1.0;
                } else if dx2 == 0 && dy2 == 0 {
                    for k in 0..tr.act_cnt.len() { tr.act_dx[k] *= 0.999; tr.act_dy[k] *= 0.999; tr.act_cnt[k] *= 0.999; }
                }
            }
            for &c in &bl.cells { nown[usize::from(c)] = tr.id; }
            ntr.push(tr);
        }
        let vanished: Vec<Track33> = self.tracks.iter().enumerate().filter(|&(i, _)| !tu[i]).map(|(_, t)| t.clone()).collect();
        for (bi, bl) in blobs.iter().enumerate() {
            if !bu[bi] && ntr.len() < MAX_TRACKS { let tr = self.mk_track(bl); for &c in &bl.cells { nown[usize::from(c)] = tr.id; } ntr.push(tr); }
        }
        self.tracks = ntr; self.prev_owner = nown;
        if self.self_id.is_some_and(|id| !self.tracks.iter().any(|t| t.id == id)) { self.self_id = None; }
        let best = self.tracks.iter().map(|t| (t.id, t.ctrl() * if Some(t.id) == self.self_id { 1.25 } else { 1.0 }))
            .filter(|&(_, sc)| sc >= 0.45).max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((bid, bsc)) = best && (self.self_id.is_none() || self.self_id == Some(bid) || bsc >= 0.90) { self.self_id = Some(bid); }

        let (mut contact_pre, mut hce, self_moved) = (None, false, sdx2 != 0 || sdy2 != 0);
        for a in &mut self.visit_adapt { *a *= 0.80; }
        for e in &mut self.td_elig { *e *= 0.85; }
        if let Some(st) = self.self_track().cloned() {
            let (sx, sy, si) = (st.x0, st.y0, usize::from(st.y0) * w + usize::from(st.x0));
            for &c in &st.cells { self.blocked[usize::from(c)] = 0; }
            self.visit_adapt[si] = (self.visit_adapt[si] + 0.30).min(2.0);
            self.td_elig[si] = 1.0;
            if learn && input.utility != 0.0 {
                for i in 0..(w * h) { if self.td_elig[i] > 0.01 { self.td_val[i] = (self.td_val[i] * 0.95 + 0.25 * input.utility * self.td_elig[i]).clamp(-1.0, 1.0); } }
            }
            if learn && !self_moved && input.utility == 0.0 && let Some((pdx, pdy)) = self.last_pred_dir {
                let (bx, by) = (i32::from(sx) + pdx, i32::from(sy) + pdy);
                if bx >= 0 && by >= 0 && bx < w as i32 && by < h as i32 {
                    let bi = by as usize * w + bx as usize; let oid = self.prev_owner[bi];
                    if frame.cells[bi] == 1 && oid != 0 && oid != st.id {
                        self.blocked[bi] = self.blocked[bi].saturating_add(1).min(10);
                        if let Some(t) = self.tracks.iter_mut().find(|t| t.id == oid) { t.blocked_hits = t.blocked_hits.saturating_add(1).min(10); }
                    }
                }
            }
            if input.utility != 0.0 && let Some(vt) = vanished.iter().find(|vt| vt.id != st.id && ((sx >= vt.x0 && sx <= vt.x1 && sy >= vt.y0 && sy <= vt.y1) || (i32::from(vt.cx2) - i32::from(st.cx2)).abs() + (i32::from(vt.cy2) - i32::from(st.cy2)).abs() <= 4)) {
                if self.cfg.use_appearance {
                    let (pre, _, err) = if learn { self.val_net.update(&vt.patch, input.utility) } else { let (p, c, _) = self.val_net.predict(&vt.patch); (p, c, p.abs() >= 0.5 && p * input.utility < 0.0) };
                    contact_pre = Some(pre); hce = err;
                } else { contact_pre = Some(0.0); }
            }
            self.stall = if self_moved { 0 } else { self.stall.saturating_add(1) };
        }

        let mut bits = [u8::from(sdx2 < 0), u8::from(sdx2 > 0), u8::from(sdy2 < 0), u8::from(sdy2 > 0), 0, 0];
        if let Some(st) = self.self_track() { bits[4] = ((st.cx2 + st.cy2) & 1) as u8; bits[5] = (((st.cx2 >> 1) + (st.cy2 >> 1)) & 1) as u8; }
        let clean = self.self_id.is_some() && self_moved && sda == 0 && (i32::from(sdx2).abs() + i32::from(sdy2).abs()) <= 2;
        if learn && clean && let Some(a) = input.prev_action { self.action_obs[usize::from(a)] = self.action_obs[usize::from(a)].saturating_add(1); }
        let _ = self.graph.step(Some(&bits), if clean { input.prev_action } else { None }, 0.0, input.effort, learn && clean)?;
        self.relax_value_field();
        Ok(GoalStepOut { action: self.choose_action(), shift: mco.shift, contact_pre_pred: contact_pre, high_conf_error: hce })
    }

    /// Multi-goal local 4-neighbor utility value-wave relaxation (replaces BOTH `pick_target` and `bfs_dir`).
    fn relax_value_field(&mut self) {
        let (w, h) = (usize::from(self.cfg.width), usize::from(self.cfg.height));
        let (n, sid) = (w * h, self.self_id.unwrap_or(0));
        let mut src = vec![0.0f32; n];
        self.haz_mask.fill(false);
        let vals: Vec<(usize, f32, f32, f32)> = self.tracks.iter().enumerate()
            .filter(|(_, t)| t.id != sid && t.blocked_hits == 0)
            .map(|(ti, t)| { let (v, c, st) = if self.cfg.use_appearance { self.val_net.predict(&t.patch) } else { (0.0, 0.0, 0.0) }; (ti, v, c, st) })
            .collect();
        let any_good = vals.iter().any(|x| x.1 >= -0.15);
        let max_stale = vals.iter().map(|x| x.3).fold(0.0f32, f32::max);
        for (ti, v, c, stale) in vals {
            if any_good {
                if v >= -0.15 {
                    let drive = (v.max(0.0) + 0.35 * (1.0 - c)).max(0.15);
                    for &ci in &self.tracks[ti].cells { src[usize::from(ci)] = drive; }
                } else {
                    for &ci in &self.tracks[ti].cells { self.haz_mask[usize::from(ci)] = true; }
                }
            } else if stale + 1.0 < max_stale {
                for &ci in &self.tracks[ti].cells { self.haz_mask[usize::from(ci)] = true; }
            } else {
                let drive = (0.25 + 0.04 * stale + 0.15 * (v + 1.0)).max(0.10);
                for &ci in &self.tracks[ti].cells { src[usize::from(ci)] = drive; }
            }
        }
        if !self.cfg.use_value_wave {
            for i in 0..n { self.val_field[i] = if self.blocked[i] >= 1 || self.haz_mask[i] { 0.0 } else { src[i] + 0.5 * self.td_val[i].max(0.0) }; }
            return;
        }
        for v in &mut self.val_field { *v *= WAVE_KEEP; }
        let mut buf = vec![0.0f32; n];
        for _ in 0..WAVE_SWEEPS {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let i = row + x;
                    if self.blocked[i] >= 1 || self.haz_mask[i] { buf[i] = 0.0; continue; }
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

    fn choose_action(&mut self) -> u16 {
        let na = self.cfg.num_actions;
        if self.self_id.is_none() || self.action_obs.iter().any(|&c| c < 6) || self.stall >= 4 {
            self.stall = 0; self.last_pred_dir = None;
            return if sm_unit(&mut self.rng) < 0.35 { (sm_unit(&mut self.rng) * f32::from(na)) as u16 % na } else { self.next_rr() };
        }
        let Some(st) = self.self_track() else { self.last_pred_dir = None; return self.next_rr(); };
        let (sx, sy, w, h) = (i32::from(st.x0), i32::from(st.y0), i32::from(self.cfg.width), i32::from(self.cfg.height));
        let (mut best_a, mut best_sc, mut best_d) = (0u16, f32::NEG_INFINITY, None);
        for a in 0..na {
            let p = self.graph.query_depth(a, 1).map_or_else(|_| vec![0.5; VISUAL_FEAT_DIM], |q| q.step1_probs);
            let (qx, qy) = quantize_step(p[1] - p[0], p[3] - p[2]);
            let mut sc = 1e-4 * sm_unit(&mut self.rng);
            if qx != 0 || qy != 0 {
                let (nx, ny) = (sx + qx, sy + qy);
                if nx < 0 || ny < 0 || nx >= w || ny >= h || self.blocked[(ny * w + nx) as usize] >= 1 { sc -= 4.0; }
                else {
                    let ni = (ny * w + nx) as usize;
                    sc += if self.haz_mask[ni] { -12.0 } else { self.val_field[ni] - 0.02 * self.visit_adapt[ni] };
                }
            }
            if sc > best_sc { best_sc = sc; best_a = a; best_d = (qx != 0 || qy != 0).then_some((qx, qy)); }
        }
        self.last_pred_dir = best_d; best_a
    }

    fn self_track(&self) -> Option<&Track33> { self.self_id.and_then(|id| self.tracks.iter().find(|t| t.id == id)) }
    fn next_rr(&mut self) -> u16 { let a = self.rr_cursor; self.rr_cursor = (self.rr_cursor + 1) % self.cfg.num_actions; a }

    fn extract_blobs(&self, cells: &[u8]) -> Vec<Blob33> {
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
            out.push(Blob33 { cx2: ((sx * 2 + a / 2) / a) as i16, cy2: ((sy * 2 + a / 2) / a) as i16, x0, x1, y0, y1, area: a as u16, patch, cells: pix });
        }
        out
    }
}

pub fn argmax(v: &[f32]) -> usize { v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0))).map_or(0, |(i, _)| i) }
#[inline] fn sigmoid(x: f32) -> f32 { if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) } }
fn sm_unit(s: &mut u64) -> f32 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (*s ^ (*s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 16_777_216.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test] fn episodic_memory_one_shot_ab_ac_overwrite_and_novel_calibration() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut em = EpisodicMemory::new(7, 4, 3940, mode, true);
            for c in 0..4usize {
                let (mut ka, mut kb) = ([0u8; 7], [0u8; 7]);
                ka[0] = 1; ka[3 + c] = 1; kb[1] = 1; kb[3 + c] = 1;
                em.write(&ka, c); em.write(&kb, (c + 1) % 4);
            }
            let snap = em.save_bytes().unwrap();
            let mut ok = 0;
            for c in 0..4usize {
                let (mut ka, mut kb) = ([0u8; 7], [0u8; 7]);
                ka[0] = 1; ka[3 + c] = 1; kb[1] = 1; kb[3 + c] = 1;
                if argmax(&em.query(&ka).0) == c { ok += 1; }
                if argmax(&em.query(&kb).0) == (c + 1) % 4 { ok += 1; }
            }
            assert_eq!(em.save_bytes().unwrap(), snap);
            assert!(ok >= 7, "mode={mode:?} ok={ok}/8");
            let mut k_new = [0u8; 7]; k_new[2] = 1; k_new[3] = 1;
            assert!(em.query(&k_new).1 < 0.25);
            let mut k0 = [0u8; 7]; k0[0] = 1; k0[3] = 1;
            assert!(em.write(&k0, 2).2);
            assert_eq!(argmax(&em.query(&k0).0), 2);
        }
    }

    #[test] fn goal_agent_query_read_only_and_checkpoint_exact() {
        let cfg = GoalAgentConfig { width: 12, height: 8, num_actions: 4, seed: 3940, mode: Mode::SpikingBinary, use_motion_comp: true, use_appearance: true, use_value_wave: true };
        let (mut a, mut f) = (Stage33GoalAgent::new(cfg).unwrap(), vec![0u8; 96]);
        f[3 * 12 + 3] = 1; f[5 * 12 + 7] = 1; f[5 * 12 + 8] = 1; a.reconnect(SensoryInput::new(12, 8, &f)).unwrap();
        let snap = a.save_bytes().unwrap(); for c in 0..4 { let _ = a.query(c).unwrap(); } assert_eq!(a.save_bytes().unwrap(), snap);
        let mut b = Stage33GoalAgent::load_bytes(&snap).unwrap();
        for t in 0..16usize {
            let inp = StepInput { frame: (t != 6).then_some(SensoryInput::new(12, 8, &f)), prev_action: (t != 7).then_some((t % 4) as u16), utility: 0.0, effort: 0.001 };
            assert_eq!(a.step(inp, true).unwrap(), b.step(inp, true).unwrap());
        }
        assert_eq!(a.save_bytes().unwrap(), b.save_bytes().unwrap());
    }
}
