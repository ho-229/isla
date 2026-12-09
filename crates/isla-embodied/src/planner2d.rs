//! Built-in read-only 2D multi-step instrumental & subgoal planner ([`Planner2D`]).
//! Zero oracle coordinates or host crutches: maps learned `4x4` patch credit ([`EpisodicMemory`] DG separation)
//! over [`ContactToolTracker`] (joint deadlock-free single-box push BFS), distant barrier-opener credit
//! (`unlock_val`), and autonomous contact curiosity strictly through learned [`ReafferenceField`] motor maps.
use crate::{agency::ReafferenceField, frontend::{Track, VisualFrontend}, tool::ContactToolTracker};
use isla_core::{CoreError, graph::Mode, memory::{EpisodicMemory, PATCH_DIM}};
use serde::{Deserialize, Serialize}; use std::collections::VecDeque; const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)] struct TrackSnap { patch: [u8; PATCH_DIM], min_x: u16, max_x: u16, min_y: u16, max_y: u16, area: u16, cells: Vec<u16>, is_auto: bool }
impl TrackSnap {
    fn from_track(t: &Track) -> Self { Self { patch: t.patch, min_x: t.min_x, max_x: t.max_x, min_y: t.min_y, max_y: t.max_y, area: t.area, cells: t.cells.clone(), is_auto: t.motion_ema >= 0.25 } }
    fn box_l1_pt(&self, x: i32, y: i32) -> i32 { (if x < i32::from(self.min_x) { i32::from(self.min_x) - x } else if x > i32::from(self.max_x) { x - i32::from(self.max_x) } else { 0 }) + (if y < i32::from(self.min_y) { i32::from(self.min_y) - y } else if y > i32::from(self.max_y) { y - i32::from(self.max_y) } else { 0 }) }
}
#[inline] fn dir_cls(d: (i32, i32)) -> Option<usize> { match d { (-1, 0) => Some(0), (1, 0) => Some(1), (0, -1) => Some(2), (0, 1) => Some(3), _ => None } }
fn act_for_dir(ag: &ReafferenceField, tool: Option<&ContactToolTracker>, d: (i32, i32), na: u16) -> Option<u16> {
    if let (Some(t), Some(c)) = (tool, dir_cls(d)) && let Some((a, p)) = (0..na).filter_map(|a| t.query_push(a).ok().map(|v| (a, v[c]))).max_by(|x, y| x.1.total_cmp(&y.1)) && p >= 0.30 { return Some(a); }
    let idx = ((d.1 + 1) * 3 + (d.0 + 1)) as usize;
    (0..na).filter_map(|a| ag.query_local(a).ok().map(|(v, _, _)| (a, v[idx]))).filter(|x| x.1 >= 0.30).max_by(|x, y| x.1.total_cmp(&y.1)).map(|x| x.0)
}
fn reach_mask(w: usize, h: usize, s: (i32, i32), occ: &[bool]) -> Vec<bool> {
    let (mut vis, mut q) = (vec![false; w * h], VecDeque::with_capacity(64));
    if s.0 < 0 || s.1 < 0 || s.0 >= w as i32 || s.1 >= h as i32 { return vis; }
    vis[s.1 as usize * w + s.0 as usize] = true; q.push_back(s);
    while let Some((x, y)) = q.pop_front() { for &(dx, dy) in &CARD4 { let (nx, ny) = (x + dx, y + dy); if nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 { let ni = ny as usize * w + nx as usize; if !vis[ni] && !occ[ni] { vis[ni] = true; q.push_back((nx, ny)); } } } }
    vis
}
fn bfs_first(w: usize, h: usize, s: (i32, i32), goal: &[bool], occ: &[bool], eff: Option<&[f32]>) -> Option<(i32, i32)> {
    let (n, si) = (w * h, s.1 as usize * w + s.0 as usize); if goal[si] { return None; }
    let (mut dist, mut first, mut q, mut best) = (vec![f32::INFINITY; n], vec![(0i32, 0i32); n], VecDeque::with_capacity(n), None::<(f32, (i32, i32))>);
    dist[si] = 0.0; q.push_back(s);
    while let Some((x, y)) = q.pop_front() {
        let ci = y as usize * w + x as usize; let d0 = dist[ci]; if best.is_some_and(|(bd, _)| d0 >= bd) { continue; }
        for &(dx, dy) in &CARD4 {
            let (nx, ny) = (x + dx, y + dy); if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 { continue; }
            let ni = ny as usize * w + nx as usize; if !goal[ni] && occ[ni] { continue; }
            let nd = d0 + 1.0 + eff.map_or(0.0, |e| 24.0 * e[ni].max(0.0));
            if nd + 1e-5 < dist[ni] { dist[ni] = nd; first[ni] = if ci == si { (dx, dy) } else { first[ci] }; if goal[ni] { if best.is_none_or(|(bd, _)| nd < bd) { best = Some((nd, first[ni])); } } else { q.push_back((nx, ny)); } }
        }
    }
    best.map(|(_, fd)| fd)
}
fn box_bfs_first(w: usize, h: usize, sp: (i32, i32), bp: (i32, i32), goal: &[bool], stat: &[bool], cur: &[bool], bad: &[bool]) -> Option<(i32, i32)> {
    let (wi, hi, mut vis, mut q, lim) = (w as i32, h as i32, vec![false; w * h * 4], VecDeque::with_capacity(128), (w * h * 4).min(1024));
    let inb = |x: i32, y: i32| x >= 0 && y >= 0 && x < wi && y < hi;
    let r0 = reach_mask(w, h, sp, cur);
    for (di, &(dx, dy)) in CARD4.iter().enumerate() { let (sx, sy, nx, ny) = (bp.0 - dx, bp.1 - dy, bp.0 + dx, bp.1 + dy); if inb(sx, sy) && inb(nx, ny) { let (si, ni) = (sy as usize * w + sx as usize, ny as usize * w + nx as usize); if r0[si] && !cur[ni] && (!bad[ni] || goal[ni]) { if goal[ni] { return Some((dx, dy)); } vis[ni * 4 + di] = true; q.push_back(((nx, ny), di, (dx, dy))); } } }
    let (mut tmp, mut exp) = (stat.to_vec(), 0usize);
    while let Some((cb, edi, fd)) = q.pop_front() {
        exp += 1; if exp > lim { break; }
        let bi = cb.1 as usize * w + cb.0 as usize; let ps = tmp[bi]; tmp[bi] = true;
        let rc = reach_mask(w, h, (cb.0 - CARD4[edi].0, cb.1 - CARD4[edi].1), &tmp); tmp[bi] = ps;
        for (di, &(dx, dy)) in CARD4.iter().enumerate() { let (sx, sy, nx, ny) = (cb.0 - dx, cb.1 - dy, cb.0 + dx, cb.1 + dy); if inb(sx, sy) && inb(nx, ny) { let (si, ni) = (sy as usize * w + sx as usize, ny as usize * w + nx as usize); if rc[si] && !stat[ni] && (!bad[ni] || goal[ni]) && !vis[ni * 4 + di] { if goal[ni] { return Some(fd); } vis[ni * 4 + di] = true; q.push_back(((nx, ny), di, fd)); } } }
    }
    None
}
fn step_to(w: usize, h: usize, sp: (i32, i32), tgt: (i32, i32), occ: &[bool], ag: &ReafferenceField, na: u16) -> Option<(u16, (i32, i32))> { let mut g = vec![false; w * h]; g[tgt.1 as usize * w + tgt.0 as usize] = true; bfs_first(w, h, sp, &g, occ, None).and_then(|fd| act_for_dir(ag, None, fd, na).map(|a| (a, fd))) }
fn mark_adj(cells: &[u16], w: usize, wi: i32, hi: i32, out: &mut [bool], skip: Option<&[bool]>) { for &c in cells { let (cx, cy) = ((usize::from(c) % w) as i32, (usize::from(c) / w) as i32); for &(dx, dy) in &CARD4 { let (nx, ny) = (cx + dx, cy + dy); if nx >= 0 && ny >= 0 && nx < wi && ny < hi { let ni = ny as usize * w + nx as usize; if skip.is_none_or(|s| !s[ni]) { out[ni] = true; } } } } }

/// Engineering task-agnostic 2D local reachability / single-box joint BFS & patch-credit planner.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Planner2D { width: u16, height: u16, tool_val: EpisodicMemory, unlock_val: EpisodicMemory, prev_static: Vec<u8>, prev_tracks: Vec<TrackSnap>, prev_self: Option<(i32, i32)>, prev_tool: Option<(i32, i32)>, bump_cd: Vec<u8>, last_try_dir: Option<(i32, i32)>, tool_stuck: u16, cur_step: u32, tool_updates: u64, unlock_updates: u64, #[serde(default)] prior_enabler_fail: bool, #[serde(default)] failed_patches: Vec<[u8; PATCH_DIM]>, #[serde(default)] use_event_driven: bool, #[serde(default)] cache_tv_ver: u64, #[serde(default)] cache_uv_ver: u64, #[serde(default)] tv_cache: Vec<(u16, (f32, f32))>, #[serde(default)] uv_cache: Vec<(u16, (f32, f32))> }
impl Planner2D {
    pub fn new(width: u16, height: u16, seed: u64, mode: Mode) -> Self { let n = usize::from(width) * usize::from(height); Self { width, height, tool_val: EpisodicMemory::new(PATCH_DIM, 2, seed ^ 0x7001_5a5a, mode, true), unlock_val: EpisodicMemory::new(PATCH_DIM, 2, seed ^ 0x0910_c3c3, mode, true), prev_static: vec![0; n], prev_tracks: Vec::new(), prev_self: None, prev_tool: None, bump_cd: vec![0; n], last_try_dir: None, tool_stuck: 0, cur_step: 0, tool_updates: 0, unlock_updates: 0, prior_enabler_fail: false, failed_patches: Vec::new(), use_event_driven: false, cache_tv_ver: u64::MAX, cache_uv_ver: u64::MAX, tv_cache: Vec::new(), uv_cache: Vec::new() } }
    pub fn with_event_driven(mut self, ed: bool) -> Self { self.use_event_driven = ed; self.tool_val = self.tool_val.with_event_driven(ed); self.unlock_val = self.unlock_val.with_event_driven(ed); self }
    #[inline] fn pmask(p: &[u8; PATCH_DIM]) -> u16 { let mut m = 0u16; for (i, &b) in p.iter().enumerate() { if b != 0 { m |= 1u16 << i; } } m }
    #[inline] fn lookup_tv(&self, p: &[u8; PATCH_DIM]) -> (f32, f32) { if self.use_event_driven && self.cache_tv_ver == self.tool_updates && let Some(&(_, v)) = self.tv_cache.iter().find(|&&(k, _)| k == Self::pmask(p)) { return v; } self.tool_val.query_signed(p) }
    #[inline] fn lookup_uv(&self, p: &[u8; PATCH_DIM]) -> (f32, f32) { if self.use_event_driven && self.cache_uv_ver == self.unlock_updates && let Some(&(_, v)) = self.uv_cache.iter().find(|&&(k, _)| k == Self::pmask(p)) { return v; } self.unlock_val.query_signed(p) }
    pub fn clear_continuity(&mut self) { self.prev_static.fill(0); self.prev_tracks.clear(); self.prev_self = None; self.prev_tool = None; self.bump_cd.fill(0); self.last_try_dir = None; self.tool_stuck = 0; self.prior_enabler_fail = false; }
    #[inline] pub fn set_last_try_dir(&mut self, d: Option<(i32, i32)>) { self.last_try_dir = d; } #[inline] pub fn tool_updates(&self) -> u64 { self.tool_updates } #[inline] pub fn unlock_updates(&self) -> u64 { self.unlock_updates }
    #[inline] pub fn query_tool_val(&self, patch: &[u8; PATCH_DIM]) -> (f32, f32) { self.tool_val.query_signed(patch) } #[inline] pub fn query_unlock_val(&self, patch: &[u8; PATCH_DIM]) -> (f32, f32) { self.unlock_val.query_signed(patch) }
    #[allow(clippy::too_many_arguments)]
    pub fn observe(&mut self, frame: &[u8], shift: (i8, i8), pa: Option<u16>, utility: f32, sp: Option<(i32, i32)>, tp: Option<(i32, i32)>, t_auth: f32, push_dir: Option<(i32, i32)>, vis: &VisualFrontend, learn: bool) {
        let (w, h, wi, hi) = (usize::from(self.width), usize::from(self.height), i32::from(self.width), i32::from(self.height));
        if shift != (0, 0) { self.clear_continuity(); }
        self.cur_step = self.cur_step.wrapping_add(1);
        for (i, c) in self.bump_cd.iter_mut().enumerate() { *c = if frame[i] == 0 { 0 } else { c.saturating_sub(1) }; }
        self.tool_stuck = if tp.is_some() && tp == self.prev_tool { self.tool_stuck.saturating_add(1) } else { 0 };
        if learn && pa.is_some() && !self.prev_tracks.is_empty() {
            if let (Some(ps), Some(cs), Some((dx, dy))) = (self.prev_self, sp, self.last_try_dir) && ps == cs && utility == 0.0 {
                let (bx, by) = (cs.0 + dx, cs.1 + dy);
                if bx >= 0 && by >= 0 && bx < wi && by < hi && frame[by as usize * w + bx as usize] == 1 && !(tp == Some((bx, by)) && t_auth >= 0.30) { let bi = by as usize * w + bx as usize; self.bump_cd[bi] = self.bump_cd[bi].saturating_add(90).min(240); }
            }
            if t_auth >= 0.30 && let Some(pt) = self.prev_tool {
                let moved1 = tp.is_some_and(|ct| (ct.0 - pt.0).abs() + (ct.1 - pt.1).abs() == 1);
                let pt_next = if moved1 { tp } else if utility != 0.0 { push_dir.map(|(dx, dy)| (pt.0 + dx, pt.1 + dy)).or(Some(pt)) } else { None };
                if let Some((nx, ny)) = pt_next && let Some(tr) = self.prev_tracks.iter().filter(|t| !t.is_auto && !(t.area == 1 && (i32::from(t.min_x), i32::from(t.min_y)) == pt) && self.prev_self.is_none_or(|ps| !(t.area == 1 && (i32::from(t.min_x), i32::from(t.min_y)) == ps)) && t.box_l1_pt(nx, ny) <= 1).min_by_key(|t| (t.box_l1_pt(nx, ny), std::cmp::Reverse(t.area))) {
                    if utility != 0.0 { self.tool_val.write_signed(&tr.patch, utility); self.tool_updates = self.tool_updates.saturating_add(1); } else if moved1 && tr.area >= 2 && self.tool_val.query_signed(&tr.patch).0 < 0.35 { self.tool_val.write_signed(&tr.patch, -0.25); self.tool_updates = self.tool_updates.saturating_add(1); }
                }
            }
            if utility == 0.0 && let (Some(ps), Some(cs)) = (self.prev_self, sp) && let Some((tx, ty)) = if cs != ps { Some(cs) } else { self.last_try_dir.map(|(dx, dy)| (cs.0 + dx, cs.1 + dy)) } && tx >= 0 && ty >= 0 && tx < wi && ty < hi {
                let ti = (ty as usize * w + tx as usize) as u16;
                if let Some(tr) = self.prev_tracks.iter().find(|t| !t.is_auto && t.cells.contains(&ti) && !(t.area == 1 && (i32::from(t.min_x), i32::from(t.min_y)) == ps) && self.prev_tool.is_none_or(|pt| !(t.area == 1 && (i32::from(t.min_x), i32::from(t.min_y)) == pt))) {
                    let pushed = tr.area == 1 && cs != ps && { let (fx, fy) = (cs.0 + (cs.0 - ps.0), cs.1 + (cs.1 - ps.1)); fx >= 0 && fy >= 0 && fx < wi && fy < hi && frame[fy as usize * w + fx as usize] == 1 && self.prev_static[fy as usize * w + fx as usize] == 0 };
                    let entered = !pushed && cs != ps && tr.cells.iter().filter(|&&c| c != ti).all(|&c| frame[usize::from(c)] == 0);
                    let dist_off = (0..(w * h)).filter(|&i| self.prev_static[i] == 1 && frame[i] == 0 && !tr.cells.contains(&(i as u16)) && { let (x, y) = ((i % w) as i32, (i / w) as i32); (x - cs.0).abs() + (y - cs.1).abs() >= 2 && (x - ps.0).abs() + (y - ps.1).abs() >= 2 && self.prev_tool.is_none_or(|pt| (x, y) != pt) && !self.prev_tracks.iter().any(|mt| mt.is_auto && mt.cells.contains(&(i as u16))) }).count();
                    if dist_off >= 1 && (entered || cs == ps) { self.unlock_val.write_signed(&tr.patch, 1.0); self.unlock_updates = self.unlock_updates.saturating_add(1); self.prior_enabler_fail = false; self.failed_patches.clear(); } else if entered && !self.prior_enabler_fail { self.unlock_val.write_signed(&tr.patch, -0.85); self.unlock_updates = self.unlock_updates.saturating_add(1); self.prior_enabler_fail = true; self.failed_patches.retain(|p| *p != tr.patch); if self.failed_patches.len() >= 8 { self.failed_patches.remove(0); } self.failed_patches.push(tr.patch); }
                }
            }
        }
        let (streak, sid) = (vis.on_streak(), vis.self_id());
        for i in 0..(w * h) { self.prev_static[i] = u8::from(frame[i] == 1 && streak[i] >= 2); }
        self.prev_tracks = vis.tracks().iter().filter(|t| Some(t.id) != sid).map(TrackSnap::from_track).collect();
        self.prev_self = sp; self.prev_tool = tp;
        if self.use_event_driven {
            if self.cache_tv_ver != self.tool_updates { self.tv_cache.clear(); self.cache_tv_ver = self.tool_updates; }
            if self.cache_uv_ver != self.unlock_updates { self.uv_cache.clear(); self.cache_uv_ver = self.unlock_updates; }
            for tr in vis.tracks() {
                if Some(tr.id) == sid { continue; }
                let mk = Self::pmask(&tr.patch);
                if !self.tv_cache.iter().any(|&(k, _)| k == mk) { self.tv_cache.push((mk, self.tool_val.query_signed(&tr.patch))); }
                if !self.uv_cache.iter().any(|&(k, _)| k == mk) { self.uv_cache.push((mk, self.unlock_val.query_signed(&tr.patch))); }
            }
        }
    }
    pub fn plan_action(&self, frame: &[u8], ag: &ReafferenceField, tool: &ContactToolTracker, vis: &VisualFrontend, use_tool: bool, use_cost: bool, na: u16) -> Option<(u16, (i32, i32))> {
        let (w, h, wi, hi) = (usize::from(self.width), usize::from(self.height), i32::from(self.width), i32::from(self.height));
        let (sp, s_auth) = (ag.belief_peak().map(|(x, y, _)| (x, y))?, ag.local_gate.authority());
        if s_auth < 0.45 || ag.is_occluded() || sp.0 < 0 || sp.1 < 0 || sp.0 >= wi || sp.1 >= hi || frame.len() != w * h { return None; }
        let (si, sid, t_auth, tp) = (sp.1 as usize * w + sp.0 as usize, vis.self_id(), if use_tool { tool.gate.authority() } else { 0.0 }, if use_tool { tool.tool_peak().map(|(x, y, _)| (x, y)) } else { None });
        if vis.tracks().iter().any(|tr| Some(tr.id) == sid && tr.area > 1) { return None; }
        if t_auth < 0.30 && vis.tracks().iter().any(|tr| Some(tr.id) != sid && tr.motion_ema >= 0.25) { return None; }
        let mut bad_adj = vec![false; w * h];
        for tr in vis.tracks() { if Some(tr.id) != sid && tr.motion_ema < 0.25 && self.lookup_tv(&tr.patch).0 < -0.35 { mark_adj(&tr.cells, w, wi, hi, &mut bad_adj, None); } }
        if t_auth >= 0.30 && let Some(bp) = tp && bp.0 >= 0 && bp.1 >= 0 && bp.0 < wi && bp.1 < hi && bp != sp {
            let (bi, cur_occ) = (bp.1 as usize * w + bp.0 as usize, (0..(w * h)).map(|i| frame[i] == 1 && i != si).collect::<Vec<_>>());
            let mut stat_occ = cur_occ.clone(); stat_occ[bi] = false;
            for tr in vis.tracks() { if Some(tr.id) != sid && tr.motion_ema >= 0.25 { for &c in &tr.cells { stat_occ[usize::from(c)] = false; } } }
            let mut cands: Vec<(f32, &Track)> = vis.tracks().iter().filter_map(|tr| { if Some(tr.id) == sid || tr.motion_ema >= 0.25 || tr.cells.contains(&(bi as u16)) { return None; } let (tv, tc) = self.lookup_tv(&tr.patch); (tv >= -0.35 && (tr.area >= 2 || tv > 0.15)).then_some((2.5 * tv + 0.55 * (1.0 - tc), tr)) }).collect();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, tr) in cands {
                let mut goal = vec![false; w * h]; mark_adj(&tr.cells, w, wi, hi, &mut goal, Some(&stat_occ));
                if !goal[bi] && let Some(pd) = box_bfs_first(w, h, sp, bp, &goal, &stat_occ, &cur_occ, &bad_adj) { let st = (bp.0 - pd.0, bp.1 - pd.1); return if st == sp { act_for_dir(ag, Some(tool), pd, na).map(|a| (a, pd)) } else { step_to(w, h, sp, st, &cur_occ, ag, na) }; }
            }
            let mut dirs = CARD4; dirs.sort_by(|&a, &b| { let sc = |d: (i32, i32)| { let (nx, ny) = (bp.0 + d.0, bp.1 + d.1); (if nx <= 0 || ny <= 0 || nx >= wi - 1 || ny >= hi - 1 { -2.0 } else if nx == 1 || ny == 1 || nx == wi - 2 || ny == hi - 2 { -0.5 } else { 0.0 }) + dir_cls(d).map_or(0.0, |c| (0..na).filter_map(|k| tool.query_push(k).ok().map(|p| p[c])).fold(0.0f32, f32::max)) }; sc(b).total_cmp(&sc(a)) });
            let rot = usize::from(self.tool_stuck / 24) % 4;
            for k in 0..4 {
                let pd = dirs[(k + rot) % 4]; let (st, nt) = ((bp.0 - pd.0, bp.1 - pd.1), (bp.0 + pd.0, bp.1 + pd.1));
                if st.0 < 0 || st.1 < 0 || st.0 >= wi || st.1 >= hi || nt.0 < 0 || nt.1 < 0 || nt.0 >= wi || nt.1 >= hi || cur_occ[nt.1 as usize * w + nt.0 as usize] { continue; }
                if st == sp {
                    if self.prev_self == Some(sp) && self.tool_stuck >= 2 && self.tool_stuck % 4 == 3 { for &(sx, sy) in &CARD4 { let (nx, ny) = (sp.0 + sx, sp.1 + sy); if nx >= 0 && ny >= 0 && nx < wi && ny < hi && !cur_occ[ny as usize * w + nx as usize] && let Some(a) = act_for_dir(ag, None, (sx, sy), na) { return Some((a, (sx, sy))); } } }
                    if let Some(a) = act_for_dir(ag, Some(tool), pd, na) { return Some((a, pd)); }
                } else if !cur_occ[st.1 as usize * w + st.0 as usize] && let Some(r) = step_to(w, h, sp, st, &cur_occ, ag, na) { return Some(r); }
            }
        }
        let (bc, hm, eff) = (vis.blocked_cells(), vis.haz_mask(), use_cost.then(|| vis.cell_effort()));
        let mut solid: Vec<bool> = (0..(w * h)).map(|i| bc[i] >= 1 || hm[i] || self.bump_cd[i] > 0).collect();
        for tr in vis.tracks() { if Some(tr.id) != sid && (tr.blocked_hits > 0 || tr.cells.iter().any(|&c| self.bump_cd[usize::from(c)] > 0)) { for &c in &tr.cells { solid[usize::from(c)] = true; } } }
        solid[si] = false; let reach = reach_mask(w, h, sp, &solid);
        let mut nav_solid = solid.clone();
        let (mut has_unreach, mut pos_goals, mut keys) = (false, Vec::<(f32, &Track)>::new(), Vec::<(f32, &Track)>::new());
        for tr in vis.tracks() {
            if Some(tr.id) == sid || tr.motion_ema >= 0.25 || tr.blocked_hits > 0 || tr.cells.iter().any(|&c| self.bump_cd[usize::from(c)] > 0) { continue; }
            let vv = vis.track_valence(tr).0; if vv < -0.15 { continue; }
            let (uv, uc) = self.lookup_uv(&tr.patch);
            if uv < -0.35 { for &c in &tr.cells { nav_solid[usize::from(c)] = true; } }
            if !tr.cells.iter().any(|&c| reach[usize::from(c)]) { has_unreach = true; continue; }
            let d = tr.cells.iter().map(|&c| ((usize::from(c) % w) as i32 - sp.0).abs() + ((usize::from(c) / w) as i32 - sp.1).abs()).min().unwrap_or(20) as f32;
            if vv >= 0.45 && uv >= -0.30 { pos_goals.push((vv, tr)); }
            let rpen = self.failed_patches.iter().position(|p| *p == tr.patch).map_or(0.0, |pos| 0.45 + 0.05 * pos as f32);
            keys.push((2.5 * uv + 0.50 * (1.0 - uc) - rpen - 0.015 * d, tr));
        }
        if !pos_goals.is_empty() && t_auth < 0.45 { pos_goals.sort_by(|a, b| b.0.total_cmp(&a.0)); let mut g = vec![false; w * h]; for &c in &pos_goals[0].1.cells { g[usize::from(c)] = true; } if let Some(fd) = bfs_first(w, h, sp, &g, &nav_solid, eff) && let Some(a) = act_for_dir(ag, None, fd, na) { return Some((a, fd)); } }
        keys.sort_by(|a, b| b.0.total_cmp(&a.0));
        if (has_unreach || keys.first().is_some_and(|&(sc, _)| sc > 0.75)) && pos_goals.is_empty() && !keys.is_empty() { for (_, tr) in &keys { let mut g = vec![false; w * h]; for &c in &tr.cells { g[usize::from(c)] = true; } if let Some(fd) = bfs_first(w, h, sp, &g, &nav_solid, eff) && let Some(a) = act_for_dir(ag, None, fd, na) { return Some((a, fd)); } } }
        if use_tool && s_auth >= 0.50 && (t_auth < 0.30 || tp.is_none()) && (pos_goals.is_empty() || t_auth >= 0.45) {
            let occ: Vec<bool> = (0..(w * h)).map(|i| frame[i] == 1 && i != si).collect();
            let mut objs: Vec<(i32, i32)> = vis.tracks().iter().filter(|tr| Some(tr.id) != sid && tr.area == 1 && tr.motion_ema < 0.25 && tr.blocked_hits == 0 && { let ci = usize::from(tr.cells[0]); self.bump_cd[ci] == 0 && !hm[ci] && vis.track_valence(tr).0 >= -0.15 && self.lookup_uv(&tr.patch).0 >= -0.35 }).map(|tr| { let ci = usize::from(tr.cells[0]); ((ci % w) as i32, (ci / w) as i32) }).collect();
            objs.sort_unstable();
            if let Some(&(ox, oy)) = tp.filter(|p| objs.contains(p)).as_ref().or_else(|| (!objs.is_empty()).then(|| &objs[(self.cur_step as usize / 28) % objs.len()])) {
                let (mx, my, r0, mut best) = (wi / 2, hi / 2, reach_mask(w, h, sp, &occ), None::<(i32, (i32, i32), (i32, i32))>);
                for &(dx, dy) in &CARD4 { let (sx, sy, tx, ty) = (ox - dx, oy - dy, ox + dx, oy + dy); if sx < 0 || sy < 0 || sx >= wi || sy >= hi || tx < 0 || ty < 0 || tx >= wi || ty >= hi || occ[ty as usize * w + tx as usize] || bad_adj[ty as usize * w + tx as usize] || !r0[sy as usize * w + sx as usize] { continue; } let adj_n = CARD4.iter().filter(|&&(ax, ay)| { let (qx, qy) = (tx + ax, ty + ay); (qx, qy) != (ox, oy) && (qx < 0 || qy < 0 || qx >= wi || qy >= hi || occ[qy as usize * w + qx as usize]) }).count() as i32; let sc = 18 * adj_n + (if tx == 0 || tx == wi - 1 || ty == 0 || ty == hi - 1 { 200 } else if tx == 1 || tx == wi - 2 || ty == 1 || ty == hi - 2 { 40 } else { 0 }) + (tx - mx).abs() + (ty - my).abs() + (sx - sp.0).abs() + (sy - sp.1).abs(); if best.is_none_or(|b| sc < b.0) { best = Some((sc, (sx, sy), (dx, dy))); } }
                if let Some((_, st, pd)) = best { return if st == sp { act_for_dir(ag, None, pd, na).map(|a| (a, pd)) } else { step_to(w, h, sp, st, &occ, ag, na) }; }
            }
        }
        if pos_goals.is_empty() && !keys.is_empty() && !vis.has_moving_external() { for (_, tr) in &keys { let mut g = vec![false; w * h]; for &c in &tr.cells { g[usize::from(c)] = true; } if let Some(fd) = bfs_first(w, h, sp, &g, &nav_solid, eff) && let Some(a) = act_for_dir(ag, None, fd, na) { return Some((a, fd)); } } }
        None
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> { serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string())) } pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> { serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string())) }
}
#[cfg(test)] mod tests { use super::*; use crate::{EmbodiedAgent, PlayerConfig, SensoryInput, StepInput};
    #[test] fn planner2d_readonly_actionless_and_checkpoint_both_modes() { for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let mut c = PlayerConfig::new(10, 6, 4, 9300); c.base_hold = 1; c.graph_mode = mode; c.use_2d_planner = true;
        let mut a = EmbodiedAgent::new(c).unwrap(); let mut b = vec![0u8; 60]; b[22] = 1; b[26] = 1; a.reconnect(SensoryInput::new(10, 6, &b)).unwrap();
        for t in 0..8usize { b.fill(0); b[22 + (t & 1)] = 1; b[26] = 1; let _ = a.step(StepInput { frame: Some(SensoryInput::new(10, 6, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap(); }
        assert_eq!((a.planner2d().unwrap().tool_updates(), a.planner2d().unwrap().unlock_updates()), (0, 0));
        let snap = a.save_bytes().unwrap(); let _ = a.query_plan_2d(SensoryInput::new(10, 6, &b)).unwrap(); assert!(a.query_plan_2d(SensoryInput::new(9, 6, &b[..54])).is_err() && a.save_bytes().unwrap() == snap);
        let mut a2 = EmbodiedAgent::load_bytes(&snap).unwrap();
        for t in 0..16usize { b.fill(0); b[12 + (t % 5)] = 1; b[45] = 1; let inp = StepInput { frame: (t != 7).then_some(SensoryInput::new(10, 6, &b)), prev_action: (t != 8).then_some((t % 4) as u16), utility: 0.0, effort: 0.0 }; assert_eq!(a.step(inp, true).unwrap(), a2.step(inp, true).unwrap()); }
        assert_eq!(a.save_bytes().unwrap(), a2.save_bytes().unwrap());
    } }
    #[test] fn planner2d_unconfounded_enabler_and_open_door_clear_both_modes() { for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let mut p = Planner2D::new(8, 6, 7241, mode); let mut vis = VisualFrontend::new(8, 6, 7241, mode, false, true, true, false, true, true, true, false, false, false).unwrap();
        let mut b = vec![0u8; 48]; b[10] = 1; b[11] = 1; b[26] = 1; b[34] = 1; b[21] = 1; // decoy(2x1)@(2,1), key(1x2)@(2,3), wall@(5,2)
        vis.reconnect(SensoryInput::new(8, 6, &b)).unwrap(); p.observe(&b, (0, 0), None, 0.0, Some((4, 2)), None, 0.0, None, &vis, true);
        p.set_last_try_dir(Some((1, 0))); p.observe(&b, (0, 0), Some(1), 0.0, Some((4, 2)), None, 0.0, None, &vis, true);
        assert!(p.bump_cd[21] > 0);
        b[21] = 0; p.observe(&b, (0, 0), Some(1), 0.0, Some((4, 2)), None, 0.0, None, &vis, true);
        assert_eq!(p.bump_cd[21], 0);
        b.fill(0); b[10] = 1; b[11] = 1; b[26] = 1; b[34] = 1;
        vis.reconnect(SensoryInput::new(8, 6, &b)).unwrap(); p.clear_continuity(); p.observe(&b, (0, 0), None, 0.0, Some((3, 2)), None, 0.0, None, &vis, true);
        b[10] = 0; b[11] = 1; p.observe(&b, (0, 0), Some(0), 0.0, Some((3, 1)), None, 0.0, None, &vis, true);
        let (mut pd, mut pk) = ([0u8; PATCH_DIM], [0u8; PATCH_DIM]); pd[0] = 1; pd[1] = 1; pk[0] = 1; pk[4] = 1;
        assert!(p.query_unlock_val(&pd).0 < -0.35 && p.prior_enabler_fail);
        b[11] = 0; b[34] = 0; b[26] = 1; p.observe(&b, (0, 0), Some(2), 0.0, Some((2, 3)), None, 0.0, None, &vis, true);
        assert!(p.query_unlock_val(&pk).0.abs() < 0.25);
    } }
}
