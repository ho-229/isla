//! 2D global integer camera-shift compensation ([`MotionCompLayer`]) and read-only
//! passive external-object trajectory rollout ([`rollout_external_target`]).

use crate::SensoryInput;
use isla_core::CoreError;
use isla_core::graph::SparseGraph;
use serde::{Deserialize, Serialize};

/// Receipt returned by [`MotionCompLayer::observe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotionCompOut {
    pub transition_valid: bool,
    pub shift: (i8, i8),
    pub raw_interior_changes: u32,
    pub residual_changes: u32,
}

/// Pluggable 2D global integer `[-1, 1]^2` shift estimator + compensated residual event extractor.
/// Applies a physical multi-pixel gate (`raw >= 10`, residual reduction `>= 60%`, matched lit `>= 8`)
/// so a single small moving body never triggers a false camera-saccade shift.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionCompLayer {
    width: u16, height: u16, has_prev: bool, prev: Vec<u8>,
    pub last_shift: (i8, i8), pub residual_onset: Vec<u16>, pub residual_offset: Vec<u16>,
}

impl MotionCompLayer {
    pub fn new(width: u16, height: u16) -> Result<Self, CoreError> {
        let n = usize::from(width) * usize::from(height);
        if n == 0 || n > usize::from(u16::MAX) { return Err(CoreError::InvalidDimensions { width, height }); }
        Ok(Self { width, height, has_prev: false, prev: vec![0; n], last_shift: (0, 0), residual_onset: Vec::with_capacity(n), residual_offset: Vec::with_capacity(n) })
    }
    pub fn validate(&self, frame: SensoryInput<'_>) -> Result<(), CoreError> {
        if frame.width != self.width || frame.height != self.height { return Err(CoreError::DimensionMismatch { expected: (self.width, self.height), got: (frame.width, frame.height) }); }
        if frame.cells.len() != self.prev.len() { return Err(CoreError::LengthMismatch { expected: self.prev.len(), got: frame.cells.len() }); }
        frame.cells.iter().enumerate().find(|(_, v)| **v > 1).map_or(Ok(()), |(index, &value)| Err(CoreError::NonBinaryCell { index, value }))
    }
    pub fn clear_continuity(&mut self) { self.has_prev = false; self.last_shift = (0, 0); self.residual_onset.clear(); self.residual_offset.clear(); }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> { self.validate(opening)?; self.prev.copy_from_slice(opening.cells); self.clear_continuity(); self.has_prev = true; Ok(()) }

    pub fn observe(&mut self, frame: SensoryInput<'_>, enabled: bool) -> Result<MotionCompOut, CoreError> { self.observe_ed(frame, enabled, false) }
    pub fn observe_ed(&mut self, frame: SensoryInput<'_>, enabled: bool, ed: bool) -> Result<MotionCompOut, CoreError> {
        self.validate(frame)?;
        self.residual_onset.clear(); self.residual_offset.clear();
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        if !self.has_prev || w < 3 || h < 3 {
            self.prev.copy_from_slice(frame.cells); self.has_prev = true; self.last_shift = (0, 0);
            return Ok(MotionCompOut { transition_valid: false, shift: (0, 0), raw_interior_changes: 0, residual_changes: 0 });
        }
        let (prev, curr) = (&self.prev, frame.cells);
        if ed && prev.as_slice() == curr { self.last_shift = (0, 0); return Ok(MotionCompOut { transition_valid: true, shift: (0, 0), raw_interior_changes: 0, residual_changes: 0 }); }
        let eval_shift = |gx: i8, gy: i8| -> (u32, u32) {
            let (mut mis, mut matched_on) = (0u32, 0u32);
            for y in 1..(h - 1) {
                let (cy, py) = (y * w, (y as isize - gy as isize) as usize * w);
                for x in 1..(w - 1) {
                    let (a, b) = (curr[cy + x], prev[py + (x as isize - gx as isize) as usize]);
                    if a != b { mis += 1; } else if a == 1 { matched_on += 1; }
                }
            }
            (mis, matched_on)
        };
        let (raw, _) = eval_shift(0, 0);
        let mut best = (raw, 0u8, 0i8, 0i8, 0u32);
        if enabled && raw >= 10 {
            for gy in -1i8..=1 { for gx in -1i8..=1 {
                if gx == 0 && gy == 0 { continue; }
                let (mis, mon) = eval_shift(gx, gy);
                if mon >= 8 && mis * 10 <= raw * 4 {
                    let cand = (mis, gx.unsigned_abs() + gy.unsigned_abs(), gx, gy, mon);
                    if cand < best { best = cand; }
                }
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

/// Strictly read-only multi-step trajectory rollout over an anonymous static binary retina
/// using an online-trained `&SparseGraph` (handles both diagonal & arbitrary subpixel slopes, 0 bounce equations).
#[allow(clippy::too_many_arguments)]
pub fn rollout_external_target(
    graph: &SparseGraph, static_frame: &[u8], width: usize, height: usize,
    start_x: f32, start_y: f32, vx_in: f32, vy_in: f32,
    stop_x: Option<f32>, stop_y: Option<f32>, max_steps: usize,
) -> (f32, f32, usize) {
    if max_steps == 0 || (vx_in.abs() < 1e-4 && vy_in.abs() < 1e-4) { return (start_x, start_y, 0); }
    let mut sim = graph.clone();
    let scale = vx_in.abs().max(vy_in.abs()).max(1e-4);
    let (mut fx, mut fy, mut vx, mut vy) = (start_x, start_y, vx_in / scale, vy_in / scale);
    let (mut sx, mut sy) = (if vx >= 0.0 { 1 } else { -1 }, if vy >= 0.0 { 1 } else { -1 });
    const OFFS: [(i32, i32); 8] = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)];
    for step in 1..=max_steps {
        let (rx, ry) = (fx.round() as i32, fy.round() as i32);
        let mut obs = [u8::from(sx < 0), u8::from(sx > 0), u8::from(sy < 0), u8::from(sy > 0), 0,0,0,0,0,0,0,0];
        for (i, &(ox, oy)) in OFFS.iter().enumerate() {
            let (nx, ny) = (rx + ox, ry + oy);
            obs[4 + i] = if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 { 1 } else { static_frame[ny as usize * width + nx as usize] };
        }
        if sim.reconnect(&obs).is_err() { break; }
        let Ok(q) = sim.query_passive() else { break; };
        let (nsx, nsy) = (if q.step1_probs[1] >= q.step1_probs[0] { 1 } else { -1 }, if q.step1_probs[3] >= q.step1_probs[2] { 1 } else { -1 });
        if nsx != sx { vx = -vx; sx = nsx; }
        if nsy != sy { vy = -vy; sy = nsy; }
        let (nfx, nfy) = (fx + vx, fy + vy);
        let (nrx, nry) = (nfx.round() as i32, nfy.round() as i32);
        if nrx >= 0 && nry >= 0 && nrx < width as i32 && nry < height as i32 && static_frame[nry as usize * width + nrx as usize] == 0 {
            fx = nfx; fy = nfy;
        }
        if let Some(tx) = stop_x && (fx - tx).abs() <= 0.6 && (tx - start_x) * vx >= 0.0 { return (fx, fy, step); }
        if let Some(ty) = stop_y && (fy - ty).abs() <= 0.6 && (ty - start_y) * vy >= 0.0 { return (fx, fy, step); }
    }
    (fx, fy, max_steps)
}

/// Convenience integer-grid wrapper for diagonal bounce interception.
#[allow(clippy::too_many_arguments)]
pub fn rollout_external_landing(
    graph: &SparseGraph, static_frame: &[u8], width: usize, height: usize,
    start_x: i32, start_y: i32, init_dx: i32, init_dy: i32, land_y: i32, max_steps: usize,
) -> (i32, usize) {
    let (fx, _, st) = rollout_external_target(graph, static_frame, width, height, start_x as f32, start_y as f32, init_dx as f32, init_dy as f32, None, Some(land_y as f32), max_steps);
    (fx.round() as i32, st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test] fn motion_comp_recovers_global_shift_and_ignores_small_body() {
        let (mut f0, mut f1) = (vec![0u8; 160], vec![0u8; 160]);
        for (x, y) in [(3,2),(4,2),(5,2),(6,2),(10,3),(10,4),(10,5),(10,6),(4,6),(5,6)] { f0[y*16+x]=1; f1[(y+1)*16+(x-1)]=1; }
        let mut mc = MotionCompLayer::new(16, 10).unwrap();
        mc.reconnect(SensoryInput::new(16, 10, &f0)).unwrap();
        let o = mc.observe(SensoryInput::new(16, 10, &f1), true).unwrap();
        assert_eq!((o.shift, o.residual_changes), ((-1, 1), 0));
        let (mut p0, mut p1) = (vec![0u8; 160], vec![0u8; 160]);
        for y in 2..=4 { p0[y*16+2]=1; p1[(y+1)*16+2]=1; }
        mc.reconnect(SensoryInput::new(16, 10, &p0)).unwrap();
        assert_eq!(mc.observe(SensoryInput::new(16, 10, &p1), true).unwrap().shift, (0, 0));
    }
}
