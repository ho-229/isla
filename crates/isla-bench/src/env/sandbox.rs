//! Continuous-life `16x12` multi-object interactive sandbox (`SandboxWorld`).
//!
//! A single unbroken 4,800-tick life across 4 continuous phases (ZERO resets, ZERO `terminal`
//! flag, ZERO oracle labels or coordinates sent to the learner):
//! - Phase 1 (`t = 1..=1200`): bootstrap foraging (`2x2` body, 2 moving `2x1` foods `+1.0`,
//!   2 moving `1x2` hazards `-1.0`, static landmark walls);
//! - Phase 2 (`t = 1201..=2400`): silent mid-life valence reversal (`2x1 -> -1.0`, `1x2 -> +1.0`);
//! - Phase 3 (`t = 2401..=3600`): silent 90-degree actuator key remap + periodic `[-1, 1]^2`
//!   global camera shifts;
//! - Phase 4 (`t = 3601..=4800`): persistent flashing corner/border distractor storm + ongoing
//!   dynamic foraging and hazard avoidance.

use super::{EnvStep, Environment, ObserverMeta};
use serde::{Deserialize, Serialize};

pub const SANDBOX_W: u16 = 16;
pub const SANDBOX_H: u16 = 12;
pub const SANDBOX_LEN: usize = (SANDBOX_W as usize) * (SANDBOX_H as usize);
pub const PHASE_TICKS: usize = 1_200;
pub const TOTAL_LIFE_TICKS: usize = PHASE_TICKS * 4;

const W: i32 = SANDBOX_W as i32;
const H: i32 = SANDBOX_H as i32;
const PLAY_X0: i32 = 1;
const PLAY_X1: i32 = 14;
const PLAY_Y0: i32 = 1;
const PLAY_Y1: i32 = 10;

const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

fn is_wall(x: i32, y: i32) -> bool {
    // Four 3-pixel static interior landmarks (12 px total, stay inside 1..=14 x 1..=10 under
    // [-1, 1]^2 camera shifts and leave >= 2-cell corridors everywhere for the 2x2 body).
    (y == 2 && (2..=4).contains(&x))
        || (y == 9 && (11..=13).contains(&x))
        || (x == 5 && (4..=6).contains(&y))
        || (x == 10 && (5..=7).contains(&y))
}

#[inline]
fn shape_offsets(kind: u8) -> &'static [(i32, i32)] {
    if kind == 0 {
        // Equal area 2: 2x1 horizontal bar.
        &[(0, 0), (1, 0)]
    } else {
        // Equal area 2: 1x2 vertical bar.
        &[(0, 0), (0, 1)]
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct MovingObj {
    kind: u8,
    x: i32,
    y: i32,
    dir: usize,
    phase: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxWorld {
    tick: usize,
    rng: u64,
    body: (i32, i32), // top-left of 2x2 body
    objs: Vec<MovingObj>,
    cam: (i8, i8),
    last_cam_delta: (i8, i8),
    valence_flipped: bool,
    key_rot: u16,
    saccade_on: bool,
    storm_on: bool,
    storm_mask: u8,
}

impl SandboxWorld {
    pub fn new(seed: u64) -> Self {
        let mut w = Self {
            tick: 0,
            rng: seed.wrapping_add(0x9e37_79b9_7f4a_7c15).max(1),
            body: (7, 5),
            objs: Vec::with_capacity(4),
            cam: (0, 0),
            last_cam_delta: (0, 0),
            valence_flipped: false,
            key_rot: 0,
            saccade_on: false,
            storm_on: false,
            storm_mask: 0,
        };
        for (idx, kind) in [0u8, 0, 1, 1].into_iter().enumerate() {
            let (x, y) = w.sample_spawn(kind);
            let dir = (w.next_u32() % 4) as usize;
            w.objs.push(MovingObj {
                kind,
                x,
                y,
                dir,
                phase: idx as u8,
            });
        }
        w
    }

    #[inline]
    pub fn phase(&self) -> usize {
        (self.tick / PHASE_TICKS).min(3) + 1
    }

    #[inline]
    pub fn observer_last_shift(&self) -> (i8, i8) {
        self.last_cam_delta
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng >> 32) as u32
    }

    fn body_overlaps(&self, x: i32, y: i32) -> bool {
        x >= self.body.0 && x <= self.body.0 + 1 && y >= self.body.1 && y <= self.body.1 + 1
    }

    fn obj_overlaps_body(&self, kind: u8, ox: i32, oy: i32) -> bool {
        shape_offsets(kind)
            .iter()
            .any(|&(dx, dy)| self.body_overlaps(ox + dx, oy + dy))
    }

    fn obj_fits(&self, kind: u8, ox: i32, oy: i32, skip_idx: Option<usize>) -> bool {
        for &(dx, dy) in shape_offsets(kind) {
            let (cx, cy) = (ox + dx, oy + dy);
            if !(PLAY_X0..=PLAY_X1).contains(&cx)
                || !(PLAY_Y0..=PLAY_Y1).contains(&cy)
                || is_wall(cx, cy)
            {
                return false;
            }
            for (j, other) in self.objs.iter().enumerate() {
                if Some(j) == skip_idx {
                    continue;
                }
                for &(odx, ody) in shape_offsets(other.kind) {
                    if (cx - (other.x + odx)).abs() + (cy - (other.y + ody)).abs() <= 1 {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn sample_spawn(&mut self, kind: u8) -> (i32, i32) {
        for _ in 0..256 {
            let ox = PLAY_X0 + (self.next_u32() % (PLAY_X1 - PLAY_X0) as u32) as i32;
            let oy = PLAY_Y0 + (self.next_u32() % (PLAY_Y1 - PLAY_Y0) as u32) as i32;
            let clear = shape_offsets(kind).iter().all(|&(dx, dy)| {
                let (cx, cy) = (ox + dx, oy + dy);
                if !(PLAY_X0..=PLAY_X1).contains(&cx) || !(PLAY_Y0..=PLAY_Y1).contains(&cy) {
                    return false;
                }
                // Keep >= 2-cell clearance from 2x2 body and >= 1-cell clearance from static walls & other objects.
                if cx >= self.body.0 - 2
                    && cx <= self.body.0 + 3
                    && cy >= self.body.1 - 2
                    && cy <= self.body.1 + 3
                {
                    return false;
                }
                for wy in -1..=1 {
                    for wx in -1..=1 {
                        if is_wall(cx + wx, cy + wy) {
                            return false;
                        }
                    }
                }
                for other in &self.objs {
                    for &(odx, ody) in shape_offsets(other.kind) {
                        if (cx - (other.x + odx)).abs() <= 1 && (cy - (other.y + ody)).abs() <= 1 {
                            return false;
                        }
                    }
                }
                true
            });
            if clear {
                return (ox, oy);
            }
        }
        // Fallback scan guaranteeing non-overlap with body/walls.
        for oy in PLAY_Y0..PLAY_Y1 {
            for ox in PLAY_X0..PLAY_X1 {
                if !self.obj_overlaps_body(kind, ox, oy) && self.obj_fits(kind, ox, oy, None) {
                    return (ox, oy);
                }
            }
        }
        (PLAY_X0, PLAY_Y0)
    }

    fn sync_phase(&mut self) {
        self.valence_flipped = self.tick >= PHASE_TICKS;
        self.key_rot = if self.tick >= 2 * PHASE_TICKS { 1 } else { 0 };
        self.saccade_on = self.tick >= 2 * PHASE_TICKS && self.tick < 3 * PHASE_TICKS;
        self.storm_on = self.tick >= 3 * PHASE_TICKS;
        if !self.saccade_on && self.cam != (0, 0) {
            let dx = -self.cam.0.signum();
            let dy = -self.cam.1.signum();
            self.cam = (self.cam.0 + dx, self.cam.1 + dy);
            self.last_cam_delta = (dx, dy);
        }
    }

    #[inline]
    fn kind_utility(&self, kind: u8) -> f32 {
        let is_pos = (kind == 0) ^ self.valence_flipped;
        if is_pos { 1.0 } else { -1.0 }
    }
}

impl Environment for SandboxWorld {
    fn name(&self) -> &'static str {
        "continuous-sandbox-16x12"
    }
    fn width(&self) -> u16 {
        SANDBOX_W
    }
    fn height(&self) -> u16 {
        SANDBOX_H
    }
    fn num_actions(&self) -> u16 {
        4
    }

    fn render_into(&self, out: &mut [u8]) {
        assert_eq!(out.len(), SANDBOX_LEN);
        out.fill(0);
        let (cx, cy) = (i32::from(self.cam.0), i32::from(self.cam.1));
        let mut set = |wx: i32, wy: i32| {
            let (rx, ry) = (wx + cx, wy + cy);
            if (0..W).contains(&rx) && (0..H).contains(&ry) {
                out[(ry * W + rx) as usize] = 1;
            }
        };
        // 1. Static landmark walls.
        for wy in PLAY_Y0..=PLAY_Y1 {
            for wx in PLAY_X0..=PLAY_X1 {
                if is_wall(wx, wy) {
                    set(wx, wy);
                }
            }
        }
        // 2. Moving food & hazard shapes.
        for obj in &self.objs {
            for &(dx, dy) in shape_offsets(obj.kind) {
                set(obj.x + dx, obj.y + dy);
            }
        }
        // 3. Controllable 2x2 body.
        for dy in 0..=1 {
            for dx in 0..=1 {
                set(self.body.0 + dx, self.body.1 + dy);
            }
        }
        // 4. Phase-4 flashing outer-corner/border uncontrollable distractor storm.
        if self.storm_on {
            const STORM_PTS: [(usize, usize); 6] =
                [(0, 0), (15, 0), (0, 11), (15, 11), (0, 5), (15, 6)];
            for (bi, &(sx, sy)) in STORM_PTS.iter().enumerate() {
                if ((self.storm_mask >> bi) & 1) != 0 {
                    out[sy * (W as usize) + sx] = 1;
                }
            }
        }
    }

    fn step(&mut self, key: u16) -> Result<EnvStep, String> {
        if key >= 4 {
            return Err(format!("invalid sandbox action {key}"));
        }
        self.tick += 1;
        self.last_cam_delta = (0, 0);
        self.sync_phase();

        // 1. Move 2x2 body according to current actuator mapping.
        let eff_dir = ((key + self.key_rot) % 4) as usize;
        let (dx, dy) = CARD4[eff_dir];
        let (nx, ny) = (self.body.0 + dx, self.body.1 + dy);
        let body_ok = (0..=1).all(|oy| {
            (0..=1).all(|ox| {
                let (px, py) = (nx + ox, ny + oy);
                (PLAY_X0..=PLAY_X1).contains(&px)
                    && (PLAY_Y0..=PLAY_Y1).contains(&py)
                    && !is_wall(px, py)
            })
        });
        if body_ok {
            self.body = (nx, ny);
        }

        // 2. Check consumption after body step, then advance moving objects smoothly (1 step / 4 ticks).
        let mut utility = 0.0f32;
        let mut pos_ev = false;
        let mut neg_ev = false;
        let mut eaten = Vec::new();
        for (i, obj) in self.objs.iter().enumerate() {
            if self.obj_overlaps_body(obj.kind, obj.x, obj.y) {
                eaten.push(i);
            }
        }
        for i in 0..self.objs.len() {
            if eaten.contains(&i) {
                continue;
            }
            if (self.tick + usize::from(self.objs[i].phase)).is_multiple_of(4) {
                if self.next_u32() % 5 == 0 {
                    self.objs[i].dir = (self.next_u32() % 4) as usize;
                }
                let kind = self.objs[i].kind;
                let mut moved = false;
                for tries in 0..4 {
                    let d = (self.objs[i].dir + tries) % 4;
                    let (ox, oy) = (self.objs[i].x + CARD4[d].0, self.objs[i].y + CARD4[d].1);
                    if self.obj_fits(kind, ox, oy, Some(i)) {
                        self.objs[i].x = ox;
                        self.objs[i].y = oy;
                        self.objs[i].dir = d;
                        moved = true;
                        break;
                    }
                }
                if !moved {
                    self.objs[i].dir = (self.objs[i].dir + 1) % 4;
                }
                if self.obj_overlaps_body(self.objs[i].kind, self.objs[i].x, self.objs[i].y) {
                    eaten.push(i);
                }
            }
        }
        for i in eaten {
            let kind = self.objs[i].kind;
            let u = self.kind_utility(kind);
            utility += u;
            if u > 0.0 {
                pos_ev = true;
            } else if u < 0.0 {
                neg_ev = true;
            }
            let (sx, sy) = self.sample_spawn(kind);
            self.objs[i].x = sx;
            self.objs[i].y = sy;
            self.objs[i].dir = (self.next_u32() % 4) as usize;
        }

        // 3. Phase-3 periodic global [-1, 1]^2 camera shift (every 6 ticks).
        if self.saccade_on && self.tick.is_multiple_of(6) {
            let mut sx = ((self.next_u32() % 3) as i8) - 1;
            let mut sy = ((self.next_u32() % 3) as i8) - 1;
            let nx = (self.cam.0 + sx).clamp(-1, 1);
            let ny = (self.cam.1 + sy).clamp(-1, 1);
            sx = nx - self.cam.0;
            sy = ny - self.cam.1;
            self.cam = (nx, ny);
            self.last_cam_delta = (sx, sy);
        }

        // 4. Phase-4 flashing corner/border distractor storm.
        if self.storm_on {
            self.storm_mask = (self.next_u32() & 0x3f) as u8;
        } else {
            self.storm_mask = 0;
        }

        Ok(EnvStep {
            accepted_key: key,
            utility,
            effort: 0.0,
            meta: ObserverMeta {
                positive_event: pos_ev,
                negative_event: neg_ev,
                ..ObserverMeta::default()
            },
        })
    }
}
