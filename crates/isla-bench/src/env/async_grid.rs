//! Stage 3.2 anonymous `20x12` binary 2D grid environments:
//! - [`AsyncShapeGrid`]: equal-area visually distinguishable shapes (`2x1` vs `1x2`, or `L-3px` vs
//!   `3x1`), 2 positive + 2 negative simultaneously, **asynchronous delayed respawn (`3..=9` ticks)**
//!   (defeating `valence_respawn`), optional silent contingency reversal (`A -> B -> A`), and optional
//!   random `[-1, 1]^2` camera micro-saccade every 4 ticks.
//! - [`BouncingBallGrid`]: anonymous `20x12` binary retina with internal `4px` walls and an autonomous
//!   diagonal `1x1` bouncing ball for testing external-object motion prediction with unmodified `SparseGraph`.

use super::grid::ActionMap;
use super::{EnvStep, Environment, ObserverMeta};
use serde::{Deserialize, Serialize};

pub const ASYNC_W: u16 = 20;
pub const ASYNC_H: u16 = 12;
pub const ASYNC_LEN: usize = (ASYNC_W as usize) * (ASYNC_H as usize);

const W: i32 = ASYNC_W as i32;
const H: i32 = ASYNC_H as i32;
const PLAY_X0: i32 = 2;
const PLAY_X1: i32 = 17;
const PLAY_Y0: i32 = 2;
const PLAY_Y1: i32 = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShapePair {
    /// Equal area 2: `2x1` horizontal bar vs `1x2` vertical bar.
    BarPair,
    /// Equal area 3: `L` 3-pixel corner vs `3x1` horizontal bar.
    TriPair,
}

impl ShapePair {
    pub fn offsets(self, kind: u8) -> &'static [(i32, i32)] {
        match (self, kind) {
            (Self::BarPair, 0) => &[(0, 0), (1, 0)],
            (Self::BarPair, _) => &[(0, 0), (0, 1)],
            (Self::TriPair, 0) => &[(0, 0), (0, 1), (1, 1)],
            (Self::TriPair, _) => &[(0, 0), (1, 0), (2, 0)],
        }
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::BarPair => "bar_pair",
            Self::TriPair => "tri_pair",
        }
    }
}

fn is_wall(x: i32, y: i32) -> bool {
    // Four `area = 4` static walls (distinct from area-2 `BarPair` and area-3 `TriPair`), wide corridors.
    (x == 6 && (4..=7).contains(&y))
        || (x == 13 && (4..=7).contains(&y))
        || (y == 2 && (2..=5).contains(&x))
        || (y == 9 && (14..=17).contains(&x))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ItemSlot {
    kind: u8,
    anchor: Option<(i32, i32)>,
    respawn_in: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncShapeGrid {
    pair: ShapePair,
    action_map: ActionMap,
    valence_flipped: bool,
    saccade: bool,
    cam: (i8, i8),
    last_cam_delta: (i8, i8),
    tick: u64,
    agent: (i32, i32),
    slots: Vec<ItemSlot>,
    resets: u64,
    rng: u64,
}

impl AsyncShapeGrid {
    pub fn new(
        pair: ShapePair,
        action_map: ActionMap,
        valence_flipped: bool,
        saccade: bool,
        seed: u64,
    ) -> Self {
        let mut g = Self {
            pair,
            action_map,
            valence_flipped,
            saccade,
            cam: (0, 0),
            last_cam_delta: (0, 0),
            tick: 0,
            agent: (9, 5),
            slots: vec![
                ItemSlot {
                    kind: 0,
                    anchor: None,
                    respawn_in: 0,
                },
                ItemSlot {
                    kind: 0,
                    anchor: None,
                    respawn_in: 0,
                },
                ItemSlot {
                    kind: 1,
                    anchor: None,
                    respawn_in: 0,
                },
                ItemSlot {
                    kind: 1,
                    anchor: None,
                    respawn_in: 0,
                },
            ],
            resets: 0,
            rng: seed.wrapping_add(0x9e37_79b9_7f4a_7c15).max(1),
        };
        for i in 0..4 {
            let k = g.slots[i].kind;
            g.slots[i].anchor = g.sample_anchor(k);
        }
        g
    }

    pub fn set_valence_flipped(&mut self, flipped: bool) {
        self.valence_flipped = flipped;
    }
    /// Observer-only ground-truth retinal shift on the last step (`NEVER` passed to `isla-core`).
    pub fn observer_last_shift(&self) -> (i8, i8) {
        self.last_cam_delta
    }

    fn next_u32(&mut self) -> u32 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng >> 32) as u32
    }

    fn cell_clear_halo(&self, x: i32, y: i32) -> bool {
        if x < PLAY_X0 || x > PLAY_X1 || y < PLAY_Y0 || y > PLAY_Y1 {
            return false;
        }
        if (x - self.agent.0).abs() <= 1 && (y - self.agent.1).abs() <= 1 {
            return false;
        }
        for dy in -1..=1 {
            for dx in -1..=1 {
                if is_wall(x + dx, y + dy) {
                    return false;
                }
            }
        }
        for s in &self.slots {
            if let Some((ax, ay)) = s.anchor {
                for &(ox, oy) in self.pair.offsets(s.kind) {
                    if (x - (ax + ox)).abs() <= 1 && (y - (ay + oy)).abs() <= 1 {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn sample_anchor(&mut self, kind: u8) -> Option<(i32, i32)> {
        let offs = self.pair.offsets(kind);
        for _ in 0..256 {
            let x = PLAY_X0 + (self.next_u32() as i32).rem_euclid(PLAY_X1 - PLAY_X0 + 1);
            let y = PLAY_Y0 + (self.next_u32() as i32).rem_euclid(PLAY_Y1 - PLAY_Y0 + 1);
            if offs
                .iter()
                .all(|&(ox, oy)| self.cell_clear_halo(x + ox, y + oy))
            {
                return Some((x, y));
            }
        }
        None
    }

    fn map_dir(map: ActionMap, key: u16) -> (i32, i32) {
        let sh = match map {
            ActionMap::Identity => 0,
            ActionMap::Rotate90 => 1,
            ActionMap::Reverse180 => 2,
        };
        match (key + sh) % 4 {
            0 => (0, -1),
            1 => (1, 0),
            2 => (0, 1),
            _ => (-1, 0),
        }
    }
}

impl Environment for AsyncShapeGrid {
    fn name(&self) -> &'static str {
        self.pair.label()
    }
    fn width(&self) -> u16 {
        ASYNC_W
    }
    fn height(&self) -> u16 {
        ASYNC_H
    }
    fn num_actions(&self) -> u16 {
        4
    }

    fn render_into(&self, out: &mut [u8]) {
        assert_eq!(out.len(), ASYNC_LEN);
        out.fill(0);
        let (cx, cy) = (i32::from(self.cam.0), i32::from(self.cam.1));
        let mut put = |x: i32, y: i32| {
            let (rx, ry) = (x + cx, y + cy);
            if rx >= 0 && ry >= 0 && rx < W && ry < H {
                out[(ry * W + rx) as usize] = 1;
            }
        };
        for y in PLAY_Y0..=PLAY_Y1 {
            for x in PLAY_X0..=PLAY_X1 {
                if is_wall(x, y) {
                    put(x, y);
                }
            }
        }
        for s in &self.slots {
            if let Some((ax, ay)) = s.anchor {
                for &(ox, oy) in self.pair.offsets(s.kind) {
                    put(ax + ox, ay + oy);
                }
            }
        }
        put(self.agent.0, self.agent.1);
    }

    fn step(&mut self, key: u16) -> Result<EnvStep, String> {
        if key >= 4 {
            return Err(format!("invalid async_grid action {key}"));
        }
        self.tick += 1;
        let (dx, dy) = Self::map_dir(self.action_map, key);
        let (nx, ny) = (
            (self.agent.0 + dx).clamp(PLAY_X0, PLAY_X1),
            (self.agent.1 + dy).clamp(PLAY_Y0, PLAY_Y1),
        );
        if !is_wall(nx, ny) {
            self.agent = (nx, ny);
        }

        // Advance pending asynchronous respawn timers FIRST, skipping same-tick consumption below.
        for i in 0..self.slots.len() {
            if self.slots[i].anchor.is_none() {
                if self.slots[i].respawn_in > 1 {
                    self.slots[i].respawn_in -= 1;
                } else {
                    let k = self.slots[i].kind;
                    self.slots[i].anchor = self.sample_anchor(k);
                    self.slots[i].respawn_in = if self.slots[i].anchor.is_some() { 0 } else { 1 };
                }
            }
        }

        let (mut utility, mut meta) = (0.0f32, ObserverMeta::default());
        for i in 0..self.slots.len() {
            if let Some((ax, ay)) = self.slots[i].anchor
                && self
                    .pair
                    .offsets(self.slots[i].kind)
                    .iter()
                    .any(|&(ox, oy)| (ax + ox, ay + oy) == self.agent)
            {
                let is_pos = (self.slots[i].kind == 0) ^ self.valence_flipped;
                utility = if is_pos { 1.0 } else { -1.0 };
                meta.positive_event = is_pos;
                meta.negative_event = !is_pos;
                self.slots[i].anchor = None;
                // Strict asynchronous delayed respawn (3..=9 ticks later -> kills valence_respawn!).
                self.slots[i].respawn_in = 3 + (self.next_u32() % 7) as u8;
                self.resets += 1;
                break;
            }
        }

        if self.saccade && self.tick.is_multiple_of(4) {
            let (ox, oy) = self.cam;
            let mut choices = Vec::with_capacity(8);
            for dyc in -1i8..=1 {
                for dxc in -1i8..=1 {
                    if dxc == 0 && dyc == 0 {
                        continue;
                    }
                    let (nx, ny) = (ox + dxc, oy + dyc);
                    if (-1..=1).contains(&nx) && (-1..=1).contains(&ny) {
                        choices.push((dxc, dyc));
                    }
                }
            }
            let (dxc, dyc) = choices[(self.next_u32() as usize) % choices.len()];
            self.cam = (ox + dxc, oy + dyc);
            self.last_cam_delta = (dxc, dyc);
        } else {
            self.last_cam_delta = (0, 0);
        }
        meta.serve_or_reset = self.resets;
        Ok(EnvStep {
            accepted_key: key,
            utility,
            effort: 0.001,
            meta,
        })
    }
}

/// Autonomous diagonal `1x1` ball bouncing elastically inside a `20x12` binary retina with walls.
pub struct BouncingBallGrid {
    pub x: i32,
    pub y: i32,
    pub vx: i32,
    pub vy: i32,
    rng: u64,
}

impl BouncingBallGrid {
    pub fn new(seed: u64) -> Self {
        let mut b = Self {
            x: 9,
            y: 5,
            vx: 1,
            vy: 1,
            rng: seed.wrapping_add(0x517c_c1b7_2722_0a95).max(1),
        };
        b.vx = if b.next_u32() & 1 == 0 { 1 } else { -1 };
        b.vy = if b.next_u32() & 1 == 0 { 1 } else { -1 };
        b.x = 3 + (b.next_u32() as i32).rem_euclid(14);
        b.y = 3 + (b.next_u32() as i32).rem_euclid(6);
        if is_wall(b.x, b.y) {
            b.x = 9;
            b.y = 5;
        }
        b
    }

    fn next_u32(&mut self) -> u32 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng >> 32) as u32
    }

    pub fn render(&self, out: &mut [u8]) {
        out.fill(0);
        for y in 0..H {
            for x in 0..W {
                if is_wall(x, y) {
                    out[(y * W + x) as usize] = 1;
                }
            }
        }
        out[(self.y * W + self.x) as usize] = 1;
    }

    /// Anonymous 8-neighbor binary retina crop around `(self.x, self.y)` (retina edge = `1`).
    pub fn local_retina_8(&self, frame: &[u8]) -> [u8; 8] {
        const OFFS: [(i32, i32); 8] = [
            (-1, -1),
            (0, -1),
            (1, -1),
            (-1, 0),
            (1, 0),
            (-1, 1),
            (0, 1),
            (1, 1),
        ];
        let mut bits = [0u8; 8];
        for (i, &(ox, oy)) in OFFS.iter().enumerate() {
            let (nx, ny) = (self.x + ox, self.y + oy);
            bits[i] = if nx < 0 || ny < 0 || nx >= W || ny >= H {
                1
            } else {
                frame[(ny * W + nx) as usize]
            };
        }
        bits
    }

    /// Advance 1 tick. Returns `(dx, dy, bounced)` where `bounced` is observer-only scoring metadata.
    pub fn step_ball(&mut self) -> (i32, i32, bool) {
        let solid = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H || is_wall(x, y);
        let (ovx, ovy) = (self.vx, self.vy);
        let hx = solid(self.x + self.vx, self.y);
        let hy = solid(self.x, self.y + self.vy);
        if hx {
            self.vx = -self.vx;
        }
        if hy {
            self.vy = -self.vy;
        }
        if !hx && !hy && solid(self.x + self.vx, self.y + self.vy) {
            self.vx = -self.vx;
            self.vy = -self.vy;
        }
        if !solid(self.x + self.vx, self.y + self.vy) {
            self.x += self.vx;
            self.y += self.vy;
        }
        (self.vx, self.vy, self.vx != ovx || self.vy != ovy)
    }

    /// Respawn ball to a new free random cell & diagonal to avoid getting trapped on a short periodic loop.
    pub fn teleport_fresh(&mut self) {
        for _ in 0..64 {
            let x = (self.next_u32() as i32).rem_euclid(W);
            let y = (self.next_u32() as i32).rem_euclid(H);
            if !is_wall(x, y) {
                self.x = x;
                self.y = y;
                break;
            }
        }
        self.vx = if self.next_u32() & 1 == 0 { 1 } else { -1 };
        self.vy = if self.next_u32() & 1 == 0 { 1 } else { -1 };
    }
}
