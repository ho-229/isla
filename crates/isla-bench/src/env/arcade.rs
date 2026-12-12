//! Physical one-paddle courts ported from legacy `cooperation_courts/arcade_world.rs`,
//! extended with native internal actuator `polarity` (`+1` or `-1`) inside `Drive::apply`.
//! Only the composited binary `16x9` retina frame, `accepted_key`, and scalar utility go to `isla-core`.

use super::{EnvStep, Environment, ObserverMeta, RETINA_H, RETINA_LEN, RETINA_W};
use serde::{Deserialize, Serialize};

const DEPTH: f32 = 1280.;
const SPAN: f32 = 720.;
const RADIUS: f32 = 11.;
const PADDLE_DEPTH: f32 = 56.;
const PADDLE_HALF: f32 = 60.;
const FACE: f32 = PADDLE_DEPTH + 18. + RADIUS;
const DT: f32 = 1. / 120.;
const FULL_RACK: u16 = (1 << 12) - 1;
const RAW_W: usize = 32;
const RAW_H: usize = 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CourtKind {
    WallSide,
    WallBottom,
    BricksSide,
    BricksBottom,
}

impl CourtKind {
    pub const ALL: [Self; 4] = [
        Self::WallSide,
        Self::WallBottom,
        Self::BricksSide,
        Self::BricksBottom,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::WallSide => "wall-side",
            Self::WallBottom => "wall-bottom",
            Self::BricksSide => "bricks-side",
            Self::BricksBottom => "bricks-bottom",
        }
    }

    const fn bricks_enabled(self) -> bool {
        matches!(self, Self::BricksSide | Self::BricksBottom)
    }

    const fn view(self, left: bool) -> View {
        match self {
            Self::WallSide | Self::BricksSide if left => View::Left,
            Self::WallSide | Self::BricksSide => View::Right,
            Self::WallBottom | Self::BricksBottom => View::Bottom,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum View {
    Left,
    Right,
    Bottom,
}

impl View {
    fn screen(self, depth: f32, transverse: f32) -> [f64; 2] {
        let d = f64::from(depth) / f64::from(DEPTH);
        let s = f64::from(transverse) / f64::from(SPAN);
        match self {
            Self::Left => [d, s],
            Self::Right => [1. - d, s],
            Self::Bottom => [s, 1. - d],
        }
    }
}

/// Actuator mechanical decoder matching legacy `pong.rs::MotorDecoder::decode`.
/// `polarity` is `+1` (normal) or `-1` (reversed internal force direction).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Drive {
    value: f32,
    sustain: u8,
    hold: u8,
}

impl Drive {
    fn apply(&mut self, key: u16, polarity: i8) -> f32 {
        let command = (f32::from(key) - 1.) * f32::from(polarity);
        if command != 0. {
            let previous = self.value.signum();
            if previous != 0. && command.signum() != previous && self.hold > 0 {
                self.hold -= 1;
                let braking = self.value * 0.78 + command * 0.18;
                self.value = if previous > 0. {
                    braking.clamp(0., 1.)
                } else {
                    braking.clamp(-1., 0.)
                };
            } else {
                self.hold = 2;
                self.sustain = 3;
                self.value = (self.value * 0.9 + command * 0.72).clamp(-1., 1.);
            }
        } else if self.sustain > 0 {
            self.sustain -= 1;
            self.value = (self.value * 0.96).clamp(-1., 1.);
        } else {
            self.value = (self.value * 0.86).clamp(-1., 1.);
        }
        if self.value.abs() < 0.02 {
            self.value = 0.;
            self.hold = 0;
        }
        self.value
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArcadeWorld {
    kind: CourtKind,
    view: View,
    bricks_enabled: bool,
    polarity: i8,
    ball: [f32; 2],
    velocity: [f32; 2],
    paddle: f32,
    drive: Drive,
    bricks: u16,
    serve: u64,
    rack: u64,
    rng: u64,
}

#[derive(Clone, Copy)]
enum Contact {
    Wall(usize),
    Paddle,
    Miss,
    Brick(usize, usize),
}

fn brick_bounds(index: usize) -> ([f32; 2], [f32; 2]) {
    let depth = [0.72, 0.84][index / 6];
    let transverse = (index % 6) as f32 / 6. + 0.5 / 6.;
    (
        [(depth - 0.025) * DEPTH, (transverse - 0.06) * SPAN],
        [(depth + 0.025) * DEPTH, (transverse + 0.06) * SPAN],
    )
}

fn brick_contact(point: [f32; 2], delta: [f32; 2], index: usize) -> Option<(f32, usize)> {
    let (low, high) = brick_bounds(index);
    let mut entry = f32::NEG_INFINITY;
    let mut exit = f32::INFINITY;
    let mut normal = 0;
    for axis in 0..2 {
        let lo = low[axis] - RADIUS;
        let hi = high[axis] + RADIUS;
        if delta[axis] == 0. {
            if !(lo..=hi).contains(&point[axis]) {
                return None;
            }
            continue;
        }
        let a = (lo - point[axis]) / delta[axis];
        let b = (hi - point[axis]) / delta[axis];
        let first = a.min(b);
        if first > entry {
            entry = first;
            normal = axis;
        }
        exit = exit.min(a.max(b));
    }
    (entry <= exit && (0. ..=1.).contains(&entry)).then_some((entry, normal))
}

impl ArcadeWorld {
    pub fn new(kind: CourtKind, left: bool, seed: u64) -> Self {
        let bricks_enabled = kind.bricks_enabled();
        let mut world = Self {
            kind,
            view: kind.view(left),
            bricks_enabled,
            polarity: 1,
            ball: [0.; 2],
            velocity: [0.; 2],
            paddle: SPAN / 2.,
            drive: Drive::default(),
            bricks: if bricks_enabled { FULL_RACK } else { 0 },
            serve: 0,
            rack: u64::from(bricks_enabled),
            rng: seed.max(1),
        };
        world.new_serve();
        world
    }

    /// Flip internal actuator force polarity (`+1` normal, `-1` reversed).
    /// `accepted_key` returned by [`Environment::step`] always echoes the executed key verbatim.
    pub fn set_reversed(&mut self, reversed: bool) {
        self.polarity = if reversed { -1 } else { 1 };
    }

    fn random_unit(&mut self) -> f32 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng >> 40) as f32 / (1_u32 << 24) as f32 * 2. - 1.
    }

    fn new_serve(&mut self) {
        self.serve += 1;
        self.paddle = SPAN / 2.;
        self.ball = [DEPTH / 2., SPAN / 2. + self.random_unit() * SPAN * 0.18];
        let transverse = 90. + self.random_unit().abs() * 130.;
        self.velocity = [
            -420.,
            if self.random_unit() >= 0. {
                transverse
            } else {
                -transverse
            },
        ];
    }

    fn collision(&self, delta: [f32; 2]) -> Option<(f32, Contact)> {
        let mut best = None;
        let mut offer = |time: f32, event: Contact| {
            if (0. ..=1.).contains(&time) && best.as_ref().is_none_or(|(t, _)| time < *t) {
                best = Some((time, event));
            }
        };
        if delta[1] != 0. {
            let edge = if delta[1] < 0. { RADIUS } else { SPAN - RADIUS };
            offer((edge - self.ball[1]) / delta[1], Contact::Wall(1));
        }
        if delta[0] > 0. {
            offer((DEPTH - RADIUS - self.ball[0]) / delta[0], Contact::Wall(0));
        } else if delta[0] < 0. {
            let time = (FACE - self.ball[0]) / delta[0];
            let crossing = self.ball[1] + time * delta[1];
            if (crossing - self.paddle).abs() <= PADDLE_HALF + RADIUS {
                offer(time, Contact::Paddle);
            }
            offer((RADIUS - self.ball[0]) / delta[0], Contact::Miss);
        }
        if self.bricks != 0 {
            for index in 0..12 {
                if self.bricks & (1 << index) == 0 {
                    continue;
                }
                if let Some((t, normal)) = brick_contact(self.ball, delta, index) {
                    offer(t, Contact::Brick(index, normal));
                }
            }
        }
        best
    }

    /// Raw 32x18 luminance plane matching legacy `arcade_world::World::pixels`.
    pub fn raw_pixels(&self) -> [f64; RAW_W * RAW_H] {
        let mut values = [0.; RAW_W * RAW_H];
        let paddle_luma = f64::from(0.82_f32);
        for index in 0..12 {
            if self.bricks & (1 << index) == 0 {
                continue;
            }
            let (low, high) = brick_bounds(index);
            let a = self.view.screen(low[0], low[1]);
            let b = self.view.screen(high[0], high[1]);
            let x0 = (31. * a[0].min(b[0])).ceil() as usize;
            let x1 = (31. * a[0].max(b[0])).floor() as usize;
            let y0 = (17. * a[1].min(b[1])).ceil() as usize;
            let y1 = (17. * a[1].max(b[1])).floor() as usize;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    values[RAW_W * y + x] = paddle_luma;
                }
            }
        }
        let site = |p: [f64; 2]| ((p[0] * 31.).round() as i32, (p[1] * 17.).round() as i32);
        let mut paint = |x: i32, y: i32, value: f64| {
            if (0..RAW_W as i32).contains(&x) && (0..RAW_H as i32).contains(&y) {
                values[RAW_W * (y as usize) + (x as usize)] = value;
            }
        };
        let (px, py) = site(self.view.screen(PADDLE_DEPTH, self.paddle));
        if self.view == View::Bottom {
            for offset in -3..=3 {
                paint(px + offset, py, paddle_luma);
            }
        } else {
            for offset in -2..=2 {
                paint(px, py + offset, paddle_luma);
            }
        }
        let (bx, by) = site(self.view.screen(self.ball[0], self.ball[1]));
        for (dx, dy) in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)] {
            paint(bx + dx, by + dy, 1.);
        }
        values
    }

    /// Observer-only ground-truth `16x9` retina cells for paddle and ball (`NEVER` passed to `isla-core`).
    pub fn observer_paddle_ball_cells(&self) -> (Vec<(i32, i32)>, (i32, i32)) {
        let site = |p: [f64; 2]| ((p[0] * 31.).round() as i32, (p[1] * 17.).round() as i32);
        let (px, py) = site(self.view.screen(PADDLE_DEPTH, self.paddle));
        let mut pcells = Vec::new();
        let mut push = |rx: i32, ry: i32| {
            if (0..RAW_W as i32).contains(&rx) && (0..RAW_H as i32).contains(&ry) {
                let c = (rx / 2, ry / 2);
                if !pcells.contains(&c) {
                    pcells.push(c);
                }
            }
        };
        if self.view == View::Bottom {
            for o in -3..=3 {
                push(px + o, py);
            }
        } else {
            for o in -2..=2 {
                push(px, py + o);
            }
        }
        let (bx, by) = site(self.view.screen(self.ball[0], self.ball[1]));
        (pcells, ((bx / 2).clamp(0, 15), (by / 2).clamp(0, 8)))
    }

    /// Render the exact `1280x720` continuous court onto an arbitrary `w x h` binary retina
    /// (preserves exact physical proportions for resolution-invariance & scale-transfer tests).
    pub fn render_into_res(&self, w: usize, h: usize, out: &mut [u8]) {
        assert_eq!(out.len(), w * h);
        out.fill(0);
        if w == 0 || h == 0 {
            return;
        }
        let mut paint_rect = |p0: [f64; 2], p1: [f64; 2]| {
            let x0 =
                ((p0[0].min(p1[0]) * (w as f64)).floor() as i32).clamp(0, w as i32 - 1) as usize;
            let x1 = ((p0[0].max(p1[0]) * (w as f64)).ceil() as i32 - 1)
                .clamp(x0 as i32, w as i32 - 1) as usize;
            let y0 =
                ((p0[1].min(p1[1]) * (h as f64)).floor() as i32).clamp(0, h as i32 - 1) as usize;
            let y1 = ((p0[1].max(p1[1]) * (h as f64)).ceil() as i32 - 1)
                .clamp(y0 as i32, h as i32 - 1) as usize;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    out[y * w + x] = 1;
                }
            }
        };
        for index in 0..12 {
            if self.bricks & (1 << index) == 0 {
                continue;
            }
            let (low, high) = brick_bounds(index);
            paint_rect(
                self.view.screen(low[0], low[1]),
                self.view.screen(high[0], high[1]),
            );
        }
        // Paddle rendered with constant integer span around center (zero sub-pixel area flicker!).
        let pc = self.view.screen(PADDLE_DEPTH, self.paddle);
        let (px, py) = (
            (pc[0] * (w as f64 - 1.0)).round() as i32,
            (pc[1] * (h as f64 - 1.0)).round() as i32,
        );
        let mut paint_box = |cx: i32, cy: i32, hx: i32, hy: i32| {
            for y in (cy - hy).max(0)..=(cy + hy).min(h as i32 - 1) {
                for x in (cx - hx).max(0)..=(cx + hx).min(w as i32 - 1) {
                    out[y as usize * w + x as usize] = 1;
                }
            }
        };
        if self.view == View::Bottom {
            let hx = ((f64::from(PADDLE_HALF) / f64::from(SPAN)) * w as f64)
                .round()
                .max(1.0) as i32;
            let hy = (h as i32 / 18).max(0);
            paint_box(px, py, hx, hy);
        } else {
            let hx = (w as i32 / 32).max(0);
            let hy = ((f64::from(PADDLE_HALF) / f64::from(SPAN)) * h as f64)
                .round()
                .max(1.0) as i32;
            paint_box(px, py, hx, hy);
        }
        // Ball rendered with constant integer cross/box radius proportional to viewport scale.
        let bc = self.view.screen(self.ball[0], self.ball[1]);
        let (bx, by) = (
            (bc[0] * (w as f64 - 1.0)).round() as i32,
            (bc[1] * (h as f64 - 1.0)).round() as i32,
        );
        let br = ((w.max(h) as i32) / 32).max(1);
        paint_box(bx, by, br, br);
    }

    /// Observer-only normalized horizontal offset `(ball_x - paddle_x) / SPAN` in `[-1, 1]` for `WallBottom`.
    pub fn observer_norm_dx(&self) -> f64 {
        f64::from(self.ball[1] - self.paddle) / f64::from(SPAN)
    }
}

impl Environment for ArcadeWorld {
    fn name(&self) -> &'static str {
        self.kind.label()
    }

    fn width(&self) -> u16 {
        RETINA_W
    }

    fn height(&self) -> u16 {
        RETINA_H
    }

    fn num_actions(&self) -> u16 {
        3
    }

    /// Exact 2x2 downsample matching legacy `recurrent_cooperation::Graph::retina` (`sum >= 0.5`).
    fn render_into(&self, out: &mut [u8]) {
        assert_eq!(out.len(), RETINA_LEN);
        let raw = self.raw_pixels();
        for ry in 0..usize::from(RETINA_H) {
            let y0 = ry * 2;
            let row0 = y0 * RAW_W;
            let row1 = (y0 + 1) * RAW_W;
            for rx in 0..usize::from(RETINA_W) {
                let x0 = rx * 2;
                let sum = raw[row0 + x0] + raw[row0 + x0 + 1] + raw[row1 + x0] + raw[row1 + x0 + 1];
                out[ry * usize::from(RETINA_W) + rx] = u8::from(sum >= 0.5);
            }
        }
    }

    fn step(&mut self, key: u16) -> Result<EnvStep, String> {
        if key >= 3 {
            return Err(format!("invalid mechanical key {key}"));
        }
        let force = self.drive.apply(key, self.polarity);
        self.paddle = (self.paddle + force * 520. * DT).clamp(PADDLE_HALF, SPAN - PADDLE_HALF);
        let mut utility = 0.0f32;
        let mut meta = ObserverMeta::default();
        let mut remaining = DT;
        for _ in 0..4 {
            let delta = [self.velocity[0] * remaining, self.velocity[1] * remaining];
            let contact = self.collision(delta);
            let fraction = contact.map_or(1., |(t, _)| t);
            self.ball[0] += delta[0] * fraction;
            self.ball[1] += delta[1] * fraction;
            let Some((_, event)) = contact else { break };
            remaining *= 1. - fraction;
            match event {
                Contact::Wall(axis) => {
                    self.velocity[axis] = -self.velocity[axis];
                }
                Contact::Paddle => {
                    meta.positive_event = true;
                    utility = 0.55;
                    let offset = ((self.ball[1] - self.paddle) / PADDLE_HALF).clamp(-1., 1.);
                    let speed =
                        (self.velocity[0].hypot(self.velocity[1]).max(320.) + 200.).min(5000.);
                    self.velocity = [speed * (1. - 0.30 * offset.abs()), speed * 0.62 * offset];
                }
                Contact::Brick(index, axis) => {
                    self.bricks &= !(1 << index);
                    meta.tile_removed = true;
                    utility = 1.0;
                    self.velocity[axis] = -self.velocity[axis];
                    if self.bricks == 0 {
                        meta.rack_cleared = true;
                        self.rack += 1;
                        self.bricks = FULL_RACK;
                        self.new_serve();
                    }
                    break;
                }
                Contact::Miss => {
                    meta.negative_event = true;
                    utility = -0.65;
                    self.new_serve();
                    break;
                }
            }
            if remaining == 0. {
                break;
            }
        }
        meta.serve_or_reset = self.serve;
        meta.rack = self.rack;
        meta.tiles_left = self.bricks.count_ones() as u16;
        let effort = if key == 1 { 0.0 } else { 0.001 };
        Ok(EnvStep {
            accepted_key: key,
            utility,
            effort,
            meta,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_polarity_reverses_force_while_echoing_exact_key() {
        let mut normal = ArcadeWorld::new(CourtKind::WallSide, false, 947);
        let mut rev = normal.clone();
        rev.set_reversed(true);
        for key in [0u16, 0, 0, 2, 1, 0, 0, 2, 2, 2] {
            let rn = normal.step(key).unwrap();
            let rr = rev.step(key).unwrap();
            assert_eq!(rn.accepted_key, key);
            assert_eq!(rr.accepted_key, key);
            assert!((normal.paddle + rev.paddle - SPAN).abs() < 1e-4);
        }
    }

    #[test]
    fn all_four_courts_render_valid_binary_retina_and_roundtrip() {
        let mut buf = vec![0u8; RETINA_LEN];
        for kind in CourtKind::ALL {
            let mut w = ArcadeWorld::new(kind, false, 2340);
            for t in 0..64u16 {
                let r = w.step(t % 3).unwrap();
                assert_eq!(r.accepted_key, t % 3);
                w.render_into(&mut buf);
                assert!(buf.iter().all(|&c| c <= 1));
            }
            let bytes = serde_json::to_vec(&w).unwrap();
            let mut copy: ArcadeWorld = serde_json::from_slice(&bytes).unwrap();
            for t in 0..32u16 {
                assert_eq!(w.step(t % 3).unwrap(), copy.step(t % 3).unwrap());
            }
            assert_eq!(w, copy);
        }
    }
}
