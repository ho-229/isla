//! Minimal non-paddle 16x9 2D grid probe environment.
//!
//! Designed to falsify implicit 1D-paddle / reflection shortcuts immediately:
//! 4 directional actions (`0=up, 1=right, 2=down, 3=left`), anonymous binary rendering,
//! target (`+1.0`), hazard (`-1.0`), switchable static wall layouts, and native internal
//! action-map remapping (identity, 90° clockwise rotation, 180° polarity reversal).

use super::{EnvStep, Environment, ObserverMeta, RETINA_H, RETINA_LEN, RETINA_W};
use serde::{Deserialize, Serialize};

const W: i32 = RETINA_W as i32;
const H: i32 = RETINA_H as i32;

/// Internal actuator mapping applied inside the physical grid apparatus.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionMap {
    #[default]
    Identity,
    Rotate90,
    Reverse180,
}

impl ActionMap {
    fn map_dir(self, key: u16) -> (i32, i32) {
        let shift = match self {
            Self::Identity => 0,
            Self::Rotate90 => 1,
            Self::Reverse180 => 2,
        };
        match (key + shift) % 4 {
            0 => (0, -1), // up
            1 => (1, 0),  // right
            2 => (0, 1),  // down
            _ => (-1, 0), // left
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GridLayout {
    #[default]
    PillarsA,
    BarB,
}

impl GridLayout {
    fn is_wall(self, x: i32, y: i32) -> bool {
        match self {
            Self::PillarsA => (x == 5 && (2..=6).contains(&y)) || (x == 10 && (2..=6).contains(&y)),
            Self::BarB => y == 4 && (3..=12).contains(&x) && x != 8,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::PillarsA => "grid-pillars-a",
            Self::BarB => "grid-bar-b",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridProbe {
    layout: GridLayout,
    action_map: ActionMap,
    agent: (i32, i32),
    target: (i32, i32),
    hazard: (i32, i32),
    resets: u64,
    rng: u64,
}

impl GridProbe {
    pub fn new(layout: GridLayout, seed: u64) -> Self {
        let mut g = Self {
            layout,
            action_map: ActionMap::Identity,
            agent: (2, 4),
            target: (13, 4),
            hazard: (8, 1),
            resets: 0,
            rng: seed.max(1),
        };
        g.target = g.sample_free(g.agent, g.hazard);
        g.hazard = g.sample_free(g.agent, g.target);
        g
    }

    pub fn reconfigure(&mut self, layout: GridLayout, map: ActionMap) {
        self.layout = layout;
        self.action_map = map;
        if self.layout.is_wall(self.agent.0, self.agent.1) {
            self.agent = self.sample_free(self.target, self.hazard);
        }
        if self.layout.is_wall(self.target.0, self.target.1) {
            self.target = self.sample_free(self.agent, self.hazard);
        }
        if self.layout.is_wall(self.hazard.0, self.hazard.1) {
            self.hazard = self.sample_free(self.agent, self.target);
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng >> 32) as u32
    }

    fn sample_free(&mut self, avoid_a: (i32, i32), avoid_b: (i32, i32)) -> (i32, i32) {
        for _ in 0..256 {
            let x = (self.next_u32() as i32).rem_euclid(W);
            let y = (self.next_u32() as i32).rem_euclid(H);
            if !self.layout.is_wall(x, y) && (x, y) != avoid_a && (x, y) != avoid_b {
                return (x, y);
            }
        }
        (0, 0)
    }
}

impl Environment for GridProbe {
    fn name(&self) -> &'static str {
        self.layout.label()
    }

    fn width(&self) -> u16 {
        RETINA_W
    }

    fn height(&self) -> u16 {
        RETINA_H
    }

    fn num_actions(&self) -> u16 {
        4
    }

    fn render_into(&self, out: &mut [u8]) {
        assert_eq!(out.len(), RETINA_LEN);
        out.fill(0);
        for y in 0..H {
            for x in 0..W {
                if self.layout.is_wall(x, y) {
                    out[(y * W + x) as usize] = 1;
                }
            }
        }
        out[(self.agent.1 * W + self.agent.0) as usize] = 1;
        out[(self.target.1 * W + self.target.0) as usize] = 1;
        out[(self.hazard.1 * W + self.hazard.0) as usize] = 1;
    }

    fn step(&mut self, key: u16) -> Result<EnvStep, String> {
        if key >= 4 {
            return Err(format!("invalid grid action {key} (expected 0..4)"));
        }
        let (dx, dy) = self.action_map.map_dir(key);
        let nx = (self.agent.0 + dx).clamp(0, W - 1);
        let ny = (self.agent.1 + dy).clamp(0, H - 1);
        if !self.layout.is_wall(nx, ny) {
            self.agent = (nx, ny);
        }

        let mut utility = 0.0f32;
        let mut meta = ObserverMeta::default();
        if self.agent == self.target {
            utility = 1.0;
            meta.positive_event = true;
            self.resets += 1;
            self.target = self.sample_free(self.agent, self.hazard);
        } else if self.agent == self.hazard {
            utility = -1.0;
            meta.negative_event = true;
            self.resets += 1;
            self.hazard = self.sample_free(self.agent, self.target);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_maps_remap_motion_internally_while_preserving_accepted_key() {
        let mut g_id = GridProbe::new(GridLayout::PillarsA, 2340);
        g_id.agent = (2, 4);
        g_id.target = (14, 0);
        g_id.hazard = (14, 8);
        let mut g_rot = g_id.clone();
        g_rot.reconfigure(GridLayout::PillarsA, ActionMap::Rotate90);
        let mut g_rev = g_id.clone();
        g_rev.reconfigure(GridLayout::PillarsA, ActionMap::Reverse180);

        let r0 = g_id.step(0).unwrap(); // up -> (2, 3)
        let r1 = g_rot.step(0).unwrap(); // rotated -> right -> (3, 4)
        let r2 = g_rev.step(0).unwrap(); // reversed -> down -> (2, 5)
        assert_eq!(
            (r0.accepted_key, r1.accepted_key, r2.accepted_key),
            (0, 0, 0)
        );
        assert_eq!(g_id.agent, (2, 3));
        assert_eq!(g_rot.agent, (3, 4));
        assert_eq!(g_rev.agent, (2, 5));
    }

    #[test]
    fn layouts_differ_and_checkpoint_continues_identically() {
        let mut a = GridProbe::new(GridLayout::PillarsA, 99);
        let mut b = GridProbe::new(GridLayout::BarB, 99);
        let (mut fa, mut fb) = (vec![0u8; RETINA_LEN], vec![0u8; RETINA_LEN]);
        a.render_into(&mut fa);
        b.render_into(&mut fb);
        assert_ne!(fa, fb);

        for t in 0..40u16 {
            a.step(t % 4).unwrap();
        }
        let saved = serde_json::to_vec(&a).unwrap();
        let mut copy: GridProbe = serde_json::from_slice(&saved).unwrap();
        for t in 0..40u16 {
            assert_eq!(
                a.step((t * 3) % 4).unwrap(),
                copy.step((t * 3) % 4).unwrap()
            );
        }
        assert_eq!(a, copy);
        assert!(b.step(4).is_err());
    }
}
