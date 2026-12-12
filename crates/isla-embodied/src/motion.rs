//! 2D global integer camera-shift compensation ([`MotionCompLayer`]).

use crate::SensoryInput;
use isla_core::CoreError;
use serde::{Deserialize, Serialize};

/// Receipt returned by [`MotionCompLayer::observe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotionCompOut {
    pub transition_valid: bool,
    pub shift: (i8, i8),
    pub raw_interior_changes: u32,
    pub residual_changes: u32,
}

/// Pluggable 2D global integer `[-1, 1]^2` shift estimator.
/// Applies a physical multi-pixel gate (`raw >= 10`, residual reduction `>= 60%`, matched lit `>= 8`)
/// so a single small moving body never triggers a false camera-saccade shift.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionCompLayer {
    width: u16,
    height: u16,
    has_prev: bool,
    prev: Vec<u8>,
    pub last_shift: (i8, i8),
}

impl MotionCompLayer {
    pub fn new(width: u16, height: u16) -> Result<Self, CoreError> {
        let n = usize::from(width) * usize::from(height);
        if n == 0 || n > usize::from(u16::MAX) {
            return Err(CoreError::InvalidDimensions { width, height });
        }
        Ok(Self {
            width,
            height,
            has_prev: false,
            prev: vec![0; n],
            last_shift: (0, 0),
        })
    }
    pub fn validate(&self, frame: SensoryInput<'_>) -> Result<(), CoreError> {
        frame.validate(self.width, self.height)
    }
    pub fn clear_continuity(&mut self) {
        self.has_prev = false;
        self.last_shift = (0, 0);
    }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        self.validate(opening)?;
        self.prev.copy_from_slice(opening.cells);
        self.clear_continuity();
        self.has_prev = true;
        Ok(())
    }

    pub fn observe(
        &mut self,
        frame: SensoryInput<'_>,
        enabled: bool,
    ) -> Result<MotionCompOut, CoreError> {
        self.observe_ed(frame, enabled, false)
    }
    pub fn observe_ed(
        &mut self,
        frame: SensoryInput<'_>,
        enabled: bool,
        ed: bool,
    ) -> Result<MotionCompOut, CoreError> {
        self.validate(frame)?;
        let (w, h) = (usize::from(self.width), usize::from(self.height));
        if !self.has_prev || w < 3 || h < 3 {
            self.prev.copy_from_slice(frame.cells);
            self.has_prev = true;
            self.last_shift = (0, 0);
            return Ok(MotionCompOut {
                transition_valid: false,
                shift: (0, 0),
                raw_interior_changes: 0,
                residual_changes: 0,
            });
        }
        let (prev, curr) = (&self.prev, frame.cells);
        if ed && prev.as_slice() == curr {
            self.last_shift = (0, 0);
            return Ok(MotionCompOut {
                transition_valid: true,
                shift: (0, 0),
                raw_interior_changes: 0,
                residual_changes: 0,
            });
        }
        let eval_shift = |gx: i8, gy: i8| -> (u32, u32) {
            let (mut mis, mut matched_on) = (0u32, 0u32);
            for y in 1..(h - 1) {
                let (cy, py) = (y * w, (y as isize - gy as isize) as usize * w);
                for x in 1..(w - 1) {
                    let (a, b) = (curr[cy + x], prev[py + (x as isize - gx as isize) as usize]);
                    if a != b {
                        mis += 1;
                    } else if a == 1 {
                        matched_on += 1;
                    }
                }
            }
            (mis, matched_on)
        };
        let (raw, _) = eval_shift(0, 0);
        let mut best = (raw, 0u8, 0i8, 0i8, 0u32);
        if enabled && raw >= 10 {
            for gy in -1i8..=1 {
                for gx in -1i8..=1 {
                    if gx == 0 && gy == 0 {
                        continue;
                    }
                    let (mis, mon) = eval_shift(gx, gy);
                    if mon >= 8 && mis * 10 <= raw * 4 {
                        let cand = (mis, gx.unsigned_abs() + gy.unsigned_abs(), gx, gy, mon);
                        if cand < best {
                            best = cand;
                        }
                    }
                }
            }
        }
        let (gx, gy) = (best.2, best.3);
        self.prev.copy_from_slice(curr);
        self.last_shift = (gx, gy);
        Ok(MotionCompOut {
            transition_valid: true,
            shift: (gx, gy),
            raw_interior_changes: raw,
            residual_changes: best.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motion_comp_recovers_global_shift_and_ignores_small_body() {
        let (mut f0, mut f1) = (vec![0u8; 160], vec![0u8; 160]);
        for (x, y) in [
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (10, 3),
            (10, 4),
            (10, 5),
            (10, 6),
            (4, 6),
            (5, 6),
        ] {
            f0[y * 16 + x] = 1;
            f1[(y + 1) * 16 + (x - 1)] = 1;
        }
        let mut mc = MotionCompLayer::new(16, 10).unwrap();
        mc.reconnect(SensoryInput::new(16, 10, &f0)).unwrap();
        let o = mc.observe(SensoryInput::new(16, 10, &f1), true).unwrap();
        assert_eq!((o.shift, o.residual_changes), ((-1, 1), 0));
        let (mut p0, mut p1) = (vec![0u8; 160], vec![0u8; 160]);
        for y in 2..=4 {
            p0[y * 16 + 2] = 1;
            p1[(y + 1) * 16 + 2] = 1;
        }
        mc.reconnect(SensoryInput::new(16, 10, &p0)).unwrap();
        assert_eq!(
            mc.observe(SensoryInput::new(16, 10, &p1), true)
                .unwrap()
                .shift,
            (0, 0)
        );
    }
}
