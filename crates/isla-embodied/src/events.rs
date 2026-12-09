//! L0 sparse change and 4-neighbor edge-shift event extractor.
//!
//! Strictly zero heap allocation on the per-tick hot path after construction.
//! Validates exact dimensions and binary `{0, 1}` luminance before mutating state.

use crate::SensoryInput;
use isla_core::CoreError;
use serde::{Deserialize, Serialize};

const SHIFT_CLAMP: i32 = 4;

/// Borrowed read-only view of L0 sparse events produced on the latest tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventView<'a> {
    /// True only when a genuine previous frame existed without an intervening gap.
    pub transition_valid: bool,
    /// Indices `y * width + x` that flipped `0 -> 1`.
    pub onset: &'a [u16],
    /// Indices `y * width + x` that flipped `1 -> 0`.
    pub offset: &'a [u16],
    /// Clamped 4-neighbor net edge progression `[right - left, down - up]` in `[-4, 4]`.
    pub edge_shift: [i32; 2],
    /// Unclamped 4-neighbor net edge progression `[right - left, down - up]`.
    pub raw_edge_shift: [i32; 2],
    /// Total active (`== 1`) cells in the current frame.
    pub active_cells: u32,
}

impl EventView<'_> {
    /// Number of sparse change spikes (`onset + offset`).
    #[inline]
    pub fn spike_count(&self) -> u32 {
        (self.onset.len() + self.offset.len()) as u32
    }
}

/// Persistent L0 state stored inside the learner graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventLayer {
    width: u16,
    height: u16,
    has_prev: bool,
    prev: Vec<u8>,
    onset: Vec<u16>,
    offset: Vec<u16>,
    edge_shift: [i32; 2],
    raw_edge_shift: [i32; 2],
    active_cells: u32,
    transition_valid: bool,
    pub total_steps: u64,
    pub valid_transitions: u64,
    pub truncated_shifts: u64,
    pub max_abs_raw_shift: u32,
}

impl EventLayer {
    pub fn new(width: u16, height: u16) -> Result<Self, CoreError> {
        let n = usize::from(width) * usize::from(height);
        if n == 0 || n > usize::from(u16::MAX) {
            return Err(CoreError::InvalidDimensions { width, height });
        }
        Ok(Self {
            width,
            height,
            has_prev: false,
            prev: vec![0u8; n],
            onset: Vec::with_capacity(n),
            offset: Vec::with_capacity(n),
            edge_shift: [0, 0],
            raw_edge_shift: [0, 0],
            active_cells: 0,
            transition_valid: false,
            total_steps: 0,
            valid_transitions: 0,
            truncated_shifts: 0,
            max_abs_raw_shift: 0,
        })
    }

    #[inline]
    pub fn width(&self) -> u16 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u16 {
        self.height
    }

    #[inline]
    pub fn has_prev(&self) -> bool {
        self.has_prev
    }

    #[inline]
    pub fn view(&self) -> EventView<'_> {
        EventView {
            transition_valid: self.transition_valid,
            onset: &self.onset,
            offset: &self.offset,
            edge_shift: self.edge_shift,
            raw_edge_shift: self.raw_edge_shift,
            active_cells: self.active_cells,
        }
    }

    pub fn validate(&self, frame: SensoryInput<'_>) -> Result<(), CoreError> {
        if frame.width != self.width || frame.height != self.height {
            return Err(CoreError::DimensionMismatch {
                expected: (self.width, self.height),
                got: (frame.width, frame.height),
            });
        }
        let expected = usize::from(self.width) * usize::from(self.height);
        if frame.cells.len() != expected {
            return Err(CoreError::LengthMismatch {
                expected,
                got: frame.cells.len(),
            });
        }
        if let Some((idx, &val)) = frame.cells.iter().enumerate().find(|(_, v)| **v > 1) {
            return Err(CoreError::NonBinaryCell { index: idx, value: val });
        }
        Ok(())
    }

    /// Clear transient continuity on real censorship / missingness without touching slow counters.
    pub fn clear_continuity(&mut self) {
        self.has_prev = false;
        self.onset.clear();
        self.offset.clear();
        self.edge_shift = [0, 0];
        self.raw_edge_shift = [0, 0];
        self.active_cells = 0;
        self.transition_valid = false;
    }

    /// Install an opening frame after a physical camera disconnect; emits no transition.
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        self.validate(opening)?;
        self.prev.copy_from_slice(opening.cells);
        self.has_prev = true;
        self.onset.clear();
        self.offset.clear();
        self.edge_shift = [0, 0];
        self.raw_edge_shift = [0, 0];
        self.active_cells = opening.cells.iter().map(|&v| u32::from(v)).sum();
        self.transition_valid = false;
        Ok(())
    }

    /// Ingest a valid frame and update sparse onset/offset and 4-neighbor edge progression.
    /// Does not mutate state if `frame` fails validation.
    pub fn observe(&mut self, frame: SensoryInput<'_>) -> Result<EventView<'_>, CoreError> {
        self.validate(frame)?;
        self.onset.clear();
        self.offset.clear();
        self.active_cells = frame.cells.iter().map(|&v| u32::from(v)).sum();
        self.total_steps += 1;

        if !self.has_prev {
            self.prev.copy_from_slice(frame.cells);
            self.has_prev = true;
            self.edge_shift = [0, 0];
            self.raw_edge_shift = [0, 0];
            self.transition_valid = false;
            return Ok(self.view());
        }

        let w = usize::from(self.width);
        let h = usize::from(self.height);
        let before = &self.prev;
        let after = frame.cells;
        let (mut r_cnt, mut l_cnt, mut d_cnt, mut u_cnt) = (0i32, 0i32, 0i32, 0i32);

        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let i = row + x;
                let b = before[i];
                let a = after[i];
                if b == a {
                    continue;
                }
                if a == 1 {
                    self.onset.push(i as u16);
                    if x > 0 && before[i - 1] == 1 {
                        r_cnt += 1;
                    }
                    if x + 1 < w && before[i + 1] == 1 {
                        l_cnt += 1;
                    }
                    if y > 0 && before[i - w] == 1 {
                        d_cnt += 1;
                    }
                    if y + 1 < h && before[i + w] == 1 {
                        u_cnt += 1;
                    }
                } else {
                    self.offset.push(i as u16);
                }
            }
        }

        let raw_dx = r_cnt - l_cnt;
        let raw_dy = d_cnt - u_cnt;
        let max_abs = raw_dx.unsigned_abs().max(raw_dy.unsigned_abs());
        if max_abs > self.max_abs_raw_shift {
            self.max_abs_raw_shift = max_abs;
        }
        let dx = raw_dx.clamp(-SHIFT_CLAMP, SHIFT_CLAMP);
        let dy = raw_dy.clamp(-SHIFT_CLAMP, SHIFT_CLAMP);
        if dx != raw_dx || dy != raw_dy {
            self.truncated_shifts += 1;
        }

        self.prev.copy_from_slice(after);
        self.raw_edge_shift = [raw_dx, raw_dy];
        self.edge_shift = [dx, dy];
        self.transition_valid = true;
        self.valid_transitions += 1;
        Ok(self.view())
    }
}
