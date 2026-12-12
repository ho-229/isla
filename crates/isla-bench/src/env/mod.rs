//! Physical and diagnostic environments for evaluating `isla-embodied` and `isla-core`.
//!
//! For 2D retina tasks, only the anonymous binary retina frame (`width * height` in `{0, 1}`),
//! `accepted_key` (efference copy), scalar `utility`, and `effort` may enter `isla-embodied`
//! (which translates frames into domain-agnostic `EntityObs` for `isla-core`).
//! `ObserverMeta` is strictly for external scoring / logging.

pub mod arcade;
pub mod async_grid;
pub mod grid;
pub mod sandbox;
pub mod symbol_stream;

use isla_embodied::SensoryInput;
use serde::{Deserialize, Serialize};

pub const RETINA_W: u16 = 16;
pub const RETINA_H: u16 = 9;
pub const RETINA_LEN: usize = (RETINA_W as usize) * (RETINA_H as usize);

/// Observer-only referee / apparatus receipt (NEVER passed to `isla-core`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObserverMeta {
    pub positive_event: bool,
    pub negative_event: bool,
    pub tile_removed: bool,
    pub rack_cleared: bool,
    pub serve_or_reset: u64,
    pub rack: u64,
    pub tiles_left: u16,
}

/// Receipt emitted by a physical apparatus after executing `action`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvStep {
    /// Exact action accepted by the actuator (guaranteed `== submitted` on `Ok`).
    pub accepted_key: u16,
    pub utility: f32,
    pub effort: f32,
    pub meta: ObserverMeta,
}

/// Common environment interface producing anonymous binary frames.
pub trait Environment {
    fn name(&self) -> &'static str;
    fn width(&self) -> u16;
    fn height(&self) -> u16;
    fn num_actions(&self) -> u16;
    fn render_into(&self, out: &mut [u8]);
    fn step(&mut self, key: u16) -> Result<EnvStep, String>;

    fn sensory_view<'a>(&self, buf: &'a mut Vec<u8>) -> SensoryInput<'a> {
        let len = usize::from(self.width()) * usize::from(self.height());
        if buf.len() != len {
            buf.resize(len, 0);
        }
        self.render_into(buf);
        SensoryInput::new(self.width(), self.height(), buf)
    }
}
