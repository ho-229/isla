//! `isla-embodied`: 2D visual/motor frontend and pure-`RelGraph` closed-loop embodied player.
//!
//! Built cleanly on top of domain-agnostic [`isla_core`]:
//! - [`motion`]: 2D global integer camera-shift compensation ([`motion::MotionCompLayer`]);
//! - [`agency`]: 2D dual-pathway reafference-cancellation body/ego agency field ([`agency::ReafferenceField`]);
//! - [`frontend`]: anti-shatter 2D contour tracker & resolution-invariant foveal log-scale
//!   entity-relation encoder ([`frontend::VisualFrontend`]);
//! - [`agent`]: unified pure-`RelGraph` closed-loop player ([`EmbodiedAgent`] and [`PlayerConfig`]).

pub mod agency;
pub mod agent;
pub mod frontend;
pub mod motion;

pub use agent::{AgentTelemetry, EmbodiedAgent, PlayerConfig, StepStats};
pub use isla_core::{
    AuthoritySource, CoreError, Mode, SymbolCall, SymbolConfig, SymbolReadout, SymbolStatus,
};

/// Borrowed binary 2D retina frame (`0` or `1` per cell, row-major `width * height`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensoryInput<'a> {
    pub width: u16,
    pub height: u16,
    pub cells: &'a [u8],
}

impl<'a> SensoryInput<'a> {
    #[inline]
    pub const fn new(width: u16, height: u16, cells: &'a [u8]) -> Self {
        Self {
            width,
            height,
            cells,
        }
    }

    pub fn validate(&self, expected_width: u16, expected_height: u16) -> Result<(), CoreError> {
        if self.width != expected_width || self.height != expected_height {
            return Err(CoreError::DimensionMismatch {
                expected: (expected_width, expected_height),
                got: (self.width, self.height),
            });
        }
        let expected = usize::from(expected_width) * usize::from(expected_height);
        if self.cells.len() != expected {
            return Err(CoreError::LengthMismatch {
                expected,
                got: self.cells.len(),
            });
        }
        if let Some((index, &value)) = self.cells.iter().enumerate().find(|(_, v)| **v > 1) {
            return Err(CoreError::NonBinaryCell { index, value });
        }
        Ok(())
    }
}

/// One physical-step input to [`EmbodiedAgent`] (no oracle labels, no coordinates, no `terminal`).
#[derive(Clone, Copy, Debug)]
pub struct StepInput<'a> {
    pub frame: Option<SensoryInput<'a>>,
    pub context: Option<&'a [u8]>,
    pub symbol: Option<SymbolCall>,
    pub prev_action: Option<u16>,
    pub utility: f32,
    pub effort: f32,
}

impl<'a> StepInput<'a> {
    #[inline]
    pub const fn new(
        frame: Option<SensoryInput<'a>>,
        prev_action: Option<u16>,
        utility: f32,
        effort: f32,
    ) -> Self {
        Self {
            frame,
            context: None,
            symbol: None,
            prev_action,
            utility,
            effort,
        }
    }

    #[inline]
    pub const fn with_context(mut self, context: Option<&'a [u8]>) -> Self {
        self.context = context;
        self
    }

    #[inline]
    pub const fn with_symbol(mut self, symbol: Option<SymbolCall>) -> Self {
        self.symbol = symbol;
        self
    }
}
