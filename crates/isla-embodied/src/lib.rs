//! `isla-embodied`: application-layer 2D visual/motor frontend and unified closed-loop embodied player.
//!
//! Built cleanly on top of domain-agnostic [`isla_core`]:
//! - [`events`]: `L0` sparse change & 4-neighbor edge-shift extractor (`EventLayer`);
//! - [`motion`]: 2D global integer camera-shift compensation (`MotionCompLayer`) & external rollout;
//! - [`agency`]: 2D dual-pathway reafference-cancellation body/ego agency field (`ReafferenceField`);
//! - [`tool`]: 2D conditional-contact indirect tool tracker (`ContactToolTracker`);
//! - [`frontend`]: unified 2D isotropic visual frontend (`VisualFrontend`) bridging `isla_core::memory`;
//! - [`planner2d`]: read-only 2D key-door / box-push multi-step planner (`Planner2D`);
//! - [`agent`]: single unified closed-loop player [`EmbodiedAgent`] and clean [`PlayerConfig`].

pub mod agency;
pub mod agent;
pub mod events;
pub mod frontend;
pub mod motion;
pub mod planner2d;
pub mod tool;

pub use agent::{BRIDGE_2D_BITS, EmbodiedAgent, PlayerConfig, QueryOut, StepStats, StreamAttachConfig};
pub use isla_core::{Ablation, AuthoritySource, ContextState, CoreError, VerifyMode};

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
        Self { width, height, cells }
    }
}

/// One physical-step input to [`EmbodiedAgent`] (no oracle labels, no coordinates, no `terminal`).
#[derive(Clone, Copy, Debug)]
pub struct StepInput<'a> {
    pub frame: Option<SensoryInput<'a>>,
    pub prev_action: Option<u16>,
    pub utility: f32,
    pub effort: f32,
}
