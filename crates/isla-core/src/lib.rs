//! `isla-core`: pure domain-agnostic, zero-GPU, zero-backprop sparse event-driven online
//! causal learner core.
//!
//! Contains **ZERO** 2D retina, pixel, coordinate, window, or visual-frontend coupling:
//! - [`ops`]: sparse top-k projection, labeled-line readout, history predictor, PRNG, validation;
//! - [`authority`]: `L3` developmental 2nd-order CUSUM/LCB [`authority::AuthorityGate`] and [`authority::SelfMonitor`];
//! - [`memory`]: [`memory::EpisodicMemory`] (DG/CA3 + spontaneous neural replay),
//!   [`memory::PlasticValenceNet`] (backprop-free Hebbian + homeostasis + 3rd-factor repulsion),
//!   and [`memory::ContextMemoryZone`] (event-gated slow working memory);
//! - [`graph`]: [`graph::SparseGraph`] (action-conditioned predictive graph + slot context switch);
//! - [`zone`]: [`zone::ZoneGraph`] (multi-zone emergent assembly research graph);
//! - [`stream`], [`stream_zones`], [`recruit`], [`subgoal`], [`latent`]: domain-agnostic binary-stream
//!   causal agency, conjunctive/cross-channel/3-way recruitment, hierarchical AND/OR subgoal & curiosity
//!   planning (via domain-agnostic [`subgoal::MotorBridge`]), and emergent latent-state assemblies.

pub mod authority;
pub mod graph;
pub mod latent;
pub mod memory;
pub mod ops;
pub mod recruit;
pub mod relation;
pub mod stream;
pub mod stream_zones;
pub mod subgoal;
pub mod zone;

use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreError {
    InvalidDimensions { width: u16, height: u16 },
    InvalidActionCount { actions: u16 },
    InvalidHoldLength,
    DimensionMismatch { expected: (u16, u16), got: (u16, u16) },
    LengthMismatch { expected: usize, got: usize },
    NonBinaryCell { index: usize, value: u8 },
    InvalidAction { action: u16, num_actions: u16 },
    NonFiniteScalar { field: &'static str },
    Serialization(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => write!(f, "invalid sensory dimensions {width}x{height}"),
            Self::InvalidActionCount { actions } => write!(f, "invalid action count {actions} (must be >= 2)"),
            Self::InvalidHoldLength => write!(f, "invalid hold or lag length"),
            Self::DimensionMismatch { expected, got } => write!(f, "expected {}x{} frame, got {}x{}", expected.0, expected.1, got.0, got.1),
            Self::LengthMismatch { expected, got } => write!(f, "expected {expected} cells, got {got}"),
            Self::NonBinaryCell { index, value } => write!(f, "non-binary cell value {value} at index {index} (expected 0 or 1)"),
            Self::InvalidAction { action, num_actions } => write!(f, "action {action} out of range 0..{num_actions}"),
            Self::NonFiniteScalar { field } => write!(f, "non-finite scalar in `{field}`"),
            Self::Serialization(msg) => write!(f, "serialization error: {msg}"),
        }
    }
}
impl std::error::Error for CoreError {}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextState { #[default] ProvisionalInitial, Provisional(u16), Unknown, Confirmed(u16) }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ablation { LocalOnly, WithWorldModel, WithMemory, #[default] Full }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthoritySource { Exploration, LocalPolicy, Verification, UpperProposal, UnknownFallback }

/// Active hypothesis-testing policy (default `Disagreement`; others for controlled ablation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerifyMode { #[default] Disagreement, RandomOnly, Disabled, Always }
