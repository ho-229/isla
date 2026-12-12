//! `isla-core`: domain-agnostic, CPU-only, backprop-free sparse event-driven online
//! causal learner core (`RelGraph` + optional `SymbolCortex`).
//!
//! Contains no 2D retina, pixel, coordinate, window, or visual-frontend coupling:
//! - [`ops`]: sparse top-k projection, PRNG, validation, and math helpers;
//! - [`authority`]: developmental 2nd-order Page-CUSUM/LCB [`authority::AuthorityGate`];
//! - [`memory`]: [`memory::EpisodicMemory`] (DG/CA3 1-shot pattern separation + spontaneous neural replay),
//!   [`memory::PlasticValenceNet`] (local competitive Hebbian + homeostasis + 3rd-factor repulsion),
//!   and [`memory::ContextMemoryZone`] (event-gated slow working memory);
//! - [`relation`]: factorized Entity-Relation Spiking World Model ([`relation::RelGraph`]);
//! - [`symbol`]: optional proto-language / inter-agent communication cortex ([`symbol::SymbolCortex`]),
//!   decoupled from physical RX/TX transducers (`vocab_size == 0` disables it completely).

pub mod authority;
pub mod memory;
pub mod ops;
pub mod relation;
pub mod symbol;

pub use symbol::{SymbolCall, SymbolConfig, SymbolCortex, SymbolReadout, SymbolStatus};

use serde::{Deserialize, Serialize};
use std::fmt;

/// Activation path: 1-bit sparse spikes (primary) vs isomorphic sparse scalar (reference).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    #[default]
    SpikingBinary,
    SparseScalar,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreError {
    InvalidDimensions {
        width: u16,
        height: u16,
    },
    InvalidActionCount {
        actions: u16,
    },
    InvalidHoldLength,
    DimensionMismatch {
        expected: (u16, u16),
        got: (u16, u16),
    },
    LengthMismatch {
        expected: usize,
        got: usize,
    },
    NonBinaryCell {
        index: usize,
        value: u8,
    },
    InvalidAction {
        action: u16,
        num_actions: u16,
    },
    NonFiniteScalar {
        field: &'static str,
    },
    Serialization(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid sensory dimensions {width}x{height}")
            }
            Self::InvalidActionCount { actions } => {
                write!(f, "invalid action count {actions} (must be >= 2)")
            }
            Self::InvalidHoldLength => write!(f, "invalid hold or lag length"),
            Self::DimensionMismatch { expected, got } => write!(
                f,
                "expected {}x{} frame, got {}x{}",
                expected.0, expected.1, got.0, got.1
            ),
            Self::LengthMismatch { expected, got } => {
                write!(f, "expected {expected} cells, got {got}")
            }
            Self::NonBinaryCell { index, value } => write!(
                f,
                "non-binary cell value {value} at index {index} (expected 0 or 1)"
            ),
            Self::InvalidAction {
                action,
                num_actions,
            } => write!(f, "action {action} out of range 0..{num_actions}"),
            Self::NonFiniteScalar { field } => write!(f, "non-finite scalar in `{field}`"),
            Self::Serialization(msg) => write!(f, "serialization error: {msg}"),
        }
    }
}
impl std::error::Error for CoreError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthoritySource {
    Exploration,
    Verification,
    UpperProposal,
    UnknownFallback,
}
