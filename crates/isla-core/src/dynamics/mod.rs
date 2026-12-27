//! Stage 14.0+ anonymous multi-hop local predictive-coding dynamical core (`MetaPhasePoolAgent`).
//!
//! Historical Stage 13.0–13.10 `UnifiedDynAgent`, `TakeoverController`, and `CreditCalibrator`
//! are preserved verbatim on read-only archive branch `archive/v2-stage13` (`b3e1b29`).

pub mod meta_phase;

pub use meta_phase::{MetaPhaseConfig, MetaPhasePoolAgent, MetaPhaseStats, PeerLesion};
