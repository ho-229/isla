//! ISLA v2 Dynamics core (Stage 14.0+): domain-agnostic continuous-time anonymous multi-hop
//! local predictive-coding assembly pool (`MetaPhasePoolAgent`).
//!
//! Frozen read-only historical archives:
//! - `v1` (`73249d7`): ISLA v1 (`RelGraph`, `isla-embodied`, `isla-bench`).
//! - `archive/v2-symbolic` (`496e244`): Stage 1–12.1 symbolic/relational/transducer/early-`DynAgent`.
//! - `archive/v2-stage12` (`16b6d66`): Stage 12.2–12.8 unified dynamics (`verify 7/7`).
//! - `archive/v2-stage13` (`b3e1b29`): Stage 13.0–13.10 unified 4-pillar `UnifiedDynAgent` (`verify 6/6`).

pub mod dynamics;

pub use dynamics::{MetaPhaseConfig, MetaPhasePoolAgent, MetaPhaseStats, PeerLesion};

use serde::{Deserialize, Serialize};

pub fn save_bytes<T: Serialize>(v: &T) -> Result<Vec<u8>, String> {
    serde_json::to_vec(v).map_err(|e| e.to_string())
}

pub fn load_bytes<T: for<'de> Deserialize<'de>>(b: &[u8]) -> Result<T, String> {
    serde_json::from_slice(b).map_err(|e| e.to_string())
}
