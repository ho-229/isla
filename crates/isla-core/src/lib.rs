//! ISLA v2 Dynamics core: domain-agnostic online learning over a single bounded gated
//! bilinear dynamical substrate (`UnifiedDynAgent`) and contemporaneous takeover credit
//! (`TakeoverController`).
//!
//! Historical Stage 1–12.1 symbolic, relational, and early `DynAgent` prototypes are
//! preserved verbatim on archive branch `archive/v2-symbolic` (`496e244`); ISLA v1 is
//! preserved verbatim on branch `v1` (`73249d7`).

pub mod dynamics;

pub use dynamics::{
    HandoffMode, PolicyRole, SignedSrc, Src, TakeoverConfig, TakeoverController, TakeoverStats,
    UnifiedDynAgent, UnifiedDynConfig, UnifiedDynStats, UnifiedUnitInfo, VerifyMode,
};

use serde::{Deserialize, Serialize};

pub fn save_bytes<T: Serialize>(v: &T) -> Result<Vec<u8>, String> {
    serde_json::to_vec(v).map_err(|e| e.to_string())
}

pub fn load_bytes<T: for<'de> Deserialize<'de>>(b: &[u8]) -> Result<T, String> {
    serde_json::from_slice(b).map_err(|e| e.to_string())
}
