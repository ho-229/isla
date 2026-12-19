//! ISLA v2 core: domain-agnostic online hypothesis discovery, functional self-monitoring,
//! three-tier permissions (`Think / Predict / Act`), interventional subgoals, and frontier queries.

pub mod abstractor;
pub mod control;
pub mod dynamics;
pub mod expr;
pub mod gate;
pub mod learner;
pub mod relation;
pub mod state;
pub mod transducer;
pub mod value_probe;

pub use abstractor::{Abstractor, BinOp, BoolExpr, CmpOp, NumExpr, OpLibrary, ProgramHyp};
pub use control::{CausalAgent, FrontierTracker};
pub use dynamics::{
    DynAgent, DynConfig, DynStats, FeatKey, HandoffMode, PolicyRole, SignedSrc, Src,
    TakeoverConfig, TakeoverController, TakeoverStats, UnifiedDynAgent, UnifiedDynConfig,
    UnifiedDynStats, UnifiedUnitInfo, UnitInfo, VerifyMode,
};
pub use expr::{ConceptExpr, ConceptPool, FeatureConfig, FeaturePool};
pub use gate::{EvidenceGate, brier_loss};
pub use learner::{
    HypothesisLearner, LeafStats, LearnerConfig, MetaPrediction, MetacognitiveLearner,
};
pub use relation::{
    RelationAgent, RelationConfig, RelationPred, RelationStats, RuntimeCursor,
    affine::{StateInput, StateMode, StateSpec, StateTrigger},
    budget::MetaRegulator,
    concept::ConceptInfo,
    evidence::{DimKey, EquivState, HypId, Perm, SymmetryHyp},
    metric::{GeoPredKind, GeoPredicate},
    mode_graph::{ModeGraph, ModeRule, TransKey},
    plan::purpose::{
        PurposeAgent, PurposeConfig, PurposeDecision, PurposeDir, PurposeInfo, PurposeSource,
        PurposeStats,
    },
    screen::{RegimeSpace, SpatialRegimeInfo},
    telemetry::{
        InternalStateFeatures, LearningActionKind, LearningEvent, LearningTelemetry, ThinkPolicy,
    },
};
pub use state::{StateConfig, StateMachineLearner, StatePred, StateStats};
pub use transducer::{UnifiedAgent, UnifiedConfig, UnifiedPred, UnifiedStats};
pub use value_probe::{LearningValueProbe, LearningValueSummary, PROBE_HORIZONS};

use serde::{Deserialize, Serialize};

pub fn save_bytes<T: Serialize>(v: &T) -> Result<Vec<u8>, String> {
    serde_json::to_vec(v).map_err(|e| e.to_string())
}
pub fn load_bytes<T: for<'de> Deserialize<'de>>(b: &[u8]) -> Result<T, String> {
    serde_json::from_slice(b).map_err(|e| e.to_string())
}

#[cfg(test)]
mod stage_tests;
#[cfg(test)]
mod tests;
