//! Unified equation-level dynamical substrate (`UnifiedDynAgent`), Stage 12.7
//! takeover credit controller (`TakeoverController`), and Stage 12.8 compositional
//! credit self-calibrator (`CreditCalibrator`).
//!
//! Every internal unit obeys the single bounded gated bilinear equation:
//! `x_i^{t+1} = clamp(x_i^t + clamp(alpha_i * g_i^t, 0, 1) * (x_j^t * x_k^t - x_i^t), -1, 1)`
//! over anonymous signed ports `(ConstOne, Obs, Act, Unit(u64), Outcome)`.

use serde::{Deserialize, Serialize};

pub mod credit_cal;
pub mod meta_phase;
pub mod takeover;
pub mod unified;
mod unified_nom;
mod unified_rls;
mod unified_stats;

pub use credit_cal::{
    CreditCalConfig, CreditCalStats, CreditCalibrator, CreditEstimate, SplitHalfOutcome,
};
pub use meta_phase::{MetaPhaseConfig, MetaPhasePoolAgent, MetaPhaseStats, PeerLesion};
pub use takeover::{
    HandoffMode, PolicyRole, TakeoverConfig, TakeoverController, TakeoverStats, VerifyMode,
};
pub use unified::{
    ActionEffectMode, CompositeCreditSnap, CompositePolicy, CompositeWinner, DormantMetaSnap,
    DormantMode, ExtMembershipCommit, ExtTransitionSource, HeadPerturbationAudit, OrgCommitAudit,
    OrgCommitKind, ProbeOverrides, RolloutMode, RolloutStep, RolloutView, TemplateSeedSource,
    UnifiedDynAgent, UnifiedDynConfig, UnifiedDynStats, UnifiedUnitInfo,
};

/// Anonymous signal source feeding any of a unit's three ports `(j, k, l)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Src {
    ConstOne,
    Obs(usize),
    Act(usize),
    Unit(u64),
    /// Payoff of the last executed action, available only on the following tick.
    Outcome,
}

/// Signed port reference (allows negation on any port).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SignedSrc {
    pub src: Src,
    pub neg: bool,
}

impl SignedSrc {
    pub const ONE: Self = Self {
        src: Src::ConstOne,
        neg: false,
    };

    pub const fn new(src: Src, neg: bool) -> Self {
        Self { src, neg }
    }
}
