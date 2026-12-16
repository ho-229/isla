//! Paired shadow-fork evaluator (`LearningValueProbe`) measuring a candidate structure's
//! learning-facilitating value `V_learning(H, k)` on the identical future experience stream.
//!
//! Forks two matched local cognitive states — Branch A (`with_h`) and Branch B (`without_h`) —
//! advances both on the exact same future observations/actions/rewards, and compares their
//! prequential loss curves across horizons `[32, 128, 256, 512]`. Incomplete horizons stay
//! `None` (`Unknown`), never zero-filled.

use crate::relation::RelationAgent;
use crate::relation::evidence::{MIN_PROSP_N, PrequentialTest, REL_GAIN};
use serde::{Deserialize, Serialize};

/// Multi-horizon learning-curve evaluation windows (in labeled/reward steps).
pub const PROBE_HORIZONS: [u64; 4] = [32, 128, 256, 512];

/// Summary of `V_learning(H, k)` measured by `LearningValueProbe`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LearningValueSummary {
    pub n_steps: u64,
    /// Mean paired Brier loss advantage `mean(L_without - L_with)` at horizons `[32, 128, 256, 512]`.
    /// Horizons not yet reached remain `None` (`Unknown`).
    pub horizon_gain: [Option<f64>; 4],
    pub mean_gain: f64,
    pub rel_reduction: f64,
    pub t_stat: f64,
    pub significant: bool,
}

/// Strictly prequential paired shadow-fork probe for `V_learning(H, k)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LearningValueProbe {
    with_h: RelationAgent,
    without_h: RelationAgent,
    paired: PrequentialTest,
    horizon_gain: [Option<f64>; 4],
    accum_gain: f64,
    n_steps: u64,
}

impl LearningValueProbe {
    pub fn new(with_h: RelationAgent, without_h: RelationAgent) -> Self {
        Self {
            with_h,
            without_h,
            paired: PrequentialTest::default(),
            horizon_gain: [None; 4],
            accum_gain: 0.0,
            n_steps: 0,
        }
    }

    pub fn with_branch(&self) -> &RelationAgent {
        &self.with_h
    }

    pub fn without_branch(&self) -> &RelationAgent {
        &self.without_h
    }

    pub fn reset_episode(&mut self) {
        self.with_h.reset_episode();
        self.without_h.reset_episode();
    }

    /// Advance both forks on an unlabeled transition step (e.g., delay cue/toggle steps).
    pub fn observe_unlabeled(&mut self, cont: &[f64], disc: &[u8], prev_act: Option<u16>) {
        let _ = self.with_h.observe(cont, disc, prev_act, None, None, true);
        let _ = self
            .without_h
            .observe(cont, disc, prev_act, None, None, true);
    }

    /// Advance both forks on the exact same executed action & observed binary reward,
    /// recording prequential paired loss `(L_with, L_without)` BEFORE learning updates.
    pub fn observe_reward(
        &mut self,
        cont: &[f64],
        disc: &[u8],
        prev_act: Option<u16>,
        act: Option<u16>,
        reward: f64,
    ) {
        let y = reward.clamp(0.0, 1.0);
        let p_with = self
            .with_h
            .observe(cont, disc, prev_act, act, Some(&[y]), true);
        let p_without = self
            .without_h
            .observe(cont, disc, prev_act, act, Some(&[y]), true);
        let l_with = (y - p_with.values[0]).powi(2);
        let l_without = (y - p_without.values[0]).powi(2);
        self.paired.record(l_with, l_without);
        self.n_steps = self.n_steps.saturating_add(1);
        self.accum_gain += l_without - l_with;
        for (i, &h) in PROBE_HORIZONS.iter().enumerate() {
            if self.n_steps == h && self.horizon_gain[i].is_none() {
                self.horizon_gain[i] = Some(self.accum_gain / (h as f64));
            }
        }
    }

    pub fn summary(&self) -> LearningValueSummary {
        LearningValueSummary {
            n_steps: self.n_steps,
            horizon_gain: self.horizon_gain,
            mean_gain: self.paired.mean_d,
            rel_reduction: self.paired.rel_reduction(),
            t_stat: self.paired.t_stat(),
            significant: self.paired.wins(MIN_PROSP_N, REL_GAIN),
        }
    }
}
