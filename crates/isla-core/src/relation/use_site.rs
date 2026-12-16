//! Per-mode operational use-site (`ModeSlot`), per-(mode, concept) authorization
//! (`ConceptBinding`), continuous+concept binary `ModeShadow` evaluators (`BinShadowSlot`),
//! continuous-response-aware four-state interventional equivalence (`classify_pair_slots`),
//! and action-permutation symmetry discovery (`nominate_symmetries_for` / `update_symmetries_for`).

use super::affine::{MeanVecBaseline, RlsAffine, vec_mse};
use super::evidence::{
    ActionOutcomeStats, Dep, EquivState, HypId, MIN_PROSP_N, Perm, PrequentialTest, REL_GAIN,
    SurpriseMonitor, SymmetryHyp,
};
use serde::{Deserialize, Serialize};

pub(crate) const N_COV: f64 = 8.0;
pub(crate) const DIST_MARGIN: f64 = 0.15;
pub(crate) const CONT_DIST_MARGIN: f64 = 0.12;
pub(crate) const EQ_TOST_TOL: f64 = 0.20;
pub(crate) const CONT_EQ_TOST_TOL: f64 = 0.25;
pub(crate) const SYM_TOL: f64 = 0.15;
pub(crate) const RLS_RIDGE: f64 = 0.05;
const REVERIFY_FAIL_N: u32 = 48;
const REVERIFY_MAX_N: u32 = 120;

pub(crate) fn lookup_bit(concept_bits: &[(HypId, u8)], cid: HypId) -> u8 {
    concept_bits
        .iter()
        .find(|(id, _)| *id == cid)
        .map_or(0, |(_, b)| u8::from(*b != 0))
}

/// Per-(use-site, concept) outcome table, localized surprise monitor, and prospective re-verifier.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ConceptBinding {
    pub(crate) concept_id: HypId,
    outcomes: [Vec<ActionOutcomeStats>; 2],
    reverify_outcomes: [Vec<ActionOutcomeStats>; 2],
    reverify_vs_base: PrequentialTest,
    reverify_vs_active: PrequentialTest,
    reverify_brier_ema: f64,
    surprise: SurpriseMonitor,
    recent_brier: f64,
    perm: Perm,
    revoked: bool,
}

impl ConceptBinding {
    pub(crate) fn new(concept_id: HypId, num_actions: usize) -> Self {
        let na = num_actions.max(1);
        Self {
            concept_id,
            outcomes: [
                vec![ActionOutcomeStats::default(); na],
                vec![ActionOutcomeStats::default(); na],
            ],
            reverify_outcomes: [
                vec![ActionOutcomeStats::default(); na],
                vec![ActionOutcomeStats::default(); na],
            ],
            reverify_vs_base: PrequentialTest::default(),
            reverify_vs_active: PrequentialTest::default(),
            reverify_brier_ema: 0.25,
            surprise: SurpriseMonitor::new(),
            recent_brier: 0.25,
            perm: Perm::Think,
            revoked: false,
        }
    }

    pub(crate) fn outcome(&self, bit: u8, act: Option<u16>) -> &ActionOutcomeStats {
        let b = usize::from(bit != 0);
        let a = act.map_or(0, usize::from).min(self.outcomes[b].len() - 1);
        &self.outcomes[b][a]
    }

    fn outcome_mut(&mut self, bit: u8, act: Option<u16>) -> &mut ActionOutcomeStats {
        let b = usize::from(bit != 0);
        let a = act.map_or(0, usize::from).min(self.outcomes[b].len() - 1);
        &mut self.outcomes[b][a]
    }

    fn predict(&self, bit: u8, act: Option<u16>) -> f64 {
        let st = self.outcome(bit, act);
        if st.n_eff < 1.0 {
            0.5
        } else {
            st.mean.clamp(0.0, 1.0)
        }
    }

    pub(crate) fn reset_reverify(&mut self) {
        for row in &mut self.reverify_outcomes {
            for st in row {
                *st = ActionOutcomeStats::default();
            }
        }
        self.reverify_vs_base = PrequentialTest::default();
        self.reverify_vs_active = PrequentialTest::default();
        self.reverify_brier_ema = 0.25;
    }

    fn step_reverify(
        &mut self,
        bit: u8,
        act: Option<u16>,
        y: f64,
        base_loss: f64,
        active_loss: f64,
        z_crit: f64,
    ) -> Option<f64> {
        let b = usize::from(bit != 0);
        let a = act
            .map_or(0, usize::from)
            .min(self.reverify_outcomes[b].len() - 1);
        let st = &self.reverify_outcomes[b][a];
        let pred = if st.n_eff < 1.0 {
            0.5
        } else {
            st.mean.clamp(0.0, 1.0)
        };
        let cl = (y - pred) * (y - pred);
        self.reverify_brier_ema = 0.88 * self.reverify_brier_ema + 0.12 * cl;
        self.reverify_vs_base.record(cl, base_loss);
        self.reverify_vs_active.record(cl, active_loss);
        self.reverify_outcomes[b][a].update(y);

        if self
            .reverify_vs_base
            .wins_z(MIN_PROSP_N, REL_GAIN, z_crit, 1e-4)
            && self
                .reverify_vs_active
                .wins_z(MIN_PROSP_N, REL_GAIN, z_crit, 1e-4)
        {
            return Some(self.reverify_vs_active.rel_reduction());
        }
        if self.reverify_vs_base.n >= REVERIFY_MAX_N
            || self.reverify_vs_base.clearly_loses(REVERIFY_FAIL_N)
            || self.reverify_vs_active.clearly_loses(REVERIFY_FAIL_N)
        {
            self.reset_reverify();
        }
        None
    }

    fn activate_from_reverify(&mut self, perm: Perm) {
        self.outcomes = self.reverify_outcomes.clone();
        self.recent_brier = self.reverify_brier_ema;
        self.perm = perm;
        self.revoked = false;
        self.surprise = SurpriseMonitor::new();
        self.reset_reverify();
    }

    fn observe_active_step(&mut self, bit: u8, act: Option<u16>, y: f64) -> bool {
        if self.perm == Perm::Think {
            return false;
        }
        let pred_c = self.predict(bit, act);
        let err_sq = (y - pred_c) * (y - pred_c);
        self.recent_brier = 0.97 * self.recent_brier + 0.03 * err_sq;
        if self.surprise.observe_binary(err_sq) {
            self.perm = Perm::Think;
            self.revoked = true;
            self.surprise.reset_after_revoke();
            true
        } else {
            self.outcome_mut(bit, act).update(y);
            false
        }
    }

    fn demote_revoked(&mut self, reset_reverify: bool) {
        self.perm = Perm::Think;
        self.revoked = true;
        if reset_reverify {
            self.reset_reverify();
        }
    }

    fn install_from_shadow(
        &mut self,
        outcomes: [Vec<ActionOutcomeStats>; 2],
        recent_brier: f64,
        perm: Perm,
    ) {
        self.outcomes = outcomes;
        self.recent_brier = recent_brier;
        self.perm = perm;
        self.revoked = false;
    }

    fn reset_as_active(&mut self, num_actions: usize, perm: Perm) {
        let na = num_actions.max(1);
        self.outcomes = [
            vec![ActionOutcomeStats::default(); na],
            vec![ActionOutcomeStats::default(); na],
        ];
        self.perm = perm;
        self.revoked = false;
        self.recent_brier = 0.06;
        self.surprise = SurpriseMonitor::new();
        self.reset_reverify();
    }
}

/// Winning predictor type discovered inside a binary `ModeShadow` state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ShadowBest {
    Base,
    Concept(HypId, f64),
    ContAffine(f64),
}

/// Operational mode slot encapsulating continuous affine relations, continuous binary readouts,
/// per-(action, dim) continuous response statistics, and per-concept bindings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ModeSlot {
    id: HypId,
    version: u32,
    deps: Vec<Dep>,
    perm: Perm,
    mean_base: MeanVecBaseline,
    affine: RlsAffine,
    act_affines: Vec<RlsAffine>,
    act_means: Vec<MeanVecBaseline>,
    affine_vs_mean: PrequentialTest,
    base_outcomes: Vec<ActionOutcomeStats>,
    bindings: Vec<ConceptBinding>,
    active_concept: Option<HypId>,
    bin_cont_perm: Perm,
    bin_cont_vs_base: PrequentialTest,
    bin_cont_brier: f64,
    bin_cont_surprise: SurpriseMonitor,
    /// Per-(action, cont_dim) standardized response statistics `E[(y - 0.5) * z_std[j] | q, a]`.
    cont_resp: Vec<Vec<ActionOutcomeStats>>,
    surprise: SurpriseMonitor,
}

impl ModeSlot {
    pub(crate) fn new(
        id: HypId,
        in_dim: usize,
        out_dim: usize,
        num_actions: usize,
        concept_ids: &[HypId],
        deps: Vec<Dep>,
    ) -> Self {
        let act_n = num_actions.max(1);
        let bindings = concept_ids
            .iter()
            .map(|&cid| ConceptBinding::new(cid, num_actions))
            .collect();
        Self {
            id,
            version: 1,
            deps,
            perm: Perm::Think,
            mean_base: MeanVecBaseline::new(out_dim),
            affine: RlsAffine::new(in_dim, out_dim, RLS_RIDGE),
            act_affines: (0..num_actions)
                .map(|_| RlsAffine::new(in_dim, out_dim, RLS_RIDGE))
                .collect(),
            act_means: (0..num_actions)
                .map(|_| MeanVecBaseline::new(out_dim))
                .collect(),
            affine_vs_mean: PrequentialTest::default(),
            base_outcomes: vec![ActionOutcomeStats::default(); act_n],
            bindings,
            active_concept: None,
            bin_cont_perm: Perm::Think,
            bin_cont_vs_base: PrequentialTest::default(),
            bin_cont_brier: 0.25,
            bin_cont_surprise: SurpriseMonitor::new(),
            cont_resp: vec![vec![ActionOutcomeStats::default(); in_dim]; act_n],
            surprise: SurpriseMonitor::new(),
        }
    }

    pub(crate) fn dep(&self) -> Dep {
        Dep {
            id: self.id,
            version: self.version,
        }
    }

    pub(crate) fn perm(&self) -> Perm {
        self.perm
    }

    pub(crate) fn promote_continuous(&mut self, deps: Vec<Dep>) {
        self.deps = deps;
        self.perm = Perm::Predict;
    }

    pub(crate) fn affine_updates(&self) -> u64 {
        self.affine.n
    }

    pub(crate) fn active_concept(&self) -> Option<HypId> {
        self.active_concept
    }

    pub(crate) fn has_bin_cont_authority(&self) -> bool {
        self.bin_cont_perm != Perm::Think
    }

    pub(crate) fn has_validated_bin_predictor(&self) -> bool {
        self.active_concept.is_some()
            || self.bin_cont_perm != Perm::Think
            || self
                .base_outcomes
                .iter()
                .any(|st| st.n_eff >= N_COV && (st.mean - 0.5).abs() >= 0.12)
    }

    pub(crate) fn binding_perm(&self, cid: HypId) -> Option<Perm> {
        self.binding(cid).map(|b| b.perm)
    }

    pub(crate) fn install_affine_after_latch(
        &mut self,
        in_dim: usize,
        out_dim: usize,
        num_actions: usize,
        deps: Vec<Dep>,
        af: Option<&RlsAffine>,
    ) {
        self.reset_continuous(in_dim, out_dim, num_actions);
        self.deps = deps;
        if let Some(src) = af {
            self.affine = src.clone();
        }
        self.perm = Perm::Predict;
    }

    /// Expand binary-mode continuous linear readouts when a new continuous latch promotes.
    pub(crate) fn install_bin_affine_after_latch(
        &mut self,
        new_in: usize,
        num_actions: usize,
        deps: Vec<Dep>,
        cands: &[RlsAffine],
        q_idx: usize,
        act_slots: usize,
    ) {
        self.deps = deps;
        self.affine = RlsAffine::new(new_in, 1, RLS_RIDGE);
        self.act_affines = (0..num_actions)
            .map(|a| {
                cands
                    .get(q_idx * act_slots + a.min(act_slots - 1))
                    .cloned()
                    .unwrap_or_else(|| RlsAffine::new(new_in, 1, RLS_RIDGE))
            })
            .collect();
        if num_actions == 0
            && let Some(src) = cands.get(q_idx * act_slots)
        {
            self.affine = src.clone();
        }
        for row in &mut self.cont_resp {
            if row.len() < new_in {
                row.resize(new_in, ActionOutcomeStats::default());
            }
        }
        self.bin_cont_perm = Perm::Predict;
        self.bin_cont_brier = 0.12;
        self.bin_cont_vs_base = PrequentialTest::default();
        self.bin_cont_surprise = SurpriseMonitor::new();
    }

    fn reset_continuous(&mut self, in_dim: usize, out_dim: usize, num_actions: usize) {
        self.version = self.version.saturating_add(1);
        self.perm = Perm::Think;
        self.mean_base = MeanVecBaseline::new(out_dim);
        self.affine = RlsAffine::new(in_dim, out_dim, RLS_RIDGE);
        self.act_affines = (0..num_actions)
            .map(|_| RlsAffine::new(in_dim, out_dim, RLS_RIDGE))
            .collect();
        self.act_means = (0..num_actions)
            .map(|_| MeanVecBaseline::new(out_dim))
            .collect();
        self.affine_vs_mean = PrequentialTest::default();
    }

    /// Strict `Think` gate: `Perm::Think` never exposes unvalidated affine weights externally.
    pub(crate) fn predict_cont(&self, z: &[f64], act: Option<u16>, allow_affine: bool) -> Vec<f64> {
        let can_use = allow_affine && self.perm != Perm::Think;
        if let Some(a) = act
            && let Some(af) = self.act_affines.get(a as usize)
        {
            return if can_use {
                af.predict(z)
            } else {
                self.act_means[a as usize].predict()
            };
        }
        if can_use {
            self.affine.predict(z)
        } else {
            self.mean_base.predict()
        }
    }

    pub(crate) fn predict_shadow_cont(&self, z: &[f64], act: Option<u16>) -> Vec<f64> {
        if let Some(a) = act
            && let Some(af) = self.act_affines.get(a as usize)
        {
            af.predict(z)
        } else {
            self.affine.predict(z)
        }
    }

    pub(crate) fn update_shadow_mean(&mut self, act: Option<u16>, tgt: &[f64]) {
        if let Some(a) = act {
            self.act_means[a as usize].update(tgt);
        } else {
            self.mean_base.update(tgt);
        }
    }

    pub(crate) fn update_shadow_cont(&mut self, z: &[f64], act: Option<u16>, tgt: &[f64]) {
        if let Some(a) = act {
            self.act_means[a as usize].update(tgt);
            self.act_affines[a as usize].update(z, tgt);
        } else {
            self.mean_base.update(tgt);
            self.affine.update(z, tgt);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_continuous_live(
        &mut self,
        z: &[f64],
        act: Option<u16>,
        tgt: &[f64],
        scale_var: f64,
        min_base: f64,
        in_dim: usize,
        out_dim: usize,
        num_actions: usize,
    ) -> (bool, bool) {
        let revoked = if self.perm != Perm::Think {
            let pre = self.predict_cont(z, act, true);
            self.surprise.observe(vec_mse(&pre, tgt), scale_var)
        } else {
            false
        };
        if revoked {
            self.reset_continuous(in_dim, out_dim, num_actions);
            self.surprise.reset_after_revoke();
        }
        let mut promoted = false;
        if let Some(a) = act
            && let Some(af) = self.act_affines.get_mut(a as usize)
        {
            let mp = self.act_means[a as usize].predict();
            let ap = af.predict(z);
            self.affine_vs_mean
                .record(vec_mse(&ap, tgt), vec_mse(&mp, tgt));
            self.act_means[a as usize].update(tgt);
            af.update(z, tgt);
        } else {
            let mp = self.mean_base.predict();
            let ap = self.affine.predict(z);
            self.affine_vs_mean
                .record(vec_mse(&ap, tgt), vec_mse(&mp, tgt));
            self.mean_base.update(tgt);
            self.affine.update(z, tgt);
        }
        if self.perm == Perm::Think
            && self
                .affine_vs_mean
                .wins_scaled(MIN_PROSP_N, REL_GAIN, min_base)
        {
            self.perm = Perm::Predict;
            promoted = true;
        }
        (revoked, promoted)
    }

    fn base_outcome(&self, act: Option<u16>) -> &ActionOutcomeStats {
        let a = act.map_or(0, usize::from).min(self.base_outcomes.len() - 1);
        &self.base_outcomes[a]
    }

    pub(crate) fn update_base_bin(&mut self, act: Option<u16>, y: f64) {
        let a = act.map_or(0, usize::from).min(self.base_outcomes.len() - 1);
        self.base_outcomes[a].update(y);
    }

    pub(crate) fn predict_base_bin(&self, act: Option<u16>) -> f64 {
        let st = self.base_outcome(act);
        if st.n_eff < 1.0 {
            0.5
        } else {
            st.mean.clamp(0.0, 1.0)
        }
    }

    fn predict_bin_cont_raw(&self, z: &[f64], act: Option<u16>) -> Option<f64> {
        if z.is_empty() {
            return None;
        }
        let af = if let Some(a) = act {
            self.act_affines.get(a as usize)?
        } else {
            &self.affine
        };
        if af.in_dim != z.len() || af.n < (af.in_dim as u64 + 2) {
            return None;
        }
        Some(af.predict(z)[0].clamp(0.0, 1.0))
    }

    fn binding(&self, cid: HypId) -> Option<&ConceptBinding> {
        self.bindings.iter().find(|b| b.concept_id == cid)
    }

    fn binding_mut(&mut self, cid: HypId) -> Option<&mut ConceptBinding> {
        self.bindings.iter_mut().find(|b| b.concept_id == cid)
    }

    pub(crate) fn ensure_binding(&mut self, cid: HypId, num_actions: usize) {
        if !self.bindings.iter().any(|b| b.concept_id == cid) {
            self.bindings.push(ConceptBinding::new(cid, num_actions));
        }
    }

    pub(crate) fn remove_binding(&mut self, cid: HypId) {
        self.bindings.retain(|b| b.concept_id != cid);
        if self.active_concept == Some(cid) {
            self.active_concept = None;
        }
    }

    fn reset_all_reverify(&mut self) {
        for b in &mut self.bindings {
            b.reset_reverify();
        }
    }

    pub(crate) fn active_brier(&self) -> f64 {
        if let Some(cid) = self.active_concept
            && let Some(b) = self.binding(cid)
            && b.perm != Perm::Think
        {
            return b.recent_brier;
        }
        0.25
    }

    pub(crate) fn active_outcome(
        &self,
        concept_bits: &[(HypId, u8)],
        act: Option<u16>,
    ) -> &ActionOutcomeStats {
        if let Some(cid) = self.active_concept
            && let Some(b) = self.binding(cid)
            && b.perm != Perm::Think
        {
            let bit = lookup_bit(concept_bits, cid);
            return b.outcome(bit, act);
        }
        self.base_outcome(act)
    }

    /// Unified binary predictor: Priority 1 active 1-bit `ConceptBinding`; Priority 2 validated
    /// continuous linear readout (`bin_cont_perm != Think`); Priority 3 scalar `base_outcomes`.
    pub(crate) fn predict_bin_with_z(
        &self,
        z: &[f64],
        concept_bits: &[(HypId, u8)],
        act: Option<u16>,
    ) -> f64 {
        if let Some(cid) = self.active_concept
            && let Some(b) = self.binding(cid)
            && b.perm != Perm::Think
        {
            let bit = lookup_bit(concept_bits, cid);
            return b.predict(bit, act);
        }
        if self.bin_cont_perm != Perm::Think
            && let Some(p) = self.predict_bin_cont_raw(z, act)
        {
            return p;
        }
        self.predict_base_bin(act)
    }

    pub(crate) fn predict_bin_raw(&self, concept_bits: &[(HypId, u8)], act: Option<u16>) -> f64 {
        let st = self.active_outcome(concept_bits, act);
        if st.n_eff < 1.0 {
            0.5
        } else {
            st.mean.clamp(0.0, 1.0)
        }
    }

    /// Update continuous response statistics `E[(y - 0.5) * z_std[j] | q, a]` and (when no
    /// concept is bound) prequentially maintain the live binary continuous linear readout.
    pub(crate) fn observe_bin_continuous(
        &mut self,
        z: &[f64],
        z_std: &[f64],
        act: Option<u16>,
        y: f64,
        base_loss: f64,
        num_actions: usize,
    ) {
        if z.is_empty() {
            return;
        }
        let a_idx = act.map_or(0, usize::from).min(self.cont_resp.len() - 1);
        let d = z_std.len();
        if self.cont_resp[a_idx].len() < d {
            self.cont_resp[a_idx].resize(d, ActionOutcomeStats::default());
        }
        let yc = y - 0.5;
        for (j, &zj) in z_std.iter().enumerate() {
            let prod = (yc * zj).clamp(-2.0, 2.0);
            self.cont_resp[a_idx][j].update(prod);
        }

        // Maintain continuous linear binary readout whenever no 1-bit concept is bound.
        if self.active_concept.is_some() {
            return;
        }
        let z_dim = z.len();
        if let Some(a) = act {
            let ai = a as usize;
            if ai < self.act_affines.len() && self.act_affines[ai].in_dim != z_dim {
                self.act_affines[ai] = RlsAffine::new(z_dim, 1, RLS_RIDGE);
                self.bin_cont_perm = Perm::Think;
                self.bin_cont_vs_base = PrequentialTest::default();
            }
        } else if self.affine.in_dim != z_dim {
            self.affine = RlsAffine::new(z_dim, 1, RLS_RIDGE);
            self.bin_cont_perm = Perm::Think;
            self.bin_cont_vs_base = PrequentialTest::default();
        }

        let pred_opt = self.predict_bin_cont_raw(z, act);
        if let Some(p_lin) = pred_opt {
            let l_lin = (y - p_lin) * (y - p_lin);
            self.bin_cont_brier = 0.96 * self.bin_cont_brier + 0.04 * l_lin;
            self.bin_cont_vs_base.record(l_lin, base_loss);
            if self.bin_cont_perm != Perm::Think && self.bin_cont_surprise.observe_binary(l_lin) {
                self.bin_cont_perm = Perm::Think;
                self.bin_cont_brier = 0.25;
                self.bin_cont_vs_base = PrequentialTest::default();
                self.bin_cont_surprise.reset_after_revoke();
                self.act_affines = (0..num_actions)
                    .map(|_| RlsAffine::new(z_dim, 1, RLS_RIDGE))
                    .collect();
                self.affine = RlsAffine::new(z_dim, 1, RLS_RIDGE);
                self.reset_slow_tracks();
            } else if self.bin_cont_perm == Perm::Think
                && self.bin_cont_vs_base.wins(MIN_PROSP_N, REL_GAIN)
            {
                self.bin_cont_perm = Perm::Predict;
            }
        }
        if let Some(a) = act
            && let Some(af) = self.act_affines.get_mut(a as usize)
        {
            af.update(z, &[y]);
        } else {
            self.affine.update(z, &[y]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_dormant_reverify(
        &mut self,
        cbits: &[(HypId, u8)],
        act: Option<u16>,
        y: f64,
        base_loss: f64,
        active_loss: f64,
        z_crit: f64,
        promote_perm: Perm,
    ) -> (Option<HypId>, u64) {
        let active_cid = self.active_concept;
        let mut winner: Option<(HypId, f64)> = None;
        let mut evals = 0u64;
        for b in &mut self.bindings {
            if Some(b.concept_id) == active_cid {
                continue;
            }
            evals += 1;
            let bit = lookup_bit(cbits, b.concept_id);
            if let Some(g) = b.step_reverify(bit, act, y, base_loss, active_loss, z_crit)
                && winner.is_none_or(|(_, bg)| g > bg)
            {
                winner = Some((b.concept_id, g));
            }
        }
        if let Some((win_cid, _)) = winner {
            if let Some(old_cid) = active_cid
                && old_cid != win_cid
                && let Some(ob) = self.binding_mut(old_cid)
            {
                ob.demote_revoked(false);
            }
            if let Some(wb) = self.binding_mut(win_cid) {
                wb.activate_from_reverify(promote_perm);
            }
            self.active_concept = Some(win_cid);
            for b in &mut self.bindings {
                if b.concept_id != win_cid {
                    b.reset_reverify();
                }
            }
            return (Some(win_cid), evals);
        }
        (None, evals)
    }

    pub(crate) fn bind_concept(&mut self, cid: HypId, num_actions: usize, perm: Perm) {
        let old_cid = self.active_concept;
        if let Some(old) = old_cid
            && old != cid
            && let Some(ob) = self.binding_mut(old)
        {
            ob.demote_revoked(true);
        }
        self.ensure_binding(cid, num_actions);
        if let Some(nb) = self.binding_mut(cid) {
            nb.reset_as_active(num_actions, perm);
        }
        self.active_concept = Some(cid);
        self.reset_all_reverify();
    }

    fn reset_slow_tracks(&mut self) {
        for st in &mut self.base_outcomes {
            st.reset_slow_track();
        }
        for row in &mut self.cont_resp {
            for st in row {
                st.reset_slow_track();
            }
        }
    }

    pub(crate) fn observe_active_concept(
        &mut self,
        cbits: &[(HypId, u8)],
        act: Option<u16>,
        y: f64,
    ) -> bool {
        let Some(cid) = self.active_concept else {
            return false;
        };
        let bit = lookup_bit(cbits, cid);
        let did_revoke = self
            .binding_mut(cid)
            .is_some_and(|b| b.observe_active_step(bit, act, y));
        if did_revoke {
            self.active_concept = None;
            self.reset_all_reverify();
            self.reset_slow_tracks();
        }
        did_revoke
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_bin_shadow(
        id: HypId,
        in_dim: usize,
        out_dim: usize,
        num_actions: usize,
        concept_ids: &[HypId],
        deps: Vec<Dep>,
        bs: &BinShadowSlot,
        perm: Perm,
    ) -> Self {
        let mut s = Self::new(id, in_dim, out_dim, num_actions, concept_ids, deps);
        s.base_outcomes = bs.base.clone();
        s.cont_resp = bs.cont_resp.clone();
        match bs.best_predictor() {
            ShadowBest::Concept(best_cid, avg_loss) => {
                if let Some((_, tbl, _)) = bs.concepts.iter().find(|(c, _, _)| *c == best_cid)
                    && let Some(b) = s.binding_mut(best_cid)
                {
                    b.install_from_shadow(tbl.clone(), avg_loss, perm);
                    s.active_concept = Some(best_cid);
                }
            }
            ShadowBest::ContAffine(avg_loss) => {
                if num_actions > 0 {
                    s.act_affines = bs.cont_affines.clone();
                } else if let Some(first) = bs.cont_affines.first() {
                    s.affine = first.clone();
                }
                s.bin_cont_perm = Perm::Predict;
                s.bin_cont_brier = avg_loss;
            }
            ShadowBest::Base => {}
        }
        s
    }
}

/// Multi-concept + continuous-linear evaluator inside a binary `ModeShadow`.
///
/// Evaluates `base`, all `ConceptLibrary` concepts (`Perm::Think` access), AND per-action
/// continuous linear readouts over `z` strictly prequentially so candidate mode splits that
/// expose opposite continuous slopes (e.g. `M4c-cold`, `C2-cold`, `S80-D`) prove their value.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct BinShadowSlot {
    pub(crate) base: Vec<ActionOutcomeStats>,
    pub(crate) concepts: Vec<(HypId, [Vec<ActionOutcomeStats>; 2], PrequentialTest)>,
    pub(crate) cont_affines: Vec<RlsAffine>,
    pub(crate) cont_test: PrequentialTest,
    pub(crate) cont_resp: Vec<Vec<ActionOutcomeStats>>,
    in_dim: usize,
}

impl BinShadowSlot {
    pub(crate) fn new(num_actions: usize, in_dim: usize, concept_ids: &[HypId]) -> Self {
        let na = num_actions.max(1);
        let concepts = concept_ids
            .iter()
            .map(|&cid| {
                (
                    cid,
                    [
                        vec![ActionOutcomeStats::default(); na],
                        vec![ActionOutcomeStats::default(); na],
                    ],
                    PrequentialTest::default(),
                )
            })
            .collect();
        let cont_affines = if in_dim > 0 {
            (0..na)
                .map(|_| RlsAffine::new(in_dim, 1, RLS_RIDGE))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            base: vec![ActionOutcomeStats::default(); na],
            concepts,
            cont_affines,
            cont_test: PrequentialTest::default(),
            cont_resp: vec![vec![ActionOutcomeStats::default(); in_dim]; na],
            in_dim,
        }
    }

    fn base_pred(&self, act: Option<u16>) -> f64 {
        let a = act.map_or(0, usize::from).min(self.base.len() - 1);
        let st = &self.base[a];
        if st.n_eff < 1.0 {
            0.5
        } else {
            st.mean.clamp(0.0, 1.0)
        }
    }

    fn cont_pred(&self, z: &[f64], act: Option<u16>) -> Option<f64> {
        if self.in_dim == 0 || z.len() != self.in_dim || self.cont_affines.is_empty() {
            return None;
        }
        let a = act.map_or(0, usize::from).min(self.cont_affines.len() - 1);
        let af = &self.cont_affines[a];
        if af.n < (self.in_dim as u64 + 2) {
            return None;
        }
        Some(af.predict(z)[0].clamp(0.0, 1.0))
    }

    pub(crate) fn predict(&self, z: &[f64], concept_bits: &[(HypId, u8)], act: Option<u16>) -> f64 {
        let mut best_p = self.base_pred(act);
        let mut best_avg = f64::INFINITY;
        for (cid, tbl, test) in &self.concepts {
            if test.n < 4 || test.sum_cand >= test.sum_base * 0.95 {
                continue;
            }
            let avg = test.sum_cand / f64::from(test.n);
            if avg < best_avg
                && let Some(&(_, bit)) = concept_bits.iter().find(|(id, _)| id == cid)
            {
                let b = usize::from(bit != 0);
                let a = act.map_or(0, usize::from).min(tbl[b].len() - 1);
                let st = &tbl[b][a];
                if st.n_eff >= 1.0 {
                    best_avg = avg;
                    best_p = st.mean.clamp(0.0, 1.0);
                }
            }
        }
        if self.cont_test.n >= 6
            && self.cont_test.sum_cand < self.cont_test.sum_base * 0.95
            && let Some(cp) = self.cont_pred(z, act)
        {
            let avg = self.cont_test.sum_cand / f64::from(self.cont_test.n);
            if avg < best_avg {
                best_p = cp;
            }
        }
        best_p
    }

    pub(crate) fn update(
        &mut self,
        z: &[f64],
        z_std: &[f64],
        concept_bits: &[(HypId, u8)],
        act: Option<u16>,
        y: f64,
    ) {
        let a = act.map_or(0, usize::from).min(self.base.len() - 1);
        let bp = self.base_pred(act);
        let bl = (y - bp) * (y - bp);
        self.base[a].update(y);

        for (cid, tbl, test) in &mut self.concepts {
            if let Some(&(_, bit)) = concept_bits.iter().find(|(id, _)| id == cid) {
                let b = usize::from(bit != 0);
                let st = &tbl[b][a];
                if st.n_eff >= 1.0 {
                    let cp = st.mean.clamp(0.0, 1.0);
                    let cl = (y - cp) * (y - cp);
                    test.record(cl, bl);
                }
                tbl[b][a].update(y);
            }
        }

        if self.in_dim > 0 && z.len() == self.in_dim && a < self.cont_affines.len() {
            if let Some(cp) = self.cont_pred(z, act) {
                let cl = (y - cp) * (y - cp);
                self.cont_test.record(cl, bl);
            }
            self.cont_affines[a].update(z, &[y]);
            let yc = y - 0.5;
            for (j, &zj) in z_std.iter().take(self.in_dim).enumerate() {
                self.cont_resp[a][j].update((yc * zj).clamp(-2.0, 2.0));
            }
        }
    }

    pub(crate) fn best_predictor(&self) -> ShadowBest {
        let mut best_concept: Option<(HypId, f64)> = None;
        for (cid, _, test) in &self.concepts {
            if test.n < 8 || test.sum_cand >= test.sum_base * 0.85 {
                continue;
            }
            let avg = test.sum_cand / f64::from(test.n);
            if best_concept.is_none_or(|(_, ba)| avg < ba) {
                best_concept = Some((*cid, avg));
            }
        }
        let best_cont =
            if self.cont_test.n >= 8 && self.cont_test.sum_cand < self.cont_test.sum_base * 0.85 {
                Some(self.cont_test.sum_cand / f64::from(self.cont_test.n))
            } else {
                None
            };
        match (best_concept, best_cont) {
            (Some((cid, ca)), Some(la)) => {
                // Prefer symbolic 1-bit concept unless continuous linear readout beats it clearly.
                if ca <= la + 0.02 {
                    ShadowBest::Concept(cid, ca)
                } else {
                    ShadowBest::ContAffine(la)
                }
            }
            (Some((cid, ca)), None) => ShadowBest::Concept(cid, ca),
            (None, Some(la)) => ShadowBest::ContAffine(la),
            (None, None) => ShadowBest::Base,
        }
    }
}

/// Concept- and continuous-response-aware four-state interventional equivalence classifier.
pub(crate) fn classify_pair_slots(
    slots: &[ModeSlot],
    q_i: usize,
    q_j: usize,
    num_actions: usize,
    cont_dim: usize,
) -> EquivState {
    if q_i == q_j {
        return EquivState::VerifiedEquivalent;
    }
    let si_slot = &slots[q_i];
    let sj_slot = &slots[q_j];
    let ci_active = si_slot
        .active_concept
        .filter(|&id| si_slot.binding(id).is_some_and(|b| b.perm != Perm::Think));
    let cj_active = sj_slot
        .active_concept
        .filter(|&id| sj_slot.binding(id).is_some_and(|b| b.perm != Perm::Think));
    if ci_active != cj_active {
        return EquivState::Distinguishable {
            action: 0,
            gap: 1.0,
        };
    }

    let na = num_actions.max(1);
    let n_bits = if ci_active.is_some() { 2 } else { 1 };
    let mut uncovered: Option<(u8, u16)> = None;
    let mut all_tost_ok = true;

    for bit in 0..n_bits {
        for a in 0..na {
            let (si, sj) = if let Some(cid) = ci_active {
                let bi = si_slot.binding(cid).unwrap();
                let bj = sj_slot.binding(cid).unwrap();
                (&bi.outcomes[bit][a], &bj.outcomes[bit][a])
            } else {
                (&si_slot.base_outcomes[a], &sj_slot.base_outcomes[a])
            };
            let ci = si.n_eff >= N_COV;
            let cj = sj.n_eff >= N_COV;

            if si.n_total >= 4 && sj.n_total >= 4 {
                let early_diff = (si.mean - sj.mean).abs();
                if early_diff >= 0.60 && (!ci || !cj) {
                    return EquivState::Distinguishable {
                        action: a as u16,
                        gap: early_diff,
                    };
                }
            }

            if !ci || !cj {
                if uncovered.is_none() {
                    let target_q = if si.n_eff <= sj.n_eff {
                        q_i as u8
                    } else {
                        q_j as u8
                    };
                    uncovered = Some((target_q, a as u16));
                }
                continue;
            }

            let diff_f = (si.mean - sj.mean).abs();
            let se_f = (si.se().powi(2) + sj.se().powi(2)).sqrt();
            if diff_f - 3.0 * se_f >= DIST_MARGIN {
                return EquivState::Distinguishable {
                    action: a as u16,
                    gap: diff_f,
                };
            }
            if si.n_long >= 16 && sj.n_long >= 16 {
                let diff_l = (si.mean_long - sj.mean_long).abs();
                let se_l = (si.se_long().powi(2) + sj.se_long().powi(2)).sqrt();
                if diff_l - 3.0 * se_l >= DIST_MARGIN {
                    return EquivState::Distinguishable {
                        action: a as u16,
                        gap: diff_l,
                    };
                }
                let tost_ub = diff_l + 3.0 * se_l;
                if tost_ub > EQ_TOST_TOL || diff_f > 0.25 {
                    all_tost_ok = false;
                }
            } else {
                all_tost_ok = false;
            }
        }
    }

    // Continuous-response equivalence check: prevents merging two modes with identical
    // marginal reward (e.g. 0.50 vs 0.50) but opposite continuous slopes (+x vs -x).
    if cont_dim > 0 && ci_active.is_none() {
        for a in 0..na {
            let ri = &si_slot.cont_resp[a];
            let rj = &sj_slot.cont_resp[a];
            let d = cont_dim.min(ri.len()).min(rj.len());
            for j in 0..d {
                let si = &ri[j];
                let sj = &rj[j];
                let ci = si.n_eff >= N_COV;
                let cj = sj.n_eff >= N_COV;
                if si.n_total >= 8 && sj.n_total >= 8 {
                    let early_diff = (si.mean - sj.mean).abs();
                    if early_diff >= 0.45 && (!ci || !cj) {
                        return EquivState::Distinguishable {
                            action: a as u16,
                            gap: early_diff,
                        };
                    }
                }
                if !ci || !cj {
                    if uncovered.is_none() {
                        let target_q = if si.n_eff <= sj.n_eff {
                            q_i as u8
                        } else {
                            q_j as u8
                        };
                        uncovered = Some((target_q, a as u16));
                    }
                    continue;
                }
                let diff_f = (si.mean - sj.mean).abs();
                let se_f = (si.se().powi(2) + sj.se().powi(2)).sqrt();
                if diff_f - 3.0 * se_f >= CONT_DIST_MARGIN {
                    return EquivState::Distinguishable {
                        action: a as u16,
                        gap: diff_f,
                    };
                }
                if si.n_long >= 16 && sj.n_long >= 16 {
                    let diff_l = (si.mean_long - sj.mean_long).abs();
                    let se_l = (si.se_long().powi(2) + sj.se_long().powi(2)).sqrt();
                    if diff_l - 3.0 * se_l >= CONT_DIST_MARGIN {
                        return EquivState::Distinguishable {
                            action: a as u16,
                            gap: diff_l,
                        };
                    }
                    let tost_ub = diff_l + 3.0 * se_l;
                    if tost_ub > CONT_EQ_TOST_TOL || diff_f > 0.25 {
                        all_tost_ok = false;
                    }
                } else {
                    all_tost_ok = false;
                }
            }
        }
    }

    if let Some((probe_state, probe_action)) = uncovered {
        return EquivState::Unknown {
            probe_state,
            probe_action,
        };
    }
    if all_tost_ok {
        EquivState::VerifiedEquivalent
    } else {
        EquivState::SharedTentative
    }
}

fn permutations_non_id(n: usize) -> Vec<Vec<u16>> {
    if !(2..=4).contains(&n) {
        return Vec::new();
    }
    let mut cur: Vec<u16> = (0..n as u16).collect();
    let id = cur.clone();
    let mut out = Vec::new();
    fn heap(k: usize, arr: &mut [u16], id: &[u16], out: &mut Vec<Vec<u16>>) {
        if k == 1 {
            if arr != id {
                out.push(arr.to_vec());
            }
            return;
        }
        heap(k - 1, arr, id, out);
        for i in 0..(k - 1) {
            if k.is_multiple_of(2) {
                arr.swap(i, k - 1);
            } else {
                arr.swap(0, k - 1);
            }
            heap(k - 1, arr, id, out);
        }
    }
    heap(n, &mut cur, &id, &mut out);
    out
}

pub(crate) fn nominate_symmetries_for(
    slots: &[ModeSlot],
    num_actions: usize,
    cont_dim: usize,
    symmetries: &mut Vec<SymmetryHyp>,
    next_id: &mut u32,
) {
    let ns = slots.len();
    if ns < 2 || !(2..=4).contains(&num_actions) {
        return;
    }
    let perms = permutations_non_id(num_actions);
    for i in 0..ns {
        for j in (i + 1)..ns {
            if !matches!(
                classify_pair_slots(slots, i, j, num_actions, cont_dim),
                EquivState::Distinguishable { .. }
            ) {
                continue;
            }
            let ci = slots[i].active_concept;
            let cj = slots[j].active_concept;
            if ci != cj {
                continue;
            }
            let n_bits = if ci.is_some() { 2 } else { 1 };
            let full_cov = (0..n_bits).all(|b| {
                (0..num_actions).all(|a| {
                    let (si, sj) = if let Some(cid) = ci {
                        let Some(bi) = slots[i].binding(cid) else {
                            return false;
                        };
                        let Some(bj) = slots[j].binding(cid) else {
                            return false;
                        };
                        (&bi.outcomes[b][a], &bj.outcomes[b][a])
                    } else {
                        (&slots[i].base_outcomes[a], &slots[j].base_outcomes[a])
                    };
                    si.n_eff >= N_COV && sj.n_eff >= N_COV
                })
            });
            if !full_cov {
                continue;
            }
            for p in &perms {
                let exists = symmetries
                    .iter()
                    .any(|s| s.state_a == i as u8 && s.state_b == j as u8 && s.perm == *p);
                if exists {
                    continue;
                }
                let aligned = (0..n_bits).all(|b| {
                    (0..num_actions).all(|a| {
                        let (vi, vj) = if let Some(cid) = ci {
                            let bi = slots[i].binding(cid).unwrap();
                            let bj = slots[j].binding(cid).unwrap();
                            (bi.outcomes[b][p[a] as usize].mean, bj.outcomes[b][a].mean)
                        } else {
                            (
                                slots[i].base_outcomes[p[a] as usize].mean,
                                slots[j].base_outcomes[a].mean,
                            )
                        };
                        (vi - vj).abs() < SYM_TOL
                    })
                });
                if aligned {
                    *next_id += 1;
                    symmetries.push(SymmetryHyp {
                        id: HypId(*next_id),
                        state_a: i as u8,
                        state_b: j as u8,
                        perm: p.clone(),
                        base_n: 0,
                        base_sum: 0.0,
                        vs_marginal: PrequentialTest::default(),
                        vs_identity: PrequentialTest::default(),
                        perm_tier: Perm::Think,
                    });
                }
            }
        }
    }
}

pub(crate) fn update_symmetries_for(
    slots: &[ModeSlot],
    symmetries: &mut Vec<SymmetryHyp>,
    q: u8,
    cbits: &[(HypId, u8)],
    act: u16,
    y: f64,
    shadow_max_age: u32,
) {
    let a = act as usize;
    for sym in symmetries.iter_mut() {
        if sym.state_b != q {
            continue;
        }
        let sa = sym.state_a as usize;
        if sa >= slots.len() || a >= sym.perm.len() {
            continue;
        }
        let mapped = sym.perm[a];
        let p_sym = slots[sa].predict_bin_raw(cbits, Some(mapped));
        let p_id = slots[sa].predict_bin_raw(cbits, Some(act));
        let p_marg = (sym.base_sum + 1.0) / (sym.base_n as f64 + 2.0);
        let l_sym = (y - p_sym) * (y - p_sym);
        let l_id = (y - p_id) * (y - p_id);
        let l_marg = (y - p_marg) * (y - p_marg);
        sym.vs_marginal.record(l_sym, l_marg);
        sym.vs_identity.record(l_sym, l_id);
        sym.base_n += 1;
        sym.base_sum += y;
        if sym.perm_tier == Perm::Think
            && sym.vs_marginal.wins(MIN_PROSP_N, REL_GAIN)
            && sym.vs_identity.wins(MIN_PROSP_N, REL_GAIN)
        {
            sym.perm_tier = Perm::Predict;
        }
    }
    symmetries.retain(|s| {
        s.perm_tier != Perm::Think
            || (s.vs_marginal.n < shadow_max_age && !s.vs_marginal.clearly_loses(80))
    });
}
