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
    lookup_bit_opt(concept_bits, cid).unwrap_or(0)
}

pub(crate) fn lookup_bit_opt(concept_bits: &[(HypId, u8)], cid: HypId) -> Option<u8> {
    concept_bits
        .iter()
        .find(|(id, _)| *id == cid)
        .map(|(_, b)| u8::from(*b != 0))
}

pub(crate) fn lookup_prob_opt(concept_probs: &[(HypId, f64)], cid: HypId) -> Option<f64> {
    concept_probs
        .iter()
        .find(|(id, _)| *id == cid)
        .map(|(_, p)| *p)
}

/// Per-(use-site, concept) outcome table, pure-classification polarity binding,
/// localized surprise monitor, and prospective re-verifier.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ConceptBinding {
    pub(crate) concept_id: HypId,
    outcomes: [Vec<ActionOutcomeStats>; 2],
    reverify_outcomes: [Vec<ActionOutcomeStats>; 2],
    reverify_vs_base: PrequentialTest,
    reverify_vs_active: PrequentialTest,
    reverify_brier_ema: f64,
    #[serde(default)]
    cls_inverted: bool,
    #[serde(default)]
    reverify_cls_pos_base: PrequentialTest,
    #[serde(default)]
    reverify_cls_pos_act: PrequentialTest,
    #[serde(default)]
    reverify_cls_pos_brier: f64,
    #[serde(default)]
    reverify_cls_pos_tp: u32,
    #[serde(default)]
    reverify_cls_neg_base: PrequentialTest,
    #[serde(default)]
    reverify_cls_neg_act: PrequentialTest,
    #[serde(default)]
    reverify_cls_neg_brier: f64,
    #[serde(default)]
    reverify_cls_neg_tp: u32,
    surprise: SurpriseMonitor,
    #[serde(default)]
    active_adv: ActionOutcomeStats,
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
            cls_inverted: false,
            reverify_cls_pos_base: PrequentialTest::default(),
            reverify_cls_pos_act: PrequentialTest::default(),
            reverify_cls_pos_brier: 0.25,
            reverify_cls_pos_tp: 0,
            reverify_cls_neg_base: PrequentialTest::default(),
            reverify_cls_neg_act: PrequentialTest::default(),
            reverify_cls_neg_brier: 0.25,
            reverify_cls_neg_tp: 0,
            surprise: SurpriseMonitor::new(),
            active_adv: ActionOutcomeStats::default(),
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
        self.reverify_cls_pos_base = PrequentialTest::default();
        self.reverify_cls_pos_act = PrequentialTest::default();
        self.reverify_cls_pos_brier = 0.25;
        self.reverify_cls_pos_tp = 0;
        self.reverify_cls_neg_base = PrequentialTest::default();
        self.reverify_cls_neg_act = PrequentialTest::default();
        self.reverify_cls_neg_brier = 0.25;
        self.reverify_cls_neg_tp = 0;
    }

    /// Dual-polarity prospective re-verification for smooth pure classification (`p` vs `1 - p`).
    fn step_reverify_cls(
        &mut self,
        raw_p: f64,
        y: f64,
        base_loss: f64,
        active_loss: f64,
        z_crit: f64,
    ) -> Option<(bool, f64)> {
        let lp = (y - raw_p) * (y - raw_p);
        let ln = (y - (1.0 - raw_p)) * (y - (1.0 - raw_p));
        self.reverify_cls_pos_brier = 0.88 * self.reverify_cls_pos_brier + 0.12 * lp;
        self.reverify_cls_neg_brier = 0.88 * self.reverify_cls_neg_brier + 0.12 * ln;
        self.reverify_cls_pos_base.record(lp, base_loss);
        self.reverify_cls_pos_act.record(lp, active_loss);
        self.reverify_cls_neg_base.record(ln, base_loss);
        self.reverify_cls_neg_act.record(ln, active_loss);
        if y >= 0.5 && raw_p >= 0.5 {
            self.reverify_cls_pos_tp = self.reverify_cls_pos_tp.saturating_add(1);
        }
        if y >= 0.5 && raw_p < 0.5 {
            self.reverify_cls_neg_tp = self.reverify_cls_neg_tp.saturating_add(1);
        }

        let pos_ok = self.reverify_cls_pos_tp >= 2
            && self
                .reverify_cls_pos_base
                .wins_z(MIN_PROSP_N, REL_GAIN, z_crit, 1e-4)
            && self
                .reverify_cls_pos_act
                .wins_z(MIN_PROSP_N, REL_GAIN, z_crit, 1e-4);
        let neg_ok = self.reverify_cls_neg_tp >= 2
            && self
                .reverify_cls_neg_base
                .wins_z(MIN_PROSP_N, REL_GAIN, z_crit, 1e-4)
            && self
                .reverify_cls_neg_act
                .wins_z(MIN_PROSP_N, REL_GAIN, z_crit, 1e-4);
        match (pos_ok, neg_ok) {
            (true, false) => return Some((false, self.reverify_cls_pos_act.rel_reduction())),
            (false, true) => return Some((true, self.reverify_cls_neg_act.rel_reduction())),
            (true, true) => {
                let gp = self.reverify_cls_pos_act.rel_reduction();
                let gn = self.reverify_cls_neg_act.rel_reduction();
                return if gp >= gn {
                    Some((false, gp))
                } else {
                    Some((true, gn))
                };
            }
            (false, false) => {}
        }
        let pos_dead = self.reverify_cls_pos_base.n >= REVERIFY_MAX_N
            || self.reverify_cls_pos_base.clearly_loses(REVERIFY_FAIL_N)
            || self.reverify_cls_pos_act.clearly_loses(REVERIFY_FAIL_N);
        let neg_dead = self.reverify_cls_neg_base.n >= REVERIFY_MAX_N
            || self.reverify_cls_neg_base.clearly_loses(REVERIFY_FAIL_N)
            || self.reverify_cls_neg_act.clearly_loses(REVERIFY_FAIL_N);
        if pos_dead && neg_dead {
            self.reset_reverify();
        }
        None
    }

    fn activate_from_reverify_cls(&mut self, inverted: bool, perm: Perm) {
        for row in &mut self.outcomes {
            for st in row {
                *st = ActionOutcomeStats::default();
            }
        }
        self.cls_inverted = inverted;
        self.recent_brier = if inverted {
            self.reverify_cls_neg_brier
        } else {
            self.reverify_cls_pos_brier
        };
        self.perm = perm;
        self.revoked = false;
        self.surprise = SurpriseMonitor::new();
        self.active_adv = ActionOutcomeStats::default();
        self.reset_reverify();
    }

    fn observe_active_step_cls(&mut self, raw_p: f64, y: f64, base_loss: f64) -> bool {
        if self.perm == Perm::Think {
            return false;
        }
        let pred_c = if self.cls_inverted {
            1.0 - raw_p
        } else {
            raw_p
        };
        let err_sq = (y - pred_c) * (y - pred_c);
        self.recent_brier = 0.97 * self.recent_brier + 0.03 * err_sq;
        self.active_adv.update(base_loss - err_sq);
        // Only strong contradictions (`err_sq > 0.72`, i.e. |y - p| > 0.85) count as hard regime
        // errors on smooth geometric boundaries; capping per-step increment at `2.0` requires ~6
        // hard contradictions rather than 3 rim grazes while revoking cleanly on goal relocation.
        let surp_err = if err_sq <= 0.72 { 0.0 } else { err_sq };
        let pos_bit = usize::from(!self.cls_inverted);
        let pos_collapsed =
            self.outcomes[pos_bit][0].n_eff >= 6.0 && self.outcomes[pos_bit][0].mean < 0.25;
        let neg_adv = self.active_adv.n_eff >= 24.0
            && self.active_adv.mean <= -0.002
            && self.active_adv.mean < -1.5 * self.active_adv.se();
        let chronic_useless = pos_collapsed
            || neg_adv
            || (self.recent_brier >= 0.21
                && self.active_adv.n_eff >= 24.0
                && self.active_adv.mean <= 0.01);
        let active_evidence = pred_c >= 0.5 || y >= 0.5;
        let surp_rev = active_evidence && self.surprise.observe_binary_capped(surp_err, 2.0);
        if surp_rev || chronic_useless {
            self.perm = Perm::Think;
            self.revoked = true;
            self.surprise.reset_after_revoke();
            self.active_adv = ActionOutcomeStats::default();
            true
        } else {
            let bit = u8::from(raw_p >= 0.5);
            self.outcome_mut(bit, None).update(y);
            false
        }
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
        self.active_adv = ActionOutcomeStats::default();
        self.reset_reverify();
    }

    fn observe_active_step(&mut self, bit: u8, act: Option<u16>, y: f64, base_loss: f64) -> bool {
        if self.perm == Perm::Think {
            return false;
        }
        let pred_c = self.predict(bit, act);
        let err_sq = (y - pred_c) * (y - pred_c);
        self.recent_brier = 0.97 * self.recent_brier + 0.03 * err_sq;
        self.active_adv.update(base_loss - err_sq);
        let neg_adv = self.active_adv.n_eff >= 24.0
            && self.active_adv.mean <= -0.002
            && self.active_adv.mean < -1.5 * self.active_adv.se();
        let chronic_useless = neg_adv
            || (self.recent_brier >= 0.21
                && self.active_adv.n_eff >= 24.0
                && self.active_adv.mean <= 0.01);
        if self.surprise.observe_binary(err_sq) || chronic_useless {
            self.perm = Perm::Think;
            self.revoked = true;
            self.surprise.reset_after_revoke();
            self.active_adv = ActionOutcomeStats::default();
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

    fn reset_as_active(&mut self, num_actions: usize, perm: Perm, cls_inverted: bool) {
        let na = num_actions.max(1);
        self.outcomes = [
            vec![ActionOutcomeStats::default(); na],
            vec![ActionOutcomeStats::default(); na],
        ];
        self.cls_inverted = cls_inverted;
        self.perm = perm;
        self.revoked = false;
        self.recent_brier = 0.06;
        self.surprise = SurpriseMonitor::new();
        self.active_adv = ActionOutcomeStats::default();
        self.reset_reverify();
    }
}

/// Isolated per-(mode, action) continuous/binary affine cell: owns private parameters, baseline,
/// prospective validation, surprise detector, recent error EMA, and `Perm` authority so failure
/// in one action never corrupts or resets intact sibling actions.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ContAffineCell {
    perm: Perm,
    mean_base: MeanVecBaseline,
    affine: RlsAffine,
    vs_mean: PrequentialTest,
    surprise: SurpriseMonitor,
    #[serde(default)]
    recent_mse: f64,
}

impl ContAffineCell {
    fn new(in_dim: usize, out_dim: usize) -> Self {
        Self {
            perm: Perm::Think,
            mean_base: MeanVecBaseline::new(out_dim),
            affine: RlsAffine::new(in_dim, out_dim, RLS_RIDGE),
            vs_mean: PrequentialTest::default(),
            surprise: SurpriseMonitor::new(),
            recent_mse: 0.25,
        }
    }

    fn reset(&mut self, in_dim: usize, out_dim: usize) {
        self.perm = Perm::Think;
        self.mean_base = MeanVecBaseline::new(out_dim);
        self.affine = RlsAffine::new(in_dim, out_dim, RLS_RIDGE);
        self.vs_mean = PrequentialTest::default();
        self.recent_mse = 0.25;
    }

    fn from_promoted(in_dim: usize, out_dim: usize, af: Option<&RlsAffine>, perm: Perm) -> Self {
        let mut cell = Self::new(in_dim, out_dim);
        if let Some(src) = af {
            cell.affine = src.clone();
        }
        cell.perm = perm;
        cell.recent_mse = 0.0;
        cell
    }

    fn from_promoted_bin(in_dim: usize, af: Option<&RlsAffine>) -> Self {
        let mut cell = Self::new(in_dim, 1);
        if let Some(src) = af {
            cell.affine = src.clone();
            if src.n >= (in_dim as u64 + 2) {
                cell.perm = Perm::Predict;
                cell.recent_mse = 0.12;
            }
        }
        cell
    }

    fn project_replaced_affine(
        new_in: usize,
        drop_cols: &[usize],
        src: &RlsAffine,
    ) -> Option<RlsAffine> {
        if src.in_dim == new_in {
            return Some(src.clone());
        }
        if src.in_dim != new_in + drop_cols.len() {
            return None;
        }
        let mut cur = src.clone();
        let mut sorted = drop_cols.to_vec();
        sorted.sort_unstable();
        for &col in sorted.iter().rev() {
            if col < cur.in_dim {
                cur = cur.drop_col(col);
            }
        }
        (cur.in_dim == new_in).then_some(cur)
    }

    fn from_replaced(
        new_in: usize,
        out_dim: usize,
        drop_cols: &[usize],
        af: Option<&RlsAffine>,
        perm: Perm,
    ) -> Self {
        let mut cell = Self::new(new_in, out_dim);
        if let Some(proj) = af.and_then(|s| Self::project_replaced_affine(new_in, drop_cols, s)) {
            cell.affine = proj;
        }
        cell.perm = perm;
        cell.recent_mse = 0.0;
        cell
    }

    fn from_replaced_bin(new_in: usize, drop_cols: &[usize], af: Option<&RlsAffine>) -> Self {
        let mut cell = Self::new(new_in, 1);
        if let Some(src) = af {
            if let Some(proj) = Self::project_replaced_affine(new_in, drop_cols, src) {
                cell.affine = proj;
            }
            if cell.affine.n >= (new_in as u64 + 2) {
                cell.perm = Perm::Predict;
                cell.recent_mse = 0.12;
            }
        }
        cell
    }

    fn perm(&self) -> Perm {
        self.perm
    }

    fn updates(&self) -> u64 {
        self.affine.n
    }

    fn has_unexplained_error(&self, scale_var: f64) -> bool {
        self.perm == Perm::Think
            || (self.affine.n >= 20 && self.recent_mse > 0.02 * scale_var.max(1e-24))
    }

    fn promote_if_ready(&mut self, force: bool, require_full_warm: bool) {
        let ready = if require_full_warm {
            self.affine.n >= (self.affine.in_dim as u64 + 3)
        } else {
            self.affine.n > 0
        };
        if force || ready {
            self.perm = Perm::Predict;
        }
    }

    fn ensure_bin_dim(&mut self, z_dim: usize) -> bool {
        if self.affine.in_dim != z_dim {
            self.affine = RlsAffine::new(z_dim, 1, RLS_RIDGE);
            true
        } else {
            false
        }
    }

    fn predict_bin_raw(&self, z: &[f64]) -> Option<f64> {
        if self.affine.in_dim != z.len() || self.affine.n < (self.affine.in_dim as u64 + 2) {
            return None;
        }
        Some(self.affine.predict(z)[0].clamp(0.0, 1.0))
    }

    fn observe_bin_live(&mut self, z: &[f64], y: f64, base_loss: f64) -> bool {
        let z_dim = z.len();
        if self.ensure_bin_dim(z_dim) {
            self.perm = Perm::Think;
            self.vs_mean = PrequentialTest::default();
            self.recent_mse = 0.25;
        }
        let mut revoked = false;
        if let Some(p_lin) = self.predict_bin_raw(z) {
            let l_lin = (y - p_lin) * (y - p_lin);
            self.recent_mse = 0.96 * self.recent_mse + 0.04 * l_lin;
            self.vs_mean.record(l_lin, base_loss);
            if self.perm != Perm::Think && self.surprise.observe_binary(l_lin) {
                self.perm = Perm::Think;
                self.recent_mse = 0.25;
                self.vs_mean = PrequentialTest::default();
                self.surprise.reset_after_revoke();
                self.affine = RlsAffine::new(z_dim, 1, RLS_RIDGE);
                revoked = true;
            } else if self.perm == Perm::Think {
                if self.vs_mean.wins(MIN_PROSP_N, REL_GAIN) {
                    self.perm = Perm::Predict;
                } else if self.vs_mean.n >= 120 || self.vs_mean.clearly_loses(48) {
                    self.vs_mean = PrequentialTest::default();
                }
            }
        }
        self.affine.update(z, &[y]);
        revoked
    }

    fn predict_raw(&self, z: &[f64]) -> Vec<f64> {
        self.affine.predict(z)
    }

    fn update_shadow_mean(&mut self, tgt: &[f64]) {
        self.mean_base.update(tgt);
    }

    fn update_shadow_cont(&mut self, z: &[f64], tgt: &[f64]) {
        self.mean_base.update(tgt);
        self.affine.update(z, tgt);
    }

    fn col_importance(&self, col: usize, sds: &[f64], min_n: u64, require_validated: bool) -> f64 {
        if (require_validated && self.perm == Perm::Think)
            || self.affine.n < min_n
            || col >= self.affine.in_dim
        {
            return 0.0;
        }
        let mut total = 0.0;
        for (j, &sd) in sds.iter().take(self.affine.in_dim).enumerate() {
            total += self.affine.col_weight_norm(j) * sd;
        }
        if total <= 1e-12 {
            return 0.0;
        }
        (self.affine.col_weight_norm(col) * sds.get(col).copied().unwrap_or(1.0)) / total
    }

    fn predict(&self, z: &[f64], allow_affine: bool) -> Vec<f64> {
        if allow_affine && self.perm != Perm::Think {
            self.affine.predict(z)
        } else {
            self.mean_base.predict()
        }
    }

    fn observe_live(
        &mut self,
        z: &[f64],
        tgt: &[f64],
        scale_var: f64,
        min_base: f64,
        in_dim: usize,
        out_dim: usize,
    ) -> (bool, bool) {
        let warm = self.affine.n >= (self.affine.in_dim as u64 + 3);
        let revoked = if self.perm != Perm::Think {
            let pre = self.predict(z, true);
            let mse = vec_mse(&pre, tgt);
            self.recent_mse = if self.affine.n <= 1 {
                mse
            } else {
                0.90 * self.recent_mse + 0.10 * mse
            };
            warm && self.surprise.observe(mse, scale_var)
        } else {
            false
        };
        if revoked {
            self.reset(in_dim, out_dim);
            self.surprise.reset_after_revoke();
        }
        let mp = self.mean_base.predict();
        let ap = self.affine.predict(z);
        let al = vec_mse(&ap, tgt);
        if self.perm == Perm::Think {
            self.recent_mse = if self.affine.n <= 1 {
                al
            } else {
                0.90 * self.recent_mse + 0.10 * al
            };
        }
        self.vs_mean.record(al, vec_mse(&mp, tgt));
        self.mean_base.update(tgt);
        self.affine.update(z, tgt);
        let mut promoted = false;
        if self.perm == Perm::Think && self.vs_mean.wins_scaled(MIN_PROSP_N, REL_GAIN, min_base) {
            self.perm = Perm::Predict;
            promoted = true;
        }
        (revoked, promoted)
    }
}

/// Winning predictor payload promoted from a binary `ModeShadow` state.
#[derive(Clone, Debug)]
enum ShadowBest {
    Base,
    Concept(HypId, [Vec<ActionOutcomeStats>; 2], f64),
    ContAffine(Vec<RlsAffine>, f64),
}

struct ShadowPromotion {
    base_outcomes: Vec<ActionOutcomeStats>,
    cont_resp: Vec<Vec<ActionOutcomeStats>>,
    best: ShadowBest,
}

/// Operational mode slot encapsulating per-action isolated continuous affine cells,
/// continuous binary readouts, per-(action, dim) continuous response statistics,
/// and per-concept bindings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ModeSlot {
    id: HypId,
    version: u32,
    deps: Vec<Dep>,
    cont_no_act: ContAffineCell,
    cont_acts: Vec<ContAffineCell>,
    base_outcomes: Vec<ActionOutcomeStats>,
    bindings: Vec<ConceptBinding>,
    active_concept: Option<HypId>,
    /// Per-(action, cont_dim) standardized response statistics `E[(y - 0.5) * z_std[j] | q, a]`.
    cont_resp: Vec<Vec<ActionOutcomeStats>>,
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
            cont_no_act: ContAffineCell::new(in_dim, out_dim),
            cont_acts: (0..num_actions)
                .map(|_| ContAffineCell::new(in_dim, out_dim))
                .collect(),
            base_outcomes: vec![ActionOutcomeStats::default(); act_n],
            bindings,
            active_concept: None,
            cont_resp: vec![vec![ActionOutcomeStats::default(); in_dim]; act_n],
        }
    }

    pub(crate) fn dep(&self) -> Dep {
        Dep {
            id: self.id,
            version: self.version,
        }
    }

    fn cont_cell(&self, act: Option<u16>) -> &ContAffineCell {
        if let Some(a) = act
            && let Some(c) = self.cont_acts.get(a as usize)
        {
            return c;
        }
        &self.cont_no_act
    }

    fn cont_cell_mut(&mut self, act: Option<u16>) -> &mut ContAffineCell {
        if let Some(a) = act
            && let Some(c) = self.cont_acts.get_mut(a as usize)
        {
            return c;
        }
        &mut self.cont_no_act
    }

    pub(crate) fn perm_for(&self, act: Option<u16>) -> Perm {
        self.cont_cell(act).perm()
    }

    pub(crate) fn recent_cont_mse(&self, num_actions: usize, fallback_var: f64) -> f64 {
        if num_actions == 0 {
            return self.cont_no_act.recent_mse;
        }
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for cell in &self.cont_acts {
            if cell.updates() > 0 {
                sum += cell.recent_mse;
                cnt += 1;
            }
        }
        if cnt > 0 {
            sum / (cnt as f64)
        } else {
            fallback_var
        }
    }

    pub(crate) fn any_cont_validated(&self) -> bool {
        self.cont_no_act.perm() != Perm::Think
            || self.cont_acts.iter().any(|c| c.perm() != Perm::Think)
    }

    pub(crate) fn needs_cont_state_search(&self, num_actions: usize, scale_var: f64) -> bool {
        if num_actions == 0 {
            self.cont_no_act.has_unexplained_error(scale_var)
        } else {
            self.cont_acts
                .iter()
                .any(|c| c.has_unexplained_error(scale_var))
        }
    }

    pub(crate) fn promote_continuous(&mut self, deps: Vec<Dep>, force_all: bool) {
        self.deps = deps;
        self.cont_no_act
            .promote_if_ready(force_all || self.cont_acts.is_empty(), false);
        for c in &mut self.cont_acts {
            c.promote_if_ready(force_all, true);
        }
    }

    pub(crate) fn affine_updates(&self) -> u64 {
        self.cont_no_act.updates()
    }

    pub(crate) fn affine_updates_for(&self, act: Option<u16>) -> u64 {
        self.cont_cell(act).updates()
    }

    /// Relative normalized weight importance of column `col` across validated continuous/binary
    /// affine readouts and `cont_resp` (used to identify idle latches under finite capacity).
    pub(crate) fn col_importance(&self, col: usize, sds: &[f64], binary: bool) -> f64 {
        let mut best = 0.0f64;
        if !binary {
            for c in std::iter::once(&self.cont_no_act).chain(self.cont_acts.iter()) {
                best = best.max(c.col_importance(col, sds, 32, true));
            }
        } else {
            for c in std::iter::once(&self.cont_no_act).chain(self.cont_acts.iter()) {
                best = best.max(c.col_importance(col, sds, 16, true));
            }
            for row in &self.cont_resp {
                if let Some(st) = row.get(col)
                    && st.n_eff >= N_COV
                {
                    best = best.max(st.mean.abs());
                }
            }
        }
        best
    }

    pub(crate) fn active_concept(&self) -> Option<HypId> {
        self.active_concept
    }

    pub(crate) fn is_active_cls_inverted(&self) -> bool {
        self.active_concept
            .and_then(|cid| self.binding(cid))
            .is_some_and(|b| b.cls_inverted)
    }

    pub(crate) fn has_bin_cont_authority_for(&self, act: Option<u16>) -> bool {
        self.cont_cell(act).perm() != Perm::Think
    }

    pub(crate) fn has_validated_bin_predictor(&self) -> bool {
        self.active_concept.is_some()
            || self.any_cont_validated()
            || self
                .base_outcomes
                .iter()
                .any(|st| st.n_eff >= N_COV && (st.mean - 0.5).abs() >= 0.12)
    }

    pub(crate) fn binding_perm(&self, cid: HypId) -> Option<Perm> {
        self.binding(cid).map(|b| b.perm)
    }

    /// Pool another collapsed member's `base_outcomes` and `cont_resp` statistics into `self`
    /// upon certified hard quotient collapse instead of discarding non-representative experience.
    pub(crate) fn merge_stats_from(&mut self, other: &Self) {
        for (dst, src) in self
            .base_outcomes
            .iter_mut()
            .zip(other.base_outcomes.iter())
        {
            dst.merge_from(src);
        }
        for (drow, srow) in self.cont_resp.iter_mut().zip(other.cont_resp.iter()) {
            if drow.len() < srow.len() {
                drow.resize(srow.len(), ActionOutcomeStats::default());
            }
            for (dst, src) in drow.iter_mut().zip(srow.iter()) {
                dst.merge_from(src);
            }
        }
    }

    pub(crate) fn shadow_cont_updates(&self, act: Option<u16>) -> u64 {
        self.cont_cell(act).updates()
    }

    pub(crate) fn install_affine_after_latch(
        &mut self,
        in_dim: usize,
        out_dim: usize,
        num_actions: usize,
        deps: Vec<Dep>,
        cands: &[RlsAffine],
        q_idx: usize,
        act_slots: usize,
    ) {
        self.version = self.version.saturating_add(1);
        self.deps = deps;
        self.cont_no_act = if num_actions == 0 {
            ContAffineCell::from_promoted(
                in_dim,
                out_dim,
                cands.get(q_idx * act_slots),
                Perm::Predict,
            )
        } else {
            ContAffineCell::new(in_dim, out_dim)
        };
        self.cont_acts = (0..num_actions)
            .map(|a| {
                ContAffineCell::from_promoted(
                    in_dim,
                    out_dim,
                    cands.get(q_idx * act_slots + a.min(act_slots.saturating_sub(1))),
                    Perm::Predict,
                )
            })
            .collect();
    }

    /// Replace hibernated latch columns (`drop_cols`) with newly promoted state node(s),
    /// installing promoted per-action affine cells directly (`deploy == validate`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn install_affine_after_latch_replace(
        &mut self,
        new_in: usize,
        out_dim: usize,
        num_actions: usize,
        drop_cols: &[usize],
        deps: Vec<Dep>,
        cands: &[RlsAffine],
        q_idx: usize,
        act_slots: usize,
    ) {
        self.version = self.version.saturating_add(1);
        self.deps = deps;
        self.cont_no_act = if num_actions == 0 {
            ContAffineCell::from_replaced(
                new_in,
                out_dim,
                drop_cols,
                cands.get(q_idx * act_slots),
                Perm::Predict,
            )
        } else {
            ContAffineCell::new(new_in, out_dim)
        };
        self.cont_acts = (0..num_actions)
            .map(|a| {
                ContAffineCell::from_replaced(
                    new_in,
                    out_dim,
                    drop_cols,
                    cands.get(q_idx * act_slots + a.min(act_slots.saturating_sub(1))),
                    Perm::Predict,
                )
            })
            .collect();
    }

    /// Expand binary-mode continuous linear readouts when a new state node promotes.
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
        self.cont_no_act = if num_actions == 0 {
            ContAffineCell::from_promoted_bin(new_in, cands.get(q_idx * act_slots))
        } else {
            ContAffineCell::new(new_in, 1)
        };
        self.cont_acts = (0..num_actions)
            .map(|a| {
                ContAffineCell::from_promoted_bin(
                    new_in,
                    cands.get(q_idx * act_slots + a.min(act_slots - 1)),
                )
            })
            .collect();
        for row in &mut self.cont_resp {
            if row.len() < new_in {
                row.resize(new_in, ActionOutcomeStats::default());
            }
        }
    }

    /// Replace hibernated state columns (`drop_cols`) in binary-mode linear readouts & `cont_resp`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn install_bin_affine_after_latch_replace(
        &mut self,
        new_in: usize,
        num_actions: usize,
        drop_cols: &[usize],
        deps: Vec<Dep>,
        cands: &[RlsAffine],
        q_idx: usize,
        act_slots: usize,
    ) {
        self.deps = deps;
        self.cont_no_act = if num_actions == 0 {
            ContAffineCell::from_replaced_bin(new_in, drop_cols, cands.get(q_idx * act_slots))
        } else {
            ContAffineCell::new(new_in, 1)
        };
        self.cont_acts = (0..num_actions)
            .map(|a| {
                ContAffineCell::from_replaced_bin(
                    new_in,
                    drop_cols,
                    cands.get(q_idx * act_slots + a.min(act_slots - 1)),
                )
            })
            .collect();
        let mut sorted = drop_cols.to_vec();
        sorted.sort_unstable();
        for row in &mut self.cont_resp {
            for &col in sorted.iter().rev() {
                if col < row.len() {
                    row.remove(col);
                }
            }
            if row.len() < new_in {
                row.resize(new_in, ActionOutcomeStats::default());
            }
        }
    }

    /// Replace free-space continuous cells with clean outside-regime cells learned during
    /// spatial-regime validation (eliminating pre-split contact pollution).
    pub(crate) fn install_clean_cont_out_cells(&mut self, out_cells: &[RlsAffine]) {
        for (cell, src) in self.cont_acts.iter_mut().zip(out_cells.iter()) {
            if src.in_dim == cell.affine.in_dim
                && src.out_dim == cell.affine.out_dim
                && src.n >= (src.in_dim as u64 + 3)
            {
                cell.affine = src.clone();
                cell.perm = Perm::Predict;
                cell.surprise = SurpriseMonitor::new();
                cell.recent_mse = 0.0;
            }
        }
    }

    /// Strict `Think` gate: `Perm::Think` never exposes unvalidated affine weights externally.
    pub(crate) fn predict_cont(&self, z: &[f64], act: Option<u16>, allow_affine: bool) -> Vec<f64> {
        self.cont_cell(act).predict(z, allow_affine)
    }

    pub(crate) fn predict_shadow_cont(&self, z: &[f64], act: Option<u16>) -> Vec<f64> {
        self.cont_cell(act).predict_raw(z)
    }

    pub(crate) fn update_shadow_mean(&mut self, act: Option<u16>, tgt: &[f64]) {
        self.cont_cell_mut(act).update_shadow_mean(tgt);
    }

    pub(crate) fn update_shadow_cont(&mut self, z: &[f64], act: Option<u16>, tgt: &[f64]) {
        self.cont_cell_mut(act).update_shadow_cont(z, tgt);
    }

    /// Strictly localized per-(mode, action) continuous observation: revoking action `a` resets
    /// ONLY `cont_acts[a]`, preserving every sibling action's weights, count, and `Perm`.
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
    ) -> (bool, bool) {
        let (revoked, promoted) = self
            .cont_cell_mut(act)
            .observe_live(z, tgt, scale_var, min_base, in_dim, out_dim);
        if revoked {
            self.version = self.version.saturating_add(1);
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
        self.cont_cell(act).predict_bin_raw(z)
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

    /// Unified binary predictor: Priority 1 active 1-bit `ConceptBinding`; Priority 2 per-action
    /// validated continuous linear readout (`cont_cell(act).perm != Think`); Priority 3 `base_outcomes`.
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
        if self.cont_cell(act).perm() != Perm::Think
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
    /// concept is bound) prequentially maintain the isolated per-action binary continuous readout.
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

        // Maintain isolated per-action continuous linear binary readout whenever no 1-bit concept is bound.
        if self.active_concept.is_some() {
            return;
        }
        if self.cont_acts.len() < num_actions {
            self.cont_acts = (0..num_actions)
                .map(|_| ContAffineCell::new(z.len(), 1))
                .collect();
        }
        let revoked = self.cont_cell_mut(act).observe_bin_live(z, y, base_loss);
        if revoked {
            self.base_outcomes[a_idx].reset_slow_track();
            if let Some(row) = self.cont_resp.get_mut(a_idx) {
                for st in row {
                    st.reset_slow_track();
                }
            }
        }
    }

    /// Unified smooth pure-classification prediction routed through `ConceptBinding`:
    /// applies bound polarity (`p` vs `1 - p`) and falls back to `fallback_p` when unbound/unavailable.
    pub(crate) fn predict_cls(&self, cprobs: &[(HypId, f64)], fallback_p: f64) -> (f64, Perm) {
        if let Some(cid) = self.active_concept
            && let Some(b) = self.binding(cid)
            && b.perm != Perm::Think
            && let Some(raw_p) = lookup_prob_opt(cprobs, cid)
        {
            let p = if b.cls_inverted { 1.0 - raw_p } else { raw_p };
            return (p, b.perm);
        }
        (fallback_p, Perm::Think)
    }

    fn finish_reverify_switch(
        &mut self,
        active_cid: Option<HypId>,
        win_cid: HypId,
        cls_inv: Option<bool>,
        promote_perm: Perm,
    ) {
        if let Some(old_cid) = active_cid
            && old_cid != win_cid
            && let Some(ob) = self.binding_mut(old_cid)
        {
            ob.demote_revoked(false);
        }
        if let Some(wb) = self.binding_mut(win_cid) {
            if let Some(inv) = cls_inv {
                wb.activate_from_reverify_cls(inv, promote_perm);
            } else {
                wb.activate_from_reverify(promote_perm);
            }
        }
        self.active_concept = Some(win_cid);
        for b in &mut self.bindings {
            if b.concept_id != win_cid {
                b.reset_reverify();
            }
        }
    }

    fn finish_active_revoke(&mut self, did_revoke: bool) -> bool {
        if did_revoke {
            self.active_concept = None;
            self.reset_all_reverify();
            self.reset_slow_tracks();
        }
        did_revoke
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_dormant_reverify_cls(
        &mut self,
        cprobs: &[(HypId, f64)],
        y: f64,
        base_loss: f64,
        active_loss: f64,
        z_crit: f64,
        promote_perm: Perm,
    ) -> (Option<HypId>, u64) {
        let active_cid = self.active_concept;
        let mut winner: Option<(HypId, bool, f64)> = None;
        let mut evals = 0u64;
        for b in &mut self.bindings {
            if Some(b.concept_id) == active_cid {
                continue;
            }
            let Some(raw_p) = lookup_prob_opt(cprobs, b.concept_id) else {
                continue;
            };
            evals += 1;
            if let Some((inv, g)) = b.step_reverify_cls(raw_p, y, base_loss, active_loss, z_crit)
                && winner.is_none_or(|(_, _, bg)| g > bg)
            {
                winner = Some((b.concept_id, inv, g));
            }
        }
        if let Some((win_cid, inv, _)) = winner {
            self.finish_reverify_switch(active_cid, win_cid, Some(inv), promote_perm);
            return (Some(win_cid), evals);
        }
        (None, evals)
    }

    pub(crate) fn observe_active_concept_cls(
        &mut self,
        cprobs: &[(HypId, f64)],
        y: f64,
        base_loss: f64,
    ) -> bool {
        let Some(cid) = self.active_concept else {
            return false;
        };
        let Some(raw_p) = lookup_prob_opt(cprobs, cid) else {
            self.demote_active_if_cid(cid);
            return true;
        };
        let rev = self
            .binding_mut(cid)
            .is_some_and(|b| b.observe_active_step_cls(raw_p, y, base_loss));
        self.finish_active_revoke(rev)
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
            let Some(bit) = lookup_bit_opt(cbits, b.concept_id) else {
                continue;
            };
            evals += 1;
            if let Some(g) = b.step_reverify(bit, act, y, base_loss, active_loss, z_crit)
                && winner.is_none_or(|(_, bg)| g > bg)
            {
                winner = Some((b.concept_id, g));
            }
        }
        if let Some((win_cid, _)) = winner {
            self.finish_reverify_switch(active_cid, win_cid, None, promote_perm);
            return (Some(win_cid), evals);
        }
        (None, evals)
    }

    pub(crate) fn bind_concept(&mut self, cid: HypId, num_actions: usize, perm: Perm) {
        self.bind_concept_with_polarity(cid, num_actions, perm, false);
    }

    pub(crate) fn bind_concept_with_polarity(
        &mut self,
        cid: HypId,
        num_actions: usize,
        perm: Perm,
        cls_inverted: bool,
    ) {
        let old_cid = self.active_concept;
        if let Some(old) = old_cid
            && old != cid
            && let Some(ob) = self.binding_mut(old)
        {
            ob.demote_revoked(true);
        }
        self.ensure_binding(cid, num_actions);
        if let Some(nb) = self.binding_mut(cid) {
            nb.reset_as_active(num_actions, perm, cls_inverted);
        }
        self.active_concept = Some(cid);
        self.reset_all_reverify();
    }

    pub(crate) fn demote_active_if_cid(&mut self, cid: HypId) {
        if self.active_concept == Some(cid) {
            if let Some(b) = self.binding_mut(cid) {
                b.demote_revoked(true);
            }
            self.active_concept = None;
        }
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
        base_loss: f64,
    ) -> bool {
        let Some(cid) = self.active_concept else {
            return false;
        };
        let Some(bit) = lookup_bit_opt(cbits, cid) else {
            self.demote_active_if_cid(cid);
            return true;
        };
        let rev = self
            .binding_mut(cid)
            .is_some_and(|b| b.observe_active_step(bit, act, y, base_loss));
        self.finish_active_revoke(rev)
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
        let promo = bs.promote_summary();
        s.base_outcomes = promo.base_outcomes;
        s.cont_resp = promo.cont_resp;
        match promo.best {
            ShadowBest::Concept(best_cid, tbl, avg_loss) => {
                if let Some(b) = s.binding_mut(best_cid) {
                    b.install_from_shadow(tbl, avg_loss, perm);
                    s.active_concept = Some(best_cid);
                }
            }
            ShadowBest::ContAffine(affines, _avg_loss) => {
                if num_actions > 0 {
                    for (cell, src) in s.cont_acts.iter_mut().zip(affines.iter()) {
                        *cell = ContAffineCell::from_promoted_bin(in_dim, Some(src));
                    }
                } else if let Some(first) = affines.first() {
                    s.cont_no_act = ContAffineCell::from_promoted_bin(in_dim, Some(first));
                }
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
    base: Vec<ActionOutcomeStats>,
    concepts: Vec<(HypId, [Vec<ActionOutcomeStats>; 2], PrequentialTest)>,
    cont_affines: Vec<RlsAffine>,
    cont_test: PrequentialTest,
    cont_resp: Vec<Vec<ActionOutcomeStats>>,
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

    fn promote_summary(&self) -> ShadowPromotion {
        let mut best_concept: Option<(HypId, &[Vec<ActionOutcomeStats>; 2], f64)> = None;
        for (cid, tbl, test) in &self.concepts {
            if test.n < 8 || test.sum_cand >= test.sum_base * 0.85 {
                continue;
            }
            let avg = test.sum_cand / f64::from(test.n);
            if best_concept.is_none_or(|(_, _, ba)| avg < ba) {
                best_concept = Some((*cid, tbl, avg));
            }
        }
        let best_cont =
            if self.cont_test.n >= 8 && self.cont_test.sum_cand < self.cont_test.sum_base * 0.85 {
                Some(self.cont_test.sum_cand / f64::from(self.cont_test.n))
            } else {
                None
            };
        let best = match (best_concept, best_cont) {
            (Some((cid, tbl, ca)), Some(la)) => {
                // Prefer symbolic 1-bit concept unless continuous linear readout beats it clearly.
                if ca <= la + 0.02 {
                    ShadowBest::Concept(cid, tbl.clone(), ca)
                } else {
                    ShadowBest::ContAffine(self.cont_affines.clone(), la)
                }
            }
            (Some((cid, tbl, ca)), None) => ShadowBest::Concept(cid, tbl.clone(), ca),
            (None, Some(la)) => ShadowBest::ContAffine(self.cont_affines.clone(), la),
            (None, None) => ShadowBest::Base,
        };
        ShadowPromotion {
            base_outcomes: self.base.clone(),
            cont_resp: self.cont_resp.clone(),
            best,
        }
    }
}

/// Compare one paired statistic `(si, sj)` under early-gap, 3-SE fast/long distinguishability,
/// and TOST equivalence; returns `Some(EquivState::Distinguishable)` on immediate separation.
#[allow(clippy::too_many_arguments)]
fn check_stats_pair(
    si: &ActionOutcomeStats,
    sj: &ActionOutcomeStats,
    q_i: usize,
    q_j: usize,
    a: usize,
    early_n: u64,
    early_gap: f64,
    dist_margin: f64,
    tost_tol: f64,
    uncovered: &mut Option<(u8, u16)>,
    all_tost_ok: &mut bool,
) -> Option<EquivState> {
    let ci = si.n_eff >= N_COV;
    let cj = sj.n_eff >= N_COV;
    if si.n_total >= early_n && sj.n_total >= early_n {
        let early_diff = (si.mean - sj.mean).abs();
        if early_diff >= early_gap && (!ci || !cj) {
            return Some(EquivState::Distinguishable {
                action: a as u16,
                gap: early_diff,
            });
        }
    }
    if !ci || !cj {
        if uncovered.is_none() {
            let target_q = if si.n_eff <= sj.n_eff {
                q_i as u8
            } else {
                q_j as u8
            };
            *uncovered = Some((target_q, a as u16));
        }
        return None;
    }
    let diff_f = (si.mean - sj.mean).abs();
    let se_f = (si.se().powi(2) + sj.se().powi(2)).sqrt();
    if diff_f - 3.0 * se_f >= dist_margin {
        return Some(EquivState::Distinguishable {
            action: a as u16,
            gap: diff_f,
        });
    }
    if si.n_long >= 16 && sj.n_long >= 16 {
        let diff_l = (si.mean_long - sj.mean_long).abs();
        let se_l = (si.se_long().powi(2) + sj.se_long().powi(2)).sqrt();
        if diff_l - 3.0 * se_l >= dist_margin {
            return Some(EquivState::Distinguishable {
                action: a as u16,
                gap: diff_l,
            });
        }
        if diff_l + 3.0 * se_l > tost_tol || diff_f > 0.25 {
            *all_tost_ok = false;
        }
    } else {
        *all_tost_ok = false;
    }
    None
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
    if let Some(cid) = ci_active {
        let bi = si_slot.binding(cid).unwrap();
        let bj = sj_slot.binding(cid).unwrap();
        if bi.cls_inverted != bj.cls_inverted {
            return EquivState::Distinguishable {
                action: 0,
                gap: 1.0,
            };
        }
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
            if let Some(d) = check_stats_pair(
                si,
                sj,
                q_i,
                q_j,
                a,
                4,
                0.60,
                DIST_MARGIN,
                EQ_TOST_TOL,
                &mut uncovered,
                &mut all_tost_ok,
            ) {
                return d;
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
                if let Some(dist) = check_stats_pair(
                    &ri[j],
                    &rj[j],
                    q_i,
                    q_j,
                    a,
                    8,
                    0.45,
                    CONT_DIST_MARGIN,
                    CONT_EQ_TOST_TOL,
                    &mut uncovered,
                    &mut all_tost_ok,
                ) {
                    return dist;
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
                        recent_adv: ActionOutcomeStats::default(),
                        recent_marg_adv: ActionOutcomeStats::default(),
                        revoked: false,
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
        sym.recent_adv.update(l_id - l_sym);
        sym.recent_marg_adv.update(l_marg - l_sym);
        sym.base_n += 1;
        sym.base_sum += y;
        if sym.perm_tier == Perm::Think {
            if sym.vs_marginal.wins(MIN_PROSP_N, REL_GAIN)
                && sym.vs_identity.wins(MIN_PROSP_N, REL_GAIN)
            {
                sym.perm_tier = Perm::Predict;
                sym.revoked = false;
                sym.recent_adv = ActionOutcomeStats::default();
                sym.recent_marg_adv = ActionOutcomeStats::default();
            }
        } else if sym.recent_adv.n_eff >= 12.0
            && (sym.recent_adv.mean < -0.05 || sym.recent_marg_adv.mean < -0.05)
        {
            // Reversible revocation: once sustained fast advantage over identity or marginal turns
            // negative, revoke `Predict` authority back to `Think` and require fresh prospective proof.
            sym.perm_tier = Perm::Think;
            sym.revoked = true;
            sym.vs_marginal = PrequentialTest::default();
            sym.vs_identity = PrequentialTest::default();
            sym.recent_adv = ActionOutcomeStats::default();
            sym.recent_marg_adv = ActionOutcomeStats::default();
        }
    }
    symmetries.retain(|s| {
        s.perm_tier != Perm::Think
            || (s.vs_marginal.n < shadow_max_age && !s.vs_marginal.clearly_loses(80))
    });
}
