//! Stage 13.2 internal-state transition learning (`state_core`), strict origin-frozen online
//! multi-step rollout arbitration (`ObsFed` vs `Latent`), grounded-target generalized innovation
//! discovery (`rho_j = prod(1 - r_{j,s})`), and origin-locked joint-IPW quadratic compositional
//! credit `G(lambda) = 2 * lambda * E[eD] - lambda^2 * E[D^2]` with calibration competition.

use serde::{Deserialize, Serialize};

use super::{
    ACTIVATE_EVAL_BLOCKS, ACTIVATE_MIN_GAIN, ACTIVATE_T_STAT, CANON_VAR, DynRuntime, LIN_RIDGE,
    MIN_X_VAR, UnifiedDynAgent, UnifiedModel,
};
use crate::dynamics::SignedSrc;
use crate::dynamics::unified_nom::{eval_signed, lookup_state};
use crate::dynamics::unified_stats::{
    BlockStat, CAND_BLOCK_RHO, CompositeCreditSnap, CompositePolicy, CompositeWinner, IntervalStat,
    LinRls, StateTrial, cornish_fisher_t,
};

pub(super) const H_ARBITER: usize = 10;
pub(super) const TRIAL_RLS_LAMBDA: f64 = 0.9985;
const STATE_MIN_GAIN: f64 = 0.002;
const COMPOSITE_LAMBDA_DECAY: f64 = 0.998;
const COMPOSITE_BLOCK_RHO: f64 = 0.97;
const COMPOSITE_MIN_BLOCKS: u64 = 14;
const COMPOSITE_MIN_ESS_BLOCKS: f64 = 11.5;
const COMPOSITE_DIR_MIN_GAIN: f64 = 0.0005;
const COMPOSITE_MSE_MIN_GAIN: f64 = 0.0005;
const ORIGIN_IPW_MIN_PROB: f64 = 1e-4;
const STEP2_IPW_MIN_PROB: f64 = 1e-6;

/// Immutable origin-parameter snapshot of one unit for frozen multi-step rollout arbitration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct FrozenUnitSpec {
    pub(super) id: u64,
    pub(super) j: SignedSrc,
    pub(super) k: SignedSrc,
    pub(super) l: SignedSrc,
    pub(super) alpha: f64,
    pub(super) c: f64,
}

/// Immutable origin-parameter bundle frozen when an `ArbiterTicket` spawns (P0-A fix).
/// Guarantees intermediate real observations `o_{t+1..t+k-1}` have strictly `0.0` (bit-exact)
/// influence on either the `ObsFed` or `Latent` imagined rollout branch.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct FrozenRolloutSnap {
    pub(super) substeps: usize,
    pub(super) enable_gating: bool,
    pub(super) observe_outcome: bool,
    pub(super) active_ids: Vec<u64>,
    pub(super) unit_specs: Vec<FrozenUnitSpec>,
    pub(super) obs_scale: Vec<f64>,
    pub(super) r_core: Vec<LinRls>,
    pub(super) obs_core: Vec<Vec<LinRls>>,
    pub(super) state_core: Vec<Vec<LinRls>>,
}

impl FrozenRolloutSnap {
    fn from_model(model: &UnifiedModel) -> Self {
        let unit_specs = model
            .units
            .iter()
            .map(|u| FrozenUnitSpec {
                id: u.id,
                j: u.j,
                k: u.k,
                l: u.l,
                alpha: u.alpha,
                c: u.c,
            })
            .collect();
        Self {
            substeps: model.cfg.substeps.max(1),
            enable_gating: model.cfg.enable_gating,
            observe_outcome: model.cfg.observe_outcome,
            active_ids: model.active_ids.clone(),
            unit_specs,
            obs_scale: model.obs_scale.clone(),
            r_core: model.r_core.clone(),
            obs_core: model.obs_core.clone(),
            state_core: model.state_core.clone(),
        }
    }

    fn linear_features(&self, states: &[(u64, f64)]) -> Vec<f64> {
        let mut phi = Vec::with_capacity(1 + self.active_ids.len());
        phi.push(1.0);
        for &aid in &self.active_ids {
            if let Some(u) = self.unit_specs.iter().find(|x| x.id == aid) {
                phi.push(u.c * lookup_state(states, aid));
            } else {
                phi.push(0.0);
            }
        }
        phi
    }

    fn predict_obs(&self, states: &[(u64, f64)], act: usize) -> Option<Vec<f64>> {
        let heads = self.obs_core.get(act)?;
        let phi = self.linear_features(states);
        Some(heads.iter().map(|h| h.predict(&phi)).collect())
    }

    fn predict_reward(&self, states: &[(u64, f64)], act: usize) -> f64 {
        let Some(head) = self.r_core.get(act) else {
            return 0.0;
        };
        let phi = self.linear_features(states);
        head.predict(&phi)
    }

    fn step_obsfed(&self, rt: &mut DynRuntime, act: usize) -> Option<Vec<f64>> {
        let pred_obs = self.predict_obs(&rt.states, act);
        let feed_obs = pred_obs
            .as_deref()
            .unwrap_or(rt.last_obs.as_slice())
            .to_vec();
        let outcome = if self.observe_outcome {
            self.predict_reward(&rt.states, act).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        for _ in 0..self.substeps {
            let old_states = rt.states.clone();
            let old_v = rt.v_states.clone();
            let mut new_states = Vec::with_capacity(self.unit_specs.len());
            let mut new_v = Vec::with_capacity(self.unit_specs.len());
            for u in &self.unit_specs {
                let x_old = lookup_state(&old_states, u.id);
                let v_old = lookup_state(&old_v, u.id);
                let vj = eval_signed(
                    u.j,
                    &feed_obs,
                    &self.obs_scale,
                    Some(act),
                    outcome,
                    &old_states,
                );
                let vk = eval_signed(
                    u.k,
                    &feed_obs,
                    &self.obs_scale,
                    Some(act),
                    outcome,
                    &old_states,
                );
                let g_gate = if !self.enable_gating || u.l == SignedSrc::ONE {
                    1.0
                } else {
                    let vl = eval_signed(
                        u.l,
                        &feed_obs,
                        &self.obs_scale,
                        Some(act),
                        outcome,
                        &old_states,
                    );
                    (0.5 * (1.0 + vl)).clamp(0.0, 1.0)
                };
                let rate = (u.alpha * g_gate).clamp(0.0, 1.0);
                let x_new = (x_old + rate * (vj * vk - x_old)).clamp(-1.0, 1.0);
                let v_new = (v_old + rate * (x_old - v_old)).clamp(-1.0, 1.0);
                new_states.push((u.id, x_new));
                new_v.push((u.id, v_new));
            }
            rt.states = new_states;
            rt.v_states = new_v;
        }
        rt.last_obs = feed_obs;
        rt.last_prev_act = Some(act);
        rt.last_outcome = outcome;
        pred_obs
    }

    fn step_latent(&self, states: &mut Vec<(u64, f64)>, act: usize) -> Option<Vec<f64>> {
        let pred_obs = self.predict_obs(states, act);
        if let Some(heads) = self.state_core.get(act) {
            let phi = self.linear_features(states);
            *states = self
                .active_ids
                .iter()
                .zip(heads.iter())
                .map(|(&aid, h)| (aid, h.predict(&phi).clamp(-1.0, 1.0)))
                .collect();
        }
        pred_obs
    }
}

/// Strict origin-frozen, version-locked, action-only multi-step rollout arbitration ticket.
/// Freezes `frozen_snap` and `s_obs_origin` at spawn time so intermediate real observations
/// cannot leak into either branch through online weight updates.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ArbiterTicket {
    pub(super) epoch: u64,
    pub(super) k: usize,
    pub(super) frozen_snap: FrozenRolloutSnap,
    pub(super) s_obs_origin: Vec<Option<f64>>,
    pub(super) obsfed_rt: DynRuntime,
    pub(super) latent_states: Vec<(u64, f64)>,
    pub(super) err_obsfed: f64,
    pub(super) err_latent: f64,
}

/// Strictly origin-locked, non-overlapping 2-step compositional audit ticket.
/// Freezes predictions, unified origin baseline `mean_by_a1`, evaluation scale `s_obs_origin`,
/// empirical observed range `obs_bounds_origin`, and first-step IPW weight + `E[w_0^2 | F_t]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct CompositeTicket {
    pub(super) epoch: u64,
    pub(super) first_ipw_w: f64,
    pub(super) first_w2: f64,
    pub(super) pred_by_a1: Vec<Vec<f64>>,
    pub(super) mean_by_a1: Vec<Vec<f64>>,
    pub(super) s_obs_origin: Vec<Option<f64>>,
    pub(super) obs_bounds_origin: Vec<Option<(f64, f64)>>,
}

/// Exact Horvitz-Thompson weight `(1/A) / mu(a)` and strictly `F`-predictable second moment
/// `E[w^2 | F] >= 1` for one decision step. Returns `None` if a supplied behavioral policy
/// violates positivity (`min(ps) < min_prob`).
fn policy_ipw_and_w2(
    action_probs: Option<&[f64]>,
    act: usize,
    act_dim: usize,
    min_prob: f64,
) -> Option<(f64, f64)> {
    let Some(ps) = action_probs else {
        return Some((1.0, 1.0));
    };
    if ps.len() != act_dim
        || act >= act_dim
        || !ps.iter().all(|&p| p.is_finite() && p >= min_prob)
        || (ps.iter().sum::<f64>() - 1.0).abs() > 1e-4
    {
        return None;
    }
    let inv_a = 1.0 / (act_dim as f64);
    let w = inv_a / ps[act];
    let e_w2: f64 = ps.iter().map(|&p| inv_a * inv_a / p).sum();
    Some((w, e_w2.max(1.0)))
}

/// Per-usage-mode `(obs_channel, second_action)` real-experience 2-step compositional credit head
/// over the single unified quadratic curve `G(lambda) = 2 * lambda * A - lambda^2 * B` with exact
/// interval semantics `[G_lo, G_hi]`:
/// - `B = E[D^2 / s_0]` is Rao-Blackwellized at origin `t`;
/// - Identifiable steps (`p_{a1*} >= 1e-6`) feed exact unclamped HT point intervals `a_lo == a_hi`;
/// - Zero-coverage steps (`p_{a1*} < 1e-6`) feed exact analytical Manski intervals `[a_lo, a_hi]`
///   computed from empirical observed bounds `[obs_min, obs_max]`;
/// - Certification tests lower bound `lo > 0` (strict MSE significance, no direction shortcut);
/// - Refutation tests upper bound `hi < 0` (intervals straddling zero stay Unknown, preserving structure);
/// - Rational action (`Decision`) competes symmetrically on prequential MSE without 3.5σ Zero privilege.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct CompositeUsageHead {
    pub(super) dir: IntervalStat,
    pub(super) full_mse: IntervalStat,
    pub(super) sign_mse: IntervalStat,
    pub(super) cal_mse: IntervalStat,
    pub(super) s_ed: f64,
    pub(super) s_dd: f64,
    #[serde(default)]
    pub(super) w2_ema_real: f64,
    #[serde(default)]
    pub(super) w2_ema_floor: f64,
    #[serde(default)]
    pub(super) preq_lo_full: f64,
    #[serde(default)]
    pub(super) preq_lo_sign: f64,
    #[serde(default)]
    pub(super) preq_lo_cal: f64,
    #[serde(default)]
    pub(super) preq_obs_full: f64,
    #[serde(default)]
    pub(super) preq_obs_sign: f64,
    #[serde(default)]
    pub(super) preq_obs_cal: f64,
    #[serde(default)]
    pub(super) preq_n: f64,
    #[serde(default)]
    pub(super) preq_w2_real: f64,
    #[serde(default)]
    pub(super) preq_w2_floor: f64,
    #[serde(default)]
    pub(super) cens_rate_ema: f64,
    pub(super) n_obs: u64,
}

impl CompositeUsageHead {
    pub(super) fn new() -> Self {
        Self {
            dir: IntervalStat::new(),
            full_mse: IntervalStat::new(),
            sign_mse: IntervalStat::new(),
            cal_mse: IntervalStat::new(),
            s_ed: 0.0,
            s_dd: 0.0,
            w2_ema_real: 1.0,
            w2_ema_floor: 1.0,
            preq_lo_full: 0.0,
            preq_lo_sign: 0.0,
            preq_lo_cal: 0.0,
            preq_obs_full: 0.0,
            preq_obs_sign: 0.0,
            preq_obs_cal: 0.0,
            preq_n: 0.0,
            preq_w2_real: 0.0,
            preq_w2_floor: 0.0,
            cens_rate_ema: 0.0,
            n_obs: 0,
        }
    }

    /// Empirical-Bayes IPW-scaled ridge estimate `s_ed / (s_dd + max(w2_real, w2_floor, 1))`:
    /// unit canonical prior `tau^2 = 1` gives an exact AM-GM variance bound on Null for ANY `E[w^2]`.
    pub(super) fn lambda_hat(&self) -> f64 {
        if self.n_obs < 16 {
            return 0.0;
        }
        let ridge = self.w2_ema_real.max(self.w2_ema_floor).max(1.0);
        (self.s_ed / (self.s_dd + ridge)).clamp(-4.0, 4.0)
    }

    /// Unified interval update over `G(lambda) = 2 * lambda * A - lambda^2 * B` given
    /// `[a_lo, a_hi]` (in canonical variance units), matched-weight `b_val` for `G(lambda)`,
    /// and Rao-Blackwellized `b_den` for the positive `s_dd` denominator.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn observe_ab(
        &mut self,
        a_lo: f64,
        a_hi: f64,
        b_val: f64,
        b_den: f64,
        w2_real: f64,
        w2_floor: f64,
        censored: bool,
    ) {
        if !a_lo.is_finite()
            || !a_hi.is_finite()
            || !b_val.is_finite()
            || !b_den.is_finite()
            || !w2_real.is_finite()
            || !w2_floor.is_finite()
        {
            return;
        }
        let wr = w2_real.clamp(0.0, 1e6);
        let wf = w2_floor.clamp(1.0, 1e6);
        let lam_pre = self.lambda_hat();
        let sgn_pre = if lam_pre > 0.0 {
            1.0
        } else if lam_pre < 0.0 {
            -1.0
        } else {
            0.0
        };
        let ready_blk = self.n_obs >= 32;
        let ready_preq = self.n_obs >= 16;

        let eval_g = |lam: f64| -> (f64, f64) {
            let t1 = 2.0 * lam * a_lo - lam * lam * b_val;
            let t2 = 2.0 * lam * a_hi - lam * lam * b_val;
            (t1.min(t2), t1.max(t2))
        };
        let (f_lo, f_hi) = eval_g(1.0);
        let (s_lo, s_hi) = eval_g(sgn_pre);
        let (c_lo, c_hi) = eval_g(lam_pre);

        self.dir
            .observe(a_lo, a_hi, wr, wf, ready_blk, COMPOSITE_BLOCK_RHO);
        self.full_mse
            .observe(f_lo, f_hi, wr, wf, ready_blk, COMPOSITE_BLOCK_RHO);
        self.sign_mse
            .observe(s_lo, s_hi, wr, wf, ready_blk, COMPOSITE_BLOCK_RHO);
        self.cal_mse
            .observe(c_lo, c_hi, wr, wf, ready_blk, COMPOSITE_BLOCK_RHO);

        // Prequential decision scores: `preq_lo` tracks exact conservative lower bound under
        // ongoing zero-coverage; `preq_obs` decays cleanly toward 0 while blind (zero fake negative
        // pollution, zero stale pre-pause sign prejudice when exploration resumes).
        self.preq_lo_full = COMPOSITE_LAMBDA_DECAY * self.preq_lo_full + f_lo;
        self.preq_obs_full =
            COMPOSITE_LAMBDA_DECAY * self.preq_obs_full + if censored { 0.0 } else { f_lo };
        if ready_preq {
            self.preq_lo_sign = COMPOSITE_LAMBDA_DECAY * self.preq_lo_sign + s_lo;
            self.preq_lo_cal = COMPOSITE_LAMBDA_DECAY * self.preq_lo_cal + c_lo;
            self.preq_obs_sign =
                COMPOSITE_LAMBDA_DECAY * self.preq_obs_sign + if censored { 0.0 } else { s_lo };
            self.preq_obs_cal =
                COMPOSITE_LAMBDA_DECAY * self.preq_obs_cal + if censored { 0.0 } else { c_lo };
        }
        self.cens_rate_ema = 0.92 * self.cens_rate_ema + if censored { 0.08 } else { 0.0 };

        if censored {
            self.preq_n *= COMPOSITE_LAMBDA_DECAY;
            self.preq_w2_real *= COMPOSITE_LAMBDA_DECAY;
            self.preq_w2_floor *= COMPOSITE_LAMBDA_DECAY;
            self.s_ed *= COMPOSITE_LAMBDA_DECAY;
            self.s_dd *= COMPOSITE_LAMBDA_DECAY;
        } else {
            self.preq_n = COMPOSITE_LAMBDA_DECAY * self.preq_n + 1.0;
            self.preq_w2_real = COMPOSITE_LAMBDA_DECAY * self.preq_w2_real + wr;
            self.preq_w2_floor = COMPOSITE_LAMBDA_DECAY * self.preq_w2_floor + wf;
            self.s_ed = COMPOSITE_LAMBDA_DECAY * self.s_ed + a_lo / CANON_VAR;
            self.s_dd = COMPOSITE_LAMBDA_DECAY * self.s_dd + b_den / CANON_VAR;
            self.w2_ema_real = 0.95 * self.w2_ema_real + 0.05 * wr;
            self.w2_ema_floor = (0.95 * self.w2_ema_floor + 0.05 * wf).max(1.0);
        }
        self.n_obs += 1;
    }

    /// Strict upper-bound refutation (`G_hi < 0`): missing exploration produces `G_lo < 0 < G_hi`,
    /// which remains honestly UNKNOWN and NEVER falsely refutes valid underlying structure!
    pub(super) fn is_refuted(&self, policy: CompositePolicy) -> bool {
        let dir_pos_ok = self.dir.certifies_positive(
            COMPOSITE_MIN_BLOCKS,
            COMPOSITE_MIN_ESS_BLOCKS,
            COMPOSITE_DIR_MIN_GAIN,
            ACTIVATE_T_STAT,
        );
        let dir_neg_ok = self.dir.refutes_negative(
            COMPOSITE_MIN_BLOCKS,
            COMPOSITE_MIN_ESS_BLOCKS,
            COMPOSITE_DIR_MIN_GAIN,
            ACTIVATE_T_STAT,
        );
        let full_hi_neg = self
            .full_mse
            .refutes_negative(16, 14.0, 0.005, ACTIVATE_T_STAT);
        let sign_ok = self.sign_mse.certifies_positive(
            COMPOSITE_MIN_BLOCKS,
            COMPOSITE_MIN_ESS_BLOCKS,
            COMPOSITE_MSE_MIN_GAIN,
            ACTIVATE_T_STAT,
        );
        let cal_ok = self.cal_mse.certifies_positive(
            COMPOSITE_MIN_BLOCKS,
            COMPOSITE_MIN_ESS_BLOCKS,
            COMPOSITE_MSE_MIN_GAIN,
            ACTIVATE_T_STAT,
        );
        let cal_hi_neg = self
            .cal_mse
            .refutes_negative(16, 14.0, 0.005, ACTIVATE_T_STAT);
        match policy {
            CompositePolicy::BinaryFull | CompositePolicy::NonNegContinuous => {
                dir_neg_ok || (full_hi_neg && !dir_pos_ok)
            }
            CompositePolicy::SignedContinuous
            | CompositePolicy::Combined
            | CompositePolicy::Compete
            | CompositePolicy::Decision => {
                full_hi_neg && cal_hi_neg && !dir_pos_ok && !(dir_neg_ok && (cal_ok || sign_ok))
            }
        }
    }

    /// Risk-minimizing rational action selection over `{Zero, Raw (+1), SignOnly (±1), Continuous}`
    /// using symmetric decaying prequential MSE (NO 3.5-sigma privilege for `Zero`).
    pub(super) fn select_decision_winner(&self) -> (CompositeWinner, f64) {
        let w2_eff = self.preq_w2_real.max(self.preq_w2_floor);
        let preq_ess = if w2_eff > 1e-12 {
            (self.preq_n * self.preq_n) / w2_eff
        } else {
            0.0
        };
        if preq_ess < 16.0 {
            return (CompositeWinner::Zero, 0.0);
        }
        let use_lo = self.cens_rate_ema > 0.005;
        let (s_full, s_sign, s_cal) = if use_lo {
            (self.preq_lo_full, self.preq_lo_sign, self.preq_lo_cal)
        } else {
            (self.preq_obs_full, self.preq_obs_sign, self.preq_obs_cal)
        };
        let lam = self.lambda_hat();
        let sgn = if lam > 0.0 {
            1.0
        } else if lam < 0.0 {
            -1.0
        } else {
            0.0
        };
        let mut best = (CompositeWinner::Zero, 0.0f64, 0.0f64);
        if s_full > best.2 {
            best = (CompositeWinner::Raw, 1.0, s_full);
        }
        if self.n_obs >= 16 && sgn != 0.0 && s_sign > best.2 {
            best = (CompositeWinner::SignOnly, sgn, s_sign);
        }
        if self.n_obs >= 16 && lam != 0.0 && s_cal > best.2 {
            best = (CompositeWinner::Continuous, lam, s_cal);
        }
        (best.0, best.1)
    }

    /// Strict lower-bound epistemic selection (`G_lo > 0`): every certified usage mode must pass
    /// its OWN prospective MSE lower-bound significance test (no direction-only bypass).
    pub(super) fn select_winner(&self, policy: CompositePolicy) -> (CompositeWinner, f64) {
        let lam = self.lambda_hat();
        let dir_pos_ok = self.dir.certifies_positive(
            COMPOSITE_MIN_BLOCKS,
            COMPOSITE_MIN_ESS_BLOCKS,
            COMPOSITE_DIR_MIN_GAIN,
            ACTIVATE_T_STAT,
        );
        let dir_neg_ok = self.dir.refutes_negative(
            COMPOSITE_MIN_BLOCKS,
            COMPOSITE_MIN_ESS_BLOCKS,
            COMPOSITE_DIR_MIN_GAIN,
            ACTIVATE_T_STAT,
        );
        let full_ok = self.full_mse.certifies_positive(
            COMPOSITE_MIN_BLOCKS,
            COMPOSITE_MIN_ESS_BLOCKS,
            COMPOSITE_MSE_MIN_GAIN,
            ACTIVATE_T_STAT,
        );
        let sign_ok = self.sign_mse.certifies_positive(
            COMPOSITE_MIN_BLOCKS,
            COMPOSITE_MIN_ESS_BLOCKS,
            COMPOSITE_MSE_MIN_GAIN,
            ACTIVATE_T_STAT,
        );
        let cal_ok = self.cal_mse.certifies_positive(
            COMPOSITE_MIN_BLOCKS,
            COMPOSITE_MIN_ESS_BLOCKS,
            COMPOSITE_MSE_MIN_GAIN,
            ACTIVATE_T_STAT,
        );
        match policy {
            CompositePolicy::BinaryFull => {
                if full_ok {
                    (CompositeWinner::Raw, 1.0)
                } else {
                    (CompositeWinner::Zero, 0.0)
                }
            }
            CompositePolicy::NonNegContinuous => {
                if lam > 0.0 && cal_ok {
                    (CompositeWinner::Continuous, lam)
                } else {
                    (CompositeWinner::Zero, 0.0)
                }
            }
            CompositePolicy::SignedContinuous => {
                if cal_ok {
                    (CompositeWinner::Continuous, lam)
                } else {
                    (CompositeWinner::Zero, 0.0)
                }
            }
            CompositePolicy::Combined => {
                if (dir_pos_ok && lam > 0.0 && cal_ok) || (dir_neg_ok && lam < 0.0 && cal_ok) {
                    (CompositeWinner::Continuous, lam)
                } else {
                    (CompositeWinner::Zero, 0.0)
                }
            }
            CompositePolicy::Compete => {
                let sgn = if lam > 0.0 {
                    1.0
                } else if lam < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let mut best = (CompositeWinner::Zero, 0.0f64, 0.0f64);
                if !dir_neg_ok && full_ok && self.full_mse.lo.gain_mean() > best.2 {
                    best = (CompositeWinner::Raw, 1.0, self.full_mse.lo.gain_mean());
                }
                if sgn != 0.0
                    && sign_ok
                    && (sgn > 0.0 || dir_neg_ok)
                    && self.sign_mse.lo.gain_mean() > best.2
                {
                    best = (CompositeWinner::SignOnly, sgn, self.sign_mse.lo.gain_mean());
                }
                if lam != 0.0
                    && cal_ok
                    && (lam > 0.0 || dir_neg_ok)
                    && self.cal_mse.lo.gain_mean() > best.2
                {
                    best = (
                        CompositeWinner::Continuous,
                        lam,
                        self.cal_mse.lo.gain_mean(),
                    );
                }
                (best.0, best.1)
            }
            CompositePolicy::Decision => self.select_decision_winner(),
        }
    }

    pub(super) fn effective_lambda(&self, policy: CompositePolicy) -> f64 {
        self.select_winner(policy).1
    }

    pub(super) fn snapshot(&self, policy: CompositePolicy) -> CompositeCreditSnap {
        let (winner, effective_lambda) = self.select_winner(policy);
        let (decision_winner, decision_lambda) = self.select_decision_winner();
        let (cert_w, _) = self.select_winner(CompositePolicy::Compete);
        CompositeCreditSnap {
            n_obs: self.n_obs,
            lambda_hat: self.lambda_hat(),
            dir_pos_t: self.dir.lo.t_stat(),
            dir_neg_t: -self.dir.hi.t_stat(),
            dir_pos_passed: self.dir.certifies_positive(
                COMPOSITE_MIN_BLOCKS,
                COMPOSITE_MIN_ESS_BLOCKS,
                COMPOSITE_DIR_MIN_GAIN,
                ACTIVATE_T_STAT,
            ),
            dir_neg_passed: self.dir.refutes_negative(
                COMPOSITE_MIN_BLOCKS,
                COMPOSITE_MIN_ESS_BLOCKS,
                COMPOSITE_DIR_MIN_GAIN,
                ACTIVATE_T_STAT,
            ),
            full_mse_mean: self.full_mse.lo.gain_mean(),
            full_mse_hi: self.full_mse.hi.gain_mean(),
            full_passed: self.full_mse.certifies_positive(
                COMPOSITE_MIN_BLOCKS,
                COMPOSITE_MIN_ESS_BLOCKS,
                COMPOSITE_MSE_MIN_GAIN,
                ACTIVATE_T_STAT,
            ),
            sign_mse_mean: self.sign_mse.lo.gain_mean(),
            sign_passed: self.sign_mse.certifies_positive(
                COMPOSITE_MIN_BLOCKS,
                COMPOSITE_MIN_ESS_BLOCKS,
                COMPOSITE_MSE_MIN_GAIN,
                ACTIVATE_T_STAT,
            ),
            cal_mse_mean: self.cal_mse.lo.gain_mean(),
            cal_mse_hi: self.cal_mse.hi.gain_mean(),
            cal_passed: self.cal_mse.certifies_positive(
                COMPOSITE_MIN_BLOCKS,
                COMPOSITE_MIN_ESS_BLOCKS,
                COMPOSITE_MSE_MIN_GAIN,
                ACTIVATE_T_STAT,
            ),
            certified: cert_w != CompositeWinner::Zero,
            refuted: self.is_refuted(policy),
            winner,
            effective_lambda,
            decision_winner,
            decision_lambda,
        }
    }
}

impl UnifiedModel {
    pub(super) fn prefer_latent_rollout(&self) -> bool {
        self.arbiter_n >= 8 && self.arbiter_adv_ema > 1e-4
    }

    pub(super) fn predict_next_active_states(
        &self,
        states: &[(u64, f64)],
        act: usize,
    ) -> Vec<(u64, f64)> {
        let Some(heads) = self.state_core.get(act) else {
            return states.to_vec();
        };
        let phi = self.linear_features(states);
        self.active_ids
            .iter()
            .zip(heads.iter())
            .map(|(&aid, h)| (aid, h.predict(&phi).clamp(-1.0, 1.0)))
            .collect()
    }

    /// Compute frozen 2-step `Latent` observation predictions `y_hat_{t+2}(a0, a1, d)` for all
    /// `(a0, a1)` pairs from origin `states` (read-only).
    pub(super) fn predict_two_step_latent_matrix(
        &self,
        states: &[(u64, f64)],
    ) -> Option<Vec<Vec<Vec<f64>>>> {
        let act_dim = self.cfg.act_dim;
        let obs_dim = self.cfg.obs_dim;
        if !self.cfg.predict_obs
            || obs_dim == 0
            || act_dim == 0
            || self.obs_core.len() != act_dim
            || self.state_core.len() != act_dim
        {
            return None;
        }
        let mut mat = Vec::with_capacity(act_dim);
        for a0 in 0..act_dim {
            let s1 = self.predict_next_active_states(states, a0);
            let mut row = Vec::with_capacity(act_dim);
            for a1 in 0..act_dim {
                row.push(
                    self.query_next_obs_from(&s1, a1)
                        .unwrap_or_else(|| vec![0.0; obs_dim]),
                );
            }
            mat.push(row);
        }
        Some(mat)
    }

    pub(super) fn reset_multistep_trackers(&mut self) {
        self.active_epoch += 1;
        self.arbiter_adv_ema = 0.0;
        self.arbiter_n = 0;
        for row in &mut self.composite_heads {
            for h in row {
                *h = CompositeUsageHead::new();
            }
        }
    }

    /// Per-channel structural-change isolation: advances `active_epoch` and resets arbiter,
    /// while wiping `composite_heads[d]` ONLY for channels whose active 1-step/2-step graph
    /// actually changed (`dirty_channels[d] == true`). Preserves unaffected channels verbatim.
    pub(super) fn reset_composite_channels(&mut self, dirty_channels: &[bool]) {
        self.active_epoch += 1;
        self.arbiter_adv_ema = 0.0;
        self.arbiter_n = 0;
        for (d, row) in self.composite_heads.iter_mut().enumerate() {
            if dirty_channels.get(d).copied().unwrap_or(true) {
                for h in row {
                    *h = CompositeUsageHead::new();
                }
            }
        }
    }

    pub(super) fn scale_state_core_column(&mut self, ap: usize, col: usize, factor: f64) {
        let inv_f = 1.0 / factor;
        for row in &mut self.state_core {
            for (j, h) in row.iter_mut().enumerate() {
                h.scale_column(col, factor);
                if j == ap {
                    h.scale_target(inv_f);
                }
            }
        }
    }

    pub(super) fn rebuild_state_core(
        &mut self,
        old_ids: &[u64],
        old_means: &[f64],
        new_ids: &[u64],
    ) {
        if !self.cfg.predict_obs || self.cfg.obs_dim == 0 {
            return;
        }
        let act_dim = self.cfg.act_dim;
        if self.state_core.len() != act_dim {
            self.state_core = (0..act_dim)
                .map(|_| {
                    (0..new_ids.len())
                        .map(|_| LinRls::new(1 + new_ids.len(), LIN_RIDGE))
                        .collect()
                })
                .collect();
            return;
        }
        for row in &mut self.state_core {
            let mut next_row = Vec::with_capacity(new_ids.len());
            for &nid in new_ids {
                if let Some(old_pos) = old_ids.iter().position(|&oid| oid == nid)
                    && let Some(old_h) = row.get(old_pos)
                {
                    next_row.push(old_h.rebuild_preserving(old_ids, old_means, new_ids, &[]));
                } else {
                    next_row.push(LinRls::new(1 + new_ids.len(), LIN_RIDGE));
                }
            }
            *row = next_row;
        }
    }
}

impl UnifiedDynAgent {
    /// Advance & settle the strict origin-frozen, version-locked, action-only `ObsFed` vs `Latent`
    /// arbiter (P0-A: uses ONLY `tk.frozen_snap` and `tk.s_obs_origin`, NEVER live `self.model`).
    pub(super) fn step_rollout_arbiter(&mut self, act: usize, next_obs: &[f64], learn: bool) {
        let Some(mut tk) = self.arbiter_ticket.take() else {
            return;
        };
        if tk.epoch != self.model.active_epoch || self.model.active_ids.is_empty() {
            return;
        }
        let pred_of = tk.frozen_snap.step_obsfed(&mut tk.obsfed_rt, act);
        let pred_lat = tk.frozen_snap.step_latent(&mut tk.latent_states, act);
        tk.k += 1;

        let valid_cnt = tk.s_obs_origin.iter().filter(|x| x.is_some()).count();
        if tk.k >= 2
            && valid_cnt > 0
            && let (Some(po), Some(pl)) = (pred_of.as_ref(), pred_lat.as_ref())
        {
            let inv_cnt = 1.0 / (valid_cnt as f64);
            let mut l_of = 0.0;
            let mut l_lat = 0.0;
            for (d, &yo) in next_obs.iter().take(self.model.cfg.obs_dim).enumerate() {
                if let Some(so) = tk.s_obs_origin.get(d).copied().flatten() {
                    l_of += CANON_VAR * ((yo - po[d]).powi(2) / so) * inv_cnt;
                    l_lat += CANON_VAR * ((yo - pl[d]).powi(2) / so) * inv_cnt;
                }
            }
            tk.err_obsfed += l_of.min(25.0);
            tk.err_latent += l_lat.min(25.0);
        }

        if tk.k >= H_ARBITER {
            if learn {
                let diff =
                    ((tk.err_obsfed - tk.err_latent) / ((H_ARBITER - 1) as f64)).clamp(-5.0, 5.0);
                self.model.arbiter_n += 1;
                let lr = (1.0 / (self.model.arbiter_n as f64)).max(0.05);
                self.model.arbiter_adv_ema += lr * (diff - self.model.arbiter_adv_ema);
            }
        } else {
            self.arbiter_ticket = Some(tk);
        }
    }

    pub(super) fn maybe_spawn_arbiter_ticket(&mut self) {
        if self.arbiter_ticket.is_some()
            || !self.model.cfg.predict_obs
            || self.model.cfg.obs_dim == 0
            || self.model.active_ids.is_empty()
        {
            return;
        }
        let obs_dim = self.model.cfg.obs_dim;
        let s_obs_origin: Vec<Option<f64>> = (0..obs_dim)
            .map(|d| {
                if self.model.obs_var_n[d] >= 2 && self.model.obs_var_ema[d] > 1e-16 {
                    Some(self.model.obs_var_ema[d])
                } else {
                    None
                }
            })
            .collect();
        let latent_states: Vec<(u64, f64)> = self
            .model
            .active_ids
            .iter()
            .map(|&aid| (aid, lookup_state(&self.rt.states, aid)))
            .collect();
        self.arbiter_ticket = Some(ArbiterTicket {
            epoch: self.model.active_epoch,
            k: 0,
            frozen_snap: FrozenRolloutSnap::from_model(&self.model),
            s_obs_origin,
            obsfed_rt: self.rt.clone(),
            latent_states,
            err_obsfed: 0.0,
            err_latent: 0.0,
        });
    }

    /// Settle a pending committed 2-step `CompositeTicket` per usage mode `(d, a1*)`:
    /// - Unified origin baseline `e = y - mean_by_a1[a1*][d]` (`Deploy == Validate`),
    /// - Exact unclamped HT indicator `W_{a1*} = w0 * 1[act == a1*] / p_{a1*}` with Rao-Blackwellized
    ///   `B = w0 * D^2 / s0` and exact joint second moment `w2_real = w0^2 / p_{a1*}` when `p_{a1*} >= 1e-6`,
    /// - Exact analytical Manski interval `[A_lo, A_hi]` from empirical observed range `[obs_min, obs_max]`
    ///   whenever usage mode `a1*` hits true zero coverage (`p_{a1*} < 1e-6`),
    /// or spawn a fresh ticket ONLY if origin-time step-1 positivity holds (`F_t`-measurable).
    pub(super) fn step_composite_audit(
        &mut self,
        states_before: &[(u64, f64)],
        act: usize,
        next_obs: &[f64],
        s_obs_pre: &[Option<f64>],
        action_probs: Option<&[f64]>,
        learn: bool,
    ) {
        let obs_dim = self.model.cfg.obs_dim;
        let act_dim = self.model.cfg.act_dim;
        if !self.model.cfg.predict_obs
            || obs_dim == 0
            || act_dim < 2
            || self.model.active_ids.is_empty()
        {
            self.composite_ticket = None;
            return;
        }

        if let Some(tk) = self.composite_ticket.take() {
            if tk.epoch == self.model.active_epoch
                && learn
                && act < tk.pred_by_a1.len()
                && self.model.composite_heads.len() == obs_dim
            {
                let valid_step2 = match action_probs {
                    None => Some(vec![1.0 / (act_dim as f64); act_dim]),
                    Some(ps)
                        if ps.len() == act_dim
                            && ps
                                .iter()
                                .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p))
                            && (ps.iter().sum::<f64>() - 1.0).abs() <= 1e-4 =>
                    {
                        Some(ps.to_vec())
                    }
                    Some(_) => None,
                };
                for (d, &yo) in next_obs.iter().take(obs_dim).enumerate() {
                    let Some(so) = tk.s_obs_origin.get(d).copied().flatten() else {
                        continue;
                    };
                    let std_d = so.sqrt();
                    let bounds_d = tk.obs_bounds_origin.get(d).copied().flatten();
                    for a1_star in 0..act_dim {
                        if a1_star >= self.model.composite_heads[d].len() {
                            continue;
                        }
                        let mean_d = tk.mean_by_a1[a1_star][d];
                        let d_val = tk.pred_by_a1[a1_star][d] - mean_d;
                        // Strictly `F_t`-measurable contrast check for usage mode `(d, a1*)`:
                        if (d_val * d_val) / so <= 1e-8 {
                            continue;
                        }
                        let b_rb = tk.first_ipw_w * (CANON_VAR * d_val * d_val / so);
                        let p_a1 = valid_step2
                            .as_ref()
                            .and_then(|ps| ps.get(a1_star).copied())
                            .unwrap_or(0.0);
                        if p_a1 >= STEP2_IPW_MIN_PROB {
                            let w1_sq = 1.0 / p_a1;
                            let w2_real = tk.first_ipw_w * tk.first_ipw_w * w1_sq;
                            let w2_floor = tk.first_w2 * w1_sq;
                            // Keep identical HT indicator weight `W = w0 * 1[act == a1*] / p_{a1*}`
                            // on BOTH `A` and `B` inside `2*lam*A - lam^2*B` to preserve exact
                            // within-arm cancellation (avoiding 4x-16x cross-arm indicator variance!),
                            // while passing `b_rb` for the positive denominator `s_dd`.
                            let (a_val, b_ht) = if act == a1_star {
                                let w = tk.first_ipw_w / p_a1;
                                (
                                    w * (CANON_VAR * (yo - mean_d) * d_val / so),
                                    w * (CANON_VAR * d_val * d_val / so),
                                )
                            } else {
                                (0.0, 0.0)
                            };
                            self.model.composite_heads[d][a1_star]
                                .observe_ab(a_val, a_val, b_ht, b_rb, w2_real, w2_floor, false);
                        } else {
                            let (e_min, e_max) = match bounds_d {
                                Some((y_min, y_max)) => (
                                    (y_min - mean_d).min(-2.0 * std_d),
                                    (y_max - mean_d).max(2.0 * std_d),
                                ),
                                None => (-4.0 * std_d, 4.0 * std_d),
                            };
                            let p1 = d_val * e_min;
                            let p2 = d_val * e_max;
                            let a_lo = tk.first_ipw_w * (CANON_VAR * p1.min(p2) / so);
                            let a_hi = tk.first_ipw_w * (CANON_VAR * p1.max(p2) / so);
                            let w2_real = tk.first_ipw_w * tk.first_ipw_w;
                            let w2_floor = tk.first_w2;
                            self.model.composite_heads[d][a1_star]
                                .observe_ab(a_lo, a_hi, b_rb, b_rb, w2_real, w2_floor, true);
                        }
                    }
                }
            }
            return;
        }

        let Some((w0, w0_sq)) = policy_ipw_and_w2(action_probs, act, act_dim, ORIGIN_IPW_MIN_PROB)
        else {
            return;
        };
        let Some(mat) = self.model.predict_two_step_latent_matrix(states_before) else {
            return;
        };
        let inv_a = 1.0 / (act_dim as f64);
        let mut mean_by_a1 = vec![vec![0.0; obs_dim]; act_dim];
        for row in &mat {
            for a1 in 0..act_dim {
                for d in 0..obs_dim {
                    mean_by_a1[a1][d] += row[a1][d] * inv_a;
                }
            }
        }
        self.composite_ticket = Some(CompositeTicket {
            epoch: self.model.active_epoch,
            first_ipw_w: w0,
            first_w2: w0_sq,
            pred_by_a1: mat[act].clone(),
            mean_by_a1,
            s_obs_origin: s_obs_pre.to_vec(),
            obs_bounds_origin: self.model.obs_bounds.clone(),
        });
    }

    /// Audit inactive and internally-promoted units predicting externally-grounded active targets'
    /// generalized innovations `innov_j(t+1) = (x_j(t+1) - rho_j * x_j(t)) / (1 - rho_j)` where
    /// `rho_j = prod(1 - r_{j,s})`.
    /// Scopes compositional refutation strictly to the channels predicted by each target unit
    /// (preventing cross-channel refutation bleed onto unrelated knowledge).
    pub(super) fn audit_grounded_innovations(
        &mut self,
        states_before: &[(u64, f64)],
        direct_carry: &[(u64, f64)],
        x_perp_by_unit: &[f64],
        act: usize,
    ) -> (Vec<bool>, Vec<bool>) {
        let n_units = self.model.units.len();
        let mut promo_flags = vec![false; n_units];
        let mut stay_flags = vec![false; n_units];
        let act_dim = self.model.cfg.act_dim;
        if !self.model.cfg.predict_obs
            || !self.model.cfg.enable_latent_discovery
            || self.model.active_ids.is_empty()
        {
            return (promo_flags, stay_flags);
        }

        // 1. Collect generalized innovations ONLY for active, externally-grounded targets whose
        //    effective gate write fraction `1 - rho_j >= 1e-4` (skipping closed gates safely),
        //    and compute per-target channel-scoped refutation status: a channel is structurally
        //    refuted ONLY if at least one evaluated usage mode is refuted (`hi < 0`) AND EVERY
        //    evaluated usage mode on that channel is refuted!
        let policy = self.model.cfg.composite_policy;
        let ch_refuted: Vec<bool> = self
            .model
            .composite_heads
            .iter()
            .map(|row| {
                let mut eval_cnt = 0usize;
                let mut ref_cnt = 0usize;
                for h in row {
                    if h.n_obs >= 32 {
                        eval_cnt += 1;
                        if h.is_refuted(policy) {
                            ref_cnt += 1;
                        }
                    }
                }
                eval_cnt > 0 && ref_cnt == eval_cnt
            })
            .collect();

        let mut target_innovs: Vec<(u64, f64, f64, f64, bool)> = Vec::new();
        let mut target_refuted: Vec<(u64, bool)> = Vec::new();
        for u in &mut self.model.units {
            if u.c <= 0.0 || !u.ext_grounded {
                continue;
            }
            // Target `u` is refuted ONLY if it predicts at least one obs channel AND every channel
            // it externally predicts is refuted (never affected by unrelated channels!).
            let mut pred_chs = 0usize;
            let mut refuted_chs = 0usize;
            for (d, st_d) in u.obs_stat.iter().enumerate() {
                if st_d.gain_mean() > 0.5 * ACTIVATE_MIN_GAIN && st_d.t_stat() >= 1.5 {
                    pred_chs += 1;
                    if ch_refuted.get(d).copied().unwrap_or(false) {
                        refuted_chs += 1;
                    }
                }
            }
            target_refuted.push((u.id, pred_chs > 0 && refuted_chs == pred_chs));

            let rho = lookup_state(direct_carry, u.id).clamp(0.0, 1.0);
            let write_frac = 1.0 - rho;
            if write_frac < 1e-4 {
                continue;
            }
            let x0 = lookup_state(states_before, u.id);
            let x1 = lookup_state(&self.rt.states, u.id);
            let innov_raw = ((x1 - rho * x0) / write_frac).clamp(-4.0, 4.0);
            let mean_pre = u.innov_mean;
            let var_pre = u.innov_var;
            let ready = u.innov_n >= 16 && var_pre >= 1e-6;
            target_innovs.push((u.id, innov_raw, mean_pre, var_pre, ready));

            // Strictly post-snapshot update of innovation mean & variance
            u.innov_n += 1;
            let b_in = (1.0 / (u.innov_n as f64)).max(0.01);
            let d_in = innov_raw - u.innov_mean;
            u.innov_mean += b_in * d_in;
            u.innov_var =
                ((1.0 - b_in) * u.innov_var + b_in * d_in * (innov_raw - u.innov_mean)).max(0.0);
        }

        let grounded_ids: Vec<u64> = self
            .model
            .units
            .iter()
            .filter(|u| u.c > 0.0 && u.ext_grounded)
            .map(|u| u.id)
            .collect();

        // 2. Audit inactive units (using `x_perp`) AND internally-promoted active units
        //    (`c > 0 && !ext_grounded`, using `xc`) onto each externally-grounded target's innovation.
        let cur_step = self.model.step;
        let base_grace = self.model.cfg.grace_steps.max(256);
        for (idx, u) in self.model.units.iter_mut().enumerate() {
            u.state_trials
                .retain(|st| st.target_id != u.id && grounded_ids.contains(&st.target_id));
            if u.c > 0.0 && u.ext_grounded {
                continue;
            }
            let x_feat = if u.c > 0.0 {
                lookup_state(states_before, u.id) - u.x_mean
            } else {
                x_perp_by_unit[idx]
            };
            let feat_var = if u.c > 0.0 { u.x_var } else { u.x_perp_var };
            let perp_ok = u.c > 0.0
                || (u.x_var >= MIN_X_VAR && u.x_perp_var >= 0.01 * u.x_var.max(MIN_X_VAR));
            let mut any_passed = false;
            let mut any_unrefuted_stay = false;
            for &(tid, innov_raw, mean_pre, var_pre, ready) in &target_innovs {
                if tid == u.id {
                    continue;
                }
                let st = if let Some(pos) = u.state_trials.iter().position(|s| s.target_id == tid) {
                    &mut u.state_trials[pos]
                } else {
                    u.state_trials.push(StateTrial::new(tid, act_dim));
                    u.state_trials.last_mut().unwrap()
                };
                let tid_refuted = target_refuted
                    .iter()
                    .find(|(id, _)| *id == tid)
                    .is_some_and(|(_, r)| *r);
                // If an active internally-promoted unit's target is refuted on real external outcomes,
                // reset its trial evidence and apply bounded exponential backoff so it demotes cleanly
                // without immediately thrashing `active_ids` on the next step (still retryable later).
                if u.c > 0.0 && !u.ext_grounded && tid_refuted {
                    st.stat = BlockStat::new();
                    st.refutations = st.refutations.saturating_add(1);
                    let mult = 1u64 << st.refutations.min(4);
                    st.cooldown_until = cur_step.saturating_add(base_grace.saturating_mul(mult));
                    continue;
                }
                let y_c = innov_raw - mean_pre;
                let eligible = !tid_refuted && cur_step >= st.cooldown_until;
                if ready && perp_ok && st.n[act] >= 16 && eligible {
                    let pred = st.w[act] * x_feat;
                    let g =
                        (CANON_VAR * (y_c * y_c - (y_c - pred).powi(2)) / var_pre).clamp(-1.0, 1.0);
                    st.stat.observe_with_rho(g, true, CAND_BLOCK_RHO);
                    let min_t = cornish_fisher_t(ACTIVATE_T_STAT, st.stat.eff_df());
                    if st.stat.blocks() >= ACTIVATE_EVAL_BLOCKS
                        && st.stat.gain_mean() > STATE_MIN_GAIN
                        && st.stat.t_stat() >= min_t
                    {
                        any_passed = true;
                    }
                    if st.stat.gain_mean() > 0.5 * STATE_MIN_GAIN && st.stat.t_stat() >= 1.5 {
                        any_unrefuted_stay = true;
                    }
                }
                if ready || u.age >= 2 {
                    st.sxx[act] = TRIAL_RLS_LAMBDA * st.sxx[act] + x_feat * x_feat;
                    let lr = 1.0 / (st.sxx[act] + 8.0 * feat_var.max(1e-4));
                    st.w[act] =
                        (st.w[act] + lr * (y_c - st.w[act] * x_feat) * x_feat).clamp(-1e4, 1e4);
                    st.n[act] += 1;
                }
            }
            if u.c == 0.0 && any_passed {
                promo_flags[idx] = true;
            }
            if u.c > 0.0 && !u.ext_grounded && any_unrefuted_stay {
                stay_flags[idx] = true;
            }
        }
        (promo_flags, stay_flags)
    }

    /// Read-only inspection of the pending arbiter ticket's `(obsfed_states, latent_states)`
    /// for causal fork-invariance verification (P0-A).
    #[cfg(test)]
    pub(super) fn arbiter_branch_states(&self) -> Option<(Vec<(u64, f64)>, Vec<(u64, f64)>)> {
        self.arbiter_ticket
            .as_ref()
            .map(|tk| (tk.obsfed_rt.states.clone(), tk.latent_states.clone()))
    }
}
