//! Stage 12.8 Credit Self-Calibration & Verification Economics (`CreditCalibrator`).
//!
//! Composes TWO native `UnifiedDynAgent` (`act_dim = 1`, `gamma = 0.0`,
//! `enable_action_value = false`) instances over the exact same bounded gated
//! bilinear dynamical equation—with ZERO new unit equations and ZERO separate
//! metacognitive learning algorithm:
//!   - `bias_ag`: learns pre-audit signed credit error `eps_hat(h) ~= E[D - G_raw | h]`,
//!     producing self-corrected credit `G_star = G_raw + eps_hat`.
//!   - `vov_ag`: learns price-independent, split-half unbiased gross Value of Verification
//!     `vov_hat(h) ~= E[(a_aud - a_star) * D_eval | h]`, separating epistemic reliability
//!     from verification cost (`verify iff vov_hat > c_ver`, plus any external audit floor).
//!
//! Architectural contracts:
//! 1. Unaudited steps (`step_unaudited`) advance temporal unit states with `learn = false`
//!    and keep `model_bytes()` 100% byte-identical (zero self-reinforcement of unverified credit).
//! 2. Read-only queries (`predict`, `stats`, `conservation_error`, `config`) leave full
//!    serialized state byte-identical.
//! 3. Full `save_bytes`/`load_bytes` preserves mid-run continuation byte-identically.

use serde::{Deserialize, Serialize};

use super::unified::{UnifiedDynAgent, UnifiedDynConfig};

/// Configuration for `CreditCalibrator` (maps directly to two `UnifiedDynConfig`s).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreditCalConfig {
    pub obs_dim: usize,
    pub seed: u64,
    pub max_units: usize,
    pub max_active_units: usize,
    pub substeps: usize,
    pub enable_adaptive_rls: bool,
    pub enable_gating: bool,
}

impl CreditCalConfig {
    pub fn new(obs_dim: usize, seed: u64) -> Self {
        Self {
            obs_dim,
            seed,
            max_units: 24,
            max_active_units: 2,
            substeps: 2,
            enable_adaptive_rls: false,
            enable_gating: false,
        }
    }
}

/// Pre-audit self-calibration estimate for a single candidate credit value `raw_credit`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreditEstimate {
    pub raw_credit: f64,
    pub bias_pred: f64,
    pub corrected_credit: f64,
    pub vov_pred: f64,
}

impl CreditEstimate {
    #[inline]
    pub fn prefers_candidate(self) -> bool {
        self.corrected_credit >= 0.0
    }

    #[inline]
    pub fn should_verify(self, verify_price: f64) -> bool {
        self.vov_pred > verify_price
    }
}

/// Observable split-half paired audit outcome with exact zero winner's curse under null.
///
/// Half 1 determines the audit action `audit_chose_candidate`; strictly independent Half 2
/// evaluates the realized advantage of switching away from the pre-audit choice `a_star`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplitHalfOutcome {
    pub d_full: f64,
    pub audit_chose_candidate: bool,
    pub vov_target: f64,
}

impl SplitHalfOutcome {
    pub fn from_halves(d_half1: f64, d_half2: f64, corrected_credit: f64) -> Self {
        let a_star_cand = corrected_credit >= 0.0;
        let d_full = 0.5 * (d_half1 + d_half2);
        let audit_chose_candidate = if d_half1.abs() <= 1e-12 {
            a_star_cand
        } else {
            d_half1 > 0.0
        };
        let vov_target = match (audit_chose_candidate, a_star_cand) {
            (true, false) => d_half2,
            (false, true) => -d_half2,
            _ => 0.0,
        };
        Self {
            d_full,
            audit_chose_candidate,
            vov_target,
        }
    }
}

/// Read-only diagnostics for `CreditCalibrator`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreditCalStats {
    pub audited_steps: u64,
    pub unaudited_steps: u64,
    pub bias_active_units: usize,
    pub vov_active_units: usize,
    pub max_c_seen: f64,
    pub conservation_error: f64,
}

/// Compositional credit self-calibrator built purely from two native `UnifiedDynAgent(act_dim = 1)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreditCalibrator {
    cfg: CreditCalConfig,
    bias_ag: UnifiedDynAgent,
    vov_ag: UnifiedDynAgent,
    audited_steps: u64,
    unaudited_steps: u64,
}

impl CreditCalibrator {
    pub fn new(cfg: CreditCalConfig) -> Self {
        let mk = |seed: u64| {
            let mut ucfg = UnifiedDynConfig::new(cfg.obs_dim, 1, seed);
            ucfg.substeps = cfg.substeps;
            ucfg.gamma = 0.0;
            ucfg.max_active_units = cfg.max_active_units;
            ucfg.max_units = cfg.max_units;
            ucfg.enable_evolution = cfg.max_units > 0;
            ucfg.enable_action_value = false;
            ucfg.enable_adaptive_rls = cfg.enable_adaptive_rls;
            ucfg.enable_gating = cfg.enable_gating;
            UnifiedDynAgent::new(ucfg)
        };
        let bias_ag = mk(cfg.seed ^ 0x1111_2222);
        let vov_ag = mk(cfg.seed ^ 0x3333_4444);
        Self {
            cfg,
            bias_ag,
            vov_ag,
            audited_steps: 0,
            unaudited_steps: 0,
        }
    }

    pub fn config(&self) -> &CreditCalConfig {
        &self.cfg
    }

    pub fn step_observe(&mut self, obs: &[f64]) {
        self.bias_ag.step_observe(obs, None);
        self.vov_ag.step_observe(obs, None);
    }

    /// Read-only pre-audit self-prediction of credit bias and gross Value of Verification.
    pub fn predict(&self, raw_credit: f64) -> CreditEstimate {
        let bias_pred = self.bias_ag.query_q_values()[0];
        let corrected_credit = raw_credit + bias_pred;
        let vov_pred = self.vov_ag.query_q_values()[0].max(0.0);
        CreditEstimate {
            raw_credit,
            bias_pred,
            corrected_credit,
            vov_pred,
        }
    }

    /// Advance runtime temporal states on an unaudited step with STRICTLY `learn = false`.
    /// Never modifies learned weights, topology, or `model_bytes()`.
    pub fn step_unaudited(&mut self, next_obs: &[f64]) {
        self.bias_ag.step_transition(0, 0.0, next_obs, false, false);
        self.vov_ag.step_transition(0, 0.0, next_obs, false, false);
        self.unaudited_steps += 1;
    }

    /// Update both native predictors from a realized split-half paired audit outcome.
    /// When `learn = false`, advances temporal states identically while keeping `model_bytes()` immutable.
    pub fn step_audited(
        &mut self,
        raw_credit: f64,
        outcome: SplitHalfOutcome,
        next_obs: &[f64],
        learn: bool,
    ) {
        let eps_target = outcome.d_full - raw_credit;
        self.bias_ag
            .step_transition(0, eps_target, next_obs, false, learn);
        self.vov_ag
            .step_transition(0, outcome.vov_target, next_obs, false, learn);
        self.audited_steps += 1;
    }

    pub fn conservation_error(&self) -> f64 {
        self.bias_ag
            .conservation_error()
            .max(self.vov_ag.conservation_error())
    }

    pub fn stats(&self) -> CreditCalStats {
        let bs = self.bias_ag.stats();
        let vs = self.vov_ag.stats();
        CreditCalStats {
            audited_steps: self.audited_steps,
            unaudited_steps: self.unaudited_steps,
            bias_active_units: bs.active_unit_count,
            vov_active_units: vs.active_unit_count,
            max_c_seen: bs.max_c_seen.max(vs.max_c_seen),
            conservation_error: self.conservation_error(),
        }
    }

    /// Learned model parameters only (strictly immutable across `step_unaudited` and `learn = false`).
    pub fn model_bytes(&self) -> Result<Vec<u8>, String> {
        crate::save_bytes(&(
            self.bias_ag.model_bytes()?,
            self.vov_ag.model_bytes()?,
            &self.cfg,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_bytes, save_bytes};

    #[test]
    fn split_half_vov_is_exact_and_unbiased_on_ties() {
        let tie = SplitHalfOutcome::from_halves(0.0, 0.75, 0.25);
        assert!(tie.audit_chose_candidate);
        assert_eq!(tie.vov_target, 0.0);

        let flip_to_ref = SplitHalfOutcome::from_halves(-0.4, -0.2, 0.35);
        assert!(!flip_to_ref.audit_chose_candidate);
        assert!((flip_to_ref.vov_target - 0.2).abs() < 1e-12);
        assert!((flip_to_ref.d_full - (-0.3)).abs() < 1e-12);

        let flip_to_cand = SplitHalfOutcome::from_halves(0.4, 0.3, -0.10);
        assert!(flip_to_cand.audit_chose_candidate);
        assert!((flip_to_cand.vov_target - 0.3).abs() < 1e-12);
    }

    #[test]
    fn calibrator_enforces_readonly_unaudited_and_checkpoint_contracts() {
        let mut cal = CreditCalibrator::new(CreditCalConfig::new(4, 1234));
        cal.step_observe(&[1.0, -1.0, 1.0, -1.0]);
        for t in 0..80usize {
            let obs = [
                if t % 2 == 0 { 1.0 } else { -1.0 },
                if t % 3 == 0 { 1.0 } else { -1.0 },
                1.0,
                -1.0,
            ];
            let out = SplitHalfOutcome::from_halves(-0.3, -0.2, 0.35);
            cal.step_audited(0.35, out, &obs, true);
        }

        // Read-only query immutability
        let full_snap = save_bytes(&cal).unwrap();
        let est = cal.predict(0.35);
        let _ = (est.prefers_candidate(), est.should_verify(0.08));
        let _ = cal.stats();
        assert_eq!(full_snap, save_bytes(&cal).unwrap());

        // Unaudited steps keep model_bytes byte-identical
        let m_snap = cal.model_bytes().unwrap();
        let mut cal_un = cal.clone();
        for t in 0..64usize {
            let obs = [if t % 2 == 0 { -1.0 } else { 1.0 }, 1.0, -1.0, 1.0];
            cal_un.step_unaudited(&obs);
        }
        assert_eq!(m_snap, cal_un.model_bytes().unwrap());
        assert_eq!(cal_un.stats().unaudited_steps, 64);

        // Mid-run save/load byte-exact continuation
        let mut copy: CreditCalibrator = load_bytes(&full_snap).unwrap();
        for t in 0..32usize {
            let obs = [
                if t % 2 == 0 { 1.0 } else { -1.0 },
                if t % 5 == 0 { -1.0 } else { 1.0 },
                -1.0,
                1.0,
            ];
            let e1 = cal.predict(0.35);
            let e2 = copy.predict(0.35);
            assert_eq!(e1, e2);
            if t % 3 == 0 {
                let out = SplitHalfOutcome::from_halves(0.25, 0.15, e1.corrected_credit);
                cal.step_audited(0.35, out, &obs, true);
                copy.step_audited(0.35, out, &obs, true);
            } else {
                cal.step_unaudited(&obs);
                copy.step_unaudited(&obs);
            }
        }
        assert_eq!(save_bytes(&cal).unwrap(), save_bytes(&copy).unwrap());
        assert!(cal.conservation_error() < 1e-12);
    }
}
