//! Domain-agnostic developmental revocable authority gate (`L3`).
//!
//! Zero 2D/vision/task coupling: competes any causal pathway against an explicit alternative
//! explanation, separates stationary noise from unexpected regime shifts via Page-CUSUM LLR,
//! and tracks online Brier calibration.

use serde::{Deserialize, Serialize};

const GATE_GAMMA: f32 = 0.97;
const GATE_PRIOR: f32 = 1.2;
const GATE_Z_LCB: f32 = 1.96;
const GATE_LCB_SPAN: f32 = 0.22;
const GATE_P1: f32 = 0.68;
const GATE_H_VOL: f32 = 4.5;
const GATE_BRIER_ALPHA: f32 = 0.05;

fn default_gate_gamma() -> f32 {
    GATE_GAMMA
}
fn default_gate_h_vol() -> f32 {
    GATE_H_VOL
}

/// `L3` developmental revocable authority gate competing against an explicit alternative explanation.
/// Starts at `0.0` (silent observer), adds **zero** credit on equal predictions (`|adv| <= 0.05`),
/// separates stationary expected noise (discounted Beta posterior + 2nd-order residual variance) from
/// clustered unexpected regime shifts (Page-CUSUM LLR), and tracks online Brier calibration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuthorityGate {
    evidence: f32,
    win_m: f32,
    loss_m: f32,
    err_m: f32,
    var_m: f32,
    cnt_m: f32,
    cusum: f32,
    authority: f32,
    armed: bool,
    was_mature: bool,
    first_order: bool,
    last_ev_tick: u64,
    min_gap: u64,
    pub distinguishable: u64,
    pub wins: u64,
    pub losses: u64,
    pub passive_wins: u64,
    pub active_wins: u64,
    pub high_conf_errors: u64,
    pub retractions: u64,
    pub handbacks: u64,
    pub unknown_judgments: u64,
    #[serde(default)]
    pub uncomparable_obs: u64,
    #[serde(default)]
    pub transfer_proposals: u64,
    brier_sum: f64,
    brier_n: u64,
    brier_ema: f32,
    #[serde(default = "default_gate_gamma")]
    gamma: f32,
    #[serde(default = "default_gate_h_vol")]
    h_vol: f32,
}

impl AuthorityGate {
    pub fn new(min_gap: u64) -> Self {
        Self::with_mode(min_gap, false)
    }
    pub fn new_first_order(min_gap: u64) -> Self {
        Self::with_mode(min_gap, true)
    }
    /// Second-order gate with explicit effective sample decay `gamma` and Page-CUSUM threshold `h_vol`
    /// (for high-variance individual sensory wires; default `new()` keeps `0.97` / `4.5`).
    pub fn with_window(min_gap: u64, gamma: f32, h_vol: f32) -> Self {
        let mut g = Self::with_mode(min_gap, false);
        g.gamma = gamma.clamp(0.80, 0.998);
        g.h_vol = h_vol.clamp(1.5, 20.0);
        g
    }
    fn with_mode(min_gap: u64, first_order: bool) -> Self {
        Self {
            evidence: 0.0,
            win_m: 0.0,
            loss_m: 0.0,
            err_m: 0.0,
            var_m: 0.0,
            cnt_m: 0.0,
            cusum: 0.0,
            authority: 0.0,
            armed: false,
            was_mature: false,
            first_order,
            last_ev_tick: 0,
            min_gap,
            distinguishable: 0,
            wins: 0,
            losses: 0,
            passive_wins: 0,
            active_wins: 0,
            high_conf_errors: 0,
            retractions: 0,
            handbacks: 0,
            unknown_judgments: 0,
            uncomparable_obs: 0,
            transfer_proposals: 0,
            brier_sum: 0.0,
            brier_n: 0,
            brier_ema: 0.25,
            gamma: GATE_GAMMA,
            h_vol: GATE_H_VOL,
        }
    }
    #[inline]
    pub fn authority(&self) -> f32 {
        self.authority
    }
    #[inline]
    pub fn evidence(&self) -> f32 {
        if self.first_order {
            self.evidence
        } else {
            self.win_m - self.loss_m
        }
    }
    #[inline]
    pub fn is_first_order(&self) -> bool {
        self.first_order
    }
    #[inline]
    pub fn mean_brier(&self) -> f64 {
        if self.brier_n == 0 {
            0.25
        } else {
            self.brier_sum / self.brier_n as f64
        }
    }
    #[inline]
    pub fn brier_ema(&self) -> f32 {
        self.brier_ema
    }
    #[inline]
    pub fn expected_err(&self) -> f32 {
        (self.err_m + 0.25) / (self.cnt_m + 0.5)
    }
    #[inline]
    pub fn err_var(&self) -> f32 {
        (self.var_m + 0.0625) / (self.cnt_m + 0.5)
    }
    #[inline]
    pub fn volatility(&self) -> f32 {
        (self.cusum / self.h_vol.max(1e-6)).clamp(0.0, 1.0)
    }
    #[inline]
    pub fn epistemic_se(&self) -> f32 {
        let (a, b) = (self.win_m + GATE_PRIOR, self.loss_m + GATE_PRIOR);
        let mu = a / (a + b);
        (mu * (1.0 - mu) / (a + b + 1.0)).sqrt()
    }
    #[inline]
    fn compute_auth(&self) -> f32 {
        let (a, b) = (self.win_m + GATE_PRIOR, self.loss_m + GATE_PRIOR);
        let mu = a / (a + b);
        let base = (((mu - GATE_Z_LCB * (mu * (1.0 - mu) / (a + b + 1.0)).sqrt()) - 0.50)
            / GATE_LCB_SPAN)
            .clamp(0.0, 1.0);
        let r = self.volatility();
        base * (1.0 - 0.40 * r * r).max(0.0)
    }
    #[inline]
    fn update_latch(&mut self, prev: f32) {
        if self.authority >= 0.50 {
            self.armed = true;
        }
        if self.armed && self.authority < 0.30 {
            self.retractions += 1;
            self.armed = false;
            self.was_mature = true;
        } else if self.was_mature && prev < 0.65 && self.authority >= 0.65 {
            self.handbacks += 1;
            self.was_mature = false;
        }
    }

    pub fn decay_absent(&mut self, factor: f32) {
        let prev = self.authority;
        if self.first_order {
            self.evidence = (self.evidence * factor).max(0.0);
            self.authority = ((self.evidence - 2.0) / 5.0).clamp(0.0, 1.0);
            if prev >= 0.50 && self.authority < 0.30 {
                self.retractions += 1;
                self.was_mature = true;
            }
            return;
        }
        for v in [&mut self.win_m, &mut self.loss_m, &mut self.cusum] {
            *v *= factor;
        }
        self.authority = self.compute_auth();
        self.update_latch(prev);
    }

    /// Reset epistemic mass to tentative `0.0` when re-anchoring onto a distant candidate source,
    /// keeping empirical baseline error moments intact so the new source must confirm itself.
    pub fn reset_for_transfer(&mut self) {
        let prev = self.authority;
        self.transfer_proposals += 1;
        self.evidence = 0.0;
        self.win_m = 0.0;
        self.loss_m = 0.0;
        self.cusum = 0.0;
        self.authority = 0.0;
        if self.first_order {
            if prev >= 0.50 {
                self.retractions += 1;
                self.was_mature = true;
            }
        } else {
            self.update_latch(prev);
        }
    }

    /// Records an explicitly uncomparable cold-start or zero-variance observation (tracks Brier & calibration without fabricating wins/losses).
    pub fn observe_uncomparable(&mut self, conf: f32, wrong: bool, brier: Option<f64>) {
        if let Some(b) = brier {
            self.brier_sum += b;
            self.brier_n += 1;
            self.brier_ema =
                self.brier_ema * (1.0 - GATE_BRIER_ALPHA) + GATE_BRIER_ALPHA * b as f32;
        }
        let c = conf.clamp(0.0, 1.0);
        if c < 0.25 {
            self.unknown_judgments += 1;
        }
        if wrong && c >= 0.50 {
            self.high_conf_errors += 1;
        }
        self.uncomparable_obs = self.uncomparable_obs.saturating_add(1);
    }
    pub fn observe(
        &mut self,
        tick: u64,
        model_err: f32,
        alt_err: f32,
        conf: f32,
        wrong: bool,
        brier: Option<f64>,
    ) {
        if let Some(b) = brier {
            self.brier_sum += b;
            self.brier_n += 1;
            self.brier_ema =
                self.brier_ema * (1.0 - GATE_BRIER_ALPHA) + GATE_BRIER_ALPHA * b as f32;
        }
        let c = conf.clamp(0.0, 1.0);
        if c < 0.25 {
            self.unknown_judgments += 1;
        }
        if wrong && c >= 0.50 {
            self.high_conf_errors += 1;
        }
        let adv = alt_err - model_err;
        if adv.abs() <= 0.05
            || (self.last_ev_tick > 0 && tick.saturating_sub(self.last_ev_tick) < self.min_gap)
        {
            return;
        }
        self.last_ev_tick = tick;
        self.distinguishable += 1;
        let prev = self.authority;
        if self.first_order {
            if adv > 0.05 {
                self.wins += 1;
                if prev < 0.50 {
                    self.passive_wins += 1;
                } else {
                    self.active_wins += 1;
                }
                self.evidence = (self.evidence * 0.96 + 0.35 + 0.65 * c).clamp(0.0, 12.0);
            } else {
                self.losses += 1;
                self.evidence = (self.evidence - 2.5 * (1.0 + c)).max(0.0);
                if wrong && c >= 0.50 {
                    self.evidence *= 0.4;
                }
            }
            self.authority = ((self.evidence - 2.0) / 5.0).clamp(0.0, 1.0);
            if prev >= 0.50 && self.authority < 0.30 {
                self.retractions += 1;
                self.was_mature = true;
            } else if self.was_mature && prev < 0.65 && self.authority >= 0.65 {
                self.handbacks += 1;
                self.was_mature = false;
            }
            return;
        }
        let (m, is_loss, mu_pre) = (
            adv.abs().clamp(0.0, 1.0),
            adv < 0.0,
            (self.err_m + 0.5) / (self.cnt_m + 1.0),
        );
        let p0 = mu_pre.clamp(0.04, 0.35);
        let (y, llr) = if is_loss {
            self.losses += 1;
            (1.0f32, m * (0.75 + 0.45 * c) * (GATE_P1 / p0).ln())
        } else {
            self.wins += 1;
            if prev < 0.50 {
                self.passive_wins += 1;
            } else {
                self.active_wins += 1;
            }
            (0.0f32, m * ((1.0 - GATE_P1) / (1.0 - p0)).ln())
        };
        let gam = self.gamma;
        self.cusum = (self.cusum + llr).max(0.0);
        self.err_m = self.err_m * gam + m * y;
        self.var_m = self.var_m * gam + m * (y - mu_pre).powi(2);
        self.cnt_m = self.cnt_m * gam + m;
        self.win_m *= gam;
        self.loss_m *= gam;
        if is_loss {
            self.loss_m += m * (0.65 + 0.35 * c);
        } else {
            self.win_m += m * (0.35 + 0.65 * c);
        }
        if self.win_m > self.loss_m && self.cusum >= self.h_vol {
            self.win_m = 0.0;
            self.loss_m = 0.0;
            self.err_m *= 0.5;
            self.var_m *= 0.5;
            self.cnt_m *= 0.5;
            self.cusum = 0.0;
        } else if self.win_m <= self.loss_m {
            self.cusum = 0.0;
        }
        self.authority = self.compute_auth();
        self.update_latch(prev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authority_gate_equal_prediction_zero_gain_and_retraction() {
        let mut g = AuthorityGate::new(4);
        for t in 1..=200 {
            g.observe(t, 0.0, 0.0, 0.9, false, Some(0.0));
        }
        assert_eq!((g.authority(), g.distinguishable), (0.0, 0));
        for t in 201..=204 {
            g.observe(t, 0.0, 1.0, 0.9, false, Some(0.0));
        }
        assert_eq!(g.distinguishable, 1);
        for i in 0..12 {
            g.observe(220 + i * 5, 0.0, 1.0, 0.9, false, Some(0.0));
        }
        assert!(g.authority() >= 0.95 && g.passive_wins >= 4);
        g.observe(400, 1.0, 0.0, 0.9, true, Some(1.0));
        g.observe(405, 1.0, 0.0, 0.9, true, Some(1.0));
        assert!(g.authority() < 0.30 && g.retractions == 1 && g.high_conf_errors >= 1);
        for i in 0..12 {
            g.observe(420 + i * 5, 0.0, 1.0, 0.9, false, Some(0.0));
        }
        assert!(g.authority() >= 0.90 && g.handbacks == 1);
    }

    #[test]
    fn second_order_gate_tolerates_isolated_slip_and_retracts_on_shift() {
        let (mut g2, mut g1) = (AuthorityGate::new(4), AuthorityGate::new_first_order(4));
        for i in 0..60u64 {
            let t = 1 + i * 5;
            g2.observe(t, 0.0, 1.0, 0.85, false, Some(0.005));
            g1.observe(t, 0.0, 1.0, 0.85, false, Some(0.005));
        }
        assert!(
            g2.expected_err() < 0.05
                && g2.err_var() < 0.03
                && g2.brier_ema() < 0.05
                && g2.epistemic_se() < 0.06
        );
        g2.observe(400, 1.0, 0.0, 0.85, true, Some(0.85));
        g1.observe(400, 1.0, 0.0, 0.85, true, Some(0.85));
        assert!(g2.authority() >= 0.70 && g2.retractions == 0 && g2.volatility() > 0.40);
        assert!(g1.authority() < 0.30 && g1.retractions == 1 && g1.is_first_order());
        g2.observe(405, 1.0, 0.0, 0.85, true, Some(0.85));
        assert!(g2.authority() < 0.30 && g2.retractions == 1);
        let mut ga = AuthorityGate::new(4);
        for i in 0..40u64 {
            ga.observe(1 + i * 5, 0.0, 1.0, 0.85, false, Some(0.005));
        }
        for _ in 0..160 {
            ga.decay_absent(0.92f32.powf(1.0 / 6.0));
        }
        assert!(ga.authority() < 0.30 && ga.retractions == 1 && ga.expected_err() < 0.05);
        ga.reset_for_transfer();
        assert_eq!((ga.authority(), ga.transfer_proposals), (0.0, 1));
        let mut gh = AuthorityGate::new(2);
        gh.observe(10, 1.0, 1.0, 0.85, true, Some(1.0));
        assert_eq!((gh.wins, gh.losses, gh.high_conf_errors), (0, 0, 1));
        gh.observe_uncomparable(0.10, false, Some(0.0));
        assert_eq!((gh.wins, gh.losses, gh.uncomparable_obs), (0, 0, 1));
    }
}
