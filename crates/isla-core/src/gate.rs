//! Second-order prospective `EvidenceGate` (discounted Beta-LCB + symmetric dual-sided Page-CUSUM).

use serde::{Deserialize, Serialize};

const GAMMA: f32 = 0.985;
const H_VOL: f32 = 4.5;

pub fn brier_loss(pred: f32, target: f32) -> f32 {
    (pred - target).powi(2).clamp(0.0, 1.0)
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvidenceGate {
    win_m: f32,
    loss_m: f32,
    err_m: f32,
    cnt_m: f32,
    cusum: f32,
    rec_cusum: f32,
    authority: f32,
    armed: bool,
    pub distinguishable: u64,
    pub wins: u64,
    pub losses: u64,
    pub high_conf_errors: u64,
    pub retractions: u64,
    brier_n: u64,
    brier_ema: f32,
    alt_brier_ema: f32,
}

impl EvidenceGate {
    pub fn new() -> Self {
        Self {
            brier_ema: 0.25,
            alt_brier_ema: 0.25,
            ..Self::default()
        }
    }
    pub fn authority(&self) -> f32 {
        self.authority
    }
    pub fn brier_ema(&self) -> f32 {
        self.brier_ema
    }
    pub fn alt_brier_ema(&self) -> f32 {
        self.alt_brier_ema
    }

    fn reset_mass(&mut self) {
        self.win_m = 0.0;
        self.loss_m = 0.0;
        self.err_m *= 0.5;
        self.cnt_m *= 0.5;
    }

    /// Equal-prediction protection: `|adv| <= 0.025` adds zero relative wins/losses.
    pub fn observe(&mut self, model_err: f32, alt_err: f32, conf: f32, wrong: bool) {
        let (me, ae) = (model_err.clamp(0.0, 1.0), alt_err.clamp(0.0, 1.0));
        self.brier_n = self.brier_n.saturating_add(1);
        let ab = (1.0 / self.brier_n as f32).max(0.05);
        self.brier_ema += ab * (me - self.brier_ema);
        self.alt_brier_ema += ab * (ae - self.alt_brier_ema);
        let c = conf.clamp(0.0, 1.0);
        if wrong && c >= 0.50 {
            self.high_conf_errors = self.high_conf_errors.saturating_add(1);
        }
        let adv = alt_err - model_err;
        if adv.abs() <= 0.025 {
            return;
        }
        self.distinguishable += 1;
        let (m, is_loss) = ((adv.abs() / 0.25).sqrt().clamp(0.55, 1.0), adv < 0.0);
        let mu_pre = (self.err_m + 0.5) / (self.cnt_m + 1.0);
        let (p0, q0) = (mu_pre.clamp(0.04, 0.35), mu_pre.clamp(0.45, 0.96));
        let (y, llr_d, llr_u) = if is_loss {
            self.losses += 1;
            (
                1.0,
                m * (0.75 + 0.45 * c) * (0.68 / p0).ln(),
                m * (0.15 / q0).ln(),
            )
        } else {
            self.wins += 1;
            (
                0.0,
                m * (0.32 / (1.0 - p0)).ln(),
                m * (0.85 / (1.0 - q0)).ln(),
            )
        };
        self.cusum = (self.cusum + llr_d).max(0.0);
        self.err_m = self.err_m * GAMMA + m * y;
        self.cnt_m = self.cnt_m * GAMMA + m;
        self.win_m = self.win_m * GAMMA + if is_loss { 0.0 } else { m * (0.50 + 0.50 * c) };
        self.loss_m = self.loss_m * GAMMA + if is_loss { m * (0.50 + 0.65 * c) } else { 0.0 };
        if self.win_m > self.loss_m && self.cusum >= H_VOL {
            self.reset_mass();
            self.cusum = 0.0;
        } else if self.win_m <= self.loss_m {
            self.cusum = 0.0;
        }
        self.rec_cusum = if self.authority < 0.30 && self.loss_m > 1.5 {
            (self.rec_cusum + llr_u).max(0.0)
        } else {
            0.0
        };
        if self.rec_cusum >= H_VOL {
            self.reset_mass();
            self.rec_cusum = 0.0;
        }
        let (a, b) = (self.win_m + 1.2, self.loss_m + 1.2);
        let mu = a / (a + b);
        let se = (mu * (1.0 - mu) / (a + b + 1.0)).sqrt();
        let base = (((mu - 1.96 * se) - 0.50) / 0.22).clamp(0.0, 1.0);
        let r = (self.cusum / H_VOL).clamp(0.0, 1.0);
        self.authority = base * (1.0 - 0.40 * r * r).max(0.0);
        if self.authority >= 0.50 {
            self.armed = true;
        } else if self.armed && self.authority < 0.30 {
            self.retractions += 1;
            self.armed = false;
        }
    }
}
