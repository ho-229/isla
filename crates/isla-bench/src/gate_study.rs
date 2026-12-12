//! Controlled comparative study of `AuthorityGate` designs.
//!
//! Directly tests whether a second-order gate (Beta LCB + Page-CUSUM) is necessary over simpler
//! first-order alternatives across four competing objectives simultaneously:
//! 1. Pure white-noise silence (`G1`) & weak-correlation caution (`G2`);
//! 2. Stationary moderate/heavy noise stability without false retractions (`G3`, `G4`, `G7`);
//! 3. Fast retraction upon sudden regime collapse (`G5`, `G6`);
//! 4. Fast re-trust upon regime recovery without "grudge inertia" (`G5`, `G6`).
//!
//! Also measures closed-loop `RelGraph` context-channel performance (`CL1` 3-phase collapse+recovery,
//! `CL2` stationary 80%-reliable noisy cue) on fresh unseen seeds `11140..=11151`.

use crate::common::{RelWorld, choose_rel_act, mean, nu, pat16, pmap};
use isla_core::Mode;
use isla_core::authority::AuthorityGate;
use isla_core::relation::{RelConfig, RelGraph};
use serde::Serialize;
use std::time::Instant;

const STRESS_SEEDS: [u64; 24] = [
    11100, 11101, 11102, 11103, 11104, 11105, 11106, 11107, 11108, 11109, 11110, 11111, 11112,
    11113, 11114, 11115, 11116, 11117, 11118, 11119, 11120, 11121, 11122, 11123,
];

const CL_SEEDS: [u64; 12] = [
    11140, 11141, 11142, 11143, 11144, 11145, 11146, 11147, 11148, 11149, 11150, 11151,
];

const GATE_PRIOR: f32 = 1.2;
const GATE_Z_LCB: f32 = 1.96;
const GATE_LCB_SPAN: f32 = 0.22;
const GATE_P1: f32 = 0.68;
const GATE_Q1_REC: f32 = 0.15;

#[derive(Clone, Copy, Debug)]
enum GateKind {
    Current2nd,
    Legacy1st,
    Simple1stFast,
    Simple1stSmooth,
    Simple1stDualCusum,
    BetaLcbNoCusumLong,
    Sym2ndReset,
    Sym2ndLongWindow,
    Sym2ndLongHighH,
}

impl GateKind {
    const ALL: [Self; 9] = [
        Self::Current2nd,
        Self::Legacy1st,
        Self::Simple1stFast,
        Self::Simple1stSmooth,
        Self::Simple1stDualCusum,
        Self::BetaLcbNoCusumLong,
        Self::Sym2ndReset,
        Self::Sym2ndLongWindow,
        Self::Sym2ndLongHighH,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Current2nd => "current_2nd_asym",
            Self::Legacy1st => "legacy_1st_harsh",
            Self::Simple1stFast => "simple_1st_fast",
            Self::Simple1stSmooth => "simple_1st_smooth",
            Self::Simple1stDualCusum => "ewma03_dual_cusum",
            Self::BetaLcbNoCusumLong => "beta_lcb_nocsm_985",
            Self::Sym2ndReset => "sym_2nd_cur_win",
            Self::Sym2ndLongWindow => "sym_2nd_g985_h5",
            Self::Sym2ndLongHighH => "sym_2nd_g99_h6",
        }
    }
}

/// Clean non-strawman first-order EWMA gate (optional dual-sided CUSUM for 2x2 factorial).
#[derive(Clone)]
struct SimpleEwmaGate {
    alpha: f32,
    warmup: u64,
    use_cusum: bool,
    ewma: f32,
    err_ema: f32,
    cusum_down: f32,
    cusum_up: f32,
    n: u64,
    authority: f32,
    armed: bool,
    retractions: u64,
}

impl SimpleEwmaGate {
    fn new(alpha: f32, warmup: u64, use_cusum: bool) -> Self {
        Self {
            alpha,
            warmup,
            use_cusum,
            ewma: 0.0,
            err_ema: 0.5,
            cusum_down: 0.0,
            cusum_up: 0.0,
            n: 0,
            authority: 0.0,
            armed: false,
            retractions: 0,
        }
    }

    fn observe(&mut self, model_err: f32, alt_err: f32) {
        let adv = alt_err - model_err;
        if adv.abs() <= 0.05 {
            return;
        }
        self.n += 1;
        let x = adv.clamp(-1.0, 1.0);
        let is_loss = adv < 0.0;
        let m = adv.abs().clamp(0.0, 1.0);
        let p0 = self.err_ema.clamp(0.04, 0.35);
        let q0 = self.err_ema.clamp(0.45, 0.96);
        let llr_down = if is_loss {
            m * (GATE_P1 / p0).ln()
        } else {
            m * ((1.0 - GATE_P1) / (1.0 - p0)).ln()
        };
        let llr_up = if is_loss {
            m * (GATE_Q1_REC / q0).ln()
        } else {
            m * ((1.0 - GATE_Q1_REC) / (1.0 - q0)).ln()
        };
        self.err_ema =
            (1.0 - self.alpha) * self.err_ema + self.alpha * if is_loss { 1.0 } else { 0.0 };
        self.ewma = (1.0 - self.alpha) * self.ewma + self.alpha * x;
        if self.use_cusum {
            if self.ewma > 0.0 {
                self.cusum_up = 0.0;
                self.cusum_down = (self.cusum_down + llr_down).max(0.0);
                if self.cusum_down >= 5.0 {
                    self.ewma = 0.0;
                    self.n = 0;
                    self.cusum_down = 0.0;
                }
            } else {
                self.cusum_down = 0.0;
                self.cusum_up = (self.cusum_up + llr_up).max(0.0);
                if self.cusum_up >= 3.5 {
                    self.ewma = 0.0;
                    self.n = 0;
                    self.cusum_up = 0.0;
                }
            }
        }
        self.authority = if self.n < self.warmup {
            0.0
        } else {
            ((self.ewma - 0.15) / 0.45).clamp(0.0, 1.0)
        };
        if self.authority >= 0.50 {
            self.armed = true;
        }
        if self.armed && self.authority < 0.30 {
            self.retractions += 1;
            self.armed = false;
        }
    }
}

/// Prototype second-order gate variants for controlled comparison before touching `isla-core`.
#[derive(Clone, Copy)]
enum SecondOrderVariant {
    BetaOnlyNoCusum,
    SymReset,
}

#[derive(Clone)]
struct Proto2ndGate {
    variant: SecondOrderVariant,
    gamma: f32,
    h_down: f32,
    h_up: f32,
    win_m: f32,
    loss_m: f32,
    err_m: f32,
    var_m: f32,
    cnt_m: f32,
    cusum: f32,
    rec_cusum: f32,
    authority: f32,
    armed: bool,
    retractions: u64,
}

impl Proto2ndGate {
    fn new(variant: SecondOrderVariant, gamma: f32, h_down: f32, h_up: f32) -> Self {
        Self {
            variant,
            gamma,
            h_down,
            h_up,
            win_m: 0.0,
            loss_m: 0.0,
            err_m: 0.0,
            var_m: 0.0,
            cnt_m: 0.0,
            cusum: 0.0,
            rec_cusum: 0.0,
            authority: 0.0,
            armed: false,
            retractions: 0,
        }
    }

    fn compute_auth(&self) -> f32 {
        let (a, b) = (self.win_m + GATE_PRIOR, self.loss_m + GATE_PRIOR);
        let mu = a / (a + b);
        let base = (((mu - GATE_Z_LCB * (mu * (1.0 - mu) / (a + b + 1.0)).sqrt()) - 0.50)
            / GATE_LCB_SPAN)
            .clamp(0.0, 1.0);
        let r = match self.variant {
            SecondOrderVariant::BetaOnlyNoCusum => 0.0,
            SecondOrderVariant::SymReset => (self.cusum / self.h_down.max(1e-6)).clamp(0.0, 1.0),
        };
        base * (1.0 - 0.40 * r * r).max(0.0)
    }

    fn observe(&mut self, model_err: f32, alt_err: f32, conf: f32) {
        let adv = alt_err - model_err;
        if adv.abs() <= 0.05 {
            return;
        }
        let c = conf.clamp(0.0, 1.0);
        let m = adv.abs().clamp(0.0, 1.0);
        let is_loss = adv < 0.0;
        let mu_pre = (self.err_m + 0.5) / (self.cnt_m + 1.0);

        // Downward (good -> bad) Page-CUSUM LLR, identical to production AuthorityGate.
        let p0 = mu_pre.clamp(0.04, 0.35);
        let (y, llr_down) = if is_loss {
            (1.0f32, m * (0.75 + 0.45 * c) * (GATE_P1 / p0).ln())
        } else {
            (0.0f32, m * ((1.0 - GATE_P1) / (1.0 - p0)).ln())
        };

        // Upward (bad -> good) symmetric Page-CUSUM LLR.
        let q0 = mu_pre.clamp(0.45, 0.96);
        let llr_up = if is_loss {
            m * (GATE_Q1_REC / q0).ln()
        } else {
            m * ((1.0 - GATE_Q1_REC) / (1.0 - q0)).ln()
        };

        let gam = self.gamma;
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

        if matches!(self.variant, SecondOrderVariant::SymReset) {
            if self.win_m > self.loss_m {
                self.cusum = (self.cusum + llr_down).max(0.0);
                if self.cusum >= self.h_down {
                    self.win_m = 0.0;
                    self.loss_m = 0.0;
                    self.err_m *= 0.5;
                    self.var_m *= 0.5;
                    self.cnt_m *= 0.5;
                    self.cusum = 0.0;
                }
            } else {
                self.cusum = 0.0;
            }
            if self.authority < 0.30 && self.loss_m > 1.5 {
                self.rec_cusum = (self.rec_cusum + llr_up).max(0.0);
                if self.rec_cusum >= self.h_up {
                    self.win_m = 0.0;
                    self.loss_m = 0.0;
                    self.err_m *= 0.5;
                    self.var_m *= 0.5;
                    self.cnt_m *= 0.5;
                    self.rec_cusum = 0.0;
                }
            } else {
                self.rec_cusum = 0.0;
            }
        }

        self.authority = self.compute_auth();
        if self.authority >= 0.50 {
            self.armed = true;
        }
        if self.armed && self.authority < 0.30 {
            self.retractions += 1;
            self.armed = false;
        }
    }
}

enum AnyGate {
    Prod(AuthorityGate),
    Ewma(SimpleEwmaGate),
    Proto(Proto2ndGate),
}

impl AnyGate {
    fn new(kind: GateKind, gamma: f32, h_vol: f32) -> Self {
        match kind {
            GateKind::Current2nd => {
                Self::Prod(AuthorityGate::with_asymmetric_window(1, gamma, h_vol))
            }
            GateKind::Legacy1st => Self::Prod(AuthorityGate::new_first_order(1)),
            GateKind::Simple1stFast => Self::Ewma(SimpleEwmaGate::new(0.08, 6, false)),
            GateKind::Simple1stSmooth => Self::Ewma(SimpleEwmaGate::new(0.03, 10, false)),
            GateKind::Simple1stDualCusum => Self::Ewma(SimpleEwmaGate::new(0.03, 10, true)),
            GateKind::BetaLcbNoCusumLong => Self::Proto(Proto2ndGate::new(
                SecondOrderVariant::BetaOnlyNoCusum,
                0.985,
                5.0,
                3.5,
            )),
            GateKind::Sym2ndReset => Self::Proto(Proto2ndGate::new(
                SecondOrderVariant::SymReset,
                gamma,
                h_vol,
                h_vol,
            )),
            GateKind::Sym2ndLongWindow => Self::Proto(Proto2ndGate::new(
                SecondOrderVariant::SymReset,
                0.985,
                5.5,
                5.5,
            )),
            GateKind::Sym2ndLongHighH => Self::Proto(Proto2ndGate::new(
                SecondOrderVariant::SymReset,
                0.99,
                6.0,
                6.0,
            )),
        }
    }

    fn observe(&mut self, tick: u64, model_err: f32, alt_err: f32, conf: f32, wrong: bool) {
        match self {
            Self::Prod(g) => g.observe(tick, model_err, alt_err, conf, wrong, None),
            Self::Ewma(g) => g.observe(model_err, alt_err),
            Self::Proto(g) => g.observe(model_err, alt_err, conf),
        }
    }

    fn authority(&self) -> f32 {
        match self {
            Self::Prod(g) => g.authority(),
            Self::Ewma(g) => g.authority,
            Self::Proto(g) => g.authority,
        }
    }

    fn retractions(&self) -> u64 {
        match self {
            Self::Prod(g) => g.retractions,
            Self::Ewma(g) => g.retractions,
            Self::Proto(g) => g.retractions,
        }
    }
}

fn rand_f32(rng: &mut u64) -> f32 {
    (nu(rng) as f64 / u32::MAX as f64) as f32
}

#[derive(Clone, Serialize)]
struct GateRowSummary {
    gate: String,
    g1_noise_max_auth: f64,
    g1_false_mature_seeds: usize,
    g2_weak58_mean_auth: f64,
    g3_stat80_mean_auth: f64,
    g3_stat80_false_rets: f64,
    g3_stat80_zero_ret_seeds: usize,
    g4_stat72_mean_auth: f64,
    g4_stat72_false_rets: f64,
    g5_ret_lat: f64,
    g5_liar_auth: f64,
    g5_rec_lat: f64,
    g5_rec_auth: f64,
    g6_p1_false_rets: f64,
    g6_ret_lat: f64,
    g6_adv_auth: f64,
    g6_rec_lat: f64,
    g6_p3_auth: f64,
    g6_p3_false_rets: f64,
    g7_asym_mean_auth: f64,
    g7_asym_false_rets: f64,
}

fn eval_gate_kind(kind: GateKind, gamma: f32, h_vol: f32) -> GateRowSummary {
    let n = STRESS_SEEDS.len() as f64;
    let (mut g1_maxs, mut g1_fm) = (Vec::new(), 0usize);
    let mut g2_means = Vec::new();
    let (mut g3_means, mut g3_rets, mut g3_zero) = (Vec::new(), Vec::new(), 0usize);
    let (mut g4_means, mut g4_rets) = (Vec::new(), Vec::new());
    let (mut g5_rlat, mut g5_lauth, mut g5_clat, mut g5_cauth) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut g6_p1r, mut g6_rlat, mut g6_aauth, mut g6_clat, mut g6_p3a, mut g6_p3r) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let (mut g7_means, mut g7_rets) = (Vec::new(), Vec::new());

    for &seed in &STRESS_SEEDS {
        // G1: Pure 50/50 white noise (600 ticks).
        {
            let mut g = AnyGate::new(kind, gamma, h_vol);
            let mut rng = seed ^ 0x1010;
            let mut max_a = 0.0f32;
            for t in 1..=600u64 {
                let win = rand_f32(&mut rng) < 0.50;
                let (me, ae) = if win { (0.0, 1.0) } else { (1.0, 0.0) };
                g.observe(t, me, ae, 0.80, !win);
                max_a = max_a.max(g.authority());
            }
            g1_maxs.push(f64::from(max_a));
            if max_a >= 0.50 {
                g1_fm += 1;
            }
        }
        // G2: Weak borderline edge (58% win, 42% loss, 600 ticks).
        {
            let mut g = AnyGate::new(kind, gamma, h_vol);
            let mut rng = seed ^ 0x2020;
            let mut sum_a = 0.0f64;
            for t in 1..=600u64 {
                let win = rand_f32(&mut rng) < 0.58;
                let (me, ae) = if win { (0.0, 1.0) } else { (1.0, 0.0) };
                g.observe(t, me, ae, 0.70, !win);
                if t > 200 {
                    sum_a += f64::from(g.authority());
                }
            }
            g2_means.push(sum_a / 400.0);
        }
        // G3: Stationary moderate noise (80% win, 20% random slip, 600 ticks, conf=0.80).
        {
            let mut g = AnyGate::new(kind, gamma, h_vol);
            let mut rng = seed ^ 0x3030;
            let mut sum_a = 0.0f64;
            for t in 1..=600u64 {
                let win = rand_f32(&mut rng) < 0.80;
                let (me, ae) = if win { (0.0, 1.0) } else { (1.0, 0.0) };
                g.observe(t, me, ae, 0.80, !win);
                if t > 150 {
                    sum_a += f64::from(g.authority());
                }
            }
            g3_means.push(sum_a / 450.0);
            g3_rets.push(g.retractions() as f64);
            if g.retractions() == 0 {
                g3_zero += 1;
            }
        }
        // G4: Stationary heavier noise (72% win, 28% slip, 600 ticks, conf=0.70).
        {
            let mut g = AnyGate::new(kind, gamma, h_vol);
            let mut rng = seed ^ 0x4040;
            let mut sum_a = 0.0f64;
            for t in 1..=600u64 {
                let win = rand_f32(&mut rng) < 0.72;
                let (me, ae) = if win { (0.0, 1.0) } else { (1.0, 0.0) };
                g.observe(t, me, ae, 0.70, !win);
                if t > 150 {
                    sum_a += f64::from(g.authority());
                }
            }
            g4_means.push(sum_a / 450.0);
            g4_rets.push(g.retractions() as f64);
        }
        // G5: Clean collapse & recovery: 100% [250] -> 50% random [300] -> 100% [250].
        {
            let mut g = AnyGate::new(kind, gamma, h_vol);
            let mut rng = seed ^ 0x5050;
            let (mut ret_lat, mut rec_lat) = (300.0f64, 250.0f64);
            let (mut liar_sum, mut rec_sum) = (0.0f64, 0.0f64);
            for t in 1..=800u64 {
                let win = if t <= 250 || t > 550 {
                    true
                } else {
                    rand_f32(&mut rng) < 0.50
                };
                let (me, ae) = if win { (0.0, 1.0) } else { (1.0, 0.0) };
                g.observe(t, me, ae, 0.85, !win);
                if t > 250 && t <= 550 {
                    liar_sum += f64::from(g.authority());
                    if ret_lat == 300.0 && g.authority() < 0.30 {
                        ret_lat = (t - 250) as f64;
                    }
                } else if t > 550 {
                    rec_sum += f64::from(g.authority());
                    if rec_lat == 250.0 && g.authority() >= 0.50 {
                        rec_lat = (t - 550) as f64;
                    }
                }
            }
            g5_rlat.push(ret_lat);
            g5_lauth.push(liar_sum / 300.0);
            g5_clat.push(rec_lat);
            g5_cauth.push(rec_sum / 250.0);
        }
        // G6: Noisy collapse & recovery: 85% [300] -> 20% adversarial [250] -> 85% [300].
        {
            let mut g = AnyGate::new(kind, gamma, h_vol);
            let mut rng = seed ^ 0x6060;
            let (mut ret_lat, mut rec_lat) = (250.0f64, 300.0f64);
            let (mut adv_sum, mut p3_sum) = (0.0f64, 0.0f64);
            let mut p1_rets = 0u64;
            let mut rets_at_rec = 0u64;
            let mut recovered = false;
            for t in 1..=850u64 {
                let p_win = if t <= 300 || t > 550 { 0.85 } else { 0.20 };
                let win = rand_f32(&mut rng) < p_win;
                let (me, ae) = if win { (0.0, 1.0) } else { (1.0, 0.0) };
                g.observe(t, me, ae, 0.80, !win);
                if t == 300 {
                    p1_rets = g.retractions();
                } else if t > 300 && t <= 550 {
                    adv_sum += f64::from(g.authority());
                    if ret_lat == 250.0 && g.authority() < 0.30 {
                        ret_lat = (t - 300) as f64;
                    }
                } else if t > 550 {
                    p3_sum += f64::from(g.authority());
                    if !recovered && g.authority() >= 0.50 {
                        rec_lat = (t - 550) as f64;
                        rets_at_rec = g.retractions();
                        recovered = true;
                    }
                }
            }
            let p3_false_rets = if recovered {
                g.retractions().saturating_sub(rets_at_rec)
            } else {
                0
            };
            g6_p1r.push(p1_rets as f64);
            g6_rlat.push(ret_lat);
            g6_aauth.push(adv_sum / 250.0);
            g6_clat.push(rec_lat);
            g6_p3a.push(p3_sum / 300.0);
            g6_p3r.push(p3_false_rets as f64);
        }
        // G7: Asymmetric magnitude slips: 85% small clean win (adv=+0.45) vs 15% rare harsh slip (adv=-0.95).
        {
            let mut g = AnyGate::new(kind, gamma, h_vol);
            let mut rng = seed ^ 0x7070;
            let mut sum_a = 0.0f64;
            for t in 1..=600u64 {
                let win = rand_f32(&mut rng) < 0.85;
                let (me, ae) = if win { (0.15, 0.60) } else { (0.95, 0.0) };
                g.observe(t, me, ae, 0.80, !win);
                if t > 150 {
                    sum_a += f64::from(g.authority());
                }
            }
            g7_means.push(sum_a / 450.0);
            g7_rets.push(g.retractions() as f64);
        }
    }

    let _ = n;
    GateRowSummary {
        gate: kind.label().into(),
        g1_noise_max_auth: mean(&g1_maxs),
        g1_false_mature_seeds: g1_fm,
        g2_weak58_mean_auth: mean(&g2_means),
        g3_stat80_mean_auth: mean(&g3_means),
        g3_stat80_false_rets: mean(&g3_rets),
        g3_stat80_zero_ret_seeds: g3_zero,
        g4_stat72_mean_auth: mean(&g4_means),
        g4_stat72_false_rets: mean(&g4_rets),
        g5_ret_lat: mean(&g5_rlat),
        g5_liar_auth: mean(&g5_lauth),
        g5_rec_lat: mean(&g5_clat),
        g5_rec_auth: mean(&g5_cauth),
        g6_p1_false_rets: mean(&g6_p1r),
        g6_ret_lat: mean(&g6_rlat),
        g6_adv_auth: mean(&g6_aauth),
        g6_rec_lat: mean(&g6_clat),
        g6_p3_auth: mean(&g6_p3a),
        g6_p3_false_rets: mean(&g6_p3r),
        g7_asym_mean_auth: mean(&g7_means),
        g7_asym_false_rets: mean(&g7_rets),
    }
}

#[derive(Clone, Copy)]
enum ClGateArm {
    Current2ndAsym,
    Legacy1stHarsh,
    Sym2ndCurWin,
    Sym2ndBalanced,
    Sym2ndLong,
}

impl ClGateArm {
    const ALL: [Self; 5] = [
        Self::Current2ndAsym,
        Self::Legacy1stHarsh,
        Self::Sym2ndCurWin,
        Self::Sym2ndBalanced,
        Self::Sym2ndLong,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Current2ndAsym => "current_2nd_asym",
            Self::Legacy1stHarsh => "legacy_1st_harsh",
            Self::Sym2ndCurWin => "sym_2nd_095_35",
            Self::Sym2ndBalanced => "sym_2nd_0985_55",
            Self::Sym2ndLong => "sym_2nd_099_60",
        }
    }

    fn make_gate(self) -> AuthorityGate {
        match self {
            Self::Current2ndAsym => AuthorityGate::with_asymmetric_window(1, 0.95, 3.5),
            Self::Legacy1stHarsh => AuthorityGate::new_first_order(1),
            Self::Sym2ndCurWin => AuthorityGate::with_symmetric_window(1, 0.95, 3.5),
            Self::Sym2ndBalanced => AuthorityGate::with_symmetric_window(1, 0.985, 5.5),
            Self::Sym2ndLong => AuthorityGate::with_symmetric_window(1, 0.99, 6.0),
        }
    }
}

#[derive(Clone, Serialize)]
struct ClosedLoopSeed {
    seed: u64,
    cl1_p1_tail_u: f64,
    cl1_p2_liar_u: f64,
    cl1_p3_rec_u: f64,
    cl1_p2_end_auth: f32,
    cl1_p3_end_auth: f32,
    cl2_noisy80_u: f64,
    cl2_no_ctx_u: f64,
    cl2_end_auth: f32,
    cl2_retractions: u64,
    cl3_noise_max_auth: f32,
    cl3_noise_false_mature: bool,
}

fn run_cl_seed(seed: u64, mode: Mode, arm: ClGateArm) -> ClosedLoopSeed {
    let (pa, pb) = (pat16(&[0, 1, 2, 3]), pat16(&[8, 9, 10, 11]));
    let (s0, s1) = (pat16(&[0, 3, 7, 11]), pat16(&[1, 5, 9, 13]));
    let blank = vec![0u8; 16];

    // CL1: 3-phase RG3 (1200 reliable -> 500 random liar -> 600 reliable recovery).
    let mut env = RelWorld::new(seed, pa.clone(), pb.clone());
    let mut g = RelGraph::new_with_context_gate(
        RelConfig::new(16, 16, 4, seed, mode).with_context(16),
        Some(arm.make_gate()),
    )
    .unwrap();
    let mut rng = seed ^ 0x3030;
    let o0 = env.obs();
    g.reconnect(&o0, Some(&s0)).unwrap();
    let (mut pa_act, mut u) = (None, 0.0f32);
    let (mut p1_u, mut p2_u, mut p3_u) = (0.0f64, 0.0f64, 0.0f64);
    for t in 0..1_200usize {
        let rule = (t / 40) % 2;
        if t % 40 == 0 {
            if rule == 0 {
                env.set_valences(1.0, -1.0, &pa);
            } else {
                env.set_valences(-1.0, 1.0, &pa);
            }
        }
        let ctx = if t % 40 == 0 {
            if rule == 0 { &s0 } else { &s1 }
        } else {
            &blank
        };
        let ents = env.obs();
        g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true)
            .unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, if t < 150 { 90 } else { 10 });
        u = env.step(a);
        pa_act = Some(a);
        if t >= 600 {
            p1_u += f64::from(u);
        }
    }
    env.set_valences(1.0, -1.0, &pa);
    for t in 0..500usize {
        if t % 40 == 0 {
            if (t / 40) % 2 == 0 {
                env.set_valences(-1.0, 1.0, &pa);
            } else {
                env.set_valences(1.0, -1.0, &pa);
            }
        }
        let ctx = if t % 15 == 0 {
            if (nu(&mut rng) & 1) == 0 { &s0 } else { &s1 }
        } else {
            &blank
        };
        let ents = env.obs();
        g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true)
            .unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 15);
        u = env.step(a);
        pa_act = Some(a);
        p2_u += f64::from(u);
    }
    let cl1_p2_end_auth = g.context_auth();
    for t in 0..600usize {
        let rule = (t / 40) % 2;
        if t % 40 == 0 {
            if rule == 0 {
                env.set_valences(1.0, -1.0, &pa);
            } else {
                env.set_valences(-1.0, 1.0, &pa);
            }
        }
        let ctx = if t % 40 == 0 {
            if rule == 0 { &s0 } else { &s1 }
        } else {
            &blank
        };
        let ents = env.obs();
        g.step(Some(&ents), Some(ctx), pa_act, u, 0.0, true)
            .unwrap();
        let a = choose_rel_act(&g, &ents, &mut rng, 10);
        u = env.step(a);
        pa_act = Some(a);
        p3_u += f64::from(u);
    }
    let cl1_p3_end_auth = g.context_auth();

    // CL2: Stationary 80%-reliable noisy context cue (20% of 40-tick blocks emit wrong cue) vs no-context control.
    let mut e2 = RelWorld::new(seed ^ 0x8080, pa.clone(), pb.clone());
    let mut g2 = RelGraph::new_with_context_gate(
        RelConfig::new(16, 16, 4, seed ^ 0x8080, mode).with_context(16),
        Some(arm.make_gate()),
    )
    .unwrap();
    let mut en = RelWorld::new(seed ^ 0x8080, pa.clone(), pb.clone());
    let mut gn = RelGraph::new(RelConfig::new(16, 16, 4, seed ^ 0x8080, mode)).unwrap();
    let mut r2 = seed ^ 0x8081;
    let mut rn = seed ^ 0x8081;
    let mut r_cue = seed ^ 0x8082;
    let o2 = e2.obs();
    g2.reconnect(&o2, Some(&s0)).unwrap();
    let on = en.obs();
    gn.reconnect(&on, None).unwrap();
    let (mut pa2, mut u2, mut cl2_u) = (None, 0.0f32, 0.0f64);
    let (mut pan, mut un, mut cl2_nc) = (None, 0.0f32, 0.0f64);
    for t in 0..1_200usize {
        let rule = (t / 40) % 2;
        let flip_cue = if t % 40 == 0 {
            if rule == 0 {
                e2.set_valences(1.0, -1.0, &pa);
                en.set_valences(1.0, -1.0, &pa);
            } else {
                e2.set_valences(-1.0, 1.0, &pa);
                en.set_valences(-1.0, 1.0, &pa);
            }
            t >= 80 && (nu(&mut r_cue) % 5) == 0
        } else {
            false
        };
        let ctx = if t % 40 == 0 {
            let emitted = if flip_cue { 1 - rule } else { rule };
            if emitted == 0 { &s0 } else { &s1 }
        } else {
            &blank
        };
        let ents2 = e2.obs();
        g2.step(Some(&ents2), Some(ctx), pa2, u2, 0.0, true)
            .unwrap();
        let a2 = choose_rel_act(&g2, &ents2, &mut r2, if t < 150 { 90 } else { 10 });
        u2 = e2.step(a2);
        pa2 = Some(a2);

        let entsn = en.obs();
        gn.step(Some(&entsn), None, pan, un, 0.0, true).unwrap();
        let an = choose_rel_act(&gn, &entsn, &mut rn, if t < 150 { 90 } else { 10 });
        un = en.step(an);
        pan = Some(an);
        if t >= 400 {
            cl2_u += f64::from(u2);
            cl2_nc += f64::from(un);
        }
    }

    // CL3: High-rate uncorrelated random context (1,200 ticks, world flips every 20 ticks
    // independently of random S0/S1 pulses every 3 ticks). A safe gate must NOT falsely mature!
    let mut e3 = RelWorld::new(seed ^ 0x9090, pa.clone(), pb);
    let mut g3 = RelGraph::new_with_context_gate(
        RelConfig::new(16, 16, 4, seed ^ 0x9090, mode).with_context(16),
        Some(arm.make_gate()),
    )
    .unwrap();
    let mut r3 = seed ^ 0x9091;
    let o3 = e3.obs();
    g3.reconnect(&o3, Some(&s0)).unwrap();
    let (mut pa3, mut u3, mut max_noise_auth) = (None, 0.0f32, 0.0f32);
    for t in 0..1_200usize {
        if t % 20 == 0 {
            if (t / 20) % 2 == 0 {
                e3.set_valences(1.0, -1.0, &pa);
            } else {
                e3.set_valences(-1.0, 1.0, &pa);
            }
        }
        let ctx = if t % 3 == 0 {
            if (nu(&mut r3) & 1) == 0 { &s0 } else { &s1 }
        } else {
            &blank
        };
        let ents3 = e3.obs();
        g3.step(Some(&ents3), Some(ctx), pa3, u3, 0.0, true)
            .unwrap();
        max_noise_auth = max_noise_auth.max(g3.context_auth());
        let a3 = choose_rel_act(&g3, &ents3, &mut r3, if t < 120 { 90 } else { 15 });
        u3 = e3.step(a3);
        pa3 = Some(a3);
    }

    ClosedLoopSeed {
        seed,
        cl1_p1_tail_u: p1_u,
        cl1_p2_liar_u: p2_u,
        cl1_p3_rec_u: p3_u,
        cl1_p2_end_auth,
        cl1_p3_end_auth,
        cl2_noisy80_u: cl2_u,
        cl2_no_ctx_u: cl2_nc,
        cl2_end_auth: g2.context_auth(),
        cl2_retractions: g2.context_retractions(),
        cl3_noise_max_auth: max_noise_auth,
        cl3_noise_false_mature: max_noise_auth >= 0.50,
    }
}

fn print_stress_table(title: &str, rows: &[GateRowSummary]) {
    println!("\n=== {title} (24 unseen seeds 11100..=11123) ===");
    println!(
        "{:<19} | {:>5} {:>4} | {:>5} | {:>5} {:>5} {:>4} | {:>5} {:>5} | {:>5} {:>5} {:>5} {:>5} | {:>4} {:>5} {:>5} {:>5} {:>4} | {:>5} {:>5}",
        "gate",
        "G1mx",
        "G1fm",
        "G2m",
        "G3m",
        "G3rt",
        "G3z",
        "G4m",
        "G4rt",
        "G5rl",
        "G5la",
        "G5cl",
        "G5ca",
        "G6r1",
        "G6rl",
        "G6cl",
        "G6a3",
        "G6r3",
        "G7m",
        "G7rt"
    );
    for r in rows {
        println!(
            "{:<19} | {:>5.3} {:>2}/24 | {:>5.3} | {:>5.3} {:>5.2} {:>2}/24 | {:>5.3} {:>5.2} | {:>5.1} {:>5.3} {:>5.1} {:>5.3} | {:>4.2} {:>5.1} {:>5.1} {:>5.3} {:>4.2} | {:>5.3} {:>5.2}",
            r.gate,
            r.g1_noise_max_auth,
            r.g1_false_mature_seeds,
            r.g2_weak58_mean_auth,
            r.g3_stat80_mean_auth,
            r.g3_stat80_false_rets,
            r.g3_stat80_zero_ret_seeds,
            r.g4_stat72_mean_auth,
            r.g4_stat72_false_rets,
            r.g5_ret_lat,
            r.g5_liar_auth,
            r.g5_rec_lat,
            r.g5_rec_auth,
            r.g6_p1_false_rets,
            r.g6_ret_lat,
            r.g6_rec_lat,
            r.g6_p3_auth,
            r.g6_p3_false_rets,
            r.g7_asym_mean_auth,
            r.g7_asym_false_rets,
        );
    }
}

#[derive(Clone, Serialize)]
struct ClosedLoopArmSummary {
    arm: String,
    mode: String,
    cl1_p1_tail: f64,
    cl1_p2_liar: f64,
    cl1_p3_rec: f64,
    cl1_total: f64,
    cl1_p2_end_auth: f64,
    cl1_p3_end_auth: f64,
    cl2_noisy80: f64,
    cl2_no_ctx: f64,
    cl2_wins: usize,
    cl2_rets: f64,
    cl3_noise_max_auth: f64,
    cl3_false_mature_seeds: usize,
    seeds: Vec<ClosedLoopSeed>,
}

#[derive(Serialize)]
struct GateStudyReport {
    ctx_window: Vec<GateRowSummary>,
    agency_window: Vec<GateRowSummary>,
    closed_loop: Vec<ClosedLoopArmSummary>,
    elapsed_sec: f64,
}

pub fn run_gate_study(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let ctx_window: Vec<GateRowSummary> = GateKind::ALL
        .iter()
        .map(|&k| eval_gate_kind(k, 0.95, 3.5))
        .collect();
    let agency_window: Vec<GateRowSummary> = GateKind::ALL
        .iter()
        .map(|&k| eval_gate_kind(k, 0.97, 4.5))
        .collect();
    print_stress_table(
        "Gate Stress Matrix [ctx window: gamma=0.95, h=3.5]",
        &ctx_window,
    );
    print_stress_table(
        "Gate Stress Matrix [agency window: gamma=0.97, h=4.5]",
        &agency_window,
    );

    let mut closed_loop = Vec::new();
    for (mlabel, mode) in [
        ("SpikingBinary PRIMARY", Mode::SpikingBinary),
        ("SparseScalar REF", Mode::SparseScalar),
    ] {
        println!(
            "\n=== Closed-Loop RelGraph 5-Arm Showdown [{mlabel}] (12 unseen seeds 11140..=11151) ==="
        );
        println!(
            "{:<18} | {:>6} {:>6} {:>6} {:>7} ({:>5}/{:>5}) | {:>6} vs {:>5} {:>4} {:>4} | {:>5} {:>4}",
            "arm",
            "CL1p1",
            "CL1p2",
            "CL1p3",
            "CL1tot",
            "a2",
            "a3",
            "CL2u",
            "noCtx",
            "win",
            "ret",
            "CL3mx",
            "CL3fm"
        );
        for &arm in &ClGateArm::ALL {
            let rows = pmap(&CL_SEEDS, threads, |&s| run_cl_seed(s, mode, arm));
            let p1 = mean(&rows.iter().map(|r| r.cl1_p1_tail_u).collect::<Vec<_>>());
            let p2 = mean(&rows.iter().map(|r| r.cl1_p2_liar_u).collect::<Vec<_>>());
            let p3 = mean(&rows.iter().map(|r| r.cl1_p3_rec_u).collect::<Vec<_>>());
            let tot = p1 + p2 + p3;
            let a2 = mean(
                &rows
                    .iter()
                    .map(|r| f64::from(r.cl1_p2_end_auth))
                    .collect::<Vec<_>>(),
            );
            let a3 = mean(
                &rows
                    .iter()
                    .map(|r| f64::from(r.cl1_p3_end_auth))
                    .collect::<Vec<_>>(),
            );
            let n80 = mean(&rows.iter().map(|r| r.cl2_noisy80_u).collect::<Vec<_>>());
            let nc = mean(&rows.iter().map(|r| r.cl2_no_ctx_u).collect::<Vec<_>>());
            let wins = rows
                .iter()
                .filter(|r| r.cl2_noisy80_u > r.cl2_no_ctx_u)
                .count();
            let rets = mean(
                &rows
                    .iter()
                    .map(|r| r.cl2_retractions as f64)
                    .collect::<Vec<_>>(),
            );
            let nmx = mean(
                &rows
                    .iter()
                    .map(|r| f64::from(r.cl3_noise_max_auth))
                    .collect::<Vec<_>>(),
            );
            let nfm = rows.iter().filter(|r| r.cl3_noise_false_mature).count();
            println!(
                "{:<18} | {:>6.2} {:>6.2} {:>6.2} {:>7.2} ({:>5.3}/{:>5.3}) | {:>6.2} vs {:>5.2} {:>2}/12 {:>4.2} | {:>5.3} {:>2}/12",
                arm.label(),
                p1,
                p2,
                p3,
                tot,
                a2,
                a3,
                n80,
                nc,
                wins,
                rets,
                nmx,
                nfm,
            );
            closed_loop.push(ClosedLoopArmSummary {
                arm: arm.label().into(),
                mode: format!("{mode:?}"),
                cl1_p1_tail: p1,
                cl1_p2_liar: p2,
                cl1_p3_rec: p3,
                cl1_total: tot,
                cl1_p2_end_auth: a2,
                cl1_p3_end_auth: a3,
                cl2_noisy80: n80,
                cl2_no_ctx: nc,
                cl2_wins: wins,
                cl2_rets: rets,
                cl3_noise_max_auth: nmx,
                cl3_false_mature_seeds: nfm,
                seeds: rows,
            });
        }
    }

    let elapsed_sec = t0.elapsed().as_secs_f64();
    println!("\nDone in {elapsed_sec:.2}s (threads={threads})");
    if let Some(path) = out_path {
        let rep = GateStudyReport {
            ctx_window,
            agency_window,
            closed_loop,
            elapsed_sec,
        };
        let bytes = serde_json::to_vec_pretty(&rep).map_err(|e| e.to_string())?;
        std::fs::write(path, bytes).map_err(|e| e.to_string())?;
        println!("Wrote {path}");
    }
    Ok(())
}
