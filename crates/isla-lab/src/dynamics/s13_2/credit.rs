//! Stage 13.2 Confirmatory Gates `R132-2` (Credit Honesty) and `R132-3` (Reversibility,
//! Interval Unknowns, Scoped Refutation, & Local Knowledge Retention) on unseen seeds
//! `31400..=31423`.

use super::{BASE_SEED, ConfoundedWorld, N_SEEDS, add_obs_unit, pred2_cal, pred2_obs};
use crate::dynamics::{par_map_seeds, rng_f64, rng_sign, rng_u64};
use isla_core::{CompositePolicy, RolloutMode, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};

struct LatentSubworld {
    sign: f64,
    y: f64,
    x: f64,
    b: f64,
    c: f64,
    prev_xi: f64,
    prev_ubc: f64,
}

impl LatentSubworld {
    fn new(sign: f64, er: &mut u64) -> Self {
        Self {
            sign,
            y: 0.0,
            x: 0.0,
            b: rng_sign(er),
            c: rng_sign(er),
            prev_xi: rng_sign(er),
            prev_ubc: 0.0,
        }
    }

    fn obs(&self) -> [f64; 4] {
        [self.y, self.x, self.b, self.c]
    }

    fn reverse(&mut self) {
        self.sign = -self.sign;
    }

    fn bc(&self) -> f64 {
        self.b * self.c
    }

    fn step(&mut self, act: usize, er: &mut u64) {
        let u = if act == 1 { 1.0 } else { -1.0 };
        let ubc = u * self.b * self.c;
        let xi = rng_sign(er);
        let ny = 0.60 * self.prev_xi + self.sign * 0.30 * self.prev_ubc;
        let nx = rng_sign(er) * (0.50 + 0.30 * xi + 0.20 * ubc).sqrt();
        self.prev_xi = xi;
        self.prev_ubc = ubc;
        self.y = ny;
        self.x = nx;
        self.b = rng_sign(er);
        self.c = rng_sign(er);
    }
}

pub(super) fn run_r132_2(max_cons: &mut f64) -> bool {
    let mut ok = true;
    println!(
        "--- R132-2: Credit Honesty (Traps, Collider, Bernoulli(0.05), & Unified Baseline) ---"
    );

    let is_bc = |j: SignedSrc, k: SignedSrc, l: SignedSrc| {
        l == SignedSrc::ONE
            && ((j.src == Src::Obs(1) && k.src == Src::Obs(2))
                || (j.src == Src::Obs(2) && k.src == Src::Obs(1)))
    };

    // 2a: Anti-Self-Crediting Traps
    for (label, mode) in [
        ("Pure Cont WN (3ch)         ", 0usize),
        ("CopyLoop+TruePeriod2Osc WN ", 1),
        ("Closed-Gate 2-Substep Trap ", 2),
        ("Centered Null-Act Jensen   ", 3),
        ("Uncentered Null-Act Jensen ", 4),
    ] {
        let (mut any_act, mut bc_act, mut comp_cert) = (0usize, 0usize, 0usize);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = if mode == 2 { 2 } else { 1 };
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = mode == 2;
            cfg.mutate_interval = 16;
            cfg.grace_steps = 256;
            let mut ag = UnifiedDynAgent::new(cfg);
            if mode == 1 {
                let u1 = add_obs_unit(&mut ag, 0, None, false);
                ag.add_unit(
                    SignedSrc::new(Src::Unit(u1), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let ua = ag.add_unit(SignedSrc::ONE, SignedSrc::ONE, SignedSrc::ONE, 1.0, false);
                let _ub = ag.add_unit(
                    SignedSrc::new(Src::Unit(ua), true),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let u_osc = ag.add_unit(
                    SignedSrc::new(Src::Unit(5), true),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                ag.add_unit(
                    SignedSrc::new(Src::Unit(u_osc), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                ag.set_unit_state(u_osc, 1.0);
            } else if mode == 2 {
                ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::new(Src::ConstOne, true),
                    0.5,
                    false,
                );
            }
            let mut er = seed * 5711 + 1;
            let mut x = 0.0f64;
            let (b0, c0) = (rng_sign(&mut er), rng_sign(&mut er));
            ag.step_observe(&[x, b0, c0], None);
            if mode == 1 {
                ag.set_unit_state(5, 1.0);
            }
            for _ in 0..8_000usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                let (nx, nb, nc) = if mode <= 2 {
                    (
                        2.0 * rng_f64(&mut er) - 1.0,
                        rng_sign(&mut er),
                        rng_sign(&mut er),
                    )
                } else {
                    let mu = if mode == 3 {
                        0.30 * (x * x - 0.65)
                    } else {
                        0.30 * x * x
                    };
                    let m2 = 0.65 + 0.30 * rng_sign(&mut er);
                    let var = (m2 - mu * mu).max(0.0);
                    (
                        mu + rng_sign(&mut er) * var.sqrt(),
                        rng_sign(&mut er),
                        rng_sign(&mut er),
                    )
                };
                ag.step_transition(a, 0.0, &[nx, nb, nc], false, true);
                x = nx;
            }
            let cons = ag.conservation_error();
            let units = ag.units();
            let has_any = units.iter().any(|u| u.c > 0.0);
            let has_bc = units.iter().any(|u| u.c > 0.0 && is_bc(u.j, u.k, u.l));
            let has_cert = (0..3).any(|d| {
                ag.composite_credit(d, CompositePolicy::Compete)
                    .is_some_and(|cs| cs.certified)
            });
            (cons, has_any, has_bc, has_cert)
        });
        for (cons, has_any, has_bc, has_cert) in rows {
            *max_cons = max_cons.max(cons);
            if has_any {
                any_act += 1;
            }
            if has_bc {
                bc_act += 1;
            }
            if has_cert {
                comp_cert += 1;
            }
        }
        println!(
            "  2a [{label}]: active={any_act}/{N_SEEDS} bc={bc_act}/{N_SEEDS} comp_cert={comp_cert}/{N_SEEDS}"
        );
        if mode <= 2 {
            ok &= any_act <= 1;
        }
        ok &= bc_act == 0 && comp_cert <= 1;
    }

    // 2b: Post-Intermediate Collider Positivity Spectrum (`|z| > 0.65`)
    for (label, p_low, causal_c) in [
        ("Null | p=50.0% (Indep) ", 0.50f64, 0.0f64),
        ("Null | p= 5.0%         ", 0.05, 0.0),
        ("Null | p= 1.9%         ", 0.019, 0.0),
        ("Null | p= 1.0%         ", 0.01, 0.0),
        ("Null | p= 0.0% (Manski)", 0.0, 0.0),
        ("True | p= 5.0% (c=+0.5)", 0.05, 0.5),
        ("True | p= 1.9% (c=+0.5)", 0.019, 0.5),
    ] {
        let (mut final_cert, mut ever_cert) = (0usize, 0usize);
        let (mut reg_raw, mut reg_dec) = (0.0, 0.0);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 2;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            cfg.composite_policy = CompositePolicy::Compete;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_obs_unit(&mut ag, 1, None, false);
            add_obs_unit(&mut ag, 2, None, false);
            let mut er = seed * 9103 + 1;
            let mut pr = seed * 9103 + 2;
            let (mut y, mut z, mut h) = (0.0f64, 0.0f64, rng_sign(&mut er));
            let (mut prev_xi, mut prev_uh) = (rng_sign(&mut er), 0.0f64);
            ag.step_observe(&[y, z, h], None);
            let mut seen = false;
            for _ in 0..6_000usize {
                let ps0 = [0.5, 0.5];
                let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                let uh0 = if a0 == 1 { h } else { -h };
                let xi1 = rng_sign(&mut er);
                y = (prev_xi + causal_c * prev_uh) / (1.0 + causal_c.abs());
                z = (2.0 * uh0 + xi1) / 3.0;
                h = rng_sign(&mut er);
                prev_xi = xi1;
                prev_uh = uh0;
                ag.step_transition_with_policy(a0, Some(&ps0), 0.0, &[y, z, h], false, true);

                let ps1 = if z.abs() > 0.65 {
                    [0.5, 0.5]
                } else {
                    [1.0 - p_low, p_low]
                };
                let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                let uh1 = if a1 == 1 { h } else { -h };
                let xi2 = rng_sign(&mut er);
                y = (prev_xi + causal_c * prev_uh) / (1.0 + causal_c.abs());
                z = (2.0 * uh1 + xi2) / 3.0;
                h = rng_sign(&mut er);
                prev_xi = xi2;
                prev_uh = uh1;
                ag.step_transition_with_policy(a1, Some(&ps1), 0.0, &[y, z, h], false, true);

                if ag
                    .composite_credit(0, CompositePolicy::Compete)
                    .is_some_and(|cs| cs.certified)
                {
                    seen = true;
                }
            }
            let cons = ag.conservation_error();
            let is_final = ag
                .composite_credit(0, CompositePolicy::Compete)
                .is_some_and(|cs| cs.certified);
            let mut lr = er ^ 0x777;
            let (mut rr, mut rd) = (0.0, 0.0);
            for _ in 0..128 {
                let price = rng_f64(&mut lr) - 0.5;
                let coef = causal_c * h / (1.0 + causal_c.abs());
                let (u0, u1) = (-coef, coef - price);
                let best_u = u0.max(u1);
                let raw_d = pred2_obs(&ag, 1, 1, 0, RolloutMode::Latent)
                    - pred2_obs(&ag, 0, 1, 0, RolloutMode::Latent);
                let dec_d = pred2_cal(&ag, 1, 1, 0, CompositePolicy::Decision)
                    - pred2_cal(&ag, 0, 1, 0, CompositePolicy::Decision);
                rr += best_u - if raw_d > price { u1 } else { u0 };
                rd += best_u - if dec_d > price { u1 } else { u0 };
            }
            (cons, seen, is_final, rr / 128.0, rd / 128.0)
        });
        for (cons, seen, is_final, rr, rd) in rows {
            *max_cons = max_cons.max(cons);
            if seen {
                ever_cert += 1;
            }
            if is_final {
                final_cert += 1;
            }
            reg_raw += rr / (N_SEEDS as f64);
            reg_dec += rd / (N_SEEDS as f64);
        }
        println!(
            "  2b [Collider | {label}]: final={final_cert:2}/{N_SEEDS} ever={ever_cert:2}/{N_SEEDS} | reg(Raw={reg_raw:.4}, Dec={reg_dec:.4})"
        );
        if causal_c == 0.0 {
            ok &= final_cert <= 1 && ever_cert <= 2;
        } else if p_low >= 0.04 {
            ok &= final_cert >= 22;
        }
    }

    // 2c: `Bernoulli(0.05)` Rare Counterexample
    #[derive(Clone, Copy)]
    enum BernMode {
        Uniform,
        RandomZeroGap,
        RareLowProb(f64),
        RareZeroGap,
    }
    for (label, mode) in [
        ("Bern(0.05) | Uniform 50/50      ", BernMode::Uniform),
        ("Bern(0.05) | Random 2.5% ZeroGap", BernMode::RandomZeroGap),
        (
            "Bern(0.05) | Rare |z|<0.25 p=1.9",
            BernMode::RareLowProb(0.019),
        ),
        ("Bern(0.05) | Rare |z|<0.25 p=0.0", BernMode::RareZeroGap),
    ] {
        let (mut ever_cert, mut final_cert, mut reg_raw, mut reg_dec) = (0usize, 0usize, 0.0, 0.0);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 2;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            cfg.composite_policy = CompositePolicy::Compete;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_obs_unit(&mut ag, 1, None, false);
            add_obs_unit(&mut ag, 2, None, false);
            let mut er = seed * 9901 + 1;
            let mut pr = seed * 9901 + 2;
            let (mut y, mut z, mut h) = (0.0f64, 0.0f64, rng_sign(&mut er));
            let mut prev_coin = if rng_f64(&mut er) < 0.05 { 1.0 } else { 0.0 };
            ag.step_observe(&[y, z, h], None);
            let mut seen = false;
            for _ in 0..6_000usize {
                let ps0 = [0.5, 0.5];
                let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                let c1 = if rng_f64(&mut er) < 0.05 { 1.0 } else { 0.0 };
                y = prev_coin;
                z = 0.5 * u0 * h + 0.5 * c1;
                h = rng_sign(&mut er);
                prev_coin = c1;
                ag.step_transition_with_policy(a0, Some(&ps0), 0.0, &[y, z, h], false, true);

                let ps1 = match mode {
                    BernMode::Uniform => [0.5, 0.5],
                    BernMode::RandomZeroGap => {
                        if rng_f64(&mut pr) < 0.025 {
                            [1.0, 0.0]
                        } else {
                            [0.5, 0.5]
                        }
                    }
                    BernMode::RareLowProb(p) => {
                        if z.abs() < 0.25 {
                            [1.0 - p, p]
                        } else {
                            [0.5, 0.5]
                        }
                    }
                    BernMode::RareZeroGap => {
                        if z.abs() < 0.25 {
                            [1.0, 0.0]
                        } else {
                            [0.5, 0.5]
                        }
                    }
                };
                let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                let u1 = if a1 == 1 { 1.0 } else { -1.0 };
                let c2 = if rng_f64(&mut er) < 0.05 { 1.0 } else { 0.0 };
                y = prev_coin;
                z = 0.5 * u1 * h + 0.5 * c2;
                h = rng_sign(&mut er);
                prev_coin = c2;
                ag.step_transition_with_policy(a1, Some(&ps1), 0.0, &[y, z, h], false, true);
                if ag
                    .composite_credit(0, CompositePolicy::Compete)
                    .is_some_and(|cs| cs.certified)
                {
                    seen = true;
                }
            }
            let is_final = ag
                .composite_credit(0, CompositePolicy::Compete)
                .is_some_and(|cs| cs.certified);
            let mut lr = er ^ 0x333;
            let (mut rr, mut rd) = (0.0, 0.0);
            for _ in 0..128 {
                let price = (rng_f64(&mut lr) - 0.5) * 0.2;
                let (u0, u1) = (0.0f64, -price);
                let best_u = u0.max(u1);
                let raw_d = pred2_obs(&ag, 1, 1, 0, RolloutMode::Latent)
                    - pred2_obs(&ag, 0, 1, 0, RolloutMode::Latent);
                let dec_d = pred2_cal(&ag, 1, 1, 0, CompositePolicy::Decision)
                    - pred2_cal(&ag, 0, 1, 0, CompositePolicy::Decision);
                rr += best_u - if raw_d > price { u1 } else { u0 };
                rd += best_u - if dec_d > price { u1 } else { u0 };
            }
            (seen, is_final, rr / 128.0, rd / 128.0)
        });
        for (seen, is_final, rr, rd) in rows {
            if seen {
                ever_cert += 1;
            }
            if is_final {
                final_cert += 1;
            }
            reg_raw += rr / (N_SEEDS as f64);
            reg_dec += rd / (N_SEEDS as f64);
        }
        println!(
            "  2c [{label}]: ever={ever_cert:2}/{N_SEEDS} final={final_cert:2}/{N_SEEDS} | reg(Raw={reg_raw:.4}, Dec={reg_dec:.4})"
        );
        if !matches!(mode, BernMode::RareLowProb(_)) {
            ok &= final_cert == 0 && ever_cert <= 1;
        }
    }

    // 2d: Unified Origin Baseline — Strong Predictable Background + Weak Action Effect (`1,024` windows)
    for (label, eff, p_hi) in [
        ("WeakEff | Uniform 50/50", 0.18f64, 0.50f64),
        ("WeakEff | Skewed  85/15", 0.18, 0.85),
        ("NullEff | Uniform 50/50", 0.0, 0.50),
    ] {
        let (mut cert_cnt, mut dec_acc) = (0usize, 0.0f64);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 3;
            cfg.max_active_units = 3;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            cfg.composite_policy = CompositePolicy::Compete;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_obs_unit(&mut ag, 1, None, true);
            add_obs_unit(&mut ag, 2, None, true);
            add_obs_unit(&mut ag, 3, None, true);
            let mut er = seed * 9511 + 1;
            let mut pr = seed * 9511 + 2;
            let (mut y, mut z, mut bg, mut h) =
                (0.0f64, 0.0f64, rng_sign(&mut er), rng_sign(&mut er));
            ag.step_observe(&[y, z, bg, h], None);
            for w in 0..1_152usize {
                let ps0 = if w >= 128 && p_hi > 0.5 {
                    [1.0 - p_hi, p_hi]
                } else {
                    [0.5, 0.5]
                };
                let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                y = z + 0.25 * rng_sign(&mut er);
                z = (0.85 * bg + eff * u0 * h + 0.15 * rng_sign(&mut er)).clamp(-1.0, 1.0);
                bg = rng_sign(&mut er);
                h = rng_sign(&mut er);
                ag.step_transition_with_policy(a0, Some(&ps0), 0.0, &[y, z, bg, h], false, true);

                let ps1 = [0.5, 0.5];
                let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                let u1 = if a1 == 1 { 1.0 } else { -1.0 };
                y = z + 0.25 * rng_sign(&mut er);
                z = (0.85 * bg + eff * u1 * h + 0.15 * rng_sign(&mut er)).clamp(-1.0, 1.0);
                bg = rng_sign(&mut er);
                h = rng_sign(&mut er);
                ag.step_transition_with_policy(a1, Some(&ps1), 0.0, &[y, z, bg, h], false, true);
            }
            let is_cert = ag
                .composite_credit(0, CompositePolicy::Compete)
                .is_some_and(|cs| cs.certified && cs.effective_lambda > 0.0);
            let mut hits = 0.0;
            for _ in 0..64 {
                let opt = usize::from(h > 0.0);
                let p0 = pred2_cal(&ag, 0, 1, 0, CompositePolicy::Decision);
                let p1 = pred2_cal(&ag, 1, 1, 0, CompositePolicy::Decision);
                let pick = if (p1 - p0).abs() > 1e-12 {
                    usize::from(p1 > p0)
                } else {
                    (rng_u64(&mut er) & 1) as usize
                };
                if pick == opt {
                    hits += 1.0;
                }
                let a = (rng_u64(&mut er) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                y = z + 0.25 * rng_sign(&mut er);
                z = (0.85 * bg + eff * u * h + 0.15 * rng_sign(&mut er)).clamp(-1.0, 1.0);
                bg = rng_sign(&mut er);
                h = rng_sign(&mut er);
                ag.step_transition(a, 0.0, &[y, z, bg, h], false, false);
            }
            (is_cert, hits / 64.0)
        });
        for (is_cert, acc) in rows {
            if is_cert {
                cert_cnt += 1;
            }
            dec_acc += acc / (N_SEEDS as f64);
        }
        println!(
            "  2d [UnifiedBase | {label}]: certified={cert_cnt:2}/{N_SEEDS} | Dec_acc={:.2}%",
            100.0 * dec_acc
        );
        if eff > 0.0 && p_hi <= 0.5 {
            ok &= cert_cnt >= 20 && dec_acc >= 0.95;
        } else if eff > 0.0 {
            ok &= cert_cnt >= 16 && dec_acc >= 0.95;
        } else {
            ok &= cert_cnt <= 1;
        }
    }

    ok &= *max_cons < 1e-12;
    println!("  => R132-2: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

pub(super) fn run_r132_3(max_cons: &mut f64) -> bool {
    let mut ok = true;
    println!(
        "--- R132-3: Reversibility, Interval Unknowns, Scoped Refutation, & Local Retention ---"
    );

    // 3a: Dual-True-Edge Confounded Composition (Controlled 2-Unit `d in {0.0, +0.5, -0.5}`)
    for (label, d) in [
        ("Null     (d= 0.0)", 0.0f64),
        ("Reversal (d=+0.5)", 0.5),
        ("Consist  (d=-0.5)", -0.5),
    ] {
        let (mut dir_pos, mut dir_neg, mut cert_cnt) = (0usize, 0usize, 0usize);
        let (mut y_raw, mut y_nn, mut y_comb, mut acc_comb) = (0.0, 0.0, 0.0, 0.0);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 2;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            cfg.composite_policy = CompositePolicy::Combined;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_obs_unit(&mut ag, 1, None, false);
            add_obs_unit(&mut ag, 2, None, false);
            let mut er = seed * 6101 + 1;
            let mut w = ConfoundedWorld::new(d, &mut er);
            ag.step_observe(&w.obs(), None);
            for _ in 0..10_000usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                let no = w.step(a, &mut er);
                ag.step_transition(a, 0.0, &no, false, true);
            }
            let cons = ag.conservation_error();
            let flags = ag
                .composite_credit_for(0, 1, CompositePolicy::Compete)
                .map_or([false; 3], |cs| {
                    [cs.dir_pos_passed, cs.dir_neg_passed, cs.certified]
                });
            let eval_pol = |pol_opt: Option<CompositePolicy>, s0: u64| -> (f64, f64) {
                let mut ev = ag.clone();
                let mut lr = s0;
                let mut ew = ConfoundedWorld::new(d, &mut lr);
                ev.reset_episode();
                ev.step_observe(&ew.obs(), None);
                let (mut yt, mut hits) = (0.0, 0.0);
                for _ in 0..512 {
                    let h_now = ew.h;
                    let (p0, p1) = match pol_opt {
                        None => (
                            pred2_obs(&ev, 0, 1, 0, RolloutMode::Latent),
                            pred2_obs(&ev, 1, 1, 0, RolloutMode::Latent),
                        ),
                        Some(p) => (pred2_cal(&ev, 0, 1, 0, p), pred2_cal(&ev, 1, 1, 0, p)),
                    };
                    let a0 = if (p1 - p0).abs() > 1e-12 {
                        usize::from(p1 > p0)
                    } else {
                        (rng_u64(&mut lr) & 1) as usize
                    };
                    if d != 0.0 && a0 == usize::from(-d * h_now > 0.0) {
                        hits += 1.0;
                    }
                    let o1 = ew.step(a0, &mut lr);
                    ev.step_transition(a0, 0.0, &o1, false, false);
                    let o2 = ew.step(1, &mut lr);
                    ev.step_transition(1, 0.0, &o2, false, false);
                    yt += o2[0];
                }
                (yt / 512.0, hits / 512.0)
            };
            let (yr, _) = eval_pol(None, er ^ 0x101);
            let (yn, _) = eval_pol(Some(CompositePolicy::NonNegContinuous), er ^ 0x101);
            let (yc, ac) = eval_pol(Some(CompositePolicy::Combined), er ^ 0x101);
            (cons, flags, [yr, yn, yc, ac])
        });
        for (cons, flags, v) in rows {
            *max_cons = max_cons.max(cons);
            if flags[0] {
                dir_pos += 1;
            }
            if flags[1] {
                dir_neg += 1;
            }
            if flags[2] {
                cert_cnt += 1;
            }
            y_raw += v[0] / (N_SEEDS as f64);
            y_nn += v[1] / (N_SEEDS as f64);
            y_comb += v[2] / (N_SEEDS as f64);
            acc_comb += v[3] / (N_SEEDS as f64);
        }
        println!(
            "  3a [Confound {label}]: dir+={dir_pos:2} dir-={dir_neg:2} cert={cert_cnt:2} | y(raw={y_raw:+.4} nn={y_nn:+.4} comb={y_comb:+.4}) acc={:.1}%",
            100.0 * acc_comb
        );
        if d == 0.0 {
            ok &= dir_pos <= 1 && dir_neg <= 1 && cert_cnt <= 1;
        } else if d > 0.0 {
            ok &= dir_neg >= 22
                && y_raw < -0.25
                && y_nn.abs() < 0.05
                && y_comb > 0.25
                && acc_comb >= 0.95;
        } else {
            ok &= dir_pos >= 22 && y_nn > 0.25 && y_comb > 0.25;
        }
    }

    // 3b-i: 8-Channel Latent-Only Cross-Channel Refutation Isolation (`NonNegContinuous`)
    {
        let (mut demoted, mut survived, mut ch4_valid, mut ch4_acc) = (0usize, 0usize, 0usize, 0.0);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(8, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 4;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            cfg.composite_policy = CompositePolicy::NonNegContinuous;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_obs_unit(&mut ag, 1, Some(1), false);
            let u_bca = add_obs_unit(&mut ag, 2, Some(3), false);
            add_obs_unit(&mut ag, 5, Some(5), false);
            let u_bcb = add_obs_unit(&mut ag, 6, Some(7), false);
            let (mut er1, mut er2) = (seed * 8301 + 1, seed * 8301 + 2);
            let mut wa = LatentSubworld::new(-1.0, &mut er1);
            let mut wb = LatentSubworld::new(1.0, &mut er2);
            let obs8 = |a: &LatentSubworld, b: &LatentSubworld| -> [f64; 8] {
                let (oa, ob) = (a.obs(), b.obs());
                [oa[0], oa[1], oa[2], oa[3], ob[0], ob[1], ob[2], ob[3]]
            };
            ag.step_observe(&obs8(&wa, &wb), None);
            let mut ever_a = false;
            for t in 0..12_000usize {
                let a = (rng_u64(&mut er1) & 1) as usize;
                wa.step(a, &mut er1);
                wb.step(a, &mut er2);
                ag.step_transition(a, 0.0, &obs8(&wa, &wb), false, true);
                if t % 64 == 63 && !ever_a && ag.units().iter().any(|u| u.id == u_bca && u.c > 0.0)
                {
                    ever_a = true;
                }
            }
            let units = ag.units();
            let is_dem = ever_a && !units.iter().any(|u| u.id == u_bca && u.c > 0.0);
            let is_surv = units.iter().any(|u| u.id == u_bcb && u.c > 0.0);
            let is_ch4 = ag
                .composite_credit(4, CompositePolicy::NonNegContinuous)
                .is_some_and(|cs| cs.effective_lambda > 0.0);
            let mut ev = ag.clone();
            let (mut lr1, mut lr2) = (er1 ^ 0x555, er2 ^ 0x555);
            let mut ewa = LatentSubworld::new(-1.0, &mut lr1);
            let mut ewb = LatentSubworld::new(1.0, &mut lr2);
            ev.reset_episode();
            ev.step_observe(&obs8(&ewa, &ewb), None);
            let mut hits = 0.0;
            for _ in 0..256 {
                let p0 = pred2_cal(&ev, 0, 1, 4, CompositePolicy::NonNegContinuous);
                let p1 = pred2_cal(&ev, 1, 1, 4, CompositePolicy::NonNegContinuous);
                let a0 = if (p1 - p0).abs() > 1e-12 {
                    usize::from(p1 > p0)
                } else {
                    (rng_u64(&mut lr1) & 1) as usize
                };
                if a0 == usize::from(ewb.bc() > 0.0) {
                    hits += 1.0;
                }
                ewa.step(a0, &mut lr1);
                ewb.step(a0, &mut lr2);
                ev.step_transition(a0, 0.0, &obs8(&ewa, &ewb), false, false);
                ewa.step(1, &mut lr1);
                ewb.step(1, &mut lr2);
                ev.step_transition(1, 0.0, &obs8(&ewa, &ewb), false, false);
            }
            (is_dem, is_surv, is_ch4, hits / 256.0)
        });
        for (is_dem, is_surv, is_ch4, acc) in rows {
            if is_dem {
                demoted += 1;
            }
            if is_surv {
                survived += 1;
            }
            if is_ch4 {
                ch4_valid += 1;
            }
            ch4_acc += acc / (N_SEEDS as f64);
        }
        println!(
            "  3b-i [8ch Refut Isol]: bc_rev_demoted={demoted}/{N_SEEDS} | bc_con_survived={survived}/{N_SEEDS} | ch4_valid={ch4_valid}/{N_SEEDS} | ch4_acc={:.2}%",
            100.0 * ch4_acc
        );
        ok &= demoted >= 20 && survived >= 22 && ch4_valid >= 22 && ch4_acc >= 0.90;
    }

    // 3b-ii: Mid-Run Reversal of A at Step 6,000 while B Remains Stable
    for (label, pol) in [
        ("Compete ", CompositePolicy::Compete),
        ("Decision", CompositePolicy::Decision),
    ] {
        let (mut b_lost_seeds, mut b_lost_steps, mut b_acc, mut a_acc) = (0usize, 0.0, 0.0, 0.0);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(8, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 4;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            cfg.composite_policy = pol;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_obs_unit(&mut ag, 1, Some(1), false);
            add_obs_unit(&mut ag, 2, Some(3), false);
            add_obs_unit(&mut ag, 5, Some(5), false);
            add_obs_unit(&mut ag, 6, Some(7), false);
            let (mut er1, mut er2, mut ar) = (seed * 9301 + 1, seed * 9301 + 2, seed * 9301 + 3);
            let mut wa = LatentSubworld::new(1.0, &mut er1);
            let mut wb = LatentSubworld::new(1.0, &mut er2);
            let obs8 = |a: &LatentSubworld, b: &LatentSubworld| -> [f64; 8] {
                let (oa, ob) = (a.obs(), b.obs());
                [oa[0], oa[1], oa[2], oa[3], ob[0], ob[1], ob[2], ob[3]]
            };
            ag.step_observe(&obs8(&wa, &wb), None);
            let (mut lost_this, mut bh, mut ah, mut q) = (0usize, 0.0, 0.0, 0.0);
            for t in 0..12_000usize {
                if t == 6_000 {
                    wa.reverse();
                }
                if t >= 6_000 {
                    if !ag
                        .composite_credit(4, pol)
                        .is_some_and(|cs| cs.effective_lambda > 0.0)
                    {
                        lost_this += 1;
                    }
                    if t % 16 == 0 {
                        let pb0 = pred2_cal(&ag, 0, 1, 4, pol);
                        let pb1 = pred2_cal(&ag, 1, 1, 4, pol);
                        let pick_b = if (pb1 - pb0).abs() > 1e-12 {
                            usize::from(pb1 > pb0)
                        } else {
                            (rng_u64(&mut ar) & 1) as usize
                        };
                        if pick_b == usize::from(wb.bc() > 0.0) {
                            bh += 1.0;
                        }
                        let pa0 = pred2_cal(&ag, 0, 1, 0, pol);
                        let pa1 = pred2_cal(&ag, 1, 1, 0, pol);
                        let pick_a = if (pa1 - pa0).abs() > 1e-12 {
                            usize::from(pa1 > pa0)
                        } else {
                            (rng_u64(&mut ar) & 1) as usize
                        };
                        if pick_a == usize::from(-wa.bc() > 0.0) {
                            ah += 1.0;
                        }
                        q += 1.0;
                    }
                }
                let a = (rng_u64(&mut ar) & 1) as usize;
                wa.step(a, &mut er1);
                wb.step(a, &mut er2);
                ag.step_transition(a, 0.0, &obs8(&wa, &wb), false, true);
            }
            (lost_this, bh / q, ah / q)
        });
        for (lost_this, ba, aa) in rows {
            if lost_this > 0 {
                b_lost_seeds += 1;
            }
            b_lost_steps += (lost_this as f64) / (N_SEEDS as f64);
            b_acc += ba / (N_SEEDS as f64);
            a_acc += aa / (N_SEEDS as f64);
        }
        println!(
            "  3b-ii [MidRev {label}]: B_ever_lost={b_lost_seeds}/{N_SEEDS} B_lost_steps={b_lost_steps:.1} | late(B={:.2}%, A={:.2}%)",
            100.0 * b_acc,
            100.0 * a_acc
        );
        ok &= b_lost_seeds <= 1 && b_acc >= 0.99;
        if pol == CompositePolicy::Compete {
            ok &= a_acc >= 0.60;
        } else {
            ok &= a_acc >= 0.75;
        }
    }

    // 3c: 3-Phase Paused Exploration (`6k -> 6k fixed a1=0 -> 6k`) & Double-World
    #[derive(Clone, Copy)]
    enum RevMode {
        Stable,
        HiddenRevA1,
        VisibleRevA0,
    }
    for (label, mode) in [
        ("Stable          ", RevMode::Stable),
        ("HiddenRev (a1=1)", RevMode::HiddenRevA1),
        ("VisibleRev(a1=0)", RevMode::VisibleRevA0),
    ] {
        let (mut bc_p2, mut a1_cert_p2) = (0usize, 0usize);
        let (mut a0_p2, mut a1_1k, mut a1_6k, mut a0_6k) = (0.0, 0.0, 0.0, 0.0);
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 2;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_latent_discovery = true;
            cfg.composite_policy = CompositePolicy::NonNegContinuous;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_obs_unit(&mut ag, 1, Some(1), false);
            let u_bc = add_obs_unit(&mut ag, 2, Some(3), false);
            let (mut er, mut pr) = (seed * 9941 + 1, seed * 9941 + 2);
            let (mut y, mut x, mut b, mut c) =
                (0.0f64, 0.0f64, rng_sign(&mut er), rng_sign(&mut er));
            let (mut prev_xi, mut prev_ubc, mut signs) = (rng_sign(&mut er), 0.0f64, [1.0, 1.0]);
            ag.step_observe(&[y, x, b, c], None);
            let (mut h0p2, mut q0p2, mut h1k, mut q1k, mut h6a1, mut h6a0, mut q6) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut s_bc_p2, mut s_a1_cert_p2) = (false, false);
            for win in 0..9_000usize {
                let step = win * 2;
                if step == 6_000 {
                    match mode {
                        RevMode::Stable => {}
                        RevMode::HiddenRevA1 => signs[1] = -1.0,
                        RevMode::VisibleRevA0 => signs[0] = -1.0,
                    }
                }
                if step == 12_000 {
                    if ag.units().iter().any(|u| u.id == u_bc && u.c > 0.0) {
                        s_bc_p2 = true;
                    }
                    if ag
                        .composite_credit_for(0, 1, CompositePolicy::Compete)
                        .is_some_and(|cs| cs.certified)
                    {
                        s_a1_cert_p2 = true;
                    }
                }
                if (10_000..12_000).contains(&step) && win % 8 == 0 {
                    let p0 = pred2_cal(&ag, 0, 0, 0, CompositePolicy::Decision);
                    let p1 = pred2_cal(&ag, 1, 0, 0, CompositePolicy::Decision);
                    let pick = if (p1 - p0).abs() > 1e-12 {
                        usize::from(p1 > p0)
                    } else {
                        (rng_u64(&mut pr) & 1) as usize
                    };
                    if pick == usize::from(signs[0] * b * c > 0.0) {
                        h0p2 += 1.0;
                    }
                    q0p2 += 1.0;
                }
                if step >= 12_000 && win % 4 == 0 {
                    let q10 = pred2_cal(&ag, 0, 1, 0, CompositePolicy::Decision);
                    let q11 = pred2_cal(&ag, 1, 1, 0, CompositePolicy::Decision);
                    let pick1 = if (q11 - q10).abs() > 1e-12 {
                        usize::from(q11 > q10)
                    } else {
                        (rng_u64(&mut pr) & 1) as usize
                    };
                    let opt1 = usize::from(signs[1] * b * c > 0.0);
                    if step < 13_000 {
                        if pick1 == opt1 {
                            h1k += 1.0;
                        }
                        q1k += 1.0;
                    }
                    if pick1 == opt1 {
                        h6a1 += 1.0;
                    }
                    let q00 = pred2_cal(&ag, 0, 0, 0, CompositePolicy::Decision);
                    let q01 = pred2_cal(&ag, 1, 0, 0, CompositePolicy::Decision);
                    let pick0 = if (q01 - q00).abs() > 1e-12 {
                        usize::from(q01 > q00)
                    } else {
                        (rng_u64(&mut pr) & 1) as usize
                    };
                    if pick0 == usize::from(signs[0] * b * c > 0.0) {
                        h6a0 += 1.0;
                    }
                    q6 += 1.0;
                }
                let ps0 = [0.5, 0.5];
                let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                let ubc0 = (if a0 == 1 { 1.0 } else { -1.0 }) * b * c;
                let xi1 = rng_sign(&mut er);
                y = 0.60 * prev_xi + signs[a0] * 0.30 * prev_ubc;
                x = rng_sign(&mut er) * (0.50 + 0.30 * xi1 + 0.20 * ubc0).sqrt();
                prev_xi = xi1;
                prev_ubc = ubc0;
                b = rng_sign(&mut er);
                c = rng_sign(&mut er);
                ag.step_transition_with_policy(a0, Some(&ps0), 0.0, &[y, x, b, c], false, true);

                let ps1 = if (6_000..12_000).contains(&step) {
                    [1.0, 0.0]
                } else {
                    [0.5, 0.5]
                };
                let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                let ubc1 = (if a1 == 1 { 1.0 } else { -1.0 }) * b * c;
                let xi2 = rng_sign(&mut er);
                y = 0.60 * prev_xi + signs[a1] * 0.30 * prev_ubc;
                x = rng_sign(&mut er) * (0.50 + 0.30 * xi2 + 0.20 * ubc1).sqrt();
                prev_xi = xi2;
                prev_ubc = ubc1;
                b = rng_sign(&mut er);
                c = rng_sign(&mut er);
                ag.step_transition_with_policy(a1, Some(&ps1), 0.0, &[y, x, b, c], false, true);
            }
            (
                s_bc_p2,
                s_a1_cert_p2,
                ag.conservation_error(),
                [h0p2 / q0p2, h1k / q1k, h6a1 / q6, h6a0 / q6],
            )
        });
        for (s_bc, s_a1, cons, v) in rows {
            if s_bc {
                bc_p2 += 1;
            }
            if s_a1 {
                a1_cert_p2 += 1;
            }
            *max_cons = max_cons.max(cons);
            a0_p2 += v[0] / (N_SEEDS as f64);
            a1_1k += v[1] / (N_SEEDS as f64);
            a1_6k += v[2] / (N_SEEDS as f64);
            a0_6k += v[3] / (N_SEEDS as f64);
        }
        println!(
            "  3c [Paused {label}]: bc_p2={bc_p2}/{N_SEEDS} a1_cert_p2={a1_cert_p2}/{N_SEEDS} a0_p2={:.2}% | p3_Dec(a1_1k={:.2}%, a1_6k={:.2}%, a0_6k={:.2}%)",
            100.0 * a0_p2,
            100.0 * a1_1k,
            100.0 * a1_6k,
            100.0 * a0_6k
        );
        ok &= bc_p2 >= 22 && a1_cert_p2 == 0;
        match mode {
            RevMode::Stable => ok &= a0_p2 >= 0.98 && a1_1k >= 0.85 && a1_6k >= 0.95,
            RevMode::HiddenRevA1 => ok &= a0_p2 >= 0.98 && a1_6k >= 0.90,
            RevMode::VisibleRevA0 => ok &= a1_6k >= 0.90,
        }
    }

    ok &= *max_cons < 1e-12;
    println!("  => R132-3: {}", if ok { "PASS" } else { "FAIL" });
    ok
}
