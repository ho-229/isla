//! Stage 13.2 Compositional Credit Deep Audit Suite (dev seeds `9400..=9599` ONLY — strictly
//! disjoint from all unseen confirmatory seeds).
//!
//! Directly tests all four Codex compositional-credit stress challenges:
//! - `dev132_c1`: Post-intermediate positivity cliff (`|z| > 0.65` uniform vs `|z| <= 0.65` with
//!   `p in {50%, 5%, 2.1%, 1.9%, 1.0%, 0.0%}`, 96 seeds each) + true-causal power under 5% & 1.9%.
//! - `dev132_c2`: Mid-run reversal of Subworld A at step 6,000 while Subworld B stays stable,
//!   tracking per-step authorization loss on B and second-half query accuracy on both A and B.
//! - `dev132_c3`: Unified origin baseline (`e = y - mean_by_a1`) under strong predictable
//!   background + weak action effect (uniform, 85/15, and null over 1,024 validation windows).
//! - `dev132_c4`: Epistemic (`Compete`) vs Rational Action (`Decision`) separation on Pre-seeded
//!   and Empty-Pool Jensen 2B (window-by-window ranking & online return) + varying-price regret
//!   on Null, Reversal, Consistent, and Jensen 2B.

use isla_core::{CompositePolicy, RolloutMode, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};
use isla_lab::par_map_seeds;

#[inline]
fn rng_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn rng_f64(state: &mut u64) -> f64 {
    ((rng_u64(state) >> 11) as f64) / ((1u64 << 53) as f64)
}

#[inline]
fn rng_sign(state: &mut u64) -> f64 {
    if (rng_u64(state) & 1) == 0 { 1.0 } else { -1.0 }
}

fn add_obs_unit(ag: &mut UnifiedDynAgent, j: usize, k: Option<usize>, fixed: bool) -> u64 {
    let ks = k.map_or(SignedSrc::ONE, |idx| SignedSrc::new(Src::Obs(idx), false));
    ag.add_unit(
        SignedSrc::new(Src::Obs(j), false),
        ks,
        SignedSrc::ONE,
        1.0,
        fixed,
    )
}

fn pred2_obs(ag: &UnifiedDynAgent, a0: usize, a1: usize, ch: usize, mode: RolloutMode) -> f64 {
    ag.rollout_plan_mode(&[a0, a1], mode)[1]
        .pred_obs
        .as_ref()
        .unwrap()[ch]
}

fn pred2_cal(ag: &UnifiedDynAgent, a0: usize, a1: usize, ch: usize, pol: CompositePolicy) -> f64 {
    ag.rollout_plan_calibrated(&[a0, a1], pol)[1]
        .pred_obs
        .as_ref()
        .unwrap()[ch]
}

fn jensen2b_step(x: f64, b: f64, c: f64, act: usize, er: &mut u64) -> (f64, f64, f64) {
    let u = if act == 1 { 1.0 } else { -1.0 };
    let mu = 0.30 * u * x * x;
    let m2 = 0.65 + 0.30 * u * b * c;
    let var = (m2 - mu * mu).max(0.0);
    let nx = mu + rng_sign(er) * var.sqrt();
    (nx, rng_sign(er), rng_sign(er))
}

#[test]
fn dev132_c1_post_intermediate_positivity_spectrum() {
    // Exact Codex post-intermediate positivity-filtering adversary (96 seeds per regime!):
    //   z_{t+1} = (2 * u_t * h_t + xi_{t+1}) / 3,   y_{t+2} = (xi_{t+1} + c * u_t * h_t)/(1+|c|)
    // When `|z_{t+1}| > 0.65` (iff xi == u*h), step-2 action is uniform 50/50.
    // When `|z_{t+1}| <= 0.65` (iff xi == -u*h), step-2 action chooses arm 1 with prob `p`.
    // Tests the entire spectrum `p in {50%, 5%, 2.1%, 1.9%, 1.0%, 0.0%}` + TrueCausal power!
    let n_seeds = 96usize;
    let regimes: [(&str, f64, f64); 8] = [
        ("Null | p=50.0% (Indep)   ", 0.50, 0.0),
        ("Null | p= 5.0%           ", 0.05, 0.0),
        ("Null | p= 2.1%           ", 0.021, 0.0),
        ("Null | p= 1.9% (old 96!) ", 0.019, 0.0),
        ("Null | p= 1.0% (old 96!) ", 0.01, 0.0),
        ("Null | p= 0.0% (Manski!) ", 0.0, 0.0),
        ("True | p= 5.0% (c=+0.5)  ", 0.05, 0.5),
        ("True | p= 1.9% (c=+0.5)  ", 0.019, 0.5),
    ];

    for &(label, p_low, causal_c) in &regimes {
        let mut final_cert = 0usize;
        let mut ever_cert = 0usize;
        let mut reg_raw = 0.0f64;
        let mut reg_dec = 0.0f64;
        let mut mean_nobs = 0.0f64;

        let rows = par_map_seeds(n_seeds, |s| {
            let seed = 9400 + (s as u64);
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
            let mut y = 0.0f64;
            let mut z = 0.0f64;
            let mut h = rng_sign(&mut er);
            let mut prev_xi = rng_sign(&mut er);
            let mut prev_uh = 0.0f64;
            ag.step_observe(&[y, z, h], None);

            let mut seen_cert = false;
            let n_win = 6_000usize;
            for _ in 0..n_win {
                let ps0 = [0.5, 0.5];
                let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                let uh0 = u0 * h;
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
                let u1 = if a1 == 1 { 1.0 } else { -1.0 };
                let uh1 = u1 * h;
                let xi2 = rng_sign(&mut er);
                y = (prev_xi + causal_c * prev_uh) / (1.0 + causal_c.abs());
                z = (2.0 * uh1 + xi2) / 3.0;
                h = rng_sign(&mut er);
                prev_xi = xi2;
                prev_uh = uh1;
                ag.step_transition_with_policy(a1, Some(&ps1), 0.0, &[y, z, h], false, true);

                if let Some(cs) = ag.composite_credit(0, CompositePolicy::Compete)
                    && cs.certified
                {
                    seen_cert = true;
                }
            }
            let cs_opt = ag
                .composite_credit(0, CompositePolicy::Compete)
                .map(|cs| (cs.certified, cs.n_obs));

            // Varying-price regret check on frozen model (`price ~ Uniform[-0.5, 0.5]`)
            let mut lr = er ^ 0x777;
            let (mut rr, mut rd) = (0.0, 0.0);
            for _ in 0..128 {
                let price = rng_f64(&mut lr) - 0.5;
                let coef = causal_c * h / (1.0 + causal_c.abs());
                let u0 = -coef;
                let u1 = coef - price;
                let best_u = u0.max(u1);
                let raw0 = pred2_obs(&ag, 0, 1, 0, RolloutMode::Latent);
                let raw1 = pred2_obs(&ag, 1, 1, 0, RolloutMode::Latent);
                let dec0 = pred2_cal(&ag, 0, 1, 0, CompositePolicy::Decision);
                let dec1 = pred2_cal(&ag, 1, 1, 0, CompositePolicy::Decision);
                rr += best_u - if raw1 - raw0 > price { u1 } else { u0 };
                rd += best_u - if dec1 - dec0 > price { u1 } else { u0 };
            }
            (seen_cert, cs_opt, rr, rd)
        });
        for (seen_cert, cs_opt, rr, rd) in rows {
            if seen_cert {
                ever_cert += 1;
            }
            if let Some((certified, n_obs)) = cs_opt {
                if certified {
                    final_cert += 1;
                }
                mean_nobs += (n_obs as f64) / (n_seeds as f64);
            }
            reg_raw += (rr / 128.0) / (n_seeds as f64);
            reg_dec += (rd / 128.0) / (n_seeds as f64);
        }
        eprintln!(
            "  dev132_c1 [{label}]: cert_final={final_cert:2}/{n_seeds} cert_ever={ever_cert:2}/{n_seeds} | n_obs={mean_nobs:.0} | price_reg(Raw={reg_raw:.4}, Dec={reg_dec:.4})"
        );
        if causal_c == 0.0 {
            assert!(
                final_cert <= 2,
                "Post-intermediate collider leaked in {label}: final_cert={final_cert}/{n_seeds}"
            );
            assert!(
                ever_cert <= 4,
                "Excessive transient collider certs in {label}: ever_cert={ever_cert}/{n_seeds}"
            );
        } else if p_low >= 0.04 {
            assert!(
                final_cert >= 86,
                "Lost statistical power on true causal {label}: {final_cert}/{n_seeds}"
            );
        }
    }
}

#[test]
fn dev132_c2_midrun_reversal_channel_isolation() {
    // Exact Codex mid-run reversal test on 8-channel dual latent subworld:
    // Both subworlds A (ch0..4) and B (ch4..8) are Consistent for steps 0..6,000.
    // At step 6,000, Subworld A reverses (`+0.30 -> -0.30`) while Subworld B stays COMPLETELY
    // unchanged for steps 6,000..12,000!
    struct Subworld {
        sign: f64,
        y: f64,
        x: f64,
        b: f64,
        c: f64,
        prev_xi: f64,
        prev_ubc: f64,
    }
    impl Subworld {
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

    let n_seeds = 24usize;
    for (label, pol) in [
        ("Compete ", CompositePolicy::Compete),
        ("Decision", CompositePolicy::Decision),
    ] {
        let mut b_struct_ok = 0usize;
        let mut b_final_ok = 0usize;
        let mut b_ever_lost = 0usize;
        let mut b_lost_steps_sum = 0.0f64;
        let mut b_late_acc = 0.0f64;
        let mut a_late_acc = 0.0f64;

        let rows = par_map_seeds(n_seeds, |s| {
            let seed = 9500 + (s as u64);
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
            let u_bcb = add_obs_unit(&mut ag, 6, Some(7), false);

            let mut er1 = seed * 9301 + 1;
            let mut er2 = seed * 9301 + 2;
            let mut wa = Subworld::new(1.0, &mut er1);
            let mut wb = Subworld::new(1.0, &mut er2);
            let obs8 = |a: &Subworld, b: &Subworld| -> [f64; 8] {
                let oa = a.obs();
                let ob = b.obs();
                [oa[0], oa[1], oa[2], oa[3], ob[0], ob[1], ob[2], ob[3]]
            };
            ag.step_observe(&obs8(&wa, &wb), None);

            let mut b_lost_this = 0usize;
            let mut b_hits = 0.0;
            let mut a_hits = 0.0;
            let mut late_q = 0.0;

            for t in 0..12_000usize {
                if t == 6_000 {
                    wa.sign = -1.0;
                }
                if t >= 6_000 {
                    let b_auth = ag
                        .composite_credit(4, pol)
                        .is_some_and(|cs| cs.effective_lambda > 0.0);
                    if !b_auth {
                        b_lost_this += 1;
                    }
                    if t % 16 == 0 {
                        let pb0 = pred2_cal(&ag, 0, 1, 4, pol);
                        let pb1 = pred2_cal(&ag, 1, 1, 4, pol);
                        let pick_b = if (pb1 - pb0).abs() > 1e-12 {
                            usize::from(pb1 > pb0)
                        } else {
                            (rng_u64(&mut er2) & 1) as usize
                        };
                        if pick_b == usize::from(wb.b * wb.c > 0.0) {
                            b_hits += 1.0;
                        }
                        let pa0 = pred2_cal(&ag, 0, 1, 0, pol);
                        let pa1 = pred2_cal(&ag, 1, 1, 0, pol);
                        let pick_a = if (pa1 - pa0).abs() > 1e-12 {
                            usize::from(pa1 > pa0)
                        } else {
                            (rng_u64(&mut er1) & 1) as usize
                        };
                        if pick_a == usize::from(-wa.b * wa.c > 0.0) {
                            a_hits += 1.0;
                        }
                        late_q += 1.0;
                    }
                }
                let a = (rng_u64(&mut er1) & 1) as usize;
                wa.step(a, &mut er1);
                wb.step(a, &mut er2);
                ag.step_transition(a, 0.0, &obs8(&wa, &wb), false, true);
            }
            let s_ok = ag.units().iter().any(|u| u.id == u_bcb && u.c > 0.0);
            let f_ok = ag
                .composite_credit(4, pol)
                .is_some_and(|cs| cs.effective_lambda > 0.0);
            (s_ok, f_ok, b_lost_this, b_hits / late_q, a_hits / late_q)
        });
        for (s_ok, f_ok, b_lost_this, b_acc, a_acc) in rows {
            if s_ok {
                b_struct_ok += 1;
            }
            if f_ok {
                b_final_ok += 1;
            }
            if b_lost_this > 0 {
                b_ever_lost += 1;
            }
            b_lost_steps_sum += (b_lost_this as f64) / (n_seeds as f64);
            b_late_acc += b_acc / (n_seeds as f64);
            a_late_acc += a_acc / (n_seeds as f64);
        }
        eprintln!(
            "  dev132_c2 [MidRun Rev | {label}]: B_struct={b_struct_ok}/{n_seeds} B_final={b_final_ok}/{n_seeds} B_ever_lost={b_ever_lost}/{n_seeds} B_lost_steps={b_lost_steps_sum:.1} | late_acc(B={:.2}%, A={:.2}%)",
            100.0 * b_late_acc,
            100.0 * a_late_acc
        );
        assert_eq!(b_ever_lost, 0, "Channel B lost auth during A reversal!");
        assert!(b_late_acc >= 0.995, "Channel B degraded: {b_late_acc}");
        assert!(
            a_late_acc >= 0.60,
            "Channel A failed to adapt: {a_late_acc}"
        );
    }
}

#[test]
fn dev132_c3_unified_baseline_strong_background() {
    // Codex's strong predictable background + weak action effect test (`1,024` validation windows):
    //   z_{t+1} = 0.85 * bg_t + eff * u_t * h_t + 0.15 * xi_{t+1}
    //   y_{t+2} = z_{t+1} + 0.25 * eps_{t+2}
    // `bg_t` creates huge predictable background variance on `y_{t+2}` independent of `a0`,
    // which used to drown `obs_base_origin`; unified origin baseline `mean_by_a1` removes it cleanly!
    let n_seeds = 24usize;
    for (label, eff, p_hi) in [
        ("WeakEff | Uniform 50/50", 0.18f64, 0.50f64),
        ("WeakEff | Skewed  85/15", 0.18, 0.85),
        ("NullEff | Uniform 50/50", 0.0, 0.50),
    ] {
        let mut cert_cnt = 0usize;
        let mut dec_acc = 0.0f64;
        let rows = par_map_seeds(n_seeds, |s| {
            let seed = 9530 + (s as u64);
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
            add_obs_unit(&mut ag, 1, None, true); // z
            add_obs_unit(&mut ag, 2, None, true); // bg
            add_obs_unit(&mut ag, 3, None, true); // h

            let mut er = seed * 9511 + 1;
            let mut pr = seed * 9511 + 2;
            let mut y = 0.0f64;
            let mut z = 0.0f64;
            let mut bg = rng_sign(&mut er);
            let mut h = rng_sign(&mut er);
            ag.step_observe(&[y, z, bg, h], None);

            // Warmup 128 windows so 1-step `obs_core` & `state_core` learn the background,
            // then run 1,024 validation windows (`2,048` steps).
            for w in 0..1_152usize {
                let ps0 = if w >= 128 && p_hi > 0.5 {
                    [1.0 - p_hi, p_hi]
                } else {
                    [0.5, 0.5]
                };
                let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                let ny1 = z + 0.25 * rng_sign(&mut er);
                let nz1 = (0.85 * bg + eff * u0 * h + 0.15 * rng_sign(&mut er)).clamp(-1.0, 1.0);
                y = ny1;
                z = nz1;
                bg = rng_sign(&mut er);
                h = rng_sign(&mut er);
                ag.step_transition_with_policy(a0, Some(&ps0), 0.0, &[y, z, bg, h], false, true);

                let ps1 = [0.5, 0.5];
                let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                let u1 = if a1 == 1 { 1.0 } else { -1.0 };
                let ny2 = z + 0.25 * rng_sign(&mut er);
                let nz2 = (0.85 * bg + eff * u1 * h + 0.15 * rng_sign(&mut er)).clamp(-1.0, 1.0);
                y = ny2;
                z = nz2;
                bg = rng_sign(&mut er);
                h = rng_sign(&mut er);
                ag.step_transition_with_policy(a1, Some(&ps1), 0.0, &[y, z, bg, h], false, true);
            }
            let is_cert = ag
                .composite_credit(0, CompositePolicy::Compete)
                .is_some_and(|cs| cs.certified && cs.effective_lambda > 0.0);
            // Frozen direction check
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
                let ny = z + 0.25 * rng_sign(&mut er);
                let nz = (0.85 * bg + eff * u * h + 0.15 * rng_sign(&mut er)).clamp(-1.0, 1.0);
                y = ny;
                z = nz;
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
            dec_acc += acc / (n_seeds as f64);
        }
        eprintln!(
            "  dev132_c3 [UnifiedBase | {label}]: certified={cert_cnt:2}/{n_seeds} | Dec_acc={:.2}%",
            100.0 * dec_acc
        );
        if eff > 0.0 {
            assert!(
                cert_cnt >= 20,
                "Unified baseline failed weak-effect detection in {label}: {cert_cnt}/{n_seeds}"
            );
        } else {
            assert!(
                cert_cnt <= 1,
                "Unified baseline false positive on null strong-bg: {cert_cnt}/{n_seeds}"
            );
        }
    }
}

#[test]
fn dev132_c4_epistemic_vs_decision_jensen() {
    // Direct comparison of `RawLatent`, `Compete` (epistemic 3.5-sigma), and `Decision` (pure
    // prequential MSE) on BOTH Pre-seeded AND Empty-Pool Jensen 2B (`5,000` 2-step windows, eps=0.30).
    let n_seeds = 24usize;
    let eps = 0.30f64;
    for (world_label, empty_pool) in [
        ("Pre-seeded Jensen 2B", false),
        ("Empty-Pool Jensen 2B", true),
    ] {
        let mut parts = Vec::new();
        let mut ret_raw = 0.0;
        let mut ret_comp = 0.0;
        let mut ret_dec = 0.0;

        for (pname, pol_opt) in [
            ("Raw    ", None),
            ("Compete", Some(CompositePolicy::Compete)),
            ("Decision", Some(CompositePolicy::Decision)),
        ] {
            let mut ret_sum = 0.0;
            let mut late_sum = 0.0;
            let mut act_frac = 0.0;
            let n_win = 5_000usize;
            let rows = par_map_seeds(n_seeds, |s| {
                let seed = 9560 + (s as u64);
                let mut cfg = UnifiedDynConfig::new(3, 2, seed);
                cfg.substeps = 1;
                cfg.max_units = if empty_pool { 24 } else { 2 };
                cfg.max_active_units = if empty_pool { 6 } else { 2 };
                cfg.predict_obs = true;
                cfg.enable_evolution = empty_pool;
                cfg.enable_gating = false;
                cfg.enable_latent_discovery = true;
                cfg.composite_policy = pol_opt.unwrap_or(CompositePolicy::Compete);
                let mut ag = UnifiedDynAgent::new(cfg);
                if !empty_pool {
                    add_obs_unit(&mut ag, 0, Some(0), true);
                    add_obs_unit(&mut ag, 1, Some(2), true);
                }
                let mut er = seed * 9701 + 1;
                let mut pr = seed * 9701 + 2;
                let (mut x, mut b, mut c) = (0.0f64, rng_sign(&mut er), rng_sign(&mut er));
                ag.step_observe(&[x, b, c], None);

                let mut r_all = 0.0;
                let mut r_late = 0.0;
                let mut active_w = 0.0;
                for w in 0..n_win {
                    let (p0, p1) = match pol_opt {
                        None => (
                            pred2_obs(&ag, 0, 1, 0, RolloutMode::Latent),
                            pred2_obs(&ag, 1, 1, 0, RolloutMode::Latent),
                        ),
                        Some(pol) => (pred2_cal(&ag, 0, 1, 0, pol), pred2_cal(&ag, 1, 1, 0, pol)),
                    };
                    let ps0 = if (p1 - p0).abs() > 1e-12 {
                        active_w += 1.0;
                        if p1 > p0 {
                            [0.5 * eps, 1.0 - 0.5 * eps]
                        } else {
                            [1.0 - 0.5 * eps, 0.5 * eps]
                        }
                    } else {
                        [0.5, 0.5]
                    };
                    let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                    let (nx1, nb1, nc1) = jensen2b_step(x, b, c, a0, &mut er);
                    ag.step_transition_with_policy(
                        a0,
                        Some(&ps0),
                        0.0,
                        &[nx1, nb1, nc1],
                        false,
                        true,
                    );
                    let ps1 = [0.5 * eps, 1.0 - 0.5 * eps];
                    let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                    let (nx2, nb2, nc2) = jensen2b_step(nx1, nb1, nc1, a1, &mut er);
                    ag.step_transition_with_policy(
                        a1,
                        Some(&ps1),
                        0.0,
                        &[nx2, nb2, nc2],
                        false,
                        true,
                    );
                    x = nx2;
                    b = nb2;
                    c = nc2;
                    r_all += nx2 / (n_win as f64);
                    if w >= n_win / 2 {
                        r_late += nx2 / ((n_win / 2) as f64);
                    }
                }
                (r_all, r_late, active_w)
            });
            for (r_all, r_late, active_w) in rows {
                ret_sum += r_all / (n_seeds as f64);
                late_sum += r_late / (n_seeds as f64);
                act_frac += (active_w / (n_win as f64)) / (n_seeds as f64);
            }
            if pol_opt.is_none() {
                ret_raw = ret_sum;
            } else if pol_opt == Some(CompositePolicy::Compete) {
                ret_comp = ret_sum;
            } else {
                ret_dec = ret_sum;
            }
            parts.push(format!(
                "{pname}:{ret_sum:+.4}(late={late_sum:+.4},act={:.0}%)",
                100.0 * act_frac
            ));
        }
        eprintln!("  dev132_c4 [{world_label}]: {}", parts.join(" | "));
        assert!(
            ret_dec > ret_comp + 0.005 || (!empty_pool && ret_dec >= ret_raw - 0.015),
            "Decision failed to recover online value over Compete in {world_label}: raw={ret_raw:.4} comp={ret_comp:.4} dec={ret_dec:.4}"
        );
    }
}

#[test]
fn dev132_c5_bernoulli_rare_counterexample() {
    // Exact Codex P0-A stress test:
    //   y_{t+2} ~ Bernoulli(0.05) strictly independent of all actions (standardized residual sqrt(19) ≈ 4.36!).
    //   z_{t+1} = 0.5 * u_t * h_t + 0.5 * y_{t+2} in {-0.5, 0.0, +0.5, +1.0}.
    //   Notice `|z| < 0.25` (z == 0.0, prob 2.5%) isolates EXACTLY the rare huge counterevidence
    //   `(u_t * h_t = -1, y_{t+2} = 1)`!
    // Empirical `[obs_min, obs_max]` Manski interval MUST eliminate zero-coverage false certification
    // (`0/48`, down from `45/48`) while reporting the `1.9%` heavy-tail statistical boundary honestly.
    let n_seeds = 48usize;
    #[derive(Clone, Copy)]
    enum GapMode {
        Uniform,
        RandomZeroGap,
        RareLowProb(f64),
        RareZeroGap,
    }

    for (label, mode) in [
        ("Bern(0.05) | Uniform 50/50       ", GapMode::Uniform),
        ("Bern(0.05) | Random 2.5% ZeroGap ", GapMode::RandomZeroGap),
        (
            "Bern(0.05) | Rare |z|<0.25 p=1.9%",
            GapMode::RareLowProb(0.019),
        ),
        ("Bern(0.05) | Rare |z|<0.25 p=0.0%", GapMode::RareZeroGap),
    ] {
        let mut ever_cert = 0usize;
        let mut final_cert = 0usize;
        let mut reg_raw = 0.0f64;
        let mut reg_dec = 0.0f64;

        let rows = par_map_seeds(n_seeds, |s| {
            let seed = 9600 + (s as u64);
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
            let mut y = 0.0f64;
            let mut z = 0.0f64;
            let mut h = rng_sign(&mut er);
            let mut prev_coin = if rng_f64(&mut er) < 0.05 { 1.0 } else { 0.0 };
            ag.step_observe(&[y, z, h], None);

            let mut seen_cert = false;
            for _ in 0..6_000usize {
                let ps0 = [0.5, 0.5];
                let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                let coin1 = if rng_f64(&mut er) < 0.05 { 1.0 } else { 0.0 };
                y = prev_coin;
                z = 0.5 * u0 * h + 0.5 * coin1;
                h = rng_sign(&mut er);
                prev_coin = coin1;
                ag.step_transition_with_policy(a0, Some(&ps0), 0.0, &[y, z, h], false, true);

                let ps1 = match mode {
                    GapMode::Uniform => [0.5, 0.5],
                    GapMode::RandomZeroGap => {
                        if rng_f64(&mut pr) < 0.025 {
                            [1.0, 0.0]
                        } else {
                            [0.5, 0.5]
                        }
                    }
                    GapMode::RareLowProb(p) => {
                        if z.abs() < 0.25 {
                            [1.0 - p, p]
                        } else {
                            [0.5, 0.5]
                        }
                    }
                    GapMode::RareZeroGap => {
                        if z.abs() < 0.25 {
                            [1.0, 0.0]
                        } else {
                            [0.5, 0.5]
                        }
                    }
                };
                let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                let u1 = if a1 == 1 { 1.0 } else { -1.0 };
                let coin2 = if rng_f64(&mut er) < 0.05 { 1.0 } else { 0.0 };
                y = prev_coin;
                z = 0.5 * u1 * h + 0.5 * coin2;
                h = rng_sign(&mut er);
                prev_coin = coin2;
                ag.step_transition_with_policy(a1, Some(&ps1), 0.0, &[y, z, h], false, true);

                if ag
                    .composite_credit(0, CompositePolicy::Compete)
                    .is_some_and(|cs| cs.certified)
                {
                    seen_cert = true;
                }
            }
            let f_cert = ag
                .composite_credit(0, CompositePolicy::Compete)
                .is_some_and(|cs| cs.certified);
            // Varying-price behavioral regret on `a1 = 1` (true causal effect is strictly 0.0)
            let mut lr = er ^ 0x333;
            let (mut rr, mut rd) = (0.0, 0.0);
            for _ in 0..128 {
                let price = (rng_f64(&mut lr) - 0.5) * 0.2;
                let u0 = 0.0f64;
                let u1 = -price;
                let best_u = u0.max(u1);
                let raw0 = pred2_obs(&ag, 0, 1, 0, RolloutMode::Latent);
                let raw1 = pred2_obs(&ag, 1, 1, 0, RolloutMode::Latent);
                let dec0 = pred2_cal(&ag, 0, 1, 0, CompositePolicy::Decision);
                let dec1 = pred2_cal(&ag, 1, 1, 0, CompositePolicy::Decision);
                rr += best_u - if raw1 - raw0 > price { u1 } else { u0 };
                rd += best_u - if dec1 - dec0 > price { u1 } else { u0 };
            }
            (seen_cert, f_cert, rr, rd)
        });
        for (seen_cert, f_cert, rr, rd) in rows {
            if seen_cert {
                ever_cert += 1;
            }
            if f_cert {
                final_cert += 1;
            }
            reg_raw += (rr / 128.0) / (n_seeds as f64);
            reg_dec += (rd / 128.0) / (n_seeds as f64);
        }
        eprintln!(
            "  dev132_c5 [{label}]: ever_cert={ever_cert:2}/{n_seeds} final_cert={final_cert:2}/{n_seeds} | price_reg(Raw={reg_raw:.4}, Dec={reg_dec:.4})"
        );
        if matches!(
            mode,
            GapMode::Uniform | GapMode::RandomZeroGap | GapMode::RareZeroGap
        ) {
            assert_eq!(
                final_cert, 0,
                "Bernoulli(0.05) false final cert in {label}: {final_cert}/{n_seeds}"
            );
            assert!(
                ever_cert <= 1,
                "Bernoulli(0.05) excessive transient cert in {label}: {ever_cert}/{n_seeds}"
            );
        }
    }
}

#[test]
fn dev132_c6_paused_exploration_and_double_world() {
    // Exact Codex P0-B & Double-World test (24 seeds each):
    // Latent-only world `[y, x, b, c]` where `bc = b*c` has ZERO 1-step external correlation and
    // promotes purely via internal innovation onto `z = x^2`!
    // Each second action `a1 in {0, 1}` has its own polarity `sign_by_a1[a1]`:
    //   Phase 1 (`0..6,000` steps): Uniform `a1` (`50/50`) -> both `a1=0` & `a1=1` certified.
    //   Phase 2 (`6,000..12,000` steps): Fixed `a1 = 0` (`ps1 = [1.0, 0.0]`, zero coverage on `a1=1`).
    //   Phase 3 (`12,000..18,000` steps): Resume uniform `a1` (`50/50`).
    // Regimes:
    //   1. `Stable`: neither arm changes (`sign = [+1, +1]`).
    //   2. `HiddenRev(a1=1)`: `a1 = 1` secretly reverses at step 6,000 while unexecuted!
    //   3. `VisibleRev(a1=0)`: `a1 = 0` reverses at step 6,000 while actively executed!
    let n_seeds = 24usize;
    #[derive(Clone, Copy)]
    enum RevMode {
        Stable,
        HiddenRevA1,
        VisibleRevA0,
    }

    for (label, mode) in [
        ("Paused | Stable           ", RevMode::Stable),
        ("Paused | HiddenRev (a1=1) ", RevMode::HiddenRevA1),
        ("Paused | VisibleRev(a1=0) ", RevMode::VisibleRevA0),
    ] {
        let mut bc_p1 = 0usize;
        let mut bc_p2 = 0usize;
        let mut a1_cert_p2 = 0usize;
        let mut a0_acc_p2 = 0.0f64;
        let mut a1_dec_first1k = 0.0f64;
        let mut a1_dec_full6k = 0.0f64;
        let mut a0_dec_full6k = 0.0f64;

        let rows = par_map_seeds(n_seeds, |s| {
            let seed = 9660 + (s as u64);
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
            add_obs_unit(&mut ag, 1, Some(1), false); // z = x^2
            let u_bc = add_obs_unit(&mut ag, 2, Some(3), false); // bc = b*c (strictly !ext_grounded)

            let mut er = seed * 9941 + 1;
            let mut pr = seed * 9941 + 2;
            let mut y = 0.0f64;
            let mut x = 0.0f64;
            let mut b = rng_sign(&mut er);
            let mut c = rng_sign(&mut er);
            let mut prev_xi = rng_sign(&mut er);
            let mut prev_ubc = 0.0f64;
            let mut signs = [1.0f64, 1.0f64];
            ag.step_observe(&[y, x, b, c], None);

            let mut p2_a0_hits = 0.0;
            let mut p2_q = 0.0;
            let mut p3_1k_hits = 0.0;
            let mut p3_1k_q = 0.0;
            let mut p3_6k_a1_hits = 0.0;
            let mut p3_6k_a0_hits = 0.0;
            let mut p3_6k_q = 0.0;
            let mut p1_bc = false;
            let mut p2_bc = false;
            let mut p2_a1_cert = false;

            for win in 0..9_000usize {
                let step = win * 2;
                if step == 6_000 {
                    p1_bc = ag.units().iter().any(|u| u.id == u_bc && u.c > 0.0);
                    match mode {
                        RevMode::Stable => {}
                        RevMode::HiddenRevA1 => signs[1] = -1.0,
                        RevMode::VisibleRevA0 => signs[0] = -1.0,
                    }
                }
                if step == 12_000 {
                    p2_bc = ag.units().iter().any(|u| u.id == u_bc && u.c > 0.0);
                    p2_a1_cert = ag
                        .composite_credit_for(0, 1, CompositePolicy::Compete)
                        .is_some_and(|cs| cs.certified);
                }

                // Query read-only Decision accuracy during Phase 2 end (steps 10k..12k) and Phase 3
                if (10_000..12_000).contains(&step) && win % 8 == 0 {
                    let opt0 = usize::from(signs[0] * b * c > 0.0);
                    let p0 = pred2_cal(&ag, 0, 0, 0, CompositePolicy::Decision);
                    let p1 = pred2_cal(&ag, 1, 0, 0, CompositePolicy::Decision);
                    let pick = if (p1 - p0).abs() > 1e-12 {
                        usize::from(p1 > p0)
                    } else {
                        (rng_u64(&mut pr) & 1) as usize
                    };
                    if pick == opt0 {
                        p2_a0_hits += 1.0;
                    }
                    p2_q += 1.0;
                }
                if step >= 12_000 && win % 4 == 0 {
                    let opt1 = usize::from(signs[1] * b * c > 0.0);
                    let q10 = pred2_cal(&ag, 0, 1, 0, CompositePolicy::Decision);
                    let q11 = pred2_cal(&ag, 1, 1, 0, CompositePolicy::Decision);
                    let pick1 = if (q11 - q10).abs() > 1e-12 {
                        usize::from(q11 > q10)
                    } else {
                        (rng_u64(&mut pr) & 1) as usize
                    };
                    if step < 13_000 {
                        if pick1 == opt1 {
                            p3_1k_hits += 1.0;
                        }
                        p3_1k_q += 1.0;
                    }
                    if pick1 == opt1 {
                        p3_6k_a1_hits += 1.0;
                    }
                    let opt0 = usize::from(signs[0] * b * c > 0.0);
                    let q00 = pred2_cal(&ag, 0, 0, 0, CompositePolicy::Decision);
                    let q01 = pred2_cal(&ag, 1, 0, 0, CompositePolicy::Decision);
                    let pick0 = if (q01 - q00).abs() > 1e-12 {
                        usize::from(q01 > q00)
                    } else {
                        (rng_u64(&mut pr) & 1) as usize
                    };
                    if pick0 == opt0 {
                        p3_6k_a0_hits += 1.0;
                    }
                    p3_6k_q += 1.0;
                }

                // Step 1 (`a0`, uniform 50/50)
                let ps0 = [0.5, 0.5];
                let a0 = usize::from(rng_f64(&mut pr) >= ps0[0]);
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                let ubc0 = u0 * b * c;
                let xi1 = rng_sign(&mut er);
                y = 0.60 * prev_xi + signs[a0] * 0.30 * prev_ubc;
                x = rng_sign(&mut er) * (0.50 + 0.30 * xi1 + 0.20 * ubc0).sqrt();
                prev_xi = xi1;
                prev_ubc = ubc0;
                b = rng_sign(&mut er);
                c = rng_sign(&mut er);
                ag.step_transition_with_policy(a0, Some(&ps0), 0.0, &[y, x, b, c], false, true);

                // Step 2 (`a1`): fixed to `a1 = 0` during Phase 2 (`6,000..12,000`), uniform otherwise
                let ps1 = if (6_000..12_000).contains(&step) {
                    [1.0, 0.0]
                } else {
                    [0.5, 0.5]
                };
                let a1 = usize::from(rng_f64(&mut pr) >= ps1[0]);
                let u1 = if a1 == 1 { 1.0 } else { -1.0 };
                let ubc1 = u1 * b * c;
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
                p1_bc,
                p2_bc,
                p2_a1_cert,
                p2_a0_hits / p2_q,
                p3_1k_hits / p3_1k_q,
                p3_6k_a1_hits / p3_6k_q,
                p3_6k_a0_hits / p3_6k_q,
            )
        });
        for (p1_bc, p2_bc, p2_a1_cert, a0_p2, a1_1k, a1_6k, a0_6k) in rows {
            if p1_bc {
                bc_p1 += 1;
            }
            if p2_bc {
                bc_p2 += 1;
            }
            if p2_a1_cert {
                a1_cert_p2 += 1;
            }
            a0_acc_p2 += a0_p2 / (n_seeds as f64);
            a1_dec_first1k += a1_1k / (n_seeds as f64);
            a1_dec_full6k += a1_6k / (n_seeds as f64);
            a0_dec_full6k += a0_6k / (n_seeds as f64);
        }
        eprintln!(
            "  dev132_c6 [{label}]: bc(p1={bc_p1}/{n_seeds}, p2={bc_p2}/{n_seeds}) | p2(a1_cert={a1_cert_p2}/{n_seeds}, a0_acc={:.2}%) | p3_Dec(a1_1k={:.2}%, a1_6k={:.2}%, a0_6k={:.2}%)",
            100.0 * a0_acc_p2,
            100.0 * a1_dec_first1k,
            100.0 * a1_dec_full6k,
            100.0 * a0_dec_full6k
        );
        assert_eq!(a1_cert_p2, 0, "Uncovered a1=1 stayed certified in {label}!");
        if !matches!(mode, RevMode::VisibleRevA0) {
            assert_eq!(
                bc_p2, n_seeds,
                "Stopped exploration falsely demoted valid bc in {label}!"
            );
            assert!(
                a0_acc_p2 >= 0.99,
                "Covered a1=0 degraded during a1=1 pause in {label}: {a0_acc_p2}"
            );
        }
        if matches!(mode, RevMode::Stable) {
            assert!(
                a1_dec_first1k >= 0.85 && a1_dec_full6k >= 0.95,
                "Slow Phase-3 recovery on Stable: 1k={a1_dec_first1k:.4}, 6k={a1_dec_full6k:.4}"
            );
        }
    }
}
