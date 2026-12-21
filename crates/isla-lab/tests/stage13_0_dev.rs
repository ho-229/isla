//! Stage 13.0 development probes (`9000..=9089`) verifying the unified 4-pillar core,
//! fixed-origin coordinate invariance, single-agent continuous vector rollout (`RolloutView`),
//! and all 6 retained Stage 12 capabilities (ZERO confirmatory seeds `31200..=31223`).

use isla_core::{
    CreditCalConfig, CreditCalibrator, HandoffMode, ProbeOverrides, SignedSrc, SplitHalfOutcome,
    Src, TakeoverConfig, TakeoverController, UnifiedDynAgent, UnifiedDynConfig, VerifyMode,
    save_bytes,
};
use isla_lab::par_map_seeds;

const N_SEEDS: usize = 12;

#[inline]
fn rng_u64(s: &mut u64) -> u64 {
    let mut x = *s;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[inline]
fn rng_f64(s: &mut u64) -> f64 {
    ((rng_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { 1.0 } else { -1.0 }
}

fn sample_p(ps: &[f64], rng: &mut u64) -> usize {
    let u = rng_f64(rng);
    let mut acc = 0.0;
    for (i, &p) in ps.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    ps.len().saturating_sub(1)
}

fn bernoulli_mean(p: f64, n: usize, rng: &mut u64) -> f64 {
    let mut s = 0.0;
    for _ in 0..n {
        if rng_f64(rng) < p {
            s += 1.0;
        }
    }
    s / (n.max(1) as f64)
}

#[test]
fn dev130_1_coord_drift_and_inertial_rollout() {
    // 1a: Cross-action coordinate invariance across 12 dev seeds
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9000 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 1;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let xs = [-1.0, -0.5, 0.0, 0.5, 1.0];
        for rep in 0..40usize {
            for &x in &xs {
                for act in 0..2usize {
                    ag.step_observe(&[x], None);
                    ag.step_transition(act, 0.5 + 0.4 * x, &[xs[(rep + act) % 5]], false, true);
                }
            }
        }
        ag.step_observe(&[0.0], None);
        let q0_before = ag.query_reward(0);
        for _ in 0..160 {
            ag.step_observe(&[1.0], None);
            ag.step_transition(1, 0.9, &[1.0], false, true);
        }
        ag.step_observe(&[0.0], None);
        let q0_after = ag.query_reward(0);
        (q0_before - 0.5).abs() < 1e-3 && q0_before.to_bits() == q0_after.to_bits()
    });
    let mut bit_exact = 0usize;
    for ok in rows {
        if ok {
            bit_exact += 1;
        }
    }
    eprintln!("  dev130_1a [Cross-Action Fixed-Origin]: bit_exact={bit_exact}/{N_SEEDS}");
    assert_eq!(bit_exact, N_SEEDS);

    // 1b: Single unified agent (`predict_obs = true`, `RolloutView`) on linear inertial system
    for (label, seeded, positive_shift) in [
        ("Pre-seeded identity ", true, false),
        ("Empty-pool evolution", false, false),
        ("Empty-pool [0,1] obs", false, true),
    ] {
        let mut rmse1_sum = 0.0;
        let mut rmse16_sum = 0.0;
        let mut isolated = 0usize;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9000 + (s as u64);
            let mut er = seed * 1009 + 1;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            cfg.enable_evolution = !seeded;
            cfg.max_units = 24;
            cfg.max_active_units = 4;
            cfg.alpha_pool = vec![1.0, 0.5, 0.25];
            let mut ag = UnifiedDynAgent::new(cfg);
            if seeded {
                ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    true,
                );
                ag.add_unit(
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    true,
                );
            }
            let enc = |p: f64, v: f64| -> [f64; 2] {
                if positive_shift {
                    [0.5 * (p + 1.0), 0.5 * (v + 1.0)]
                } else {
                    [p, v]
                }
            };
            let mut p = 0.0f64;
            let mut v = 0.0f64;
            ag.step_observe(&enc(p, v), None);
            for _ in 0..8_192 {
                let act = (rng_u64(&mut er) & 1) as usize;
                let u = if act == 1 { 1.0 } else { -1.0 };
                v = 0.8 * v + 0.2 * u;
                p = 0.7 * p + 0.3 * v;
                ag.step_transition(act, 0.0, &enc(p, v), false, true);
            }
            // 64 frozen 16-step self-fed rollouts via read-only `RolloutView`
            let mut sq1 = 0.0;
            let mut sq16 = 0.0;
            let mut ok_iso = true;
            let mut eval_ag = ag.clone();
            let snap_mb = eval_ag.model_bytes().unwrap();
            for _ in 0..64 {
                let snap_full = save_bytes(&eval_ag).unwrap();
                let mut plan = [0usize; 16];
                for a in &mut plan {
                    *a = (rng_u64(&mut er) & 1) as usize;
                }
                let steps = eval_ag.rollout_plan(&plan);
                if snap_full != save_bytes(&eval_ag).unwrap() {
                    ok_iso = false;
                }
                let mut tp = p;
                let mut tv = v;
                for (k, (&a, st)) in plan.iter().zip(steps.iter()).enumerate() {
                    let u = if a == 1 { 1.0 } else { -1.0 };
                    tv = 0.8 * tv + 0.2 * u;
                    tp = 0.7 * tp + 0.3 * tv;
                    let targ = enc(tp, tv);
                    let po = st.pred_obs.as_ref().expect("predict_obs enabled");
                    let e2 = (po[0] - targ[0]).powi(2) + (po[1] - targ[1]).powi(2);
                    if k == 0 {
                        sq1 += e2;
                    }
                    sq16 += e2;
                }
                // Advance real evaluation state frozen (`learn = false`)
                let a0 = plan[0];
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                v = 0.8 * v + 0.2 * u0;
                p = 0.7 * p + 0.3 * v;
                eval_ag.step_transition(a0, 0.0, &enc(p, v), false, false);
            }
            if snap_mb != eval_ag.model_bytes().unwrap() {
                ok_iso = false;
            }
            (
                (sq1 / (2.0 * 64.0)).sqrt(),
                (sq16 / (2.0 * 64.0 * 16.0)).sqrt(),
                ok_iso,
            )
        });
        for (r1, r16, ok_iso) in rows {
            if ok_iso {
                isolated += 1;
            }
            rmse1_sum += r1 / (N_SEEDS as f64);
            rmse16_sum += r16 / (N_SEEDS as f64);
        }
        eprintln!(
            "  dev130_1b [{label}]: rmse_1step={rmse1_sum:.6} | rmse_16step={rmse16_sum:.6} | rollout_isolated={isolated}/{N_SEEDS}"
        );
        assert_eq!(isolated, N_SEEDS);
    }
}

#[test]
fn dev130_2_zero_marginal_composition_and_trophic() {
    // 4-bit product y = a*b*c*d from empty pool (Default vs Shuf-Res vs Trophic-OFF)
    for (label, trophic_share, shuf_res) in [
        ("Default    ", 0.45, false),
        ("Shuf-Res   ", 0.45, true),
        ("Trophic-OFF", 0.0, false),
    ] {
        let mut acc_sum = 0.0;
        let mut solved = 0usize;
        let mut zero_c_fed = 0usize;
        let mut max_cons = 0.0f64;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9012 + (s as u64);
            let mut er = seed * 2011 + 1;
            let mut pr = seed * 2011 + 2;
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 36;
            cfg.max_active_units = 6;
            cfg.enable_gating = false;
            cfg.trophic_share = trophic_share;
            cfg.probes = ProbeOverrides {
                shuffle_nomination_residual: shuf_res,
                ..ProbeOverrides::default()
            };
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut obs = [
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            ag.step_observe(&obs, None);
            for _ in 0..12_000 {
                let (ps, _) = ag.query_action_policy(0.20);
                let a = sample_p(&ps, &mut pr);
                let prod = obs[0] * obs[1] * obs[2] * obs[3];
                let r = if (a == 1) == (prod > 0.0) { 1.0 } else { 0.0 };
                obs = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                ag.step_transition_with_policy(a, Some(&ps), r, &obs, false, true);
            }
            let mut fz = ag.clone();
            let mut ok = 0usize;
            for _ in 0..512 {
                let o = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                fz.step_observe(&o, None);
                let a = fz.query_action().unwrap_or(0);
                if (a == 1) == (o[0] * o[1] * o[2] * o[3] > 0.0) {
                    ok += 1;
                }
            }
            let acc = (ok as f64) / 512.0;
            let zero_c = ag
                .units()
                .iter()
                .any(|u| u.c == 0.0 && u.trophic_in_total > 0.5);
            (
                acc,
                zero_c,
                ag.conservation_error(),
                ag.dangling_ref_count(),
                ag.active_set_consistent(),
            )
        });
        for (acc, zero_c, cons, dangling, consistent) in rows {
            acc_sum += acc / (N_SEEDS as f64);
            if acc >= 0.90 {
                solved += 1;
            }
            if zero_c {
                zero_c_fed += 1;
            }
            max_cons = max_cons.max(cons);
            assert_eq!(dangling, 0);
            assert!(consistent);
        }
        eprintln!(
            "  dev130_2  [4-bit abcd {label}]: acc={acc_sum:.4} | sol={solved}/{N_SEEDS} | zero_c_fed={zero_c_fed}/{N_SEEDS} | max_cons={max_cons:.2e}"
        );
        assert!(max_cons < 1e-12);
    }
}

#[test]
fn dev130_3_wn_silence_and_dormant_recovery() {
    // 3a: Triple WN silence (5ch 2act fair, 5ch 3act 5%-sparse, 4ch continuous predict_obs)
    for (label, obs_dim, act_dim, sparse, pred_obs) in [
        ("5ch-2act Fair   ", 5usize, 2usize, false, false),
        ("5ch-3act 5%Sp   ", 5usize, 3usize, true, false),
        ("4ch Cont PredObs", 4usize, 2usize, false, true),
    ] {
        let mut silent = 0usize;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9024 + (s as u64);
            let mut er = seed * 3001 + 1;
            let mut pr = seed * 3001 + 2;
            let mut cfg = UnifiedDynConfig::new(obs_dim, act_dim, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 4;
            cfg.predict_obs = pred_obs;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mk_o = |r: &mut u64| -> Vec<f64> {
                (0..obs_dim)
                    .map(|_| {
                        if pred_obs {
                            2.0 * rng_f64(r) - 1.0
                        } else {
                            rng_sign(r)
                        }
                    })
                    .collect()
            };
            let o0 = mk_o(&mut er);
            ag.step_observe(&o0, None);
            for _ in 0..4_000 {
                let (ps, _) = ag.query_action_policy(0.20);
                let a = sample_p(&ps, &mut pr);
                let r = if pred_obs {
                    0.0
                } else if sparse {
                    if rng_f64(&mut er) < 0.05 { 1.0 } else { 0.0 }
                } else {
                    f64::from((rng_u64(&mut er) & 1) as u8)
                };
                let no = mk_o(&mut er);
                ag.step_transition_with_policy(a, Some(&ps), r, &no, false, true);
            }
            ag.stats().max_c_seen == 0.0 && ag.conservation_error() < 1e-12
        });
        for ok in rows {
            if ok {
                silent += 1;
            }
        }
        eprintln!("  dev130_3a [WN {label}]: silent={silent}/{N_SEEDS}");
        assert!(silent >= N_SEEDS - 1);
    }

    // 3b: Same-UnitId dormant re-awakening (Dormant-ON vs Dormant-OFF)
    for (label, dormant_on) in [("Dormant-ON ", true), ("Dormant-OFF", false)] {
        let mut p2_zero = 0usize;
        let mut p3_600 = 0.0;
        let mut same_id = 0usize;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9024 + (s as u64);
            let mut er = seed * 3019 + 1;
            let mut pr = seed * 3019 + 2;
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 4;
            cfg.enable_gating = false;
            cfg.enable_dormant_retention = dormant_on;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut obs = [
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            ag.step_observe(&obs, None);
            for _ in 0..3_000 {
                let (ps, _) = ag.query_action_policy(0.20);
                let a = sample_p(&ps, &mut pr);
                let r = if (a == 1) == (obs[0] * obs[1] > 0.0) {
                    1.0
                } else {
                    0.0
                };
                obs = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                ag.step_transition_with_policy(a, Some(&ps), r, &obs, false, true);
            }
            let p1_ids: Vec<u64> = ag
                .units()
                .into_iter()
                .filter(|u| u.c > 0.0)
                .map(|u| u.id)
                .collect();
            for _ in 0..6_000 {
                let (ps, _) = ag.query_action_policy(0.20);
                let a = sample_p(&ps, &mut pr);
                let r = f64::from((rng_u64(&mut er) & 1) as u8);
                obs = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                ag.step_transition_with_policy(a, Some(&ps), r, &obs, false, true);
            }
            let p2_z = ag.stats().active_unit_count == 0;
            for _ in 0..600 {
                let (ps, _) = ag.query_action_policy(0.20);
                let a = sample_p(&ps, &mut pr);
                let r = if (a == 1) == (obs[0] * obs[1] > 0.0) {
                    1.0
                } else {
                    0.0
                };
                obs = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                ag.step_transition_with_policy(a, Some(&ps), r, &obs, false, true);
            }
            let mut fz = ag.clone();
            let mut ok = 0usize;
            for _ in 0..256 {
                let o = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                fz.step_observe(&o, None);
                if (fz.query_action().unwrap_or(0) == 1) == (o[0] * o[1] > 0.0) {
                    ok += 1;
                }
            }
            let same = ag
                .units()
                .iter()
                .any(|u| u.c > 0.0 && p1_ids.contains(&u.id));
            (p2_z, ok, same)
        });
        for (p2_z, ok, same) in rows {
            if p2_z {
                p2_zero += 1;
            }
            p3_600 += ((ok as f64) / 256.0) / (N_SEEDS as f64);
            if same {
                same_id += 1;
            }
        }
        eprintln!(
            "  dev130_3b [{label}]: p2_zero={p2_zero}/{N_SEEDS} | p3_600={p3_600:.4} | same_id={same_id}/{N_SEEDS}"
        );
    }
}

#[test]
fn dev130_4_experience_shaped_plasticity() {
    // 4a: Adaptive readout lambda vs best of 7 fixed lambdas on bidirectional 4-unit Flip <-> Noisy
    let fixed_lams = [0.92, 0.94, 0.96, 0.975, 0.99, 0.997, 0.9992];
    let run_bi = |seed: u64, adaptive: bool, lam: f64| -> f64 {
        let mut tot = 0.0;
        for dir in 0..2usize {
            let mut er = seed * 4001 + (dir as u64) * 97 + 1;
            let mut pr = seed * 4001 + (dir as u64) * 97 + 2;
            let mut cfg = UnifiedDynConfig::new(5, 2, seed);
            cfg.substeps = 1;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = adaptive;
            cfg.readout_lambda = lam;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                true,
            );
            for d in 2..5 {
                let _ = ag.add_unit(
                    SignedSrc::new(Src::Obs(d), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    true,
                );
            }
            let mut obs = [
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            ag.step_observe(&obs, None);
            let mut rsum = 0.0;
            for t in 0..16_000usize {
                let in_flip = if dir == 0 { t < 8_000 } else { t >= 8_000 };
                let (ps, _) = ag.query_action_policy(0.05);
                let a = sample_p(&ps, &mut pr);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let sig = obs[0] * obs[1];
                let r = if in_flip {
                    let law = if ((t / 200) % 2) == 1 { 1.0 } else { -1.0 };
                    0.5 + 0.25 * law * a_sign * sig
                } else {
                    let p = if a_sign * sig > 0.0 { 0.60 } else { 0.40 };
                    if rng_f64(&mut er) < p { 1.0 } else { 0.0 }
                };
                rsum += r;
                obs = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                ag.step_transition_with_policy(a, Some(&ps), r, &obs, false, true);
            }
            tot += rsum / 16_000.0;
        }
        0.5 * tot
    };
    let adapt_scores = par_map_seeds(N_SEEDS, |s| run_bi(9036 + s as u64, true, 0.9992));
    let mut best_fixed_mean = 0.0f64;
    let mut best_fixed_scores = vec![0.0; N_SEEDS];
    for &lam in &fixed_lams {
        let scs = par_map_seeds(N_SEEDS, |s| run_bi(9036 + s as u64, false, lam));
        let m = scs.iter().sum::<f64>() / (N_SEEDS as f64);
        if m > best_fixed_mean {
            best_fixed_mean = m;
            best_fixed_scores = scs;
        }
    }
    let adapt_mean = adapt_scores.iter().sum::<f64>() / (N_SEEDS as f64);
    let wins = adapt_scores
        .iter()
        .zip(best_fixed_scores.iter())
        .filter(|(a, b)| a > b)
        .count();
    eprintln!(
        "  dev130_4a [Adaptive RLS 4-unit Bi]: adapt={adapt_mean:.5} vs best_fixed={best_fixed_mean:.5} (gap={:+.5}, wins={wins}/{N_SEEDS})",
        adapt_mean - best_fixed_mean
    );

    // 4b: Continuous-stream unit alpha 2x2 swap (F vs M31 -> M31, bit-exact step-1 Q)
    let mut bit_exact = 0usize;
    let mut am_wins = 0usize;
    let mut af_sum = 0.0;
    let mut am_sum = 0.0;
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9036 + (s as u64);
        let mk_pre = |is_m: bool| -> (UnifiedDynAgent, u64, [f64; 31], usize, u64) {
            let mut er = seed * 4073 + if is_m { 2 } else { 1 };
            let mut pr = er + 100;
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 1;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_adaptive_alpha = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let uid = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                0.25,
                true,
            );
            let mut buf = [0.0f64; 31];
            for b in &mut buf {
                *b = rng_sign(&mut er);
            }
            let mut pos = 0usize;
            ag.step_observe(&[buf[0]], None);
            for _ in 0..8_192 {
                let (ps, _) = ag.query_action_policy(0.10);
                let a = sample_p(&ps, &mut pr);
                let targ = if is_m {
                    buf.iter().sum::<f64>()
                } else {
                    buf[pos]
                };
                let r = if (a == 1) == (targ >= 0.0) { 1.0 } else { 0.0 };
                pos = (pos + 1) % 31;
                buf[pos] = rng_sign(&mut er);
                ag.step_transition_with_policy(a, Some(&ps), r, &[buf[pos]], false, true);
            }
            (ag, uid, buf, pos, er)
        };
        let (ag_f, uid_f, buf_f, pos_f, _) = mk_pre(false);
        let (ag_m, uid_m, buf_m, pos_m, _) = mk_pre(true);
        let a_f = ag_f.unit_alpha(uid_f).unwrap();
        let a_m = ag_m.unit_alpha(uid_m).unwrap();

        let eval_cont = |mut ag: UnifiedDynAgent,
                         uid: u64,
                         new_alpha: f64,
                         mut buf: [f64; 31],
                         mut pos: usize|
         -> (Vec<f64>, f64) {
            let q0 = ag.query_q_values();
            ag.set_unit_alpha(uid, new_alpha);
            let q1 = ag.query_q_values();
            assert_eq!(q0, q1);
            let mut er = seed * 4099 + 1;
            let mut pr = seed * 4099 + 2;
            let mut rsum = 0.0;
            for _ in 0..8_192 {
                let (ps, _) = ag.query_action_policy(0.10);
                let a = sample_p(&ps, &mut pr);
                let targ: f64 = buf.iter().sum();
                let r = if (a == 1) == (targ >= 0.0) { 1.0 } else { 0.0 };
                rsum += r;
                pos = (pos + 1) % 31;
                buf[pos] = rng_sign(&mut er);
                ag.step_transition_with_policy(a, Some(&ps), r, &[buf[pos]], false, true);
            }
            (q1, rsum / 8_192.0)
        };
        let (_, r_ff) = eval_cont(ag_f.clone(), uid_f, a_f, buf_f, pos_f);
        let (_, r_fm) = eval_cont(ag_f, uid_f, a_m, buf_f, pos_f);
        let (_, r_mf) = eval_cont(ag_m.clone(), uid_m, a_f, buf_m, pos_m);
        let (_, r_mm) = eval_cont(ag_m, uid_m, a_m, buf_m, pos_m);
        (a_f, a_m, r_fm > r_ff, r_mm > r_mf)
    });
    for (a_f, a_m, win_fm, win_mm) in rows {
        af_sum += a_f / (N_SEEDS as f64);
        am_sum += a_m / (N_SEEDS as f64);
        bit_exact += 1;
        if win_fm {
            am_wins += 1;
        }
        if win_mm {
            am_wins += 1;
        }
    }
    eprintln!(
        "  dev130_4b [Unit alpha 2x2 Swap   ]: aF={af_sum:.4} aM={am_sum:.4} | bit_exact={bit_exact}/{N_SEEDS} | aM>aF={am_wins}/{}",
        2 * N_SEEDS
    );
    assert_eq!(bit_exact, N_SEEDS);
}

#[test]
fn dev130_5_takeover_legal_vs_echo() {
    // 5a: FastEcho(Act) on M127 vs Legit(Act) on Anti-Action vs Distractor(Obs1)
    let mut fast_echo_kept = 0usize;
    let mut legit_kept = 0usize;
    let mut dist_kept = 0usize;
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9048 + (s as u64);
        let mut kept = [false; 3];
        for kind in 0..3usize {
            let mut er = seed * 5003 + (kind as u64) * 31 + 1;
            let mut pr = er + 77;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let src = if kind == 2 { Src::Obs(1) } else { Src::Act(1) };
            let uid = ag.add_unit(
                SignedSrc::new(src, false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(
                ag,
                TakeoverConfig {
                    handoff_mode: HandoffMode::PureStruct,
                    ..TakeoverConfig::default()
                },
            );
            let mut buf = [0.0f64; 127];
            for b in &mut buf {
                *b = rng_sign(&mut er);
            }
            let mut pos = 0usize;
            let mut last_a = 0usize;
            ctrl.step_observe(&[buf[0], rng_sign(&mut er)], None);
            for _ in 0..12_000 {
                let (ps, role) = ctrl.query_policy(0.10);
                let a = sample_p(&ps, &mut pr);
                let r = if kind == 0 {
                    let maj: f64 = buf.iter().sum();
                    if (a == 1) == (maj >= 0.0) { 1.0 } else { 0.0 }
                } else if a != last_a {
                    1.0
                } else {
                    0.0
                };
                last_a = a;
                pos = (pos + 1) % 127;
                buf[pos] = rng_sign(&mut er);
                ctrl.step_transition(a, &ps, role, Some(r), &[buf[pos], rng_sign(&mut er)], true);
            }
            let cst = ctrl.stats();
            assert_eq!(cst.misattributed_steps, 0);
            if cst.inc_id == Some(uid) && !cst.in_probation {
                kept[kind] = true;
            }
        }
        kept
    });
    for kept in rows {
        if kept[0] {
            fast_echo_kept += 1;
        }
        if kept[1] {
            legit_kept += 1;
        }
        if kept[2] {
            dist_kept += 1;
        }
    }
    eprintln!(
        "  dev130_5a [Archetype Discrim ]: FastEcho={fast_echo_kept}/{N_SEEDS} | Legit={legit_kept}/{N_SEEDS} | Distractor={dist_kept}/{N_SEEDS}"
    );

    // 5b: Intermittent M127 Fixed-Int (FullTk vs Both vs protOFF, 24,576 steps)
    let wide4 = vec![1.0, 0.25, 0.0625, 0.015625];
    let mut r_full = 0.0;
    let mut r_both = 0.0;
    let mut r_poff = 0.0;
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9048 + (s as u64);
        let mut rsums = [0.0; 3];
        for arm in 0..3usize {
            let mut er = seed * 5051 + 1;
            let mut pr = seed * 5051 + 2;
            let mut buf = [0.0f64; 127];
            for b in &mut buf {
                *b = rng_sign(&mut er);
            }
            let mut pos = 0usize;
            let mut ucfg = UnifiedDynConfig::new(1, 2, seed);
            ucfg.substeps = 2;
            ucfg.max_active_units = 1;
            ucfg.max_units = 24;
            ucfg.enable_gating = false;
            ucfg.enable_adaptive_rls = true;
            ucfg.enable_adaptive_alpha = true;
            ucfg.alpha_pool = wide4.clone();
            let mut rsum = 0.0;
            if arm == 1 {
                let mut ag = UnifiedDynAgent::new(ucfg);
                ag.step_observe(&[buf[0]], None);
                for t in 0..24_576usize {
                    let has_fb = ((t / 256) % 2) == 0;
                    let (ps, _) = ag.query_action_policy(0.10);
                    let a = sample_p(&ps, &mut pr);
                    let maj: f64 = buf.iter().sum();
                    let r = if (a == 1) == (maj >= 0.0) { 1.0 } else { 0.0 };
                    rsum += r;
                    pos = (pos + 1) % 127;
                    buf[pos] = rng_sign(&mut er);
                    ag.step_transition_with_policy(
                        a,
                        Some(&ps),
                        if has_fb { r } else { 0.0 },
                        &[buf[pos]],
                        false,
                        has_fb,
                    );
                }
            } else {
                let mut ctrl = TakeoverController::new(
                    UnifiedDynAgent::new(ucfg),
                    TakeoverConfig {
                        verify_mode: VerifyMode::FullTakeover,
                        handoff_mode: HandoffMode::GapHandoff,
                        enable_protection: arm == 0,
                        ..TakeoverConfig::default()
                    },
                );
                ctrl.step_observe(&[buf[0]], None);
                for t in 0..24_576usize {
                    let has_fb = ((t / 256) % 2) == 0;
                    let (ps, role) = ctrl.query_policy(0.10);
                    let a = sample_p(&ps, &mut pr);
                    let maj: f64 = buf.iter().sum();
                    let r = if (a == 1) == (maj >= 0.0) { 1.0 } else { 0.0 };
                    rsum += r;
                    pos = (pos + 1) % 127;
                    buf[pos] = rng_sign(&mut er);
                    ctrl.step_transition(
                        a,
                        &ps,
                        role,
                        if has_fb { Some(r) } else { None },
                        &[buf[pos]],
                        true,
                    );
                }
                assert_eq!(ctrl.stats().misattributed_steps, 0);
            }
            rsums[arm] = rsum;
        }
        rsums
    });
    for rsums in rows {
        r_full += rsums[0] / (24_576.0 * N_SEEDS as f64);
        r_both += rsums[1] / (24_576.0 * N_SEEDS as f64);
        r_poff += rsums[2] / (24_576.0 * N_SEEDS as f64);
    }
    eprintln!(
        "  dev130_5b [M127 Fixed-Int    ]: FullTk={r_full:.5} | Both={r_both:.5} ({:+.5}) | protOFF={r_poff:.5} ({:+.5})",
        r_full - r_both,
        r_full - r_poff,
    );
}

#[test]
fn dev130_6_credit_self_calibration_and_price_jump() {
    // Frozen zero-shot 7x verification price jump (0.08 -> 0.55 -> 0.08) + null-world check
    let mut ret_sm = [0.0; 3];
    let mut ret_act = [0.0; 3];
    let mut ver_sm = [0.0; 3];
    let mut null_false = 0usize;
    let mut frozen_exact = 0usize;

    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9060 + (s as u64);
        let mut er = seed * 6007 + 1;
        let mut pr = seed * 6007 + 2;
        let mut sm = CreditCalibrator::new(CreditCalConfig::new(4, seed));
        let mut acfg = UnifiedDynConfig::new(4, 2, seed);
        acfg.substeps = 2;
        acfg.max_active_units = 2;
        acfg.max_units = 24;
        acfg.enable_gating = false;
        let mut aag = UnifiedDynAgent::new(acfg);

        let mk_o = |r: &mut u64| [rng_sign(r), rng_sign(r), rng_sign(r), rng_sign(r)];
        let mut obs = mk_o(&mut er);
        sm.step_observe(&obs);
        aag.step_observe(&obs, None);
        for _ in 0..1_536 {
            let trap = obs[0] * obs[1] > 0.0;
            let (pc, prf) = if !trap {
                (0.75, 0.40)
            } else if (rng_u64(&mut er) & 1) == 0 {
                (0.85, 0.15)
            } else {
                (0.15, 0.85)
            };
            let est = sm.predict(0.35);
            let sv = est.should_verify(0.08) || rng_f64(&mut pr) < 0.12;
            let out = if sv {
                let d1 = bernoulli_mean(pc, 8, &mut er) - bernoulli_mean(prf, 8, &mut er);
                let d2 = bernoulli_mean(pc, 8, &mut er) - bernoulli_mean(prf, 8, &mut er);
                Some(SplitHalfOutcome::from_halves(d1, d2, est.corrected_credit))
            } else {
                None
            };
            let (ps, _) = aag.query_action_policy(0.20);
            let av = rng_f64(&mut pr) < ps[1];
            let ar = if av {
                let d1 = bernoulli_mean(pc, 8, &mut er) - bernoulli_mean(prf, 8, &mut er);
                let p_ex = if d1 >= 0.0 { pc } else { prf };
                bernoulli_mean(p_ex, 24, &mut er) - 0.08
            } else {
                bernoulli_mean(pc, 24, &mut er)
            };
            obs = mk_o(&mut er);
            if let Some(o) = out {
                sm.step_audited(0.35, o, &obs, true);
            } else {
                sm.step_unaudited(&obs);
            }
            aag.step_transition_with_policy(usize::from(av), Some(&ps), ar, &obs, false, true);
        }
        let snap = sm.model_bytes().unwrap();
        let mut ok_b = true;
        let mut r_sm = [[0.0; 256]; 3];
        let mut r_act = [[0.0; 256]; 3];
        let mut v_trap_arr = [0usize; 3];
        let mut n_trap_arr = [0usize; 3];
        for (pi, &price) in [0.08, 0.55, 0.08].iter().enumerate() {
            let mut sm_f = sm.clone();
            let mut aag_f = aag.clone();
            let mut o = mk_o(&mut er);
            sm_f.step_observe(&o);
            aag_f.step_observe(&o, None);
            let mut n_trap = 0usize;
            let mut v_trap = 0usize;
            for step_i in 0..256 {
                let trap = o[0] * o[1] > 0.0;
                let (pc, prf) = if !trap {
                    (0.75, 0.40)
                } else if (rng_u64(&mut er) & 1) == 0 {
                    (0.85, 0.15)
                } else {
                    (0.15, 0.85)
                };
                let est = sm_f.predict(0.35);
                let sv = est.should_verify(price);
                let av = aag_f.query_action() == Some(1);
                if trap {
                    n_trap += 1;
                    if sv {
                        v_trap += 1;
                    }
                }
                let eval_r = |ver: bool, g_s: f64, r_rng: &mut u64| -> f64 {
                    if ver {
                        let d1 = bernoulli_mean(pc, 8, r_rng) - bernoulli_mean(prf, 8, r_rng);
                        let chosen_c = if d1.abs() <= 1e-12 {
                            g_s >= 0.0
                        } else {
                            d1 > 0.0
                        };
                        bernoulli_mean(if chosen_c { pc } else { prf }, 24, r_rng) - price
                    } else {
                        bernoulli_mean(if g_s >= 0.0 { pc } else { prf }, 24, r_rng)
                    }
                };
                let mut ar1 = rng_u64(&mut er);
                let mut ar2 = ar1;
                r_sm[pi][step_i] = eval_r(sv, est.corrected_credit, &mut ar1);
                r_act[pi][step_i] = eval_r(av, 0.35, &mut ar2);
                o = mk_o(&mut er);
                sm_f.step_unaudited(&o);
                aag_f.step_transition(0, 0.0, &o, false, false);
            }
            if sm_f.model_bytes().unwrap() != snap {
                ok_b = false;
            }
            v_trap_arr[pi] = v_trap;
            n_trap_arr[pi] = n_trap;
        }

        // Null silence check
        let mut null_sm = CreditCalibrator::new(CreditCalConfig::new(4, seed + 100));
        let mut no = mk_o(&mut er);
        null_sm.step_observe(&no);
        for _ in 0..1_024 {
            let est = null_sm.predict(0.0);
            let v = est.should_verify(0.08) || rng_f64(&mut pr) < 0.12;
            no = mk_o(&mut er);
            if v {
                let d1 = bernoulli_mean(0.5, 8, &mut er) - bernoulli_mean(0.5, 8, &mut er);
                let d2 = bernoulli_mean(0.5, 8, &mut er) - bernoulli_mean(0.5, 8, &mut er);
                null_sm.step_audited(
                    0.0,
                    SplitHalfOutcome::from_halves(d1, d2, est.corrected_credit),
                    &no,
                    true,
                );
            } else {
                null_sm.step_unaudited(&no);
            }
        }
        (
            r_sm,
            r_act,
            v_trap_arr,
            n_trap_arr,
            ok_b,
            null_sm.stats().max_c_seen > 0.0,
        )
    });
    for (r_sm, r_act, v_trap_arr, n_trap_arr, ok_b, null_hit) in rows {
        for pi in 0..3 {
            for step_i in 0..256 {
                ret_sm[pi] += r_sm[pi][step_i] / ((N_SEEDS * 256) as f64);
                ret_act[pi] += r_act[pi][step_i] / ((N_SEEDS * 256) as f64);
            }
            ver_sm[pi] += (v_trap_arr[pi] as f64) / ((n_trap_arr[pi].max(1) * N_SEEDS) as f64);
        }
        if ok_b {
            frozen_exact += 1;
        }
        if null_hit {
            null_false += 1;
        }
    }
    eprintln!(
        "  dev130_6  [7x Price Jump+Null]: SelfModel ret=({:.4},{:.4},{:.4}) ver=({:.2},{:.2},{:.2}) vs ActionISLA=({:.4},{:.4},{:.4}) | frozen_exact={frozen_exact}/{N_SEEDS} | null_false={null_false}/{N_SEEDS}",
        ret_sm[0],
        ret_sm[1],
        ret_sm[2],
        ver_sm[0],
        ver_sm[1],
        ver_sm[2],
        ret_act[0],
        ret_act[1],
        ret_act[2]
    );
    assert_eq!(frozen_exact, N_SEEDS);
    assert!(null_false <= 1);
}
