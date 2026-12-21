//! Stage 13.0 Confirmatory Suite: Unified 4-Pillar Core, Fixed-Origin Coordinate Invariance,
//! Single-Agent Continuous Inertial Rollout, & Six Retained Stage 12 Capabilities
//! (`R130-1`..`R130-6`, 24 strictly unseen seeds `31200..=31223`).
//!
//! Strictly implements `docs/SPEC-STAGE13.0.md` against frozen Commit 1 (`6b71534`).

use super::{par_map_seeds, rng_f64, rng_sign, rng_u64};
use isla_core::{
    CreditCalConfig, CreditCalibrator, HandoffMode, ProbeOverrides, SignedSrc, SplitHalfOutcome,
    Src, TakeoverConfig, TakeoverController, UnifiedDynAgent, UnifiedDynConfig, VerifyMode,
    save_bytes,
};

const N_SEEDS: usize = 24;
const BASE_SEED: u64 = 31_200;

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

fn run_r130_1() -> bool {
    println!("\n--- R130-1: Coordinate-Drift Immunity & Single-Agent Inertial 16-Step Rollout ---");
    let mut bit_exact = 0usize;
    let mut max_cons = 0.0f64;

    // 1a: Cross-action fixed-origin invariance
    let rows_1a = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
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
        (
            (q0_before - 0.5).abs() < 1e-3 && q0_before.to_bits() == q0_after.to_bits(),
            ag.conservation_error(),
        )
    });
    for (exact, cons) in rows_1a {
        if exact {
            bit_exact += 1;
        }
        max_cons = max_cons.max(cons);
    }
    println!("  1a [Cross-Action Fixed-Origin]: bit_exact={bit_exact}/{N_SEEDS}");

    // 1b: Single unified agent continuous inertial 16-step rollout via RolloutView
    let mut ok_1b = true;
    for (idx, &(label, seeded, positive_shift, lim1, lim16)) in [
        ("Pre-seeded identity ", true, false, 1e-4, 5e-4),
        ("Empty-pool [-1,1]   ", false, false, 0.030, 0.045),
        ("Empty-pool [0,1]    ", false, true, 0.040, 0.060),
    ]
    .iter()
    .enumerate()
    {
        let mut rmse1_sum = 0.0;
        let mut rmse16_sum = 0.0;
        let mut isolated = 0usize;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut er = seed * 1009 + (idx as u64) * 31 + 1;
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
            let cons = ag.conservation_error();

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
                cons,
                ok_iso,
                (sq1 / (2.0 * 64.0)).sqrt(),
                (sq16 / (2.0 * 64.0 * 16.0)).sqrt(),
            )
        });
        for (cons, ok_iso, r1, r16) in rows {
            max_cons = max_cons.max(cons);
            if ok_iso {
                isolated += 1;
            }
            rmse1_sum += r1 / (N_SEEDS as f64);
            rmse16_sum += r16 / (N_SEEDS as f64);
        }
        println!(
            "  1b [{label}]: rmse_1step={rmse1_sum:.6} | rmse_16step={rmse16_sum:.6} | rollout_isolated={isolated}/{N_SEEDS}"
        );
        if rmse1_sum > lim1 || rmse16_sum > lim16 || isolated != N_SEEDS {
            ok_1b = false;
        }
    }
    let ok = bit_exact == N_SEEDS && ok_1b && max_cons < 1e-12;
    println!(
        "  max_cons={max_cons:.2e} => R130-1: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn run_r130_2() -> bool {
    println!("\n--- R130-2: Zero-Marginal Composition & Conserved Trophic Credit Backflow ---");
    let mut accs = [0.0f64; 3];
    let mut def_sol = 0usize;
    let mut def_zero_c = 0usize;
    let mut all_inv = true;
    let mut max_cons = 0.0f64;

    for (idx, &(label, trophic_share, shuf_res)) in [
        ("Default    ", 0.45, false),
        ("Shuf-Res   ", 0.45, true),
        ("Trophic-OFF", 0.0, false),
    ]
    .iter()
    .enumerate()
    {
        let mut solved = 0usize;
        let mut zero_c_fed = 0usize;
        let mut dang0 = 0usize;
        let mut cap_ok = 0usize;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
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
                if (fz.query_action().unwrap_or(0) == 1) == (o[0] * o[1] * o[2] * o[3] > 0.0) {
                    ok += 1;
                }
            }
            let acc = (ok as f64) / 512.0;
            let has_zero_c = ag
                .units()
                .iter()
                .any(|u| u.c == 0.0 && u.trophic_in_total > 0.5);
            (
                acc,
                has_zero_c,
                ag.dangling_ref_count() == 0,
                ag.active_set_consistent(),
                ag.conservation_error(),
            )
        });
        for (acc, has_zero_c, d0, cap, cons) in rows {
            accs[idx] += acc / (N_SEEDS as f64);
            if acc >= 0.90 {
                solved += 1;
            }
            if has_zero_c {
                zero_c_fed += 1;
            }
            if d0 {
                dang0 += 1;
            }
            if cap {
                cap_ok += 1;
            }
            max_cons = max_cons.max(cons);
        }
        if idx == 0 {
            def_sol = solved;
            def_zero_c = zero_c_fed;
        }
        if dang0 != N_SEEDS || cap_ok != N_SEEDS {
            all_inv = false;
        }
        println!(
            "  [4-bit abcd {label}]: acc={:.4} | sol={solved}/{N_SEEDS} | zero_c_fed={zero_c_fed}/{N_SEEDS} | dang0={dang0}/{N_SEEDS} cap={cap_ok}/{N_SEEDS}",
            accs[idx]
        );
    }
    let ok = accs[0] >= 0.80
        && def_sol >= 14
        && def_zero_c >= 18
        && (accs[0] - accs[1]) >= 0.25
        && (accs[0] - accs[2]) >= 0.12
        && all_inv
        && max_cons < 1e-12;
    println!(
        "  max_cons={max_cons:.2e} => R130-2: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn run_r130_3() -> bool {
    println!("\n--- R130-3: Triple White-Noise Silence & Dormant Same-UnitId Recovery ---");
    let mut max_cons = 0.0f64;
    let mut ok_3a = true;
    for (label, obs_dim, act_dim, sparse, pred_obs, min_sil) in [
        ("5ch-2act Fair   ", 5usize, 2usize, false, false, 23usize),
        ("5ch-3act 5%Sp   ", 5usize, 3usize, true, false, 23usize),
        ("4ch Cont PredObs", 4usize, 2usize, false, true, 21usize),
    ] {
        let mut silent = 0usize;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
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
            (ag.conservation_error(), ag.stats().max_c_seen == 0.0)
        });
        for (cons, is_silent) in rows {
            max_cons = max_cons.max(cons);
            if is_silent {
                silent += 1;
            }
        }
        println!("  3a [WN {label}]: silent={silent}/{N_SEEDS} (gate >={min_sil})");
        if silent < min_sil {
            ok_3a = false;
        }
    }

    let mut p2_z = [0usize; 2];
    let mut p3_acc = [0.0f64; 2];
    let mut same_id = [0usize; 2];
    for (idx, &(label, dormant_on)) in [("Dormant-ON ", true), ("Dormant-OFF", false)]
        .iter()
        .enumerate()
    {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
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
            let p2_zero = ag.stats().active_unit_count == 0;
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
            let has_same = ag
                .units()
                .iter()
                .any(|u| u.c > 0.0 && p1_ids.contains(&u.id));
            (
                p2_zero,
                (ok as f64) / 256.0,
                has_same,
                ag.conservation_error(),
            )
        });
        for (p2_zero, acc, has_same, cons) in rows {
            if p2_zero {
                p2_z[idx] += 1;
            }
            p3_acc[idx] += acc / (N_SEEDS as f64);
            if has_same {
                same_id[idx] += 1;
            }
            max_cons = max_cons.max(cons);
        }
        println!(
            "  3b [{label}]: p2_zero={}/{N_SEEDS} | p3_600={:.4} | same_id={}/{N_SEEDS}",
            p2_z[idx], p3_acc[idx], same_id[idx]
        );
    }
    let ok_3b =
        p2_z[0] >= 23 && p3_acc[0] >= 0.90 && same_id[0] >= 12 && same_id[0] >= same_id[1] + 10;
    let ok = ok_3a && ok_3b && max_cons < 1e-12;
    println!(
        "  max_cons={max_cons:.2e} => R130-3: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn run_r130_4() -> bool {
    println!("\n--- R130-4: Experience-Shaped Plasticity (Readout beta & Unit alpha) ---");
    // 4a: Bidirectional 4-unit Flip200 <-> Noisy40%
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
    let adapt_scores = par_map_seeds(N_SEEDS, |s| run_bi(BASE_SEED + s as u64, true, 0.9992));
    let mut best_fixed_mean = 0.0f64;
    let mut best_fixed_lam = 0.0f64;
    let mut best_fixed_scores = vec![0.0; N_SEEDS];
    for &lam in &fixed_lams {
        let scs = par_map_seeds(N_SEEDS, |s| run_bi(BASE_SEED + s as u64, false, lam));
        let m = scs.iter().sum::<f64>() / (N_SEEDS as f64);
        if m > best_fixed_mean {
            best_fixed_mean = m;
            best_fixed_lam = lam;
            best_fixed_scores = scs;
        }
    }
    let adapt_mean = adapt_scores.iter().sum::<f64>() / (N_SEEDS as f64);
    let wins = adapt_scores
        .iter()
        .zip(best_fixed_scores.iter())
        .filter(|(a, b)| a > b)
        .count();
    let gap = adapt_mean - best_fixed_mean;
    println!(
        "  4a [Adaptive RLS 4-unit Bi]: adapt={adapt_mean:.5} vs best_fixed({best_fixed_lam})={best_fixed_mean:.5} (gap={gap:+.5}, wins={wins}/{N_SEEDS})"
    );

    // 4b: Continuous-stream unit alpha 2x2 swap into M31
    let mut bit_exact = 0usize;
    let mut am_wins = 0usize;
    let mut af_sum = 0.0;
    let mut am_sum = 0.0;
    let rows_4b = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mk_pre = |is_m: bool| -> (UnifiedDynAgent, u64, [f64; 31], usize) {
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
            (ag, uid, buf, pos)
        };
        let (ag_f, uid_f, buf_f, pos_f) = mk_pre(false);
        let (ag_m, uid_m, buf_m, pos_m) = mk_pre(true);
        let a_f = ag_f.unit_alpha(uid_f).unwrap();
        let a_m = ag_m.unit_alpha(uid_m).unwrap();

        let eval_cont = |mut ag: UnifiedDynAgent,
                         uid: u64,
                         new_alpha: f64,
                         mut buf: [f64; 31],
                         mut pos: usize|
         -> (bool, f64) {
            let q0 = ag.query_q_values();
            ag.set_unit_alpha(uid, new_alpha);
            let exact = ag.query_q_values() == q0;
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
            (exact, rsum / 8_192.0)
        };
        let (e1, r_ff) = eval_cont(ag_f.clone(), uid_f, a_f, buf_f, pos_f);
        let (e2, r_fm) = eval_cont(ag_f, uid_f, a_m, buf_f, pos_f);
        let (e3, r_mf) = eval_cont(ag_m.clone(), uid_m, a_f, buf_m, pos_m);
        let (e4, r_mm) = eval_cont(ag_m, uid_m, a_m, buf_m, pos_m);
        (a_f, a_m, e1 && e2 && e3 && e4, r_fm > r_ff, r_mm > r_mf)
    });
    for (a_f, a_m, exact, w1, w2) in rows_4b {
        af_sum += a_f / (N_SEEDS as f64);
        am_sum += a_m / (N_SEEDS as f64);
        if exact {
            bit_exact += 1;
        }
        if w1 {
            am_wins += 1;
        }
        if w2 {
            am_wins += 1;
        }
    }
    println!(
        "  4b [Unit alpha 2x2 Swap   ]: aF={af_sum:.4} aM={am_sum:.4} (diff={:+.4}) | bit_exact={bit_exact}/{N_SEEDS} | aM>aF={am_wins}/{}",
        af_sum - am_sum,
        2 * N_SEEDS
    );

    let ok_4a = gap >= 0.008 && wins >= 20;
    let ok_4b = (af_sum - am_sum) >= 0.70 && bit_exact == N_SEEDS && am_wins >= 44;
    let ok = ok_4a && ok_4b;
    println!("  => R130-4: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_r130_5() -> bool {
    println!("\n--- R130-5: Legal Action Memory vs. Parasitic Echo & Intermittent Takeover ---");
    let mut mis_tot = 0u64;
    let mut max_cons = 0.0f64;

    // 5a: Controlled archetype discrimination
    let mut fast_echo_kept = 0usize;
    let mut legit_kept = 0usize;
    let mut legit_fz = 0.0;
    let mut dist_kept = 0usize;
    let rows_5a = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut s_mis = 0u64;
        let mut s_cons = 0.0f64;
        let (mut fe, mut lg, mut ds) = (false, false, false);
        let mut s_legit_fz = 0.0;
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
            s_mis += cst.misattributed_steps;
            s_cons = s_cons.max(ctrl.conservation_error());
            if cst.inc_id == Some(uid) && !cst.in_probation {
                match kind {
                    0 => fe = true,
                    1 => lg = true,
                    _ => ds = true,
                }
            }
            if kind == 1 {
                let mut f_ok = 0.0;
                for _ in 0..2_048 {
                    let a = ctrl.query_frozen_action().unwrap_or(0);
                    if a != last_a {
                        f_ok += 1.0;
                    }
                    last_a = a;
                    pos = (pos + 1) % 127;
                    buf[pos] = rng_sign(&mut er);
                    ctrl.step_frozen(a, &[buf[pos], rng_sign(&mut er)]);
                }
                s_legit_fz = f_ok / 2_048.0;
            }
        }
        (s_mis, s_cons, fe, lg, ds, s_legit_fz)
    });
    for (s_mis, s_cons, fe, lg, ds, s_legit_fz) in rows_5a {
        mis_tot += s_mis;
        max_cons = max_cons.max(s_cons);
        if fe {
            fast_echo_kept += 1;
        }
        if lg {
            legit_kept += 1;
        }
        if ds {
            dist_kept += 1;
        }
        legit_fz += s_legit_fz / (N_SEEDS as f64);
    }
    println!(
        "  5a [Archetype Discrim]: FastEcho={fast_echo_kept}/{N_SEEDS} | Legit={legit_kept}/{N_SEEDS} (fz={legit_fz:.4}) | Distractor={dist_kept}/{N_SEEDS}"
    );

    // 5b: Intermittent feedback on M127 Fixed-Int & Xor-M63 Fixed-Int (24,576 steps)
    let wide4 = vec![1.0, 0.25, 0.0625, 0.015625];
    let mut ok_5b = true;
    for (wlabel, is_xor) in [("M127 Fixed-Int   ", false), ("Xor-M63 Fixed-Int", true)] {
        let mut rets = [0.0f64; 3]; // 0: FullTk(prot=ON), 1: Both, 2: FullTk(prot=OFF)
        let obs_dim = if is_xor { 2usize } else { 1usize };
        let win = if is_xor { 63usize } else { 127usize };
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
            let mut s_rsums = [0.0f64; 3];
            let mut s_mis = 0u64;
            let mut s_cons = 0.0f64;
            for arm in 0..3usize {
                let mut er = seed * 5051 + if is_xor { 17 } else { 1 };
                let mut pr = seed * 5051 + if is_xor { 18 } else { 2 };
                let mut buf = vec![0.0f64; win];
                let mut cur_o = vec![0.0f64; obs_dim];
                for b in &mut buf {
                    for v in &mut cur_o {
                        *v = rng_sign(&mut er);
                    }
                    *b = if is_xor {
                        cur_o[0] * cur_o[1]
                    } else {
                        cur_o[0]
                    };
                }
                let mut pos = 0usize;
                let mut ucfg = UnifiedDynConfig::new(obs_dim, 2, seed);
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
                    ag.step_observe(&cur_o, None);
                    for t in 0..24_576usize {
                        let has_fb = ((t / 256) % 2) == 0;
                        let (ps, _) = ag.query_action_policy(0.10);
                        let a = sample_p(&ps, &mut pr);
                        let maj: f64 = buf.iter().sum();
                        let r = if (a == 1) == (maj >= 0.0) { 1.0 } else { 0.0 };
                        rsum += r;
                        for v in &mut cur_o {
                            *v = rng_sign(&mut er);
                        }
                        pos = (pos + 1) % win;
                        buf[pos] = if is_xor {
                            cur_o[0] * cur_o[1]
                        } else {
                            cur_o[0]
                        };
                        ag.step_transition_with_policy(
                            a,
                            Some(&ps),
                            if has_fb { r } else { 0.0 },
                            &cur_o,
                            false,
                            has_fb,
                        );
                    }
                    s_cons = s_cons.max(ag.conservation_error());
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
                    ctrl.step_observe(&cur_o, None);
                    for t in 0..24_576usize {
                        let has_fb = ((t / 256) % 2) == 0;
                        let (ps, role) = ctrl.query_policy(0.10);
                        let a = sample_p(&ps, &mut pr);
                        let maj: f64 = buf.iter().sum();
                        let r = if (a == 1) == (maj >= 0.0) { 1.0 } else { 0.0 };
                        rsum += r;
                        for v in &mut cur_o {
                            *v = rng_sign(&mut er);
                        }
                        pos = (pos + 1) % win;
                        buf[pos] = if is_xor {
                            cur_o[0] * cur_o[1]
                        } else {
                            cur_o[0]
                        };
                        ctrl.step_transition(
                            a,
                            &ps,
                            role,
                            if has_fb { Some(r) } else { None },
                            &cur_o,
                            true,
                        );
                    }
                    s_mis += ctrl.stats().misattributed_steps;
                    s_cons = s_cons.max(ctrl.conservation_error());
                }
                s_rsums[arm] = rsum;
            }
            (s_rsums, s_mis, s_cons)
        });
        for (s_rsums, s_mis, s_cons) in rows {
            for arm in 0..3 {
                rets[arm] += s_rsums[arm] / (24_576.0 * N_SEEDS as f64);
            }
            mis_tot += s_mis;
            max_cons = max_cons.max(s_cons);
        }
        let d_both = rets[0] - rets[1];
        let d_poff = rets[0] - rets[2];
        println!(
            "  5b [{wlabel}]: FullTk={:.5} | Both={:.5} ({d_both:+.5}) | protOFF={:.5} ({d_poff:+.5})",
            rets[0], rets[1], rets[2]
        );
        if d_both < 0.015 || d_poff < 0.015 {
            ok_5b = false;
        }
    }
    let ok_5a = fast_echo_kept <= 3 && legit_kept >= 22 && legit_fz >= 0.98 && dist_kept == 0;
    let ok = ok_5a && ok_5b && mis_tot == 0 && max_cons < 1e-12;
    println!(
        "  misattr={mis_tot} max_cons={max_cons:.2e} => R130-5: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn run_r130_6() -> bool {
    println!("\n--- R130-6: Credit Self-Calibration, Null Silence, & Frozen 7x Price Jump ---");
    let mut ret_sm = [0.0; 3];
    let mut ret_act = [0.0; 3];
    let mut ver_sm = [0.0; 3];
    let mut vov_trap_hi = 0.0;
    let mut vov_clean_hi = 0.0;
    let mut n_trap_hi = 0usize;
    let mut n_clean_hi = 0usize;
    let mut frozen_exact = 0usize;

    let mut null_false = 0usize;
    let mut null_ver_gt_30 = 0usize;
    let mut null_bias = 0.0;
    let mut null_vov = 0.0;
    let mut max_cons = 0.0f64;

    let rows_6 = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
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
        let mut s_cons = sm.conservation_error().max(aag.conservation_error());

        let snap = sm.model_bytes().unwrap();
        let mut ok_b = true;
        let mut s_ret: Vec<(usize, f64, f64)> = Vec::with_capacity(3 * 256);
        let mut s_vov_hi: Vec<(bool, f64)> = Vec::with_capacity(256);
        let mut s_ver = [0.0f64; 3];
        for (pi, &price) in [0.08, 0.55, 0.08].iter().enumerate() {
            let mut sm_f = sm.clone();
            let mut aag_f = aag.clone();
            let mut o = mk_o(&mut er);
            sm_f.step_observe(&o);
            aag_f.step_observe(&o, None);
            let mut n_trap = 0usize;
            let mut v_trap = 0usize;
            for _ in 0..256 {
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
                    if pi == 1 {
                        s_vov_hi.push((true, est.vov_pred));
                    }
                } else if pi == 1 {
                    s_vov_hi.push((false, est.vov_pred));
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
                s_ret.push((
                    pi,
                    eval_r(sv, est.corrected_credit, &mut ar1),
                    eval_r(av, 0.35, &mut ar2),
                ));
                o = mk_o(&mut er);
                sm_f.step_unaudited(&o);
                aag_f.step_transition(0, 0.0, &o, false, false);
            }
            if sm_f.model_bytes().unwrap() != snap {
                ok_b = false;
            }
            s_ver[pi] = (v_trap as f64) / ((n_trap.max(1) * N_SEEDS) as f64);
        }

        // 6a: Split-half null world silence
        let mut null_sm = CreditCalibrator::new(CreditCalConfig::new(4, seed + 100));
        let mut no = mk_o(&mut er);
        null_sm.step_observe(&no);
        let mut sv_late = 0usize;
        let mut s_null: Vec<(f64, f64)> = Vec::with_capacity(512);
        for t in 0..1_024usize {
            let est = null_sm.predict(0.0);
            let v = est.should_verify(0.08) || rng_f64(&mut pr) < 0.12;
            if t >= 512 {
                s_null.push((est.bias_pred.abs(), est.vov_pred));
                if v {
                    sv_late += 1;
                }
            }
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
        let nst = null_sm.stats();
        s_cons = s_cons.max(nst.conservation_error);
        (
            s_ret,
            s_vov_hi,
            s_ver,
            ok_b,
            s_null,
            nst.max_c_seen > 0.0,
            (sv_late as f64) / 512.0 > 0.30,
            s_cons,
        )
    });
    for (s_ret, s_vov_hi, s_ver, ok_b, s_null, nf, nv, s_cons) in rows_6 {
        for (pi, r_sm, r_act) in s_ret {
            ret_sm[pi] += r_sm / ((N_SEEDS * 256) as f64);
            ret_act[pi] += r_act / ((N_SEEDS * 256) as f64);
        }
        for (is_trap, vp) in s_vov_hi {
            if is_trap {
                n_trap_hi += 1;
                vov_trap_hi += vp;
            } else {
                n_clean_hi += 1;
                vov_clean_hi += vp;
            }
        }
        for pi in 0..3 {
            ver_sm[pi] += s_ver[pi];
        }
        if ok_b {
            frozen_exact += 1;
        }
        for (nb, nv_p) in s_null {
            null_bias += nb / ((N_SEEDS * 512) as f64);
            null_vov += nv_p / ((N_SEEDS * 512) as f64);
        }
        if nf {
            null_false += 1;
        }
        if nv {
            null_ver_gt_30 += 1;
        }
        max_cons = max_cons.max(s_cons);
    }

    let vov_t = vov_trap_hi / (n_trap_hi.max(1) as f64);
    let vov_c = vov_clean_hi / (n_clean_hi.max(1) as f64);
    println!(
        "  6a [Null Silence ]: false_struct={null_false}/{N_SEEDS} | ver>30%={null_ver_gt_30}/{N_SEEDS} | |bias|={null_bias:.4} | vov={null_vov:.4}"
    );
    println!(
        "  6b [7x Price Jump]: SelfModel ret=({:.4},{:.4},{:.4}) ver=({:.2},{:.2},{:.2}) vs ActionISLA=({:.4},{:.4},{:.4}) | hi_vov(trap={vov_t:.3}, clean={vov_c:.3}) | frozen_exact={frozen_exact}/{N_SEEDS}",
        ret_sm[0],
        ret_sm[1],
        ret_sm[2],
        ver_sm[0],
        ver_sm[1],
        ver_sm[2],
        ret_act[0],
        ret_act[1],
        ret_act[2],
    );
    let ok_6a = null_false <= 1 && null_ver_gt_30 <= 1 && null_bias <= 0.04 && null_vov <= 0.02;
    let ok_6b = (ret_sm[1] - ret_act[1]) >= 0.080
        && ver_sm[1] <= 0.05
        && (vov_t - vov_c) >= 0.20
        && ver_sm[0] >= 0.90
        && ret_sm[0] >= 0.740
        && ver_sm[2] >= 0.90
        && ret_sm[2] >= 0.740
        && frozen_exact == N_SEEDS;
    let ok = ok_6a && ok_6b && max_cons < 1e-12;
    println!(
        "  max_cons={max_cons:.2e} => R130-6: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub fn run_stage13_0() -> bool {
    println!("=== ISLA v2 Stage 13.0 Confirmatory Suite (24 Unseen Seeds 31200..=31223) ===");
    let r1 = run_r130_1();
    let r2 = run_r130_2();
    let r3 = run_r130_3();
    let r4 = run_r130_4();
    let r5 = run_r130_5();
    let r6 = run_r130_6();
    let passed = [r1, r2, r3, r4, r5, r6].iter().filter(|&&b| b).count();
    let all = passed == 6;
    println!(
        "\n=== STAGE 13.0 SUMMARY: R130-1={} R130-2={} R130-3={} R130-4={} R130-5={} R130-6={} => {} ({passed}/6) ===",
        if r1 { "PASS" } else { "FAIL" },
        if r2 { "PASS" } else { "FAIL" },
        if r3 { "PASS" } else { "FAIL" },
        if r4 { "PASS" } else { "FAIL" },
        if r5 { "PASS" } else { "FAIL" },
        if r6 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" },
    );
    all
}
