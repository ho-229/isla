//! Stage 13.9 Confirmatory Suite Part B (`R139-4..R139-6`, strictly unseen seeds `32100..=32147`).

use isla_core::{
    DormantMode, ProbeOverrides, RolloutMode, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig,
    save_bytes,
};
use serde_json::Value;

use super::{
    N24, N48, S139_SEED_BASE, mean_ci95, par_map_seeds, percentile_f64, percentile_u64, rng_f64,
    rng_sign, rng_u64, sample_policy,
};

pub(super) fn run_r139_4() -> bool {
    println!(
        "\n--- R139-4: DEV135-6 Four-Arm Honest Accountability & Non-WN Silent Return Parity ({S139_SEED_BASE}..={}) ---",
        S139_SEED_BASE + (N48 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    // 4a. DEV135-6 four arms (B/A x Aniso/Meta, 48 unseen seeds)
    for &(label, double_eps, mode) in &[
        ("4a B(1*lam) Aniso", false, DormantMode::Anisotropic),
        ("4a B(1*lam) Meta ", false, DormantMode::MetaLearned),
        ("4a A(2*lam) Aniso", true, DormantMode::Anisotropic),
        ("4a A(2*lam) Meta ", true, DormantMode::MetaLearned),
    ] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(10, 4, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 2;
            cfg.enable_gating = false;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = mode;
            cfg.alpha_pool = vec![1.0];
            cfg.probes = ProbeOverrides {
                double_contract_eps: double_eps,
                ..ProbeOverrides::default()
            };
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1356;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x6789;
            let mk_obs = |r: &mut u64| -> [f64; 10] {
                let mut o = [0.0; 10];
                for v in &mut o {
                    *v = rng_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);
            for t in 0..8_192usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = if t < 4_096 {
                    [1.0, -1.0, 0.35, -0.35][act] * (obs[0] * obs[1])
                } else {
                    [-0.35, 0.35, 1.0, -1.0][act] * (obs[2] * obs[3])
                };
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }
            let pre_certs = ag.dormant_meta().certified_returns;
            let pre_ext = ag.stats().active_unit_count;
            let a_dorm = ag
                .units()
                .into_iter()
                .filter(|u| u.c == 0.0 && u.proven)
                .find_map(|u| {
                    let ok_p = (u.j.src == Src::Obs(0) && u.k.src == Src::Obs(1))
                        || (u.j.src == Src::Obs(1) && u.k.src == Src::Obs(0));
                    ok_p.then(|| (u.id, ag.unit_consolidated_weights(u.id).unwrap()))
                });
            let mut react = false;
            for _ in 0..4_096usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = rng_sign(&mut er);
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
                if let Some((aid, _)) = a_dorm.as_ref()
                    && ag.units().iter().any(|u| u.id == *aid && u.c > 0.0)
                {
                    react = true;
                }
            }
            let fc = ag.dormant_meta().certified_returns > pre_certs;
            let end_act = ag.stats().active_unit_count;
            let v_wn: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
            let mut w0 = 0.0;
            let mut p00 = 0.0;
            for a in 0..4 {
                w0 += v_wn["model"]["r_core"][a]["w"][0].as_f64().unwrap().abs() / 4.0;
                p00 += v_wn["model"]["r_core"][a]["p"][0].as_f64().unwrap() / 4.0;
            }
            let mut sd = false;
            let mut rw = false;
            let mut flip = false;
            if !react
                && let Some((aid, wm_pre)) = a_dorm.as_ref()
                && let Some(wm_post) = ag.unit_consolidated_weights(*aid)
            {
                sd = true;
                rw = wm_pre
                    .iter()
                    .zip(wm_post.iter())
                    .any(|(x, y)| (x - y).abs() > 1e-12);
                flip = wm_pre
                    .iter()
                    .zip(wm_post.iter())
                    .map(|(x, y)| x * y)
                    .sum::<f64>()
                    < 0.0;
            }
            let mut sum32 = 0.0;
            for _ in 0..32usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = [1.0, -1.0, 0.35, -0.35][act] * (obs[0] * obs[1]);
                sum32 += r;
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }
            (
                usize::from(fc),
                usize::from(react),
                usize::from(sd),
                usize::from(rw),
                usize::from(flip),
                sum32 / 32.0,
                usize::from(pre_ext > 0 && end_act == 0),
                end_act as f64,
                w0,
                p00,
                ag.conservation_error(),
            )
        });
        let fc: usize = rows.iter().map(|r| r.0).sum();
        let ra: usize = rows.iter().map(|r| r.1).sum();
        let sd: usize = rows.iter().map(|r| r.2).sum();
        let rw: usize = rows.iter().map(|r| r.3).sum();
        let fl: usize = rows.iter().map(|r| r.4).sum();
        let m32s: Vec<f64> = rows.iter().map(|r| r.5).collect();
        let m32 = m32s.iter().sum::<f64>() / (N48 as f64);
        let med = percentile_f64(&m32s, 0.5);
        let p10 = percentile_f64(&m32s, 0.1);
        let clr: usize = rows.iter().map(|r| r.6).sum();
        let ea = rows.iter().map(|r| r.7).sum::<f64>() / (N48 as f64);
        let w0 = rows.iter().map(|r| r.8).sum::<f64>() / (N48 as f64);
        let p00 = rows.iter().map(|r| r.9).sum::<f64>() / (N48 as f64);
        max_cons = max_cons.max(rows.iter().map(|r| r.10).fold(0.0f64, f64::max));
        println!(
            "  {label} | m32={m32:+.4} (med={med:+.4} p10={p10:+.4}) | fc={fc} react={ra} rw={rw}/{sd} flip={fl}/{sd} | clr={clr}/{N48} endAct={ea:.2} |w0|={w0:.4} P00={p00:.4}"
        );
        ok &= fc == 0 && ra == 0 && rw == 0 && fl == 0 && clr >= 44 && m32 >= 0.20;
    }

    // 4b. Non-WN 32-step silent return A->B->A (B baseline, adapt=false & adapt=true)
    let v_int = [1.0, -1.0, 0.25, -0.25];
    let v_rev = [-1.0, 1.0, -0.25, 0.25];
    let v_prm = [0.25, -0.25, 1.0, -1.0];
    for &adapt in &[false, true] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(10, 4, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 2;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = adapt;
            cfg.enable_directional_forgetting = adapt;
            cfg.dormant_mode = DormantMode::MetaLearned;
            cfg.enable_org_shadow = true;
            cfg.alpha_pool = vec![1.0];
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 1013 + 7;
            let mut pr = seed * 2027 + 13;
            let mut obs = [0.0; 10];
            for v in &mut obs {
                *v = rng_sign(&mut er);
            }
            ag.step_observe(&obs, None);
            for t in 0..8_192usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = if t < 4_096 {
                    v_int[act] * (obs[0] * obs[1])
                } else {
                    [-0.25, 0.25, 1.0, -1.0][act] * (obs[2] * obs[3])
                };
                for v in &mut obs {
                    *v = rng_sign(&mut er);
                }
                ag.step_transition_with_policy(act, Some(&ps), r, &obs, false, true);
            }
            let eval_ret = |va: [f64; 4], salt: u64| -> (f64, f64) {
                let mut x = ag.clone();
                let mut r_e = er ^ salt;
                let mut r_p = pr ^ salt;
                let mut o = obs;
                let mut s32 = 0.0;
                for _ in 0..32usize {
                    let (ps, _) = x.query_action_policy(0.25);
                    let a = sample_policy(&ps, &mut r_p);
                    let r = va[a] * (o[0] * o[1]);
                    s32 += r;
                    for v in &mut o {
                        *v = rng_sign(&mut r_e);
                    }
                    x.step_transition_with_policy(a, Some(&ps), r, &o, false, true);
                }
                (s32 / 32.0, x.conservation_error())
            };
            let (ri, c1) = eval_ret(v_int, 0x1111);
            let (rr, c2) = eval_ret(v_rev, 0x2222);
            let (rp, c3) = eval_ret(v_prm, 0x3333);
            (ri, rr, rp, c1.max(c2).max(c3))
        });
        let mi = rows.iter().map(|r| r.0).sum::<f64>() / (N48 as f64);
        let mr = rows.iter().map(|r| r.1).sum::<f64>() / (N48 as f64);
        let mp = rows.iter().map(|r| r.2).sum::<f64>() / (N48 as f64);
        max_cons = max_cons.max(rows.iter().map(|r| r.3).fold(0.0f64, f64::max));
        println!(
            "  4b SilentRet(adapt={adapt:<5}) | Int={mi:+.4} Rev={mr:+.4} Prm={mp:+.4} | max_cons={max_cons:.2e}"
        );
        ok &= mi >= 0.35 && mr >= 0.35 && mp >= 0.20;
    }
    ok &= max_cons < 1e-12;
    println!("  R139-4 => {}", if ok { "PASS" } else { "FAIL" });
    ok
}

pub(super) fn run_r139_5() -> bool {
    println!(
        "\n--- R139-5: Paired B (1*lam) vs A (2*lam) Weak-Signal Retention, 4-Regime WN Clearance, & 4-Act Unbalanced ({S139_SEED_BASE}..={}) ---",
        S139_SEED_BASE + (N48 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    // 5a. 0.9% R^2 weak signal (48 seeds, B vs A)
    let mut al_b = 0usize;
    let mut al_a = 0usize;
    let mut d1k_b = 0u64;
    for &(label, double_eps, is_b) in &[
        ("5a Weak 0.9% B(1*lam)", false, true),
        ("5a Weak 0.9% A(2*lam)", true, false),
    ] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_org_shadow = true;
            cfg.probes = ProbeOverrides {
                double_contract_eps: double_eps,
                ..ProbeOverrides::default()
            };
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9907 + 13;
            let mut x0 = rng_sign(&mut rng);
            ag.step_observe(&[x0], None);
            let mut fj: Option<usize> = None;
            let mut da = 0u64;
            let mut d1k = 0u64;
            for t in 0..8_192usize {
                let a = t & 1;
                let r = 0.10 * x0 + 1.05 * rng_sign(&mut rng);
                x0 = rng_sign(&mut rng);
                ag.step_transition_with_policy(a, None, r, &[x0], false, true);
                if fj.is_none() && ag.units().iter().any(|u| u.id == u0 && u.ext_grounded) {
                    fj = Some(t);
                    da = ag.stats().org_drop_commits;
                }
                if let Some(tj) = fj
                    && t == tj + 1_024
                {
                    d1k = ag.stats().org_drop_commits - da;
                }
            }
            (
                usize::from(fj.is_some()),
                usize::from(ag.units().iter().any(|u| u.id == u0 && u.ext_grounded)),
                d1k,
                ag.conservation_error(),
            )
        });
        let ev: usize = rows.iter().map(|r| r.0).sum();
        let al: usize = rows.iter().map(|r| r.1).sum();
        let d1: u64 = rows.iter().map(|r| r.2).sum();
        max_cons = max_cons.max(rows.iter().map(|r| r.3).fold(0.0f64, f64::max));
        println!("  {label} | ever_joined={ev:>2}/{N48} | alive_end={al:>2}/{N48} | drops@1k={d1}");
        if is_b {
            al_b = al;
            d1k_b = d1;
        } else {
            al_a = al;
        }
    }
    ok &= d1k_b <= 1 && al_b >= al_a;

    // 5b. 48-seed 4-regime white-noise first-clearance distribution (24,576 step budget)
    const MAX_WN: usize = 24_576;
    for &(label, adapt_rls, dir_f) in &[
        ("5b Fixed RLS         ", false, false),
        ("5b Fixed RLS + DirFrg", false, true),
        ("5b AdaptRLS          ", true, false),
        ("5b AdaptRLS + DirFrg ", true, true),
    ] {
        let mut res_a = Vec::new();
        let mut res_b = Vec::new();
        for &(double_eps, is_a) in &[(true, true), (false, false)] {
            let rows = par_map_seeds(N48, |s| {
                let seed = S139_SEED_BASE + (s as u64);
                let mut cfg = UnifiedDynConfig::new(2, 2, seed);
                cfg.substeps = 1;
                cfg.max_units = 4;
                cfg.max_active_units = 2;
                cfg.enable_evolution = false;
                cfg.enable_gating = false;
                cfg.enable_action_value = false;
                cfg.enable_adaptive_rls = adapt_rls;
                cfg.enable_directional_forgetting = dir_f;
                cfg.enable_org_shadow = true;
                cfg.probes = ProbeOverrides {
                    double_contract_eps: double_eps,
                    ..ProbeOverrides::default()
                };
                let mut ag = UnifiedDynAgent::new(cfg);
                let _u0 = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let mut rng = seed * 9949 + 7;
                let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
                ag.step_observe(&o, None);
                for t in 0..1_024usize {
                    let a = t & 1;
                    let u = if a == 1 { 1.0 } else { -1.0 };
                    let r = 0.5 + 0.5 * u * (o[0] * o[1]);
                    o = [rng_sign(&mut rng), rng_sign(&mut rng)];
                    ag.step_transition_with_policy(a, None, r, &o, false, true);
                }
                let mut fc: Option<u64> = None;
                for t in 0..MAX_WN {
                    let a = (rng_u64(&mut rng) & 1) as usize;
                    let r = f64::from((rng_u64(&mut rng) & 1) as u32);
                    o = [rng_sign(&mut rng), rng_sign(&mut rng)];
                    ag.step_transition_with_policy(a, None, r, &o, false, true);
                    if ag.stats().active_unit_count == 0 {
                        fc = Some((t + 1) as u64);
                        break;
                    }
                }
                (fc, ag.conservation_error())
            });
            max_cons = max_cons.max(rows.iter().map(|r| r.1).fold(0.0f64, f64::max));
            let clr: Vec<u64> = rows.iter().filter_map(|r| r.0).collect();
            ok &= clr.len() >= 46;
            if is_a {
                res_a = clr;
            } else {
                res_b = clr;
            }
        }
        let fmt = |v: &[u64]| -> String {
            format!(
                "{:>2}/{N48} med={:>5} p90={:>5} max={:>5}",
                v.len(),
                percentile_u64(v, 0.5),
                percentile_u64(v, 0.9),
                v.iter().copied().max().unwrap_or(0)
            )
        };
        println!("  {label} | A: {} | B: {}", fmt(&res_a), fmt(&res_b));
    }

    // 5c. 4-Action Unbalanced [85%, 5%, 5%, 5%] Protect True vs Prune Dead 8k (B vs A)
    for &(label, double_eps, adapt, dead, min_dr, max_dr) in &[
        (
            "5c 4Act True  B(fix)  ",
            false,
            false,
            false,
            0usize,
            0usize,
        ),
        ("5c 4Act True  B(adapt)", false, true, false, 0, 0),
        ("5c 4Act True  A(fix)  ", true, false, false, 0, 0),
        ("5c 4Act True  A(adapt)", true, true, false, 0, 0),
        ("5c 4Act Dead8k B(fix) ", false, false, true, 34, N48),
        ("5c 4Act Dead8k B(adpt)", false, true, true, 44, N48),
        ("5c 4Act Dead8k A(fix) ", true, false, true, 44, N48),
        ("5c 4Act Dead8k A(adpt)", true, true, true, 44, N48),
    ] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 4, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_adaptive_rls = adapt;
            cfg.enable_directional_forgetting = adapt;
            cfg.enable_org_shadow = true;
            cfg.probes = ProbeOverrides {
                double_contract_eps: double_eps,
                ..ProbeOverrides::default()
            };
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 7717 + 11;
            let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
            ag.step_observe(&o, None);
            for t in 0..1_024usize {
                let a = t % 4;
                let r = if a == 3 { 0.5 + 0.45 * o[0] } else { 0.5 };
                o = [rng_sign(&mut rng), rng_sign(&mut rng)];
                ag.step_transition_with_policy(a, None, r, &o, false, true);
            }
            let steps_p2 = if dead { 8_192 } else { 4_096 };
            for _ in 0..steps_p2 {
                let rv = rng_f64(&mut rng);
                let a = if rv < 0.85 {
                    0
                } else if rv < 0.90 {
                    1
                } else if rv < 0.95 {
                    2
                } else {
                    3
                };
                let r = if dead {
                    f64::from((rng_u64(&mut rng) & 1) as u32)
                } else if a == 3 {
                    0.5 + 0.45 * o[0]
                } else {
                    0.5
                };
                o = [rng_sign(&mut rng), rng_sign(&mut rng)];
                ag.step_transition_with_policy(a, None, r, &o, false, true);
            }
            (
                usize::from(!ag.units().iter().any(|u| u.id == u0 && u.ext_grounded)),
                ag.conservation_error(),
            )
        });
        let dr: usize = rows.iter().map(|r| r.0).sum();
        max_cons = max_cons.max(rows.iter().map(|r| r.1).fold(0.0f64, f64::max));
        println!("  {label} | dropped={dr:>2}/{N48}");
        ok &= dr >= min_dr && dr <= max_dr;
    }
    ok &= max_cons < 1e-12;
    println!(
        "  R139-5 => {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub(super) fn run_r139_6() -> bool {
    println!(
        "\n--- R139-6: Paired B (1*lam) vs A (2*lam) Whole-Organism L4 Zero-Bypass Audit (F5 Aligned, {S139_SEED_BASE}..={}, 480 Unseen Lives) ---",
        S139_SEED_BASE + (N24 as u64) - 1
    );
    let act_mpc3 = |ag: &UnifiedDynAgent, prng: &mut u64| -> (usize, [f64; 2]) {
        let mut best = [f64::NEG_INFINITY; 2];
        for a0 in 0..2 {
            for a1 in 0..2 {
                for a2 in 0..2 {
                    let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
                    let mut val = 0.0;
                    for &ak in &[a0, a1, a2] {
                        val += rv.step(ak).pred_reward;
                    }
                    if val.is_finite() && val > best[a0] {
                        best[a0] = val;
                    }
                }
            }
        }
        if (best[0] - best[1]).abs() <= 1e-12 || !best[0].is_finite() || !best[1].is_finite() {
            ((rng_u64(prng) & 1) as usize, [0.5, 0.5])
        } else if best[1] > best[0] {
            let p = [0.075, 0.925];
            (usize::from(rng_f64(prng) >= p[0]), p)
        } else {
            let p = [0.925, 0.075];
            (usize::from(rng_f64(prng) >= p[0]), p)
        }
    };

    let mut ok = true;
    let mut max_cons = 0.0f64;
    for &(dis_cal, wg_label, nf3_floor) in &[(true, "WG=0", 0.800f64), (false, "WG=1", 0.785f64)] {
        let mut arm_nf3: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        for (ai, &(double_eps, eps_label)) in
            [(false, "B(1*lam)"), (true, "A(2*lam)")].iter().enumerate()
        {
            let rows = par_map_seeds(N24, |s| {
                let seed = S139_SEED_BASE + (s as u64);
                let mut cfg = UnifiedDynConfig::new(6, 2, seed);
                cfg.substeps = 2;
                cfg.max_units = 32;
                cfg.max_active_units = 6;
                cfg.predict_obs = true;
                cfg.enable_adaptive_rls = true;
                cfg.enable_adaptive_alpha = true;
                cfg.enable_directional_forgetting = true;
                cfg.enable_latent_discovery = true;
                cfg.dormant_mode = DormantMode::MetaLearned;
                cfg.disable_incumbent_calibration = dis_cal;
                cfg.enable_org_shadow = true;
                cfg.observe_outcome = true;
                cfg.probes = ProbeOverrides {
                    double_contract_eps: double_eps,
                    ..ProbeOverrides::default()
                };
                let mut ag = UnifiedDynAgent::new(cfg);
                let (mut p, mut v) = (0.0f64, 0.0f64);
                let mut br = seed * 99991 + 131;
                let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(4053);
                let mut pr = seed * 31337 + 407;
                let mut obs = [
                    0.0,
                    0.0,
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                ag.step_observe(&obs, None);
                let mut prev_ext: Vec<u64> = Vec::new();
                let mut bypass_tr = 0u64;
                for t in 0..16_384usize {
                    let st_pre = ag.stats();
                    let (act, probs) = act_mpc3(&ag, &mut pr);
                    let u = if act == 1 { 1.0 } else { -1.0 };
                    let goal = if (12288..14336).contains(&t) {
                        -0.40
                    } else {
                        0.40
                    };
                    let kick = if rng_f64(&mut br) < 1.0 / 32.0 {
                        0.25 * rng_sign(&mut br)
                    } else {
                        0.0
                    };
                    v = (0.85 * v + 0.12 * u + kick).clamp(-1.0, 1.0);
                    p = (0.88 * p + 0.12 * v + 0.04 * (2.0 * rng_f64(&mut br) - 1.0))
                        .clamp(-1.0, 1.0);
                    let rt = (1.0 - 2.0 * (p - goal).powi(2)).clamp(0.0, 1.0);
                    let r = match t {
                        0..3072 | 12288..14336 => rt,
                        3072..7168 | 14336.. => 0.5 + 0.5 * u * (obs[2] * obs[3]),
                        _ => 0.5 + 0.5 * u * (obs[2] * obs[3] * obs[4]),
                    };
                    obs = [
                        p,
                        v,
                        rng_sign(&mut er),
                        rng_sign(&mut er),
                        rng_sign(&mut er),
                        rng_sign(&mut er),
                    ];
                    ag.step_transition_with_policy(act, Some(&probs), r, &obs, false, true);
                    let cur_ext: Vec<u64> = ag
                        .units()
                        .into_iter()
                        .filter(|u| u.ext_grounded)
                        .map(|u| u.id)
                        .collect();
                    let st_post = ag.stats();
                    if prev_ext.iter().any(|id| !cur_ext.contains(id))
                        && st_post.org_drop_commits == st_pre.org_drop_commits
                        && st_post.swaps_total == st_pre.swaps_total
                    {
                        bypass_tr += 1;
                    }
                    prev_ext = cur_ext;
                }
                let run_f = |fid: usize| -> (f64, f64, f64, f64, u64, u64, u64, u64, f64) {
                    let mut x = ag.clone();
                    let (mut bp, mut bv) = (0.0f64, 0.0f64);
                    let mut br2 = seed * 73856093 + (fid as u64) * 19349663 + 101;
                    let mut fe = seed * 83492791 + (fid as u64) * 2971215073 + 313;
                    let mut fp = seed * 49979687 + (fid as u64) * 15485863 + 577;
                    let mut o = [
                        0.0,
                        0.0,
                        rng_sign(&mut fe),
                        rng_sign(&mut fe),
                        rng_sign(&mut fe),
                        rng_sign(&mut fe),
                    ];
                    if fid == 3 {
                        x.step_observe(&o, None);
                    }
                    let (mut sr, mut sr_late, mut act_s) = (0.0, 0.0, 0usize);
                    let mut f_prev: Vec<u64> = x
                        .units()
                        .into_iter()
                        .filter(|u| u.ext_grounded)
                        .map(|u| u.id)
                        .collect();
                    let mut f_byp = 0u64;
                    for t in 0..4_096usize {
                        let st_pre = x.stats();
                        let (act, probs) = act_mpc3(&x, &mut fp);
                        if x.stats().active_unit_count > 0 {
                            act_s += 1;
                        }
                        let u = if act == 1 { 1.0 } else { -1.0 };
                        let (no, r) = match fid {
                            0 => {
                                let g = if t < 2048 { 0.45 } else { -0.45 };
                                let kick = if rng_f64(&mut br2) < 1.0 / 32.0 {
                                    0.25 * rng_sign(&mut br2)
                                } else {
                                    0.0
                                };
                                bv = (0.90 * bv - 0.12 * u + kick).clamp(-1.0, 1.0);
                                bp = (0.88 * bp
                                    + 0.12 * bv
                                    + 0.04 * (2.0 * rng_f64(&mut br2) - 1.0))
                                    .clamp(-1.0, 1.0);
                                let r = (1.0 - 2.0 * (bp - g).powi(2)).clamp(0.0, 1.0);
                                (
                                    [
                                        (bp - 0.22).clamp(-1.0, 1.0),
                                        bv,
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                    ],
                                    r,
                                )
                            }
                            1 => {
                                let (nu, kp, ka) = if (2048..2432).contains(&t) {
                                    (0.14, 0.30, 0.45)
                                } else {
                                    (0.02, 0.0, 0.0)
                                };
                                let kick = if kp > 0.0 && rng_f64(&mut br2) < kp {
                                    ka * rng_sign(&mut br2)
                                } else {
                                    0.0
                                };
                                bv = (0.85 * bv - 0.12 * u + kick).clamp(-1.0, 1.0);
                                bp = (0.88 * bp + 0.12 * bv + nu * (2.0 * rng_f64(&mut br2) - 1.0))
                                    .clamp(-1.0, 1.0);
                                let r = (1.0 - 2.0 * (bp + 0.40).powi(2)).clamp(0.0, 1.0);
                                (
                                    [
                                        bp,
                                        bv,
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                    ],
                                    r,
                                )
                            }
                            2 => {
                                let no = [
                                    2.0 * rng_f64(&mut fe) - 1.0,
                                    2.0 * rng_f64(&mut fe) - 1.0,
                                    rng_sign(&mut fe),
                                    rng_sign(&mut fe),
                                    rng_sign(&mut fe),
                                    rng_sign(&mut fe),
                                ];
                                let r = f64::from((rng_u64(&mut fe) & 1) as u32);
                                (no, r)
                            }
                            3 => {
                                let kick = if rng_f64(&mut br2) < 1.0 / 32.0 {
                                    0.25 * rng_sign(&mut br2)
                                } else {
                                    0.0
                                };
                                bv = (0.85 * bv + 0.12 * u + kick).clamp(-1.0, 1.0);
                                bp = (0.88 * bp
                                    + 0.12 * bv
                                    + 0.04 * (2.0 * rng_f64(&mut br2) - 1.0))
                                    .clamp(-1.0, 1.0);
                                let r = 0.5 + 0.5 * u * (o[2] * o[3] * o[4] * o[5]);
                                (
                                    [
                                        bp,
                                        bv,
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                    ],
                                    r,
                                )
                            }
                            _ => {
                                let kick = if rng_f64(&mut br2) < 1.0 / 32.0 {
                                    0.25 * rng_sign(&mut br2)
                                } else {
                                    0.0
                                };
                                bv = (0.85 * bv + 0.12 * u + kick).clamp(-1.0, 1.0);
                                bp = (0.88 * bp
                                    + 0.12 * bv
                                    + 0.04 * (2.0 * rng_f64(&mut br2) - 1.0))
                                    .clamp(-1.0, 1.0);
                                let r = (1.0 - 2.0 * (bp - 0.40).powi(2)).clamp(0.0, 1.0);
                                (
                                    [
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                        rng_sign(&mut fe),
                                        bp,
                                        bv,
                                        rng_sign(&mut fe),
                                    ],
                                    r,
                                )
                            }
                        };
                        o = no;
                        x.step_transition_with_policy(act, Some(&probs), r, &o, false, true);
                        let f_cur: Vec<u64> = x
                            .units()
                            .into_iter()
                            .filter(|u| u.ext_grounded)
                            .map(|u| u.id)
                            .collect();
                        let st_post = x.stats();
                        if f_prev.iter().any(|id| !f_cur.contains(id))
                            && st_post.org_drop_commits == st_pre.org_drop_commits
                            && st_post.swaps_total == st_pre.swaps_total
                        {
                            f_byp += 1;
                        }
                        f_prev = f_cur;
                        sr += r;
                        if t >= 3_072 {
                            sr_late += r;
                        }
                    }
                    let st_end = x.stats();
                    (
                        sr / 4096.0,
                        sr_late / 1024.0,
                        (act_s as f64) / 4096.0,
                        st_end.active_unit_count as f64,
                        f_byp,
                        st_end.capacity_displacements_total,
                        st_end.epistemic_contractions_total,
                        st_end.risk_overcome_contractions_total,
                        x.conservation_error(),
                    )
                };
                let st_tr = ag.stats();
                (
                    [run_f(0), run_f(1), run_f(2), run_f(3), run_f(4)],
                    bypass_tr,
                    st_tr.capacity_displacements_total,
                    st_tr.epistemic_contractions_total,
                    st_tr.risk_overcome_contractions_total,
                    ag.conservation_error(),
                )
            });
            let n = N24 as f64;
            let nf3_vec: Vec<f64> = rows
                .iter()
                .map(|r| 0.25 * (r.0[0].0 + r.0[1].0 + r.0[3].0 + r.0[4].0))
                .collect();
            let nf3 = nf3_vec.iter().sum::<f64>() / n;
            arm_nf3[ai] = nf3_vec;
            let f1 = rows.iter().map(|r| r.0[0].0).sum::<f64>() / n;
            let f2 = rows.iter().map(|r| r.0[1].0).sum::<f64>() / n;
            let f3a = rows.iter().map(|r| r.0[2].2).sum::<f64>() / n;
            let f3e = rows.iter().map(|r| r.0[2].3).sum::<f64>() / n;
            let f5 = rows.iter().map(|r| r.0[3].0).sum::<f64>() / n;
            let f5_ok = rows.iter().filter(|r| r.0[3].1 > 0.70).count();
            let f6 = rows.iter().map(|r| r.0[4].0).sum::<f64>() / n;
            let b_tr: u64 = rows.iter().map(|r| r.1).sum();
            let b_fut: u64 = rows
                .iter()
                .map(|r| r.0.iter().map(|x| x.4).sum::<u64>())
                .sum();
            let cd_tr: u64 = rows.iter().map(|r| r.2).sum();
            let ep_tr: u64 = rows.iter().map(|r| r.3).sum();
            let ro_tr: u64 = rows.iter().map(|r| r.4).sum();
            let cd_f: u64 = rows
                .iter()
                .map(|r| r.0.iter().map(|x| x.5 - r.2).sum::<u64>())
                .sum();
            let ep_f: u64 = rows
                .iter()
                .map(|r| r.0.iter().map(|x| x.6 - r.3).sum::<u64>())
                .sum();
            let ro_f: u64 = rows
                .iter()
                .map(|r| r.0.iter().map(|x| x.7 - r.4).sum::<u64>())
                .sum();
            for r in &rows {
                max_cons = max_cons.max(r.5);
                for fx in &r.0 {
                    max_cons = max_cons.max(fx.8);
                }
            }
            println!(
                "  {eps_label} {wg_label} | nonF3={nf3:.4} (F1={f1:.3} F2={f2:.3} F5={f5:.3}[{f5_ok}/24] F6={f6:.3}) | F3Act={:>5.1}% EndAct={f3e:.2} | CapD={cd_tr}/{cd_f} Epi={ep_tr}/{ep_f} RiskOv={ro_tr}/{ro_f} | Bypass={b_tr}/{b_fut}",
                100.0 * f3a
            );
            ok &= b_tr == 0 && b_fut == 0 && nf3 >= nf3_floor;
        }
        let diffs: Vec<f64> = arm_nf3[0]
            .iter()
            .zip(arm_nf3[1].iter())
            .map(|(b, a)| b - a)
            .collect();
        let (dm, ci) = mean_ci95(&diffs);
        let wins = diffs.iter().filter(|&&d| d > 0.0).count();
        println!(
            "  => Paired {wg_label} (B - A) = {dm:+.4} ± {ci:.4} (95% CI, B wins {wins}/{N24})"
        );
    }
    ok &= max_cons < 1e-12;
    println!(
        "  R139-6 => {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}
