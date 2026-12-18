//! Stage 12.4 development-only probes & counterexample tests on strictly disjoint dev seeds (`8500..=8599`).
//! Confirmatory unseen seeds (`30700..=30723`) are never touched here.

use isla_core::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};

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

/// Eps-greedy action selection returning `(chosen_action, true_execution_probability)`.
fn select_eps_prob(ag: &UnifiedDynAgent, eps: f64, act_dim: usize, pr: &mut u64) -> (usize, f64) {
    let greedy = ag.query_action();
    let base_p = eps / (act_dim as f64);
    let a = if rng_f64(pr) < eps {
        (rng_u64(pr) as usize) % act_dim
    } else {
        greedy.unwrap_or_else(|| (rng_u64(pr) as usize) % act_dim)
    };
    let prob = match greedy {
        Some(g) => {
            if a == g {
                (1.0 - eps) + base_p
            } else {
                base_p
            }
        }
        None => 1.0 / (act_dim as f64),
    };
    (a, prob)
}

#[test]
fn dev124_0_counterexamples_harvest_famine_and_60_40_swap() {
    // Counterexample A: Harvest/Famine state-dependent propensity confounding (zero true action effect).
    // Harvest (50%, r=1.0): P(a=0)=0.9, P(a=1)=0.1. Famine (50%, r=0.0): P(a=0)=0.1, P(a=1)=0.9.
    let mut hf_max_abs_act = 0.0f64;
    let mut hf_swaps = 0u64;
    for s in 0..8u64 {
        let seed = 8500 + s;
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.max_active_units = 1;
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        // Pre-seed incumbent `u_bg` (active) and candidate `u_cand` (inactive) seeing harvest indicator.
        let _u_inc = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let u_cand = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut env = seed * 1009 + 1;
        let mut pol = seed * 1009 + 2;
        let mut harvest = (rng_u64(&mut env) & 1) == 0;
        let mut z = rng_sign(&mut env);
        ag.step_observe(&[if harvest { 1.0 } else { -1.0 }, z], None);
        for _ in 0..10_000 {
            let p0 = if harvest { 0.9 } else { 0.1 };
            let (a, mu) = if rng_f64(&mut pol) < p0 {
                (0usize, p0)
            } else {
                (1usize, 1.0 - p0)
            };
            let r = if harvest { 1.0 } else { 0.0 };
            harvest = (rng_u64(&mut env) & 1) == 0;
            z = rng_sign(&mut env);
            ag.step_transition_with_prob(
                a,
                Some(mu),
                r,
                &[if harvest { 1.0 } else { -1.0 }, z],
                false,
                true,
            );
            assert!(ag.active_set_consistent());
        }
        let u_info = ag.units().into_iter().find(|u| u.id == u_cand).unwrap();
        hf_max_abs_act = hf_max_abs_act.max(u_info.act_gain_mean.abs());
        hf_swaps += ag.stats().swaps_total;
        assert!(ag.conservation_error() < 1e-11);
    }
    eprintln!("  dev124_0 Harvest/Famine IPW: max|act_gain|={hf_max_abs_act:.4} swaps={hf_swaps}");
    assert_eq!(hf_swaps, 0, "Harvest/Famine triggered false swaps!");

    // Counterexample B: Codex's 60%/40% replacement trap (deploy == validate).
    // Context A (60%): j=+2*s, i=-1*s -> j alone right, i alone wrong.
    // Context B (40%): j=-1*s, i=+2*s -> j alone wrong, i alone right; j+i = +1*s (100%!).
    // Under max_active_units = 1, M={j} (60%) must NOT be replaced by M-j+i={i} (40%)!
    let mut trap_swaps = 0u64;
    let mut trap_acc_sum = 0.0;
    for s in 0..8u64 {
        let seed = 8510 + s;
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.max_active_units = 1;
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        // Use non-fixed units so `j` CAN be replaced if `i` falsely passes swap validation!
        let uj = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let ui = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut env = seed * 2011 + 1;
        let mut pol = seed * 2011 + 2;
        let gen_ctx = |r: &mut u64| -> ([f64; 2], f64) {
            let sign = rng_sign(r);
            let ctx_a = rng_f64(r) < 0.60;
            // Scale by 0.5 so inputs stay inside [-1, 1] with exact 2:-1 ratio!
            let (vj, vi) = if ctx_a {
                (1.0 * sign, -0.5 * sign)
            } else {
                (-0.5 * sign, 1.0 * sign)
            };
            ([vj, vi], sign)
        };
        let (o0, mut cur_s) = gen_ctx(&mut env);
        ag.step_observe(&o0, None);
        for _ in 0..12_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let r = if (a == 1) == (cur_s > 0.0) { 1.0 } else { 0.0 };
            let (no, ns) = gen_ctx(&mut env);
            ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
            cur_s = ns;
            assert!(ag.active_set_consistent());
        }
        let j_active = ag.units().into_iter().any(|u| u.id == uj && u.c > 0.0);
        let i_active = ag.units().into_iter().any(|u| u.id == ui && u.c > 0.0);
        if i_active && !j_active {
            trap_swaps += 1;
        }
        let mut er = seed * 2011 + 3;
        let mut fz = ag.clone();
        fz.reset_episode();
        let mut ok = 0usize;
        for _ in 0..2000 {
            let (o, sg) = gen_ctx(&mut er);
            fz.step_observe(&o, None);
            if (fz.query_action().unwrap_or(0) == 1) == (sg > 0.0) {
                ok += 1;
            }
        }
        trap_acc_sum += (ok as f64) / 2000.0;
    }
    eprintln!(
        "  dev124_0 60/40 replacement trap: bad_swaps={trap_swaps}/8 mean_acc={:.4}",
        trap_acc_sum / 8.0
    );
    assert_eq!(trap_swaps, 0, "60/40 trap allowed bad swap!");
    assert!(trap_acc_sum / 8.0 >= 0.58);
}

#[test]
fn dev124_1_exp1_conflict_background_vs_action() {
    // Codex's Experiment 1: r = 0.5 + b*B + d*a*D, b=0.30, d=0.15, max_active_units = 1.
    // B = x0 * x1 (background), D = x2 * x3 (action-relevant).
    let run_arm = |seed: u64, enable_act_val: bool, cap: usize| -> (f64, bool, u64) {
        let mut env = seed * 3109 + 1;
        let mut pol = seed * 3109 + 2;
        let mut cfg = UnifiedDynConfig::new(4, 2, seed);
        cfg.max_active_units = cap;
        cfg.enable_action_value = enable_act_val;
        let mut ag = UnifiedDynAgent::new(cfg);

        let mut x = [
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
        ];
        ag.step_observe(&x, None);
        for _ in 0..24_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let b_val = x[0] * x[1];
            let d_val = x[2] * x[3];
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.30 * b_val + 0.15 * a_sign * d_val;
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
            assert!(ag.active_set_consistent());
            assert_eq!(ag.dangling_ref_count(), 0);
        }
        assert!(ag.conservation_error() < 1e-10);

        let mut er = seed * 3109 + 3;
        let mut fz = ag.clone();
        fz.reset_episode();
        let mut ex = [
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
        ];
        fz.step_observe(&ex, None);
        let mut ok = 0usize;
        let mut corr_b_max = 0.0f64;
        // Track correlation of every living inactive unit with B over 1000 eval steps.
        let unit_ids: Vec<u64> = fz
            .units()
            .into_iter()
            .filter(|u| u.c == 0.0)
            .map(|u| u.id)
            .collect();
        let mut sum_ub = vec![0.0; unit_ids.len()];
        let mut sum_uu = vec![0.0; unit_ids.len()];
        for t in 0..4000 {
            let a = fz.query_action().unwrap_or(0);
            let d_val = ex[2] * ex[3];
            if (a == 1) == (d_val > 0.0) {
                ok += 1;
            }
            if t < 1000 {
                let b_val = ex[0] * ex[1];
                for (ui, &uid) in unit_ids.iter().enumerate() {
                    let v = fz.unit_state(uid).unwrap_or(0.0);
                    sum_ub[ui] += v * b_val;
                    sum_uu[ui] += v * v;
                }
            }
            ex = [
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            fz.step_transition(a, 0.0, &ex, false, false);
        }
        for ui in 0..unit_ids.len() {
            let denom = (sum_uu[ui] * 1000.0).sqrt();
            if denom > 1e-6 {
                corr_b_max = corr_b_max.max((sum_ub[ui] / denom).abs());
            }
        }
        (
            (ok as f64) / 4000.0,
            corr_b_max >= 0.90,
            ag.stats().swaps_total,
        )
    };

    let mut on_acc = 0.0;
    let mut off_acc = 0.0;
    let mut on_solved = 0usize;
    let mut b_kept = 0usize;
    let mut swaps_sum = 0u64;
    for s in 0..8u64 {
        let seed = 8520 + s;
        let (a_on, bk, sw) = run_arm(seed, true, 1);
        let (a_off, _, _) = run_arm(seed, false, 1);
        on_acc += a_on;
        off_acc += a_off;
        if a_on >= 0.95 {
            on_solved += 1;
        }
        if bk {
            b_kept += 1;
        }
        swaps_sum += sw;
    }
    eprintln!(
        "  dev124_1 Exp1 (cap=1, b=0.30, d=0.15): act_val_ON={:.4} (solved={on_solved}/8, B_kept_at_c0={b_kept}/8, swaps={swaps_sum}) vs act_val_OFF={:.4}",
        on_acc / 8.0,
        off_acc / 8.0
    );
    assert!(on_acc / 8.0 >= 0.90 && on_acc / 8.0 > off_acc / 8.0 + 0.30);
}

#[test]
fn dev124_2_exp2_value_reversal_and_exp3_delayed_value() {
    // Exp 2: Value Reversal under cap=1 WITHOUT Phase-1 slot-sharing confound:
    // Phase 1 (20k): b=0.15 B (pure background, NEVER takes slot 1) + d=0.30 a D (wins slot 1 first!).
    // Phase 2 (4k): swap roles -> 0.30 D + 0.15 a B!
    let run_rev = |seed: u64, pred_surv: bool| -> (f64, f64, bool, bool) {
        let mut env = seed * 4109 + 1;
        let mut pol = seed * 4109 + 2;
        let mut cfg = UnifiedDynConfig::new(4, 2, seed);
        cfg.max_active_units = 1;
        cfg.enable_predictive_survival = pred_surv;
        let mut ag = UnifiedDynAgent::new(cfg);

        let mut x = [
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
        ];
        ag.step_observe(&x, None);
        for _ in 0..20_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * (x[0] * x[1]) + 0.30 * a_sign * (x[2] * x[3]);
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
        }
        // Record Phase-1 living INACTIVE units (c == 0) correlated with B.
        let p1_b_ids: Vec<u64> = {
            let mut er = seed * 4109 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let uids: Vec<u64> = fz
                .units()
                .into_iter()
                .filter(|u| u.c == 0.0)
                .map(|u| u.id)
                .collect();
            let mut sb = vec![0.0; uids.len()];
            let mut su = vec![0.0; uids.len()];
            let mut ex = [
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            fz.step_observe(&ex, None);
            for _ in 0..800 {
                let bv = ex[0] * ex[1];
                for (i, &id) in uids.iter().enumerate() {
                    let v = fz.unit_state(id).unwrap_or(0.0);
                    sb[i] += v * bv;
                    su[i] += v * v;
                }
                ex = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                fz.step_transition(0, 0.0, &ex, false, false);
            }
            uids.into_iter()
                .enumerate()
                .filter(|&(i, _)| {
                    let d = (su[i] * 800.0).sqrt();
                    d > 1e-6 && (sb[i] / d).abs() >= 0.90
                })
                .map(|(_, id)| id)
                .collect()
        };
        let b_alive_p1 = !p1_b_ids.is_empty();
        let eval_target = |m: &UnifiedDynAgent, es: u64, target_b: bool| -> f64 {
            let mut er = es;
            let mut fz = m.clone();
            fz.reset_episode();
            let mut ex = [
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            fz.step_observe(&ex, None);
            let mut ok = 0usize;
            for _ in 0..2000 {
                let a = fz.query_action().unwrap_or(0);
                let tgt = if target_b {
                    ex[0] * ex[1]
                } else {
                    ex[2] * ex[3]
                };
                if (a == 1) == (tgt > 0.0) {
                    ok += 1;
                }
                ex = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                fz.step_transition(a, 0.0, &ex, false, false);
            }
            (ok as f64) / 2000.0
        };
        let a1 = eval_target(&ag, seed * 4109 + 4, false);

        // Phase 2: swap roles (4,000 steps — fast transfer if B stayed alive in pool!).
        for _ in 0..4_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.30 * (x[2] * x[3]) + 0.15 * a_sign * (x[0] * x[1]);
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
            assert!(ag.active_set_consistent());
        }
        let a2 = eval_target(&ag, seed * 4109 + 5, true);
        let same_b_active = ag
            .units()
            .into_iter()
            .any(|u| u.c > 0.0 && p1_b_ids.contains(&u.id));
        (a1, a2, b_alive_p1, same_b_active)
    };

    let mut r_on1 = 0.0;
    let mut r_on2 = 0.0;
    let mut r_on_p1b = 0usize;
    let mut r_on_same = 0usize;
    let mut r_off2 = 0.0;
    let mut r_off_p1b = 0usize;
    let mut r_off_same = 0usize;
    for s in 0..8u64 {
        let seed = 8530 + s;
        let (a1, a2, bp1, sb) = run_rev(seed, true);
        let (_, b2, bp2, sb2) = run_rev(seed, false);
        r_on1 += a1;
        r_on2 += a2;
        if bp1 {
            r_on_p1b += 1;
        }
        if sb && a2 >= 0.95 {
            r_on_same += 1;
        }
        r_off2 += b2;
        if bp2 {
            r_off_p1b += 1;
        }
        if sb2 && b2 >= 0.95 {
            r_off_same += 1;
        }
    }
    eprintln!(
        "  dev124_2 Exp2 Value Reversal (cap=1, P1:0.15B+0.30aD -> 4k P2): ON(p1={:.4}, B_p1={r_on_p1b}/8, p2={:.4}, same_B={r_on_same}/8) vs OFF(B_p1={r_off_p1b}/8, p2={:.4}, same_B={r_off_same}/8)",
        r_on1 / 8.0,
        r_on2 / 8.0,
        r_off2 / 8.0
    );

    // Exp 3: Delayed Value (Phase 1: 0.15 B + 0.30 a D -> Phase 2 (3k steps): 0.15 a (B * D)!)
    let run_delay = |seed: u64, pred_surv: bool| -> (f64, bool, usize) {
        let mut env = seed * 5109 + 1;
        let mut pol = seed * 5109 + 2;
        let mut cfg = UnifiedDynConfig::new(4, 2, seed);
        cfg.max_active_units = 1;
        cfg.enable_predictive_survival = pred_surv;
        let mut ag = UnifiedDynAgent::new(cfg);

        let mut x = [
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
        ];
        ag.step_observe(&x, None);
        for _ in 0..20_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * (x[0] * x[1]) + 0.30 * a_sign * (x[2] * x[3]);
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
        }
        // Identify Phase-1 living INACTIVE units (c == 0) correlated with B.
        let p1_b_ids: Vec<u64> = {
            let mut er = seed * 5109 + 4;
            let mut fz = ag.clone();
            fz.reset_episode();
            let uids: Vec<u64> = fz
                .units()
                .into_iter()
                .filter(|u| u.c == 0.0)
                .map(|u| u.id)
                .collect();
            let mut sb = vec![0.0; uids.len()];
            let mut su = vec![0.0; uids.len()];
            let mut ex = [
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            fz.step_observe(&ex, None);
            for _ in 0..800 {
                let bv = ex[0] * ex[1];
                for (i, &id) in uids.iter().enumerate() {
                    let v = fz.unit_state(id).unwrap_or(0.0);
                    sb[i] += v * bv;
                    su[i] += v * v;
                }
                ex = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                fz.step_transition(0, 0.0, &ex, false, false);
            }
            uids.into_iter()
                .enumerate()
                .filter(|&(i, _)| {
                    let d = (su[i] * 800.0).sqrt();
                    d > 1e-6 && (sb[i] / d).abs() >= 0.90
                })
                .map(|(_, id)| id)
                .collect()
        };
        for _ in 0..3_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * a_sign * (x[0] * x[1] * x[2] * x[3]);
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
            assert!(ag.active_set_consistent());
        }
        let mut er = seed * 5109 + 3;
        let mut fz = ag.clone();
        fz.reset_episode();
        let mut ex = [
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
        ];
        fz.step_observe(&ex, None);
        let mut ok = 0usize;
        for _ in 0..2000 {
            let a = fz.query_action().unwrap_or(0);
            if (a == 1) == (ex[0] * ex[1] * ex[2] * ex[3] > 0.0) {
                ok += 1;
            }
            ex = [
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            fz.step_transition(a, 0.0, &ex, false, false);
        }
        let units = ag.units();
        let reused_p1_b = units.iter().any(|u| {
            u.c > 0.0
                && [u.j.src, u.k.src, u.l.src].iter().any(|s| match s {
                    Src::Unit(pid) => p1_b_ids.contains(pid),
                    _ => false,
                })
        });
        let zcf = units
            .iter()
            .filter(|u| u.c == 0.0 && u.trophic_in_total > 1.0)
            .count();
        ((ok as f64) / 2000.0, reused_p1_b, zcf)
    };

    let mut d_on = 0.0;
    let mut d_off = 0.0;
    let mut d_on_sol = 0usize;
    let mut d_off_sol = 0usize;
    let mut d_on_reuse = 0usize;
    let mut d_off_reuse = 0usize;
    for s in 0..8u64 {
        let seed = 8540 + s;
        let (a_on, r_on, _) = run_delay(seed, true);
        let (a_off, r_off, _) = run_delay(seed, false);
        d_on += a_on;
        d_off += a_off;
        if a_on >= 0.90 {
            d_on_sol += 1;
            if r_on {
                d_on_reuse += 1;
            }
        }
        if a_off >= 0.90 {
            d_off_sol += 1;
            if r_off {
                d_off_reuse += 1;
            }
        }
    }
    eprintln!(
        "  dev124_2 Exp3 Delayed Value (3k B*D): pred_surv ON={:.4} (sol={d_on_sol}/8, reused_P1_B={d_on_reuse}/8) vs OFF={:.4} (sol={d_off_sol}/8, reused_P1_B={d_off_reuse}/8)",
        d_on / 8.0,
        d_off / 8.0
    );
}

#[test]
fn dev124_3_exp4_mastery_maintenance_refutation_and_paradise() {
    // 4a: Codex's exact Mastery Starvation test across eps = 15%, 5%, 0% (20,000 steps)
    //     for BOTH fixed D and evolved D (enable_action_value ON vs OFF)!
    for &eps in &[0.15, 0.05, 0.0] {
        let mut starved_on = 0usize;
        let mut starved_off = 0usize;
        let mut acc_on = 0.0;
        let mut e_on = 0.0;
        let mut e_off = 0.0;
        for s in 0..8u64 {
            let seed = 8550 + s;
            for (arm, act_val) in [(0, true), (1, false)] {
                let mut cfg = UnifiedDynConfig::new(2, 2, seed);
                cfg.enable_evolution = false;
                cfg.enable_action_value = act_val;
                let mut ag = UnifiedDynAgent::new(cfg);
                let ud = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    1.0,
                    true,
                );
                let mut env = seed * 6109 + 1;
                let mut pol = seed * 6109 + 2;
                let mut x = [rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_observe(&x, None);
                // Warmup 2,000 steps at eps=0.5 so D reaches mastery first, then 18,000 steps at target `eps`.
                for t in 0..20_000 {
                    let cur_eps = if t < 2_000 { 0.50 } else { eps };
                    let (a, mu) = select_eps_prob(&ag, cur_eps, 2, &mut pol);
                    let a_sign = if a == 1 { 1.0 } else { -1.0 };
                    let r = 0.5 + 0.15 * a_sign * (x[0] * x[1]);
                    x = [rng_sign(&mut env), rng_sign(&mut env)];
                    ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
                }
                let eng = ag.units().into_iter().find(|u| u.id == ud).unwrap().energy;
                let mut er = seed * 6109 + 3;
                let mut fz = ag.clone();
                fz.reset_episode();
                let mut ex = [rng_sign(&mut er), rng_sign(&mut er)];
                fz.step_observe(&ex, None);
                let mut ok = 0usize;
                for _ in 0..1000 {
                    let a = fz.query_action().unwrap_or(0);
                    if (a == 1) == (ex[0] * ex[1] > 0.0) {
                        ok += 1;
                    }
                    ex = [rng_sign(&mut er), rng_sign(&mut er)];
                    fz.step_transition(a, 0.0, &ex, false, false);
                }
                if arm == 0 {
                    if eng <= 0.01 {
                        starved_on += 1;
                    }
                    e_on += eng;
                    acc_on += (ok as f64) / 1000.0;
                } else {
                    if eng <= 0.01 {
                        starved_off += 1;
                    }
                    e_off += eng;
                }
                assert!(ag.conservation_error() < 1e-10);
            }
        }
        eprintln!(
            "  dev124_3 Mastery eps={:.0}%: ON(starved={starved_on}/8, E={:.2}, acc={:.4}) vs OFF(starved={starved_off}/8, E={:.2})",
            eps * 100.0,
            e_on / 8.0,
            acc_on / 8.0,
            e_off / 8.0
        );
        assert_eq!(starved_on, 0, "Mastery starved under ON at eps={eps}");
    }

    // 4b: Non-fixed D world flip at eps=0% (revocation + recovery!) & eps=5% + Constant paradise at eps=5%!
    let mut flip_revoked_e0 = 0usize;
    let mut flip_rec_e0 = 0usize;
    let mut flip_rec_e5 = 0usize;
    let mut paradise_decayed = 0usize;
    for s in 0..8u64 {
        let seed = 8558 + s;
        // Non-fixed D flip at eps=0%
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let ud = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut env = seed * 6203 + 1;
        let mut pol = seed * 6203 + 2;
        let mut x = [rng_sign(&mut env), rng_sign(&mut env)];
        ag.step_observe(&x, None);
        let mut ever_revoked = false;
        for t in 0..8_000 {
            let cur_eps = if t < 2_500 { 0.50 } else { 0.0 };
            let (a, mu) = select_eps_prob(&ag, cur_eps, 2, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let sign_law = if t < 4_500 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * sign_law * a_sign * (x[0] * x[1]);
            x = [rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
            if t >= 4_500 && ag.units().into_iter().any(|u| u.id == ud && u.c == 0.0) {
                ever_revoked = true;
            }
        }
        if ever_revoked {
            flip_revoked_e0 += 1;
        }
        let mut er = seed * 6203 + 3;
        let mut fz = ag.clone();
        fz.reset_episode();
        let mut ex = [rng_sign(&mut er), rng_sign(&mut er)];
        fz.step_observe(&ex, None);
        let mut ok = 0usize;
        for _ in 0..1000 {
            let a = fz.query_action().unwrap_or(0);
            if (a == 1) == (ex[0] * ex[1] < 0.0) {
                ok += 1;
            }
            ex = [rng_sign(&mut er), rng_sign(&mut er)];
            fz.step_transition(a, 0.0, &ex, false, false);
        }
        if ok >= 950 {
            flip_rec_e0 += 1;
        }

        // Fixed D flip at eps=5%
        let mut cfg5 = UnifiedDynConfig::new(2, 2, seed);
        cfg5.enable_evolution = false;
        let mut ag5 = UnifiedDynAgent::new(cfg5);
        let _ud5 = ag5.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut env5 = seed * 6203 + 1;
        let mut pol5 = seed * 6203 + 2;
        let mut x5 = [rng_sign(&mut env5), rng_sign(&mut env5)];
        ag5.step_observe(&x5, None);
        for t in 0..8_000 {
            let cur_eps = if t < 2_500 { 0.50 } else { 0.05 };
            let (a, mu) = select_eps_prob(&ag5, cur_eps, 2, &mut pol5);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let sign_law = if t < 4_500 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * sign_law * a_sign * (x5[0] * x5[1]);
            x5 = [rng_sign(&mut env5), rng_sign(&mut env5)];
            ag5.step_transition_with_prob(a, Some(mu), r, &x5, false, true);
        }
        let mut er5 = seed * 6203 + 3;
        let mut fz5 = ag5.clone();
        fz5.reset_episode();
        let mut ex5 = [rng_sign(&mut er5), rng_sign(&mut er5)];
        fz5.step_observe(&ex5, None);
        let mut ok5 = 0usize;
        for _ in 0..1000 {
            let a = fz5.query_action().unwrap_or(0);
            if (a == 1) == (ex5[0] * ex5[1] < 0.0) {
                ok5 += 1;
            }
            ex5 = [rng_sign(&mut er5), rng_sign(&mut er5)];
            fz5.step_transition(a, 0.0, &ex5, false, false);
        }
        if ok5 >= 950 {
            flip_rec_e5 += 1;
        }

        // Constant paradise test at eps=5%: r = 0.65 regardless of action -> energy must decay to 0!
        let mut pcfg = UnifiedDynConfig::new(2, 2, seed);
        pcfg.enable_evolution = false;
        let mut pag = UnifiedDynAgent::new(pcfg);
        let pud = pag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut penv = seed * 6301 + 1;
        let mut ppol = seed * 6301 + 2;
        let mut px = [rng_sign(&mut penv), rng_sign(&mut penv)];
        pag.step_observe(&px, None);
        for t in 0..12_000 {
            let cur_eps = if t < 2_000 { 0.50 } else { 0.05 };
            let (a, mu) = select_eps_prob(&pag, cur_eps, 2, &mut ppol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = if t < 2_000 {
                0.5 + 0.15 * a_sign * (px[0] * px[1])
            } else {
                0.65
            };
            px = [rng_sign(&mut penv), rng_sign(&mut penv)];
            pag.step_transition_with_prob(a, Some(mu), r, &px, false, true);
        }
        let peng = pag
            .units()
            .into_iter()
            .find(|u| u.id == pud)
            .unwrap()
            .energy;
        if peng <= 0.05 {
            paradise_decayed += 1;
        }
    }
    eprintln!(
        "  dev124_3 eps=0% flip(revoked={flip_revoked_e0}/8, rec={flip_rec_e0}/8) | eps=5% flip_rec={flip_rec_e5}/8 | eps=5% paradise_decayed={paradise_decayed}/8"
    );
    assert!(flip_revoked_e0 >= 7 && flip_rec_e5 >= 7 && paradise_decayed >= 7);
}

#[test]
fn dev124_4_seven_channel_symmetry_and_ipw_wn_silence() {
    // 1. 7-channel E3b symmetry: valid target `y` at ch5 vs ch6 (obs_cursor fairness)
    let mut ch5_r = 0.0;
    let mut ch6_r = 0.0;
    for s in 0..8u64 {
        let seed = 8570 + s;
        for (arm, y_idx) in [(0, 5usize), (1, 6usize)] {
            let mut env = seed * 7109 + 1;
            let mut pol = seed * 7109 + 2;
            let mut ag = UnifiedDynAgent::new(UnifiedDynConfig::new(7, 2, seed));
            let mut tr = rng_sign(&mut env);
            let mut pr = false;
            let gen7 = |r: &mut u64, t: &mut f64, p: &mut bool| -> ([f64; 7], f64) {
                if rng_f64(r) < 0.010 {
                    *t = -*t;
                }
                let y = if *p { *t } else { rng_sign(r) };
                let a = rng_sign(r);
                let nr = rng_f64(r) < 0.14;
                let b = if nr { a } else { -a };
                let mut obs = [0.0; 7];
                obs[0] = a;
                obs[1] = b;
                obs[2] = rng_sign(r);
                obs[3] = rng_sign(r);
                obs[4] = rng_sign(r);
                obs[5] = rng_sign(r);
                obs[6] = rng_sign(r);
                obs[y_idx] = y;
                *p = nr;
                (obs, *t)
            };
            let (o0, mut ct) = gen7(&mut env, &mut tr, &mut pr);
            ag.step_observe(&o0, None);
            let mut rsum = 0.0;
            for _ in 0..24_000 {
                let (a, mu) = select_eps_prob(&ag, 0.15, 2, &mut pol);
                let r = if (a == 1) == (ct > 0.0) { 1.0 } else { 0.0 };
                rsum += r;
                let (no, nt) = gen7(&mut env, &mut tr, &mut pr);
                ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
                ct = nt;
                assert!(ag.active_set_consistent());
            }
            if arm == 0 {
                ch5_r += rsum / 24_000.0;
            } else {
                ch6_r += rsum / 24_000.0;
            }
        }
    }
    eprintln!(
        "  dev124_4 7ch E3b symmetry (online cum_ret): y@ch5={:.4} vs y@ch6={:.4} (gap={:.4})",
        ch5_r / 8.0,
        ch6_r / 8.0,
        (ch5_r - ch6_r).abs() / 8.0
    );

    // 2. Full-trajectory 5-channel white-noise silence WITH IPW active (6,000 steps, 10 seeds)
    let mut silent = 0usize;
    for s in 0..10u64 {
        let seed = 8580 + s;
        let mut env = seed * 6007 + 1;
        let mut pol = seed * 6007 + 2;
        let mut wn = UnifiedDynAgent::new(UnifiedDynConfig::new(5, 3, seed));
        let rand5 = |r: &mut u64| {
            [
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
            ]
        };
        let o0 = rand5(&mut env);
        wn.step_observe(&o0, None);
        for _ in 0..6_000 {
            let (a, mu) = select_eps_prob(&wn, 0.2, 3, &mut pol);
            let r = if (rng_u64(&mut env) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            let no = rand5(&mut env);
            wn.step_transition_with_prob(a, Some(mu), r, &no, false, true);
            assert!(wn.active_set_consistent());
            assert_eq!(wn.dangling_ref_count(), 0);
        }
        let st = wn.stats();
        assert!(wn.conservation_error() < 1e-11);
        if st.max_c_seen == 0.0
            && st.active_steps_total == 0
            && st.swaps_total == 0
            && st.ext_injected_total <= 1e-12
        {
            silent += 1;
        }
    }
    eprintln!("  dev124_4 IPW 5ch full-trajectory WN silent={silent}/10");
    assert!(silent >= 9, "IPW WN silent={silent}/10");
}
