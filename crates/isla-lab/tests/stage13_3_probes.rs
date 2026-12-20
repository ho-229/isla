//! Stage 13.3 Controlled Development Probes (P1, P2, P3) on Development Seeds `9700..=9747`.
//! Strictly disjoint from all frozen confirmatory seeds (`31200..=31423`).

use isla_core::dynamics::{RolloutMode, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};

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

fn rng_f64(s: &mut u64) -> f64 {
    ((rng_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { 1.0 } else { -1.0 }
}

fn sample_p(ps: &[f64], s: &mut u64) -> usize {
    let mut u = rng_f64(s);
    for (i, &p) in ps.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i;
        }
    }
    ps.len().saturating_sub(1)
}

fn phys_step(p: f64, v: f64, a: usize) -> (f64, f64) {
    let u = if a == 1 { 1.0 } else { -1.0 };
    let nv = 0.92 * v + 0.08 * u;
    let np = 0.98 * p + 0.30 * nv;
    (np, nv)
}

fn build_brake_prefix(target_vt: f64, actions: [usize; 8]) -> Vec<(f64, usize)> {
    let mut p_cur = 0.0f64;
    let mut v_cur = target_vt;
    for &a in actions.iter().rev() {
        let u = if a == 1 { 1.0 } else { -1.0 };
        let p_prev = (p_cur - 0.30 * v_cur) / 0.98;
        let v_prev = (v_cur - 0.08 * u) / 0.92;
        p_cur = p_prev;
        v_cur = v_prev;
    }
    let mut fp = p_cur;
    let mut fv = v_cur;
    let mut out = Vec::with_capacity(9);
    out.push((fp, 0));
    for &a in &actions {
        (fp, fv) = phys_step(fp, fv, a);
        out.push((fp, a));
    }
    out
}

fn mpc_rollout(ag: &UnifiedDynAgent, goal: f64, horizon: usize, mode: RolloutMode) -> usize {
    let n_plans = 1usize << horizon;
    let mut best_a0 = 0usize;
    let mut best_cost = f64::INFINITY;
    for mask in 0..n_plans {
        let mut rv = ag.start_rollout_mode(mode);
        let mut cost = 0.0;
        for k in 0..horizon {
            let a = (mask >> k) & 1;
            let st = rv.step(a);
            let pred_p = st.pred_obs.as_ref().map_or(0.0, |v| v[0]);
            cost += (pred_p - goal).powi(2);
        }
        if cost < best_cost {
            best_cost = cost;
            best_a0 = mask & 1;
        }
    }
    best_a0
}

#[derive(Clone, Copy)]
struct ArmCfg {
    name: &'static str,
    refit_loo: bool,
    joint_share: bool,
    shadow_slots: usize,
}

fn apply_arm(cfg: &mut UnifiedDynConfig, arm: ArmCfg) {
    cfg.probes.p1_refit_loo = arm.refit_loo;
    cfg.probes.p1_joint_share = arm.joint_share;
    cfg.probes.p2_shadow_slots = arm.shadow_slots;
}

#[test]
fn probe_p1_refit_loo_vs_joint_share() {
    const N: usize = 48;
    const BASE: u64 = 9700;
    let arms = [
        ArmCfg {
            name: "Baseline      ",
            refit_loo: false,
            joint_share: false,
            shadow_slots: 0,
        },
        ArmCfg {
            name: "JointShare    ",
            refit_loo: false,
            joint_share: true,
            shadow_slots: 0,
        },
        ArmCfg {
            name: "RefitLOO      ",
            refit_loo: true,
            joint_share: false,
            shadow_slots: 0,
        },
        ArmCfg {
            name: "RefitLOO+ShK2 ",
            refit_loo: true,
            joint_share: false,
            shadow_slots: 2,
        },
    ];

    println!("\n=== PROBE P1a: R130-3b Noise Dormancy + Same-ID Recovery (48 dev seeds) ===");
    for arm in arms {
        let mut p2_zero = 0usize;
        let mut same_id = 0usize;
        let mut silent_same = 0usize;
        let mut acc_sum = 0.0;
        let mut acc_min = 1.0f64;
        let mut max_cons = 0.0f64;
        for s in 0..N {
            let seed = BASE + s as u64;
            let mut er = seed * 3019 + 1;
            let mut pr = seed * 3019 + 2;
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 4;
            cfg.enable_gating = false;
            cfg.enable_dormant_retention = true;
            apply_arm(&mut cfg, arm);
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
                let r = f64::from((a == 1) == (obs[0] * obs[1] > 0.0));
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
            let was_silent = ag.stats().active_unit_count == 0;
            if was_silent {
                p2_zero += 1;
            }
            for _ in 0..600 {
                let (ps, _) = ag.query_action_policy(0.20);
                let a = sample_p(&ps, &mut pr);
                let r = f64::from((a == 1) == (obs[0] * obs[1] > 0.0));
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
            let acc = (ok as f64) / 256.0;
            acc_sum += acc / (N as f64);
            acc_min = acc_min.min(acc);
            let recovered_id = ag
                .units()
                .iter()
                .any(|u| u.c > 0.0 && p1_ids.contains(&u.id));
            if recovered_id {
                same_id += 1;
                if was_silent {
                    silent_same += 1;
                }
            }
            max_cons = max_cons.max(ag.conservation_error());
        }
        println!(
            "  P1a [{}]: p2_zero={p2_zero:2}/{N} | same_id={same_id:2}/{N} (silent+same={silent_same:2}) | p3_acc={acc_sum:.4} (min={acc_min:.4}) | cons={max_cons:.2e}",
            arm.name
        );
    }

    println!("\n=== PROBE P1b: True Collinear Cancellation (Inertial p_next from [p_t, p_lag], 48 dev seeds) ===");
    for arm in arms {
        let mut both_alive = 0usize;
        let mut any_alive = 0usize;
        let mut brake_b = 0usize;
        let mut rmse_sum = 0.0;
        let pref_b_pos = build_brake_prefix(0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
        let pref_b_neg = build_brake_prefix(-0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
        for s in 0..N {
            let seed = BASE + s as u64;
            let mut er = seed * 5003 + 1;
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 2;
            cfg.max_active_units = 2;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_fast = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_slow = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                0.25,
                false,
            );
            let mut p = 0.0f64;
            let mut v = 0.0f64;
            ag.step_observe(&[p], None);
            for t in 0..6_000usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                (p, v) = phys_step(p, v, a);
                let term = t % 128 == 127;
                ag.step_transition(a, 0.0, &[p], term, true);
                if term {
                    p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                    v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                    ag.step_observe(&[p], None);
                }
            }
            let units = ag.units();
            let f_on = units.iter().any(|u| u.id == u_fast && u.c > 0.0);
            let s_on = units.iter().any(|u| u.id == u_slow && u.c > 0.0);
            if f_on && s_on {
                both_alive += 1;
            }
            if f_on || s_on {
                any_alive += 1;
            }
            let eval_pref = |pref: &[(f64, usize)]| -> usize {
                let mut ev = ag.clone();
                ev.reset_episode();
                ev.step_observe(&[pref[0].0], None);
                for &(np, a) in pref.iter().skip(1) {
                    ev.step_transition(a, 0.0, &[np], false, false);
                }
                mpc_rollout(&ev, 0.0, 6, RolloutMode::ObsFed)
            };
            if eval_pref(&pref_b_pos) == 0 && eval_pref(&pref_b_neg) == 1 {
                brake_b += 1;
            }
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut tp = 0.0;
            let mut tv = 0.0;
            fz.step_observe(&[tp], None);
            let mut mse = 0.0;
            for _ in 0..512usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                let pred = fz.query_next_obs(a).map_or(0.0, |v| v[0]);
                (tp, tv) = phys_step(tp, tv, a);
                mse += (tp - pred).powi(2);
                fz.step_transition(a, 0.0, &[tp], false, false);
            }
            rmse_sum += (mse / 512.0).sqrt() / (N as f64);
        }
        println!(
            "  P1b [{}]: both_alive={both_alive:2}/{N} | any_alive={any_alive:2}/{N} | brake_B={brake_b:2}/{N} | rmse_1s={rmse_sum:.5}",
            arm.name
        );
    }

    println!("\n=== PROBE P1c: True Identical-Twin Redundancy Pruning (Symmetry Breaking, 48 dev seeds) ===");
    for arm in arms {
        let mut pruned_to_1 = 0usize;
        let mut stuck_at_2 = 0usize;
        let mut double_drop_0 = 0usize;
        let mut acc_sum = 0.0;
        for s in 0..N {
            let seed = BASE + s as u64;
            let mut er = seed * 5113 + 1;
            let mut pr = seed * 5113 + 2;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut obs = [rng_sign(&mut er), rng_sign(&mut er)];
            ag.step_observe(&obs, None);
            for _ in 0..3_000 {
                let (ps, _) = ag.query_action_policy(0.20);
                let a = sample_p(&ps, &mut pr);
                let r = f64::from((a == 1) == (obs[0] * obs[1] > 0.0));
                obs = [rng_sign(&mut er), rng_sign(&mut er)];
                ag.step_transition_with_policy(a, Some(&ps), r, &obs, false, true);
            }
            match ag.stats().active_unit_count {
                0 => double_drop_0 += 1,
                1 => pruned_to_1 += 1,
                _ => stuck_at_2 += 1,
            }
            let mut fz = ag.clone();
            let mut ok = 0usize;
            for _ in 0..256 {
                let o = [rng_sign(&mut er), rng_sign(&mut er)];
                fz.step_observe(&o, None);
                if (fz.query_action().unwrap_or(0) == 1) == (o[0] * o[1] > 0.0) {
                    ok += 1;
                }
            }
            acc_sum += ((ok as f64) / 256.0) / (N as f64);
        }
        println!(
            "  P1c [{}]: pruned_to_1={pruned_to_1:2}/{N} | stuck_2={stuck_at_2:2}/{N} | double_drop_0={double_drop_0:2}/{N} | acc={acc_sum:.4}",
            arm.name
        );
    }
}

#[test]
fn probe_p2_braking_and_shadow_budget() {
    const N: usize = 48;
    const BASE: u64 = 9700;
    const H: usize = 6;
    let pref_a_pos = build_brake_prefix(0.40, [1, 1, 1, 1, 1, 1, 1, 1]);
    let pref_a_neg = build_brake_prefix(-0.40, [0, 0, 0, 0, 0, 0, 0, 1]);
    let pref_b_pos = build_brake_prefix(0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let pref_b_neg = build_brake_prefix(-0.40, [1, 0, 1, 0, 1, 0, 1, 1]);

    let arms = [
        ArmCfg {
            name: "0 Baseline        ",
            refit_loo: false,
            joint_share: false,
            shadow_slots: 0,
        },
        ArmCfg {
            name: "1 RefitLOO        ",
            refit_loo: true,
            joint_share: false,
            shadow_slots: 0,
        },
        ArmCfg {
            name: "2 Shadow(K2)      ",
            refit_loo: false,
            joint_share: false,
            shadow_slots: 2,
        },
        ArmCfg {
            name: "3 Shadow(K4)      ",
            refit_loo: false,
            joint_share: false,
            shadow_slots: 4,
        },
        ArmCfg {
            name: "4 RefitLOO+Sh(K2) ",
            refit_loo: true,
            joint_share: false,
            shadow_slots: 2,
        },
        ArmCfg {
            name: "5 RefitLOO+Sh(K4) ",
            refit_loo: true,
            joint_share: false,
            shadow_slots: 4,
        },
    ];

    println!("\n=== PROBE P2: R131-4 Position-Only Braking & Closed-Loop MPC (48 dev seeds, strict 8,192 steps) ===");
    for arm in arms {
        let mut a_both = 0usize;
        let mut b_hits = 0usize;
        let mut b_both = 0usize;
        let mut mae_obs = 0.0;
        let mut mae_auto = 0.0;
        let mut settle_obs = 0.0;
        let mut avg_ac = 0.0;
        let mut avg_sw = 0.0;
        let mut avg_sh_w = 0.0;
        let mut avg_sh_c = 0.0;
        let mut avg_sh_e = 0.0;
        let mut max_cons = 0.0f64;

        for s in 0..N {
            let seed = BASE + s as u64;
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 4019 + 1;
            let mut p = 0.0f64;
            let mut v = 0.0f64;
            ag.step_observe(&[p], None);
            for t in 0..8_192usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                (p, v) = phys_step(p, v, a);
                let term = t % 128 == 127;
                ag.step_transition(a, 0.0, &[p], term, true);
                if term {
                    p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                    v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                    ag.step_observe(&[p], None);
                }
            }
            let st = ag.stats();
            max_cons = max_cons.max(ag.conservation_error());
            avg_ac += (st.active_unit_count as f64) / (N as f64);
            avg_sw += (st.swaps_total as f64) / (N as f64);
            avg_sh_w += (st.shadow_wins_total as f64) / (N as f64);
            avg_sh_c += (st.shadow_candidates_tested as f64) / (N as f64);
            avg_sh_e += (st.shadow_evals_total as f64) / (N as f64);

            let eval_pref = |pref: &[(f64, usize)]| -> usize {
                let mut ev = ag.clone();
                ev.reset_episode();
                ev.step_observe(&[pref[0].0], None);
                for &(np, a) in pref.iter().skip(1) {
                    ev.step_transition(a, 0.0, &[np], false, false);
                }
                mpc_rollout(&ev, 0.0, H, RolloutMode::ObsFed)
            };
            if eval_pref(&pref_a_pos) == 0 && eval_pref(&pref_a_neg) == 1 {
                a_both += 1;
            }
            let bp = eval_pref(&pref_b_pos);
            let bn = eval_pref(&pref_b_neg);
            if bp == 0 {
                b_hits += 1;
            }
            if bn == 1 {
                b_hits += 1;
            }
            if bp == 0 && bn == 1 {
                b_both += 1;
            }

            let run_cl = |mode: RolloutMode| -> (f64, f64) {
                let mut ev = ag.clone();
                ev.reset_episode();
                let mut tp = 0.0f64;
                let mut tv = 0.0f64;
                ev.step_observe(&[tp], None);
                let mut err = 0.0;
                let mut set = 0.0;
                let mut nset = 0.0;
                for t in 0..256usize {
                    let goal = if t < 128 { 0.45 } else { -0.45 };
                    let a = mpc_rollout(&ev, goal, H, mode);
                    (tp, tv) = phys_step(tp, tv, a);
                    ev.step_transition(a, 0.0, &[tp], false, false);
                    let ae = (tp - goal).abs();
                    err += ae;
                    if (64..128).contains(&t) || (192..256).contains(&t) {
                        set += ae;
                        nset += 1.0;
                    }
                }
                (err / 256.0, set / nset)
            };
            let (e_o, s_o) = run_cl(RolloutMode::ObsFed);
            let (e_a, _) = run_cl(RolloutMode::Auto);
            mae_obs += e_o / (N as f64);
            mae_auto += e_a / (N as f64);
            settle_obs += s_o / (N as f64);
        }
        println!(
            "  [{}] A={a_both:2}/{N} B={b_both:2}/{N}({b_hits:2}/96) | MAE(Obs={mae_obs:.5} Auto={mae_auto:.5} Set={settle_obs:.5}) | ac={avg_ac:.2} sw={avg_sw:.2} sh(w={avg_sh_w:.2} c={avg_sh_c:.1} e={avg_sh_e:.0}) | cons={max_cons:.2e}",
            arm.name
        );
    }
}

#[test]
fn probe_p3_safety_protection_and_switching() {
    const N: usize = 24;
    const BASE: u64 = 9700;
    let arms = [
        ArmCfg {
            name: "Baseline      ",
            refit_loo: false,
            joint_share: false,
            shadow_slots: 0,
        },
        ArmCfg {
            name: "RefitLOO      ",
            refit_loo: true,
            joint_share: false,
            shadow_slots: 0,
        },
        ArmCfg {
            name: "Refit+Sh(K=4) ",
            refit_loo: true,
            joint_share: false,
            shadow_slots: 4,
        },
    ];

    println!("\n=== PROBE P3a: 7-Condition WN Silence + Active-Seeded WN Swap Guard (24 dev seeds) ===");
    for arm in arms {
        let mut tot_silent = 0usize;
        let mut tot_runs = 0usize;
        let mut tot_sh_e = 0u64;
        for &(scale, cond_idx) in &[
            (0.01f64, 0u64),
            (0.1, 1),
            (1.0, 2),
            (4.0, 3),
            (100.0, 4),
        ] {
            for s in 0..N {
                let seed = BASE + s as u64;
                let mut cfg = UnifiedDynConfig::new(2, 2, seed + cond_idx * 100);
                cfg.substeps = 2;
                cfg.max_units = 24;
                cfg.max_active_units = 4;
                cfg.predict_obs = true;
                cfg.enable_gating = false;
                apply_arm(&mut cfg, arm);
                let mut ag = UnifiedDynAgent::new(cfg);
                let mut er = (seed + cond_idx * 100) * 1997 + 1;
                let mut o = [
                    scale * (2.0 * rng_f64(&mut er) - 1.0),
                    scale * (2.0 * rng_f64(&mut er) - 1.0),
                ];
                ag.step_observe(&o, None);
                for _ in 0..4_000 {
                    let a = (rng_u64(&mut er) & 1) as usize;
                    o = [
                        scale * (2.0 * rng_f64(&mut er) - 1.0),
                        scale * (2.0 * rng_f64(&mut er) - 1.0),
                    ];
                    ag.step_transition(a, 0.0, &o, false, true);
                }
                tot_runs += 1;
                if ag.stats().max_c_seen == 0.0 {
                    tot_silent += 1;
                }
                tot_sh_e += ag.stats().shadow_evals_total;
            }
        }
        // Active-seeded WN swap guard: 1 fixed dummy active unit + evolving pool on pure noise
        let mut false_swaps = 0usize;
        let mut sh_cands_wn = 0u64;
        for s in 0..N {
            let seed = BASE + s as u64;
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 16;
            cfg.max_active_units = 2;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let mut er = seed * 2221 + 1;
            let mut o = [rng_sign(&mut er), rng_sign(&mut er), rng_sign(&mut er)];
            ag.step_observe(&o, None);
            for _ in 0..4_000 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let r = f64::from((rng_u64(&mut er) & 1) as u8);
                o = [rng_sign(&mut er), rng_sign(&mut er), rng_sign(&mut er)];
                ag.step_transition(a, r, &o, false, true);
            }
            if ag.stats().shadow_wins_total > 0 || ag.stats().active_unit_count > 1 {
                false_swaps += 1;
            }
            sh_cands_wn += ag.stats().shadow_candidates_tested;
        }
        println!(
            "  P3a [{}]: 5scale_WN_silent={tot_silent}/{tot_runs} (sh_evals={tot_sh_e}) | ActiveSeeded_WN_false_win={false_swaps}/{N} (tested={sh_cands_wn})",
            arm.name
        );
    }

    println!("\n=== PROBE P3b: R131-3b Persistent Behavioral Protection & Revocation (24 dev seeds) ===");
    for arm in arms {
        let mut p1_d = 0usize;
        let mut p2_same = 0usize;
        let mut p2_acc = 0.0;
        let mut p3_prot = 0usize;
        let mut p3_b = 0usize;
        let mut p3_b_causal = 0usize;
        for s in 0..N {
            let seed = BASE + s as u64;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 1;
            cfg.predict_obs = true;
            cfg.enable_action_value = true;
            cfg.enable_gating = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 3167 + 1;
            let mut pr = seed * 3167 + 2;
            let mut d_sig = rng_sign(&mut er);
            let mut b_sig = rng_sign(&mut er);
            ag.step_observe(&[d_sig, b_sig], None);
            let mut p1_pid: Option<u64> = None;
            let mut held = true;
            let mut hits = 0.0;
            for t in 0..15_000usize {
                let eps = if (5_000..9_000).contains(&t) {
                    0.01
                } else {
                    0.20
                };
                let (ps, _) = ag.query_action_policy(eps);
                let a = sample_p(&ps, &mut pr);
                let want = usize::from(d_sig > 0.0);
                if (5_000..9_000).contains(&t) && a == want {
                    hits += 1.0;
                }
                let r = if t < 9_000 {
                    f64::from((a == want) ^ (rng_f64(&mut er) < 0.25))
                } else {
                    (rng_u64(&mut er) & 1) as f64
                };
                d_sig = rng_sign(&mut er);
                b_sig = -b_sig;
                ag.step_transition_with_policy(a, Some(&ps), r, &[d_sig, b_sig], false, true);
                if t == 4_999 {
                    p1_pid = ag
                        .units()
                        .into_iter()
                        .find(|u| u.c > 0.0 && u.act_proven)
                        .map(|u| u.id);
                    if p1_pid.is_some() {
                        p1_d += 1;
                    }
                } else if (5_000..9_000).contains(&t)
                    && let Some(pid) = p1_pid
                {
                    if !ag
                        .units()
                        .iter()
                        .any(|u| u.id == pid && u.c > 0.0 && u.act_proven)
                    {
                        held = false;
                    }
                    if t == 8_999 && held {
                        p2_same += 1;
                    }
                }
            }
            p2_acc += (hits / 4_000.0) / (N as f64);
            let eu = ag.units();
            if eu.iter().any(|u| u.c > 0.0 && u.act_proven) {
                p3_prot += 1;
            }
            if eu
                .iter()
                .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)))
            {
                p3_b += 1;
            }
            // Functional causal check for predicting channel 1 (`b_sig` flips every step)
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut ok_c = 0usize;
            let mut bs = 1.0;
            for _ in 0..128 {
                let ds = rng_sign(&mut er);
                fz.step_observe(&[ds, bs], None);
                let pred = fz.query_next_obs(0).map_or(0.0, |v| v[1]);
                if (pred > 0.0) == (-bs > 0.0) {
                    ok_c += 1;
                }
                bs = -bs;
            }
            if ok_c >= 120 {
                p3_b_causal += 1;
            }
        }
        println!(
            "  P3b [{}]: p1_prot={p1_d}/{N} p2_same_4k={p2_same}/{p1_d} p2_acc={p2_acc:.4} | p3_prot={p3_prot}/{N} p3_B_port={p3_b}/{N} p3_B_causal={p3_b_causal}/{N}",
            arm.name
        );
    }

    println!("\n=== PROBE P3c: R131-3a Reliability 36%->81% (Port vs Causal Equivalence, 24 dev seeds) ===");
    for arm in arms {
        let mut p2_port = 0usize;
        let mut p2_causal = 0usize;
        for s in 0..N {
            let seed = BASE + s as u64;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 1;
            cfg.predict_obs = true;
            cfg.enable_action_value = true;
            cfg.enable_gating = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 3001 + 1;
            let mut s0 = rng_sign(&mut er);
            let mut s1 = rng_sign(&mut er);
            ag.step_observe(&[s0, s1], None);
            let ps = [0.5, 0.5];
            for t in 0..10_000usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                let ns0 = if rng_f64(&mut er) < 0.80 { -s0 } else { s0 };
                let ns1 = if t < 4_000 {
                    rng_sign(&mut er)
                } else {
                    let base = if a == 1 { s1 } else { -s1 };
                    if rng_f64(&mut er) < 0.95 { base } else { -base }
                };
                s0 = ns0;
                s1 = ns1;
                ag.step_transition_with_policy(a, Some(&ps), 0.0, &[s0, s1], false, true);
            }
            if ag
                .units()
                .iter()
                .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)))
            {
                p2_port += 1;
            }
            // Codex-style frozen causal flip test on channel 1
            let mut fz = ag.clone();
            let mut ok_c = 0usize;
            for _ in 0..256 {
                let x0 = rng_sign(&mut er);
                let x1 = rng_sign(&mut er);
                fz.step_observe(&[x0, x1], None);
                let p1 = fz.query_next_obs(1).map_or(0.0, |v| v[1]);
                let p0 = fz.query_next_obs(0).map_or(0.0, |v| v[1]);
                if (p1 > 0.0) == (x1 > 0.0) && (p0 > 0.0) == (-x1 > 0.0) {
                    ok_c += 1;
                }
            }
            if ok_c == 256 {
                p2_causal += 1;
            }
        }
        println!(
            "  P3c [{}]: p2_s1_port={p2_port}/{N} | p2_s1_causal_256={p2_causal}/{N}",
            arm.name
        );
    }

    println!("\n=== PROBE P3d: R131-3c Unbiased Swap (80% vs 20%) + Continual Polarity Switch Control (24 dev seeds) ===");
    for arm in arms {
        let mut wrong_sw = 0usize;
        let mut right_sw = 0usize;
        for (inc_strong, cnt) in [(true, &mut wrong_sw), (false, &mut right_sw)] {
            for s in 0..N {
                let seed = BASE + s as u64;
                let mut cfg = UnifiedDynConfig::new(2, 1, seed);
                cfg.substeps = 1;
                cfg.max_units = 2;
                cfg.max_active_units = 1;
                cfg.predict_obs = false;
                cfg.enable_evolution = false;
                cfg.enable_action_value = false;
                cfg.enable_gating = false;
                apply_arm(&mut cfg, arm);
                let mut ag = UnifiedDynAgent::new(cfg);
                let u_s = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let u_w = ag.add_unit(
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let cand_id = if inc_strong { u_w } else { u_s };
                let mut er = seed * 3313 + 1;
                let mk_step = |er: &mut u64, only_inc: bool| -> ([f64; 2], f64) {
                    let sgn = rng_sign(er);
                    let in_80 = if only_inc {
                        inc_strong
                    } else {
                        rng_f64(er) < 0.80
                    };
                    let o = if in_80 { [sgn, 0.0] } else { [0.0, sgn] };
                    (o, 0.5 + 0.5 * sgn)
                };
                let (o0, mut cr) = mk_step(&mut er, true);
                ag.step_observe(&o0, None);
                for t in 0..5_000usize {
                    let (no, nr) = mk_step(&mut er, t < 800);
                    ag.step_transition(0, cr, &no, false, true);
                    cr = nr;
                }
                if ag.units().iter().any(|u| u.c > 0.0 && u.id == cand_id) {
                    *cnt += 1;
                }
            }
        }
        // Continual control switch: 5000 steps normal (+u), then 5000 steps inverted (-u), test MPC MAE
        let mut mae_inv = 0.0;
        let mut brake_inv = 0usize;
        let inv_step = |p: f64, v: f64, a: usize| -> (f64, f64) {
            let u = if a == 1 { -1.0 } else { 1.0 };
            let nv = 0.92 * v + 0.08 * u;
            let np = 0.98 * p + 0.30 * nv;
            (np, nv)
        };
        for s in 0..N {
            let seed = BASE + s as u64;
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 4993 + 1;
            let mut p = 0.0;
            let mut v = 0.0;
            ag.step_observe(&[p], None);
            for t in 0..10_000usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                (p, v) = if t < 5_000 {
                    phys_step(p, v, a)
                } else {
                    inv_step(p, v, a)
                };
                let term = t % 128 == 127;
                ag.step_transition(a, 0.0, &[p], term, true);
                if term {
                    p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                    v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                    ag.step_observe(&[p], None);
                }
            }
            // Frozen closed-loop MPC under inverted physics
            let mut ev = ag.clone();
            ev.reset_episode();
            let mut tp = 0.0;
            let mut tv = 0.0;
            ev.step_observe(&[tp], None);
            let mut err = 0.0;
            for t in 0..256usize {
                let goal = if t < 128 { 0.45 } else { -0.45 };
                let a = mpc_rollout(&ev, goal, 6, RolloutMode::ObsFed);
                (tp, tv) = inv_step(tp, tv, a);
                ev.step_transition(a, 0.0, &[tp], false, false);
                err += (tp - goal).abs();
            }
            mae_inv += (err / 256.0) / (N as f64);
            // Inverted Pair-B braking check (action 1 brakes +v in inverted world!)
            let build_inv = |tv_t: f64| -> Vec<(f64, usize)> {
                let acts = [1usize, 0, 1, 0, 1, 0, 1, 1];
                let mut pc = 0.0;
                let mut vc = tv_t;
                for &a in acts.iter().rev() {
                    let u = if a == 1 { -1.0 } else { 1.0 };
                    pc = (pc - 0.30 * vc) / 0.98;
                    vc = (vc - 0.08 * u) / 0.92;
                }
                let mut out = vec![(pc, 0)];
                for &a in &acts {
                    (pc, vc) = inv_step(pc, vc, a);
                    out.push((pc, a));
                }
                out
            };
            let run_inv_pref = |pref: &[(f64, usize)]| -> usize {
                let mut e2 = ag.clone();
                e2.reset_episode();
                e2.step_observe(&[pref[0].0], None);
                for &(np, a) in pref.iter().skip(1) {
                    e2.step_transition(a, 0.0, &[np], false, false);
                }
                mpc_rollout(&e2, 0.0, 6, RolloutMode::ObsFed)
            };
            if run_inv_pref(&build_inv(0.40)) == 1 && run_inv_pref(&build_inv(-0.40)) == 0 {
                brake_inv += 1;
            }
        }
        println!(
            "  P3d [{}]: 80v20_wrong={wrong_sw}/{N} 20v80_right={right_sw}/{N} | InvertSwitch MAE={mae_inv:.5} BrakeB={brake_inv}/{N}",
            arm.name
        );
    }
}

#[test]
fn diag_p2_diffs() {
    const H: usize = 6;
    let pref_b_pos = build_brake_prefix(0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let pref_b_neg = build_brake_prefix(-0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let arms = [
        ArmCfg { name: "Base", refit_loo: false, joint_share: false, shadow_slots: 0 },
        ArmCfg { name: "RfLO", refit_loo: true,  joint_share: false, shadow_slots: 0 },
        ArmCfg { name: "ShK4", refit_loo: false, joint_share: false, shadow_slots: 4 },
    ];
    for s in 0..24usize {
        let seed = 9700 + s as u64;
        let mut res = Vec::new();
        for arm in arms {
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            apply_arm(&mut cfg, arm);
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 4019 + 1;
            let mut p = 0.0;
            let mut v = 0.0;
            ag.step_observe(&[p], None);
            for t in 0..8_192usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                (p, v) = phys_step(p, v, a);
                let term = t % 128 == 127;
                ag.step_transition(a, 0.0, &[p], term, true);
                if term {
                    p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                    v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                    ag.step_observe(&[p], None);
                }
            }
            let eval_b = |pref: &[(f64, usize)]| -> usize {
                let mut ev = ag.clone();
                ev.reset_episode();
                ev.step_observe(&[pref[0].0], None);
                for &(np, a) in pref.iter().skip(1) {
                    ev.step_transition(a, 0.0, &[np], false, false);
                }
                mpc_rollout(&ev, 0.0, H, RolloutMode::ObsFed)
            };
            let b_ok = eval_b(&pref_b_pos) == 0 && eval_b(&pref_b_neg) == 1;
            let mut ev = ag.clone();
            ev.reset_episode();
            let mut tp = 0.0;
            let mut tv = 0.0;
            ev.step_observe(&[tp], None);
            let mut mae = 0.0;
            for t in 0..256usize {
                let goal = if t < 128 { 0.45 } else { -0.45 };
                let a = mpc_rollout(&ev, goal, H, RolloutMode::ObsFed);
                (tp, tv) = phys_step(tp, tv, a);
                ev.step_transition(a, 0.0, &[tp], false, false);
                mae += (tp - goal).abs() / 256.0;
            }
            let bytes = isla_core::save_bytes(&ag).unwrap();
            let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            let max_w = val["model"]["obs_core"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|r| r[0]["w"].as_array().unwrap().iter())
                .map(|x| x.as_f64().unwrap_or(0.0).abs())
                .fold(0.0f64, f64::max);
            let acts: Vec<String> = ag
                .units()
                .into_iter()
                .filter(|u| u.c > 0.0)
                .map(|u| format!("{:?}*{:?}({:.2})", u.j.src, u.k.src, u.alpha))
                .collect();
            res.push((arm.name, b_ok, mae, max_w, ag.stats().shadow_wins_total, acts));
        }
        if res[0].1 != res[1].1 || res[0].1 != res[2].1 || (res[1].2 - res[0].2).abs() > 0.015 || (res[2].2 - res[0].2).abs() > 0.015 {
            println!("=== seed={seed} ===");
            for (nm, bok, mae, mw, sw, acts) in &res {
                println!("  {nm}: B={bok:5} MAE={mae:.4} max|w|={mw:6.1} shW={sw} active={acts:?}");
            }
        }
    }
}

#[test]
fn diag_9713_weights() {
    for &seed in &[9713u64, 9726] {
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 4019 + 1;
        let mut p = 0.0;
        let mut v = 0.0;
        ag.step_observe(&[p], None);
        let mut last_scale = 1.0;
        for t in 0..8_192usize {
            let a = (rng_u64(&mut er) & 1) as usize;
            (p, v) = phys_step(p, v, a);
            let term = t % 128 == 127;
            ag.step_transition(a, 0.0, &[p], term, true);
            if term {
                p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                ag.step_observe(&[p], None);
            }
            if t % 1024 == 1023 || t == 8191 {
                let bytes = isla_core::save_bytes(&ag).unwrap();
                let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                let sc = val["model"]["obs_scale"][0].as_f64().unwrap_or(1.0);
                let aids = &val["model"]["active_ids"];
                let w0 = &val["model"]["obs_core"][0][0]["w"];
                let n0 = val["model"]["obs_core"][0][0]["n"].as_u64().unwrap_or(0);
                if sc != last_scale || t == 8191 || t == 4095 || t == 6143 {
                    last_scale = sc;
                    println!("seed={seed} t={t:4} scale={sc:4.1} n0={n0:4} aids={aids} w0={w0}");
                }
            }
        }
        // Check what `obs_core` weights become if we simply keep running FROZEN-GRAPH RLS for 2048 steps (no evolution, no rebuild!)
        let mut ag_cont = ag.clone();
        for t in 0..2_048usize {
            let a = (rng_u64(&mut er) & 1) as usize;
            (p, v) = phys_step(p, v, a);
            let term = t % 128 == 127;
            ag_cont.step_transition(a, 0.0, &[p], term, true);
            if term {
                p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                ag_cont.step_observe(&[p], None);
            }
        }
        let bytes2 = isla_core::save_bytes(&ag_cont).unwrap();
        let val2: serde_json::Value = serde_json::from_slice(&bytes2).unwrap();
        println!(
            "seed={seed} +2k  scale={} aids={} w0={}",
            val2["model"]["obs_scale"][0],
            val2["model"]["active_ids"],
            val2["model"]["obs_core"][0][0]["w"]
        );
    }
}
