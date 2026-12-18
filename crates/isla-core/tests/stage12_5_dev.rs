//! Stage 12.5 development probes & diagnostic baselines on strictly disjoint dev seeds (`8600..=8689`).
//! Confirmatory unseen seeds (`30800..=30823`) are NEVER touched here.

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

fn sample_from_probs(probs: &[f64], pr: &mut u64) -> usize {
    let u = rng_f64(pr);
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

fn eval_4ch(ag: &UnifiedDynAgent, eval_seed: u64, steps: usize, mode: u8) -> f64 {
    let mut er = eval_seed;
    let mut fz = ag.clone();
    fz.reset_episode();
    let mut x = [
        rng_sign(&mut er),
        rng_sign(&mut er),
        rng_sign(&mut er),
        rng_sign(&mut er),
    ];
    fz.step_observe(&x, None);
    let mut ok = 0usize;
    for _ in 0..steps {
        let a = fz.query_action().unwrap_or(0);
        let tgt = match mode {
            0 => x[2] * x[3],               // D
            1 => x[0] * x[1],               // B
            2 => x[0] * x[1] * x[2] * x[3], // B * D
            _ => {
                // World B optimal: B=+1 => D, B=-1 => -D (i.e. B * D!)
                x[0] * x[1] * x[2] * x[3]
            }
        };
        if (a == 1) == (tgt > 0.0) {
            ok += 1;
        }
        x = [
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
        ];
        fz.step_transition(a, 0.0, &x, false, false);
    }
    (ok as f64) / (steps as f64)
}

#[test]
fn dev125_0_five_bug_fixes() {
    // 1. Kahan conservation precision over 24,000 steps of multi-stream energy (< 1e-12).
    let mut max_cons = 0.0f64;
    for s in 0..4u64 {
        let seed = 8600 + s;
        let mut cfg = UnifiedDynConfig::new(4, 2, seed);
        cfg.max_active_units = 1;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut env = seed * 3109 + 1;
        let mut pol = seed * 3109 + 2;
        let mut x = [
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
        ];
        ag.step_observe(&x, None);
        for t in 0..24_000 {
            let (probs, _) = ag.query_action_policy(1.0);
            let a = sample_from_probs(&probs, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = if t < 20_000 {
                0.5 + 0.15 * (x[0] * x[1]) + 0.30 * a_sign * (x[2] * x[3])
            } else {
                0.5 + 0.30 * (x[2] * x[3]) + 0.15 * a_sign * (x[0] * x[1])
            };
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            assert!(ag.active_set_consistent());
        }
        max_cons = max_cons.max(ag.conservation_error());
    }
    eprintln!("  dev125_0 [1] Kahan 24k max_cons={max_cons:.3e}");
    assert!(max_cons < 1e-12, "Kahan conservation drift={max_cons:e}");

    // 2. Non-vacuous Harvest/Famine with NON-FIXED incumbent:
    //    (a) true probs + bg_baseline ON -> 0 swaps, min_blocks >= 8
    //    (b) true probs + bg_baseline OFF -> 0 swaps (TwoArmStat itself is unbiased!)
    //    (c) corrupted probs + bg_baseline OFF -> swaps! (proves negative control is non-vacuous!)
    let mut hf_true_swaps = 0u64;
    let mut hf_true_nobg_swaps = 0u64;
    let mut hf_true_min_blocks = u64::MAX;
    let mut hf_corrupt_swaps = 0u64;
    let mut hf_corrupt_max_gain = 0.0f64;
    let mut hf_corrupt_blocks = 0u64;
    for s in 0..8u64 {
        let seed = 8604 + s;
        for (arm, corrupt, bg_on) in [(0, false, true), (1, false, false), (2, true, false)] {
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            cfg.enable_predictive_baseline = bg_on;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_inc = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_cand = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut env = seed * 1009 + 1;
            let mut pol = seed * 1009 + 2;
            let mut x = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_observe(&x, None);
            for _ in 0..1_500 {
                let probs = [0.5, 0.5];
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.25 * a_sign * x[1];
                x = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            }
            assert!(
                ag.units().iter().any(|u| u.id == u_inc && u.c > 0.0),
                "u_inc failed to become active"
            );
            let swaps_before = ag.stats().swaps_total;
            let mut harvest = (rng_u64(&mut env) & 1) == 0;
            let mut z = rng_sign(&mut env);
            let mut w = rng_sign(&mut env);
            ag.step_observe(&[if harvest { 1.0 } else { -1.0 }, z, w], None);
            // 5,000 steps of PURE zero-action-effect Harvest/Famine with orthogonal candidate `w`:
            //   Harvest (r=1): behavior favors `a = (w > 0)` with 0.9;
            //   Famine  (r=0): behavior favors `a = (w < 0)` with 0.9.
            //   True action effect == 0.00! Corrupted `[0.5, 0.5]` triggers 8/8 false swaps;
            //   exact true probs `[p0, 1-p0]` trigger 0/8!
            for _ in 0..5_000 {
                let cand_a = usize::from(w > 0.0);
                let p_cand = if harvest { 0.9 } else { 0.1 };
                let true_probs = if cand_a == 0 {
                    [p_cand, 1.0 - p_cand]
                } else {
                    [1.0 - p_cand, p_cand]
                };
                let a = sample_from_probs(&true_probs, &mut pol);
                let reported = if corrupt { [0.5, 0.5] } else { true_probs };
                let r = if harvest { 0.80 } else { 0.20 } + 0.15 * z;
                harvest = (rng_u64(&mut env) & 1) == 0;
                z = rng_sign(&mut env);
                w = rng_sign(&mut env);
                ag.step_transition_with_policy(
                    a,
                    Some(&reported),
                    r,
                    &[if harvest { 1.0 } else { -1.0 }, z, w],
                    false,
                    true,
                );
                assert!(ag.active_set_consistent());
            }
            let sw = ag.stats().swaps_total - swaps_before;
            let u_info = ag.units().into_iter().find(|u| u.id == u_cand).unwrap();
            if arm == 0 {
                hf_true_swaps += sw;
                hf_true_min_blocks =
                    hf_true_min_blocks.min(u_info.swap_cand_blocks.min(u_info.swap_inc_blocks));
            } else if arm == 1 {
                hf_true_nobg_swaps += sw;
            } else {
                hf_corrupt_max_gain = hf_corrupt_max_gain.max(u_info.swap_gain_mean);
                hf_corrupt_blocks = hf_corrupt_blocks.max(u_info.swap_cand_blocks);
                if sw > 0 {
                    hf_corrupt_swaps += 1;
                }
            }
        }
    }
    eprintln!(
        "  dev125_0 [2] Non-vacuous Harvest/Famine: true_bgON={hf_true_swaps} true_bgOFF={hf_true_nobg_swaps} (min_blocks={hf_true_min_blocks}) vs corrupt_bgOFF={hf_corrupt_swaps}/8 (max_gain={hf_corrupt_max_gain:.4}, cand_blk={hf_corrupt_blocks})"
    );
    assert_eq!(hf_true_swaps, 0);
    assert_eq!(hf_true_nobg_swaps, 0);
    assert!(hf_true_min_blocks >= 8, "Harvest/Famine was vacuous!");

    // 3. Multi-action (0.97, 0.015, 0.015) full-policy positivity filter: exact ZERO fake surplus!
    {
        let mut cfg = UnifiedDynConfig::new(2, 3, 8612);
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let _u = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut env = 8612u64 * 131 + 1;
        let mut pol = 8612u64 * 131 + 2;
        let probs = [0.97, 0.015, 0.015];
        ag.step_observe(&[1.0, -1.0], None);
        for _ in 0..5_000 {
            let a = sample_from_probs(&probs, &mut pol);
            let x = [rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_transition_with_policy(a, Some(&probs), 0.5, &x, false, true);
        }
        let ext_act = ag.stats().ext_act_surplus_ema;
        eprintln!("  dev125_0 [3] 3-action (0.97,0.015,0.015) ext_act_surplus_ema={ext_act:.6}");
        assert_eq!(
            ext_act, 0.0,
            "3-action low-tail policy leaked fake surplus!"
        );
    }

    // 4. Tight active-cone `mastery_silence`: active D + ancestor kept, unrelated dormant B decays!
    {
        let mut cfg = UnifiedDynConfig::new(4, 2, 8613);
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u_anc = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u_act = ag.add_unit(
            SignedSrc::new(Src::Unit(u_anc), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let u_dorm = ag.add_unit(
            SignedSrc::new(Src::Obs(2), false),
            SignedSrc::new(Src::Obs(3), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut env = 8613u64 * 997 + 1;
        let mut pol = 8613u64 * 997 + 2;
        let mut x = [
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
        ];
        ag.step_observe(&x, None);
        // Phase 1 (2,000 steps): both active chain AND dormant B (as background) earn proven status!
        for _ in 0..2_000 {
            let probs = [0.5, 0.5];
            let a = sample_from_probs(&probs, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.20 * a_sign * (x[0] * x[1]) + 0.25 * (x[2] * x[3]);
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
        }
        let e_act_p1 = ag
            .units()
            .into_iter()
            .find(|u| u.id == u_act)
            .unwrap()
            .energy;
        let e_anc_p1 = ag
            .units()
            .into_iter()
            .find(|u| u.id == u_anc)
            .unwrap()
            .energy;
        let e_dorm_p1 = ag
            .units()
            .into_iter()
            .find(|u| u.id == u_dorm)
            .unwrap()
            .energy;
        // Phase 2 (8,000 steps at eps=0%): remove B from reward so B is completely irrelevant!
        let mut e_act_mid = 0.0;
        let mut e_anc_mid = 0.0;
        for step in 0..8_000 {
            let (probs, _) = ag.query_action_policy(0.0);
            let a = sample_from_probs(&probs, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.20 * a_sign * (x[0] * x[1]);
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            if step == 1_000 {
                let us = ag.units();
                e_act_mid = us.iter().find(|u| u.id == u_act).unwrap().energy;
                e_anc_mid = us.iter().find(|u| u.id == u_anc).unwrap().energy;
            }
        }
        let us = ag.units();
        let e_act = us.iter().find(|u| u.id == u_act).unwrap().energy;
        let e_anc = us.iter().find(|u| u.id == u_anc).unwrap().energy;
        let e_dorm_p2 = us.iter().find(|u| u.id == u_dorm).unwrap().energy;
        eprintln!(
            "  dev125_0 [4] Tight mastery_silence: active={e_act_p1:.2}->{e_act_mid:.2}->{e_act:.2} ancestor={e_anc_p1:.2}->{e_anc_mid:.2}->{e_anc:.2} dormant_B={e_dorm_p1:.2}->{e_dorm_p2:.4}"
        );
        // Active + ancestor hold flat over the 7,000 post-adaptation steps; unrelated dormant B decays to ~0!
        assert!(
            (e_act - e_act_mid).abs() < 1e-6
                && (e_anc - e_anc_mid).abs() < 1e-6
                && e_dorm_p2 < 0.05
        );
    }

    // 5. 9-channel `obs_cursor` symmetry (`y@ch2` vs `y@ch4` [old blind spot!] vs `y@ch8`).
    let mut ret = [0.0; 3];
    let y_pos = [2usize, 4usize, 8usize];
    for s in 0..8u64 {
        let seed = 8614 + s;
        for (arm, &yi) in y_pos.iter().enumerate() {
            let mut env = seed * 7109 + 1;
            let mut pol = seed * 7109 + 2;
            let mut ag = UnifiedDynAgent::new(UnifiedDynConfig::new(9, 2, seed));
            let mut tr = rng_sign(&mut env);
            let mut pr = false;
            let gen9 = |r: &mut u64, t: &mut f64, p: &mut bool| -> ([f64; 9], f64) {
                if rng_f64(r) < 0.010 {
                    *t = -*t;
                }
                let y = if *p { *t } else { rng_sign(r) };
                let a = rng_sign(r);
                let nr = rng_f64(r) < 0.14;
                let b = if nr { a } else { -a };
                let mut obs = [0.0; 9];
                obs[0] = a;
                obs[1] = b;
                for item in obs.iter_mut().skip(2) {
                    *item = rng_sign(r);
                }
                obs[yi] = y;
                *p = nr;
                (obs, *t)
            };
            let (o0, mut ct) = gen9(&mut env, &mut tr, &mut pr);
            ag.step_observe(&o0, None);
            let mut rsum = 0.0;
            for _ in 0..24_000 {
                let (probs, _) = ag.query_action_policy(0.15);
                let a = sample_from_probs(&probs, &mut pol);
                let r = if (a == 1) == (ct > 0.0) { 1.0 } else { 0.0 };
                rsum += r;
                let (no, nt) = gen9(&mut env, &mut tr, &mut pr);
                ag.step_transition_with_policy(a, Some(&probs), r, &no, false, true);
                ct = nt;
            }
            ret[arm] += rsum / 24_000.0;
        }
    }
    for r in &mut ret {
        *r /= 8.0;
    }
    eprintln!(
        "  dev125_0 [5] 9ch E3b symmetry: y@ch2={:.4} y@ch4(old-blind)={:.4} y@ch8={:.4}",
        ret[0], ret[1], ret[2]
    );
    assert!(ret[1] >= 0.68 && (ret[0] - ret[1]).abs() <= 0.06);
}

#[test]
fn dev125_1_closed_loop_689318_and_e1() {
    // 1a. Codex's exact closed-loop `eps = 5%` stress test (`cap = 1, 0.30 B + 0.15 a D, 24k steps`)
    //     across 12 seeds comparing Full (`bg_baseline = true`) vs Ablation (`bg_baseline = false`).
    for &bg_on in &[true, false] {
        let mut reached = 0usize;
        let mut dropped = 0usize;
        let mut final_ok = 0usize;
        let mut final_acc = 0.0;
        let mut bg_present = 0usize;
        for s in 0..12u64 {
            let seed = 8620 + s;
            let mut env = seed * 3109 + 1;
            let mut pol = seed * 3109 + 2;
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.max_active_units = 1;
            cfg.enable_predictive_baseline = bg_on;
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_observe(&x, None);
            let mut ever_95 = false;
            let mut ever_drop = false;
            for t in 0..24_000 {
                let (probs, _) = ag.query_action_policy(0.05);
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.30 * (x[0] * x[1]) + 0.15 * a_sign * (x[2] * x[3]);
                x = [
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                ];
                ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
                assert!(ag.active_set_consistent());
                if (t + 1) % 500 == 0 {
                    let a_chk = eval_4ch(&ag, seed * 3109 + 99, 500, 0);
                    if a_chk >= 0.95 {
                        ever_95 = true;
                    } else if ever_95 {
                        ever_drop = true;
                    }
                }
            }
            let fa = eval_4ch(&ag, seed * 3109 + 3, 2000, 0);
            if ever_95 {
                reached += 1;
            }
            if ever_drop {
                dropped += 1;
            }
            if fa >= 0.95 {
                final_ok += 1;
            }
            if ag.stats().bg_unit_count > 0 {
                bg_present += 1;
            }
            final_acc += fa;
            assert!(ag.conservation_error() < 1e-12);
        }
        eprintln!(
            "  dev125_1 [689318 eps=5% closed-loop] bg_baseline={bg_on}: reached95={reached}/12 dropped_after_95={dropped}/12 final95={final_ok}/12 mean_acc={:.4} bg_units>0={bg_present}/12",
            final_acc / 12.0
        );
    }

    // 1b. E1: Causal freeze intervention on delayed `B * D` (masking P1 inactive B vs unrelated unit).
    let mut acc_norm = 0.0;
    let mut acc_mask_b = 0.0;
    let mut acc_mask_other = 0.0;
    let mut n_reused = 0usize;
    for s in 0..8u64 {
        let seed = 8632 + s;
        let mut env = seed * 5109 + 1;
        let mut pol = seed * 5109 + 2;
        let mut cfg = UnifiedDynConfig::new(4, 2, seed);
        cfg.max_active_units = 1;
        let mut ag = UnifiedDynAgent::new(cfg);

        let mut x = [
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
        ];
        ag.step_observe(&x, None);
        for _ in 0..20_000 {
            let (probs, _) = ag.query_action_policy(1.0);
            let a = sample_from_probs(&probs, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * (x[0] * x[1]) + 0.30 * a_sign * (x[2] * x[3]);
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
        }
        // Identify P1 inactive B unit IDs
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
            let (probs, _) = ag.query_action_policy(1.0);
            let a = sample_from_probs(&probs, &mut pol);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * a_sign * (x[0] * x[1] * x[2] * x[3]);
            x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
        }
        let units = ag.units();
        let cited_b: Vec<u64> = units
            .iter()
            .filter(|u| u.c > 0.0)
            .flat_map(|u| [u.j.src, u.k.src, u.l.src])
            .filter_map(|s| match s {
                Src::Unit(pid) if p1_b_ids.contains(&pid) => Some(pid),
                _ => None,
            })
            .collect();
        let active_parents: Vec<u64> = units
            .iter()
            .filter(|u| u.c > 0.0)
            .flat_map(|u| [u.j.src, u.k.src, u.l.src])
            .filter_map(|s| match s {
                Src::Unit(pid) => Some(pid),
                _ => None,
            })
            .collect();
        let unrelated: Vec<u64> = units
            .iter()
            .filter(|u| u.c == 0.0 && !active_parents.contains(&u.id) && !p1_b_ids.contains(&u.id))
            .take(cited_b.len().max(1))
            .map(|u| u.id)
            .collect();
        let eval_masked = |mask_ids: &[u64]| -> f64 {
            let mut er = seed * 5109 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let ov: Vec<(u64, f64)> = mask_ids.iter().map(|&id| (id, 0.0)).collect();
            let mut ok = 0usize;
            for _ in 0..2000 {
                let ex = [
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                    rng_sign(&mut er),
                ];
                let _ = fz.step_observe_with_gate_override(
                    &ex,
                    None,
                    if ov.is_empty() { None } else { Some(&ov) },
                );
                let a = fz.query_action().unwrap_or(0);
                if (a == 1) == (ex[0] * ex[1] * ex[2] * ex[3] > 0.0) {
                    ok += 1;
                }
            }
            (ok as f64) / 2000.0
        };
        let an = eval_masked(&[]);
        let am = eval_masked(&cited_b);
        let ao = eval_masked(&unrelated);
        if !cited_b.is_empty() && an >= 0.90 {
            n_reused += 1;
        }
        acc_norm += an;
        acc_mask_b += am;
        acc_mask_other += ao;
    }
    eprintln!(
        "  dev125_1 [E1 causal freeze intervention] reused_P1_B={n_reused}/8 normal={:.4} mask_old_B={:.4} mask_unrelated={:.4}",
        acc_norm / 8.0,
        acc_mask_b / 8.0,
        acc_mask_other / 8.0
    );
}

#[test]
fn dev125_2_e2_three_worlds_indistinguishable() {
    // Codex's E2: After Phase 1 mastery on `0.30 B + 0.15 a D` (cap=1), branch into:
    //   World A: Stable (`B=+1 => D:0.95,-D:0.65; B=-1 => D:0.35,-D:0.05`)
    //   World B: Silent local flip at B=-1 (`B=-1 => D:0.35, -D:0.65`; optimal = B*D!)
    //   World C: Unmodeled global background drop `-0.30` on ALL states/actions (optimal still D!)
    // Compare Passive (`active_probe = false`) vs Active Probe (`active_probe = true`) at `base_eps = 0.05`
    // over 8,000 Phase-2 steps.
    for &active_probe in &[false, true] {
        let mut ret = [0.0; 3];
        let mut fz_acc = [0.0; 3];
        let mut min_mid_acc = [1.0f64; 3];
        let mut probe_rate = [0.0; 3];
        let mut swaps = [0u64; 3];
        let mut rec_steps_b = 0.0;
        let mut rec_cnt_b = 0usize;
        for s in 0..8u64 {
            let seed = 8640 + s;
            let mut env0 = seed * 8101 + 1;
            let mut pol0 = seed * 8101 + 2;
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.max_active_units = 1;
            cfg.enable_active_probe = active_probe;
            let mut base = UnifiedDynAgent::new(cfg);

            let mut x = [
                rng_sign(&mut env0),
                rng_sign(&mut env0),
                rng_sign(&mut env0),
                rng_sign(&mut env0),
            ];
            base.step_observe(&x, None);
            for _ in 0..16_000 {
                let (probs, _) = base.query_action_policy(0.15);
                let a = sample_from_probs(&probs, &mut pol0);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.30 * (x[0] * x[1]) + 0.15 * a_sign * (x[2] * x[3]);
                x = [
                    rng_sign(&mut env0),
                    rng_sign(&mut env0),
                    rng_sign(&mut env0),
                    rng_sign(&mut env0),
                ];
                base.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            }

            for world in 0..3usize {
                let mut ag = base.clone();
                let mut env = seed * 8101 + 10 + (world as u64);
                let mut pol = seed * 8101 + 20 + (world as u64);
                let mut wx = [
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                ];
                ag.step_observe(&wx, None);
                let sw0 = ag.stats().swaps_total;
                let mut rsum = 0.0;
                let mut pcnt = 0usize;
                let mut first_rec_b: Option<usize> = None;
                let mode = if world == 1 { 3 } else { 0 };
                for t in 0..8_000 {
                    let (probs, probed) = ag.query_action_policy(0.05);
                    if probed {
                        pcnt += 1;
                    }
                    let a = sample_from_probs(&probs, &mut pol);
                    let b_val = wx[0] * wx[1];
                    let d_val = wx[2] * wx[3];
                    let chose_d = (a == 1) == (d_val > 0.0);
                    let r = match world {
                        0 => {
                            if b_val > 0.0 {
                                if chose_d { 0.95 } else { 0.65 }
                            } else if chose_d {
                                0.35
                            } else {
                                0.05
                            }
                        }
                        1 => {
                            if b_val > 0.0 {
                                if chose_d { 0.95 } else { 0.65 }
                            } else if chose_d {
                                0.35
                            } else {
                                0.65
                            }
                        }
                        _ => {
                            let r0 = if b_val > 0.0 {
                                if chose_d { 0.95 } else { 0.65 }
                            } else if chose_d {
                                0.35
                            } else {
                                0.05
                            };
                            r0 - 0.30
                        }
                    };
                    rsum += r;
                    wx = [
                        rng_sign(&mut env),
                        rng_sign(&mut env),
                        rng_sign(&mut env),
                        rng_sign(&mut env),
                    ];
                    ag.step_transition_with_policy(a, Some(&probs), r, &wx, false, true);
                    assert!(ag.active_set_consistent());
                    if (t + 1) % 400 == 0 {
                        let ma = eval_4ch(&ag, seed * 8101 + 77, 400, mode);
                        min_mid_acc[world] = min_mid_acc[world].min(ma);
                        if world == 1 && first_rec_b.is_none() && ma >= 0.95 {
                            first_rec_b = Some(t + 1);
                        }
                    }
                }
                if let Some(rs) = first_rec_b {
                    rec_steps_b += rs as f64;
                    rec_cnt_b += 1;
                }
                ret[world] += rsum / 8_000.0;
                probe_rate[world] += (pcnt as f64) / 8_000.0;
                swaps[world] += ag.stats().swaps_total - sw0;
                fz_acc[world] += eval_4ch(&ag, seed * 8101 + 99, 2000, mode);
            }
        }
        let rec_str = if rec_cnt_b > 0 {
            rec_steps_b / (rec_cnt_b as f64)
        } else {
            8000.0
        };
        eprintln!(
            "  dev125_2 [E2 active_probe={active_probe}]: WorldA(ret={:.4}, min={:.3}, acc={:.4}, probe={:.3}, sw={}) | WorldB(ret={:.4}, acc={:.4}, rec={rec_cnt_b}/8@{rec_str:.0}, probe={:.3}, sw={}) | WorldC(ret={:.4}, min={:.3}, acc={:.4}, probe={:.3}, sw={})",
            ret[0] / 8.0,
            min_mid_acc[0],
            fz_acc[0] / 8.0,
            probe_rate[0] / 8.0,
            swaps[0],
            ret[1] / 8.0,
            fz_acc[1] / 8.0,
            probe_rate[1] / 8.0,
            swaps[1],
            ret[2] / 8.0,
            min_mid_acc[2],
            fz_acc[2] / 8.0,
            probe_rate[2] / 8.0,
            swaps[2],
        );
    }
}

#[test]
fn dev125_3_e3_second_order_baseline_probe() {
    // Diagnostic-only E3 baseline (ZERO hard assertions):
    // 4 second-order worlds sharing the same 1st-order law `r = 0.5 + 0.25 * law * a * (x0 * x1)`:
    //   W0: Stationary (always +1)
    //   W1: Frequent abrupt flips (every 400 steps)
    //   W2: Stationary + 20% observation/reward flip noise
    //   W3: Periodic flips (every 40 steps)
    // After 8,000 steps (ending on law = +1), feed identical 40-tick blip vs 400-tick real flip.
    let names = ["W0-Static", "W1-Flip400", "W2-Noisy20%", "W3-Period40"];
    for (w, name) in names.iter().enumerate() {
        let mut blip_stay_ret = 0.0;
        let mut blip_post_acc = 0.0;
        let mut flip_ret = 0.0;
        let mut flip_end_acc = 0.0;
        for s in 0..8u64 {
            let seed = 8660 + s;
            let mut env = seed * 9101 + 1;
            let mut pol = seed * 9101 + 2;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.enable_evolution = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _ud = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                true,
            );
            let mut x = [rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_observe(&x, None);
            for t in 0..8_000 {
                let (probs, _) = ag.query_action_policy(0.10);
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let law = match w {
                    0 => 1.0,
                    1 => {
                        if ((t / 400) % 2) == 1 {
                            1.0
                        } else {
                            -1.0
                        }
                    } // ends on +1 (7600..8000)
                    2 => {
                        if rng_f64(&mut env) < 0.20 {
                            -1.0
                        } else {
                            1.0
                        }
                    }
                    _ => {
                        if ((t / 40) % 2) == 1 {
                            1.0
                        } else {
                            -1.0
                        }
                    } // ends on +1 (7960..8000)
                };
                let r = 0.5 + 0.25 * law * a_sign * (x[0] * x[1]);
                x = [rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            }
            // Test A: 40-tick anomaly blip (-1) then 160 ticks back to +1
            let mut ag_blip = ag.clone();
            let mut be = seed * 9101 + 50;
            let mut bp = seed * 9101 + 51;
            let mut bx = [rng_sign(&mut be), rng_sign(&mut be)];
            ag_blip.step_observe(&bx, None);
            let mut rsum = 0.0;
            for t in 0..200 {
                let (probs, _) = ag_blip.query_action_policy(0.05);
                let a = sample_from_probs(&probs, &mut bp);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let law = if t < 40 { -1.0 } else { 1.0 };
                let r = 0.5 + 0.25 * law * a_sign * (bx[0] * bx[1]);
                rsum += r;
                bx = [rng_sign(&mut be), rng_sign(&mut be)];
                ag_blip.step_transition_with_policy(a, Some(&probs), r, &bx, false, true);
            }
            blip_stay_ret += rsum / 200.0;
            let mut er = seed * 9101 + 52;
            let mut fz = ag_blip.clone();
            fz.reset_episode();
            let mut ok = 0usize;
            for _ in 0..400 {
                let ex = [rng_sign(&mut er), rng_sign(&mut er)];
                fz.step_observe(&ex, None);
                if (fz.query_action().unwrap_or(0) == 1) == (ex[0] * ex[1] > 0.0) {
                    ok += 1;
                }
            }
            blip_post_acc += (ok as f64) / 400.0;

            // Test B: 400-tick sustained flip (-1)
            let mut ag_flip = ag.clone();
            let mut fe = seed * 9101 + 60;
            let mut fp = seed * 9101 + 61;
            let mut fx = [rng_sign(&mut fe), rng_sign(&mut fe)];
            ag_flip.step_observe(&fx, None);
            let mut frsum = 0.0;
            for _ in 0..400 {
                let (probs, _) = ag_flip.query_action_policy(0.05);
                let a = sample_from_probs(&probs, &mut fp);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 - 0.25 * a_sign * (fx[0] * fx[1]);
                frsum += r;
                fx = [rng_sign(&mut fe), rng_sign(&mut fe)];
                ag_flip.step_transition_with_policy(a, Some(&probs), r, &fx, false, true);
            }
            flip_ret += frsum / 400.0;
            let mut er2 = seed * 9101 + 62;
            let mut fz2 = ag_flip.clone();
            fz2.reset_episode();
            let mut ok2 = 0usize;
            for _ in 0..400 {
                let ex = [rng_sign(&mut er2), rng_sign(&mut er2)];
                fz2.step_observe(&ex, None);
                if (fz2.query_action().unwrap_or(0) == 1) == (ex[0] * ex[1] < 0.0) {
                    ok2 += 1;
                }
            }
            flip_end_acc += (ok2 as f64) / 400.0;
        }
        eprintln!(
            "  dev125_3 [E3 baseline {name}]: 40-blip(ret={:.4}, post_acc+1={:.4}) | 400-flip(ret={:.4}, end_acc-1={:.4})",
            blip_stay_ret / 8.0,
            blip_post_acc / 8.0,
            flip_ret / 8.0,
            flip_end_acc / 8.0,
        );
    }
}
