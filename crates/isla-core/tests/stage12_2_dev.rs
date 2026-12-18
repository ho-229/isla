//! Stage 12.2 development-only contract & diagnostic tests on strictly disjoint dev seeds (`8200..=8279`).
//! Confirmatory unseen seeds (`30500..=30523`) are never touched here.

use isla_core::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig, load_bytes, save_bytes};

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

fn select_eps(ag: &UnifiedDynAgent, eps: f64, act_dim: usize, pr: &mut u64) -> usize {
    if rng_f64(pr) < eps {
        (rng_u64(pr) as usize) % act_dim
    } else {
        ag.query_action()
            .unwrap_or_else(|| (rng_u64(pr) as usize) % act_dim)
    }
}

#[test]
fn dev122_0_invariants_algebra_and_full_trajectory_wn_silence() {
    // 1. Exact 2-step subtraction (a - b)/2 under substeps=1 (two observe ticks).
    let mut cfg = UnifiedDynConfig::new(2, 1, 8200);
    cfg.substeps = 1;
    cfg.enable_evolution = false;
    let mut ag = UnifiedDynAgent::new(cfg);
    let z = ag.add_unit(
        SignedSrc::new(Src::ConstOne, true),
        SignedSrc::ONE,
        SignedSrc::new(Src::Obs(1), false),
        1.0,
        true,
    );
    let x = ag.add_unit(
        SignedSrc::new(Src::Unit(z), false),
        SignedSrc::ONE,
        SignedSrc::new(Src::Obs(0), false),
        1.0,
        true,
    );
    let mut max_err = 0.0f64;
    for ia in -10..=10 {
        let a = (ia as f64) / 10.0;
        for ib in -10..=10 {
            let b = (ib as f64) / 10.0;
            ag.set_unit_state(x, -1.0);
            ag.set_unit_state(z, 1.0);
            ag.step_observe(&[a, b], None);
            ag.step_observe(&[0.0, 0.0], None);
            max_err = max_err.max((ag.unit_state(x).unwrap() - 0.5 * (a - b)).abs());
        }
    }
    assert!(max_err < 1e-14, "2-step sub err={max_err:e}");

    // 2. Active directed 3-cycle conservation + read-only query + frozen model_bytes + checkpoint parity.
    let mut ccfg = UnifiedDynConfig::new(1, 2, 8201);
    ccfg.enable_evolution = false;
    let mut cyc = UnifiedDynAgent::new(ccfg);
    let u1 = cyc.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::new(Src::Unit(3), false),
        1.0,
        true,
    );
    let u2 = cyc.add_unit(
        SignedSrc::new(Src::Unit(u1), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        0.5,
        true,
    );
    let u3 = cyc.add_unit(
        SignedSrc::new(Src::Unit(u2), false),
        SignedSrc::new(Src::Unit(u2), false),
        SignedSrc::ONE,
        0.5,
        true,
    );
    assert_eq!((u1, u2, u3), (1, 2, 3));
    let mut rng = 8202u64;
    let mut y = 1.0;
    cyc.step_observe(&[y], None);
    for _ in 0..800 {
        let a = (rng_u64(&mut rng) % 2) as usize;
        let yn = if rng_f64(&mut rng) < 0.85 { y } else { -y };
        let r = if (a == 1) == (yn > 0.0) { 1.0 } else { 0.0 };
        cyc.step_transition(a, r, &[yn], false, true);
        y = yn;
    }
    assert_eq!(cyc.dangling_ref_count(), 0);
    assert!(
        cyc.stats().ext_injected_total > 1.0
            && cyc.units().iter().all(|u| u.trophic_in_total > 0.0)
            && cyc.conservation_error() < 1e-11
    );
    let before = save_bytes(&cyc).unwrap();
    let _ = cyc.query_action();
    let _ = cyc.query_q_values();
    let _ = cyc.units();
    let _ = cyc.stats();
    assert_eq!(before, save_bytes(&cyc).unwrap());
    let mb = cyc.model_bytes().unwrap();
    let mut fz = cyc.clone();
    for _ in 0..40 {
        let yn = rng_sign(&mut rng);
        fz.step_transition(0, 1.0, &[yn], false, false);
    }
    assert_eq!(mb, fz.model_bytes().unwrap());
    let mut copy: UnifiedDynAgent = load_bytes(&before).unwrap();
    for _ in 0..80 {
        let a = (rng_u64(&mut rng) % 2) as usize;
        let yn = rng_sign(&mut rng);
        let r = if (a == 1) == (yn > 0.0) { 1.0 } else { 0.0 };
        cyc.step_transition(a, r, &[yn], false, true);
        copy.step_transition(a, r, &[yn], false, true);
    }
    assert_eq!(save_bytes(&cyc).unwrap(), save_bytes(&copy).unwrap());

    // 3. Full-trajectory white-noise silence across 10 dev seeds (6,000 steps each):
    //    check `max_c_seen == 0.0` (not just end-of-run!).
    let mut silent = 0usize;
    for s in 0..10u64 {
        let seed = 8210 + s;
        let mut env = seed * 6007 + 1;
        let mut pol = seed * 6007 + 2;
        let mut wn = UnifiedDynAgent::new(UnifiedDynConfig::new(3, 3, seed));
        wn.step_observe(
            &[rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)],
            None,
        );
        for _ in 0..6_000 {
            let a = select_eps(&wn, 0.2, 3, &mut pol);
            let r = if (rng_u64(&mut env) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            wn.step_transition(
                a,
                r,
                &[rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)],
                false,
                true,
            );
            assert_eq!(wn.dangling_ref_count(), 0);
        }
        let st = wn.stats();
        assert!(wn.conservation_error() < 1e-11);
        if st.max_c_seen == 0.0 && st.active_steps_total == 0 && st.ext_injected_total <= 1e-12 {
            silent += 1;
        } else {
            eprintln!(
                "  WN seed={seed} spiked: max_c_seen={:.3} active_steps={} inj={:.3}",
                st.max_c_seen, st.active_steps_total, st.ext_injected_total
            );
        }
    }
    eprintln!("  dev122_0 full-trajectory WN silent={silent}/10");
    assert!(silent >= 9, "WN full-trajectory silent={silent}/10");
}

#[test]
fn dev122_1_four_bit_abcd_residual_vs_shuffled_and_trophic() {
    let run_arm = |seed: u64, res_nom: bool, shuf_res: bool, trophic: bool| -> (f64, usize) {
        let mut env = seed * 7001 + 1;
        let mut pol = seed * 7001 + 2;
        let mut cfg = UnifiedDynConfig::new(4, 2, seed);
        cfg.enable_residual_nomination = res_nom;
        cfg.shuffle_nomination_residual = shuf_res;
        cfg.enable_trophic_credit = trophic;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut cur = [
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
        ];
        ag.step_observe(&cur, None);
        for _ in 0..24_000 {
            let a = select_eps(&ag, 0.25, 2, &mut pol);
            let r = if (a == 1) == (cur[0] * cur[1] * cur[2] * cur[3] > 0.0) {
                1.0
            } else {
                0.0
            };
            cur = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition(a, r, &cur, false, true);
            assert_eq!(ag.dangling_ref_count(), 0);
        }
        assert!(ag.conservation_error() < 1e-10);
        let mut er = seed * 7001 + 3;
        let mut fz = ag.clone();
        fz.reset_episode();
        let mut ec = [
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
        ];
        fz.step_observe(&ec, None);
        let mut ok = 0usize;
        for _ in 0..2000 {
            let a = fz.query_action().unwrap_or(0);
            if (a == 1) == (ec[0] * ec[1] * ec[2] * ec[3] > 0.0) {
                ok += 1;
            }
            ec = [
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            fz.step_transition(a, 0.0, &ec, false, false);
        }
        let fed_zero_c = ag
            .units()
            .iter()
            .filter(|u| u.c == 0.0 && u.trophic_in_total > 1.0)
            .count();
        (ok as f64 / 2000.0, fed_zero_c)
    };

    let mut real_sum = 0.0;
    let mut real_sol = 0usize;
    let mut shuf_sum = 0.0;
    let mut off_sum = 0.0;
    let mut fed_seeds = 0usize;
    for s in 0..8u64 {
        let seed = 8220 + s;
        let (a_real, fed) = run_arm(seed, true, false, true);
        let (a_shuf, _) = run_arm(seed, true, true, true);
        let (a_off, _) = run_arm(seed, true, false, false);
        real_sum += a_real;
        shuf_sum += a_shuf;
        off_sum += a_off;
        if a_real >= 0.90 {
            real_sol += 1;
        }
        if fed >= 1 {
            fed_seeds += 1;
        }
    }
    eprintln!(
        "  dev122_1 4-bit abcd (empty pool, ZERO DyadProbe): real={:.4} (sol={real_sol}/8, zero_c_fed={fed_seeds}/8) shuf_res={:.4} trophic_off={:.4}",
        real_sum / 8.0,
        shuf_sum / 8.0,
        off_sum / 8.0
    );
    assert!(
        real_sum / 8.0 > shuf_sum / 8.0 + 0.10 && real_sum / 8.0 > off_sum / 8.0 + 0.10,
        "4-bit abcd did not beat controls"
    );
}

#[test]
fn dev122_2_same_unit_id_dormant_reawakening() {
    let run_arm = |retain: bool| -> (f64, usize, f64, usize) {
        let mut reawakened_seeds = 0usize;
        let mut p1_sum = 0.0;
        let mut p2_zero = 0usize;
        let mut p3_fast_sum = 0.0;
        for s in 0..6u64 {
            let seed = 8230 + s;
            let mut env = seed * 3331 + 1;
            let mut pol = seed * 3331 + 2;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.enable_gating = false;
            cfg.enable_dormant_retention = retain;
            let mut ag = UnifiedDynAgent::new(cfg);

            let eval_e2 = |m: &UnifiedDynAgent, es: u64| {
                let mut er = es;
                let mut fz = m.clone();
                fz.reset_episode();
                let mut cp = rng_sign(&mut er);
                let mut cc = rng_sign(&mut er);
                let mut yc = rng_sign(&mut er);
                fz.step_observe(&[cc, yc], None);
                let mut ok = 0usize;
                for _ in 0..1500 {
                    let a = fz.query_action().unwrap_or(0);
                    if (a == 1) == (yc * cp > 0.0) {
                        ok += 1;
                    }
                    cp = cc;
                    cc = rng_sign(&mut er);
                    yc = rng_sign(&mut er);
                    fz.step_transition(a, 0.0, &[cc, yc], false, false);
                }
                ok as f64 / 1500.0
            };

            let mut cp = rng_sign(&mut env);
            let mut cc = rng_sign(&mut env);
            let mut yc = rng_sign(&mut env);
            ag.step_observe(&[cc, yc], None);
            for _ in 0..16_000 {
                let a = select_eps(&ag, 0.25, 2, &mut pol);
                let r = if (a == 1) == (yc * cp > 0.0) {
                    1.0
                } else {
                    0.0
                };
                cp = cc;
                cc = rng_sign(&mut env);
                yc = rng_sign(&mut env);
                ag.step_transition(a, r, &[cc, yc], false, true);
            }
            let a1 = eval_e2(&ag, seed * 3331 + 3);
            let p1_active_ids: Vec<u64> = ag
                .units()
                .into_iter()
                .filter(|u| u.c > 0.0)
                .map(|u| u.id)
                .collect();

            for _ in 0..6_000 {
                let a = select_eps(&ag, 0.25, 2, &mut pol);
                let r = if (rng_u64(&mut env) & 1) == 0 {
                    1.0
                } else {
                    0.0
                };
                cp = cc;
                cc = rng_sign(&mut env);
                yc = rng_sign(&mut env);
                ag.step_transition(a, r, &[cc, yc], false, true);
            }
            let p2_max_c = ag.stats().max_c_now;
            let survived_p2: Vec<u64> = ag
                .units()
                .into_iter()
                .filter(|u| p1_active_ids.contains(&u.id))
                .map(|u| u.id)
                .collect();

            for _ in 0..2_000 {
                let a = select_eps(&ag, 0.25, 2, &mut pol);
                let r = if (a == 1) == (yc * cp > 0.0) {
                    1.0
                } else {
                    0.0
                };
                cp = cc;
                cc = rng_sign(&mut env);
                yc = rng_sign(&mut env);
                ag.step_transition(a, r, &[cc, yc], false, true);
            }
            let a3 = eval_e2(&ag, seed * 3331 + 4);
            let reawakened: usize = ag
                .units()
                .into_iter()
                .filter(|u| u.c > 0.0 && survived_p2.contains(&u.id))
                .count();
            assert_eq!(ag.dangling_ref_count(), 0);
            assert!(ag.conservation_error() < 1e-10);
            p1_sum += a1;
            if p2_max_c == 0.0 {
                p2_zero += 1;
            }
            p3_fast_sum += a3;
            if a1 >= 0.90 && p2_max_c == 0.0 && a3 >= 0.90 && reawakened >= 1 {
                reawakened_seeds += 1;
            }
        }
        (p1_sum / 6.0, p2_zero, p3_fast_sum / 6.0, reawakened_seeds)
    };
    let (p1_on, p2_on, p3_on, rew_on) = run_arm(true);
    let (p1_off, p2_off, p3_off, rew_off) = run_arm(false);
    eprintln!(
        "  dev122_2 dormant ON : p1={p1_on:.3} p2_zero={p2_on}/6 p3_2k={p3_on:.3} same_id={rew_on}/6"
    );
    eprintln!(
        "  dev122_2 dormant OFF: p1={p1_off:.3} p2_zero={p2_off}/6 p3_2k={p3_off:.3} same_id={rew_off}/6"
    );
    assert!(
        rew_on >= 4 && rew_on > rew_off,
        "dormant ON={rew_on}/6 OFF={rew_off}/6"
    );
}

#[test]
fn dev122_3_s2_voi_pause_and_world_i_dueling_advantage() {
    // 1. S2-E0 VoI Pause with strictly linear readout (ZERO Prod(a,b), ZERO SmallRls)
    let mut s2_sum = 0.0;
    for s in 0..4u64 {
        let seed = 8240 + s;
        let mut env = seed * 5003 + 1;
        let mut pol = seed * 5003 + 2;
        let mut cfg = UnifiedDynConfig::new(2, 4, seed);
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        // u = e0, u_lag = u (holds e0 across K=2), m = (x2 * u_lag) gated by Act(3), q = Act(3)
        let u = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let ulag = ag.add_unit(
            SignedSrc::new(Src::Unit(u), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let _m = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::new(Src::Unit(ulag), false),
            SignedSrc::new(Src::Act(3), false),
            1.0,
            true,
        );
        let q = ag.add_unit(
            SignedSrc::new(Src::Act(3), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        // Purely inside-graph tick-1 indicator `t1 = q * q` (0 at tick 0, 1 at tick 1) —
        // replaces the quadratic readout shortcut with an ordinary unit!
        let _t1 = ag.add_unit(
            SignedSrc::new(Src::Unit(q), false),
            SignedSrc::new(Src::Unit(q), false),
            SignedSrc::ONE,
            1.0,
            true,
        );
        for _ in 0..8_000 {
            let cfg_b = (rng_u64(&mut env) & 1) == 1;
            let (rho, alpha) = if !cfg_b { (0.8, 0.2) } else { (0.2, 0.8) };
            let e0 = rng_sign(&mut env);
            ag.reset_episode();
            ag.step_observe(&[e0, 0.0], None);
            let a0 = select_eps(&ag, 0.45, 4, &mut pol);
            let (g0, r0) = if a0 == 3 { (0.0, -0.05) } else { (1.0, 0.0) };
            let u1 = rho * e0;
            let x1 = alpha * g0 * u1;
            let u2 = (1.0 - rho) * u1;
            let x2 = (1.0 - alpha) * x1 + alpha * u2;
            ag.step_transition(a0, r0, &[0.0, x2], false, true);
            let a1 = select_eps(&ag, 0.45, 4, &mut pol);
            let r1 = match a1 {
                0 => {
                    if !cfg_b {
                        1.0
                    } else {
                        0.0
                    }
                }
                1 => {
                    if cfg_b {
                        1.0
                    } else {
                        0.0
                    }
                }
                2 => 0.55,
                _ => -0.05,
            };
            ag.step_transition(a1, r1, &[0.0, 0.0], true, true);
        }
        let mut er = seed * 5003 + 3;
        let mut fz = ag.clone();
        let mut rsum = 0.0;
        for _ in 0..1000 {
            let cfg_b = (rng_u64(&mut er) & 1) == 1;
            let (rho, alpha) = if !cfg_b { (0.8, 0.2) } else { (0.2, 0.8) };
            let e0 = rng_sign(&mut er);
            fz.reset_episode();
            fz.step_observe(&[e0, 0.0], None);
            let a0 = fz.query_action().unwrap_or(0);
            let (g0, r0) = if a0 == 3 { (0.0, -0.05) } else { (1.0, 0.0) };
            let u1 = rho * e0;
            let x1 = alpha * g0 * u1;
            let u2 = (1.0 - rho) * u1;
            let x2 = (1.0 - alpha) * x1 + alpha * u2;
            fz.step_transition(a0, r0, &[0.0, x2], false, false);
            let a1 = fz.query_action().unwrap_or(0);
            let r1 = match a1 {
                0 => {
                    if !cfg_b {
                        1.0
                    } else {
                        0.0
                    }
                }
                1 => {
                    if cfg_b {
                        1.0
                    } else {
                        0.0
                    }
                }
                2 => 0.55,
                _ => -0.05,
            };
            fz.step_transition(a1, r1, &[0.0, 0.0], true, false);
            rsum += r0 + r1;
        }
        if s == 0 {
            let mut fz2 = ag.clone();
            fz2.reset_episode();
            fz2.step_observe(&[1.0, 0.0], None);
            eprintln!(
                "    S2 tick0 Q={:?} states={:?}",
                fz2.query_q_values(),
                fz2.units()
                    .iter()
                    .map(|u| (u.id, u.state))
                    .collect::<Vec<_>>()
            );
            let mut fza = fz2.clone();
            fza.step_transition(3, -0.05, &[0.0, 0.032], false, false);
            eprintln!(
                "    S2 tick1 WorldA(0.032) Q={:?} states={:?}",
                fza.query_q_values(),
                fza.units()
                    .iter()
                    .map(|u| (u.id, u.state))
                    .collect::<Vec<_>>()
            );
            let mut fzb = fz2.clone();
            fzb.step_transition(3, -0.05, &[0.0, 0.128], false, false);
            eprintln!(
                "    S2 tick1 WorldB(0.128) Q={:?} states={:?}",
                fzb.query_q_values(),
                fzb.units()
                    .iter()
                    .map(|u| (u.id, u.state))
                    .collect::<Vec<_>>()
            );
        }
        s2_sum += rsum / 1000.0;
    }
    eprintln!(
        "  dev122_3 S2-E0 linear VoI Pause mean_ret={:.4}",
        s2_sum / 4.0
    );
    assert!(
        s2_sum / 4.0 >= 0.92,
        "S2-E0 linear VoI failed: {:.4}",
        s2_sum / 4.0
    );

    // 1b. E3-E0 Unit-to-Unit Gated Plasticity (3-unit K=2 chain: u1=a*b -> u2=lag(u1) -> m=latch(y, gate=u2))
    let mut e3e0_real = 0.0;
    let mut e3e0_shuf = 0.0;
    let mut e3e0_off = 0.0;
    for s in 0..4u64 {
        let seed = 8244 + s;
        for arm in 0..3 {
            let mut env = seed * 5107 + 1;
            let mut pol = seed * 5107 + 2;
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.enable_evolution = false;
            cfg.enable_gating = arm != 2;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                true,
            );
            let u2 = ag.add_unit(
                SignedSrc::new(Src::Unit(u1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let m = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                SignedSrc::new(Src::Unit(u2), false),
                1.0,
                true,
            );
            let mut tr = rng_sign(&mut env);
            let mut pr = false;
            let mut gen_e3 = |r: &mut u64| -> ([f64; 3], f64) {
                if rng_f64(r) < 0.010 {
                    tr = -tr;
                }
                let y = if pr { tr } else { rng_sign(r) };
                let a = rng_sign(r);
                let nr = rng_f64(r) < 0.14;
                let b = if nr { a } else { -a };
                pr = nr;
                ([a, b, y], tr)
            };
            let (o0, mut ct) = gen_e3(&mut env);
            ag.step_observe(&o0, None);
            for _ in 0..6_000 {
                let a = select_eps(&ag, 1.0, 2, &mut pol);
                let r = if (a == 1) == (ct > 0.0) { 1.0 } else { 0.0 };
                let (no, nt) = gen_e3(&mut env);
                ag.step_transition(a, r, &no, false, true);
                ct = nt;
            }
            let mut er = seed * 5107 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut tr2 = rng_sign(&mut er);
            let mut pr2 = false;
            let mut eval_frames = Vec::with_capacity(4000);
            for _ in 0..4000 {
                if rng_f64(&mut er) < 0.010 {
                    tr2 = -tr2;
                }
                let y = if pr2 { tr2 } else { rng_sign(&mut er) };
                let a = rng_sign(&mut er);
                let nr = rng_f64(&mut er) < 0.14;
                let b = if nr { a } else { -a };
                pr2 = nr;
                eval_frames.push(([a, b, y], tr2));
            }
            let mut gates_log = Vec::with_capacity(4000);
            let mut ok = 0usize;
            if arm != 1 {
                for &(o, t) in &eval_frames {
                    let gs = fz.step_observe_with_gate_override(&o, None, None);
                    if let Some(&(_, gm)) = gs.iter().find(|(id, _)| *id == m) {
                        gates_log.push(gm);
                    }
                    if (fz.query_action().unwrap_or(0) == 1) == (t > 0.0) {
                        ok += 1;
                    }
                }
            } else {
                let mut fz_rec = ag.clone();
                fz_rec.reset_episode();
                for &(o, _) in &eval_frames {
                    let gs = fz_rec.step_observe_with_gate_override(&o, None, None);
                    let gm = gs.iter().find(|(id, _)| *id == m).map_or(0.0, |&(_, g)| g);
                    gates_log.push(gm);
                }
                let mut sr = seed * 5107 + 4;
                for i in (1..gates_log.len()).rev() {
                    let j = (rng_u64(&mut sr) as usize) % (i + 1);
                    gates_log.swap(i, j);
                }
                for (&(o, t), &gm) in eval_frames.iter().zip(gates_log.iter()) {
                    let _ = fz.step_observe_with_gate_override(&o, None, Some(&[(m, gm)]));
                    if (fz.query_action().unwrap_or(0) == 1) == (t > 0.0) {
                        ok += 1;
                    }
                }
            }
            let acc = (ok as f64) / 4000.0;
            match arm {
                0 => e3e0_real += acc,
                1 => e3e0_shuf += acc,
                _ => e3e0_off += acc,
            }
        }
    }
    eprintln!(
        "  dev122_3 E3-E0 unit-gated: real={:.4} shuf_gate={:.4} ungated={:.4}",
        e3e0_real / 4.0,
        e3e0_shuf / 4.0,
        e3e0_off / 4.0
    );
    assert!(
        e3e0_real / 4.0 >= 0.85
            && e3e0_real / 4.0 > e3e0_shuf / 4.0 + 0.25
            && e3e0_real / 4.0 > e3e0_off / 4.0 + 0.25
    );

    // 2. Codex's World I (0.8 action-independent hidden bit + 0.2 repeat-action bonus):
    //    test whether dueling V_hat + A_hat separates common 0.8 drift from 0.2 repeat bonus!
    let mut retain_both = 0usize;
    let mut total_pairs = 0usize;
    for s in 0..4u64 {
        let seed = 8250 + s;
        let mut env = seed * 9001 + 1;
        let mut pol = seed * 9001 + 2;
        let mut cfg = UnifiedDynConfig::new(3, 2, seed);
        cfg.observe_outcome = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut hidden = (rng_u64(&mut env) & 1) as usize;
        let mut last_a = 0usize;
        let obs0 = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
        ag.step_observe(&obs0, None);
        for t in 0..4096 {
            let a = if rng_f64(&mut pol) < 0.05 {
                (rng_u64(&mut pol) % 2) as usize
            } else {
                ag.query_action().unwrap_or(0)
            };
            let raw = if hidden == 0 { 0.8 } else { 0.0 };
            let bonus = if a == last_a { 0.2 } else { 0.0 };
            let r = raw + bonus;
            let nobs = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
            if t >= 3584 && (t - 3584) % 64 == 0 {
                let mut f0 = ag.clone();
                let mut f1 = ag.clone();
                let r0 = raw + if last_a == 0 { 0.2 } else { 0.0 };
                let r1 = raw + if last_a == 1 { 0.2 } else { 0.0 };
                f0.step_transition(0, r0, &nobs, false, true);
                f1.step_transition(1, r1, &nobs, false, true);
                let g0 = f0.query_action().unwrap_or(0);
                let g1 = f1.query_action().unwrap_or(0);
                total_pairs += 1;
                if g0 == 0 && g1 == 1 {
                    retain_both += 1;
                }
            }
            ag.step_transition(a, r, &nobs, false, true);
            last_a = a;
            if rng_f64(&mut env) < 0.01 {
                hidden ^= 1;
            }
        }
    }
    eprintln!(
        "  dev122_3 World I retention (diagnostic): {retain_both}/{total_pairs} ({:.1}%)",
        100.0 * (retain_both as f64) / (total_pairs as f64)
    );
}

#[test]
fn dev122_4_e3a_e3b_and_food_check_linear() {
    // 1. E3a Direct Cue (empty pool, gated vs ungated)
    let mut a_on = 0.0;
    let mut a_off = 0.0;
    let mut a_pass = 0usize;
    for s in 0..6u64 {
        let seed = 8260 + s;
        for arm in 0..2 {
            let mut env = seed * 4111 + 1;
            let mut pol = seed * 4111 + 2;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.enable_gating = arm == 0;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut tr = rng_sign(&mut env);
            let gen_a = |r: &mut u64, t: &mut f64| -> ([f64; 2], f64) {
                if rng_f64(r) < 0.010 {
                    *t = -*t;
                }
                let c = if rng_f64(r) < 0.08 { 1.0 } else { -1.0 };
                let y = if c > 0.0 { *t } else { rng_sign(r) };
                ([c, y], *t)
            };
            let (o0, mut ct) = gen_a(&mut env, &mut tr);
            ag.step_observe(&o0, None);
            for _ in 0..24_000 {
                let a = select_eps(&ag, 1.0, 2, &mut pol);
                let r = if (a == 1) == (ct > 0.0) { 1.0 } else { 0.0 };
                let (no, nt) = gen_a(&mut env, &mut tr);
                ag.step_transition(a, r, &no, false, true);
                ct = nt;
            }
            let mut er = seed * 4111 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut tr2 = rng_sign(&mut er);
            let mut ok = 0usize;
            for _ in 0..4000 {
                let (o, t) = gen_a(&mut er, &mut tr2);
                fz.step_observe(&o, None);
                if (fz.query_action().unwrap_or(0) == 1) == (t > 0.0) {
                    ok += 1;
                }
            }
            let acc = (ok as f64) / 4000.0;
            if arm == 0 {
                a_on += acc;
                if acc >= 0.75 {
                    a_pass += 1;
                }
            } else {
                a_off += acc;
            }
        }
    }
    eprintln!(
        "  dev122_4 E3a: gated={:.4} (>=0.75:{a_pass}/6) ungated={:.4}",
        a_on / 6.0,
        a_off / 6.0
    );

    // 2. E3b XOR Precursor (empty pool, gated vs ungated)
    let mut b_on = 0.0;
    let mut b_off = 0.0;
    let mut b_pass = 0usize;
    for s in 0..6u64 {
        let seed = 8270 + s;
        for arm in 0..2 {
            let mut env = seed * 4211 + 1;
            let mut pol = seed * 4211 + 2;
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.enable_gating = arm == 0;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut tr = rng_sign(&mut env);
            let mut pr = false;
            let gen_b = |r: &mut u64, t: &mut f64, p: &mut bool| -> ([f64; 3], f64) {
                if rng_f64(r) < 0.010 {
                    *t = -*t;
                }
                let y = if *p { *t } else { rng_sign(r) };
                let a = rng_sign(r);
                let nr = rng_f64(r) < 0.14;
                let b = if nr { a } else { -a };
                *p = nr;
                ([a, b, y], *t)
            };
            let (o0, mut ct) = gen_b(&mut env, &mut tr, &mut pr);
            ag.step_observe(&o0, None);
            for _ in 0..24_000 {
                let a = select_eps(&ag, 1.0, 2, &mut pol);
                let r = if (a == 1) == (ct > 0.0) { 1.0 } else { 0.0 };
                let (no, nt) = gen_b(&mut env, &mut tr, &mut pr);
                ag.step_transition(a, r, &no, false, true);
                ct = nt;
            }
            let mut er = seed * 4211 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut tr2 = rng_sign(&mut er);
            let mut epr = false;
            let mut ok = 0usize;
            for _ in 0..4000 {
                let (o, t) = gen_b(&mut er, &mut tr2, &mut epr);
                fz.step_observe(&o, None);
                if (fz.query_action().unwrap_or(0) == 1) == (t > 0.0) {
                    ok += 1;
                }
            }
            let acc = (ok as f64) / 4000.0;
            if arm == 0 {
                b_on += acc;
                if acc >= 0.75 {
                    b_pass += 1;
                }
            } else {
                b_off += acc;
            }
        }
    }
    eprintln!(
        "  dev122_4 E3b: gated={:.4} (>=0.75:{b_pass}/6) ungated={:.4}",
        b_on / 6.0,
        b_off / 6.0
    );
    assert!(
        a_on / 6.0 >= a_off / 6.0 + 0.15 && a_pass >= 3,
        "E3a failed: gated={:.4} pass={a_pass}/6 ungated={:.4}",
        a_on / 6.0,
        a_off / 6.0
    );

    // 3. Food+Check linear readout check (4 dev seeds, default vs fixed_alpha_one)
    let mut fc_def = 0.0;
    let mut fc_a1 = 0.0;
    for s in 0..4u64 {
        let seed = 8276 + s;
        for arm in 0..2 {
            let mut env = seed * 4327 + 1;
            let mut pol = seed * 4327 + 2;
            let mut cfg = UnifiedDynConfig::new(1, 3, seed);
            cfg.fixed_alpha_one = arm == 1;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut tr = rng_sign(&mut env);
            let mut y = if rng_f64(&mut env) < 0.75 { tr } else { -tr };
            ag.step_observe(&[y], None);
            for _ in 0..16_000 {
                let a = select_eps(&ag, 0.25, 3, &mut pol);
                let r = match a {
                    0 => {
                        if tr < 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    1 => {
                        if tr > 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => -0.10,
                };
                if rng_f64(&mut env) < 0.03 {
                    tr = -tr;
                }
                y = if a == 2 {
                    tr
                } else if rng_f64(&mut env) < 0.75 {
                    tr
                } else {
                    -tr
                };
                ag.step_transition(a, r, &[y], false, true);
            }
            let mut er = seed * 4327 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut tr2 = rng_sign(&mut er);
            let mut y2 = if rng_f64(&mut er) < 0.75 { tr2 } else { -tr2 };
            fz.step_observe(&[y2], None);
            let mut rsum = 0.0;
            for _ in 0..3000 {
                let a = fz.query_action().unwrap_or(0);
                let r = match a {
                    0 => {
                        if tr2 < 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    1 => {
                        if tr2 > 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => -0.10,
                };
                rsum += r;
                if rng_f64(&mut er) < 0.03 {
                    tr2 = -tr2;
                }
                y2 = if a == 2 {
                    tr2
                } else if rng_f64(&mut er) < 0.75 {
                    tr2
                } else {
                    -tr2
                };
                fz.step_transition(a, 0.0, &[y2], false, false);
            }
            if arm == 0 {
                fc_def += rsum / 3000.0;
            } else {
                fc_a1 += rsum / 3000.0;
            }
        }
    }
    eprintln!(
        "  dev122_4 Food+Check linear (diagnostic): default={:.4} fixed_alpha_one={:.4}",
        fc_def / 4.0,
        fc_a1 / 4.0
    );
}
