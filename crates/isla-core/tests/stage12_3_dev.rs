//! Stage 12.3 development-only probes & contract tests on strictly disjoint dev seeds (`8400..=8499`).
//! Confirmatory unseen seeds (`30500..=30523`, `30600..=30623`) are never touched here.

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

fn permute(n: usize, r: &mut u64) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng_u64(r) as usize) % (i + 1);
        p.swap(i, j);
    }
    p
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
fn dev123_0_p0_active_set_cap_invariant() {
    // Stress test: cap=2 while 3 independent additive signals + evolution qualify (>cap units pass t>=4.2).
    let mut cfg = UnifiedDynConfig::new(3, 2, 8400);
    cfg.max_active_units = 2;
    cfg.max_units = 24;
    let mut ag = UnifiedDynAgent::new(cfg);
    for ch in 0..3 {
        let _ = ag.add_unit(
            SignedSrc::new(Src::Obs(ch), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
    }
    let mut rng = 8401u64;
    let mut obs = [rng_sign(&mut rng), rng_sign(&mut rng), rng_sign(&mut rng)];
    ag.step_observe(&obs, None);
    let mut ever_hit_cap = false;
    for step in 0..4_000 {
        let a = select_eps(&ag, 0.25, 2, &mut rng);
        let sum = (obs[0] + obs[1] + obs[2]) / 6.0;
        let r = 0.5 + if a == 1 { sum } else { -sum };
        obs = [rng_sign(&mut rng), rng_sign(&mut rng), rng_sign(&mut rng)];
        ag.step_transition(a, r, &obs, false, true);
        assert!(
            ag.active_set_consistent(),
            "P0 violated at step={step}: active_unit_count={}",
            ag.stats().active_unit_count
        );
        assert!(ag.stats().active_unit_count <= 2);
        assert_eq!(ag.dangling_ref_count(), 0);
        if ag.stats().active_unit_count == 2 {
            ever_hit_cap = true;
        }
    }
    assert!(
        ever_hit_cap,
        "stress test never saturated active_unit_count == 2"
    );
    assert!(ag.conservation_error() < 1e-11);
}

fn run_5ch_e3b_arm(
    seed: u64,
    polarity_pos: bool,
    eps: f64,
    enable_s2: bool,
    shuffle_s2: bool,
    nom_cands: usize,
    train_steps: usize,
) -> (f64, f64, u64, bool, usize, f64) {
    let mut env = seed * 6101 + 1;
    let mut pol = seed * 6101 + 2;
    let ch_perm = permute(5, &mut env);
    let act_perm = permute(2, &mut env);

    let mut cfg = UnifiedDynConfig::new(5, 2, seed);
    cfg.enable_second_order_nomination = enable_s2;
    cfg.shuffle_second_order_time = shuffle_s2;
    cfg.nomination_candidates = nom_cands;
    let mut ag = UnifiedDynAgent::new(cfg);

    let mut tr = rng_sign(&mut env);
    let mut pr = false;
    let gen_5ch = |r: &mut u64, t: &mut f64, p: &mut bool| -> ([f64; 5], f64) {
        if rng_f64(r) < 0.010 {
            *t = -*t;
        }
        let y = if *p { *t } else { rng_sign(r) };
        let a = rng_sign(r);
        let nr = rng_f64(r) < 0.14;
        let b = if nr == polarity_pos { a } else { -a };
        let d1 = rng_sign(r);
        let dr = rng_f64(r) < 0.14;
        let d2 = if dr == polarity_pos { d1 } else { -d1 };
        *p = nr;
        let raw = [a, b, d1, d2, y];
        let mut obs = [0.0; 5];
        for i in 0..5 {
            obs[ch_perm[i]] = raw[i];
        }
        (obs, *t)
    };

    let (o0, mut ct) = gen_5ch(&mut env, &mut tr, &mut pr);
    ag.step_observe(&o0, None);
    let mut consistent = true;
    let mut max_dang = 0usize;
    let mut online_r_sum = 0.0;
    for _ in 0..train_steps {
        let a = select_eps(&ag, eps, 2, &mut pol);
        let r = if (act_perm[a] == 1) == (ct > 0.0) {
            1.0
        } else {
            0.0
        };
        online_r_sum += r;
        let (no, nt) = gen_5ch(&mut env, &mut tr, &mut pr);
        ag.step_transition(a, r, &no, false, true);
        ct = nt;
        if !ag.active_set_consistent() {
            consistent = false;
        }
        let d = ag.dangling_ref_count();
        if d > max_dang {
            max_dang = d;
        }
    }

    let mut er = seed * 6101 + 3;
    let mut fz = ag.clone();
    fz.reset_episode();
    let mut tr2 = rng_sign(&mut er);
    let mut pr2 = false;
    let mut ok = 0usize;
    for _ in 0..4000 {
        let (o, t) = gen_5ch(&mut er, &mut tr2, &mut pr2);
        fz.step_observe(&o, None);
        let a = fz.query_action().unwrap_or(0);
        if (act_perm[a] == 1) == (t > 0.0) {
            ok += 1;
        }
    }
    let st = ag.stats();
    (
        (ok as f64) / 4000.0,
        online_r_sum / (train_steps as f64),
        st.nomination_ops_total,
        consistent,
        max_dang,
        ag.conservation_error(),
    )
}

#[test]
fn dev123_1_five_channel_shuffled_e3b_no_template() {
    let mut def_acc = 0.0;
    let mut shuf_acc = 0.0;
    let mut s1_acc = 0.0;
    let mut s1eq_acc = 0.0;
    let mut def_pass = 0usize;
    let mut shuf_pass = 0usize;
    let mut s1_pass = 0usize;
    let mut s1eq_pass = 0usize;
    let mut def_ops = 0u64;
    let mut shuf_ops = 0u64;
    let mut s1_ops = 0u64;
    let mut s1eq_ops = 0u64;

    for s in 0..8u64 {
        let seed = 8410 + s;
        let (a0, _, o0, c0, d0, e0) = run_5ch_e3b_arm(seed, true, 1.0, true, false, 16, 24_000);
        let (a1, _, o1, c1, d1, e1) = run_5ch_e3b_arm(seed, true, 1.0, true, true, 16, 24_000);
        let (a2, _, o2, c2, d2, e2) = run_5ch_e3b_arm(seed, true, 1.0, false, false, 16, 24_000);
        let (a3, _, o3, c3, d3, e3) = run_5ch_e3b_arm(seed, true, 1.0, false, false, 96, 24_000);
        assert!(c0 && c1 && c2 && c3);
        assert_eq!((d0, d1, d2, d3), (0, 0, 0, 0));
        assert!(e0 < 1e-10 && e1 < 1e-10 && e2 < 1e-10 && e3 < 1e-10);
        def_acc += a0;
        shuf_acc += a1;
        s1_acc += a2;
        s1eq_acc += a3;
        if a0 >= 0.75 {
            def_pass += 1;
        }
        if a1 >= 0.75 {
            shuf_pass += 1;
        }
        if a2 >= 0.75 {
            s1_pass += 1;
        }
        if a3 >= 0.75 {
            s1eq_pass += 1;
        }
        def_ops += o0;
        shuf_ops += o1;
        s1_ops += o2;
        s1eq_ops += o3;
    }
    eprintln!(
        "  dev123_1 5ch-E3b (+pol, NO template): def={:.4} ({def_pass}/8, ops={:.1}M) shuf_t={:.4} ({shuf_pass}/8, ops={:.1}M) s1_def={:.4} ({s1_pass}/8, ops={:.1}M) s1_eq={:.4} ({s1eq_pass}/8, ops={:.1}M)",
        def_acc / 8.0,
        (def_ops as f64) / 8e6,
        shuf_acc / 8.0,
        (shuf_ops as f64) / 8e6,
        s1_acc / 8.0,
        (s1_ops as f64) / 8e6,
        s1eq_acc / 8.0,
        (s1eq_ops as f64) / 8e6
    );
    assert!(def_acc / 8.0 > shuf_acc / 8.0 + 0.10 && def_acc / 8.0 > s1eq_acc / 8.0 + 0.10);
}

#[test]
fn dev123_2_reversed_polarity_e3b_and_online_cumulative_return() {
    let mut rev_def = 0.0;
    let mut rev_shuf = 0.0;
    let mut rev_pass = 0usize;
    let mut cl_def_r = 0.0;
    let mut cl_shuf_r = 0.0;
    let mut cl_s1_r = 0.0;
    let mut cl_def_acc = 0.0;
    let mut cl_shuf_acc = 0.0;

    for s in 0..8u64 {
        let seed = 8420 + s;
        // 1. Reversed polarity 5-channel E3b (y = truth iff a*b == -1)
        let (a0, _, _, c0, d0, e0) = run_5ch_e3b_arm(seed, false, 1.0, true, false, 16, 24_000);
        let (a1, _, _, c1, d1, e1) = run_5ch_e3b_arm(seed, false, 1.0, true, true, 16, 24_000);
        assert!(c0 && c1 && d0 == 0 && d1 == 0 && e0 < 1e-10 && e1 < 1e-10);
        rev_def += a0;
        rev_shuf += a1;
        if a0 >= 0.75 {
            rev_pass += 1;
        }
        // 2. P3 Closed-loop cumulative online behavioral return (eps = 0.15, from tick 0..24k!)
        let (ca0, r0, _, cc0, cd0, ce0) =
            run_5ch_e3b_arm(seed, true, 0.15, true, false, 16, 24_000);
        let (ca1, r1, _, cc1, cd1, ce1) = run_5ch_e3b_arm(seed, true, 0.15, true, true, 16, 24_000);
        let (_, r2, _, cc2, cd2, ce2) = run_5ch_e3b_arm(seed, true, 0.15, false, false, 16, 24_000);
        assert!(cc0 && cc1 && cc2 && cd0 == 0 && cd1 == 0 && cd2 == 0);
        assert!(ce0 < 1e-10 && ce1 < 1e-10 && ce2 < 1e-10);
        cl_def_r += r0;
        cl_shuf_r += r1;
        cl_s1_r += r2;
        cl_def_acc += ca0;
        cl_shuf_acc += ca1;
    }
    eprintln!(
        "  dev123_2 rev-pol 5ch-E3b: def={:.4} ({rev_pass}/8) shuf_t={:.4}",
        rev_def / 8.0,
        rev_shuf / 8.0
    );
    eprintln!(
        "  dev123_2 P3 closed-loop 5ch-E3b (eps=0.15) cum_return: def={:.4} (fz={:.4}) shuf_t={:.4} (fz={:.4}) s1_only={:.4}",
        cl_def_r / 8.0,
        cl_def_acc / 8.0,
        cl_shuf_r / 8.0,
        cl_shuf_acc / 8.0,
        cl_s1_r / 8.0
    );
    assert!(cl_def_r / 8.0 > cl_shuf_r / 8.0 + 0.08);
}

#[test]
fn dev123_3_negative_transfer_abcd_dormant_and_wn() {
    // 1. 4-bit abcd negative-transfer check (S2 ON vs OFF)
    let mut ab_on = 0.0;
    let mut ab_off = 0.0;
    let mut ab_on_sol = 0usize;
    let mut ab_off_sol = 0usize;
    for s in 0..8u64 {
        let seed = 8430 + s;
        for (arm, use_s2) in [(0, true), (1, false)] {
            let mut env = seed * 7001 + 1;
            let mut pol = seed * 7001 + 2;
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.enable_second_order_nomination = use_s2;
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
                assert!(ag.active_set_consistent());
                assert_eq!(ag.dangling_ref_count(), 0);
            }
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
            let acc = (ok as f64) / 2000.0;
            if arm == 0 {
                ab_on += acc;
                if acc >= 0.90 {
                    ab_on_sol += 1;
                }
            } else {
                ab_off += acc;
                if acc >= 0.90 {
                    ab_off_sol += 1;
                }
            }
        }
    }
    eprintln!(
        "  dev123_3 abcd neg-transfer: S2_ON={:.4} ({ab_on_sol}/8) vs S2_OFF={:.4} ({ab_off_sol}/8)",
        ab_on / 8.0,
        ab_off / 8.0
    );

    // 2. Full-trajectory 6,000-step white noise silence across 10 dev seeds
    let mut silent = 0usize;
    for s in 0..10u64 {
        let seed = 8450 + s;
        let mut env = seed * 6007 + 1;
        let mut pol = seed * 6007 + 2;
        let mut wn = UnifiedDynAgent::new(UnifiedDynConfig::new(5, 3, seed));
        wn.step_observe(
            &[
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ],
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
                &[
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                ],
                false,
                true,
            );
            assert!(wn.active_set_consistent());
            assert_eq!(wn.dangling_ref_count(), 0);
        }
        let st = wn.stats();
        assert!(wn.conservation_error() < 1e-11);
        if st.max_c_seen == 0.0 && st.active_steps_total == 0 && st.ext_injected_total <= 1e-12 {
            silent += 1;
        }
    }
    eprintln!("  dev123_3 5ch full-trajectory WN silent={silent}/10");
    assert!(silent >= 9, "WN silent={silent}/10");
}

#[test]
fn dev123_4_aligned_rng_food_check_attribution() {
    // Strictly aligned external RNG stream (always consumes identical draws regardless of Check!)
    // + separates default vs forced-no-check vs fixed_alpha_one honestly.
    let mut def_r = 0.0;
    let mut nocheck_r = 0.0;
    let mut a1_r = 0.0;
    let mut def_checks = 0usize;
    for s in 0..8u64 {
        let seed = 8470 + s;
        for arm in 0..2 {
            let mut env = seed * 4327 + 1;
            let mut pol = seed * 4327 + 2;
            let act_perm = permute(3, &mut env);
            let mut cfg = UnifiedDynConfig::new(1, 3, seed);
            cfg.fixed_alpha_one = arm == 1;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut tr = rng_sign(&mut env);
            let mut y = if rng_f64(&mut env) < 0.75 { tr } else { -tr };
            ag.step_observe(&[y], None);
            for _ in 0..16_000 {
                let a = select_eps(&ag, 0.25, 3, &mut pol);
                let logical = act_perm[a];
                let r = match logical {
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
                // Always draw the noisy channel flip roll unconditionally!
                let noisy_y = if rng_f64(&mut env) < 0.75 { tr } else { -tr };
                y = if logical == 2 { tr } else { noisy_y };
                ag.step_transition(a, r, &[y], false, true);
            }
            let eval_fn = |forbid_check: bool| -> (f64, usize) {
                let mut er = seed * 4327 + 3;
                let mut fz = ag.clone();
                fz.reset_episode();
                let mut tr2 = rng_sign(&mut er);
                let mut y2 = if rng_f64(&mut er) < 0.75 { tr2 } else { -tr2 };
                fz.step_observe(&[y2], None);
                let mut rsum = 0.0;
                let mut chk = 0usize;
                for _ in 0..3000 {
                    let a = if forbid_check {
                        let qs = fz.query_q_values();
                        let mut best_a = 0;
                        let mut best_q = f64::NEG_INFINITY;
                        for (ai, &q) in qs.iter().enumerate() {
                            if act_perm[ai] != 2 && q > best_q {
                                best_q = q;
                                best_a = ai;
                            }
                        }
                        best_a
                    } else {
                        fz.query_action().unwrap_or(0)
                    };
                    let logical = act_perm[a];
                    if logical == 2 {
                        chk += 1;
                    }
                    let r = match logical {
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
                    let noisy_y = if rng_f64(&mut er) < 0.75 { tr2 } else { -tr2 };
                    y2 = if logical == 2 { tr2 } else { noisy_y };
                    fz.step_transition(a, 0.0, &[y2], false, false);
                }
                (rsum / 3000.0, chk)
            };
            if arm == 0 {
                let (r0, c0) = eval_fn(false);
                let (r_nc, _) = eval_fn(true);
                def_r += r0;
                nocheck_r += r_nc;
                def_checks += c0;
            } else {
                let (r1, _) = eval_fn(false);
                a1_r += r1;
            }
        }
    }
    eprintln!(
        "  dev123_4 aligned-RNG Food+Check: default={:.4} (chk_rate={:.3}) no_check={:.4} fixed_alpha_one={:.4}",
        def_r / 8.0,
        (def_checks as f64) / (8.0 * 3000.0),
        nocheck_r / 8.0,
        a1_r / 8.0
    );
}
