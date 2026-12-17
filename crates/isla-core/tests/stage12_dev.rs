//! Stage 12 development-only contract & benchmark tests on strictly disjoint dev seeds (`8300..=8399`).
//! Confirmatory unseen seeds (`30300..=30323`) are never touched here.

use isla_core::{DynAgent, DynConfig, SignedSrc, Src, load_bytes, save_bytes};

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

fn permute_actions(act_dim: usize, rng: &mut u64) -> Vec<usize> {
    let mut p: Vec<usize> = (0..act_dim).collect();
    for i in (1..act_dim).rev() {
        let j = (rng_u64(rng) as usize) % (i + 1);
        p.swap(i, j);
    }
    p
}

fn select_eps_greedy(ag: &DynAgent, eps: f64, act_dim: usize, policy_rng: &mut u64) -> usize {
    if rng_f64(policy_rng) < eps {
        (rng_u64(policy_rng) as usize) % act_dim
    } else {
        ag.query_action()
            .unwrap_or_else(|| (rng_u64(policy_rng) as usize) % act_dim)
    }
}

#[test]
fn dev0_algebra_conservation_and_contracts() {
    // 1. Exact 2-step continuous subtraction (a - b) / 2 using only the basic gated unit.
    let mut ag = DynAgent::new(DynConfig::new(2, 1, 8300));
    let z_id = ag.add_unit(
        SignedSrc::new(Src::ConstOne, true),
        SignedSrc::ONE,
        SignedSrc::new(Src::Obs(1), false),
        1.0,
    );
    let x_id = ag.add_unit(
        SignedSrc::new(Src::Unit(z_id), false),
        SignedSrc::ONE,
        SignedSrc::new(Src::Obs(0), false),
        1.0,
    );
    let mut max_err = 0.0f64;
    for ia in -20..=20 {
        let a = (ia as f64) / 20.0;
        for ib in -20..=20 {
            let b = (ib as f64) / 20.0;
            ag.set_unit_state(x_id, -1.0);
            ag.set_unit_state(z_id, 1.0);
            ag.step_observe(&[a, b], None);
            ag.step_observe(&[0.0, 0.0], None);
            let got = ag.unit_state(x_id).unwrap();
            let err = (got - 0.5 * (a - b)).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    assert!(
        max_err < 1e-14,
        "2-step continuous subtraction max_err={max_err:e}"
    );

    // 2. Exact (rho, alpha) symmetry across all 1,024 length-10 binary sequences + pause break.
    let sim = |rho: f64, alpha: f64, seq: &[f64], pause_step: Option<usize>| -> Vec<f64> {
        let mut u = 0.0;
        let mut x = 0.0;
        let mut out = Vec::with_capacity(seq.len());
        for (t, &e) in seq.iter().enumerate() {
            u = (1.0 - rho) * u + rho * e;
            let g = if pause_step == Some(t) { 0.0 } else { 1.0 };
            x += alpha * g * (u - x);
            out.push(x);
        }
        out
    };
    let mut max_sym_diff = 0.0f64;
    for mask in 0..1024u32 {
        let seq: Vec<f64> = (0..10)
            .map(|b| if ((mask >> b) & 1) == 0 { -1.0 } else { 1.0 })
            .collect();
        let oa = sim(0.8, 0.2, &seq, None);
        let ob = sim(0.2, 0.8, &seq, None);
        for (va, vb) in oa.iter().zip(ob.iter()) {
            max_sym_diff = max_sym_diff.max((va - vb).abs());
        }
    }
    assert!(
        max_sym_diff < 1e-14,
        "(rho,alpha) symmetry max_diff={max_sym_diff:e}"
    );
    let pa = sim(0.8, 0.2, &[1.0, 0.0], Some(0))[1];
    let pb = sim(0.2, 0.8, &[1.0, 0.0], Some(0))[1];
    assert!((pa - 0.032).abs() < 1e-14 && (pb - 0.128).abs() < 1e-14);

    // 3. Strict cycle-safe trophic energy conservation on a true directed 3-cycle (u1 -> u3 -> u2 -> u1).
    let mut cyc_cfg = DynConfig::new(1, 2, 8301);
    cyc_cfg.enable_evolution = false;
    let mut cyc = DynAgent::new(cyc_cfg);
    let u1 = cyc.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::new(Src::Unit(3), false),
        1.0,
    );
    let u2 = cyc.add_unit(
        SignedSrc::new(Src::Unit(u1), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        0.5,
    );
    let u3 = cyc.add_unit(
        SignedSrc::new(Src::Unit(u2), false),
        SignedSrc::new(Src::Unit(u2), false),
        SignedSrc::ONE,
        0.5,
    );
    assert_eq!((u1, u2, u3), (1, 2, 3));
    let mut rng = 8302u64;
    let mut y = rng_sign(&mut rng);
    cyc.step_observe(&[y], None);
    for _ in 0..800 {
        let a = select_eps_greedy(&cyc, 0.2, 2, &mut rng);
        let y_next = if rng_f64(&mut rng) < 0.85 { y } else { -y };
        let r = if (a == 1) == (y_next > 0.0) { 1.0 } else { 0.0 };
        cyc.step_transition(a, r, &[y_next], false, true);
        y = y_next;
    }
    let st = cyc.stats();
    let conservation_err =
        (st.energy_gained_total + st.pass_buf_total - st.ext_injected_total).abs();
    assert!(
        st.ext_injected_total > 1.0
            && cyc.units().iter().all(|u| u.trophic_in_total > 0.0)
            && conservation_err < 1e-11,
        "cyclic trophic conservation violated: inj={} diff={conservation_err:e}",
        st.ext_injected_total
    );

    // 4. Read-only query byte invariance, model_bytes frozen invariance, and checkpoint parity.
    let before = save_bytes(&cyc).unwrap();
    let _ = cyc.query_action();
    let _ = cyc.query_q_values();
    let _ = cyc.units();
    let _ = cyc.stats();
    assert_eq!(
        before,
        save_bytes(&cyc).unwrap(),
        "read-only query mutated state"
    );

    let model_before = cyc.model_bytes().unwrap();
    let mut frozen = cyc.clone();
    for _ in 0..50 {
        let y_next = rng_sign(&mut rng);
        frozen.step_transition(0, 1.0, &[y_next], false, false);
    }
    assert_eq!(
        model_before,
        frozen.model_bytes().unwrap(),
        "learn=false mutated persistent model"
    );

    let mut cyc_copy: DynAgent = load_bytes(&before).unwrap();
    for _ in 0..100 {
        let a = (rng_u64(&mut rng) as usize) % 2;
        let y_next = rng_sign(&mut rng);
        let r = if (a == 1) == (y_next > 0.0) { 1.0 } else { 0.0 };
        cyc.step_transition(a, r, &[y_next], false, true);
        cyc_copy.step_transition(a, r, &[y_next], false, true);
    }
    assert_eq!(
        save_bytes(&cyc).unwrap(),
        save_bytes(&cyc_copy).unwrap(),
        "checkpoint continuation diverged"
    );
}

fn eval_food_check_frozen(
    ag_orig: &DynAgent,
    perm: &[usize],
    eval_seed: u64,
    steps: usize,
) -> (f64, f64, f64) {
    let mut ag = ag_orig.clone();
    ag.reset_episode();
    let mut rng = eval_seed;
    let mut mode = rng_sign(&mut rng);
    let mut y = rng_sign(&mut rng);
    ag.step_observe(&[y], None);

    let mut actions = Vec::with_capacity(steps);
    let mut sum_r = 0.0;
    let mut checks = 0usize;

    for _ in 0..steps {
        let a = ag.query_action().unwrap_or(0);
        let logical = perm[a];
        if rng_f64(&mut rng) < 0.05 {
            mode = -mode;
        }
        let stay_prob = if mode > 0.0 { 0.9 } else { 0.1 };
        let y_next = if rng_f64(&mut rng) < stay_prob { y } else { -y };
        let r = match logical {
            0 => {
                if y_next < 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            1 => {
                if y_next > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            _ => {
                checks += 1;
                0.8
            }
        };
        actions.push(logical);
        sum_r += r;
        ag.step_transition(a, r, &[y_next], false, false);
        y = y_next;
    }

    let mut is_check: Vec<bool> = actions.iter().map(|&l| l == 2).collect();
    let mut shuf_rng = eval_seed ^ 0xdead_beef_cafe_1234;
    for i in (1..steps).rev() {
        let j = (rng_u64(&mut shuf_rng) as usize) % (i + 1);
        is_check.swap(i, j);
    }
    let mut ag2 = ag_orig.clone();
    ag2.reset_episode();
    let mut rng2 = eval_seed;
    let mut mode2 = rng_sign(&mut rng2);
    let mut y2 = rng_sign(&mut rng2);
    ag2.step_observe(&[y2], None);
    let mut shuf_r = 0.0;
    for &chk in &is_check {
        let qs = ag2.query_q_values();
        let a_chosen = if chk {
            perm.iter().position(|&l| l == 2).unwrap()
        } else {
            let a0 = perm.iter().position(|&l| l == 0).unwrap();
            let a1 = perm.iter().position(|&l| l == 1).unwrap();
            if qs[a0] >= qs[a1] { a0 } else { a1 }
        };
        let logical = perm[a_chosen];
        if rng_f64(&mut rng2) < 0.05 {
            mode2 = -mode2;
        }
        let stay_prob = if mode2 > 0.0 { 0.9 } else { 0.1 };
        let y_next = if rng_f64(&mut rng2) < stay_prob {
            y2
        } else {
            -y2
        };
        let r = match logical {
            0 => {
                if y_next < 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            1 => {
                if y_next > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.8,
        };
        shuf_r += r;
        ag2.step_transition(a_chosen, r, &[y_next], false, false);
        y2 = y_next;
    }

    (
        sum_r / (steps as f64),
        shuf_r / (steps as f64),
        (checks as f64) / (steps as f64),
    )
}

#[test]
fn dev1_e0_epistemic_timing() {
    let mut e0_sum = 0.0;
    let mut e0_shuf = 0.0;
    for seed in 8300..8304u64 {
        let mut env_rng = seed * 1009 + 1;
        let mut pol_rng = seed * 1009 + 2;
        let perm = permute_actions(3, &mut env_rng);
        let mut cfg = DynConfig::new(1, 3, seed);
        cfg.enable_evolution = false;
        let mut ag = DynAgent::new(cfg);
        let u_id = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
        );
        let _m_id = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Unit(u_id), false),
            SignedSrc::ONE,
            0.5,
        );
        let mut mode = rng_sign(&mut env_rng);
        let mut y = rng_sign(&mut env_rng);
        ag.step_observe(&[y], None);
        for _ in 0..8_000 {
            let a = select_eps_greedy(&ag, 0.30, 3, &mut pol_rng);
            let logical = perm[a];
            if rng_f64(&mut env_rng) < 0.05 {
                mode = -mode;
            }
            let stay_prob = if mode > 0.0 { 0.9 } else { 0.1 };
            let y_next = if rng_f64(&mut env_rng) < stay_prob {
                y
            } else {
                -y
            };
            let r = match logical {
                0 => {
                    if y_next < 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                1 => {
                    if y_next > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => 0.8,
            };
            ag.step_transition(a, r, &[y_next], false, true);
            y = y_next;
        }
        let (ret, shuf, _) = eval_food_check_frozen(&ag, &perm, seed * 1009 + 3, 4096);
        assert!(
            ret > 0.818 && ret > shuf + 0.015,
            "E0 seed={seed} ret={ret} shuf={shuf}"
        );
        e0_sum += ret;
        e0_shuf += shuf;
    }
    assert!(e0_sum / 4.0 > 0.825 && e0_sum / 4.0 > e0_shuf / 4.0 + 0.025);
}

#[test]
fn dev2_e2_zero_marginal_and_trophic_ablation() {
    let run_arm = |seed: u64, trophic: bool| -> (f64, usize) {
        let mut env_rng = seed * 3001 + 1;
        let mut pol_rng = seed * 3001 + 2;
        let perm = permute_actions(2, &mut env_rng);
        let mut cfg = DynConfig::new(2, 2, seed);
        cfg.enable_trophic_credit = trophic;
        let mut ag = DynAgent::new(cfg);

        let mut c_prev = rng_sign(&mut env_rng);
        let mut c_cur = rng_sign(&mut env_rng);
        let mut y_cur = rng_sign(&mut env_rng);
        ag.step_observe(&[c_cur, y_cur], None);

        for _ in 0..24_000 {
            let a = select_eps_greedy(&ag, 0.25, 2, &mut pol_rng);
            let target = y_cur * c_prev;
            let logical = perm[a];
            let r = if (logical == 1) == (target > 0.0) {
                1.0
            } else {
                0.0
            };
            c_prev = c_cur;
            c_cur = rng_sign(&mut env_rng);
            y_cur = rng_sign(&mut env_rng);
            ag.step_transition(a, r, &[c_cur, y_cur], false, true);
        }

        let mut eval_rng = seed * 3001 + 3;
        let mut frozen = ag.clone();
        frozen.reset_episode();
        let mut cp = rng_sign(&mut eval_rng);
        let mut cc = rng_sign(&mut eval_rng);
        let mut yc = rng_sign(&mut eval_rng);
        frozen.step_observe(&[cc, yc], None);
        let mut ok = 0usize;
        for _ in 0..2000 {
            let a = frozen.query_action().unwrap_or(0);
            let target = yc * cp;
            if (perm[a] == 1) == (target > 0.0) {
                ok += 1;
            }
            cp = cc;
            cc = rng_sign(&mut eval_rng);
            yc = rng_sign(&mut eval_rng);
            frozen.step_transition(a, 0.0, &[cc, yc], false, false);
        }
        let trophic_fed = ag
            .units()
            .iter()
            .filter(|u| u.trophic_in_total > 1.0)
            .count();
        (ok as f64 / 2000.0, trophic_fed)
    };

    let mut on_pass = 0usize;
    let mut on_sum = 0.0;
    let mut off_sum = 0.0;
    for seed in 8310..8316u64 {
        let (acc_on, fed_on) = run_arm(seed, true);
        let (acc_off, fed_off) = run_arm(seed, false);
        assert!(
            fed_on >= 1,
            "E2 ON seed={seed} had no trophically fed parent"
        );
        assert_eq!(fed_off, 0, "E2 OFF seed={seed} had non-zero trophic inflow");
        if acc_on >= 0.90 {
            on_pass += 1;
        }
        on_sum += acc_on;
        off_sum += acc_off;
    }
    assert!(on_pass >= 5, "E2 ON pass={on_pass}/6");
    assert!(
        on_sum / 6.0 > off_sum / 6.0 + 0.15,
        "E2 ON ({:.3}) did not beat OFF ({:.3}) by >= 0.15",
        on_sum / 6.0,
        off_sum / 6.0
    );
}

#[test]
fn dev3_e3_e0_unit_gated_plasticity_and_shuffle_control() {
    // Fixed 2-unit dynamic-gate proof (u_l = a * b gating m = y) on E3b precursor task,
    // verifying both ungated ablation and matched-write-rate shuffled-gate counterfactual.
    let mut on_sum = 0.0;
    let mut shuf_sum = 0.0;
    let mut off_sum = 0.0;
    for seed in 8320..8324u64 {
        let run_fixed = |gating: bool| -> (f64, f64) {
            let mut env_rng = seed * 4001 + 1;
            let mut pol_rng = seed * 4001 + 2;
            let perm = permute_actions(2, &mut env_rng);
            let mut cfg = DynConfig::new(3, 2, seed);
            cfg.enable_evolution = false;
            cfg.enable_gating = gating;
            let mut ag = DynAgent::new(cfg);
            let ul = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
            );
            let _m = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                SignedSrc::new(Src::Unit(ul), false),
                1.0,
            );

            let mut truth = rng_sign(&mut env_rng);
            let mut prev_rel = false;
            let gen_obs = |rng: &mut u64, tr: &mut f64, pr: &mut bool| -> (Vec<f64>, f64) {
                if rng_f64(rng) < 0.010 {
                    *tr = -*tr;
                }
                let y = if *pr { *tr } else { rng_sign(rng) };
                let a = rng_sign(rng);
                let nr = rng_f64(rng) < 0.14;
                let b = if nr { a } else { -a };
                *pr = nr;
                (vec![a, b, y], *tr)
            };
            let (_, mut cur_tr) = {
                let (o, t) = gen_obs(&mut env_rng, &mut truth, &mut prev_rel);
                ag.step_observe(&o, None);
                (o, t)
            };
            for _ in 0..8_000 {
                let a = select_eps_greedy(&ag, 1.0, 2, &mut pol_rng);
                let r = if (perm[a] == 1) == (cur_tr > 0.0) {
                    1.0
                } else {
                    0.0
                };
                let (no, nt) = gen_obs(&mut env_rng, &mut truth, &mut prev_rel);
                ag.step_transition(a, r, &no, false, true);
                cur_tr = nt;
            }

            let steps = 4000usize;
            let mut eval_rng = seed * 4001 + 3;
            let mut etruth = rng_sign(&mut eval_rng);
            let mut epr = false;
            let mut obs_seq = Vec::with_capacity(steps);
            let mut truths = Vec::with_capacity(steps);
            for _ in 0..steps {
                let (o, t) = gen_obs(&mut eval_rng, &mut etruth, &mut epr);
                obs_seq.push(o);
                truths.push(t);
            }
            let mut frozen = ag.clone();
            frozen.reset_episode();
            let mut ok = 0usize;
            let mut gates = Vec::with_capacity(steps);
            let mut pa = None;
            for t in 0..steps {
                gates.push(frozen.step_observe_with_gate_override(&obs_seq[t], pa, None));
                let a = frozen.query_action().unwrap_or(0);
                if (perm[a] == 1) == (truths[t] > 0.0) {
                    ok += 1;
                }
                pa = Some(a);
            }
            let mut perm_t: Vec<usize> = (0..steps).collect();
            let mut srng = seed * 4001 + 9;
            for i in (1..steps).rev() {
                let j = (rng_u64(&mut srng) as usize) % (i + 1);
                perm_t.swap(i, j);
            }
            let mut frozen2 = ag.clone();
            frozen2.reset_episode();
            let mut ok_shuf = 0usize;
            let mut pa2 = None;
            for t in 0..steps {
                let _ = frozen2.step_observe_with_gate_override(
                    &obs_seq[t],
                    pa2,
                    Some(&gates[perm_t[t]]),
                );
                let a = frozen2.query_action().unwrap_or(0);
                if (perm[a] == 1) == (truths[t] > 0.0) {
                    ok_shuf += 1;
                }
                pa2 = Some(a);
            }
            (ok as f64 / steps as f64, ok_shuf as f64 / steps as f64)
        };
        let (acc_on, acc_shuf) = run_fixed(true);
        let (acc_off, _) = run_fixed(false);
        assert!(
            acc_on > 0.88 && acc_on > acc_shuf + 0.25 && acc_on > acc_off + 0.25,
            "E3-E0 seed={seed} on={acc_on:.3} shuf={acc_shuf:.3} off={acc_off:.3}"
        );
        on_sum += acc_on;
        shuf_sum += acc_shuf;
        off_sum += acc_off;
    }
    eprintln!(
        "E3-E0 mean: gated={:.3} shuf={:.3} ungated={:.3}",
        on_sum / 4.0,
        shuf_sum / 4.0,
        off_sum / 4.0
    );
}

#[test]
fn dev4_s1_s2_and_white_noise() {
    // 1. S2-E0 fixed 3-unit cascade hits exact 0.950 optimum.
    for seed in 8330..8334u64 {
        let mut env_rng = seed * 5003 + 1;
        let mut pol_rng = seed * 5003 + 2;
        let perm = permute_actions(4, &mut env_rng);
        let pause_a = perm.iter().position(|&l| l == 3).unwrap();
        let mut cfg = DynConfig::new(2, 4, seed);
        cfg.enable_evolution = false;
        let mut ag = DynAgent::new(cfg);
        let u_id = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
        );
        let _p_id = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::new(Src::Unit(u_id), false),
            SignedSrc::ONE,
            1.0,
        );
        let _q_id = ag.add_unit(
            SignedSrc::new(Src::Act(pause_a), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
        );
        for _ in 0..8_000 {
            let cfg_b = (rng_u64(&mut env_rng) & 1) == 1;
            let (rho, alpha) = if !cfg_b { (0.8, 0.2) } else { (0.2, 0.8) };
            let e0 = rng_sign(&mut env_rng);
            ag.reset_episode();
            ag.step_observe(&[e0, 0.0], None);
            let a0 = select_eps_greedy(&ag, 0.45, 4, &mut pol_rng);
            let (g0, r0) = if perm[a0] == 3 {
                (0.0, -0.05)
            } else {
                (1.0, 0.0)
            };
            let u1 = rho * e0;
            let x1 = alpha * g0 * u1;
            let u2 = (1.0 - rho) * u1;
            let x2 = (1.0 - alpha) * x1 + alpha * u2;
            ag.step_transition(a0, r0, &[0.0, x2], false, true);
            let a1 = select_eps_greedy(&ag, 0.45, 4, &mut pol_rng);
            let r1 = match perm[a1] {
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
        let mut eval_rng = seed * 5003 + 3;
        let mut frozen = ag.clone();
        let mut rsum = 0.0;
        for _ in 0..1000 {
            let cfg_b = (rng_u64(&mut eval_rng) & 1) == 1;
            let (rho, alpha) = if !cfg_b { (0.8, 0.2) } else { (0.2, 0.8) };
            let e0 = rng_sign(&mut eval_rng);
            frozen.reset_episode();
            frozen.step_observe(&[e0, 0.0], None);
            let a0 = frozen.query_action().unwrap_or(0);
            let (g0, r0) = if perm[a0] == 3 {
                (0.0, -0.05)
            } else {
                (1.0, 0.0)
            };
            let u1 = rho * e0;
            let x1 = alpha * g0 * u1;
            let u2 = (1.0 - rho) * u1;
            let x2 = (1.0 - alpha) * x1 + alpha * u2;
            frozen.step_transition(a0, r0, &[0.0, x2], false, false);
            let a1 = frozen.query_action().unwrap_or(0);
            let r1 = match perm[a1] {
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
            frozen.step_transition(a1, r1, &[0.0, 0.0], true, false);
            rsum += r0 + r1;
        }
        assert!(
            rsum / 1000.0 >= 0.94,
            "S2-E0 seed={seed} ret={:.3}",
            rsum / 1000.0
        );
    }

    // 2. White-noise silence on 8 dev seeds: 0 authorized units & 0 injected energy.
    for seed in 8340..8348u64 {
        let mut env_rng = seed * 6007 + 1;
        let mut pol_rng = seed * 6007 + 2;
        let mut ag = DynAgent::new(DynConfig::new(3, 3, seed));
        let obs0 = [
            rng_sign(&mut env_rng),
            rng_sign(&mut env_rng),
            rng_sign(&mut env_rng),
        ];
        ag.step_observe(&obs0, None);
        for _ in 0..4_000 {
            let a = select_eps_greedy(&ag, 0.2, 3, &mut pol_rng);
            let r = if (rng_u64(&mut env_rng) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            let nobs = [
                rng_sign(&mut env_rng),
                rng_sign(&mut env_rng),
                rng_sign(&mut env_rng),
            ];
            ag.step_transition(a, r, &nobs, false, true);
        }
        let st = ag.stats();
        assert_eq!(st.auth_unit_count, 0, "WN seed={seed} promoted auth unit");
        assert_eq!(st.ext_injected_total, 0.0, "WN seed={seed} injected energy");
    }
}
