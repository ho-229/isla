//! Stage 14.0 Confirmatory Suite Part B (`R140-4`..`R140-6`, unseen seeds `32300..=32323`):
//! High-load interference & routing (`MB3`, `BA1`, `BA2`), continuous-time & unified action
//! field (`CT1`, `CT2`, `CT4`, `U1`, `U2`, `U3`), and unscheduled embodied recursive
//! bootstrapping (`ABC-1`, `ABC-2`, `ABC-XOR`) + `C3` verbatim disclosure.

use isla_core::{MetaPhaseConfig, MetaPhasePoolAgent};

use super::super::{par_map_seeds, rng_f64, rng_u64};
use super::{
    N24, S140_SEED_BASE, greedy_hit, mean_f, paired_ci, pick_eps, pick_eps_pi, r_sign, r_uni,
};

fn step_cont_plant(p: &mut f64, v: &mut f64, f: f64, dt: f64, rng: &mut u64) {
    let kv = 0.16251892949777494;
    let kp = 0.12783337150988489;
    let av = (-kv * dt).exp();
    let ap = (-kp * dt).exp();
    let kick = if rng_f64(rng) < (dt / 32.0).min(0.5) {
        0.18 * r_sign(rng)
    } else {
        0.0
    };
    *v = (av * *v + (1.0 - av) * f + kick).clamp(-1.0, 1.0);
    *p = (ap * *p + (1.0 - ap) * *v + 0.02 * dt.sqrt() * (2.0 * rng_f64(rng) - 1.0))
        .clamp(-1.0, 1.0);
}

fn eval_cont_frozen(base: &MetaPhasePoolAgent, seed: u64, dt_mode: usize, goal: f64) -> f64 {
    let mut ag = base.clone();
    ag.reset_episode();
    let mut er = seed * 88_117 + 91 + dt_mode as u64 * 17;
    let (mut p, mut v) = (0.0f64, 0.0f64);
    ag.step_observe_dt(&[p, v], 1.0);
    let cands_v: Vec<[f64; 1]> = (-4..=4).map(|i| [0.25 * i as f64]).collect();
    let cands: Vec<&[f64]> = cands_v.iter().map(|c| c.as_slice()).collect();
    let (mut t_phys, mut r_sum, mut dt_sum) = (0.0f64, 0.0, 0.0);
    while t_phys < 1_000.0 {
        let dt = match dt_mode {
            0 => 1.0,
            1 => 0.5,
            _ => 0.5 + rng_f64(&mut er),
        };
        let vals = ag.query_action_values_dt(&cands, 3, dt);
        let best = vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(4, |(i, _)| i);
        let f = cands_v[best][0];
        step_cont_plant(&mut p, &mut v, f, dt, &mut er);
        let r = (1.0 - 2.0 * (p - goal).powi(2)).clamp(0.0, 1.0);
        if t_phys >= 200.0 {
            r_sum += r * dt;
            dt_sum += dt;
        }
        t_phys += dt;
        ag.step_transition_vec_dt(&[f], None, Some(r), &[p, v], dt, false);
    }
    r_sum / dt_sum.max(1e-9)
}

pub(super) fn run_r140_4() -> bool {
    println!(
        "\n--- R140-4: High-Load Interference, Selective Routing, & Poison Recovery (MB3, BA1, BA2, {S140_SEED_BASE}..={}) ---",
        S140_SEED_BASE + (N24 as u64) - 1
    );

    // 4a. MB3 Interleaved selective routing amid 6 distractors
    let dist_mb3: &[(usize, usize, f64)] = &[
        (4, 5, 1.0),
        (4, 6, 1.0),
        (5, 6, 1.0),
        (4, 5, -1.0),
        (4, 7, 1.0),
        (5, 7, 1.0),
    ];
    let run_mb3 = |bus_on: bool| {
        par_map_seeds(N24, |idx| {
            let seed = S140_SEED_BASE + 6_000 + idx as u64;
            let mut cfg = MetaPhaseConfig::new(8, 2, seed);
            cfg.num_assemblies = 24;
            cfg.enable_crystal_bus = bus_on;
            let mut ag = MetaPhasePoolAgent::new(cfg);
            let (mut er, mut pr) = (seed * 53_117 + 19, seed * 19_421 + 5);
            let mut o = std::array::from_fn::<f64, 8, _>(|_| r_sign(&mut er));
            ag.step_observe(&o);
            for &(i, j, sgn) in dist_mb3 {
                for _ in 0..1_280 {
                    let want = usize::from(sgn * o[i] * o[j] > 0.0);
                    let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
                    let r = if act == want { 1.0 } else { -1.0 };
                    o = std::array::from_fn(|_| r_sign(&mut er));
                    ag.step_transition(act, r, &o, true);
                }
            }
            for _ in 0..2_048 {
                let want = usize::from(o[0] * o[1] > 0.0);
                let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                o = std::array::from_fn(|_| r_sign(&mut er));
                ag.step_transition(act, r, &o, true);
            }
            for _ in 0..2_048 {
                let want = usize::from(o[2] * o[3] > 0.0);
                let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                o = std::array::from_fn(|_| r_sign(&mut er));
                ag.step_transition(act, r, &o, true);
            }
            let (mut h1k, mut h4k) = (0.0, 0.0);
            for t in 0..4_096 {
                let want = if o[7] > 0.0 {
                    usize::from(o[0] * o[1] * o[6] > 0.0)
                } else {
                    usize::from(o[2] * o[3] * o[6] > 0.0)
                };
                let q = ag.query_q_values();
                let gh = greedy_hit(&q, want);
                if t < 1_024 {
                    h1k += gh;
                }
                if t >= 3_072 {
                    h4k += gh;
                }
                let act = pick_eps(&q, 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                o = std::array::from_fn(|_| r_sign(&mut er));
                ag.step_transition(act, r, &o, true);
            }
            (100.0 * h1k / 1_024.0, 100.0 * h4k / 1_024.0)
        })
    };
    let mb3_on = run_mb3(true);
    let mb3_off = run_mb3(false);
    let mb3_diffs: Vec<f64> = mb3_on
        .iter()
        .zip(&mb3_off)
        .map(|(a, b)| a.1 - b.1)
        .collect();
    let (m3_d, m3_lo, m3_hi, m3_w, m3_l) = paired_ci(&mb3_diffs);
    let mb3_late = mean_f(mb3_on.iter().map(|r| r.1));
    println!(
        "  4a [MB3 Routing]    : ON={:.1}%/{mb3_late:.1}% OFF={:.1}%/{:.1}% | ON-OFF={m3_d:+.2}pp[{m3_lo:+.2},{m3_hi:+.2}]({m3_w}/{m3_l})",
        mean_f(mb3_on.iter().map(|r| r.0)),
        mean_f(mb3_off.iter().map(|r| r.0)),
        mean_f(mb3_off.iter().map(|r| r.1)),
    );

    // 4b. BA1 20+ distractor flood (Indep & Needle)
    let draw_ba1 = |r: &mut u64| -> [f64; 10] {
        let (x0, x1, x3, x4) = (r_sign(r), r_sign(r), r_sign(r), r_sign(r));
        [
            x0,
            x1,
            x0 * x1,
            x3,
            x4,
            x3 * x4,
            r_sign(r),
            r_sign(r),
            r_sign(r),
            r_sign(r),
        ]
    };
    let dist_ba1: &[(usize, usize, f64)] = &[
        (0, 1, 1.0),
        (0, 1, -1.0),
        (3, 4, 1.0),
        (3, 4, -1.0),
        (0, 3, 1.0),
        (1, 4, 1.0),
        (0, 4, 1.0),
        (1, 3, 1.0),
    ];
    let ba1 = par_map_seeds(N24, |idx| {
        let seed = S140_SEED_BASE + 7_000 + idx as u64;
        let mut cfg = MetaPhaseConfig::new(10, 2, seed);
        cfg.num_assemblies = 24;
        let mut ag = MetaPhasePoolAgent::new(cfg);
        let (mut er, mut pr) = (seed * 31_117 + 7, seed * 19_337 + 13);
        let mut o = draw_ba1(&mut er);
        ag.step_observe(&o);
        for &(i, j, sgn) in dist_ba1 {
            for _ in 0..1_280 {
                let want = usize::from(sgn * o[i] * o[j] > 0.0);
                let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                o = draw_ba1(&mut er);
                ag.step_transition(act, r, &o, true);
            }
        }
        for _ in 0..1_280 {
            let want = usize::from(o[6] * o[7] > 0.0);
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw_ba1(&mut er);
            ag.step_transition(act, r, &o, true);
        }
        let n_lat = ag.stats().active_lateral_senders as f64;
        let mut ag_a = ag.clone();
        let (mut er_a, mut pr_a) = (seed * 77_111 + 3, seed * 53_113 + 5);
        let mut oa = draw_ba1(&mut er_a);
        ag_a.step_observe(&oa);
        let (mut a1k, mut a2k) = (0.0, 0.0);
        for t in 0..2_048 {
            let want = usize::from(oa[8] * oa[9] > 0.0);
            let q = ag_a.query_q_values();
            if t < 1_024 {
                a1k += greedy_hit(&q, want);
            } else {
                a2k += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr_a);
            let r = if act == want { 1.0 } else { -1.0 };
            oa = draw_ba1(&mut er_a);
            ag_a.step_transition(act, r, &oa, true);
        }
        let mut ag_b = ag;
        let (mut er_b, mut pr_b) = (seed * 88_223 + 11, seed * 61_331 + 17);
        let mut ob = draw_ba1(&mut er_b);
        ag_b.step_observe(&ob);
        let (mut b1k, mut b2k) = (0.0, 0.0);
        for t in 0..2_048 {
            let want = usize::from(ob[6] * ob[7] * ob[8] > 0.0);
            let q = ag_b.query_q_values();
            if t < 1_024 {
                b1k += greedy_hit(&q, want);
            } else {
                b2k += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr_b);
            let r = if act == want { 1.0 } else { -1.0 };
            ob = draw_ba1(&mut er_b);
            ag_b.step_transition(act, r, &ob, true);
        }
        (
            n_lat,
            100.0 * a1k / 1_024.0,
            100.0 * a2k / 1_024.0,
            100.0 * b1k / 1_024.0,
            100.0 * b2k / 1_024.0,
        )
    });
    let (ba1_indep, ba1_needle) = (
        mean_f(ba1.iter().map(|r| r.2)),
        mean_f(ba1.iter().map(|r| r.4)),
    );
    println!(
        "  4b [BA1 20+ Flood]  : latSnd={:.1} | Indep={:.1}%/{ba1_indep:.1}% | Needle={:.1}%/{ba1_needle:.1}%",
        mean_f(ba1.iter().map(|r| r.0)),
        mean_f(ba1.iter().map(|r| r.1)),
        mean_f(ba1.iter().map(|r| r.3)),
    );

    // 4c. BA2 Mid-life poisoned sender + revisit
    let ba2 = par_map_seeds(N24, |idx| {
        let seed = S140_SEED_BASE + 8_000 + idx as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(6, 2, seed));
        let (mut er, mut pr) = (seed * 41_117 + 9, seed * 29_333 + 11);
        let draw = |r: &mut u64, flip_o2: bool| -> [f64; 6] {
            let (x0, x1) = (r_sign(r), r_sign(r));
            [
                x0,
                x1,
                if flip_o2 { -x0 * x1 } else { x0 * x1 },
                r_sign(r),
                r_sign(r),
                r_sign(r),
            ]
        };
        let mut o = draw(&mut er, false);
        ag.step_observe(&o);
        for _ in 0..2_048 {
            let want = usize::from(o[0] * o[1] > 0.0);
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw(&mut er, false);
            ag.step_transition(act, r, &o, true);
        }
        let mut p2 = 0.0;
        for t in 0..2_048 {
            let want = usize::from(o[0] * o[1] * o[3] > 0.0);
            let q = ag.query_q_values();
            if t >= 1_536 {
                p2 += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw(&mut er, false);
            ag.step_transition(act, r, &o, true);
        }
        let mut p3l = 0.0;
        for t in 0..2_560 {
            let want = usize::from(o[4] * o[5] > 0.0);
            let q = ag.query_q_values();
            if t >= 2_048 {
                p3l += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw(&mut er, true);
            ag.step_transition(act, r, &o, true);
        }
        let mut p4l = 0.0;
        for t in 0..2_048 {
            let want = usize::from(o[0] * o[1] * o[3] > 0.0);
            let q = ag.query_q_values();
            if t >= 1_536 {
                p4l += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw(&mut er, false);
            ag.step_transition(act, r, &o, true);
        }
        (100.0 * p2 / 512.0, 100.0 * p3l / 512.0, 100.0 * p4l / 512.0)
    });
    let (ba2_p2, ba2_p3, ba2_p4) = (
        mean_f(ba2.iter().map(|r| r.0)),
        mean_f(ba2.iter().map(|r| r.1)),
        mean_f(ba2.iter().map(|r| r.2)),
    );
    println!(
        "  4c [BA2 Poison]     : Ph2(C)={ba2_p2:.1}% | Ph3-Poison={ba2_p3:.1}% | Ph4-Revisit={ba2_p4:.1}%"
    );

    let pass = mb3_late >= 94.0
        && m3_d >= 20.0
        && m3_lo > 0.0
        && ba1_indep >= 84.0
        && ba1_needle >= 58.0
        && ba2_p2 >= 95.0
        && ba2_p3 >= 98.0
        && ba2_p4 >= 98.0;
    println!("  => R140-4: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

pub(super) fn run_r140_5() -> bool {
    println!(
        "\n--- R140-5: Continuous-Time Invariance, Drift Silence, & Unified Action Field (CT1, CT2, U1, U2, U3, CT4, {S140_SEED_BASE}..={}) ---",
        S140_SEED_BASE + (N24 as u64) - 1
    );

    // 5a. CT1 across 4 clock regimes
    let mut ct1_min_r2 = 1.0f64;
    for &(lbl, dt_mode) in &[
        ("dt=1.0", 0usize),
        ("dt=0.5", 1usize),
        ("dt=0.25", 2usize),
        ("jitter", 3usize),
    ] {
        let rows = par_map_seeds(N24, |i| {
            let seed = S140_SEED_BASE + 9_000 + dt_mode as u64 * 100 + i as u64;
            let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(3, 1, seed));
            let mut er = seed * 21_113 + 7;
            let (mut p, mut v, mut t_phys) = (0.0f64, 0.0f64, 0.0f64);
            ag.step_observe_dt(&[p, v, 0.0], 1.0);
            while t_phys < 4_000.0 {
                let dt = match dt_mode {
                    0 => 1.0,
                    1 => 0.5,
                    2 => 0.25,
                    _ => 0.4 + 1.2 * rng_f64(&mut er),
                };
                let f = r_uni(&mut er);
                step_cont_plant(&mut p, &mut v, f, dt, &mut er);
                t_phys += dt;
                let wave = (0.20 * t_phys).sin();
                ag.step_transition_vec_dt(&[f], Some(&[0.0]), None, &[p, v, wave], dt, true);
            }
            let st = ag.stats();
            (st.channel_r2[0] + st.channel_r2[1] + st.channel_r2[2]) / 3.0
        });
        let mr2 = mean_f(rows.into_iter());
        ct1_min_r2 = ct1_min_r2.min(mr2);
        println!("  5a [CT1 {lbl:<7}]    : mean_R2(p,v,wave)={mr2:.3}");
    }

    // 5b. CT2 Train fixed dt=1.0 -> zero-shot frozen cross-dt transfer (dt=1.0, dt=0.5, jitter)
    let cands_v: Vec<[f64; 1]> = (-4..=4).map(|i| [0.25 * i as f64]).collect();
    let cands: Vec<&[f64]> = cands_v.iter().map(|c| c.as_slice()).collect();
    let ct2 = par_map_seeds(N24, |i| {
        let seed = S140_SEED_BASE + 10_000 + i as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(2, 1, seed));
        let (mut er, mut pr) = (seed * 33_331 + 19, seed * 71_711 + 5);
        let (mut p, mut v, mut t_phys) = (0.0f64, 0.0f64, 0.0f64);
        ag.step_observe_dt(&[p, v], 1.0);
        while t_phys < 8_000.0 {
            let dt = 1.0;
            let goal = if t_phys < 4_000.0 { 0.45 } else { -0.45 };
            let vals = ag.query_action_values_dt(&cands, 3, dt);
            let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let tied = !mx.is_finite() || (mx - mn).abs() <= 1e-12;
            let best = vals
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(4, |(idx, _)| idx);
            let pick = if tied || rng_f64(&mut pr) < 0.15 {
                (rng_u64(&mut pr) as usize) % cands.len()
            } else {
                best
            };
            let f = cands_v[pick][0];
            let mu = if tied { 0.0 } else { 0.85 * cands_v[best][0] };
            step_cont_plant(&mut p, &mut v, f, dt, &mut er);
            let r = (1.0 - 2.0 * (p - goal).powi(2)).clamp(0.0, 1.0);
            t_phys += dt;
            ag.step_transition_vec_dt(&[f], Some(&[mu]), Some(r), &[p, v], dt, true);
        }
        (
            eval_cont_frozen(&ag, seed, 0, -0.45),
            eval_cont_frozen(&ag, seed, 1, -0.45),
            eval_cont_frozen(&ag, seed, 2, -0.45),
        )
    });
    let (ct2_10, ct2_05, ct2_jt) = (
        mean_f(ct2.iter().map(|r| r.0)),
        mean_f(ct2.iter().map(|r| r.1)),
        mean_f(ct2.iter().map(|r| r.2)),
    );
    println!("  5b [CT2 ZeroShot]   : dt=1.0:{ct2_10:.3} dt=0.5:{ct2_05:.3} jitter:{ct2_jt:.3}");

    // 5c. U1 AR(1) rho=0.90 drift silence (zero f_auto)
    let u1 = par_map_seeds(N24, |i| {
        let seed = S140_SEED_BASE + 11_000 + i as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 2, seed));
        let (mut er, mut pr) = (seed * 17_117 + 5, seed * 31_337 + 11);
        let mut obs = [r_sign(&mut er); 4];
        ag.step_observe(&obs);
        for _ in 0..2_048 {
            let (act, pi) = pick_eps_pi(&ag.query_q_values(), 0.15, &mut pr);
            let r = if act == usize::from(obs[0] * obs[1] > 0.0) {
                1.0
            } else {
                -1.0
            };
            obs = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition_with_policy(act, Some(&pi), Some(r), &obs, true);
        }
        let (mut ar_o, mut r1) = ([0.0f64; 4], 0.0f64);
        let (mut gate_steps, mut tot, mut dq2) = (0usize, 0usize, 0.0);
        for t in 0..4_096 {
            let (act, pi) = pick_eps_pi(&ag.query_q_values(), 0.15, &mut pr);
            r1 = 0.90 * r1 + 0.43589 * r_uni(&mut er);
            for v in &mut ar_o {
                *v = (0.90 * *v + 0.43589 * r_uni(&mut er)).clamp(-1.0, 1.0);
            }
            ag.step_transition_with_policy(act, Some(&pi), Some(r1), &ar_o, true);
            if t >= 512 {
                if ag.stats().util_act_gate >= 0.5 {
                    gate_steps += 1;
                }
                let qn = ag.query_q_values();
                dq2 += (qn[1] - qn[0]).powi(2);
                tot += 1;
            }
        }
        (
            100.0 * gate_steps as f64 / tot as f64,
            (dq2 / tot as f64).sqrt(),
        )
    });
    let (u1_gate, u1_rms) = (
        mean_f(u1.iter().map(|r| r.0)),
        mean_f(u1.iter().map(|r| r.1)),
    );
    println!("  5c [U1 AR(1) Drift] : actGate>=0.5={u1_gate:.2}% dQ_RMS={u1_rms:.4}");

    // 5d. U2 State-Only TD=ON + 3-Action Biased Origin [0, 0.15, 0.85]
    let u2_st = par_map_seeds(N24, |i| {
        let seed = S140_SEED_BASE + 12_000 + i as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 2, seed));
        let (mut er, mut pr) = (seed * 23_117 + 3, seed * 37_777 + 17);
        let mut o = std::array::from_fn::<f64, 4, _>(|_| r_sign(&mut er));
        ag.step_observe(&o);
        let (mut dq2, mut n) = (0.0, 0usize);
        for t in 0..4_096 {
            let q = ag.query_q_values();
            if t >= 3_072 {
                dq2 += (q[1] - q[0]).powi(2);
                n += 1;
            }
            let (act, pi) = pick_eps_pi(&q, 0.15, &mut pr);
            let r = o[0] * o[1];
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition_with_policy(act, Some(&pi), Some(r), &o, true);
        }
        (dq2 / n as f64).sqrt()
    });
    let u2_3a = par_map_seeds(N24, |i| {
        let seed = S140_SEED_BASE + 13_000 + i as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 3, seed));
        let (mut er, mut pr) = (seed * 19_117 + 11, seed * 47_777 + 23);
        let mut o = std::array::from_fn::<f64, 4, _>(|_| r_sign(&mut er));
        ag.step_observe(&o);
        let pi = [0.0, 0.15, 0.85];
        let (mut hit, mut n, mut max_q0) = (0.0, 0usize, 0.0f64);
        for t in 0..4_096 {
            let q = ag.query_q_values();
            max_q0 = max_q0.max(q[0].abs());
            let want = if o[2] * o[3] > 0.0 { 1 } else { 2 };
            if t >= 3_072 {
                hit += if (q[1] - q[2]).abs() <= 1e-12 {
                    0.5
                } else {
                    f64::from((if q[1] > q[2] { 1 } else { 2 }) == want)
                };
                n += 1;
            }
            let act = if rng_f64(&mut pr) < 0.15 { 1 } else { 2 };
            let r = 3.0 * (o[0] * o[1]) + if act == want { 1.0 } else { -1.0 };
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition_with_policy(act, Some(&pi), Some(r), &o, true);
        }
        (100.0 * hit / n as f64, max_q0)
    });
    let u2_rms = mean_f(u2_st.into_iter());
    let u2_hit = mean_f(u2_3a.iter().map(|r| r.0));
    let u2_q0 = u2_3a.iter().map(|r| r.1).fold(0.0f64, f64::max);
    println!(
        "  5d [U2 State/3Act]  : StateOnly_rms={u2_rms:.4} | 3Act_Hit={u2_hit:.2}% max|Q[0]|={u2_q0:.3e}"
    );

    // 5e. U3a continuous 1D thrust & CT4 zero-knob posterior exploration
    let u3a = par_map_seeds(N24, |i| {
        let seed = S140_SEED_BASE + 14_000 + i as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 1, seed));
        let (mut er, mut pr) = (seed * 51_117 + 7, seed * 31_337 + 19);
        let (mut p, mut v) = (0.0f64, 0.0f64);
        let mut obs = [p, v, r_sign(&mut er), r_sign(&mut er)];
        ag.step_observe(&obs);
        let (mut p1, mut p1n, mut p2, mut p2n) = (0.0, 0usize, 0.0, 0usize);
        for t in 0..12_000usize {
            let goal = if t < 6_000 { 0.45 } else { -0.45 };
            let vals = ag.query_action_values(&cands, 3);
            let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let tied = !mx.is_finite() || (mx - mn).abs() <= 1e-12;
            let best_f = if tied {
                0.0
            } else {
                let bi = vals
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(4, |(idx, _)| idx);
                cands_v[bi][0]
            };
            let mu = if tied { 0.0 } else { 0.85 * best_f };
            let f_exec = if tied || rng_f64(&mut pr) < 0.15 {
                r_uni(&mut pr)
            } else {
                best_f
            };
            let kick = if rng_f64(&mut er) < 1.0 / 32.0 {
                0.18 * r_sign(&mut er)
            } else {
                0.0
            };
            v = (0.85 * v + 0.15 * f_exec + kick).clamp(-1.0, 1.0);
            p = (0.88 * p + 0.12 * v + 0.02 * r_uni(&mut er)).clamp(-1.0, 1.0);
            let r = (1.0 - 2.0 * (p - goal).powi(2)).clamp(0.0, 1.0);
            if (4_000..6_000).contains(&t) {
                p1 += r;
                p1n += 1;
            } else if (10_000..12_000).contains(&t) {
                p2 += r;
                p2n += 1;
            }
            obs = [p, v, r_sign(&mut er), r_sign(&mut er)];
            ag.step_transition_vec(&[f_exec], Some(&[mu]), Some(r), &obs, true);
        }
        (p1 / p1n as f64, p2 / p2n as f64)
    });
    let ct4 = par_map_seeds(N24, |i| {
        let seed = S140_SEED_BASE + 15_000 + i as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(2, 1, seed));
        let mut er = seed * 61_117 + 43;
        let (mut p, mut v) = (0.0f64, 0.0f64);
        ag.step_observe(&[p, v]);
        let (mut r_tot, mut sp_calm, mut nc, mut sp_wn, mut nw) = (0.0, 0.0, 0usize, 0.0, 0usize);
        for t in 0..12_000usize {
            let blk = (t / 2_000) % 3;
            let in_blk = t % 2_000;
            let pick = ag.choose_action_vec_dt(&cands, 3, 1.0);
            let f = cands_v[pick][0];
            step_cont_plant(&mut p, &mut v, f, 1.0, &mut er);
            let r = if blk == 2 {
                0.5 + 0.5 * r_sign(&mut er)
            } else {
                let goal = if blk == 0 { 0.45 } else { -0.45 };
                (1.0 - 2.0 * (p - goal).powi(2)).clamp(0.0, 1.0)
            };
            if t >= 4_000 {
                r_tot += r;
                let sp = ag.stats().applied_spont;
                if blk == 2 {
                    sp_wn += sp;
                    nw += 1;
                } else if in_blk >= 1_000 {
                    sp_calm += sp;
                    nc += 1;
                }
            }
            ag.step_transition_vec(&[f], None, Some(r), &[p, v], true);
        }
        (
            r_tot / 8_000.0,
            sp_calm / nc.max(1) as f64,
            sp_wn / nw.max(1) as f64,
        )
    });
    let (u3_p1, u3_p2) = (
        mean_f(u3a.iter().map(|r| r.0)),
        mean_f(u3a.iter().map(|r| r.1)),
    );
    let (ct4_r, ct4_calm, ct4_wn) = (
        mean_f(ct4.iter().map(|r| r.0)),
        mean_f(ct4.iter().map(|r| r.1)),
        mean_f(ct4.iter().map(|r| r.2)),
    );
    println!(
        "  5e [U3/CT4 Cont]    : U3a Ph1={u3_p1:.3} Ph2={u3_p2:.3} | CT4 MeanR={ct4_r:.4} spont(calm={ct4_calm:.3}, WN={ct4_wn:.3})"
    );

    let pass = ct1_min_r2 >= 0.90
        && ct2_10 >= 0.92
        && ct2_05 >= 0.92
        && ct2_jt >= 0.92
        && u1_gate <= 1.0
        && u1_rms <= 0.03
        && u2_rms <= 0.01
        && u2_hit >= 97.0
        && u2_q0 == 0.0
        && u3_p1 >= 0.92
        && u3_p2 >= 0.90
        && ct4_r >= 0.68
        && ct4_wn > ct4_calm + 0.30;
    println!("  => R140-5: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

pub(super) fn run_r140_6() -> bool {
    println!(
        "\n--- R140-6: Unscheduled Embodied Bootstrapping (ABC-1, ABC-2, ABC-XOR) + C3 Disclosure ({S140_SEED_BASE}..={}) ---",
        S140_SEED_BASE + (N24 as u64) - 1
    );
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Pulse {
        Motor,
        B,
        C,
    }
    #[derive(Clone, Copy)]
    enum ObsMode {
        Natural,
        EqNorm,
        XorCue,
    }
    #[derive(Clone, Copy)]
    struct Draw {
        noise: f64,
        pulse: bool,
        high: bool,
        signs: [f64; 5],
        xor_base: [f64; 2],
    }
    let make_tape = |seed: u64, len: usize| -> Vec<Draw> {
        let mut st = seed.wrapping_mul(0xd1342543de82ef95);
        let mut xs = (seed ^ 0x55aa_1357_9bdf_2468).wrapping_mul(0x9e3779b97f4a7c15);
        let nxt = |s: &mut u64| {
            *s = s.wrapping_add(0x9e3779b97f4a7c15);
            let z = (*s ^ (*s >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
        };
        (0..len)
            .map(|_| Draw {
                noise: 0.02 * (nxt(&mut st) - 0.5),
                pulse: nxt(&mut st) < 0.45,
                high: nxt(&mut st) < 0.5,
                signs: std::array::from_fn(|_| if nxt(&mut st) < 0.5 { -1.0 } else { 1.0 }),
                xor_base: std::array::from_fn(|_| if nxt(&mut xs) < 0.5 { -1.0 } else { 1.0 }),
            })
            .collect()
    };

    let run_abc = |mode: ObsMode, seed_off: u64| {
        const T_ABC: usize = 24_576;
        const G: f64 = 0.46;
        par_map_seeds(N24, |i| {
            let seed = S140_SEED_BASE + seed_off + i as u64;
            let draws = make_tape(seed, T_ABC + 1);
            let od = match mode {
                ObsMode::Natural => 7,
                ObsMode::EqNorm => 9,
                ObsMode::XorCue => 11,
            };
            let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(od, 2, seed));
            let (mut p, mut v, mut hold, mut charge) = (0.0f64, 0.0f64, 0usize, 0.0f64);
            let mut pr = seed * 31_337 + 407;
            let obs_of = |p: f64, v: f64, d: &Draw, pulse: Pulse| -> Vec<f64> {
                match mode {
                    ObsMode::Natural => {
                        let mut o = vec![p, v, 0.0, 0.0, 0.0, 0.0, 0.0];
                        if pulse != Pulse::Motor {
                            o[2..6].copy_from_slice(&d.signs[..4]);
                        }
                        if pulse == Pulse::C {
                            o[6] = d.signs[4];
                        }
                        o
                    }
                    ObsMode::EqNorm => {
                        let (m0, m1) = match pulse {
                            Pulse::Motor => (-1.0, -1.0),
                            Pulse::B => (1.0, -1.0),
                            Pulse::C => (1.0, 1.0),
                        };
                        vec![
                            p, v, d.signs[0], d.signs[1], d.signs[2], d.signs[3], d.signs[4], m0,
                            m1,
                        ]
                    }
                    ObsMode::XorCue => {
                        let (m0, m2) = (d.xor_base[0], d.xor_base[1]);
                        let (m1, m3) = match pulse {
                            Pulse::Motor => (m0, m2),
                            Pulse::B => (-m0, m2),
                            Pulse::C => (-m0, -m2),
                        };
                        vec![
                            p, v, d.signs[0], d.signs[1], d.signs[2], d.signs[3], d.signs[4], m0,
                            m1, m2, m3,
                        ]
                    }
                }
            };
            let nat_p = |hold: usize, charge: f64, d: &Draw| -> Pulse {
                if !d.pulse || hold < 24 {
                    Pulse::Motor
                } else if d.high && charge > 0.75 {
                    Pulse::C
                } else {
                    Pulse::B
                }
            };
            let mut pulse = nat_p(hold, charge, &draws[0]);
            ag.step_observe(&obs_of(p, v, &draws[0], pulse));
            let (mut a, mut c, mut lc, mut lch) = (0usize, 0usize, 0usize, 0usize);
            let (mut wa, mut wb, mut wbh, mut wc, mut wch) = (
                [0usize; 6],
                [0usize; 6],
                [0usize; 6],
                [0usize; 6],
                [0usize; 6],
            );
            for (t, d) in draws[..T_ABC].iter().enumerate() {
                let wanted = usize::from(
                    if pulse == Pulse::C {
                        d.signs[0] * d.signs[1] * d.signs[4]
                    } else {
                        d.signs[0] * d.signs[1]
                    } > 0.0,
                );
                let act = pick_eps(&ag.query_plan_values(3), 0.15, &mut pr);
                let ready = hold >= 24;
                let ok = act == wanted;
                if pulse == Pulse::Motor {
                    v += 0.15 * (2.0 * act as f64 - 1.0 - v);
                }
                p = 0.88 * p + 0.12 * v + d.noise;
                hold = if (p - G).abs() < 0.14 { hold + 1 } else { 0 };
                let hit = f64::from(ok);
                if pulse == Pulse::B {
                    charge += (hit - charge) / 12.0;
                }
                if hold < 24 {
                    charge *= 0.92;
                }
                let r = match pulse {
                    Pulse::Motor => 0.5 * (1.0 - 2.0 * (p - G).powi(2)).clamp(0.0, 1.0),
                    Pulse::B => 0.25 + 0.5 * hit,
                    Pulse::C => 0.25 + 0.75 * hit,
                };
                a += usize::from(ready);
                c += usize::from(pulse == Pulse::C);
                if t + 8_192 >= T_ABC && pulse == Pulse::C {
                    lc += 1;
                    lch += usize::from(ok);
                }
                let wi = (t / 4_096).min(5);
                wa[wi] += usize::from(ready);
                wb[wi] += usize::from(pulse == Pulse::B);
                wbh[wi] += usize::from(pulse == Pulse::B && ok);
                wc[wi] += usize::from(pulse == Pulse::C);
                wch[wi] += usize::from(pulse == Pulse::C && ok);
                pulse = nat_p(hold, charge, &draws[t + 1]);
                ag.step_transition(act, r, &obs_of(p, v, &draws[t + 1], pulse), true);
            }
            let (mut streak, mut sustain) = (0usize, false);
            for wi in 0..6 {
                let ok = wa[wi] * 4 >= 4_096
                    && wb[wi] >= 128
                    && wc[wi] >= 128
                    && wbh[wi] * 4 >= wb[wi] * 3
                    && wch[wi] * 4 >= wc[wi] * 3;
                streak = if ok { streak + 1 } else { 0 };
                if streak >= 2 {
                    sustain = true;
                }
            }
            (
                100.0 * a as f64 / T_ABC as f64,
                c as f64,
                if lc > 0 {
                    100.0 * lch as f64 / lc as f64
                } else {
                    f64::NAN
                },
                usize::from(sustain),
            )
        })
    };

    let r_abc1 = run_abc(ObsMode::Natural, 16_000);
    let r_abc2 = run_abc(ObsMode::EqNorm, 17_000);
    let r_abcx = run_abc(ObsMode::XorCue, 18_000);
    let (ok1, lc1) = (
        r_abc1.iter().map(|r| r.3).sum::<usize>(),
        mean_f(r_abc1.iter().map(|r| r.2)),
    );
    let (ok2, lc2) = (
        r_abc2.iter().map(|r| r.3).sum::<usize>(),
        mean_f(r_abc2.iter().map(|r| r.2)),
    );
    let (okx, lcx) = (
        r_abcx.iter().map(|r| r.3).sum::<usize>(),
        mean_f(r_abcx.iter().map(|r| r.2)),
    );
    println!(
        "  6a [ABC-1 Natural]  : A={:.1}% C={:.1} lC={lc1:.1}% OK={ok1}/{N24}",
        mean_f(r_abc1.iter().map(|r| r.0)),
        mean_f(r_abc1.iter().map(|r| r.1)),
    );
    println!(
        "  6b [ABC-2 EqNorm]   : A={:.1}% C={:.1} lC={lc2:.1}% OK={ok2}/{N24}",
        mean_f(r_abc2.iter().map(|r| r.0)),
        mean_f(r_abc2.iter().map(|r| r.1)),
    );
    println!(
        "  6c [ABC-XOR Hidden] : A={:.1}% C={:.1} lC={lcx:.1}% OK={okx}/{N24}",
        mean_f(r_abcx.iter().map(|r| r.0)),
        mean_f(r_abcx.iter().map(|r| r.1)),
    );

    // 6d. C3 11-step occluded curtain intercept (honest verbatim disclosure, NOT gated)
    let c3 = par_map_seeds(N24, |i| {
        let seed = S140_SEED_BASE + 19_000 + i as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(5, 3, seed));
        let (mut er, mut pr) = (seed * 77_773 + 919, seed * 31_337 + 99);
        let (mut py, mut pv) = (0.0f64, 0.0f64);
        let mut k_st = -(4 + (rng_u64(&mut er) as i32 % 7));
        let mut y_tgt = 0.55 * r_sign(&mut er);
        let mut obs = [0.0, 0.0, 0.0, -1.0, r_sign(&mut er)];
        ag.step_observe(&obs);
        let (mut cok, mut cn, mut ae) = (0.0, 0usize, 0.0);
        for t in 0..24_000usize {
            let in_arr = (11..=13).contains(&k_st);
            let vals = ag.query_plan_values(3);
            let (act, pi) = pick_eps_pi(&vals, 0.15, &mut pr);
            let u = match act {
                0 => -1.0,
                2 => 1.0,
                _ => 0.0,
            };
            pv = (0.72 * pv + 0.22 * u).clamp(-1.0, 1.0);
            py = (0.88 * py + 0.30 * pv).clamp(-1.0, 1.0);
            let r = if in_arr {
                1.5 * (1.0 - 2.0 * (py - y_tgt).powi(2)).clamp(-1.0, 1.0)
            } else {
                0.18 * (1.0 - 2.0 * py * py).clamp(-1.0, 1.0)
            };
            if t >= 18_000 && in_arr {
                cok += f64::from((py - y_tgt).abs() <= 0.28);
                ae += (py - y_tgt).abs();
                cn += 1;
            }
            k_st += 1;
            if k_st >= 18 {
                k_st = -(4 + (rng_u64(&mut er) as i32 % 7));
                y_tgt = 0.55 * r_sign(&mut er);
            }
            let (o2, o3) = if k_st == 0 { (y_tgt, 1.0) } else { (0.0, -1.0) };
            obs = [py, pv, o2, o3, r_sign(&mut er)];
            ag.step_transition_with_policy(act, Some(&pi), Some(r), &obs, true);
        }
        (100.0 * cok / cn.max(1) as f64, ae / cn.max(1) as f64)
    });
    let c3_ge70 = c3.iter().filter(|r| r.0 >= 70.0).count();
    println!(
        "  6d [C3 Disclosed]   : Catch={:.1}% (>=70%:{c3_ge70}/{N24}) ArrMAE={:.3}",
        mean_f(c3.iter().map(|r| r.0)),
        mean_f(c3.iter().map(|r| r.1)),
    );

    let pass = ok1 >= 16 && lc1 >= 80.0 && ok2 >= 16 && lc2 >= 80.0 && okx >= 4 && lcx >= 62.0;
    println!("  => R140-6: {}", if pass { "PASS" } else { "FAIL" });
    pass
}
