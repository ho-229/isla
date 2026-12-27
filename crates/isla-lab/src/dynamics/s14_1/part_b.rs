//! Stage 14.1 Confirmatory Suite Part B:
//!   - `R141-4`: Multi-Hop Recursive Bootstrapping (`MB1`, `MB2`) + Frozen `PeerLesion`
//!   - `R141-5`: Noise Silence (`U1`, `U2`, `SP3`) + Frozen `T3` Revisit
//!   - `R141-6`: Continuous-Time Zero-Shot Cross-`dt` Transfer (`CT2`)

use isla_core::{MetaPhaseConfig, MetaPhasePoolAgent, PeerLesion};

use super::{
    N24, S141_SEED_BASE, greedy_hit, mean_f, paired_ci, pick_eps, pick_eps_pi, r_gauss, r_sign,
    r_uni,
};
use crate::dynamics::{par_map_seeds, rng_f64, rng_u64};

pub(super) fn run_r141_4() -> bool {
    println!(
        "\n--- R141-4: Multi-Hop Recursive Bootstrapping (MB1 & MB2) + Frozen PeerLesion ({S141_SEED_BASE}..={}) ---",
        S141_SEED_BASE + (N24 as u64) - 1
    );
    let les_full = PeerLesion::default();
    let les_sp2sp = PeerLesion {
        cut_spatial_to_spatial: true,
        ..Default::default()
    };
    let les_1pass = PeerLesion {
        max_lat_passes: Some(1),
        ..Default::default()
    };
    let les_all = PeerLesion {
        cut_all_lateral: true,
        ..Default::default()
    };

    // 4a. MB1: L0 -> L1 -> L2 -> L3 (5-XOR)
    let run_mb1_arm = |seed: u64, mode: usize| -> (f64, f64, f64, f64, f64) {
        let mut cfg = MetaPhaseConfig::new(10, 2, seed);
        cfg.num_assemblies = 24;
        if mode == 2 {
            cfg.enable_crystal_bus = false;
        }
        let mut ag = MetaPhasePoolAgent::new(cfg);
        let (mut er, mut pr) = (seed * 31_337 + 17, seed * 19_137 + 3);
        let draw_p1 = |r: &mut u64| -> [f64; 10] {
            let (x0, x1, x3, x5, x6, x7, x8) = (
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
            );
            [
                x0,
                x1,
                x0 * x1,
                x3,
                0.0,
                x5,
                x6,
                x7,
                x8,
                r_gauss(r).clamp(-1.0, 1.0),
            ]
        };
        let mut o = draw_p1(&mut er);
        ag.step_observe(&o);
        for _ in 0..2_560 {
            o = draw_p1(&mut er);
            ag.step_transition_opt(0, None, &o, true);
        }
        let draw_p2 = |r: &mut u64| -> [f64; 10] {
            let (x0, x1, x3, x5, x6, x7, x8) = (
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
            );
            let s4 = if mode == 1 {
                x7 * x8
            } else {
                x0 * x1 * x3 * x5
            };
            [
                x0,
                x1,
                0.0,
                x3,
                s4,
                x5,
                x6,
                x7,
                x8,
                r_gauss(r).clamp(-1.0, 1.0),
            ]
        };
        for _ in 0..3_000 {
            o = draw_p2(&mut er);
            ag.step_transition_opt(0, None, &o, true);
        }
        let mut er3 = seed * 99_111 + 29;
        let draw_p3 = |r: &mut u64| -> ([f64; 10], usize) {
            let (x0, x1, x3, x5, x6, x7, x8) = (
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
            );
            let want = usize::from(x0 * x1 * x3 * x5 * x6 > 0.0);
            (
                [
                    x0,
                    x1,
                    0.0,
                    x3,
                    0.0,
                    x5,
                    x6,
                    x7,
                    x8,
                    r_gauss(r).clamp(-1.0, 1.0),
                ],
                want,
            )
        };
        let (mut o3, mut want) = draw_p3(&mut er3);
        ag.step_observe(&o3);
        let mut hl = 0.0;
        for t in 0..2_048 {
            let q = ag.query_q_values();
            if t >= 1_536 {
                hl += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            let nxt = draw_p3(&mut er3);
            o3 = nxt.0;
            want = nxt.1;
            ag.step_transition(act, r, &o3, true);
        }
        if mode != 0 {
            return (100.0 * hl / 512.0, 0.0, 0.0, 0.0, 0.0);
        }
        let (mut ff, mut fsp, mut f1p, mut fal) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..256 {
            let (oe, we) = draw_p3(&mut er3);
            ag.step_transition_vec(&[0.0, 0.0], None, None, &oe, false);
            ff += greedy_hit(&ag.query_q_values_lesioned(les_full), we);
            fsp += greedy_hit(&ag.query_q_values_lesioned(les_sp2sp), we);
            f1p += greedy_hit(&ag.query_q_values_lesioned(les_1pass), we);
            fal += greedy_hit(&ag.query_q_values_lesioned(les_all), we);
        }
        (
            100.0 * hl / 512.0,
            100.0 * ff / 256.0,
            100.0 * fsp / 256.0,
            100.0 * f1p / 256.0,
            100.0 * fal / 256.0,
        )
    };
    let mb1 = par_map_seeds(N24, |idx| {
        let seed = S141_SEED_BASE + 6_000 + idx as u64;
        (run_mb1_arm(seed, 0), run_mb1_arm(seed, 1).0)
    });
    let m1_late = mean_f(mb1.iter().map(|r| r.0.0));
    let m1_unrel = mean_f(mb1.iter().map(|r| r.1));
    let m1_diffs: Vec<f64> = mb1.iter().map(|r| r.0.0 - r.1).collect();
    let (m1_d, m1_lo, m1_hi, m1_w, m1_l) = paired_ci(&m1_diffs);
    let (m1_ff, m1_fsp, m1_f1p, m1_fal) = (
        mean_f(mb1.iter().map(|r| r.0.1)),
        mean_f(mb1.iter().map(|r| r.0.2)),
        mean_f(mb1.iter().map(|r| r.0.3)),
        mean_f(mb1.iter().map(|r| r.0.4)),
    );
    println!(
        "  4a [MB1 Full]       : late={m1_late:.1}% Unrel={m1_unrel:.1}% | Full-Unrel={m1_d:+.2}pp[{m1_lo:+.2},{m1_hi:+.2}]({m1_w}/{m1_l})"
    );
    println!(
        "  4a [MB1 FrozenLes]  : full={m1_ff:.2}% cut_sp2sp={m1_fsp:.2}% 1pass={m1_f1p:.2}% cut_all={m1_fal:.2}%"
    );

    // 4b. MB2: U1 -> U2 -> U3 (4-XOR)
    let run_mb2_arm = |seed: u64, unrel: bool| -> (f64, f64, f64, f64, f64) {
        let mut cfg = MetaPhaseConfig::new(6, 2, seed);
        cfg.num_assemblies = 24;
        let mut ag = MetaPhasePoolAgent::new(cfg);
        let (mut er, mut pr) = (seed * 41_333 + 17, seed * 29_111 + 3);
        let mut o = std::array::from_fn::<f64, 6, _>(|_| r_sign(&mut er));
        ag.step_observe(&o);
        for _ in 0..2_560 {
            let want = usize::from(o[0] * o[1] > 0.0);
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition(act, r, &o, true);
        }
        for _ in 0..2_560 {
            let want = if unrel {
                usize::from(o[4] * o[5] > 0.0)
            } else {
                usize::from(o[0] * o[1] * o[2] > 0.0)
            };
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition(act, r, &o, true);
        }
        let mut h2k = 0.0;
        for t in 0..2_048 {
            let want = usize::from(o[0] * o[1] * o[2] * o[3] > 0.0);
            let q = ag.query_q_values();
            if t >= 1_024 {
                h2k += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition(act, r, &o, true);
        }
        if unrel {
            return (100.0 * h2k / 1_024.0, 0.0, 0.0, 0.0, 0.0);
        }
        let (mut ff, mut fsp, mut f1p, mut fal) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..256 {
            let oe = std::array::from_fn::<f64, 6, _>(|_| r_sign(&mut er));
            let we = usize::from(oe[0] * oe[1] * oe[2] * oe[3] > 0.0);
            ag.step_transition_vec(&[0.0, 0.0], None, None, &oe, false);
            ff += greedy_hit(&ag.query_q_values_lesioned(les_full), we);
            fsp += greedy_hit(&ag.query_q_values_lesioned(les_sp2sp), we);
            f1p += greedy_hit(&ag.query_q_values_lesioned(les_1pass), we);
            fal += greedy_hit(&ag.query_q_values_lesioned(les_all), we);
        }
        (
            100.0 * h2k / 1_024.0,
            100.0 * ff / 256.0,
            100.0 * fsp / 256.0,
            100.0 * f1p / 256.0,
            100.0 * fal / 256.0,
        )
    };
    let mb2 = par_map_seeds(N24, |idx| {
        let seed = S141_SEED_BASE + 7_000 + idx as u64;
        (run_mb2_arm(seed, false), run_mb2_arm(seed, true).0)
    });
    let m2_2k = mean_f(mb2.iter().map(|r| r.0.0));
    let m2_unrel = mean_f(mb2.iter().map(|r| r.1));
    let m2_diffs: Vec<f64> = mb2.iter().map(|r| r.0.0 - r.1).collect();
    let (m2_d, m2_lo, m2_hi, m2_w, m2_l) = paired_ci(&m2_diffs);
    let (m2_ff, m2_fsp, m2_f1p, m2_fal) = (
        mean_f(mb2.iter().map(|r| r.0.1)),
        mean_f(mb2.iter().map(|r| r.0.2)),
        mean_f(mb2.iter().map(|r| r.0.3)),
        mean_f(mb2.iter().map(|r| r.0.4)),
    );
    println!(
        "  4b [MB2 Full]       : 2k={m2_2k:.1}% Unrel={m2_unrel:.1}% | Full-Unrel={m2_d:+.2}pp[{m2_lo:+.2},{m2_hi:+.2}]({m2_w}/{m2_l})"
    );
    println!(
        "  4b [MB2 FrozenLes]  : full={m2_ff:.2}% cut_sp2sp={m2_fsp:.2}% 1pass={m2_f1p:.2}% cut_all={m2_fal:.2}%"
    );

    let pass = m1_late >= 92.0
        && m1_d >= 30.0
        && m1_lo > 0.0
        && m1_ff >= 92.0
        && (m1_ff - m1_fsp) >= 15.0
        && (m1_ff - m1_f1p).abs() < 1.0
        && m1_fal < 60.0
        && m2_2k >= 95.0
        && m2_d >= 20.0
        && m2_lo > 0.0
        && m2_ff >= 95.0
        && (m2_ff - m2_fsp).abs() < 1.0
        && m2_f1p < 62.0
        && m2_fal < 60.0;
    println!("  => R141-4: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

pub(super) fn run_r141_5() -> bool {
    println!(
        "\n--- R141-5: Noise Silence (U1, U2, SP3 + PureNoise Disclosure) & Frozen T3 Revisit ({S141_SEED_BASE}..={}) ---",
        S141_SEED_BASE + (N24 as u64) - 1
    );

    // 5a. U1 AR(1) rho=0.90 drift silence
    let u1 = par_map_seeds(N24, |i| {
        let seed = S141_SEED_BASE + 8_000 + i as u64;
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
    println!("  5a [U1 AR(1) Drift] : actGate>=0.5={u1_gate:.2}% dQ_RMS={u1_rms:.4}");

    // 5b. U2 State-Only & 3-Action Biased Origin [0, 0.15, 0.85]
    let u2 = par_map_seeds(N24, |i| {
        let seed = S141_SEED_BASE + 9_000 + i as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 2, seed));
        let (mut er, mut pr) = (seed * 23_117 + 3, seed * 37_777 + 17);
        let mut o = std::array::from_fn::<f64, 4, _>(|_| r_sign(&mut er));
        ag.step_observe(&o);
        let (mut dq2, mut n) = (0.0, 0usize);
        for t in 0..4_096 {
            let (act, pi) = pick_eps_pi(&ag.query_q_values(), 0.15, &mut pr);
            let r = 0.8 * o[0] * o[1] + 0.1 * r_uni(&mut er);
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition_with_policy(act, Some(&pi), Some(r), &o, true);
            if t >= 1_024 {
                let q = ag.query_q_values();
                dq2 += (q[1] - q[0]).powi(2);
                n += 1;
            }
        }
        let st_rms = (dq2 / n as f64).sqrt();

        let mut a3 = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 3, seed + 500));
        let (mut er3, mut pr3) = (seed * 55_117 + 13, seed * 41_221 + 7);
        let mut o3 = std::array::from_fn::<f64, 4, _>(|_| r_sign(&mut er3));
        a3.step_observe(&o3);
        let (mut hit, mut q0_max) = (0.0, 0.0f64);
        for t in 0..4_096 {
            let q = a3.query_q_values();
            q0_max = q0_max.max(q[0].abs());
            let want = if o3[0] * o3[1] > 0.0 { 2 } else { 1 };
            if t >= 3_072 {
                hit += f64::from((if q[2] > q[1] { 2 } else { 1 }) == want);
            }
            let act = if rng_f64(&mut pr3) < 0.15 { 1 } else { 2 };
            let r = if act == want { 1.0 } else { -1.0 };
            o3 = std::array::from_fn(|_| r_sign(&mut er3));
            a3.step_transition_with_policy(act, Some(&[0.0, 0.15, 0.85]), Some(r), &o3, true);
        }
        (st_rms, 100.0 * hit / 1_024.0, q0_max)
    });
    let (u2_rms, u2_hit, u2_q0) = (
        mean_f(u2.iter().map(|r| r.0)),
        mean_f(u2.iter().map(|r| r.1)),
        u2.iter().map(|r| r.2).fold(0.0f64, f64::max),
    );
    println!(
        "  5b [U2 State/3Act]  : StateOnly_rms={u2_rms:.4} | 3Act_Hit={u2_hit:.2}% max|Q[0]|={u2_q0:.3e}"
    );

    // 5c. SP3 StateOnly silence + PureNoise disclosure
    let sp3 = par_map_seeds(N24, |idx| {
        let seed = S141_SEED_BASE + 10_000 + idx as u64;
        let run_sp3 = |pure_wn: bool| -> (usize, f64, f64) {
            let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(5, 2, seed));
            let (mut er, mut pr) = (seed * 61_231 + 17, seed * 29_101 + 3);
            let draw = |r: &mut u64| -> [f64; 5] {
                let x: [f64; 4] = std::array::from_fn(|_| r_sign(r));
                [x[0], x[1], x[2], x[3], x[0] * x[1]]
            };
            let mut o = draw(&mut er);
            ag.step_observe(&o);
            for _ in 0..2_048 {
                o = draw(&mut er);
                ag.step_transition_vec(&[0.0, 0.0], None, None, &o, true);
            }
            let (mut bad, mut dq2, mut n, mut mx) = (false, 0.0, 0usize, 0.0f64);
            for t in 0..4_096 {
                let q = ag.query_q_values();
                let dq = (q[1] - q[0]).abs();
                if t >= 2_048 {
                    if dq > 0.25 {
                        bad = true;
                    }
                    dq2 += dq * dq;
                    n += 1;
                    mx = mx.max(dq);
                }
                let act = pick_eps(&q, 0.15, &mut pr);
                let r = if pure_wn {
                    r_gauss(&mut er)
                } else {
                    o[0] * o[1]
                };
                o = draw(&mut er);
                ag.step_transition(act, r, &o, true);
            }
            (usize::from(bad), (dq2 / n as f64).sqrt(), mx)
        };
        (run_sp3(false), run_sp3(true))
    });
    let sp3_st_bad: usize = sp3.iter().map(|r| r.0.0).sum();
    let sp3_st_rms = mean_f(sp3.iter().map(|r| r.0.1));
    let sp3_wn_bad: usize = sp3.iter().map(|r| r.1.0).sum();
    let sp3_wn_rms = mean_f(sp3.iter().map(|r| r.1.1));
    let sp3_wn_max = sp3.iter().map(|r| r.1.2).fold(0.0f64, f64::max);
    println!(
        "  5c [SP3 Silence]    : StateOnly bad={sp3_st_bad}/{N24} rms={sp3_st_rms:.4} | PureNoise(disclosed) bad={sp3_wn_bad}/{N24} rms={sp3_wn_rms:.4} max|dQ|={sp3_wn_max:.3}"
    );

    // 5d. T3 Frozen Revisit after White Noise
    let t3 = par_map_seeds(N24, |idx| {
        let seed = S141_SEED_BASE + 11_000 + idx as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(5, 2, seed));
        let (mut er, mut pr) = (seed * 73_111 + 19, seed * 19_337 + 7);
        let draw_ctx = |r: &mut u64| -> [f64; 5] { std::array::from_fn(|_| r_sign(r)) };
        let mut o = draw_ctx(&mut er);
        ag.step_observe(&o);
        for &(sgn, steps) in &[(1.0, 1_536), (-1.0, 1_536), (1.0, 1_024), (-1.0, 1_024)] {
            for _ in 0..steps {
                let want = usize::from(sgn * o[0] * o[1] > 0.0);
                let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                o = draw_ctx(&mut er);
                ag.step_transition(act, r, &o, true);
            }
        }
        for _ in 0..2_048 {
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = r_sign(&mut er);
            o = draw_ctx(&mut er);
            ag.step_transition(act, r, &o, true);
        }
        let eval_revisit = |cue_len: usize, sgn: f64| -> f64 {
            let mut ag_f = ag.clone();
            let (mut ef, mut pf) = (seed * 99_113 + cue_len as u64, seed * 41_111 + 5);
            let mut of = draw_ctx(&mut ef);
            ag_f.step_transition_vec(&[0.0, 0.0], None, None, &of, false);
            for _ in 0..cue_len {
                let want = usize::from(sgn * of[0] * of[1] > 0.0);
                let act = pick_eps(&ag_f.query_q_values(), 0.15, &mut pf);
                let r = if act == want { 1.0 } else { -1.0 };
                of = draw_ctx(&mut ef);
                ag_f.step_transition(act, r, &of, false);
            }
            let mut hit = 0.0;
            for _ in 0..64 {
                let want = usize::from(sgn * of[0] * of[1] > 0.0);
                hit += greedy_hit(&ag_f.query_q_values(), want);
                of = draw_ctx(&mut ef);
                ag_f.step_transition_vec(&[0.0, 0.0], None, None, &of, false);
            }
            100.0 * hit / 64.0
        };
        (
            eval_revisit(16, 1.0),
            eval_revisit(24, 1.0),
            eval_revisit(24, -1.0),
        )
    });
    let (t3_a16, t3_a24, t3_b24) = (
        mean_f(t3.iter().map(|r| r.0)),
        mean_f(t3.iter().map(|r| r.1)),
        mean_f(t3.iter().map(|r| r.2)),
    );
    println!(
        "  5d [T3 Revisit]     : FrzA@16={t3_a16:.1}% FrzA@24={t3_a24:.1}% FrzB@24={t3_b24:.1}%"
    );

    let pass = u1_gate <= 0.5
        && u1_rms <= 0.025
        && u2_rms <= 0.005
        && u2_hit >= 97.0
        && u2_q0 == 0.0
        && sp3_st_bad == 0
        && sp3_st_rms <= 0.01
        && sp3_wn_rms <= 0.025
        && t3_a24 >= 72.0
        && t3_b24 >= 72.0;
    println!("  => R141-5: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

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

pub(super) fn run_r141_6() -> bool {
    println!(
        "\n--- R141-6: Continuous-Time Zero-Shot Cross-dt Transfer CT2 ({S141_SEED_BASE}..={}) ---",
        S141_SEED_BASE + (N24 as u64) - 1
    );
    let cands_v: Vec<[f64; 1]> = (-4..=4).map(|i| [0.25 * i as f64]).collect();
    let cands: Vec<&[f64]> = cands_v.iter().map(|c| c.as_slice()).collect();
    let ct2 = par_map_seeds(N24, |i| {
        let seed = S141_SEED_BASE + 12_000 + i as u64;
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
    println!("  6a [CT2 ZeroShot]   : dt=1.0:{ct2_10:.3} dt=0.5:{ct2_05:.3} jitter:{ct2_jt:.3}");

    let pass = ct2_10 >= 0.93 && ct2_05 >= 0.90 && ct2_jt >= 0.93;
    println!("  => R141-6: {}", if pass { "PASS" } else { "FAIL" });
    pass
}
