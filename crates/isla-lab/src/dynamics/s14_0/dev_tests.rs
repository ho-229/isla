//! Stage 14.0 Fast Discriminative Development Suite (`871000..=874999`, strictly disjoint from
//! unseen confirmatory seeds `32300..=32347`).
//!
//! Verifies all four P0 audit fixes alongside Stage 37-v5's core recursive bootstrapping with
//! frozen path-specific causal lesions (`PeerLesion`), unsupervised spatial predictive coding,
//! continuous-time invariance, exogenous drift silence, and embodied ABC-1 / ABC-XOR / BA2 / C3.

use super::super::{par_map_seeds, rng_f64, rng_u64};
use isla_core::{MetaPhaseConfig, MetaPhasePoolAgent, PeerLesion};

const DEV_BASE: u64 = 871_000;

#[inline]
fn r_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { -1.0 } else { 1.0 }
}

#[inline]
fn r_uni(s: &mut u64) -> f64 {
    2.0 * rng_f64(s) - 1.0
}

#[inline]
fn r_gauss(s: &mut u64) -> f64 {
    let u1 = rng_f64(s).clamp(1e-12, 1.0 - 1e-12);
    let u2 = rng_f64(s);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn mean_f(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for v in xs {
        if v.is_finite() {
            s += v;
            n += 1;
        }
    }
    if n > 0 { s / n as f64 } else { f64::NAN }
}

fn pick_eps(q: &[f64], eps: f64, pr: &mut u64) -> usize {
    let k = q.len();
    let mx = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mn = q.iter().copied().fold(f64::INFINITY, f64::min);
    if !mx.is_finite() || (mx - mn).abs() <= 1e-12 {
        return (rng_u64(pr) as usize) % k;
    }
    let best = q
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    if rng_f64(pr) < eps {
        (rng_u64(pr) as usize) % k
    } else {
        best
    }
}

fn pick_eps_pi(q: &[f64], eps: f64, pr: &mut u64) -> (usize, Vec<f64>) {
    let k = q.len();
    let mx = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mn = q.iter().copied().fold(f64::INFINITY, f64::min);
    let tied = !mx.is_finite() || (mx - mn).abs() <= 1e-12;
    let best = q
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    let mut pi = vec![if tied { 1.0 / k as f64 } else { eps / k as f64 }; k];
    if !tied {
        pi[best] += 1.0 - eps;
    }
    let act = if tied || rng_f64(pr) < eps {
        (rng_u64(pr) as usize) % k
    } else {
        best
    };
    (act, pi)
}

fn greedy_hit(q: &[f64], want: usize) -> f64 {
    let mx = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mn = q.iter().copied().fold(f64::INFINITY, f64::min);
    if !mx.is_finite() || (mx - mn).abs() <= 1e-12 {
        0.5
    } else {
        let best = q
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        f64::from(best == want)
    }
}

#[test]
fn dev140_1_p0_contracts_and_midlife_shift() {
    let rows = par_map_seeds(12, |idx| {
        let seed = DEV_BASE + idx as u64;
        // Mid-life +100 reward shift recovery (Codex Stage 30 bug regression check).
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 2, seed));
        let (mut er, mut pr) = (seed * 7331 + 5, seed * 9103 + 11);
        let mut o = std::array::from_fn::<f64, 4, _>(|_| r_sign(&mut er));
        ag.step_observe(&o);
        for _ in 0..1_536 {
            let want = usize::from(o[0] * o[1] > 0.0);
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition(act, r, &o, true);
        }
        let mut late_hit = 0.0;
        for t in 0..2_048 {
            let want = usize::from(o[2] * o[3] > 0.0);
            let q = ag.query_q_values();
            if t >= 1_536 {
                late_hit += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = 100.0 + if act == want { 1.0 } else { -1.0 };
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition(act, r, &o, true);
        }
        // P0-2 deterministic-policy origin lock on same seed.
        let mut a2 = MetaPhasePoolAgent::new(MetaPhaseConfig::new(3, 2, seed + 50));
        let mut r2 = seed * 3571 + 17;
        let mut o2 = [r_sign(&mut r2), r_sign(&mut r2), r_sign(&mut r2)];
        a2.step_observe(&o2);
        for _ in 0..256 {
            let act = (rng_u64(&mut r2) & 1) as usize;
            let rw = if act == 1 { o2[0] } else { 0.8 * o2[1] };
            o2 = [r_sign(&mut r2), r_sign(&mut r2), r_sign(&mut r2)];
            a2.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(rw), &o2, true);
        }
        let mut o2_pre = a2.clone();
        o2_pre.reset_episode();
        let q0_pre = o2_pre.query_q_values()[0];
        let abs0_pre = o2_pre.query_fixed_origin_abs_pred(0);
        let mut max_drift = 0.0f64;
        for step_i in 0..384 {
            let wn = 3.0 * r_sign(&mut r2);
            o2 = [r_sign(&mut r2), r_sign(&mut r2), r_sign(&mut r2)];
            a2.step_transition_with_policy(1, Some(&[0.0, 1.0]), Some(wn), &o2, true);
            if step_i % 32 == 31 {
                let mut o2_now = a2.clone();
                o2_now.reset_episode();
                max_drift = max_drift
                    .max((o2_now.query_q_values()[0] - q0_pre).abs())
                    .max((o2_now.query_fixed_origin_abs_pred(0) - abs0_pre).abs());
            }
        }
        let g1_post = a2.query_action_gate(1);
        (100.0 * late_hit / 512.0, max_drift, g1_post)
    });
    let shift_acc = mean_f(rows.iter().map(|r| r.0));
    let max_drift = rows.iter().map(|r| r.1).fold(0.0f64, f64::max);
    let max_g1 = rows.iter().map(|r| r.2).fold(0.0f64, f64::max);
    println!(
        "DEV140-1 | midlife+100={shift_acc:.2}% | det_pi_max_drift={max_drift:.3e} | max_g1_post={max_g1:.3}"
    );
    assert!(
        shift_acc >= 95.0,
        "midlife +100 recovery too low: {shift_acc:.2}%"
    );
    assert_eq!(
        max_drift, 0.0,
        "P0-2 unexecuted action drifted: {max_drift:.3e}"
    );
    assert!(
        max_g1 < 0.25,
        "P0-2 executed action failed to withdraw: {max_g1:.3}"
    );
}

#[test]
fn dev140_2_multihop_frozen_causal_lesion() {
    let les_full = PeerLesion::default();
    let les_sp2sp = PeerLesion {
        cut_spatial_to_spatial: true,
        ..PeerLesion::default()
    };
    let les_1pass = PeerLesion {
        max_lat_passes: Some(1),
        ..PeerLesion::default()
    };
    let les_all = PeerLesion {
        cut_all_lateral: true,
        ..PeerLesion::default()
    };

    // MB1 (L0 -> L1 -> L2 -> L3 5-XOR) with frozen causal lesion proof (12 dev seeds).
    let mb1 = par_map_seeds(12, |idx| {
        let seed = DEV_BASE + 1_000 + idx as u64;
        let mut cfg = MetaPhaseConfig::new(10, 2, seed);
        cfg.num_assemblies = 24;
        let mut ag = MetaPhasePoolAgent::new(cfg);
        let (mut er, mut pr) = (seed * 71_111 + 13, seed * 31_337 + 7);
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
                r_gauss(r).clamp(-1.0, 1.0),
                x5,
                x6,
                x7,
                x8,
                r_gauss(r).clamp(-1.0, 1.0),
            ]
        };
        let mut o = draw_p1(&mut er);
        ag.step_observe(&o);
        for _ in 0..2_000 {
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
            [
                x0,
                x1,
                0.0,
                x3,
                x0 * x1 * x3 * x5,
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
        for _ in 0..2_048 {
            let q = ag.query_q_values();
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            let nxt = draw_p3(&mut er3);
            o3 = nxt.0;
            want = nxt.1;
            ag.step_transition(act, r, &o3, true);
        }
        // Frozen causal lesion evaluation on 256 held-out frames (same frozen history).
        let (mut hf, mut hsp, mut h1p, mut hal) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..256 {
            let (oe, we) = draw_p3(&mut er3);
            ag.step_transition_vec(&[0.0, 0.0], None, None, &oe, false);
            hf += greedy_hit(&ag.query_q_values_lesioned(les_full), we);
            hsp += greedy_hit(&ag.query_q_values_lesioned(les_sp2sp), we);
            h1p += greedy_hit(&ag.query_q_values_lesioned(les_1pass), we);
            hal += greedy_hit(&ag.query_q_values_lesioned(les_all), we);
        }
        (
            100.0 * hf / 256.0,
            100.0 * hsp / 256.0,
            100.0 * h1p / 256.0,
            100.0 * hal / 256.0,
        )
    });

    // MB2 (U1 -> U2 -> U3 4-XOR) with frozen causal lesion proof (12 dev seeds).
    let mb2 = par_map_seeds(12, |idx| {
        let seed = DEV_BASE + 2_000 + idx as u64;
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
            let want = usize::from(o[0] * o[1] * o[2] > 0.0);
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition(act, r, &o, true);
        }
        for _ in 0..2_048 {
            let want = usize::from(o[0] * o[1] * o[2] * o[3] > 0.0);
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            o = std::array::from_fn(|_| r_sign(&mut er));
            ag.step_transition(act, r, &o, true);
        }
        let (mut hf, mut hsp, mut h1p, mut hal) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..256 {
            let oe = std::array::from_fn::<f64, 6, _>(|_| r_sign(&mut er));
            let we = usize::from(oe[0] * oe[1] * oe[2] * oe[3] > 0.0);
            ag.step_transition_vec(&[0.0, 0.0], None, None, &oe, false);
            hf += greedy_hit(&ag.query_q_values_lesioned(les_full), we);
            hsp += greedy_hit(&ag.query_q_values_lesioned(les_sp2sp), we);
            h1p += greedy_hit(&ag.query_q_values_lesioned(les_1pass), we);
            hal += greedy_hit(&ag.query_q_values_lesioned(les_all), we);
        }
        (
            100.0 * hf / 256.0,
            100.0 * hsp / 256.0,
            100.0 * h1p / 256.0,
            100.0 * hal / 256.0,
        )
    });

    let (m1_f, m1_sp, m1_1p, m1_al) = (
        mean_f(mb1.iter().map(|r| r.0)),
        mean_f(mb1.iter().map(|r| r.1)),
        mean_f(mb1.iter().map(|r| r.2)),
        mean_f(mb1.iter().map(|r| r.3)),
    );
    let (m2_f, m2_sp, m2_1p, m2_al) = (
        mean_f(mb2.iter().map(|r| r.0)),
        mean_f(mb2.iter().map(|r| r.1)),
        mean_f(mb2.iter().map(|r| r.2)),
        mean_f(mb2.iter().map(|r| r.3)),
    );
    println!(
        "DEV140-2 | MB1 frozen: full={m1_f:.2}% cut_sp2sp={m1_sp:.2}% 1pass={m1_1p:.2}% cut_all={m1_al:.2}%"
    );
    println!(
        "DEV140-2 | MB2 frozen: full={m2_f:.2}% cut_sp2sp={m2_sp:.2}% 1pass={m2_1p:.2}% cut_all={m2_al:.2}%"
    );
    assert!(m1_f >= 85.0, "MB1 frozen full too low: {m1_f:.2}%");
    assert!(
        m1_f - m1_sp >= 10.0,
        "MB1 did not depend on sp2sp: {m1_f:.2}% vs {m1_sp:.2}%"
    );
    assert!(
        (m1_f - m1_1p).abs() < 1.0,
        "MB1 unexpectedly changed under 1pass: {m1_f:.2}% vs {m1_1p:.2}%"
    );
    assert!(m1_al < 62.0, "MB1 cut_all did not collapse: {m1_al:.2}%");

    assert!(m2_f >= 92.0, "MB2 frozen full too low: {m2_f:.2}%");
    assert!(
        (m2_f - m2_sp).abs() < 1.0,
        "MB2 unexpectedly changed under cut_sp2sp: {m2_f:.2}% vs {m2_sp:.2}%"
    );
    assert!(m2_1p < 62.0, "MB2 1pass did not collapse: {m2_1p:.2}%");
    assert!(m2_al < 62.0, "MB2 cut_all did not collapse: {m2_al:.2}%");
}

#[test]
fn dev140_3_spatial_continuous_time_and_drift_silence() {
    let rows = par_map_seeds(8, |idx| {
        let seed = DEV_BASE + 3_000 + idx as u64;
        // SP1 Occ
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(6, 2, seed));
        let (mut er, mut pr) = (seed * 71_111 + 13, seed * 31_337 + 7);
        let draw_p1 = |r: &mut u64| -> [f64; 6] {
            let (x0, x1, x3) = (r_sign(r), r_sign(r), r_sign(r));
            [
                x0,
                x1,
                x0 * x1,
                x3,
                r_gauss(r).clamp(-1.0, 1.0),
                r_gauss(r).clamp(-1.0, 1.0),
            ]
        };
        let mut o = draw_p1(&mut er);
        ag.step_observe(&o);
        for _ in 0..2_000 {
            o = draw_p1(&mut er);
            ag.step_transition_opt(0, None, &o, true);
        }
        let mut oa = [
            r_sign(&mut er),
            r_sign(&mut er),
            0.0,
            r_sign(&mut er),
            r_gauss(&mut er).clamp(-1.0, 1.0),
            r_gauss(&mut er).clamp(-1.0, 1.0),
        ];
        ag.step_observe(&oa);
        let mut hl = 0.0;
        for t in 0..1_536 {
            let q = ag.query_q_values();
            let want = usize::from(oa[0] * oa[1] * oa[3] > 0.0);
            if t >= 1_024 {
                hl += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            oa = [
                r_sign(&mut er),
                r_sign(&mut er),
                0.0,
                r_sign(&mut er),
                r_gauss(&mut er).clamp(-1.0, 1.0),
                r_gauss(&mut er).clamp(-1.0, 1.0),
            ];
            ag.step_transition(act, r, &oa, true);
        }
        let sp1_late = 100.0 * hl / 512.0;

        // U1 AR(1) rho=0.90 drift silence
        let mut au = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 2, seed + 100));
        let (mut eu, mut pu) = (seed * 17_117 + 5, seed * 31_337 + 11);
        let mut ou = [r_sign(&mut eu); 4];
        au.step_observe(&ou);
        for _ in 0..1_536 {
            let (act, pi) = pick_eps_pi(&au.query_q_values(), 0.15, &mut pu);
            let r = if act == usize::from(ou[0] * ou[1] > 0.0) {
                1.0
            } else {
                -1.0
            };
            ou = std::array::from_fn(|_| r_sign(&mut eu));
            au.step_transition_with_policy(act, Some(&pi), Some(r), &ou, true);
        }
        let (mut ar_o, mut r1) = ([0.0f64; 4], 0.0f64);
        let (mut gate_hi, mut tot) = (0usize, 0usize);
        for t in 0..3_072 {
            let (act, pi) = pick_eps_pi(&au.query_q_values(), 0.15, &mut pu);
            r1 = 0.90 * r1 + 0.43589 * r_uni(&mut eu);
            for v in &mut ar_o {
                *v = (0.90 * *v + 0.43589 * r_uni(&mut eu)).clamp(-1.0, 1.0);
            }
            au.step_transition_with_policy(act, Some(&pi), Some(r1), &ar_o, true);
            if t >= 512 {
                if au.stats().util_act_gate >= 0.5 {
                    gate_hi += 1;
                }
                tot += 1;
            }
        }
        let u1_gate_pct = 100.0 * gate_hi as f64 / tot as f64;

        // CT2 Train dt=1.0 -> zero-shot dt=0.5 transfer (canonical single-clock cross-dt transfer)
        let mut ac = MetaPhasePoolAgent::new(MetaPhaseConfig::new(2, 1, seed + 200));
        let (mut ec, mut pc) = (seed * 33_331 + 19, seed * 71_711 + 5);
        let cands_v: Vec<[f64; 1]> = (-4..=4).map(|i| [0.25 * i as f64]).collect();
        let cands: Vec<&[f64]> = cands_v.iter().map(|c| c.as_slice()).collect();
        let (mut p, mut v, mut t_phys) = (0.0f64, 0.0f64, 0.0f64);
        ac.step_observe_dt(&[p, v], 1.0);
        let kv = 0.16251892949777494f64;
        let kp = 0.12783337150988489f64;
        while t_phys < 8_000.0 {
            let dt = 1.0;
            let goal = if t_phys < 4_000.0 { 0.45 } else { -0.45 };
            let vals = ac.query_action_values_dt(&cands, 3, dt);
            let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let tied = !mx.is_finite() || (mx - mn).abs() <= 1e-12;
            let best = vals
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(4, |(i, _)| i);
            let pick = if tied || rng_f64(&mut pc) < 0.15 {
                (rng_u64(&mut pc) as usize) % cands.len()
            } else {
                best
            };
            let f = cands_v[pick][0];
            let mu = if tied { 0.0 } else { 0.85 * cands_v[best][0] };
            let av = (-kv * dt).exp();
            let ap = (-kp * dt).exp();
            let kick = if rng_f64(&mut ec) < (dt / 32.0).min(0.5) {
                0.18 * r_sign(&mut ec)
            } else {
                0.0
            };
            v = (av * v + (1.0 - av) * f + kick).clamp(-1.0, 1.0);
            p = (ap * p + (1.0 - ap) * v + 0.02 * dt.sqrt() * r_uni(&mut ec)).clamp(-1.0, 1.0);
            let r = (1.0 - 2.0 * (p - goal).powi(2)).clamp(0.0, 1.0);
            t_phys += dt;
            ac.step_transition_vec_dt(&[f], Some(&[mu]), Some(r), &[p, v], dt, true);
        }
        ac.reset_episode();
        let (mut pe, mut ve, mut te, mut rs, mut ds) = (0.0f64, 0.0f64, 0.0f64, 0.0, 0.0);
        ac.step_observe_dt(&[pe, ve], 0.5);
        while te < 1_000.0 {
            let dt = 0.5;
            let vals = ac.query_action_values_dt(&cands, 3, dt);
            let best = vals
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(4, |(i, _)| i);
            let f = cands_v[best][0];
            let av = (-kv * dt).exp();
            let ap = (-kp * dt).exp();
            ve = (av * ve + (1.0 - av) * f).clamp(-1.0, 1.0);
            pe = (ap * pe + (1.0 - ap) * ve + 0.02 * dt.sqrt() * r_uni(&mut ec)).clamp(-1.0, 1.0);
            let r = (1.0 - 2.0 * (pe + 0.45).powi(2)).clamp(0.0, 1.0);
            if te >= 200.0 {
                rs += r * dt;
                ds += dt;
            }
            te += dt;
            ac.step_transition_vec_dt(&[f], None, Some(r), &[pe, ve], dt, false);
        }
        (sp1_late, u1_gate_pct, rs / ds)
    });
    let sp1_m = mean_f(rows.iter().map(|r| r.0));
    let u1_m = mean_f(rows.iter().map(|r| r.1));
    let ct2_m = mean_f(rows.iter().map(|r| r.2));
    println!(
        "DEV140-3 | SP1_Occ_late={sp1_m:.2}% | U1_AR1_gate={u1_m:.2}% | CT2_ZS_dt05={ct2_m:.3}"
    );
    assert!(sp1_m >= 95.0, "SP1 Occ late too low: {sp1_m:.2}%");
    assert!(u1_m <= 2.0, "U1 AR(1) drift gate too high: {u1_m:.2}%");
    assert!(ct2_m >= 0.90, "CT2 zero-shot dt=0.5 too low: {ct2_m:.3}");
}

#[test]
fn dev140_4_embodied_abc1_and_ba2_poison_revisit() {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Pulse {
        Motor,
        B,
        C,
    }
    #[derive(Clone, Copy)]
    struct Draw {
        noise: f64,
        pulse: bool,
        high: bool,
        signs: [f64; 5],
    }
    let make_tape = |seed: u64, len: usize| -> Vec<Draw> {
        let mut st = seed.wrapping_mul(0xd1342543de82ef95);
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
            })
            .collect()
    };

    let rows = par_map_seeds(8, |idx| {
        let seed = DEV_BASE + 4_000 + idx as u64;
        const T_ABC: usize = 24_576;
        const G: f64 = 0.46;
        let draws = make_tape(seed, T_ABC + 1);
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(7, 2, seed));
        let (mut p, mut v, mut hold, mut charge) = (0.0f64, 0.0f64, 0usize, 0.0f64);
        let mut pr = seed * 31_337 + 407;
        let obs_of = |p: f64, v: f64, d: &Draw, pulse: Pulse| -> [f64; 7] {
            let mut o = [p, v, 0.0, 0.0, 0.0, 0.0, 0.0];
            if pulse != Pulse::Motor {
                o[2..6].copy_from_slice(&d.signs[..4]);
            }
            if pulse == Pulse::C {
                o[6] = d.signs[4];
            }
            o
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
        let (mut lc, mut lch) = (0usize, 0usize);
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
        let lc_acc = if lc > 0 {
            100.0 * lch as f64 / lc as f64
        } else {
            f64::NAN
        };

        // BA2 mid-life poison + revisit
        let mut ab = MetaPhasePoolAgent::new(MetaPhaseConfig::new(6, 2, seed + 50));
        let (mut er, mut prb) = (seed * 41_117 + 9, seed * 29_333 + 11);
        let draw_b = |r: &mut u64, flip_o2: bool| -> [f64; 6] {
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
        let mut o = draw_b(&mut er, false);
        ab.step_observe(&o);
        for _ in 0..2_048 {
            let want = usize::from(o[0] * o[1] > 0.0);
            let act = pick_eps(&ab.query_q_values(), 0.15, &mut prb);
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw_b(&mut er, false);
            ab.step_transition(act, r, &o, true);
        }
        for _ in 0..2_048 {
            let want = usize::from(o[0] * o[1] * o[3] > 0.0);
            let act = pick_eps(&ab.query_q_values(), 0.15, &mut prb);
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw_b(&mut er, false);
            ab.step_transition(act, r, &o, true);
        }
        let mut p3l = 0.0;
        for t in 0..2_560 {
            let want = usize::from(o[4] * o[5] > 0.0);
            let q = ab.query_q_values();
            if t >= 2_048 {
                p3l += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut prb);
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw_b(&mut er, true);
            ab.step_transition(act, r, &o, true);
        }
        let mut p4l = 0.0;
        for t in 0..2_048 {
            let want = usize::from(o[0] * o[1] * o[3] > 0.0);
            let q = ab.query_q_values();
            if t >= 1_536 {
                p4l += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut prb);
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw_b(&mut er, false);
            ab.step_transition(act, r, &o, true);
        }
        (
            usize::from(sustain),
            lc_acc,
            100.0 * p3l / 512.0,
            100.0 * p4l / 512.0,
        )
    });
    let abc_ok: usize = rows.iter().map(|r| r.0).sum();
    let abc_lc = mean_f(rows.iter().map(|r| r.1));
    let ba2_p3 = mean_f(rows.iter().map(|r| r.2));
    let ba2_p4 = mean_f(rows.iter().map(|r| r.3));
    println!(
        "DEV140-4 | ABC-1 OK={abc_ok}/8 lC={abc_lc:.1}% | BA2 Ph3={ba2_p3:.1}% Ph4_revisit={ba2_p4:.1}%"
    );
    assert!(abc_ok >= 5, "ABC-1 dev sustained too low: {abc_ok}/8");
    assert!(
        ba2_p3 >= 95.0 && ba2_p4 >= 95.0,
        "BA2 poison/revisit too low: {ba2_p3:.1}% / {ba2_p4:.1}%"
    );
}
