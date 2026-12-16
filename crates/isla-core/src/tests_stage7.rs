//! Stage 7 unit tests (strictly dev seeds `9600..=9639`, disjoint from confirmatory `26000..=26023`).

use crate::expr::next_u32;
use crate::{EquivState, GeoPredKind, RelationAgent, RelationConfig};

fn gauss_f64(rng: &mut u64) -> f64 {
    let u1 = (f64::from(next_u32(rng)) + 1.0) / (f64::from(u32::MAX) + 2.0);
    let u2 = (f64::from(next_u32(rng)) + 1.0) / (f64::from(u32::MAX) + 2.0);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

#[test]
fn stage7_m0_binding_extrapolation_composition_and_local_revocation() {
    let mut rng = 9601u64;
    let mut ag = RelationAgent::new(RelationConfig::continuous(3, 3, 2, 1, 9600));
    let (c_slot, cue_bit, cue_pol, tog_a, noop_a) = (2usize, 1usize, 0u8, 1u16, 0u16);
    let mk_disc = |on: bool, r: &mut u64| -> [u8; 3] {
        let mut d = [
            (next_u32(r) & 1) as u8,
            (next_u32(r) & 1) as u8,
            (next_u32(r) & 1) as u8,
        ];
        d[cue_bit] = if on { cue_pol } else { 1 - cue_pol };
        d
    };
    let mk_cont = |val: f64, r: &mut u64| -> [f64; 3] {
        let mut v = [gauss_f64(r), gauss_f64(r), gauss_f64(r)];
        v[c_slot] = val;
        v
    };
    for _ in 0..600 {
        ag.reset_episode();
        let c = unif_f64(&mut rng, -5.0, 5.0);
        let delay = 1 + (next_u32(&mut rng) as usize % 5);
        let mut q = 0u8;
        let _ = ag.observe(
            &mk_cont(c, &mut rng),
            &mk_disc(true, &mut rng),
            None,
            None,
            None,
            true,
        );
        let mut pa = (next_u32(&mut rng) & 1) as u16;
        for _ in 0..delay {
            if pa == tog_a {
                q ^= 1;
            }
            let _ = ag.observe(
                &mk_cont(gauss_f64(&mut rng), &mut rng),
                &mk_disc(false, &mut rng),
                Some(pa),
                None,
                None,
                true,
            );
            pa = (next_u32(&mut rng) & 1) as u16;
        }
        if pa == tog_a {
            q ^= 1;
        }
        let x = unif_f64(&mut rng, -5.0, 5.0);
        let y = [if q == 0 { x } else { 2.0 * c - x }];
        let _ = ag.observe(
            &mk_cont(x, &mut rng),
            &mk_disc(false, &mut rng),
            Some(pa),
            None,
            Some(&y),
            true,
        );
    }
    let snap = ag.model_bytes().unwrap();
    let (mut s0, mut s1) = (0.0f64, 0.0f64);
    for ep in 0..100usize {
        ag.reset_runtime();
        let sc = if (next_u32(&mut rng) & 1) == 0 {
            -1.0
        } else {
            1.0
        };
        let sx = if (next_u32(&mut rng) & 1) == 0 {
            -1.0
        } else {
            1.0
        };
        let (c, x) = (
            sc * unif_f64(&mut rng, 15.0, 50.0),
            sx * unif_f64(&mut rng, 15.0, 50.0),
        );
        let tq = (ep & 1) as u8;
        let _ = ag.step_frozen(&mk_cont(c, &mut rng), &mk_disc(true, &mut rng), None, None);
        let a = if tq == 1 { tog_a } else { noop_a };
        let p = ag.step_frozen(
            &mk_cont(x, &mut rng),
            &mk_disc(false, &mut rng),
            Some(a),
            None,
        );
        let y = if tq == 0 { x } else { 2.0 * c - x };
        if tq == 0 {
            s0 += (p.values[0] - y).powi(2);
        } else {
            s1 += (p.values[0] - y).powi(2);
        }
    }
    assert!(
        ag.n_modes() == 2
            && ag.latched_slots() >= 1
            && (s0 / 50.0).sqrt() < 0.15
            && (s1 / 50.0).sqrt() < 0.15,
        "M0d extrapolation failed"
    );
    let mut sq_cmp = 0.0f64;
    for _ in 0..100 {
        ag.reset_runtime();
        let (c, d, x) = (
            unif_f64(&mut rng, -25.0, 25.0),
            unif_f64(&mut rng, -25.0, 25.0),
            unif_f64(&mut rng, -25.0, 25.0),
        );
        let _ = ag.step_frozen(&mk_cont(c, &mut rng), &mk_disc(true, &mut rng), None, None);
        let x1 = ag
            .step_frozen(
                &mk_cont(x, &mut rng),
                &mk_disc(false, &mut rng),
                Some(tog_a),
                None,
            )
            .values[0];
        let _ = ag.step_frozen(
            &mk_cont(d, &mut rng),
            &mk_disc(true, &mut rng),
            Some(noop_a),
            None,
        );
        let x2 = ag
            .step_frozen(
                &mk_cont(x1, &mut rng),
                &mk_disc(false, &mut rng),
                Some(noop_a),
                None,
            )
            .values[0];
        sq_cmp += (x2 - (x + 2.0 * (d - c))).powi(2);
    }
    assert_eq!(snap, ag.model_bytes().unwrap());
    assert!((sq_cmp / 100.0).sqrt() < 0.25, "M0e composition failed");

    // Local revocation on q=1 ONLY (2c - x -> c + x).
    let mut max_q0 = 0.0f64;
    for ep in 1..=400usize {
        ag.reset_episode();
        let (c, x) = (unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0));
        let q = (ep & 1) as u8;
        let _ = ag.observe(
            &mk_cont(c, &mut rng),
            &mk_disc(true, &mut rng),
            None,
            None,
            None,
            true,
        );
        let a = if q == 1 { tog_a } else { noop_a };
        let y = [if q == 0 { x } else { c + x }];
        let _ = ag.observe(
            &mk_cont(x, &mut rng),
            &mk_disc(false, &mut rng),
            Some(a),
            None,
            Some(&y),
            true,
        );
        if ep % 20 == 0 {
            let mut pr = ag.clone();
            let mut sq = 0.0f64;
            for _ in 0..20 {
                pr.reset_runtime();
                let (cc, xx) = (unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0));
                let _ =
                    pr.step_frozen(&mk_cont(cc, &mut rng), &mk_disc(true, &mut rng), None, None);
                let p = pr.step_frozen(
                    &mk_cont(xx, &mut rng),
                    &mk_disc(false, &mut rng),
                    Some(noop_a),
                    None,
                );
                sq += (p.values[0] - xx).powi(2);
            }
            max_q0 = max_q0.max((sq / 20.0).sqrt());
        }
    }
    let mut sq1 = 0.0f64;
    for _ in 0..60 {
        ag.reset_runtime();
        let (c, x) = (
            unif_f64(&mut rng, 15.0, 50.0),
            unif_f64(&mut rng, 15.0, 50.0),
        );
        let _ = ag.step_frozen(&mk_cont(c, &mut rng), &mk_disc(true, &mut rng), None, None);
        let p = ag.step_frozen(
            &mk_cont(x, &mut rng),
            &mk_disc(false, &mut rng),
            Some(tog_a),
            None,
        );
        sq1 += (p.values[0] - (c + x)).powi(2);
    }
    assert!(max_q0 < 0.15 && (sq1 / 60.0).sqrt() < 0.15 && ag.stats().revocations >= 1);
}

#[test]
fn stage7_m1_m2_m3_metric_dynamics_and_interventional_equivalence() {
    let mut rng = 9615u64;
    // M1: 8D diagonal metric vs isotropic baseline + white noise.
    let mut ag1 = RelationAgent::new(RelationConfig::binary(8, 0, 0, 9610));
    let mut ag1_iso = RelationAgent::new(RelationConfig {
        isotropic_metric_only: true,
        ..RelationConfig::binary(8, 0, 0, 9610)
    });
    let (mu1, mu2) = (0.3, -0.25);
    let r2 = 2.0 * 2.0f64.ln() + 0.65 * (mu1 * mu1 + mu2 * mu2);
    for _ in 0..1500 {
        let x: Vec<f64> = (0..8).map(|_| gauss_f64(&mut rng)).collect();
        let y = [f64::from(u8::from(
            (x[2] - mu1).powi(2) + (x[6] - mu2).powi(2) < r2,
        ))];
        let _ = ag1.observe(&x, &[], None, None, Some(&y), true);
        let _ = ag1_iso.observe(&x, &[], None, None, Some(&y), true);
    }
    let (mut ok1, mut ok1_iso) = (0usize, 0usize);
    for _ in 0..400 {
        let x: Vec<f64> = (0..8).map(|_| gauss_f64(&mut rng)).collect();
        let y = (x[2] - mu1).powi(2) + (x[6] - mu2).powi(2) < r2;
        ok1 += usize::from((ag1.query(&x, &[], None, None).values[0] >= 0.5) == y);
        ok1_iso += usize::from((ag1_iso.query(&x, &[], None, None).values[0] >= 0.5) == y);
    }
    assert!(ok1 >= 360 && ok1_iso < 320 && ag1.active_geo_kind() == Some(GeoPredKind::DiagBall));
    let mut ag1n = RelationAgent::new(RelationConfig::binary(8, 0, 0, 9611));
    for _ in 0..1500 {
        let x: Vec<f64> = (0..8).map(|_| gauss_f64(&mut rng)).collect();
        let y = [f64::from((next_u32(&mut rng) & 1) as u8)];
        let _ = ag1n.observe(&x, &[], None, None, Some(&y), true);
    }
    assert_eq!(ag1n.stats().promoted_predicates, 0);

    // M2: Reward-free signed vector dynamics discovery vs scalar-surprise ablation.
    let (vx, vy) = (1.13f64.cos(), 1.13f64.sin());
    let mut ag2 = RelationAgent::new(RelationConfig::continuous(2, 3, 2, 2, 9620));
    let mut ag2_sc = RelationAgent::new(RelationConfig {
        scalar_surprise_only: true,
        ..RelationConfig::continuous(2, 3, 2, 2, 9620)
    });
    let (mut q2, mut pos, mut pa2) = (0u8, [0.0f64, 0.0f64], None);
    for _ in 0..1200 {
        let pulse = (next_u32(&mut rng) & 1) as u8;
        q2 ^= pulse;
        let disc = [
            (next_u32(&mut rng) & 1) as u8,
            1 - pulse,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let act = (next_u32(&mut rng) & 1) as u16;
        let sgn = (if q2 == 0 { 1.0 } else { -1.0 }) * (if act == 1 { 1.0 } else { -1.0 });
        let dx = [
            sgn * vx + 0.02 * gauss_f64(&mut rng),
            sgn * vy + 0.02 * gauss_f64(&mut rng),
        ];
        let _ = ag2.observe(&pos, &disc, pa2, Some(act), Some(&dx), true);
        let _ = ag2_sc.observe(&pos, &disc, pa2, Some(act), Some(&dx), true);
        pa2 = Some(act);
        pos[0] = (pos[0] + dx[0]).clamp(-5.0, 5.0);
        pos[1] = (pos[1] + dx[1]).clamp(-5.0, 5.0);
    }
    let mut ok2 = 0usize;
    for _ in 0..300 {
        let pulse = (next_u32(&mut rng) & 1) as u8;
        q2 ^= pulse;
        let disc = [
            (next_u32(&mut rng) & 1) as u8,
            1 - pulse,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let act = (next_u32(&mut rng) & 1) as u16;
        let sgn = (if q2 == 0 { 1.0 } else { -1.0 }) * (if act == 1 { 1.0 } else { -1.0 });
        let dx = [sgn * vx, sgn * vy];
        let p = ag2.step_frozen(&pos, &disc, pa2, Some(act));
        pa2 = Some(act);
        ok2 += usize::from(p.values[0] * dx[0] + p.values[1] * dx[1] > 0.5);
    }
    assert!(ag2.n_modes() == 2 && ok2 >= 297 && ag2_sc.n_modes() == 1);

    // M3a + M3b + M3c: anti-forgetting + symmetry + Unknown gate + pure bisimulation collapse.
    let mut ag3 = RelationAgent::new(RelationConfig::binary(0, 3, 2, 9630));
    let (mut h3, mut pa3, mut rew3) = (0u8, None, 0.0);
    for _ in 0..1200 {
        let s = (next_u32(&mut rng) & 1) as u8;
        h3 ^= s;
        let disc = [
            1 - s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let a = ag3.step_control(&[], &disc, pa3, rew3, 100, true);
        pa3 = Some(a);
        rew3 = f64::from(u8::from(a == u16::from(h3)));
    }
    let pre_m = ag3.stats().bisim_merged;
    let mut ok3 = 0usize;
    for t in 0..2400usize {
        let s = (next_u32(&mut rng) & 1) as u8;
        h3 ^= s;
        let disc = [
            1 - s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let g = ag3.query_action(&[], &disc, pa3);
        let a = ag3.step_control(&[], &disc, pa3, rew3, 5, true);
        if t >= 1200 && g == Some(u16::from(h3)) {
            ok3 += 1;
        }
        pa3 = Some(a);
        rew3 = f64::from(u8::from(a == u16::from(h3)));
    }
    assert!(
        ag3.n_modes() == 2
            && ag3.stats().bisim_merged == pre_m
            && ok3 >= 1176
            && !ag3.validated_symmetries().is_empty()
    );

    let mut ag3b = RelationAgent::new(RelationConfig::binary(0, 3, 2, 9631));
    let (mut hb, mut pab, mut rewb) = (0u8, None, 0.0);
    for _ in 0..600 {
        let s = (next_u32(&mut rng) & 1) as u8;
        hb ^= s;
        let disc = [
            s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = ag3b.step_control(&[], &disc, pab, rewb, 0, true);
        let a = if hb == 0 {
            (next_u32(&mut rng) & 1) as u16
        } else {
            0
        };
        pab = Some(a);
        rewb = f64::from(u8::from(hb == 0 && a == 0));
    }
    for _ in 0..320 {
        let s = (next_u32(&mut rng) & 1) as u8;
        hb ^= s;
        let disc = [
            s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = ag3b.step_control(&[], &disc, pab, rewb, 0, true);
        let a = if hb == 0 {
            (next_u32(&mut rng) & 1) as u16
        } else {
            0
        };
        pab = Some(a);
        rewb = f64::from(u8::from(a == 0));
    }
    assert!(
        ag3b.n_modes() == 2
            && matches!(
                ag3b.classify_pair(0, 1),
                EquivState::Unknown {
                    probe_action: 1,
                    ..
                }
            )
            && ag3b.distinguishing_probe().is_some_and(|(_, a)| a == 1)
    );
    let (mut bra, mut brb) = (ag3b.clone(), ag3b.clone());
    let (mut ha, mut paa, mut rewa) = (hb, pab, rewb);
    let (mut hb2, mut pab2, mut rewb2) = (hb, pab, rewb);
    for _ in 0..160 {
        let s = (next_u32(&mut rng) & 1) as u8;
        ha ^= s;
        hb2 ^= s;
        let disc = [
            s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = bra.step_control(&[], &disc, paa, rewa, 0, true);
        let _ = brb.step_control(&[], &disc, pab2, rewb2, 0, true);
        let a = if ha == 1 {
            1
        } else {
            (next_u32(&mut rng) & 1) as u16
        };
        paa = Some(a);
        pab2 = Some(a);
        rewa = f64::from(u8::from(a == 0));
        rewb2 = f64::from(u8::from(a == 0 || hb2 == 1));
    }
    assert_eq!((bra.n_modes(), brb.n_modes()), (1, 2));

    let pat = [1u8, 0, 0];
    let mut p3 = RelationAgent::new(RelationConfig::binary(0, 1, 0, 9632));
    let mut p3_off = RelationAgent::new(RelationConfig {
        enable_bisim: false,
        ..RelationConfig::binary(0, 1, 0, 9632)
    });
    for t in 0..600usize {
        let o = [pat[t % 3]];
        let y = [f64::from(pat[(t + 1) % 3])];
        let _ = p3.observe(&[], &o, None, None, Some(&y), true);
        let _ = p3_off.observe(&[], &o, None, None, Some(&y), true);
    }
    let ps = p3.stats();
    for t in 600..1200usize {
        let o = [pat[t % 3]];
        let _ = p3.observe(&[], &o, None, None, Some(&[0.0]), true);
        let _ = p3_off.observe(&[], &o, None, None, Some(&[0.0]), true);
    }
    assert!(
        p3.n_modes() == 1
            && p3.stats().bisim_merged - ps.bisim_merged >= 2
            && p3.stats().pruned_unreachable == ps.pruned_unreachable
            && p3_off.n_modes() == 3
    );
}

#[test]
fn stage7_1_e1_e2_m4abc_dev_contracts() {
    let (mut e1_ok, mut e1_zc, mut e2a, mut e2b, mut e2c, mut e2d, mut e2d_off) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut m4a_ok, mut m4b_ok, mut m4b_nl, mut m4c_ok) = (0usize, 0usize, 0usize, 0usize);

    for seed in 9540..=9543u64 {
        let mut r = seed ^ 0x7100_0001;

        // --- S71-E1: 1e-3x & 1e+3x scale invariance + zero_center ablation ---
        let th = unif_f64(&mut r, 0.0, std::f64::consts::TAU);
        let (vx, vy) = (th.cos(), th.sin());
        let p_slot = (next_u32(&mut r) as usize) % 3;
        let p_inv = (next_u32(&mut r) & 1) as u8;
        let run_scaled =
            |scale: f64, zc: bool, dyn_sc: bool, r: &mut u64| -> (bool, usize, usize) {
                let mut ag = RelationAgent::new(RelationConfig {
                    scalar_surprise_zero_center: zc,
                    scalar_surprise_only: dyn_sc,
                    ..RelationConfig::continuous(2, 3, 2, 2, seed ^ 0x7110)
                });
                let (mut q, mut pa) = (0u8, None);
                for _ in 0..1200 {
                    let p = (next_u32(r) & 1) as u8;
                    q ^= p;
                    let mut d = [(next_u32(r) & 1) as u8; 3];
                    for b in &mut d {
                        *b = (next_u32(r) & 1) as u8;
                    }
                    d[p_slot] = p ^ p_inv;
                    let a = (next_u32(r) & 1) as u16;
                    let s = (if q == 0 { 1.0 } else { -1.0 }) * (if a == 1 { 1.0 } else { -1.0 });
                    let dx = [
                        scale * (s * vx + 0.02 * gauss_f64(r)),
                        scale * (s * vy + 0.02 * gauss_f64(r)),
                    ];
                    let _ = ag.observe(&[0.0, 0.0], &d, pa, Some(a), Some(&dx), true);
                    pa = Some(a);
                }
                let (mut dir_ok, mut sq, mut out_len) = (0usize, 0.0f64, 0usize);
                for _ in 0..200 {
                    let p = (next_u32(r) & 1) as u8;
                    q ^= p;
                    let mut d = [(next_u32(r) & 1) as u8; 3];
                    for b in &mut d {
                        *b = (next_u32(r) & 1) as u8;
                    }
                    d[p_slot] = p ^ p_inv;
                    let a = (next_u32(r) & 1) as u16;
                    let s = (if q == 0 { 1.0 } else { -1.0 }) * (if a == 1 { 1.0 } else { -1.0 });
                    let dx = [scale * s * vx, scale * s * vy];
                    let pr = ag.step_frozen(&[0.0, 0.0], &d, pa, Some(a));
                    pa = Some(a);
                    out_len = pr.values.len();
                    if out_len == 2 {
                        dir_ok += usize::from(
                            pr.values[0] * dx[0] + pr.values[1] * dx[1] > 0.5 * scale * scale,
                        );
                        sq +=
                            0.5 * ((pr.values[0] - dx[0]).powi(2) + (pr.values[1] - dx[1]).powi(2));
                    }
                }
                let nrmse = (sq / 200.0).sqrt() / scale;
                (
                    ag.n_modes() == 2 && dir_ok >= 198 && nrmse < 0.10,
                    ag.n_modes(),
                    out_len,
                )
            };
        let (ok_lo, _, _) = run_scaled(1e-3, false, false, &mut r);
        let (ok_hi, _, _) = run_scaled(1e3, false, false, &mut r);
        let (_, zc_st, zc_len) = run_scaled(1.0, true, false, &mut r);
        let (_, _, dyn_len) = run_scaled(1.0, false, true, &mut r);
        e1_ok += usize::from(ok_lo && ok_hi && zc_len == 2 && dyn_len == 2);
        e1_zc += usize::from(zc_st >= 2);

        // --- S71-E2: Four-quadrant equivalence ---
        // (a) Bilateral missing: 0 and 5 visits on action 1 (q0 fails vs q1 wins) -> 0 false merges.
        let mut ok_a = true;
        for visits in [0usize, 5usize] {
            let mut ag = RelationAgent::new(RelationConfig::binary(
                0,
                3,
                2,
                seed ^ 0x7120 ^ visits as u64,
            ));
            let (mut h, mut pa, mut rew) = (0u8, None, 0.0);
            for _ in 0..500 {
                let s = (next_u32(&mut r) & 1) as u8;
                h ^= s;
                let d = [
                    s,
                    (next_u32(&mut r) & 1) as u8,
                    (next_u32(&mut r) & 1) as u8,
                ];
                let _ = ag.step_control(&[], &d, pa, rew, 0, true);
                pa = Some(0);
                rew = f64::from(u8::from(h == 0));
            }
            // Shift action 0 to 1.0 in BOTH states; give exactly `visits` visits of action 1 in each state.
            let (mut v0, mut v1) = (0usize, 0usize);
            for _ in 0..320 {
                let s = (next_u32(&mut r) & 1) as u8;
                h ^= s;
                let d = [
                    s,
                    (next_u32(&mut r) & 1) as u8,
                    (next_u32(&mut r) & 1) as u8,
                ];
                let _ = ag.step_control(&[], &d, pa, rew, 0, true);
                let a = if h == 0 && v0 < visits {
                    v0 += 1;
                    1u16
                } else if h == 1 && v1 < visits {
                    v1 += 1;
                    1u16
                } else {
                    0u16
                };
                pa = Some(a);
                rew = if a == 0 {
                    1.0
                } else {
                    f64::from(u8::from(h == 1))
                };
            }
            if ag.n_modes() != 2 {
                ok_a = false;
            }
        }
        e2a += usize::from(ok_a);

        // (b) Unilateral missing
        let mut agb = RelationAgent::new(RelationConfig::binary(0, 3, 2, seed ^ 0x7121));
        let (mut hb, mut pab, mut rwb) = (0u8, None, 0.0);
        for _ in 0..600 {
            let s = (next_u32(&mut r) & 1) as u8;
            hb ^= s;
            let d = [
                s,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            let _ = agb.step_control(&[], &d, pab, rwb, 0, true);
            let a = if hb == 0 {
                (next_u32(&mut r) & 1) as u16
            } else {
                0
            };
            pab = Some(a);
            rwb = f64::from(u8::from(hb == 0 && a == 0));
        }
        for _ in 0..320 {
            let s = (next_u32(&mut r) & 1) as u8;
            hb ^= s;
            let d = [
                s,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            let _ = agb.step_control(&[], &d, pab, rwb, 0, true);
            let a = if hb == 0 {
                (next_u32(&mut r) & 1) as u16
            } else {
                0
            };
            pab = Some(a);
            rwb = f64::from(u8::from(a == 0));
        }
        let unk_b = agb.n_modes() == 2
            && matches!(
                agb.classify_pair(0, 1),
                EquivState::Unknown {
                    probe_action: 1,
                    ..
                }
            );
        let (mut ba, mut bb) = (agb.clone(), agb.clone());
        let (mut ha, mut paa, mut rwa, mut hb2, mut pab2, mut rwb2) = (hb, pab, rwb, hb, pab, rwb);
        for _ in 0..160 {
            let s = (next_u32(&mut r) & 1) as u8;
            ha ^= s;
            hb2 ^= s;
            let d = [
                s,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            let _ = ba.step_control(&[], &d, paa, rwa, 0, true);
            let _ = bb.step_control(&[], &d, pab2, rwb2, 0, true);
            let a = if ha == 1 {
                1
            } else {
                (next_u32(&mut r) & 1) as u16
            };
            paa = Some(a);
            pab2 = Some(a);
            rwa = f64::from(u8::from(a == 0));
            rwb2 = f64::from(u8::from(a == 0 || hb2 == 1));
        }
        e2b += usize::from(unk_b && ba.n_modes() == 1 && bb.n_modes() == 2);

        // (c) World A (25% noise) vs (d) World B (50/50 fair coin) from identical pre-trained 2-state base
        let mut base_e2 = RelationAgent::new(RelationConfig::binary(0, 3, 2, seed ^ 0x7122));
        let (mut h2, mut pa2, mut rw2) = (0u8, None, 0.0);
        for _ in 0..800 {
            let s = (next_u32(&mut r) & 1) as u8;
            h2 ^= s;
            let d = [
                s,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            let a = base_e2.step_control(&[], &d, pa2, rw2, 100, true);
            pa2 = Some(a);
            rw2 = f64::from(u8::from(a == u16::from(h2)));
        }
        let mut wa = base_e2.clone();
        let (mut ha_w, mut paa_w, mut rwa_w) = (h2, pa2, rw2);
        let pre_ma = wa.stats().bisim_merged;
        for _ in 0..1200 {
            let s = (next_u32(&mut r) & 1) as u8;
            ha_w ^= s;
            let d = [
                s,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            let a = wa.step_control(&[], &d, paa_w, rwa_w, 100, true);
            let flip = (next_u32(&mut r) % 4) == 0;
            let good = (a == u16::from(ha_w)) ^ flip;
            paa_w = Some(a);
            rwa_w = f64::from(u8::from(good));
        }
        let mut wa_ok = 0usize;
        for _ in 0..200 {
            let s = (next_u32(&mut r) & 1) as u8;
            ha_w ^= s;
            let d = [
                s,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            let a = wa.select_action_frozen(&[], &d, paa_w);
            paa_w = Some(a.unwrap_or(0));
            wa_ok += usize::from(a == Some(u16::from(ha_w)));
        }
        let ok_c = wa.n_modes() == 2 && wa.stats().bisim_merged == pre_ma && wa_ok >= 196;
        e2c += usize::from(ok_c);

        let mut wb = base_e2.clone();
        let mut wb_off = RelationAgent::new(RelationConfig {
            enable_bisim: false,
            ..RelationConfig::binary(0, 3, 2, seed ^ 0x7122)
        });
        let (mut hb_o, mut pab_o, mut rwb_o) = (0u8, None, 0.0);
        for _ in 0..800 {
            let s = (next_u32(&mut r) & 1) as u8;
            hb_o ^= s;
            let d = [
                s,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            let a = wb_off.step_control(&[], &d, pab_o, rwb_o, 100, true);
            pab_o = Some(a);
            rwb_o = f64::from(u8::from(a == u16::from(hb_o)));
        }
        let (mut pab_w, mut rwb_w) = (pa2, rw2);
        let pre_db = wb.stats();
        for _ in 0..2000 {
            let s = (next_u32(&mut r) & 1) as u8;
            let d = [
                s,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            let a = wb.step_control(&[], &d, pab_w, rwb_w, 100, true);
            let a2 = wb_off.step_control(&[], &d, pab_o, rwb_o, 100, true);
            let coin = f64::from((next_u32(&mut r) & 1) as u8);
            pab_w = Some(a);
            rwb_w = coin;
            pab_o = Some(a2);
            rwb_o = coin;
        }
        let ok_d = wb.n_modes() == 1
            && wb.stats().bisim_merged > pre_db.bisim_merged
            && wb.stats().pruned_unreachable == pre_db.pruned_unreachable;
        e2d += usize::from(ok_d);
        e2d_off += usize::from(wb_off.n_modes() < 2);

        // --- M4a: a* = 1[x > 0] purely from reward feedback ---
        let x_slot = (next_u32(&mut r) as usize) % 3;
        let pos_a = (next_u32(&mut r) & 1) as u16;
        let neg_a = 1 - pos_a;
        let mut ag4a = RelationAgent::new(RelationConfig::binary(3, 0, 2, seed ^ 0x7141));
        let (mut pa4a, mut rw4a) = (None, 0.0);
        for _ in 0..1200 {
            let x = [gauss_f64(&mut r), gauss_f64(&mut r), gauss_f64(&mut r)];
            let xv = x[x_slot];
            let a = ag4a.step_control(&x, &[], pa4a, rw4a, 100, true);
            pa4a = Some(a);
            rw4a = f64::from(u8::from(a == if xv > 0.0 { pos_a } else { neg_a }));
        }
        let (mut acc4a, mut cov4a, mut flp4a) = (0usize, 0usize, 0usize);
        for _ in 0..200 {
            let xv = unif_f64(&mut r, 0.05, 3.0);
            let mut xp = [gauss_f64(&mut r), gauss_f64(&mut r), gauss_f64(&mut r)];
            let mut xn = xp;
            xp[x_slot] = xv;
            xn[x_slot] = -xv;
            let ap = ag4a.query_action(&xp, &[], pa4a);
            let an = ag4a.query_action(&xn, &[], pa4a);
            cov4a += usize::from(ap.is_some()) + usize::from(an.is_some());
            acc4a += usize::from(ap == Some(pos_a)) + usize::from(an == Some(neg_a));
            flp4a += usize::from(ap.is_some() && an.is_some() && ap != an);
        }
        let ok4a = acc4a >= 380 && cov4a >= 380 && flp4a >= 184;
        m4a_ok += usize::from(ok4a);

        // --- M4b -> M4c: a* = 1[x > c], then seamless a* = 1[x > c] ^ q ---
        let c_slot = (next_u32(&mut r) as usize) % 3;
        let cue_bit = (next_u32(&mut r) as usize) % 3;
        let cue_pol = (next_u32(&mut r) & 1) as u8;
        let mode_bit = (cue_bit + 1 + (next_u32(&mut r) as usize % 2)) % 3;
        let mode_pol = (next_u32(&mut r) & 1) as u8;
        let gt_a = (next_u32(&mut r) & 1) as u16;
        let le_a = 1 - gt_a;
        let mk_c4 = |v: f64, r: &mut u64| {
            let mut a = [gauss_f64(r), gauss_f64(r), gauss_f64(r)];
            a[c_slot] = v;
            a
        };
        let mk_d4 = |cue: bool, pulse: Option<u8>, r: &mut u64| {
            let mut d = [(next_u32(r) & 1) as u8; 3];
            for b in &mut d {
                *b = (next_u32(r) & 1) as u8;
            }
            d[cue_bit] = if cue { cue_pol } else { 1 - cue_pol };
            if let Some(p) = pulse {
                d[mode_bit] = if p == 1 { mode_pol } else { 1 - mode_pol };
            }
            d
        };
        let mut ag4b = RelationAgent::new(RelationConfig::binary(3, 3, 2, seed ^ 0x7142));
        let mut ag4b_nl = RelationAgent::new(RelationConfig {
            enable_latch: false,
            ..RelationConfig::binary(3, 3, 2, seed ^ 0x7142)
        });
        for _ in 0..1000 {
            ag4b.reset_episode();
            ag4b_nl.reset_episode();
            let c = unif_f64(&mut r, -5.0, 5.0);
            let x = unif_f64(&mut r, -5.0, 5.0);
            let delay = 1 + (next_u32(&mut r) as usize % 5);
            let (c0, d0) = (mk_c4(c, &mut r), mk_d4(true, None, &mut r));
            let _ = ag4b.observe(&c0, &d0, None, None, None, true);
            let _ = ag4b_nl.observe(&c0, &d0, None, None, None, true);
            for _ in 0..delay {
                let (cd, dd) = (mk_c4(gauss_f64(&mut r), &mut r), mk_d4(false, None, &mut r));
                let _ = ag4b.observe(&cd, &dd, None, None, None, true);
                let _ = ag4b_nl.observe(&cd, &dd, None, None, None, true);
            }
            let (cx, dx) = (mk_c4(x, &mut r), mk_d4(false, None, &mut r));
            let want = if x > c { gt_a } else { le_a };
            let a = ag4b.step_control(&cx, &dx, None, 0.0, 100, true);
            let _ = ag4b.step_control(&cx, &dx, Some(a), f64::from(u8::from(a == want)), 0, true);
            let a_nl = ag4b_nl.step_control(&cx, &dx, None, 0.0, 100, true);
            let _ = ag4b_nl.step_control(
                &cx,
                &dx,
                Some(a_nl),
                f64::from(u8::from(a_nl == want)),
                0,
                true,
            );
        }
        let eval_4b = |ag: &mut RelationAgent, lo: f64, hi: f64, r: &mut u64| -> (usize, usize) {
            let (mut ok, mut sw) = (0usize, 0usize);
            for _ in 0..100 {
                let c = unif_f64(r, lo, hi);
                let x = unif_f64(r, lo, hi);
                let delay = 10 + (next_u32(r) as usize % 11);
                ag.reset_runtime();
                let _ = ag.step_frozen(&mk_c4(c, r), &mk_d4(true, None, r), None, None);
                for _ in 0..delay {
                    let _ =
                        ag.step_frozen(&mk_c4(gauss_f64(r), r), &mk_d4(false, None, r), None, None);
                }
                let a1 = ag.select_action_frozen(&mk_c4(x, r), &mk_d4(false, None, r), None);
                ok += usize::from(a1 == Some(if x > c { gt_a } else { le_a }));
                ag.reset_runtime();
                let _ = ag.step_frozen(&mk_c4(x, r), &mk_d4(true, None, r), None, None);
                for _ in 0..delay {
                    let _ =
                        ag.step_frozen(&mk_c4(gauss_f64(r), r), &mk_d4(false, None, r), None, None);
                }
                let a2 = ag.select_action_frozen(&mk_c4(c, r), &mk_d4(false, None, r), None);
                sw += usize::from(a1.is_some() && a2.is_some() && a1 != a2);
            }
            (ok, sw)
        };
        let (in4b, _) = eval_4b(&mut ag4b, -5.0, 5.0, &mut r);
        let (oo4b, sw4b) = eval_4b(&mut ag4b, -25.0, 25.0, &mut r);
        let (nl_in, _) = eval_4b(&mut ag4b_nl, -5.0, 5.0, &mut r);
        let ok4b = ag4b.latched_slots() >= 1 && in4b >= 92 && oo4b >= 92 && sw4b >= 88;
        m4b_ok += usize::from(ok4b);
        m4b_nl += usize::from(nl_in >= 92);

        // Seamless M4c continuation!
        for _ in 0..1000 {
            ag4b.reset_episode();
            let c = unif_f64(&mut r, -5.0, 5.0);
            let x = unif_f64(&mut r, -5.0, 5.0);
            let delay = 1 + (next_u32(&mut r) as usize % 5);
            let mut q = 0u8;
            let _ = ag4b.observe(
                &mk_c4(c, &mut r),
                &mk_d4(true, Some(0), &mut r),
                None,
                None,
                None,
                true,
            );
            for _ in 0..delay {
                let p = (next_u32(&mut r) & 1) as u8;
                q ^= p;
                let _ = ag4b.observe(
                    &mk_c4(gauss_f64(&mut r), &mut r),
                    &mk_d4(false, Some(p), &mut r),
                    None,
                    None,
                    None,
                    true,
                );
            }
            let pq = (next_u32(&mut r) & 1) as u8;
            q ^= pq;
            let (cx, dx) = (mk_c4(x, &mut r), mk_d4(false, Some(pq), &mut r));
            let gt = (x > c) ^ (q == 1);
            let want = if gt { gt_a } else { le_a };
            let a = ag4b.step_control(&cx, &dx, None, 0.0, 100, true);
            let _ = ag4b.step_control(
                &cx,
                &mk_d4(false, Some(0), &mut r),
                Some(a),
                f64::from(u8::from(a == want)),
                0,
                true,
            );
        }
        let (mut q0_ok, mut q1_ok, mut sw_c, mut mf_c) = (0usize, 0usize, 0usize, 0usize);
        for ep in 0..60usize {
            let (c, x) = (unif_f64(&mut r, -25.0, 25.0), unif_f64(&mut r, -25.0, 25.0));
            let delay = 10 + (next_u32(&mut r) as usize % 11);
            let pulses: Vec<u8> = (0..delay).map(|_| (next_u32(&mut r) & 1) as u8).collect();
            let run_one =
                |ag: &mut RelationAgent, cv: f64, xv: f64, end_q: u8, r: &mut u64| -> Option<u16> {
                    ag.reset_runtime();
                    let mut q = 0u8;
                    let _ = ag.step_frozen(&mk_c4(cv, r), &mk_d4(true, Some(0), r), None, None);
                    for &p in &pulses {
                        q ^= p;
                        let _ = ag.step_frozen(
                            &mk_c4(gauss_f64(r), r),
                            &mk_d4(false, Some(p), r),
                            None,
                            None,
                        );
                    }
                    let last_p = q ^ end_q;
                    ag.select_action_frozen(&mk_c4(xv, r), &mk_d4(false, Some(last_p), r), None)
                };
            let a0 = run_one(&mut ag4b, c, x, 0, &mut r);
            let a1 = run_one(&mut ag4b, c, x, 1, &mut r);
            let a_sw = run_one(&mut ag4b, x, c, (ep & 1) as u8, &mut r);
            let a_ref = if (ep & 1) == 0 { a0 } else { a1 };
            q0_ok += usize::from(a0 == Some(if x > c { gt_a } else { le_a }));
            q1_ok += usize::from(a1 == Some(if x <= c { gt_a } else { le_a }));
            mf_c += usize::from(a0.is_some() && a1.is_some() && a0 != a1);
            sw_c += usize::from(a_ref.is_some() && a_sw.is_some() && a_ref != a_sw);
        }
        let ok4c = ag4b.n_modes() == 2 && q0_ok >= 54 && q1_ok >= 54 && sw_c >= 51 && mf_c >= 54;
        m4c_ok += usize::from(ok4c);
    }
    assert_eq!(
        (
            e1_ok, e1_zc, e2a, e2b, e2c, e2d, e2d_off, m4a_ok, m4b_ok, m4b_nl, m4c_ok
        ),
        (4, 0, 4, 4, 4, 4, 0, 4, 4, 0, 4)
    );
}
