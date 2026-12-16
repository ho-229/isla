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
