//! Stage 8.2 development tests (strictly on disjoint dev seeds `9200..=9279`).
//! Confirmatory unseen seeds (`29000..=29023`) are never touched here.

use crate::expr::next_u32;
use crate::relation::affine::RlsAffine;
use crate::{
    LearningValueProbe, ModeGraph, ModeRule, Perm, RelationAgent, RelationConfig, TransKey,
    save_bytes,
};

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

fn gauss_f64(rng: &mut u64) -> f64 {
    let u1 = (f64::from(next_u32(rng)) + 1.0) / (f64::from(u32::MAX) + 2.0);
    let u2 = (f64::from(next_u32(rng)) + 1.0) / (f64::from(u32::MAX) + 2.0);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn two_state_toggle(key: TransKey) -> ModeGraph {
    ModeGraph(vec![
        ModeRule {
            key,
            next0: 0,
            next1: 1,
        },
        ModeRule {
            key,
            next0: 1,
            next1: 0,
        },
    ])
}

fn two_state_ctx(key: TransKey) -> ModeGraph {
    ModeGraph(vec![
        ModeRule {
            key,
            next0: 0,
            next1: 1,
        },
        ModeRule {
            key,
            next0: 0,
            next1: 1,
        },
    ])
}

#[test]
fn stage8_2_r1_pure_cls_reversibility_and_opposite_import_dev() {
    let (mut pass_a, mut pass_b) = (0usize, 0usize);
    for seed in 9200..=9207u64 {
        let mut rng = seed ^ 0x8201;
        // R1a: Pure-cls Phase 1 (x0 > 0) -> Flip (x0 <= 0) + Shift & Return (x1 > 0 -> x0 > 0).
        let mut ag = RelationAgent::new(RelationConfig::binary(2, 0, 0, seed));
        for _ in 0..1200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let y = [f64::from(x[0] > 0.0)];
            let _ = ag.observe(&x, &[], None, None, Some(&y), true);
        }
        let c0_id = ag.active_concept_of_mode(0);
        let c0_bytes = c0_id.and_then(|id| {
            ag.export_concepts()
                .into_iter()
                .find(|p| p.id == id)
                .map(|p| save_bytes(&p).unwrap())
        });

        let mut ag_flip = ag.clone();
        for _ in 0..600 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let y = [f64::from(x[0] <= 0.0)];
            let _ = ag_flip.observe(&x, &[], None, None, Some(&y), true);
        }
        let mut ok_flip = 0usize;
        for _ in 0..200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let p = ag_flip.query(&x, &[], None, None).values[0];
            ok_flip += usize::from((p >= 0.5) == (x[0] <= 0.0));
        }
        let c0_flip_bytes = c0_id.and_then(|id| {
            ag_flip
                .export_concepts()
                .into_iter()
                .find(|p| p.id == id)
                .map(|p| save_bytes(&p).unwrap())
        });

        let mut ag_sr = ag.clone();
        for _ in 0..1200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let y = [f64::from(x[1] > 0.0)];
            let _ = ag_sr.observe(&x, &[], None, None, Some(&y), true);
        }
        let mut ok_p2 = 0usize;
        for _ in 0..200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let p = ag_sr.query(&x, &[], None, None).values[0];
            ok_p2 += usize::from((p >= 0.5) == (x[1] > 0.0));
        }
        for _ in 0..600 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let y = [f64::from(x[0] > 0.0)];
            let _ = ag_sr.observe(&x, &[], None, None, Some(&y), true);
        }
        let mut ok_p3 = 0usize;
        for _ in 0..200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let p = ag_sr.query(&x, &[], None, None).values[0];
            ok_p3 += usize::from((p >= 0.5) == (x[0] > 0.0));
        }
        let c0_sr_bytes = c0_id.and_then(|id| {
            ag_sr
                .export_concepts()
                .into_iter()
                .find(|p| p.id == id)
                .map(|p| save_bytes(&p).unwrap())
        });
        let a_ok = c0_id.is_some()
            && ok_flip as f64 / 200.0 >= 0.92
            && c0_bytes == c0_flip_bytes
            && ok_p2 as f64 / 200.0 >= 0.92
            && ok_p3 as f64 / 200.0 >= 0.92
            && ag_sr.active_concept_of_mode(0) == c0_id
            && c0_bytes == c0_sr_bytes;
        pass_a += usize::from(a_ok);
        println!(
            "[R1a dev {seed}] flip={:.3} p2={:.3} p3={:.3} same_id={} ok={a_ok}",
            ok_flip as f64 / 200.0,
            ok_p2 as f64 / 200.0,
            ok_p3 as f64 / 200.0,
            ag_sr.active_concept_of_mode(0) == c0_id
        );

        // R1b (P0-B): Learn |x| < 2.5 -> export -> import into agent facing |x| >= 2.5.
        let mut src = RelationAgent::new(RelationConfig::binary(1, 0, 0, seed ^ 0x11));
        for _ in 0..1000 {
            let x = [unif_f64(&mut rng, -5.0, 5.0)];
            let y = [f64::from(x[0].abs() < 2.5)];
            let _ = src.observe(&x, &[], None, None, Some(&y), true);
        }
        let exported = src.export_concepts();
        let mut imp = RelationAgent::new(RelationConfig::binary(1, 0, 0, seed ^ 0x22));
        let mut cold = RelationAgent::new(RelationConfig::binary(1, 0, 0, seed ^ 0x22));
        let _ = imp.import_concepts(&exported);
        for _ in 0..600 {
            let x = [unif_f64(&mut rng, -5.0, 5.0)];
            let y = [f64::from(x[0].abs() >= 2.5)];
            let _ = imp.observe(&x, &[], None, None, Some(&y), true);
            let _ = cold.observe(&x, &[], None, None, Some(&y), true);
        }
        let (mut ok_imp, mut ok_cold) = (0usize, 0usize);
        for _ in 0..200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0)];
            let truth = x[0].abs() >= 2.5;
            ok_imp += usize::from((imp.query(&x, &[], None, None).values[0] >= 0.5) == truth);
            ok_cold += usize::from((cold.query(&x, &[], None, None).values[0] >= 0.5) == truth);
        }
        let b_ok = ok_imp as f64 / 200.0 >= 0.90;
        pass_b += usize::from(b_ok);
        println!(
            "[R1b dev {seed}] imp={:.3}(exp={},act={:?},rev={}) cold={:.3} ok={b_ok}",
            ok_imp as f64 / 200.0,
            exported.len(),
            imp.active_concept_of_mode(0),
            imp.stats().revocations,
            ok_cold as f64 / 200.0
        );
    }
    assert!(
        pass_a >= 7 && pass_b >= 7,
        "R1 dev failed: a={pass_a}/8 b={pass_b}/8"
    );
}

#[test]
fn stage8_2_r2_per_action_continuous_isolation_dev() {
    let mut passed = 0usize;
    for seed in 9210..=9217u64 {
        let mut rng = seed ^ 0x8202;
        let mut ag = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::continuous(1, 0, 2, 1, seed)
        });
        for i in 0..512usize {
            let a = (i & 1) as u16;
            let x = unif_f64(&mut rng, -4.0, 4.0);
            let y = if a == 0 { x } else { 2.0 * x };
            let _ = ag.observe(&[x], &[], None, Some(a), Some(&[y]), true);
        }
        let a1_cnt_before = ag.mode_action_affine_updates(0, Some(1));
        let a1_pre = ag.query(&[1.0], &[], None, Some(1));
        // Flip ONLY action 0 to y = -x; action 1 receives ZERO visits.
        for _ in 0..256 {
            let x = unif_f64(&mut rng, -4.0, 4.0);
            let _ = ag.observe(&[x], &[], None, Some(0), Some(&[-x]), true);
        }
        let a1_cnt_after = ag.mode_action_affine_updates(0, Some(1));
        let a1_post = ag.query(&[1.0], &[], None, Some(1));
        let a0_post = ag.query(&[1.0], &[], None, Some(0));
        let ok = a1_pre.perm == Perm::Predict
            && a1_cnt_before == 256
            && a1_cnt_after == a1_cnt_before
            && a1_post.perm == Perm::Predict
            && (a1_post.values[0] - 2.0).abs() < 0.05
            && a0_post.perm == Perm::Predict
            && (a0_post.values[0] - (-1.0)).abs() < 0.15;
        passed += usize::from(ok);
        println!(
            "[R2 dev {seed}] a1_cnt={a1_cnt_before}->{a1_cnt_after} a1={:.4}({:?}) a0={:.4}({:?}) ok={ok}",
            a1_post.values[0], a1_post.perm, a0_post.values[0], a0_post.perm
        );
    }
    assert_eq!(passed, 8, "R2 dev failed: {passed}/8");
}

#[test]
fn stage8_2_r3_finite_latch_competition_schur_and_dimkey_dev() {
    // 1. Exact Schur complement verification for `RlsAffine::drop_col`.
    let mut srng = 9229u64;
    let mut full = RlsAffine::new(4, 2, 0.05);
    let mut sub = RlsAffine::new(3, 2, 0.05);
    for _ in 0..60 {
        let z = [
            gauss_f64(&mut srng),
            gauss_f64(&mut srng),
            gauss_f64(&mut srng),
            gauss_f64(&mut srng),
        ];
        let y = [
            1.5 * z[0] - 2.0 * z[2] + 0.7 * z[3] + 0.3,
            -0.8 * z[0] + 1.1 * z[3] - 0.2,
        ];
        full.update(&z, &y);
        sub.update(&[z[0], z[2], z[3]], &y);
    }
    let dropped = full.drop_col(1);
    let max_w_err = dropped
        .w
        .iter()
        .zip(sub.w.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let max_p_err = dropped
        .p_mat
        .iter()
        .zip(sub.p_mat.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_w_err < 1e-10 && max_p_err < 1e-10,
        "Schur drop_col mismatch: w={max_w_err:e} p={max_p_err:e}"
    );

    // 2. 5D sequential memory across 6 phases (dims 0, 1, 2, 3, 4, then return to dim 0).
    let mut passed = 0usize;
    for seed in 9220..=9227u64 {
        let mut rng = seed ^ 0x8203;
        let mut ag = RelationAgent::new(RelationConfig {
            enable_modes: false,
            ..RelationConfig::continuous(5, 1, 0, 1, seed)
        });
        let eval_phase = |a: &RelationAgent, target_dim: usize, r: &mut u64| -> f64 {
            let mut sq = 0.0;
            for _ in 0..80 {
                let mut p = a.clone();
                p.reset_runtime();
                let cue: Vec<f64> = (0..5).map(|_| unif_f64(r, -5.0, 5.0)).collect();
                let _ = p.step_frozen(&cue, &[1], None, None);
                let delay = 2 + (next_u32(r) as usize % 3);
                for _ in 0..delay {
                    let noise: Vec<f64> = (0..5).map(|_| unif_f64(r, -5.0, 5.0)).collect();
                    let _ = p.step_frozen(&noise, &[0], None, None);
                }
                let qx: Vec<f64> = (0..5).map(|_| unif_f64(r, -5.0, 5.0)).collect();
                let pred = p.step_frozen(&qx, &[0], None, None).values[0];
                sq += (pred - cue[target_dim]).powi(2);
            }
            sq / 80.0
        };
        let train_phase = |a: &mut RelationAgent, target_dim: usize, eps: usize, r: &mut u64| {
            for _ in 0..eps {
                a.reset_episode();
                let cue: Vec<f64> = (0..5).map(|_| unif_f64(r, -5.0, 5.0)).collect();
                let _ = a.observe(&cue, &[1], None, None, None, true);
                let delay = 2 + (next_u32(r) as usize % 3);
                for _ in 0..delay {
                    let noise: Vec<f64> = (0..5).map(|_| unif_f64(r, -5.0, 5.0)).collect();
                    let _ = a.observe(&noise, &[0], None, None, None, true);
                }
                let qx: Vec<f64> = (0..5).map(|_| unif_f64(r, -5.0, 5.0)).collect();
                let _ = a.observe(&qx, &[0], None, None, Some(&[cue[target_dim]]), true);
            }
        };

        let mut dim0_id = None;
        let mut cap_ok = true;
        let mut mses = [0.0f64; 6];
        let mut dorm_after_5 = 0usize;
        let mut ids_p4 = Vec::new();
        let mut ids_p5 = Vec::new();
        for (phase, &dim) in [0usize, 1, 2, 3, 4, 0].iter().enumerate() {
            train_phase(&mut ag, dim, 640, &mut rng);
            cap_ok &= ag.latched_slots() <= 4;
            if phase == 0 {
                dim0_id = ag.active_latch_ids().first().copied();
            }
            if phase == 3 {
                ids_p4 = ag.active_latch_ids();
            }
            if phase == 4 {
                dorm_after_5 = ag.dormant_latches();
                ids_p5 = ag.active_latch_ids();
            }
            mses[phase] = eval_phase(&ag, dim, &mut rng);
        }
        let reactivated_same_id = dim0_id.is_some_and(|id| ag.active_latch_ids().contains(&id));
        let ok = cap_ok
            && mses[3] < 0.01
            && mses[4] < 0.01
            && mses[5] < 0.01
            && dorm_after_5 >= 1
            && ag.telemetry().latch_reactivations >= 1
            && reactivated_same_id;
        passed += usize::from(ok);
        println!(
            "[R3 dev {seed}] mse=[{:.2e},{:.2e},{:.2e},{:.2e},{:.2e},{:.2e}] dorm5={dorm_after_5} react={} p4={ids_p4:?} p5={ids_p5:?} p6={:?} ok={ok}",
            mses[0],
            mses[1],
            mses[2],
            mses[3],
            mses[4],
            mses[5],
            ag.telemetry().latch_reactivations,
            ag.active_latch_ids()
        );
    }
    assert!(passed >= 7, "R3 dev failed: {passed}/8");
}

#[test]
fn stage8_2_r4_equiv_coalitions_and_voting_dev() {
    let (mut pass_a, mut pass_b, mut pass_min, mut pass_col, mut off_col) = (0, 0, 0, 0, 0);
    for seed in 9230..=9237u64 {
        let mut rng = seed ^ 0x8204;

        // R4a (P0-A): Historical latch opposite slopes on fixed 2-state toggle graph.
        let base_a = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_geo_predicates: false,
            ..RelationConfig::binary(1, 2, 2, seed)
        });
        let mut ag_a = base_a.fork_with_mode_graph(two_state_toggle(TransKey::Disc(1)));
        for _ in 0..1400 {
            ag_a.reset_episode();
            let c = unif_f64(&mut rng, -5.0, 5.0);
            let _ = ag_a.observe(&[c], &[1, 0], None, None, None, true);
            let q = (next_u32(&mut rng) & 1) as u8;
            let _ = ag_a.observe(
                &[unif_f64(&mut rng, -5.0, 5.0)],
                &[0, q],
                None,
                None,
                None,
                true,
            );
            let a = (next_u32(&mut rng) & 1) as u16;
            let sign = if (q == 0) == (a == 1) { 1.0 } else { -1.0 };
            let prob = (0.5 + 0.5 * sign * (c / 5.0)).clamp(0.0, 1.0);
            let r = f64::from(unif_f64(&mut rng, 0.0, 1.0) < prob);
            let _ = ag_a.observe(
                &[unif_f64(&mut rng, -5.0, 5.0)],
                &[0, 0],
                None,
                Some(a),
                Some(&[r]),
                true,
            );
        }
        let a_ok =
            ag_a.n_modes() == 2 && ag_a.stats().bisim_merged == 0 && ag_a.latched_slots() >= 1;
        pass_a += usize::from(a_ok);

        // R4b: Nonlinear |x| opposite responses (zero linear slope, identical 0.50 marginal).
        let base_b = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::binary(1, 1, 2, seed ^ 0x4b)
        });
        let mut ag_b = base_b.fork_with_mode_graph(two_state_toggle(TransKey::Disc(0)));
        let (mut qb, mut pab, mut prb) = (0u8, None, 0.0);
        for _ in 0..1200 {
            let tog = (next_u32(&mut rng) & 1) as u8;
            qb ^= tog;
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let a = ag_b.step_control(&[x], &[tog], pab, prb, 20, true);
            let inside = x.abs() < 2.5;
            let a_star = u16::from(inside ^ (qb == 1));
            prb = f64::from(a == a_star);
            pab = Some(a);
        }
        let mut p_b = ag_b.clone();
        let mut pq = qb;
        let mut ok_b_n = 0usize;
        for _ in 0..200 {
            let tog = (next_u32(&mut rng) & 1) as u8;
            pq ^= tog;
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let fa = p_b.select_action_frozen(&[x], &[tog], None);
            ok_b_n += usize::from(fa == Some(u16::from((x.abs() < 2.5) ^ (pq == 1))));
        }
        let b_acc = ok_b_n as f64 / 200.0;
        let b_ok = ag_b.n_modes() == 2 && ag_b.stats().bisim_merged == 0 && b_acc >= 0.88;
        pass_b += usize::from(b_ok);

        // R4c-1: Minority origin (15%) unilateral exit from an ACTIVE Reversible Coalition.
        let base_m = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            enable_geo_predicates: false,
            ..RelationConfig::binary(0, 1, 2, seed ^ 0x4c)
        });
        let mut ag_m = base_m.fork_with_mode_graph(two_state_ctx(TransKey::Disc(0)));
        // Phase 1: identical rewards across q=0 (85%) and q=1 (15%) until Reversible Coalition joins.
        for _ in 0..320 {
            let q = u8::from((next_u32(&mut rng) % 100) < 15);
            let a = (next_u32(&mut rng) & 1) as u16;
            let r = f64::from(a == 0);
            let _ = ag_m.observe(&[], &[q], None, Some(a), Some(&[r]), true);
            if ag_m.coalition_count() >= 1 {
                break;
            }
        }
        let joined_before = ag_m.coalition_count() >= 1 && ag_m.n_modes() == 2;
        // Phase 2: ONLY minority q=1 flips to prefer a=1!
        for _ in 0..600 {
            let q = u8::from((next_u32(&mut rng) % 100) < 15);
            let a = (next_u32(&mut rng) & 1) as u16;
            let prefer = u16::from(q == 1);
            let p_rew = if a == prefer { 0.85 } else { 0.15 };
            let r = f64::from(unif_f64(&mut rng, 0.0, 1.0) < p_rew);
            let _ = ag_m.observe(&[], &[q], None, Some(a), Some(&[r]), true);
        }
        let qa0 = ag_m.query_action(&[], &[0], None);
        let qa1 = ag_m.query_action(&[], &[1], None);
        let m_ok = joined_before
            && ag_m.n_modes() == 2
            && ag_m.stats().bisim_merged == 0
            && ag_m.stats().coalition_exits >= 1
            && qa0 == Some(0)
            && qa1 == Some(1);
        pass_min += usize::from(m_ok);

        // R4c-2: Fair-coin continuous compression (`bisim_on -> 1`, `bisim_off -> 2`).
        let mut ag_on = ag_b.clone();
        let mut ag_off = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            enable_bisim: false,
            ..RelationConfig::binary(1, 1, 2, seed ^ 0x4b)
        })
        .fork_with_mode_graph(two_state_toggle(TransKey::Disc(0)));
        let (mut pa1, mut pr1, mut pa2, mut pr2) = (None, 0.0, None, 0.0);
        for _ in 0..1600 {
            let tog = (next_u32(&mut rng) & 1) as u8;
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let r = f64::from(next_u32(&mut rng) & 1);
            let a1 = ag_on.step_control(&[x], &[tog], pa1, pr1, 40, true);
            let a2 = ag_off.step_control(&[x], &[tog], pa2, pr2, 40, true);
            pa1 = Some(a1);
            pr1 = r;
            pa2 = Some(a2);
            pr2 = r;
        }
        pass_col += usize::from(ag_on.n_modes() == 1 && ag_on.stats().bisim_merged >= 1);
        off_col += usize::from(ag_off.n_modes() < 2);
        println!(
            "[R4 dev {seed}] R4a={a_ok}(st={},lat={}) R4b={b_ok}(acc={b_acc:.3},joins={},exits={}) min={m_ok}(qa={qa0:?}/{qa1:?},ex={}) col=({}/{},eq={:?},cj={},ce={},c={:?}/{:?})",
            ag_a.n_modes(),
            ag_a.latched_slots(),
            ag_b.stats().coalition_joins,
            ag_b.stats().coalition_exits,
            ag_m.stats().coalition_exits,
            ag_on.n_modes(),
            ag_off.n_modes(),
            if ag_on.n_modes() == 2 {
                Some(ag_on.classify_pair(0, 1))
            } else {
                None
            },
            ag_on.stats().coalition_joins,
            ag_on.stats().coalition_exits,
            ag_on.active_concept_of_mode(0),
            ag_on.active_concept_of_mode(1),
        );
    }
    assert!(
        pass_a >= 7 && pass_b >= 7 && pass_min >= 7 && pass_col >= 7 && off_col <= 1,
        "R4 dev failed: a={pass_a} b={pass_b} min={pass_min} col={pass_col} off={off_col}"
    );
}

#[test]
fn stage8_2_r5_plan_sym_init_reversibility_dev() {
    let (mut pass_p, mut pass_s, mut pass_i) = (0usize, 0usize, 0usize);
    for seed in 9240..=9247u64 {
        let mut rng = seed ^ 0x8205;

        // R5a: PlanGate vetoed after failures -> passive re-entry -> active probe -> reactivated!
        let g_key = ModeGraph(vec![
            ModeRule {
                key: TransKey::PrevAct(0),
                next0: 0,
                next1: 1,
            },
            ModeRule {
                key: TransKey::PrevAct(0),
                next0: 1,
                next1: 1,
            },
        ]);
        let mut ag_p = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_bisim: false,
            ..RelationConfig::binary(0, 0, 3, seed)
        })
        .fork_with_mode_graph(g_key);
        // Phase 1: learn key-door (a=0 prepares q=0->1, a=1 scores in q=1).
        for _ in 0..250 {
            ag_p.reset_episode();
            let (mut h, mut pa, mut rew) = (0u8, None, 0.0);
            for step in 0..4usize {
                let a = ag_p.step_control(&[], &[], pa, rew, 35, true);
                pa = Some(a);
                rew = 0.0;
                if a == 0 {
                    h = 1;
                } else if a == 1 && h == 1 {
                    rew = 1.0;
                    let _ = ag_p.step_control(&[], &[], pa, rew, 0, true);
                    break;
                }
                if step == 3 {
                    let _ = ag_p.step_control(&[], &[], pa, rew, 0, true);
                }
            }
        }
        // Phase 2: cause plan (0 -> 1) to fail 10 times so it gets vetoed.
        for _ in 0..10 {
            ag_p.reset_episode();
            let a0 = ag_p.step_control(&[], &[], None, 0.0, 0, true);
            let a1 = ag_p.step_control(&[], &[], Some(a0), 0.0, 0, true);
            let _ = ag_p.step_control(&[], &[], Some(a1), 0.0, 0, true);
        }
        let was_vetoed = ag_p.plan_gate_vetoed(0, 1);
        // Phase 3: restore key-door world with exploration so experiences vote with their feet.
        for _ in 0..600 {
            ag_p.reset_episode();
            let (mut h, mut pa, mut rew) = (0u8, None, 0.0);
            for step in 0..4usize {
                let a = ag_p.step_control(&[], &[], pa, rew, 40, true);
                pa = Some(a);
                rew = 0.0;
                if a == 0 {
                    h = 1;
                } else if a == 1 && h == 1 {
                    rew = 1.0;
                    let _ = ag_p.step_control(&[], &[], pa, rew, 0, true);
                    break;
                }
                if step == 3 {
                    let _ = ag_p.step_control(&[], &[], pa, rew, 0, true);
                }
            }
        }
        let mut p_ok_n = 0usize;
        for _ in 0..20 {
            let mut pr = ag_p.clone();
            pr.reset_runtime();
            let a0 = pr.select_action_frozen(&[], &[], None);
            let a1 = pr.select_action_frozen(&[], &[], a0);
            p_ok_n += usize::from(a0 == Some(0) && a1 == Some(1));
        }
        let p_ok = was_vetoed
            && !ag_p.plan_gate_vetoed(0, 1)
            && ag_p.stats().plan_reactivations >= 1
            && p_ok_n == 20;
        pass_p += usize::from(p_ok);

        // R5b: SymmetryHyp revocation when swapped action law becomes identical.
        let mut ag_s = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_bisim: false,
            ..RelationConfig::binary(0, 1, 2, seed ^ 0x5b)
        })
        .fork_with_mode_graph(two_state_ctx(TransKey::Disc(0)));
        for _ in 0..400 {
            let q = (next_u32(&mut rng) & 1) as u8;
            let a = (next_u32(&mut rng) & 1) as u16;
            let r = f64::from(a == u16::from(q));
            let _ = ag_s.observe(&[], &[q], None, Some(a), Some(&[r]), true);
        }
        let pre_sym = ag_s.validated_symmetries().len();
        for _ in 0..200 {
            let q = (next_u32(&mut rng) & 1) as u8;
            let a = (next_u32(&mut rng) & 1) as u16;
            let r = f64::from(a == 0);
            let _ = ag_s.observe(&[], &[q], None, Some(a), Some(&[r]), true);
        }
        let post_sym = ag_s.validated_symmetries().len();
        let s_ok = pre_sym >= 1 && post_sym == 0;
        pass_s += usize::from(s_ok);

        // R5c: init_q re-calibration after locking when true initial state flips 0 -> 1.
        let mut ag_i = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_bisim: false,
            ..RelationConfig::binary(0, 1, 2, seed ^ 0x5c)
        })
        .fork_with_mode_graph(two_state_toggle(TransKey::Disc(0)));
        for _ in 0..60 {
            ag_i.reset_episode();
            let mut h = 0u8;
            for _ in 0..6 {
                let t = (next_u32(&mut rng) & 1) as u8;
                h ^= t;
                let a = (next_u32(&mut rng) & 1) as u16;
                let r = f64::from(a == u16::from(h));
                let _ = ag_i.observe(&[], &[t], None, Some(a), Some(&[r]), true);
            }
        }
        let pre_init = ag_i.init_mode();
        // Flip true episode starting hidden state from 0 to 1!
        for _ in 0..60 {
            ag_i.reset_episode();
            let mut h = 1u8;
            for _ in 0..6 {
                let t = (next_u32(&mut rng) & 1) as u8;
                h ^= t;
                let a = (next_u32(&mut rng) & 1) as u16;
                let r = f64::from(a == u16::from(h));
                let _ = ag_i.observe(&[], &[t], None, Some(a), Some(&[r]), true);
            }
        }
        let mut i_ok_n = 0usize;
        for _ in 0..100 {
            let mut pr = ag_i.clone();
            pr.reset_runtime();
            let mut h = 1u8;
            let mut ep_ok = true;
            for _ in 0..4 {
                let t = (next_u32(&mut rng) & 1) as u8;
                h ^= t;
                let fa = pr.select_action_frozen(&[], &[t], None);
                if fa != Some(u16::from(h)) {
                    ep_ok = false;
                }
            }
            i_ok_n += usize::from(ep_ok);
        }
        let post_init = ag_i.init_mode();
        let i_ok = post_init != pre_init && i_ok_n >= 95;
        pass_i += usize::from(i_ok);
        println!(
            "[R5 dev {seed}] plan={p_ok}(vetoed={was_vetoed},react={},ok={p_ok_n}/20) sym={s_ok}({pre_sym}->{post_sym}) init={i_ok}({pre_init}->{post_init},acc={i_ok_n}/100)",
            ag_p.stats().plan_reactivations
        );
    }
    assert!(
        pass_p >= 7 && pass_s >= 7 && pass_i >= 7,
        "R5 dev failed: p={pass_p} s={pass_s} i={pass_i}"
    );
}

#[test]
fn stage8_2_r6_value_probe_decomposition_dev() {
    let (mut pass_id, mut pass_true, mut pass_decoy) = (0usize, 0usize, 0usize);
    for seed in 9250..=9257u64 {
        let mut rng = seed ^ 0x8206;
        // Build a mature 2-state agent first.
        let mut mature = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            enable_bisim: false,
            ..RelationConfig::binary(1, 1, 2, seed)
        })
        .fork_with_mode_graph(two_state_toggle(TransKey::Disc(0)));
        let mut q = 0u8;
        for _ in 0..600 {
            let tog = (next_u32(&mut rng) & 1) as u8;
            q ^= tog;
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let a = (next_u32(&mut rng) & 1) as u16;
            let r = f64::from(a == u16::from((x > 0.0) ^ (q == 1)));
            let _ = mature.observe(&[x], &[tog], None, Some(a), Some(&[r]), true);
        }
        let same_g = mature.mode_graph().clone();
        let mut p_struct = LearningValueProbe::structural(&mature, same_g.clone());
        let mut p_net = LearningValueProbe::net_adoption(&mature, same_g);
        let mut q2 = q;
        for _ in 0..512 {
            let tog = (next_u32(&mut rng) & 1) as u8;
            q2 ^= tog;
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let a = (next_u32(&mut rng) & 1) as u16;
            let r = f64::from(a == u16::from((x > 0.0) ^ (q2 == 1)));
            p_struct.observe_reward(&[x], &[tog], None, Some(a), r);
            p_net.observe_reward(&[x], &[tog], None, Some(a), r);
        }
        let ss = p_struct.summary();
        let sn = p_net.summary();
        let id_ok = ss
            .horizon_gain
            .iter()
            .all(|g| g.is_some_and(|v| v.abs() <= 1e-12))
            && !ss.significant
            && ss.with_evals == ss.without_evals
            && sn.horizon_gain[0].is_some_and(|v| v < -0.05);
        pass_id += usize::from(id_ok);

        // Structural probe on M4c-cold (H_true vs H_decoy).
        let base = RelationAgent::new(RelationConfig {
            enable_modes: false,
            ..RelationConfig::binary(3, 3, 2, seed ^ 0x60)
        });
        let mut pt = LearningValueProbe::structural(&base, two_state_toggle(TransKey::Disc(1)));
        let mut pd = LearningValueProbe::structural(&base, two_state_toggle(TransKey::Disc(2)));
        for _ in 0..512 {
            pt.reset_episode();
            pd.reset_episode();
            let c = unif_f64(&mut rng, -5.0, 5.0);
            let mut mq = 0u8;
            let cv = [
                c,
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let dc = [1u8, 0, (next_u32(&mut rng) & 1) as u8];
            pt.observe_unlabeled(&cv, &dc, None);
            pd.observe_unlabeled(&cv, &dc, None);
            let delay = 2 + (next_u32(&mut rng) as usize % 3);
            for _ in 0..delay {
                let tog = (next_u32(&mut rng) & 1) as u8;
                mq ^= tog;
                let nv = [
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                ];
                let nd = [0u8, tog, (next_u32(&mut rng) & 1) as u8];
                pt.observe_unlabeled(&nv, &nd, None);
                pd.observe_unlabeled(&nv, &nd, None);
            }
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let xv = [
                x,
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let xd = [0u8, 0, (next_u32(&mut rng) & 1) as u8];
            let a = (next_u32(&mut rng) & 1) as u16;
            let r = f64::from(a == u16::from((x > c) ^ (mq == 1)));
            pt.observe_reward(&xv, &xd, None, Some(a), r);
            pd.observe_reward(&xv, &xd, None, Some(a), r);
        }
        let st = pt.summary();
        let sd = pd.summary();
        let t_ok = st.significant
            && st.horizon_gain[3].is_some_and(|v| v >= 0.05)
            && st.with_evals > 0
            && st.without_evals > 0;
        let d_ok = !sd.significant;
        pass_true += usize::from(t_ok);
        pass_decoy += usize::from(d_ok);
        println!(
            "[R6 dev {seed}] id={id_ok}(s0={:.4},n0={:.4}) true={t_ok}(g512={:?},st={},lat={},init={},ev={}/{}) decoy={d_ok}(g512={:?})",
            ss.horizon_gain[0].unwrap_or(9.0),
            sn.horizon_gain[0].unwrap_or(9.0),
            st.horizon_gain[3],
            pt.with_branch().n_modes(),
            pt.with_branch().latched_slots(),
            pt.with_branch().init_mode(),
            st.with_evals,
            st.without_evals,
            sd.horizon_gain[3]
        );
    }
    assert!(
        pass_id == 8 && pass_true >= 6 && pass_decoy >= 7,
        "R6 dev failed: id={pass_id} true={pass_true} decoy={pass_decoy}"
    );
}
