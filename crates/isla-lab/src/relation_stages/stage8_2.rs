//! Stage 8.2 confirmatory benchmark suite on 24 strictly unseen seeds (`29000..=29023`).
//!
//! Pre-registered in `docs/SPEC-STAGE8.2.md` and frozen before execution in Commit 1 (`293c67b`).
//! Reports raw pass/fail counts verbatim with zero edits to `crates/isla-core/`.

use isla_core::expr::next_u32;
use isla_core::{
    LearningValueProbe, ModeGraph, ModeRule, Perm, RelationAgent, RelationConfig, TransKey,
    save_bytes,
};

const S82_SEEDS: std::ops::RangeInclusive<u64> = 29000..=29023;
const N_SEEDS: usize = 24;

fn pf(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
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

pub fn run_stage8_2() -> bool {
    println!(
        "\n=== ISLA v2 Stage 8.2 Confirmatory Suite (24 strictly unseen seeds 29000..=29023) ==="
    );
    let r1 = run_r1_pure_cls_and_opposite_import();
    let r2 = run_r2_per_action_continuous_isolation();
    let r3 = run_r3_finite_latch_competition();
    let r4 = run_r4_equiv_coalitions_and_voting();
    let r5 = run_r5_secondary_reversibility();
    let r6 = run_r6_value_probe_decomposition();
    let all = r1 && r2 && r3 && r4 && r5 && r6;
    println!(
        "\nSTAGE 8.2 SUMMARY: R1={} R2={} R3={} R4={} R5={} R6={} => {}",
        pf(r1),
        pf(r2),
        pf(r3),
        pf(r4),
        pf(r5),
        pf(r6),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    all
}

fn run_r1_pure_cls_and_opposite_import() -> bool {
    println!("\n-- R1: Unified Pure Classification Reversibility & Opposite-Polarity Import --");
    let (mut pass_a, mut pass_b) = (0usize, 0usize);
    let (mut sum_flip, mut sum_p2, mut sum_p3, mut sum_imp, mut sum_cold) =
        (0.0, 0.0, 0.0, 0.0, 0.0);

    for seed in S82_SEEDS {
        let mut rng = seed ^ 0x8201;

        // R1a: Pure-cls Phase 1 (x0 > 0) -> Flip (x0 <= 0) + Shift & Return (x1 > 0 -> x0 > 0).
        let mut ag = RelationAgent::new(RelationConfig::binary(2, 0, 0, seed));
        for _ in 0..1200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let _ = ag.observe(&x, &[], None, None, Some(&[f64::from(x[0] > 0.0)]), true);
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
            let _ = ag_flip.observe(&x, &[], None, None, Some(&[f64::from(x[0] <= 0.0)]), true);
        }
        let m_snap = ag_flip.model_bytes().unwrap();
        let qp = ag_flip.query(&[-3.0, 0.0], &[], None, None);
        let fp = ag_flip.clone().step_frozen(&[-3.0, 0.0], &[], None, None);
        let ro_ok = qp == fp && m_snap == ag_flip.model_bytes().unwrap();
        let mut ok_flip = 0usize;
        for _ in 0..200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let p = ag_flip.query(&x, &[], None, None).values[0];
            ok_flip += usize::from((p >= 0.5) == (x[0] <= 0.0));
        }
        let acc_flip = ok_flip as f64 / 200.0;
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
            let _ = ag_sr.observe(&x, &[], None, None, Some(&[f64::from(x[1] > 0.0)]), true);
        }
        let mut ok_p2 = 0usize;
        for _ in 0..200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let p = ag_sr.query(&x, &[], None, None).values[0];
            ok_p2 += usize::from((p >= 0.5) == (x[1] > 0.0));
        }
        let acc_p2 = ok_p2 as f64 / 200.0;

        for _ in 0..600 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let _ = ag_sr.observe(&x, &[], None, None, Some(&[f64::from(x[0] > 0.0)]), true);
        }
        let mut ok_p3 = 0usize;
        for _ in 0..200 {
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let p = ag_sr.query(&x, &[], None, None).values[0];
            ok_p3 += usize::from((p >= 0.5) == (x[0] > 0.0));
        }
        let acc_p3 = ok_p3 as f64 / 200.0;
        let c0_sr_bytes = c0_id.and_then(|id| {
            ag_sr
                .export_concepts()
                .into_iter()
                .find(|p| p.id == id)
                .map(|p| save_bytes(&p).unwrap())
        });
        let a_ok = c0_id.is_some()
            && ro_ok
            && acc_flip >= 0.92
            && c0_bytes == c0_flip_bytes
            && acc_p2 >= 0.92
            && acc_p3 >= 0.92
            && ag_sr.active_concept_of_mode(0) == c0_id
            && c0_bytes == c0_sr_bytes;
        pass_a += usize::from(a_ok);
        sum_flip += acc_flip;
        sum_p2 += acc_p2;
        sum_p3 += acc_p3;

        // R1b (P0-B): Learn |x| < 2.5 -> export -> import into fresh agent facing |x| >= 2.5.
        let mut src = RelationAgent::new(RelationConfig::binary(1, 0, 0, seed ^ 0x11));
        for _ in 0..1000 {
            let x = [unif_f64(&mut rng, -5.0, 5.0)];
            let _ = src.observe(
                &x,
                &[],
                None,
                None,
                Some(&[f64::from(x[0].abs() < 2.5)]),
                true,
            );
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
        let acc_imp = ok_imp as f64 / 200.0;
        let acc_cold = ok_cold as f64 / 200.0;
        let b_ok = acc_imp >= 0.90;
        pass_b += usize::from(b_ok);
        sum_imp += acc_imp;
        sum_cold += acc_cold;

        if !a_ok || !b_ok {
            println!(
                "  MISS seed {seed}: R1a={a_ok}(flip={acc_flip:.3},p2={acc_p2:.3},p3={acc_p3:.3},same_id={}) R1b={b_ok}(imp={acc_imp:.3},cold={acc_cold:.3})",
                ag_sr.active_concept_of_mode(0) == c0_id
            );
        }
    }

    let m_imp = sum_imp / N_SEEDS as f64;
    let m_cold = sum_cold / N_SEEDS as f64;
    let ok = pass_a >= 21 && pass_b >= 21 && m_imp >= m_cold - 0.02;
    println!(
        "R1 RESULT: R1a={pass_a}/{N_SEEDS} (need >=21, flip={:.3}, p2={:.3}, p3={:.3}) | R1b={pass_b}/{N_SEEDS} (need >=21, imp={m_imp:.3} vs cold={m_cold:.3}) => {}",
        sum_flip / N_SEEDS as f64,
        sum_p2 / N_SEEDS as f64,
        sum_p3 / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn run_r2_per_action_continuous_isolation() -> bool {
    println!("\n-- R2: Per-Action Continuous Affine Responsibility Isolation --");
    let mut passed = 0usize;
    let (mut sum_err_a1_pre, mut sum_err_a0, mut sum_err_a1_res) = (0.0, 0.0, 0.0);

    for seed in S82_SEEDS {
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

        // Flip ONLY action 0 to y = -x for 256 steps; action 1 receives ZERO visits.
        for _ in 0..256 {
            let x = unif_f64(&mut rng, -4.0, 4.0);
            let _ = ag.observe(&[x], &[], None, Some(0), Some(&[-x]), true);
        }
        let a1_cnt_after = ag.mode_action_affine_updates(0, Some(1));
        let m_snap = ag.model_bytes().unwrap();
        let a1_post = ag.query(&[1.0], &[], None, Some(1));
        let a1_froz = ag.clone().step_frozen(&[1.0], &[], None, Some(1));
        let a0_post = ag.query(&[1.0], &[], None, Some(0));
        let ro_ok = a1_post == a1_froz && m_snap == ag.model_bytes().unwrap();

        // Resume action 1 for 64 steps and verify continued precision.
        for _ in 0..64 {
            let x = unif_f64(&mut rng, -4.0, 4.0);
            let _ = ag.observe(&[x], &[], None, Some(1), Some(&[2.0 * x]), true);
        }
        let a1_resumed = ag.query(&[1.0], &[], None, Some(1));

        let err_a1 = (a1_post.values[0] - 2.0).abs();
        let err_a0 = (a0_post.values[0] - (-1.0)).abs();
        let err_a1_res = (a1_resumed.values[0] - 2.0).abs();
        sum_err_a1_pre += err_a1;
        sum_err_a0 += err_a0;
        sum_err_a1_res += err_a1_res;

        let ok = ro_ok
            && a1_pre.perm == Perm::Predict
            && a1_cnt_before == 256
            && a1_cnt_after == a1_cnt_before
            && a1_post.perm == Perm::Predict
            && err_a1 < 0.05
            && a0_post.perm == Perm::Predict
            && err_a0 < 0.15
            && a1_resumed.perm == Perm::Predict
            && err_a1_res < 0.05;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: cnt={a1_cnt_before}->{a1_cnt_after} a1={:.4}({:?}) a0={:.4}({:?}) res={:.4}",
                a1_post.values[0],
                a1_post.perm,
                a0_post.values[0],
                a0_post.perm,
                a1_resumed.values[0]
            );
        }
    }

    let ok = passed >= 23;
    println!(
        "R2 RESULT: {passed}/{N_SEEDS} (need >=23, mean_err_a1={:.2e}, mean_err_a0={:.2e}, resumed_a1={:.2e}) => {}",
        sum_err_a1_pre / N_SEEDS as f64,
        sum_err_a0 / N_SEEDS as f64,
        sum_err_a1_res / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn run_r3_finite_latch_competition() -> bool {
    println!(
        "\n-- R3: Finite Latch Competition, Dormant Archival & Reactivation (MAX_LATCHES = 4) --"
    );
    let mut passed = 0usize;
    let (mut sum_m4, mut sum_m5, mut sum_m6, mut sum_cold5) = (0.0, 0.0, 0.0, 0.0);

    for seed in S82_SEEDS {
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
        for (phase, &dim) in [0usize, 1, 2, 3, 4, 0].iter().enumerate() {
            train_phase(&mut ag, dim, 640, &mut rng);
            cap_ok &= ag.latched_slots() <= 4;
            if phase == 0 {
                dim0_id = ag.active_latch_ids().first().copied();
            }
            if phase == 4 {
                dorm_after_5 = ag.dormant_latches();
            }
            mses[phase] = eval_phase(&ag, dim, &mut rng);
        }

        // Paired cold-start agent on Phase 5 (dim 4).
        let mut cold = RelationAgent::new(RelationConfig {
            enable_modes: false,
            ..RelationConfig::continuous(5, 1, 0, 1, seed ^ 0x33)
        });
        let mut rng_c = seed ^ 0x8233;
        train_phase(&mut cold, 4, 640, &mut rng_c);
        let mse_cold5 = eval_phase(&cold, 4, &mut rng_c);

        sum_m4 += mses[3];
        sum_m5 += mses[4];
        sum_m6 += mses[5];
        sum_cold5 += mse_cold5;

        let reactivated_same_id = dim0_id.is_some_and(|id| ag.active_latch_ids().contains(&id));
        let ok = cap_ok
            && mses[3] < 0.01
            && mses[4] < 0.01
            && mses[5] < 0.01
            && dorm_after_5 >= 1
            && ag.telemetry().latch_reactivations >= 1
            && reactivated_same_id;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: mse=[{:.2e},{:.2e},{:.2e}] dorm5={dorm_after_5} react={} same_id={reactivated_same_id} active={:?}",
                mses[3],
                mses[4],
                mses[5],
                ag.telemetry().latch_reactivations,
                ag.active_latch_ids()
            );
        }
    }

    let ok = passed >= 21;
    println!(
        "R3 RESULT: {passed}/{N_SEEDS} (need >=21, mean_mse=[p4={:.2e}, p5={:.2e} vs cold5={:.2e}, p6={:.2e}]) => {}",
        sum_m4 / N_SEEDS as f64,
        sum_m5 / N_SEEDS as f64,
        sum_cold5 / N_SEEDS as f64,
        sum_m6 / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn run_r4_equiv_coalitions_and_voting() -> bool {
    println!(
        "\n-- R4: Full-Workspace Equivalence, Reversible Coalitions & Minority Exit Voting --"
    );
    let (mut pass_a, mut pass_b, mut pass_min, mut pass_col, mut off_col) = (0, 0, 0, 0, 0);
    let mut sum_b_acc = 0.0;

    for seed in S82_SEEDS {
        let mut rng = seed ^ 0x8204;

        // R4a (P0-A): Historical latch opposite slopes on fixed 2-state toggle graph.
        let mut ag_a = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_geo_predicates: false,
            ..RelationConfig::binary(1, 2, 2, seed)
        })
        .fork_with_mode_graph(two_state_toggle(TransKey::Disc(1)));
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
        let mut ag_b = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::binary(1, 1, 2, seed ^ 0x4b)
        })
        .fork_with_mode_graph(two_state_toggle(TransKey::Disc(0)));
        let (mut qb, mut pab, mut prb) = (0u8, None, 0.0);
        for _ in 0..1200 {
            let tog = (next_u32(&mut rng) & 1) as u8;
            qb ^= tog;
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let a = ag_b.step_control(&[x], &[tog], pab, prb, 20, true);
            let a_star = u16::from((x.abs() < 2.5) ^ (qb == 1));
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
        sum_b_acc += b_acc;
        let b_ok = ag_b.n_modes() == 2 && ag_b.stats().bisim_merged == 0 && b_acc >= 0.88;
        pass_b += usize::from(b_ok);

        // R4c-1: Minority origin (15%) unilateral exit from an active Reversible Coalition.
        let mut ag_m = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            enable_geo_predicates: false,
            ..RelationConfig::binary(0, 1, 2, seed ^ 0x4c)
        })
        .fork_with_mode_graph(two_state_ctx(TransKey::Disc(0)));
        for _ in 0..320 {
            let q = u8::from((next_u32(&mut rng) % 100) < 15);
            let a = (next_u32(&mut rng) & 1) as u16;
            let _ = ag_m.observe(&[], &[q], None, Some(a), Some(&[f64::from(a == 0)]), true);
            if ag_m.coalition_count() >= 1 {
                break;
            }
        }
        let joined_before = ag_m.coalition_count() >= 1 && ag_m.n_modes() == 2;
        for _ in 0..600 {
            let q = u8::from((next_u32(&mut rng) % 100) < 15);
            let a = (next_u32(&mut rng) & 1) as u16;
            let prefer = u16::from(q == 1);
            let r = f64::from(unif_f64(&mut rng, 0.0, 1.0) < if a == prefer { 0.85 } else { 0.15 });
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
        let col_on_ok = ag_on.n_modes() == 1 && ag_on.stats().bisim_merged >= 1;
        let col_off_bad = ag_off.n_modes() < 2;
        pass_col += usize::from(col_on_ok);
        off_col += usize::from(col_off_bad);

        if !a_ok || !b_ok || !m_ok || !col_on_ok || col_off_bad {
            println!(
                "  MISS seed {seed}: R4a={a_ok}(st={},lat={}) R4b={b_ok}(acc={b_acc:.3},st={}) min={m_ok}(j={joined_before},st={},ex={},qa={qa0:?}/{qa1:?}) col=({}/{})",
                ag_a.n_modes(),
                ag_a.latched_slots(),
                ag_b.n_modes(),
                ag_m.n_modes(),
                ag_m.stats().coalition_exits,
                ag_on.n_modes(),
                ag_off.n_modes()
            );
        }
    }

    let ok = pass_a >= 22 && pass_b >= 20 && pass_min >= 20 && pass_col >= 19 && off_col <= 2;
    println!(
        "R4 RESULT: R4a={pass_a}/{N_SEEDS} (need >=22) | R4b={pass_b}/{N_SEEDS} (need >=20, acc={:.3}) | R4c_min={pass_min}/{N_SEEDS} (need >=20) | R4c_col_on={pass_col}/{N_SEEDS} (need >=19) | R4c_col_off={off_col}/{N_SEEDS} (need <=2) => {}",
        sum_b_acc / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn run_r5_secondary_reversibility() -> bool {
    println!("\n-- R5: Reversible Re-Entry & Revocation (PlanGate, SymmetryHyp, init_q) --");
    let (mut pass_p, mut pass_s, mut pass_i) = (0usize, 0usize, 0usize);

    for seed in S82_SEEDS {
        let mut rng = seed ^ 0x8205;

        // R5a: PlanGate fast veto -> passive re-entry -> active probe -> reactivated.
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
        for _ in 0..10 {
            ag_p.reset_episode();
            let a0 = ag_p.step_control(&[], &[], None, 0.0, 0, true);
            let a1 = ag_p.step_control(&[], &[], Some(a0), 0.0, 0, true);
            let _ = ag_p.step_control(&[], &[], Some(a1), 0.0, 0, true);
        }
        let was_vetoed = ag_p.plan_gate_vetoed(0, 1);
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
            && p_ok_n >= 18;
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
                if pr.select_action_frozen(&[], &[t], None) != Some(u16::from(h)) {
                    ep_ok = false;
                }
            }
            i_ok_n += usize::from(ep_ok);
        }
        let post_init = ag_i.init_mode();
        let i_ok = post_init != pre_init && i_ok_n >= 95;
        pass_i += usize::from(i_ok);

        if !p_ok || !s_ok || !i_ok {
            println!(
                "  MISS seed {seed}: R5a={p_ok}(v={was_vetoed},still={},react={},ok={p_ok_n}/20) R5b={s_ok}({pre_sym}->{post_sym}) R5c={i_ok}({pre_init}->{post_init},acc={i_ok_n}/100)",
                ag_p.plan_gate_vetoed(0, 1),
                ag_p.stats().plan_reactivations
            );
        }
    }

    let ok = pass_p >= 20 && pass_s >= 21 && pass_i >= 20;
    println!(
        "R5 RESULT: R5a={pass_p}/{N_SEEDS} (need >=20) | R5b={pass_s}/{N_SEEDS} (need >=21) | R5c={pass_i}/{N_SEEDS} (need >=20) => {}",
        pf(ok)
    );
    ok
}

fn run_r6_value_probe_decomposition() -> bool {
    println!("\n-- R6: Unbiased LearningValueProbe Decomposition & Compute Accounting --");
    let (mut pass_id, mut pass_true, mut pass_decoy, mut pass_evals) = (0, 0, 0, 0);
    let (mut sum_net0, mut sum_true512, mut sum_decoy512) = (0.0, 0.0, 0.0);
    let (mut sum_ev_w, mut sum_ev_wo) = (0u64, 0u64);

    for seed in S82_SEEDS {
        let mut rng = seed ^ 0x8206;

        // R6a: Identity zero-bias on a mature 600-step 2-state agent vs net switching cost.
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
        sum_net0 += sn.horizon_gain[0].unwrap_or(0.0);

        // R6b: Structural advantage & honest compute ledger on M4c-cold (H_true vs H_decoy).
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
        let t_ok = st.significant && st.horizon_gain[3].is_some_and(|v| v >= 0.05);
        let d_ok = !sd.significant;
        let ev_ok = st.with_evals > 0 && st.without_evals > 0;
        pass_true += usize::from(t_ok);
        pass_decoy += usize::from(d_ok);
        pass_evals += usize::from(ev_ok);
        sum_true512 += st.horizon_gain[3].unwrap_or(0.0);
        sum_decoy512 += sd.horizon_gain[3].unwrap_or(0.0);
        sum_ev_w += st.with_evals;
        sum_ev_wo += st.without_evals;

        if !id_ok || !t_ok || !d_ok || !ev_ok {
            println!(
                "  MISS seed {seed}: R6a={id_ok}(s0={:?},n0={:?}) true={t_ok}(g512={:?}) decoy={d_ok}(g512={:?}) evals={}/{}",
                ss.horizon_gain[0],
                sn.horizon_gain[0],
                st.horizon_gain[3],
                sd.horizon_gain[3],
                st.with_evals,
                st.without_evals
            );
        }
    }

    let ok = pass_id == N_SEEDS && pass_true >= 19 && pass_decoy >= 22 && pass_evals == N_SEEDS;
    println!(
        "R6 RESULT: R6a_id={pass_id}/{N_SEEDS} (need 24, net0={:.4}) | R6b_true={pass_true}/{N_SEEDS} (need >=19, g512={:.4}) | R6b_decoy={pass_decoy}/{N_SEEDS} (need >=22, g512={:.4}) | evals={pass_evals}/{N_SEEDS} (mean={:.0}/{:.0}) => {}",
        sum_net0 / N_SEEDS as f64,
        sum_true512 / N_SEEDS as f64,
        sum_decoy512 / N_SEEDS as f64,
        sum_ev_w as f64 / N_SEEDS as f64,
        sum_ev_wo as f64 / N_SEEDS as f64,
        pf(ok)
    );
    ok
}
