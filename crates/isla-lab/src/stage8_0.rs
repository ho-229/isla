//! Stage 8.0 confirmatory suite (`S80-A`, `S80-B`, `S80-C`, `S80-D`, `S80-E` + `S80-C2-cold`
//! diagnostic on 24 strictly unseen seeds `28000..=28023`): negative transfer recovery & return
//! reuse (`x0 -> x1 -> x0` + action swap), short-curriculum `600 ep M4b -> 1400 ep M4c` without
//! manual locking, multi-relation coexistence, version-immutable concept evolution (`v1 -> v2`),
//! and cross-task library speedup / anti-negative-transfer under 10 orthogonal distractors.

use isla_core::expr::next_u32;
use isla_core::{GeoPredKind, GeoPredicate, HypId, Perm, RelationAgent, RelationConfig};

const S80_SEEDS: std::ops::RangeInclusive<u64> = 28000..=28023;
const N_SEEDS: usize = 24;

pub fn run_stage8_0() -> bool {
    println!(
        "\n=== ISLA v2 Stage 8.0 Confirmatory Suite (24 strictly unseen seeds 28000..=28023) ==="
    );
    let a = run_s80_a_negative_transfer_and_return();
    let b = run_s80_b_short_curriculum_m4b_to_m4c();
    let c = run_s80_c_multi_relation_coexistence();
    let d = run_s80_d_version_immutable_evolution();
    let e = run_s80_e_library_reuse_and_distractors();
    let all = a && b && c && d && e;
    println!(
        "\nSTAGE 8.0 SUMMARY: S80-A={} S80-B={} S80-C={} (C2-cold=DIAG) S80-D={} S80-E={} => {}",
        pf(a),
        pf(b),
        pf(c),
        pf(d),
        pf(e),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    all
}

fn pf(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

fn sample4(rng: &mut u64) -> [f64; 4] {
    [
        unif_f64(rng, -5.0, 5.0),
        unif_f64(rng, -5.0, 5.0),
        unif_f64(rng, -5.0, 5.0),
        unif_f64(rng, -5.0, 5.0),
    ]
}

fn sample6(rng: &mut u64) -> [f64; 6] {
    [
        unif_f64(rng, -5.0, 5.0),
        unif_f64(rng, -5.0, 5.0),
        unif_f64(rng, -5.0, 5.0),
        unif_f64(rng, -5.0, 5.0),
        unif_f64(rng, -5.0, 5.0),
        unif_f64(rng, -5.0, 5.0),
    ]
}

fn eval_frozen_4d<F>(ag: &mut RelationAgent, n_steps: usize, rng: &mut u64, mut f: F) -> f64
where
    F: FnMut(&[f64; 4]) -> u16,
{
    let snap = ag.model_bytes().unwrap();
    let mut ok = 0usize;
    for _ in 0..n_steps {
        let x = sample4(rng);
        let qa = ag.query_action(&x, &[], None);
        let fa = ag.select_action_frozen(&x, &[], None);
        assert_eq!(qa, fa, "S80 query_action != select_action_frozen");
        ok += usize::from(fa == Some(f(&x)));
    }
    assert_eq!(snap, ag.model_bytes().unwrap(), "S80 frozen mutated model");
    ok as f64 / n_steps as f64
}

fn make_orthogonal_distractors(seed: u64, count: usize) -> Vec<GeoPredicate> {
    let mut rng = seed ^ 0x80d1_571a;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let dim_a = 2 + (i % 2);
        let dim_b = 2 + ((i + 1) % 2);
        let w0 = if (next_u32(&mut rng) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        let w1 = unif_f64(&mut rng, -1.5, 1.5);
        let bias = unif_f64(&mut rng, -1.5, 1.5);
        let (dims, lin) = if i % 2 == 0 {
            (vec![dim_a], vec![w0])
        } else {
            (vec![dim_a, dim_b], vec![w0, w1])
        };
        let id = HypId(5000 + i as u32);
        out.push(GeoPredicate {
            id,
            family_id: id,
            version: 1,
            parent: None,
            kind: GeoPredKind::Halfspace,
            perm: Perm::Think,
            source_action: Some(1),
            active_dims: dims.clone(),
            sign: 1.0,
            lin,
            quad: Vec::new(),
            bias,
            g2_lin: vec![0.0; dims.len()],
            g2_quad: Vec::new(),
            g2_bias: 0.0,
            update_count: 100,
            post_promote_updates: 100,
            brier_ema: 0.02,
            locked: true,
        });
    }
    out
}

fn run_s80_a_negative_transfer_and_return() -> bool {
    println!(
        "\n-- S80-A: Negative Transfer Recovery, Action Swap Reuse & Fast Return (x0->x1->x0) --"
    );
    let mut pass = 0usize;
    let (mut sp1, mut ssw, mut sp2, mut sp3) = (0.0, 0.0, 0.0, 0.0);
    let (mut s_reuse, mut s_cold, mut g_reuse, mut g_cold) = (0usize, 0usize, 0u64, 0u64);
    let mut swap_reused_n = 0usize;
    let mut react_n = 0usize;

    for seed in S80_SEEDS {
        let mut rng = seed ^ 0x80a0;
        let mut ag = RelationAgent::new(RelationConfig::binary(4, 0, 2, seed));
        // Phase 1 (800 steps): a* = 1[x0 > 0]
        let (mut pa, mut pr) = (None, 0.0);
        for _ in 0..800 {
            let x = sample4(&mut rng);
            let a = ag.step_control(&x, &[], pa, pr, 15, true);
            pr = f64::from(a == u16::from(x[0] > 0.0));
            pa = Some(a);
        }
        let p1_acc = eval_frozen_4d(&mut ag, 200, &mut rng, |x| u16::from(x[0] > 0.0));

        // Branch 1: Action Swap a* = 1[x0 <= 0] (400 steps)
        let mut ag_swap = ag.clone();
        let c_before = ag_swap.concept_infos().len();
        let (mut pas, mut prs) = (None, 0.0);
        for _ in 0..400 {
            let x = sample4(&mut rng);
            let a = ag_swap.step_control(&x, &[], pas, prs, 15, true);
            prs = f64::from(a == u16::from(x[0] <= 0.0));
            pas = Some(a);
        }
        let swap_acc = eval_frozen_4d(&mut ag_swap, 200, &mut rng, |x| u16::from(x[0] <= 0.0));
        let swap_reused = ag_swap.concept_infos().len() == c_before;

        // Branch 2: Phase 2 channel shift a* = 1[x1 > 0] (1600 steps)
        let (mut pa2, mut pr2) = (None, 0.0);
        for _ in 0..1600 {
            let x = sample4(&mut rng);
            let a = ag.step_control(&x, &[], pa2, pr2, 15, true);
            pr2 = f64::from(a == u16::from(x[1] > 0.0));
            pa2 = Some(a);
        }
        let p2_acc = eval_frozen_4d(&mut ag, 200, &mut rng, |x| u16::from(x[1] > 0.0));

        // Phase 3: Return to a* = 1[x0 > 0] (400 steps) vs paired cold start
        let geo_before = ag.telemetry().shadow_evals_geo;
        let react_before = ag.telemetry().library_reactivations;
        let mut cold = RelationAgent::new(RelationConfig::binary(4, 0, 2, seed ^ 0xc01d));
        let (mut pa3, mut pr3, mut pac, mut prc) = (None, 0.0, None, 0.0);
        let (mut sr, mut sc) = (400usize, 400usize);
        let (mut wr, mut wc) = (Vec::new(), Vec::new());
        for t in 0..400usize {
            let x = sample4(&mut rng);
            let a_star = u16::from(x[0] > 0.0);
            let ar = ag.step_control(&x, &[], pa3, pr3, 15, true);
            let ac = cold.step_control(&x, &[], pac, prc, 15, true);
            pr3 = f64::from(ar == a_star);
            prc = f64::from(ac == a_star);
            pa3 = Some(ar);
            pac = Some(ac);
            wr.push(usize::from(ar == a_star));
            wc.push(usize::from(ac == a_star));
            if wr.len() > 40 {
                wr.remove(0);
                wc.remove(0);
            }
            if t >= 39 {
                if sr == 400 && wr.iter().sum::<usize>() >= 34 {
                    sr = t + 1;
                }
                if sc == 400 && wc.iter().sum::<usize>() >= 34 {
                    sc = t + 1;
                }
            }
        }
        let p3_acc = eval_frozen_4d(&mut ag, 200, &mut rng, |x| u16::from(x[0] > 0.0));
        let p3_geo = ag.telemetry().shadow_evals_geo - geo_before;
        let cold_geo = cold.telemetry().shadow_evals_geo;
        let p3_react = ag.telemetry().library_reactivations - react_before;

        sp1 += p1_acc;
        ssw += swap_acc;
        sp2 += p2_acc;
        sp3 += p3_acc;
        s_reuse += sr;
        s_cold += sc;
        g_reuse += p3_geo;
        g_cold += cold_geo;
        swap_reused_n += usize::from(swap_reused);
        react_n += usize::from(p3_react >= 1);

        let ok = p1_acc >= 0.92
            && swap_acc >= 0.92
            && swap_reused
            && p2_acc >= 0.92
            && p3_acc >= 0.92
            && p3_react >= 1
            && p3_geo < cold_geo
            && sr < sc;
        if ok {
            pass += 1;
        } else {
            println!(
                "  MISS seed {seed}: p1={p1_acc:.3} swap={swap_acc:.3}(reused={swap_reused}) p2={p2_acc:.3} p3={p3_acc:.3} react={p3_react} geo={p3_geo}vs{cold_geo} steps={sr}vs{sc}"
            );
        }
    }

    let ok = pass >= 20;
    let nf = N_SEEDS as f64;
    println!(
        "S80-A RESULT: {pass}/{N_SEEDS} (need >=20) | means=(p1={:.3}, swap={:.3} [reused={swap_reused_n}/{N_SEEDS}], p2={:.3}, p3={:.3}) | return=(react={react_n}/{N_SEEDS}, steps={:.1}vs{:.1}, geo={:.1}vs{:.1}) => {}",
        sp1 / nf,
        ssw / nf,
        sp2 / nf,
        sp3 / nf,
        s_reuse as f64 / nf,
        s_cold as f64 / nf,
        g_reuse as f64 / nf,
        g_cold as f64 / nf,
        pf(ok)
    );
    ok
}

fn run_s80_b_short_curriculum_m4b_to_m4c() -> bool {
    println!(
        "\n-- S80-B: Short-Curriculum 600 ep M4b -> 1400 ep M4c (No Manual Lock + Ablation) --"
    );
    let (mut pass_main, mut pass_nf) = (0usize, 0usize);
    let (mut sq0, mut sq1, mut soo, mut ssf, mut smf) = (0.0, 0.0, 0.0, 0.0, 0.0);

    for seed in S80_SEEDS {
        let c_slot = (seed as usize) % 3;
        let cue_bit = ((seed / 3) as usize) % 3;
        let cue_pol = ((seed / 9) & 1) as u8;
        let tog_bit = (cue_bit + 1) % 3;
        let tog_pol = ((seed / 18) & 1) as u8;
        let mk_disc = |cue_on: bool, tog_on: bool, r: &mut u64| -> [u8; 3] {
            let mut d = [
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
            ];
            d[cue_bit] = if cue_on { cue_pol } else { 1 - cue_pol };
            d[tog_bit] = if tog_on { tog_pol } else { 1 - tog_pol };
            d
        };
        let mk_cont = |val: f64, r: &mut u64| -> [f64; 3] {
            let mut v = [
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
            ];
            v[c_slot] = val;
            v
        };

        for &(freeze, is_main) in &[(true, true), (false, false)] {
            let mut rng = seed ^ 0x80b0;
            let mut ag = RelationAgent::new(RelationConfig {
                allow_concept_freeze: freeze,
                ..RelationConfig::binary(3, 3, 2, seed)
            });

            // Phase 1: 600 episodes M4b
            for _ in 0..600 {
                ag.reset_episode();
                let c = unif_f64(&mut rng, -5.0, 5.0);
                let delay = 10 + (next_u32(&mut rng) as usize % 11);
                let _ = ag.observe(
                    &mk_cont(c, &mut rng),
                    &mk_disc(true, false, &mut rng),
                    None,
                    None,
                    None,
                    true,
                );
                for _ in 0..delay {
                    let _ = ag.observe(
                        &mk_cont(unif_f64(&mut rng, -5.0, 5.0), &mut rng),
                        &mk_disc(false, false, &mut rng),
                        None,
                        None,
                        None,
                        true,
                    );
                }
                let x = unif_f64(&mut rng, -5.0, 5.0);
                let a_star = u16::from(x > c);
                let a = ag.step_control(
                    &mk_cont(x, &mut rng),
                    &mk_disc(false, false, &mut rng),
                    None,
                    0.0,
                    15,
                    true,
                );
                let r = f64::from(a == a_star);
                let _ = ag.step_control(
                    &mk_cont(0.0, &mut rng),
                    &mk_disc(false, false, &mut rng),
                    Some(a),
                    r,
                    0,
                    true,
                );
            }

            // Phase 2: 1400 episodes M4c
            for _ in 0..1400 {
                ag.reset_episode();
                let mut q = 0u8;
                let c = unif_f64(&mut rng, -5.0, 5.0);
                let delay = 4 + (next_u32(&mut rng) as usize % 5);
                let _ = ag.observe(
                    &mk_cont(c, &mut rng),
                    &mk_disc(true, false, &mut rng),
                    None,
                    None,
                    None,
                    true,
                );
                for _ in 0..delay {
                    let tog = (next_u32(&mut rng) & 1) == 1;
                    if tog {
                        q ^= 1;
                    }
                    let _ = ag.observe(
                        &mk_cont(unif_f64(&mut rng, -5.0, 5.0), &mut rng),
                        &mk_disc(false, tog, &mut rng),
                        None,
                        None,
                        None,
                        true,
                    );
                }
                let x = unif_f64(&mut rng, -5.0, 5.0);
                let a_star = u16::from((x > c) ^ (q == 1));
                let a = ag.step_control(
                    &mk_cont(x, &mut rng),
                    &mk_disc(false, false, &mut rng),
                    None,
                    0.0,
                    15,
                    true,
                );
                let r = f64::from(a == a_star);
                let _ = ag.step_control(
                    &mk_cont(0.0, &mut rng),
                    &mk_disc(false, false, &mut rng),
                    Some(a),
                    r,
                    0,
                    true,
                );
            }

            let snap = ag.model_bytes().unwrap();
            let (mut ok0, mut ok1, mut oo_ok, mut sw_f, mut mf_ok) = (0, 0, 0, 0, 0);
            for ep in 0..200usize {
                let tq = (ep & 1) as u8;
                let (c, x) = (unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0));
                let eval_one = |base: &RelationAgent,
                                cv: f64,
                                xv: f64,
                                mb: u8,
                                r: &mut u64|
                 -> Option<u16> {
                    let mut p = base.clone();
                    p.reset_runtime();
                    let _ = p.step_frozen(&mk_cont(cv, r), &mk_disc(true, false, r), None, None);
                    let _ =
                        p.step_frozen(&mk_cont(0.0, r), &mk_disc(false, mb == 1, r), None, None);
                    let dx = mk_cont(xv, r);
                    let dd = mk_disc(false, false, r);
                    let qa = p.query_action(&dx, &dd, None);
                    let fa = p.select_action_frozen(&dx, &dd, None);
                    assert_eq!(qa, fa, "S80-B query_action != select_action_frozen");
                    fa
                };
                let a = eval_one(&ag, c, x, tq, &mut rng);
                let a_sw = eval_one(&ag, x, c, tq, &mut rng);
                let a_mf = eval_one(&ag, c, x, 1 - tq, &mut rng);
                let a_star = u16::from((x > c) ^ (tq == 1));
                if tq == 0 {
                    ok0 += usize::from(a == Some(a_star));
                } else {
                    ok1 += usize::from(a == Some(a_star));
                }
                sw_f += usize::from(a.is_some() && a_sw.is_some() && a != a_sw);
                mf_ok += usize::from(a.is_some() && a_mf.is_some() && a != a_mf);

                let (co, xo) = (
                    unif_f64(&mut rng, -25.0, 25.0),
                    unif_f64(&mut rng, -25.0, 25.0),
                );
                let ao = eval_one(&ag, co, xo, tq, &mut rng);
                oo_ok += usize::from(ao == Some(u16::from((xo > co) ^ (tq == 1))));
            }
            assert_eq!(
                snap,
                ag.model_bytes().unwrap(),
                "S80-B frozen mutated model"
            );
            let (a0, a1, aoo, sf, mf) = (
                ok0 as f64 / 100.0,
                ok1 as f64 / 100.0,
                oo_ok as f64 / 200.0,
                sw_f as f64 / 200.0,
                mf_ok as f64 / 200.0,
            );
            let ok = a0 >= 0.90 && a1 >= 0.90 && aoo >= 0.90 && sf >= 0.85 && mf >= 0.95;
            if is_main {
                sq0 += a0;
                sq1 += a1;
                soo += aoo;
                ssf += sf;
                smf += mf;
                if ok {
                    pass_main += 1;
                } else {
                    println!(
                        "  MISS seed {seed}: q0={a0:.3} q1={a1:.3} oo={aoo:.3} sf={sf:.3} mf={mf:.3} modes={} concepts={}",
                        ag.n_modes(),
                        ag.concept_infos().len()
                    );
                }
            } else {
                pass_nf += usize::from(ok);
            }
        }
    }

    let ok = pass_main >= 19 && pass_nf <= 6;
    let nf = N_SEEDS as f64;
    println!(
        "S80-B RESULT: main={pass_main}/{N_SEEDS} (need >=19, q0={:.3}, q1={:.3}, oo={:.3}, sf={:.3}, mf={:.3}) | no_freeze={pass_nf}/{N_SEEDS} (need <=6) => {}",
        sq0 / nf,
        sq1 / nf,
        soo / nf,
        ssf / nf,
        smf / nf,
        pf(ok)
    );
    ok
}

fn run_s80_c_multi_relation_coexistence() -> bool {
    println!(
        "\n-- S80-C: Multi-Relation Coexistence & Interleaved Context Selection (+ C2-cold DIAG) --"
    );
    let (mut pass_c1, mut pass_c2) = (0usize, 0usize);
    let (mut s0, mut s1, mut scf) = (0.0, 0.0, 0.0);

    for seed in S80_SEEDS {
        let ctx_bit = (seed as usize) % 3;
        let ctx_pol = ((seed / 3) & 1) as u8;
        let mk_disc = |ctx: u8, r: &mut u64| -> Vec<u8> {
            let mut d = vec![
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
            ];
            d[ctx_bit] = ctx ^ ctx_pol;
            d
        };

        // S80-C1 (gating): 700 steps ctx=0 -> 1500 steps 50/50 interleaved
        {
            let mut rng = seed ^ 0x80c1;
            let mut ag = RelationAgent::new(RelationConfig::binary(4, 3, 2, seed));
            let (mut pa, mut pr) = (None, 0.0);
            for t in 0..2200usize {
                let ctx = if t < 700 {
                    0
                } else {
                    (next_u32(&mut rng) & 1) as u8
                };
                let x = sample4(&mut rng);
                let d = mk_disc(ctx, &mut rng);
                let a = ag.step_control(&x, &d, pa, pr, 15, true);
                let a_star = if ctx == 0 {
                    u16::from(x[0] > 0.0)
                } else {
                    u16::from(x[1] > 0.0)
                };
                pr = f64::from(a == a_star);
                pa = Some(a);
            }
            let snap = ag.model_bytes().unwrap();
            let (mut ok0, mut ok1, mut cf_ok, mut cf_n) = (0usize, 0usize, 0usize, 0usize);
            for ep in 0..200usize {
                let ctx = (ep & 1) as u8;
                let x = sample4(&mut rng);
                let d0 = mk_disc(0, &mut rng);
                let mut d1 = d0.clone();
                d1[ctx_bit] = 1 ^ ctx_pol;
                let a0 = ag.query_action(&x, &d0, None);
                let a1 = ag.query_action(&x, &d1, None);
                let fa =
                    ag.clone()
                        .select_action_frozen(&x, if ctx == 0 { &d0 } else { &d1 }, None);
                assert_eq!(if ctx == 0 { a0 } else { a1 }, fa, "S80-C query != frozen");
                if ctx == 0 {
                    ok0 += usize::from(a0 == Some(u16::from(x[0] > 0.0)));
                } else {
                    ok1 += usize::from(a1 == Some(u16::from(x[1] > 0.0)));
                }
                if (x[0] > 0.0) != (x[1] > 0.0) {
                    cf_n += 1;
                    cf_ok += usize::from(a0.is_some() && a1.is_some() && a0 != a1);
                }
            }
            assert_eq!(
                snap,
                ag.model_bytes().unwrap(),
                "S80-C frozen mutated model"
            );
            let (r0, r1, cf) = (
                ok0 as f64 / 100.0,
                ok1 as f64 / 100.0,
                cf_ok as f64 / cf_n.max(1) as f64,
            );
            s0 += r0;
            s1 += r1;
            scf += cf;
            let ok = r0 >= 0.92 && r1 >= 0.92 && cf >= 0.90 && ag.concept_infos().len() >= 2;
            if ok {
                pass_c1 += 1;
            } else {
                println!(
                    "  MISS(C1) seed {seed}: ctx0={r0:.3} ctx1={r1:.3} cf={cf:.3} modes={} concepts={}",
                    ag.n_modes(),
                    ag.concept_infos().len()
                );
            }
        }

        // S80-C2-cold (non-gating diagnostic): 2600 steps cold 50/50 interleaved from step 0
        {
            let mut rng = seed ^ 0x80c2;
            let mut ag = RelationAgent::new(RelationConfig::binary(4, 3, 2, seed ^ 0x55));
            let (mut pa, mut pr) = (None, 0.0);
            for _ in 0..2600usize {
                let ctx = (next_u32(&mut rng) & 1) as u8;
                let x = sample4(&mut rng);
                let d = mk_disc(ctx, &mut rng);
                let a = ag.step_control(&x, &d, pa, pr, 15, true);
                let a_star = if ctx == 0 {
                    u16::from(x[0] > 0.0)
                } else {
                    u16::from(x[1] > 0.0)
                };
                pr = f64::from(a == a_star);
                pa = Some(a);
            }
            let (mut ok0, mut ok1) = (0usize, 0usize);
            for ep in 0..200usize {
                let ctx = (ep & 1) as u8;
                let x = sample4(&mut rng);
                let d = mk_disc(ctx, &mut rng);
                let a = ag.query_action(&x, &d, None);
                if ctx == 0 {
                    ok0 += usize::from(a == Some(u16::from(x[0] > 0.0)));
                } else {
                    ok1 += usize::from(a == Some(u16::from(x[1] > 0.0)));
                }
            }
            let ok = (ok0 as f64 / 100.0) >= 0.90
                && (ok1 as f64 / 100.0) >= 0.90
                && ag.concept_infos().len() >= 2;
            pass_c2 += usize::from(ok);
        }
    }

    let ok = pass_c1 >= 20;
    let nf = N_SEEDS as f64;
    println!(
        "S80-C RESULT: C1={pass_c1}/{N_SEEDS} (need >=20, ctx0={:.3}, ctx1={:.3}, cf={:.3}) | C2-cold DIAG={pass_c2}/{N_SEEDS} => {}",
        s0 / nf,
        s1 / nf,
        scf / nf,
        pf(ok)
    );
    ok
}

fn run_s80_d_version_immutable_evolution() -> bool {
    println!(
        "\n-- S80-D: Version-Immutable Concept Evolution (v1 -> v2) & Per-Use-Site Isolation --"
    );
    let mut pass = 0usize;
    let (mut sr0, mut sr1, mut ss0, mut ss1, mut scf) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut evolved_n = 0usize;

    for seed in S80_SEEDS {
        let mut rng = seed ^ 0x80d0;
        let mut ag = RelationAgent::new(RelationConfig::binary(4, 3, 2, seed));
        let ctx_bit = (seed as usize) % 3;
        let ctx_pol = ((seed / 3) & 1) as u8;
        let mk_disc = |ctx: u8, r: &mut u64| -> Vec<u8> {
            let mut d = vec![
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
            ];
            d[ctx_bit] = ctx ^ ctx_pol;
            d
        };

        let (mut pa, mut pr) = (None, 0.0);
        for t in 0..3100usize {
            let ctx = if t < 700 {
                0
            } else {
                (next_u32(&mut rng) & 1) as u8
            };
            let x = sample4(&mut rng);
            let d = mk_disc(ctx, &mut rng);
            let a = ag.step_control(&x, &d, pa, pr, 15, true);
            let a_star = if ctx == 0 {
                u16::from(x[0] > 0.0)
            } else {
                u16::from(x[0] > 2.5)
            };
            pr = f64::from(a == a_star);
            pa = Some(a);
        }

        let snap = ag.model_bytes().unwrap();
        let (mut ok0, mut ok1, mut s0, mut s1, mut cf) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for _ in 0..150 {
            let x = sample4(&mut rng);
            let d0 = mk_disc(0, &mut rng);
            let mut d1 = d0.clone();
            d1[ctx_bit] = 1 ^ ctx_pol;
            ok0 += usize::from(ag.query_action(&x, &d0, None) == Some(u16::from(x[0] > 0.0)));
            ok1 += usize::from(ag.query_action(&x, &d1, None) == Some(u16::from(x[0] > 2.5)));
        }
        for _ in 0..100 {
            let x = [
                unif_f64(&mut rng, 0.4, 2.1),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let d0 = mk_disc(0, &mut rng);
            let mut d1 = d0.clone();
            d1[ctx_bit] = 1 ^ ctx_pol;
            let a0 = ag.query_action(&x, &d0, None);
            let a1 = ag.query_action(&x, &d1, None);
            s0 += usize::from(a0 == Some(1));
            s1 += usize::from(a1 == Some(0));
            cf += usize::from(a0 == Some(1) && a1 == Some(0));
        }
        assert_eq!(
            snap,
            ag.model_bytes().unwrap(),
            "S80-D frozen mutated model"
        );

        let infos = ag.concept_infos();
        let has_evolved = infos.iter().any(|c| {
            c.parent.is_some_and(|pid| {
                infos.iter().any(|p| {
                    p.id == pid && p.family_id == c.family_id && c.version == p.version + 1
                })
            })
        });
        let (r0, r1, rs0, rs1, rcf) = (
            ok0 as f64 / 150.0,
            ok1 as f64 / 150.0,
            s0 as f64 / 100.0,
            s1 as f64 / 100.0,
            cf as f64 / 100.0,
        );
        sr0 += r0;
        sr1 += r1;
        ss0 += rs0;
        ss1 += rs1;
        scf += rcf;
        evolved_n += usize::from(has_evolved);
        let ok =
            r0 >= 0.90 && r1 >= 0.90 && rs0 >= 0.90 && rs1 >= 0.90 && rcf >= 0.90 && has_evolved;
        if ok {
            pass += 1;
        } else {
            println!(
                "  MISS seed {seed}: r0={r0:.3} r1={r1:.3} strip0={rs0:.3} strip1={rs1:.3} cf={rcf:.3} evolved={has_evolved} concepts={} modes={}",
                infos.len(),
                ag.n_modes()
            );
        }
    }

    let ok = pass >= 18;
    let nf = N_SEEDS as f64;
    println!(
        "S80-D RESULT: {pass}/{N_SEEDS} (need >=18) | means=(r0={:.3}, r1={:.3}, strip0={:.3}, strip1={:.3}, cf={:.3}, evolved_lineage={evolved_n}/{N_SEEDS}) => {}",
        sr0 / nf,
        sr1 / nf,
        ss0 / nf,
        ss1 / nf,
        scf / nf,
        pf(ok)
    );
    ok
}

fn run_s80_e_library_reuse_and_distractors() -> bool {
    println!("\n-- S80-E: Library Reuse Speedup & Anti-Negative-Transfer Under 10 Distractors --");
    let (mut p_e1, mut p_e2, mut p_e3) = (0usize, 0usize, 0usize);
    let (mut e1_sl, mut e1_sc, mut e1_geo, mut e1_rev, mut e1_cgeo) =
        (0usize, 0usize, 0u64, 0u64, 0u64);
    let (mut e2_sd, mut e2_sc, mut e2_acc_sum) = (0usize, 0usize, 0.0);

    for seed in S80_SEEDS {
        let mut rng = seed ^ 0x80e0;
        // Donor trains on a* = 1[x0 - x1 > 0] (dims {0, 1})
        let mut donor = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xd000));
        let (mut pa, mut pr) = (None, 0.0);
        for _ in 0..800 {
            let x = sample6(&mut rng);
            let a = donor.step_control(&x, &[], pa, pr, 15, true);
            pr = f64::from(a == u16::from(x[0] - x[1] > 0.0));
            pa = Some(a);
        }
        let target_preds = donor.export_concepts();
        let distractors = make_orthogonal_distractors(seed ^ 0x1010, 10);

        // E1: 1 target + 10 distractors vs cold start on polarity-flipped a* = 1[x0 - x1 <= 0] (500 steps)
        let mut lib_ag = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe100));
        lib_ag.import_concepts(&distractors);
        lib_ag.import_concepts(&target_preds);
        let mut cold_ag = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe101));
        let (mut pal, mut prl, mut pac, mut prc) = (None, 0.0, None, 0.0);
        let (mut sl, mut sc) = (500usize, 500usize);
        let (mut wl, mut wc) = (Vec::new(), Vec::new());
        for t in 0..500usize {
            let x = sample6(&mut rng);
            let a_star = u16::from(x[0] - x[1] <= 0.0);
            let al = lib_ag.step_control(&x, &[], pal, prl, 15, true);
            let ac = cold_ag.step_control(&x, &[], pac, prc, 15, true);
            prl = f64::from(al == a_star);
            prc = f64::from(ac == a_star);
            pal = Some(al);
            pac = Some(ac);
            wl.push(usize::from(al == a_star));
            wc.push(usize::from(ac == a_star));
            if wl.len() > 40 {
                wl.remove(0);
                wc.remove(0);
            }
            if t >= 39 {
                if sl == 500 && wl.iter().sum::<usize>() >= 34 {
                    sl = t + 1;
                }
                if sc == 500 && wc.iter().sum::<usize>() >= 34 {
                    sc = t + 1;
                }
            }
        }
        let mut ok_e1 = 0usize;
        for _ in 0..200 {
            let x = sample6(&mut rng);
            ok_e1 += usize::from(
                lib_ag.query_action(&x, &[], None) == Some(u16::from(x[0] - x[1] <= 0.0)),
            );
        }
        let e1_acc = ok_e1 as f64 / 200.0;
        let e1_ok = e1_acc >= 0.92
            && sl < sc
            && lib_ag.telemetry().library_reactivations >= 1
            && lib_ag.telemetry().shadow_evals_geo == 0;
        p_e1 += usize::from(e1_ok);
        e1_sl += sl;
        e1_sc += sc;
        e1_geo += lib_ag.telemetry().shadow_evals_geo;
        e1_rev += lib_ag.telemetry().reverify_evals;
        e1_cgeo += cold_ag.telemetry().shadow_evals_geo;
        if !e1_ok {
            println!(
                "  MISS(E1) seed {seed}: acc={e1_acc:.3} steps={sl}vs{sc} react={} geo={} rev={}",
                lib_ag.telemetry().library_reactivations,
                lib_ag.telemetry().shadow_evals_geo,
                lib_ag.telemetry().reverify_evals
            );
        }

        // E2: 10 distractors on unrelated a* = 1[x4 + x5 > 0] (1200 steps) vs cold start
        let mut dist_ag = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe200));
        dist_ag.import_concepts(&distractors);
        let mut cold2 = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe201));
        let (mut pad, mut prd, mut pac2, mut prc2) = (None, 0.0, None, 0.0);
        let (mut sd, mut sc2) = (1200usize, 1200usize);
        let (mut wd, mut wc2) = (Vec::new(), Vec::new());
        for t in 0..1200usize {
            let x = sample6(&mut rng);
            let a_star = u16::from(x[4] + x[5] > 0.0);
            let ad = dist_ag.step_control(&x, &[], pad, prd, 15, true);
            let ac = cold2.step_control(&x, &[], pac2, prc2, 15, true);
            prd = f64::from(ad == a_star);
            prc2 = f64::from(ac == a_star);
            pad = Some(ad);
            pac2 = Some(ac);
            wd.push(usize::from(ad == a_star));
            wc2.push(usize::from(ac == a_star));
            if wd.len() > 40 {
                wd.remove(0);
                wc2.remove(0);
            }
            if t >= 39 {
                if sd == 1200 && wd.iter().sum::<usize>() >= 34 {
                    sd = t + 1;
                }
                if sc2 == 1200 && wc2.iter().sum::<usize>() >= 34 {
                    sc2 = t + 1;
                }
            }
        }
        let mut ok_e2 = 0usize;
        for _ in 0..200 {
            let x = sample6(&mut rng);
            ok_e2 += usize::from(
                dist_ag.query_action(&x, &[], None) == Some(u16::from(x[4] + x[5] > 0.0)),
            );
        }
        let e2_acc = ok_e2 as f64 / 200.0;
        e2_acc_sum += e2_acc;
        e2_sd += sd;
        e2_sc += sc2;
        if e2_acc >= 0.92 {
            p_e2 += 1;
        } else {
            println!("  MISS(E2) seed {seed}: acc={e2_acc:.3} steps={sd}vs{sc2}");
        }

        // E3: White-noise safety under 10 distractors (600 steps)
        let mut wn_ag = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe300));
        wn_ag.import_concepts(&distractors);
        let (mut paw, mut prw) = (None, 0.0);
        for _ in 0..600 {
            let x = sample6(&mut rng);
            let a = wn_ag.step_control(&x, &[], paw, prw, 20, true);
            prw = f64::from(next_u32(&mut rng) & 1);
            paw = Some(a);
        }
        let e3_ok = wn_ag.active_concept_of_mode(0).is_none()
            && wn_ag.telemetry().library_reactivations == 0;
        if e3_ok {
            p_e3 += 1;
        } else {
            println!(
                "  MISS(E3) seed {seed}: active={:?} react={}",
                wn_ag.active_concept_of_mode(0),
                wn_ag.telemetry().library_reactivations
            );
        }
    }

    let nf = N_SEEDS as f64;
    let e2_ratio = (e2_sd as f64) / (e2_sc.max(1) as f64);
    let ok = p_e1 >= 20 && p_e2 >= 20 && e2_ratio <= 1.35 && p_e3 >= 23;
    println!(
        "S80-E RESULT: E1={p_e1}/{N_SEEDS} (need >=20, steps={:.1}vs{:.1}, geo={:.1}vs{:.1}, reverify={:.1}) | E2={p_e2}/{N_SEEDS} (need >=20, acc={:.3}, steps_ratio={e2_ratio:.2}x <=1.35x) | E3={p_e3}/{N_SEEDS} (need >=23) => {}",
        e1_sl as f64 / nf,
        e1_sc as f64 / nf,
        e1_geo as f64 / nf,
        e1_cgeo as f64 / nf,
        e1_rev as f64 / nf,
        e2_acc_sum / nf,
        pf(ok)
    );
    ok
}
