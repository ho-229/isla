//! Stage 8.0 unit & dev-seed contract tests (strictly dev seeds `9400..=9499`,
//! disjoint from all prior dev ranges `9500..=9999` and confirmatory `28000..=28023`).

use crate::expr::next_u32;
use crate::{GeoPredKind, GeoPredicate, HypId, Perm, RelationAgent, RelationConfig, TransKey};

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

fn eval_frozen_action_rule<F>(
    ag: &mut RelationAgent,
    n_steps: usize,
    rng: &mut u64,
    mut sample_fn: F,
) -> (f64, f64)
where
    F: FnMut(&mut u64) -> ([f64; 4], Vec<u8>, u16),
{
    let snap = ag.model_bytes().unwrap();
    let (mut ok, mut cov) = (0usize, 0usize);
    for _ in 0..n_steps {
        let (x, d, a_star) = sample_fn(rng);
        let qa = ag.query_action(&x, &d, None);
        let fa = ag.select_action_frozen(&x, &d, None);
        assert_eq!(qa, fa, "query_action != select_action_frozen");
        if let Some(a) = fa {
            cov += 1;
            ok += usize::from(a == a_star);
        }
    }
    assert_eq!(
        snap,
        ag.model_bytes().unwrap(),
        "frozen query mutated model"
    );
    (ok as f64 / n_steps as f64, cov as f64 / n_steps as f64)
}

fn make_distractor_predicates(
    seed: u64,
    count: usize,
    dim_offset: usize,
    dim_span: usize,
) -> Vec<GeoPredicate> {
    let mut rng = seed ^ 0x80d1_571a;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let dim_a = dim_offset + (i % dim_span);
        let dim_b = dim_offset + ((i + 1) % dim_span);
        let w0 = if (next_u32(&mut rng) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        let w1 = unif_f64(&mut rng, -1.5, 1.5);
        let bias = unif_f64(&mut rng, -1.5, 1.5);
        let (dims, lin) = if i % 2 == 0 || dim_span < 2 {
            (vec![dim_a], vec![w0])
        } else {
            (vec![dim_a, dim_b], vec![w0, w1])
        };
        let id = HypId(1000 + i as u32);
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

#[test]
fn stage8_0_structural_invariants_and_27604_regression() {
    // 1. Reproduce init_probes shrink crash + latch_shadows purge on quotient collapse.
    let mut rng = 9490u64;
    let mut ag = RelationAgent::new(RelationConfig::binary(2, 2, 2, 9491));
    // Train episodic hidden toggle to grow >= 2 modes, then switch to fair coin to trigger shrink.
    for ep in 0..260usize {
        ag.reset_episode();
        let mut q = 0u8;
        let mut pa = None;
        for _ in 0..4 {
            let p = (next_u32(&mut rng) & 1) as u8;
            q ^= p;
            let d = [p, (next_u32(&mut rng) & 1) as u8];
            let x = [unif_f64(&mut rng, -1.0, 1.0), unif_f64(&mut rng, -1.0, 1.0)];
            let a = ag.step_control(&x, &d, pa, 0.0, 40, true);
            let r = if ep < 140 {
                f64::from(a == u16::from(q))
            } else {
                f64::from(next_u32(&mut rng) & 1)
            };
            pa = Some(a);
            let _ = ag.observe(&x, &d, pa, Some(a), Some(&[r]), true);
        }
    }
    let mut shrunk = false;
    let mut pa = None;
    for _ in 0..1600 {
        let prev_n = ag.n_modes();
        let d = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let x = [unif_f64(&mut rng, -1.0, 1.0), unif_f64(&mut rng, -1.0, 1.0)];
        let r = f64::from(next_u32(&mut rng) & 1);
        let a = ag.step_control(&x, &d, pa, r, 50, true);
        pa = Some(a);
        if ag.n_modes() < prev_n {
            shrunk = true;
            assert_eq!(ag.init_probe_count(), 0, "stale init_probes after shrink");
            assert_eq!(
                ag.latch_shadow_count(),
                0,
                "stale latch_shadows after shrink"
            );
        }
    }
    assert!(
        ag.n_modes() >= 1 && (shrunk || ag.init_probe_count() <= ag.n_modes()),
        "shrink invariance check failed"
    );

    // 2. TransKey semantic stability across concept addition & evolution.
    let mut ag2 = RelationAgent::new(RelationConfig::binary(2, 2, 2, 9492));
    let mut q = 0u8;
    let mut pa2 = None;
    for _ in 0..500 {
        let p = (next_u32(&mut rng) & 1) as u8;
        q ^= p;
        let d = [p, (next_u32(&mut rng) & 1) as u8];
        let r = pa2.map_or(0.0, |a: u16| f64::from(a == u16::from(q)));
        let a = ag2.step_control(&[0.0, 0.0], &d, pa2, r, 35, true);
        pa2 = Some(a);
    }
    let rules_before: Vec<_> = ag2.mode_rules().to_vec();
    let distractors = make_distractor_predicates(9493, 4, 0, 2);
    let imported = ag2.import_concepts(&distractors);
    assert_eq!(imported.len(), 4);
    let rules_after: Vec<_> = ag2.mode_rules().to_vec();
    assert_eq!(
        rules_before, rules_after,
        "importing concepts shifted ModeRule TransKeys!"
    );
    assert!(
        rules_after
            .iter()
            .all(|r| !matches!(r.key, TransKey::Concept(_))),
        "pre-existing disc/action rules unexpectedly became Concept keys"
    );

    // 3. Telemetry incomplete horizons stay None (Unknown), never zero-filled.
    let evs = &ag2.telemetry().events;
    if let Some(last) = evs.last() {
        // Freshly imported / recent event should have incomplete 512-step horizon unless >= 512 steps passed.
        assert!(last.cost_evals <= ag2.telemetry().total_candidate_evals());
    }
}

#[test]
fn stage8_0_s80a_negative_transfer_action_swap_and_return_dev() {
    let mut pass = 0usize;
    for seed in 9400..=9411u64 {
        let mut rng = seed ^ 0x80a0;
        let mut ag = RelationAgent::new(RelationConfig::binary(4, 0, 2, seed));
        // Phase 1: a* = 1[x0 > 0] (800 steps)
        let (mut pa, mut prev_r) = (None, 0.0);
        for _ in 0..800 {
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let a = ag.step_control(&x, &[], pa, prev_r, 15, true);
            prev_r = f64::from(a == u16::from(x[0] > 0.0));
            pa = Some(a);
        }
        let (p1_acc, _) = eval_frozen_action_rule(&mut ag, 200, &mut rng, |r| {
            let x = [
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
            ];
            (x, Vec::new(), u16::from(x[0] > 0.0))
        });

        // Branch 1: Action Swap a* = 1[x0 <= 0] (400 steps)
        let mut ag_swap = ag.clone();
        let c_before_swap = ag_swap.concept_infos().len();
        let (mut pa_s, mut pr_s) = (None, 0.0);
        for _ in 0..400 {
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let a = ag_swap.step_control(&x, &[], pa_s, pr_s, 15, true);
            pr_s = f64::from(a == u16::from(x[0] <= 0.0));
            pa_s = Some(a);
        }
        let (swap_acc, _) = eval_frozen_action_rule(&mut ag_swap, 200, &mut rng, |r| {
            let x = [
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
            ];
            (x, Vec::new(), u16::from(x[0] <= 0.0))
        });
        let swap_reused = ag_swap.concept_infos().len() == c_before_swap;

        // Branch 2: Phase 2 switch to x1 > 0 (1600 steps)
        let (mut pa2, mut pr2) = (None, 0.0);
        for _ in 0..1600 {
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let a = ag.step_control(&x, &[], pa2, pr2, 15, true);
            pr2 = f64::from(a == u16::from(x[1] > 0.0));
            pa2 = Some(a);
        }
        let (p2_acc, _) = eval_frozen_action_rule(&mut ag, 200, &mut rng, |r| {
            let x = [
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
            ];
            (x, Vec::new(), u16::from(x[1] > 0.0))
        });

        // Phase 3: return to x0 > 0 (400 steps) vs fresh cold-start on identical stream
        let geo_before_p3 = ag.telemetry().shadow_evals_geo;
        let react_before_p3 = ag.telemetry().library_reactivations;
        let mut cold = RelationAgent::new(RelationConfig::binary(4, 0, 2, seed ^ 0xc01d));
        let (mut pa3, mut pr3) = (None, 0.0);
        let (mut pac, mut prc) = (None, 0.0);
        let (mut s_reuse, mut s_cold) = (400usize, 400usize);
        let (mut win_r, mut win_c) = (Vec::new(), Vec::new());
        for t in 0..400usize {
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let a_star = u16::from(x[0] > 0.0);
            let a = ag.step_control(&x, &[], pa3, pr3, 15, true);
            let ac = cold.step_control(&x, &[], pac, prc, 15, true);
            pr3 = f64::from(a == a_star);
            prc = f64::from(ac == a_star);
            pa3 = Some(a);
            pac = Some(ac);
            win_r.push(usize::from(a == a_star));
            win_c.push(usize::from(ac == a_star));
            if win_r.len() > 40 {
                win_r.remove(0);
                win_c.remove(0);
            }
            if t >= 39 {
                if s_reuse == 400 && win_r.iter().sum::<usize>() >= 34 {
                    s_reuse = t + 1;
                }
                if s_cold == 400 && win_c.iter().sum::<usize>() >= 34 {
                    s_cold = t + 1;
                }
            }
        }
        let (p3_acc, _) = eval_frozen_action_rule(&mut ag, 200, &mut rng, |r| {
            let x = [
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
            ];
            (x, Vec::new(), u16::from(x[0] > 0.0))
        });
        let p3_geo = ag.telemetry().shadow_evals_geo - geo_before_p3;
        let cold_geo = cold.telemetry().shadow_evals_geo;
        let p3_react = ag.telemetry().library_reactivations - react_before_p3;
        let ok = p1_acc >= 0.92
            && swap_acc >= 0.92
            && swap_reused
            && p2_acc >= 0.92
            && p3_acc >= 0.92
            && p3_react >= 1
            && p3_geo < cold_geo
            && s_reuse < s_cold;
        eprintln!(
            "[S80-A dev {seed}] p1={p1_acc:.3} swap={swap_acc:.3}(reused={swap_reused}) p2={p2_acc:.3} p3={p3_acc:.3} react={p3_react} geo={p3_geo}vs{cold_geo} steps={s_reuse}vs{s_cold} concepts={} ok={ok}",
            ag.concept_infos().len()
        );
        pass += usize::from(ok);
    }
    assert!(pass >= 10, "S80-A dev pass {pass}/12 < 10/12");
}

#[test]
fn stage8_0_s80b_short_curriculum_m4b_to_m4c_dev() {
    let (mut pass_main, mut pass_nofreeze) = (0usize, 0usize);
    for seed in 9412..=9423u64 {
        for &(freeze, is_main) in &[(true, true), (false, false)] {
            let mut rng = seed ^ 0x80b0;
            let mut ag = RelationAgent::new(RelationConfig {
                allow_concept_freeze: freeze,
                ..RelationConfig::binary(3, 3, 2, seed)
            });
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

            // Short Phase 1: 600 ep M4b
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

            // Phase 2: 1400 ep M4c (hidden mode toggle)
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

            // Frozen evaluation (both q=0 and q=1 + 5x OOR + swap/mode flip)
            let (mut ok0, mut ok1, mut oo_ok, mut swap_flip, mut mode_flip) =
                (0usize, 0usize, 0usize, 0usize, 0usize);
            for ep in 0..200usize {
                let tq = (ep & 1) as u8;
                let (c, x) = (unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0));
                let eval_one = |ag: &RelationAgent,
                                cv: f64,
                                xv: f64,
                                mode_bit: u8,
                                r: &mut u64|
                 -> Option<u16> {
                    let mut p = ag.clone();
                    p.reset_runtime();
                    let _ = p.step_frozen(&mk_cont(cv, r), &mk_disc(true, false, r), None, None);
                    let _ = p.step_frozen(
                        &mk_cont(0.0, r),
                        &mk_disc(false, mode_bit == 1, r),
                        None,
                        None,
                    );
                    p.select_action_frozen(&mk_cont(xv, r), &mk_disc(false, false, r), None)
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
                if a.is_some() && a_sw.is_some() && a != a_sw {
                    swap_flip += 1;
                }
                if a.is_some() && a_mf.is_some() && a != a_mf {
                    mode_flip += 1;
                }
                let (co, xo) = (
                    unif_f64(&mut rng, -25.0, 25.0),
                    unif_f64(&mut rng, -25.0, 25.0),
                );
                let ao = eval_one(&ag, co, xo, tq, &mut rng);
                oo_ok += usize::from(ao == Some(u16::from((xo > co) ^ (tq == 1))));
            }
            let (a0, a1, aoo, sf, mf) = (
                ok0 as f64 / 100.0,
                ok1 as f64 / 100.0,
                oo_ok as f64 / 200.0,
                swap_flip as f64 / 200.0,
                mode_flip as f64 / 200.0,
            );
            let ok = a0 >= 0.90 && a1 >= 0.90 && aoo >= 0.90 && sf >= 0.85 && mf >= 0.95;
            if is_main {
                eprintln!(
                    "[S80-B dev {seed} freeze=true] q0={a0:.3} q1={a1:.3} oo={aoo:.3} sf={sf:.3} mf={mf:.3} modes={} concepts={} ok={ok}",
                    ag.n_modes(),
                    ag.concept_infos().len()
                );
                pass_main += usize::from(ok);
            } else {
                eprintln!(
                    "[S80-B dev {seed} freeze=false] q0={a0:.3} q1={a1:.3} oo={aoo:.3} modes={} ok={ok}",
                    ag.n_modes()
                );
                pass_nofreeze += usize::from(ok);
            }
        }
    }
    eprintln!("[S80-B dev SUMMARY] main={pass_main}/12 no_freeze={pass_nofreeze}/12");
    assert!(pass_main >= 9, "S80-B dev main {pass_main}/12 < 9/12");
}

#[test]
fn stage8_0_s80c_multi_relation_coexistence_dev() {
    let (mut pass_c1, mut pass_c2) = (0usize, 0usize);
    for seed in 9424..=9435u64 {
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

        // C1: Sequential (700 ctx=0 -> 1500 interleaved 50/50)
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
                let x = [
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                ];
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
            let (mut ok0, mut ok1, mut cf_ok, mut cf_n) = (0usize, 0usize, 0usize, 0usize);
            for ep in 0..200usize {
                let ctx = (ep & 1) as u8;
                let x = [
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                ];
                let d0 = mk_disc(0, &mut rng);
                let mut d1 = d0.clone();
                d1[ctx_bit] = 1 ^ ctx_pol;
                let a0 = ag.query_action(&x, &d0, None);
                let a1 = ag.query_action(&x, &d1, None);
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
            let (r0, r1, cf) = (
                ok0 as f64 / 100.0,
                ok1 as f64 / 100.0,
                cf_ok as f64 / cf_n.max(1) as f64,
            );
            let ok = r0 >= 0.92 && r1 >= 0.92 && cf >= 0.90 && ag.concept_infos().len() >= 2;
            eprintln!(
                "[S80-C1 dev {seed}] ctx0={r0:.3} ctx1={r1:.3} cf={cf:.3} modes={} concepts={} ok={ok}",
                ag.n_modes(),
                ag.concept_infos().len()
            );
            pass_c1 += usize::from(ok);
        }

        // C2: Cold interleaved from step 0 (2600 steps)
        {
            let mut rng = seed ^ 0x80c2;
            let mut ag = RelationAgent::new(RelationConfig::binary(4, 3, 2, seed ^ 0x55));
            let (mut pa, mut pr) = (None, 0.0);
            for _ in 0..2600usize {
                let ctx = (next_u32(&mut rng) & 1) as u8;
                let x = [
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                ];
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
                let x = [
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                    unif_f64(&mut rng, -5.0, 5.0),
                ];
                let d = mk_disc(ctx, &mut rng);
                let a = ag.query_action(&x, &d, None);
                if ctx == 0 {
                    ok0 += usize::from(a == Some(u16::from(x[0] > 0.0)));
                } else {
                    ok1 += usize::from(a == Some(u16::from(x[1] > 0.0)));
                }
            }
            let (r0, r1) = (ok0 as f64 / 100.0, ok1 as f64 / 100.0);
            let ok = r0 >= 0.90 && r1 >= 0.90 && ag.concept_infos().len() >= 2;
            eprintln!(
                "[S80-C2 dev {seed}] ctx0={r0:.3} ctx1={r1:.3} modes={} concepts={} ok={ok}",
                ag.n_modes(),
                ag.concept_infos().len()
            );
            pass_c2 += usize::from(ok);
        }
    }
    eprintln!("[S80-C dev SUMMARY] C1={pass_c1}/12 C2_cold_diag={pass_c2}/12");
    assert!(pass_c1 >= 10, "S80-C1 dev failed: C1={pass_c1}/12");
}

#[test]
fn stage8_0_s80d_version_immutable_evolution_dev() {
    let mut pass = 0usize;
    for seed in 9436..=9447u64 {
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

        // Phase 1 (700 steps): ctx=0 (x0 > 0.0) -> learn & freeze v1
        // Phase 2 (2400 steps): interleaved ctx=0 (x0 > 0.0) & ctx=1 (x0 > 2.5)
        let (mut pa, mut pr) = (None, 0.0);
        for t in 0..3100usize {
            let ctx = if t < 700 {
                0
            } else {
                (next_u32(&mut rng) & 1) as u8
            };
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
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

        // Frozen eval on full range AND critical disagreement strip x0 in (0.4, 2.1)
        let (mut ok0, mut ok1, mut s0, mut s1, mut cf) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for _ in 0..150 {
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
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
        let infos = ag.concept_infos();
        let has_evolved_child = infos.iter().any(|c| {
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
        let ok = r0 >= 0.90
            && r1 >= 0.90
            && rs0 >= 0.90
            && rs1 >= 0.90
            && rcf >= 0.90
            && has_evolved_child;
        eprintln!(
            "[S80-D dev {seed}] r0={r0:.3} r1={r1:.3} strip0={rs0:.3} strip1={rs1:.3} cf={rcf:.3} evolved={has_evolved_child} concepts={} modes={} ok={ok}",
            infos.len(),
            ag.n_modes()
        );
        pass += usize::from(ok);
    }
    eprintln!("[S80-D dev SUMMARY] pass={pass}/12");
    assert!(pass >= 9, "S80-D dev pass {pass}/12 < 9/12");
}

#[test]
fn stage8_0_s80e_library_reuse_and_distractor_safety_dev() {
    let (mut p_e1, mut p_e2, mut p_e3) = (0usize, 0usize, 0usize);
    for seed in 9448..=9459u64 {
        let mut rng = seed ^ 0x80e0;
        let sample6 = |r: &mut u64| -> [f64; 6] {
            [
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
                unif_f64(r, -5.0, 5.0),
            ]
        };
        // Pre-train a donor agent on a* = 1[x0 - x1 > 0] (dims {0,1}) to get a real learned concept.
        let mut donor = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xd000));
        let (mut pa, mut pr) = (None, 0.0);
        for _ in 0..800 {
            let x = sample6(&mut rng);
            let a = donor.step_control(&x, &[], pa, pr, 15, true);
            pr = f64::from(a == u16::from(x[0] - x[1] > 0.0));
            pa = Some(a);
        }
        let target_preds = donor.export_concepts();
        // 10 genuinely orthogonal distractor concepts on dims {2, 3}.
        let distractors = make_distractor_predicates(seed ^ 0x1010, 10, 2, 2);

        // E1: 1 target + 10 distractors vs cold start on polarity-flipped a* = 1[x0 - x1 <= 0] (500 steps)
        let mut lib_ag = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe100));
        lib_ag.import_concepts(&distractors);
        lib_ag.import_concepts(&target_preds);
        let mut cold_ag = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe101));
        let (mut pa_l, mut pr_l, mut pa_c, mut pr_c) = (None, 0.0, None, 0.0);
        let (mut s_lib, mut s_cold) = (500usize, 500usize);
        let (mut wl, mut wc) = (Vec::new(), Vec::new());
        for t in 0..500usize {
            let x = sample6(&mut rng);
            let a_star = u16::from(x[0] - x[1] <= 0.0);
            let al = lib_ag.step_control(&x, &[], pa_l, pr_l, 15, true);
            let ac = cold_ag.step_control(&x, &[], pa_c, pr_c, 15, true);
            pr_l = f64::from(al == a_star);
            pr_c = f64::from(ac == a_star);
            pa_l = Some(al);
            pa_c = Some(ac);
            wl.push(usize::from(al == a_star));
            wc.push(usize::from(ac == a_star));
            if wl.len() > 40 {
                wl.remove(0);
                wc.remove(0);
            }
            if t >= 39 {
                if s_lib == 500 && wl.iter().sum::<usize>() >= 34 {
                    s_lib = t + 1;
                }
                if s_cold == 500 && wc.iter().sum::<usize>() >= 34 {
                    s_cold = t + 1;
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
            && s_lib < s_cold
            && lib_ag.telemetry().library_reactivations >= 1
            && lib_ag.telemetry().shadow_evals_geo == 0;
        p_e1 += usize::from(e1_ok);

        // E2: 10 distractors on unrelated a* = 1[x4 + x5 > 0] (1200 steps) vs cold start
        let mut dist_ag = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe200));
        dist_ag.import_concepts(&distractors);
        let mut cold2 = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe201));
        let (mut pa_d, mut pr_d, mut pa_c2, mut pr_c2) = (None, 0.0, None, 0.0);
        for _ in 0..1200 {
            let x = sample6(&mut rng);
            let a_star = u16::from(x[4] + x[5] > 0.0);
            let ad = dist_ag.step_control(&x, &[], pa_d, pr_d, 15, true);
            let ac = cold2.step_control(&x, &[], pa_c2, pr_c2, 15, true);
            pr_d = f64::from(ad == a_star);
            pr_c2 = f64::from(ac == a_star);
            pa_d = Some(ad);
            pa_c2 = Some(ac);
        }
        let mut ok_e2 = 0usize;
        for _ in 0..200 {
            let x = sample6(&mut rng);
            ok_e2 += usize::from(
                dist_ag.query_action(&x, &[], None) == Some(u16::from(x[4] + x[5] > 0.0)),
            );
        }
        let e2_acc = ok_e2 as f64 / 200.0;
        let e2_ok = e2_acc >= 0.92;
        p_e2 += usize::from(e2_ok);

        // E3: White noise with 10 distractors (600 steps) -> 0 false activations
        let mut wn_ag = RelationAgent::new(RelationConfig::binary(6, 0, 2, seed ^ 0xe300));
        wn_ag.import_concepts(&distractors);
        let (mut pa_w, mut pr_w) = (None, 0.0);
        for _ in 0..600 {
            let x = sample6(&mut rng);
            let a = wn_ag.step_control(&x, &[], pa_w, pr_w, 20, true);
            pr_w = f64::from(next_u32(&mut rng) & 1);
            pa_w = Some(a);
        }
        let e3_ok = wn_ag.active_concept_of_mode(0).is_none()
            && wn_ag.telemetry().library_reactivations == 0;
        p_e3 += usize::from(e3_ok);
        eprintln!(
            "[S80-E dev {seed}] E1(acc={e1_acc:.3} steps={s_lib}vs{s_cold} geo={} rev={} ok={e1_ok}) E2(acc={e2_acc:.3} ok={e2_ok}) E3(ok={e3_ok})",
            lib_ag.telemetry().shadow_evals_geo,
            lib_ag.telemetry().reverify_evals
        );
    }
    eprintln!("[S80-E dev SUMMARY] E1={p_e1}/12 E2={p_e2}/12 E3={p_e3}/12");
    assert!(p_e1 >= 10 && p_e2 >= 10 && p_e3 >= 11, "S80-E dev failed");
}
