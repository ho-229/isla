//! Stage 8.1 confirmatory benchmark suite on 24 strictly unseen seeds (`28500..=28523`).
//!
//! Pre-registered in `docs/SPEC-STAGE8.1.md` and frozen before execution in Commit 1 (`8e85f32`).
//! Reports raw pass/fail counts verbatim with zero edits to `crates/isla-core/`.

use isla_core::expr::next_u32;
use isla_core::{
    EquivState, LearningValueProbe, ModeGraph, ModeRule, RelationAgent, RelationConfig, TransKey,
};

const S81_SEEDS: std::ops::RangeInclusive<u64> = 28500..=28523;
const N_SEEDS: usize = 24;

fn pf(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

fn toggle_graph(bit: u8, pol: u8) -> ModeGraph {
    let (r0, r1) = if pol == 1 {
        (
            ModeRule {
                key: TransKey::Disc(bit),
                next0: 0,
                next1: 1,
            },
            ModeRule {
                key: TransKey::Disc(bit),
                next0: 1,
                next1: 0,
            },
        )
    } else {
        (
            ModeRule {
                key: TransKey::Disc(bit),
                next0: 1,
                next1: 0,
            },
            ModeRule {
                key: TransKey::Disc(bit),
                next0: 0,
                next1: 1,
            },
        )
    };
    ModeGraph(vec![r0, r1])
}

pub fn run_stage8_1() -> bool {
    println!(
        "\n=== ISLA v2 Stage 8.1 Confirmatory Suite (24 strictly unseen seeds 28500..=28523) ==="
    );
    let a = run_s81_a_m4c_cold_and_boundaries();
    let b = run_s81_b_cont_equivalence_and_collapse();
    let c = run_s81_c_cold_coexistence_and_evolution();
    let d = run_s81_d_learning_value_probe();
    let all = a && b && c && d;
    println!(
        "\nSTAGE 8.1 SUMMARY: S81-A={} S81-B={} S81-C={} S81-D={} => {}",
        pf(a),
        pf(b),
        pf(c),
        pf(d),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    all
}

fn eval_m4c_cold_seed(
    seed: u64,
    rng: &mut u64,
) -> (bool, f64, f64, f64, f64, f64, bool, Option<usize>) {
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

    let mut ag = RelationAgent::new(RelationConfig::binary(3, 3, 2, seed));
    let (mut ep_m, mut ep_l, mut ep_c) = (None, None, None);
    for ep in 0..2600usize {
        ag.reset_episode();
        let mut q = 0u8;
        let c = unif_f64(rng, -5.0, 5.0);
        let delay = 4 + (next_u32(rng) as usize % 5);
        let _ = ag.observe(
            &mk_cont(c, rng),
            &mk_disc(true, false, rng),
            None,
            None,
            None,
            true,
        );
        for _ in 0..delay {
            let tog = (next_u32(rng) & 1) == 1;
            if tog {
                q ^= 1;
            }
            let _ = ag.observe(
                &mk_cont(unif_f64(rng, -5.0, 5.0), rng),
                &mk_disc(false, tog, rng),
                None,
                None,
                None,
                true,
            );
        }
        let x = unif_f64(rng, -5.0, 5.0);
        let a_star = u16::from((x > c) ^ (q == 1));
        let a = ag.step_control(
            &mk_cont(x, rng),
            &mk_disc(false, false, rng),
            None,
            0.0,
            15,
            true,
        );
        let r = f64::from(a == a_star);
        let _ = ag.step_control(
            &mk_cont(0.0, rng),
            &mk_disc(false, false, rng),
            Some(a),
            r,
            0,
            true,
        );
        if ep_m.is_none() && ag.n_modes() >= 2 {
            ep_m = Some(ep);
        }
        if ep_l.is_none() && ag.latched_slots() >= 1 {
            ep_l = Some(ep);
        }
        if ep_c.is_none() && !ag.concept_infos().is_empty() {
            ep_c = Some(ep);
        }
    }

    let snap = ag.model_bytes().unwrap();
    let (mut ok0, mut ok1, mut oo_ok, mut sf, mut mf) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for ep in 0..200usize {
        let tq = (ep & 1) as u8;
        let (c, x) = (unif_f64(rng, -5.0, 5.0), unif_f64(rng, -5.0, 5.0));
        let eval_one =
            |base: &RelationAgent, cv: f64, xv: f64, mb: u8, r: &mut u64| -> Option<u16> {
                let mut p = base.clone();
                p.reset_runtime();
                let _ = p.step_frozen(&mk_cont(cv, r), &mk_disc(true, false, r), None, None);
                let _ = p.step_frozen(&mk_cont(0.0, r), &mk_disc(false, mb == 1, r), None, None);
                let cx = mk_cont(xv, r);
                let dx = mk_disc(false, false, r);
                let qa = p.query_action(&cx, &dx, None);
                let fa = p.select_action_frozen(&cx, &dx, None);
                assert_eq!(qa, fa, "S81-A query_action != select_action_frozen");
                fa
            };
        let a = eval_one(&ag, c, x, tq, rng);
        let a_sw = eval_one(&ag, x, c, tq, rng);
        let a_mf = eval_one(&ag, c, x, 1 - tq, rng);
        let a_star = u16::from((x > c) ^ (tq == 1));
        if tq == 0 {
            ok0 += usize::from(a == Some(a_star));
        } else {
            ok1 += usize::from(a == Some(a_star));
        }
        sf += usize::from(a.is_some() && a_sw.is_some() && a != a_sw);
        mf += usize::from(a.is_some() && a_mf.is_some() && a != a_mf);
        let (co, xo) = (unif_f64(rng, -25.0, 25.0), unif_f64(rng, -25.0, 25.0));
        let ao = eval_one(&ag, co, xo, tq, rng);
        oo_ok += usize::from(ao == Some(u16::from((xo > co) ^ (tq == 1))));
    }
    assert_eq!(snap, ag.model_bytes().unwrap(), "S81-A frozen mutated");
    let (a0, a1, aoo, sfr, mfr) = (
        ok0 as f64 / 100.0,
        ok1 as f64 / 100.0,
        oo_ok as f64 / 200.0,
        sf as f64 / 200.0,
        mf as f64 / 200.0,
    );
    let ok = a0 >= 0.90
        && a1 >= 0.90
        && aoo >= 0.90
        && sfr >= 0.85
        && mfr >= 0.95
        && ag.n_modes() == 2
        && ag.latched_slots() >= 1;
    let ladder_ok = matches!((ep_m, ep_l, ep_c), (Some(m), Some(l), Some(c)) if m < l && l < c);
    (ok, a0, a1, aoo, sfr, mfr, ladder_ok, ep_c)
}

fn run_s81_a_m4c_cold_and_boundaries() -> bool {
    println!(
        "\n-- S81-A: M4c-cold Zero-Curriculum Ladder + White-Noise + Discrete 3-XOR Boundary --"
    );
    let (mut pass_cold, mut pass_noise, mut pass_xor3, mut ladder_n) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut sq0, mut sq1, mut soo, mut ssf, mut smf) = (0.0, 0.0, 0.0, 0.0, 0.0);

    for seed in S81_SEEDS {
        let mut rng = seed ^ 0x81a0;
        let (cold_ok, a0, a1, aoo, sfr, mfr, ladder_ok, ep_c) = eval_m4c_cold_seed(seed, &mut rng);
        sq0 += a0;
        sq1 += a1;
        soo += aoo;
        ssf += sfr;
        smf += mfr;
        pass_cold += usize::from(cold_ok);
        ladder_n += usize::from(ladder_ok);
        if !cold_ok {
            println!(
                "  MISS cold seed {seed}: q0={a0:.3} q1={a1:.3} oo={aoo:.3} sf={sfr:.3} mf={mfr:.3} ep_c={ep_c:?}"
            );
        }

        // S81-A2: Continuous white-noise immunity (1000 steps).
        let mut ag_n = RelationAgent::new(RelationConfig::binary(3, 3, 2, seed ^ 0x9999));
        let (mut pa, mut pr) = (None, 0.0);
        for _ in 0..1000 {
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let d = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let a = ag_n.step_control(&x, &d, pa, pr, 20, true);
            pr = f64::from(next_u32(&mut rng) & 1);
            pa = Some(a);
        }
        let noise_ok =
            ag_n.n_modes() == 1 && ag_n.latched_slots() == 0 && ag_n.concept_infos().is_empty();
        pass_noise += usize::from(noise_ok);

        // S81-A3: Honest discrete 3-XOR boundary (a* = d0 ^ d1 ^ q_hidden).
        let mut ag_x = RelationAgent::new(RelationConfig::binary(0, 3, 2, seed ^ 0x3333));
        for _ in 0..1500 {
            ag_x.reset_episode();
            let mut q = 0u8;
            for _ in 0..4 {
                let tog = (next_u32(&mut rng) & 1) as u8;
                q ^= tog;
                let d = [
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                    tog,
                ];
                let _ = ag_x.observe(&[], &d, None, None, None, true);
            }
            let d0 = (next_u32(&mut rng) & 1) as u8;
            let d1 = (next_u32(&mut rng) & 1) as u8;
            let a = ag_x.step_control(&[], &[d0, d1, 0], None, 0.0, 20, true);
            let r = f64::from(a == u16::from(d0 ^ d1 ^ q));
            let _ = ag_x.step_control(&[], &[0, 0, 0], Some(a), r, 0, true);
        }
        let mut xok = 0usize;
        for _ in 0..200 {
            let mut p = ag_x.clone();
            p.reset_runtime();
            let q = (next_u32(&mut rng) & 1) as u8;
            let _ = p.step_frozen(&[], &[0, 0, q], None, None);
            let d0 = (next_u32(&mut rng) & 1) as u8;
            let d1 = (next_u32(&mut rng) & 1) as u8;
            let a = p.select_action_frozen(&[], &[d0, d1, 0], None);
            xok += usize::from(a == Some(u16::from(d0 ^ d1 ^ q)));
        }
        pass_xor3 += usize::from((xok as f64 / 200.0) >= 0.85);
    }

    let ok = pass_cold >= 19 && pass_noise >= 23 && pass_xor3 <= 2;
    let nf = N_SEEDS as f64;
    println!(
        "S81-A RESULT: M4c-cold={pass_cold}/{N_SEEDS} (need >=19, q0={:.3}, q1={:.3}, oo={:.3}, sf={:.3}, mf={:.3}, ladder_order={ladder_n}/{N_SEEDS}) | noise={pass_noise}/{N_SEEDS} (need >=23) | discrete_3xor={pass_xor3}/{N_SEEDS} (need <=2) => {}",
        sq0 / nf,
        sq1 / nf,
        soo / nf,
        ssf / nf,
        smf / nf,
        pf(ok)
    );
    ok
}

fn run_s81_b_cont_equivalence_and_collapse() -> bool {
    println!("\n-- S81-B: Continuous-Response Interventional Equivalence & Fair-Coin Collapse --");
    let (mut pass_opp, mut pass_col, mut off_col) = (0usize, 0usize, 0usize);
    let (mut sacc, mut total_false_merges) = (0.0, 0u64);

    for seed in S81_SEEDS {
        let mut rng = seed ^ 0x81b0;
        let c_slot = (seed as usize) % 2;
        let tog_bit = ((seed / 2) as usize) % 2;
        let tog_pol = ((seed / 4) & 1) as u8;
        let mk_disc = |tog_on: bool, r: &mut u64| -> [u8; 2] {
            let mut d = [(next_u32(r) & 1) as u8, (next_u32(r) & 1) as u8];
            d[tog_bit] = if tog_on { tog_pol } else { 1 - tog_pol };
            d
        };
        let mk_cont = |val: f64, r: &mut u64| -> [f64; 2] {
            let mut v = [unif_f64(r, -5.0, 5.0), unif_f64(r, -5.0, 5.0)];
            v[c_slot] = val;
            v
        };

        let mut ag = RelationAgent::new(RelationConfig::binary(2, 2, 2, seed));
        let mut ag_off = RelationAgent::new(RelationConfig {
            enable_bisim: false,
            ..RelationConfig::binary(2, 2, 2, seed)
        });
        let (mut q, mut pa, mut pr, mut pao, mut pro) = (0u8, None, 0.0, None, 0.0);
        for _ in 0..1600 {
            let tog = (next_u32(&mut rng) & 1) == 1;
            if tog {
                q ^= 1;
            }
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let xv = mk_cont(x, &mut rng);
            let dv = mk_disc(tog, &mut rng);
            let a = ag.step_control(&xv, &dv, pa, pr, 15, true);
            let ao = ag_off.step_control(&xv, &dv, pao, pro, 15, true);
            let a_star = u16::from((x > 0.0) ^ (q == 1));
            pr = f64::from(a == a_star);
            pro = f64::from(ao == a_star);
            pa = Some(a);
            pao = Some(ao);
        }
        let eq_state = if ag.n_modes() == 2 {
            ag.classify_pair(0, 1)
        } else {
            EquivState::VerifiedEquivalent
        };
        let snap = ag.model_bytes().unwrap();
        let mut p = ag.clone();
        let mut pq = q;
        let mut ok_n = 0usize;
        for _ in 0..200 {
            let tog = (next_u32(&mut rng) & 1) == 1;
            if tog {
                pq ^= 1;
            }
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let xv = mk_cont(x, &mut rng);
            let dv = mk_disc(tog, &mut rng);
            let qa = p.query_action(&xv, &dv, None);
            let fa = p.select_action_frozen(&xv, &dv, None);
            assert_eq!(qa, fa, "S81-B query_action != select_action_frozen");
            ok_n += usize::from(fa == Some(u16::from((x > 0.0) ^ (pq == 1))));
        }
        assert_eq!(snap, ag.model_bytes().unwrap(), "S81-B frozen mutated");
        let acc = ok_n as f64 / 200.0;
        sacc += acc;
        total_false_merges += ag.stats().bisim_merged;
        let opp_ok = ag.n_modes() == 2
            && ag.stats().bisim_merged == 0
            && matches!(eq_state, EquivState::Distinguishable { .. })
            && acc >= 0.90;
        pass_opp += usize::from(opp_ok);

        // S81-B2: Fair-coin collapse (`bisim_on` vs `bisim_off`).
        let mut ag_on = ag.clone();
        let off_had_2 = ag_off.n_modes() == 2;
        let (mut pa1, mut pr1, mut pa2, mut pr2) = (None, 0.0, None, 0.0);
        for _ in 0..1600 {
            let tog = (next_u32(&mut rng) & 1) == 1;
            let d = mk_disc(tog, &mut rng);
            let x = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let r = f64::from(next_u32(&mut rng) & 1);
            let a1 = ag_on.step_control(&x, &d, pa1, pr1, 40, true);
            let a2 = ag_off.step_control(&x, &d, pa2, pr2, 40, true);
            pa1 = Some(a1);
            pr1 = r;
            pa2 = Some(a2);
            pr2 = r;
        }
        let col_ok = ag.n_modes() == 2 && ag_on.n_modes() == 1 && ag_on.stats().bisim_merged >= 1;
        let off_did = off_had_2 && ag_off.n_modes() == 1;
        pass_col += usize::from(col_ok);
        off_col += usize::from(off_did);
        if !opp_ok || !col_ok {
            println!(
                "  MISS seed {seed}: opp(modes={} merged={} acc={acc:.3} ok={opp_ok}) col(on={} off={} ok={col_ok})",
                ag.n_modes(),
                ag.stats().bisim_merged,
                ag_on.n_modes(),
                ag_off.n_modes()
            );
        }
    }

    let ok = pass_opp >= 20 && pass_col >= 19 && off_col <= 2;
    println!(
        "S81-B RESULT: opposite_slopes={pass_opp}/{N_SEEDS} (need >=20, acc={:.3}, false_merges={total_false_merges}) | collapse_on={pass_col}/{N_SEEDS} (need >=19) | collapse_off={off_col}/{N_SEEDS} (need <=2) => {}",
        sacc / N_SEEDS as f64,
        pf(ok)
    );
    ok
}

fn run_s81_c_cold_coexistence_and_evolution() -> bool {
    println!(
        "\n-- S81-C: Cold Multi-Relation Coexistence (C2-cold) & Concept Evolution (v1->v2) --"
    );
    let (mut pass_c2, mut pass_ev) = (0usize, 0usize);
    let (mut sc0, mut sc1, mut sr0, mut sr1, mut ss0, mut ss1, mut scf) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    for seed in S81_SEEDS {
        let mut rng = seed ^ 0x81c0;
        let ctx_bit = (seed as usize) % 3;
        let ctx_pol = ((seed / 3) & 1) as u8;
        let mk_disc = |ctx: u8, r: &mut u64| -> [u8; 3] {
            let mut d = [
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
                (next_u32(r) & 1) as u8,
            ];
            d[ctx_bit] = ctx ^ ctx_pol;
            d
        };

        // S81-C1: C2-cold (2600 interleaved steps from step 0).
        let mut ag = RelationAgent::new(RelationConfig::binary(3, 3, 2, seed));
        let (mut pa, mut pr) = (None, 0.0);
        for _ in 0..2600 {
            let ctx = (next_u32(&mut rng) & 1) as u8;
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let a = ag.step_control(&x, &mk_disc(ctx, &mut rng), pa, pr, 15, true);
            let a_star = if ctx == 0 {
                u16::from(x[0] > 0.0)
            } else {
                u16::from(x[1] > 0.0)
            };
            pr = f64::from(a == a_star);
            pa = Some(a);
        }
        let snap_c = ag.model_bytes().unwrap();
        let (mut c0, mut c1) = (0usize, 0usize);
        for _ in 0..100 {
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let d0 = mk_disc(0, &mut rng);
            let d1 = mk_disc(1, &mut rng);
            let qa0 = ag.query_action(&x, &d0, None);
            let fa0 = ag.clone().select_action_frozen(&x, &d0, None);
            assert_eq!(qa0, fa0, "S81-C1 query_action != select_action_frozen");
            let fa1 = ag.clone().select_action_frozen(&x, &d1, None);
            c0 += usize::from(fa0 == Some(u16::from(x[0] > 0.0)));
            c1 += usize::from(fa1 == Some(u16::from(x[1] > 0.0)));
        }
        assert_eq!(snap_c, ag.model_bytes().unwrap(), "S81-C1 frozen mutated");
        let (f0, f1) = (c0 as f64 / 100.0, c1 as f64 / 100.0);
        sc0 += f0;
        sc1 += f1;
        let c2_ok = f0 >= 0.90 && f1 >= 0.90 && ag.n_modes() == 2 && ag.concept_infos().len() >= 2;
        pass_c2 += usize::from(c2_ok);

        // S81-C2: Version-immutable evolution (v1: x0>0, v2: x0>2.5).
        let mut ev = RelationAgent::new(RelationConfig::binary(3, 3, 2, seed ^ 0x5555));
        let (mut pae, mut pre) = (None, 0.0);
        for t in 0..3300usize {
            let ctx = if t < 700 {
                0
            } else {
                (next_u32(&mut rng) & 1) as u8
            };
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let a = ev.step_control(&x, &mk_disc(ctx, &mut rng), pae, pre, 15, true);
            let thresh = if ctx == 0 { 0.0 } else { 2.5 };
            pre = f64::from(a == u16::from(x[0] > thresh));
            pae = Some(a);
        }
        let (mut r0, mut r1, mut s0, mut s1, mut cf) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for _ in 0..150 {
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let a0 = ev
                .clone()
                .select_action_frozen(&x, &mk_disc(0, &mut rng), None);
            let a1 = ev
                .clone()
                .select_action_frozen(&x, &mk_disc(1, &mut rng), None);
            r0 += usize::from(a0 == Some(u16::from(x[0] > 0.0)));
            r1 += usize::from(a1 == Some(u16::from(x[0] > 2.5)));
        }
        for _ in 0..100 {
            let x = [
                unif_f64(&mut rng, 0.5, 2.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let a0 = ev
                .clone()
                .select_action_frozen(&x, &mk_disc(0, &mut rng), None);
            let a1 = ev
                .clone()
                .select_action_frozen(&x, &mk_disc(1, &mut rng), None);
            s0 += usize::from(a0 == Some(1));
            s1 += usize::from(a1 == Some(0));
            cf += usize::from(a0 == Some(1) && a1 == Some(0));
        }
        let (fr0, fr1, fs0, fs1, fcf) = (
            r0 as f64 / 150.0,
            r1 as f64 / 150.0,
            s0 as f64 / 100.0,
            s1 as f64 / 100.0,
            cf as f64 / 100.0,
        );
        sr0 += fr0;
        sr1 += fr1;
        ss0 += fs0;
        ss1 += fs1;
        scf += fcf;
        let evolved = ev.concept_infos().iter().any(|c| c.parent.is_some());
        let ev_ok = fr0 >= 0.92
            && fr1 >= 0.90
            && fs0 >= 0.90
            && fs1 >= 0.85
            && fcf >= 0.85
            && evolved
            && ev.n_modes() == 2
            && ev.concept_infos().len() >= 2;
        pass_ev += usize::from(ev_ok);
        if !c2_ok || !ev_ok {
            println!(
                "  MISS seed {seed}: C2(c0={f0:.2} c1={f1:.2} ok={c2_ok}) Evol(r0={fr0:.2} r1={fr1:.2} s0={fs0:.2} s1={fs1:.2} ev={evolved} modes={} ok={ev_ok})",
                ev.n_modes()
            );
        }
    }

    let ok = pass_c2 >= 19 && pass_ev >= 19;
    let nf = N_SEEDS as f64;
    println!(
        "S81-C RESULT: C2-cold={pass_c2}/{N_SEEDS} (need >=19, ctx0={:.3}, ctx1={:.3}) | Evol={pass_ev}/{N_SEEDS} (need >=19, r0={:.3}, r1={:.3}, strip0={:.3}, strip1={:.3}, cf={:.3}) => {}",
        sc0 / nf,
        sc1 / nf,
        sr0 / nf,
        sr1 / nf,
        ss0 / nf,
        ss1 / nf,
        scf / nf,
        pf(ok)
    );
    ok
}

fn run_s81_d_learning_value_probe() -> bool {
    println!("\n-- S81-D: Paired Shadow-Fork Learning-Value Probe V_learning(H, k) --");
    let (mut pass_b, mut pass_c, mut pass_unk) = (0usize, 0usize, 0usize);
    let (mut sb32, mut sb128, mut sb256, mut sb512, mut sc512) = (0.0, 0.0, 0.0, 0.0, 0.0);

    for seed in S81_SEEDS {
        let mut rng = seed ^ 0x81d0;
        let c_slot = (seed as usize) % 3;
        let cue_bit = ((seed / 3) as usize) % 3;
        let cue_pol = ((seed / 9) & 1) as u8;
        let tog_bit = (cue_bit + 1) % 3;
        let tog_pol = ((seed / 18) & 1) as u8;
        let decoy_bit = (cue_bit + 2) % 3;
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

        let base = RelationAgent::new(RelationConfig {
            enable_modes: false,
            ..RelationConfig::binary(3, 3, 2, seed)
        });
        let mut probe_true = LearningValueProbe::new(
            base.fork_with_mode_graph(toggle_graph(tog_bit as u8, tog_pol)),
            base.clone(),
        );
        let mut probe_decoy = LearningValueProbe::new(
            base.fork_with_mode_graph(toggle_graph(decoy_bit as u8, 1)),
            base.clone(),
        );

        let mut unk_ok = false;
        for ep in 0..512usize {
            probe_true.reset_episode();
            probe_decoy.reset_episode();
            let mut q = 0u8;
            let c = unif_f64(&mut rng, -5.0, 5.0);
            let delay = 4 + (next_u32(&mut rng) as usize % 5);
            let c_obs = mk_cont(c, &mut rng);
            let d_cue = mk_disc(true, false, &mut rng);
            probe_true.observe_unlabeled(&c_obs, &d_cue, None);
            probe_decoy.observe_unlabeled(&c_obs, &d_cue, None);
            for _ in 0..delay {
                let tog = (next_u32(&mut rng) & 1) == 1;
                if tog {
                    q ^= 1;
                }
                let xm = mk_cont(unif_f64(&mut rng, -5.0, 5.0), &mut rng);
                let dm = mk_disc(false, tog, &mut rng);
                probe_true.observe_unlabeled(&xm, &dm, None);
                probe_decoy.observe_unlabeled(&xm, &dm, None);
            }
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let xc = mk_cont(x, &mut rng);
            let dx = mk_disc(false, false, &mut rng);
            let a = (next_u32(&mut rng) & 1) as u16;
            let r = f64::from(a == u16::from((x > c) ^ (q == 1)));
            probe_true.observe_reward(&xc, &dx, None, Some(a), r);
            probe_decoy.observe_reward(&xc, &dx, None, Some(a), r);
            if ep == 63 {
                let s = probe_true.summary();
                unk_ok = s.horizon_gain[0].is_some()
                    && s.horizon_gain[1].is_none()
                    && s.horizon_gain[2].is_none()
                    && s.horizon_gain[3].is_none();
            }
        }

        let st = probe_true.summary();
        let sd = probe_decoy.summary();
        let g32 = st.horizon_gain[0].unwrap_or(0.0);
        let g128 = st.horizon_gain[1].unwrap_or(0.0);
        let g256 = st.horizon_gain[2].unwrap_or(0.0);
        let g512 = st.horizon_gain[3].unwrap_or(0.0);
        let gd512 = sd.horizon_gain[3].unwrap_or(0.0);
        sb32 += g32;
        sb128 += g128;
        sb256 += g256;
        sb512 += g512;
        sc512 += gd512;
        let b_ok = st.significant && g512 >= 0.05 && g512 > g32;
        let c_ok = !sd.significant;
        pass_b += usize::from(b_ok);
        pass_c += usize::from(c_ok);
        pass_unk += usize::from(unk_ok);
        if !b_ok || !c_ok {
            println!(
                "  MISS seed {seed}: CaseB(sig={} g32={g32:.3} g512={g512:.3} t={:.2} ok={b_ok}) CaseC(sig={} g512={gd512:.3} ok={c_ok})",
                st.significant, st.t_stat, sd.significant
            );
        }
    }

    let ok = pass_b >= 19 && pass_c >= 22 && pass_unk == N_SEEDS;
    let nf = N_SEEDS as f64;
    println!(
        "S81-D RESULT: CaseB={pass_b}/{N_SEEDS} (need >=19, g32={:.4}, g128={:.4}, g256={:.4}, g512={:.4}) | CaseC={pass_c}/{N_SEEDS} (need >=22, g512={:.4}) | Unknown={pass_unk}/{N_SEEDS} (need 24) => {}",
        sb32 / nf,
        sb128 / nf,
        sb256 / nf,
        sb512 / nf,
        sc512 / nf,
        pf(ok)
    );
    ok
}
