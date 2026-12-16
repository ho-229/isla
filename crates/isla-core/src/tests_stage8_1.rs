//! Stage 8.1 pre-freeze dev-seed verification tests (`9300..=9399`, strictly disjoint from
//! Stage 8.0 dev `9400..=9499` and Stage 8.1 confirmatory `28500..=28523`).

use crate::expr::next_u32;
use crate::{
    EquivState, LearningValueProbe, ModeGraph, ModeRule, RelationAgent, RelationConfig, TransKey,
};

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

#[test]
fn stage8_1_s81a_m4c_cold_and_boundaries_dev() {
    let (mut pass_cold, mut pass_noise, mut pass_xor3) = (0usize, 0usize, 0usize);
    for seed in 9300..=9311u64 {
        let mut rng = seed ^ 0x81a0;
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

        // 1. M4c-cold: zero curriculum, direct 2600-episode closed-loop M4c.
        let mut ag = RelationAgent::new(RelationConfig::binary(3, 3, 2, seed));
        let (mut ep_mode, mut ep_latch, mut ep_concept) = (None, None, None);
        for ep in 0..2600usize {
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
            if ep_mode.is_none() && ag.n_modes() >= 2 {
                ep_mode = Some(ep);
            }
            if ep_latch.is_none() && ag.latched_slots() >= 1 {
                ep_latch = Some(ep);
            }
            if ep_concept.is_none() && !ag.concept_infos().is_empty() {
                ep_concept = Some(ep);
            }
        }
        let (mut ok0, mut ok1, mut oo_ok, mut sf, mut mf) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for ep in 0..200usize {
            let tq = (ep & 1) as u8;
            let (c, x) = (unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0));
            let eval_one =
                |ag: &RelationAgent, cv: f64, xv: f64, mbit: u8, r: &mut u64| -> Option<u16> {
                    let mut p = ag.clone();
                    p.reset_runtime();
                    let _ = p.step_frozen(&mk_cont(cv, r), &mk_disc(true, false, r), None, None);
                    let _ =
                        p.step_frozen(&mk_cont(0.0, r), &mk_disc(false, mbit == 1, r), None, None);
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
                sf += 1;
            }
            if a.is_some() && a_mf.is_some() && a != a_mf {
                mf += 1;
            }
            let (co, xo) = (
                unif_f64(&mut rng, -25.0, 25.0),
                unif_f64(&mut rng, -25.0, 25.0),
            );
            let ao = eval_one(&ag, co, xo, tq, &mut rng);
            oo_ok += usize::from(ao == Some(u16::from((xo > co) ^ (tq == 1))));
        }
        let (a0, a1, aoo, sfr, mfr) = (
            ok0 as f64 / 100.0,
            ok1 as f64 / 100.0,
            oo_ok as f64 / 200.0,
            sf as f64 / 200.0,
            mf as f64 / 200.0,
        );
        let cold_ok = a0 >= 0.90
            && a1 >= 0.90
            && aoo >= 0.90
            && sfr >= 0.85
            && mfr >= 0.95
            && ag.n_modes() == 2
            && ag.latched_slots() >= 1;
        pass_cold += usize::from(cold_ok);

        // 2. White noise negative control (1000 steps).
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

        // 3. Honest discrete 3-XOR boundary (a* = d0 ^ d1 ^ q_hidden, no continuous gradient).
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
        let xor_solved = (xok as f64 / 200.0) >= 0.85;
        pass_xor3 += usize::from(xor_solved);
        eprintln!(
            "[S81-A dev {seed}] cold(q0={a0:.3} q1={a1:.3} oo={aoo:.3} sf={sfr:.3} mf={mfr:.3} ep_m={ep_mode:?} ep_l={ep_latch:?} ep_c={ep_concept:?} ok={cold_ok}) noise={noise_ok} xor3={:.3}",
            xok as f64 / 200.0
        );
    }
    eprintln!("[S81-A dev SUMMARY] cold={pass_cold}/12 noise={pass_noise}/12 xor3={pass_xor3}/12");
    assert!(pass_cold >= 9, "S81-A dev cold {pass_cold}/12 < 9/12");
    assert!(pass_noise >= 11, "S81-A dev noise {pass_noise}/12 < 11/12");
    assert!(
        pass_xor3 <= 1,
        "S81-A dev discrete 3-XOR boundary unexpected pass {pass_xor3}/12"
    );
}

#[test]
fn stage8_1_s81b_cont_equivalence_and_collapse_dev() {
    let (mut pass_opp, mut pass_col, mut off_col) = (0usize, 0usize, 0usize);
    for seed in 9312..=9323u64 {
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

        // 1. Opposite continuous slopes with identical 0.50 marginal reward per mode & action.
        let mut ag = RelationAgent::new(RelationConfig::binary(2, 2, 2, seed));
        let mut ag_off = RelationAgent::new(RelationConfig {
            enable_bisim: false,
            ..RelationConfig::binary(2, 2, 2, seed)
        });
        let mut q = 0u8;
        let (mut pa, mut pr, mut pao, mut pro) = (None, 0.0, None, 0.0);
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
        let mut ok0 = 0usize;
        let mut ok1 = 0usize;
        let mut p = ag.clone();
        let mut pq = q;
        for _ in 0..200 {
            let tog = (next_u32(&mut rng) & 1) == 1;
            if tog {
                pq ^= 1;
            }
            let x = unif_f64(&mut rng, -5.0, 5.0);
            let a = p.select_action_frozen(&mk_cont(x, &mut rng), &mk_disc(tog, &mut rng), None);
            let a_star = u16::from((x > 0.0) ^ (pq == 1));
            if pq == 0 {
                ok0 += usize::from(a == Some(a_star));
            } else {
                ok1 += usize::from(a == Some(a_star));
            }
        }
        let opp_acc = (ok0 + ok1) as f64 / 200.0;
        let opp_ok = ag.n_modes() == 2
            && ag.stats().bisim_merged == 0
            && matches!(eq_state, EquivState::Distinguishable { .. })
            && opp_acc >= 0.90;
        pass_opp += usize::from(opp_ok);

        // 2. Redundancy collapse after task turns mode-independent fair coin (`bisim_on` vs `bisim_off`).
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
        eprintln!(
            "[S81-B dev {seed}] opp(modes={} merged={} acc={opp_acc:.3} ok={opp_ok}) col(on={} off={} eq={:?} c0={:?} c1={:?} ok={col_ok})",
            ag.n_modes(),
            ag.stats().bisim_merged,
            ag_on.n_modes(),
            ag_off.n_modes(),
            if ag_on.n_modes() >= 2 {
                Some(ag_on.classify_pair(0, 1))
            } else {
                None
            },
            ag_on.active_concept_of_mode(0),
            ag_on.active_concept_of_mode(1),
        );
    }
    eprintln!("[S81-B dev SUMMARY] opp={pass_opp}/12 col={pass_col}/12 bisim_off_col={off_col}/12");
    assert!(pass_opp >= 10, "S81-B dev opp {pass_opp}/12 < 10/12");
    assert!(pass_col >= 9, "S81-B dev col {pass_col}/12 < 9/12");
    assert!(off_col <= 1, "S81-B dev bisim_off collapsed {off_col}/12");
}

#[test]
fn stage8_1_s81c_cold_coexistence_and_evolution_dev() {
    let (mut pass_c2, mut pass_ev) = (0usize, 0usize);
    for seed in 9324..=9335u64 {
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

        // 1. C2-cold: cold interleaved multi-relation coexistence from step 0 (2600 steps).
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
        let (mut c0, mut c1) = (0usize, 0usize);
        for _ in 0..100 {
            let x = [
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
                unif_f64(&mut rng, -5.0, 5.0),
            ];
            let a0 = ag
                .clone()
                .select_action_frozen(&x, &mk_disc(0, &mut rng), None);
            let a1 = ag
                .clone()
                .select_action_frozen(&x, &mk_disc(1, &mut rng), None);
            c0 += usize::from(a0 == Some(u16::from(x[0] > 0.0)));
            c1 += usize::from(a1 == Some(u16::from(x[1] > 0.0)));
        }
        let c2_ok = c0 >= 90 && c1 >= 90 && ag.n_modes() == 2 && ag.concept_infos().len() >= 2;
        pass_c2 += usize::from(c2_ok);

        // 2. Version-immutable evolution (v1: x0 > 0, v2: x0 > 2.5) with continuous-visibility split.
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
        let evolved = ev.concept_infos().iter().any(|c| c.parent.is_some());
        let ev_ok = (r0 as f64 / 150.0) >= 0.92
            && (r1 as f64 / 150.0) >= 0.90
            && (s0 as f64 / 100.0) >= 0.90
            && (s1 as f64 / 100.0) >= 0.85
            && (cf as f64 / 100.0) >= 0.85
            && evolved
            && ev.n_modes() == 2
            && ev.concept_infos().len() >= 2;
        pass_ev += usize::from(ev_ok);
        eprintln!(
            "[S81-C dev {seed}] C2(c0={:.2} c1={:.2} ok={c2_ok}) Evol(r0={:.2} r1={:.2} s0={:.2} s1={:.2} ev={evolved} modes={} ok={ev_ok})",
            c0 as f64 / 100.0,
            c1 as f64 / 100.0,
            r0 as f64 / 150.0,
            r1 as f64 / 150.0,
            s0 as f64 / 100.0,
            s1 as f64 / 100.0,
            ev.n_modes()
        );
    }
    eprintln!("[S81-C dev SUMMARY] C2_cold={pass_c2}/12 Evol={pass_ev}/12");
    assert!(pass_c2 >= 9, "S81-C dev C2_cold {pass_c2}/12 < 9/12");
    assert!(pass_ev >= 9, "S81-C dev Evol {pass_ev}/12 < 9/12");
}

#[test]
fn stage8_1_s81d_learning_value_probe_dev() {
    let (mut pass_b, mut pass_c, mut pass_unk) = (0usize, 0usize, 0usize);
    for seed in 9336..=9347u64 {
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

        // Pure structural counterfactual probe: isolate `with_h` vs `without_h` (`enable_modes: false`)
        // while keeping all downstream mechanisms (latches, concepts, linear readouts) active.
        let base_cfg = RelationConfig {
            enable_modes: false,
            ..RelationConfig::binary(3, 3, 2, seed)
        };
        let base = RelationAgent::new(base_cfg);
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
        let b_ok = st.significant
            && st.horizon_gain[3].is_some_and(|g| g >= 0.05)
            && st.horizon_gain[3].unwrap_or(0.0) > st.horizon_gain[0].unwrap_or(0.0);
        let c_ok = !sd.significant;
        pass_b += usize::from(b_ok);
        pass_c += usize::from(c_ok);
        pass_unk += usize::from(unk_ok);
        eprintln!(
            "[S81-D dev {seed}] CaseB(sig={} g32={:?} g512={:?} t={:.2} ok={b_ok}) CaseC(sig={} g512={:?} t={:.2} ok={c_ok}) unk={unk_ok}",
            st.significant,
            st.horizon_gain[0].map(|v| (v * 1000.0).round() / 1000.0),
            st.horizon_gain[3].map(|v| (v * 1000.0).round() / 1000.0),
            st.t_stat,
            sd.significant,
            sd.horizon_gain[3].map(|v| (v * 1000.0).round() / 1000.0),
            sd.t_stat
        );
    }
    eprintln!("[S81-D dev SUMMARY] CaseB={pass_b}/12 CaseC={pass_c}/12 unk={pass_unk}/12");
    assert!(pass_b >= 10, "S81-D dev CaseB {pass_b}/12 < 10/12");
    assert!(pass_c >= 11, "S81-D dev CaseC {pass_c}/12 < 11/12");
    assert_eq!(
        pass_unk, 12,
        "S81-D dev incomplete-horizon Unknown contract"
    );
}
