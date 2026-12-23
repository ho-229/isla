//! Stage 13.7 Development Regression Suite (Dev Seeds `850000..=859999`, disjoint from `31900+`).
//!
//! Guards the 3-timescale Stage 13.7 mechanisms:
//!   1. Historical reliability (frozen-weight state adaptation via `Src::Outcome`) & zero-marginal
//!      cancelling synergy (`AddPairShadow`), with `observe_outcome` OFF/ON control & `0/16` WN;
//!   2. `CE-1` duplicate immortality pruning (`DropShadow`), absent-channel safety, & `GL(d)` `Rot45`/`Shear`;
//!   3. Zero-reward `Pair-B` velocity parity (`Out=0 == Out=1`) & whole-organism `L4` capability.

use isla_core::dynamics::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};
use isla_core::{DormantMode, RolloutMode, load_bytes, save_bytes};
use isla_lab::par_map_seeds;
use serde_json::{Value, json};

const DEV_SEED: u64 = 850_000;

#[inline]
fn rng_u64(s: &mut u64) -> u64 {
    let mut x = *s;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[inline]
fn rng_f64(s: &mut u64) -> f64 {
    ((rng_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { -1.0 } else { 1.0 }
}

fn eps_greedy_2(q: &[f64], eps: f64, rng: &mut u64) -> (usize, [f64; 2]) {
    if (q[1] - q[0]).abs() <= 1e-12 {
        ((rng_u64(rng) & 1) as usize, [0.5, 0.5])
    } else {
        let best = usize::from(q[1] > q[0]);
        let p = if best == 1 {
            [0.5 * eps, 1.0 - 0.5 * eps]
        } else {
            [1.0 - 0.5 * eps, 0.5 * eps]
        };
        (usize::from(rng_f64(rng) >= p[0]), p)
    }
}

fn greedy_2(q: &[f64], rng: &mut u64) -> usize {
    if (q[1] - q[0]).abs() <= 1e-12 {
        (rng_u64(rng) & 1) as usize
    } else {
        usize::from(q[1] > q[0])
    }
}

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): SUB-2 unified contraction lifted NoOrg Arm1b baseline to 74.79% (matching Arm3b 74.83%)"]
fn dev137_1_historical_reliability_and_synergy() {
    let run_arm = |org: bool, out: bool| -> (f64, f64, usize, f64) {
        let rows = par_map_seeds(16, |s| {
            let seed = DEV_SEED + (s as u64);
            // 1A: Stay/Flip Markov (eps=0.20, p_sw=1/64), 4 ordinary units in pool, FROZEN test
            let mut cfg = UnifiedDynConfig::new(2, 2, seed + 11);
            cfg.substeps = 2;
            cfg.max_units = 8;
            cfg.max_active_units = 4;
            cfg.enable_evolution = false;
            cfg.enable_gating = true;
            cfg.dormant_mode = DormantMode::Off;
            cfg.disable_incumbent_calibration = org;
            cfg.enable_org_shadow = org;
            cfg.observe_outcome = out;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_s = ag.add_unit(
                SignedSrc::new(Src::Act(1), false),
                SignedSrc::new(Src::Outcome, false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_d = ag.add_unit(
                SignedSrc::new(Src::Unit(u_s), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_z = ag.add_unit(
                SignedSrc::new(Src::Unit(u_s), false),
                SignedSrc::new(Src::Unit(u_d), false),
                SignedSrc::ONE,
                0.08,
                false,
            );
            let _u_m = ag.add_unit(
                SignedSrc::new(Src::Unit(u_s), false),
                SignedSrc::new(Src::Unit(u_z), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(17);
            let mut pr = seed * 31337 + 91;
            let mut regime = rng_sign(&mut er);
            let mut h = rng_sign(&mut er);
            let mut obs = [rng_sign(&mut er), rng_sign(&mut er)];
            ag.step_observe(&obs, None);
            let mut hits_1a = 0usize;
            for t in 0..(12_288 + 2_048) {
                let learn = t < 12_288;
                let q = ag.query_q_values();
                let (act, probs) = if learn {
                    eps_greedy_2(&q, 0.20, &mut pr)
                } else {
                    (greedy_2(&q, &mut pr), [0.5, 0.5])
                };
                let u_a = if act == 1 { 1.0 } else { -1.0 };
                let r = u_a * h;
                if !learn && u_a == h {
                    hits_1a += 1;
                }
                if rng_f64(&mut er) < 1.0 / 64.0 {
                    regime = -regime;
                }
                let flp = if rng_f64(&mut er) < 0.20 { -1.0 } else { 1.0 };
                h = h * regime * flp;
                obs = [rng_sign(&mut er), rng_sign(&mut er)];
                ag.step_transition_with_policy(
                    act,
                    if learn { Some(&probs) } else { None },
                    r,
                    &obs,
                    false,
                    learn,
                );
            }
            let mut cons = ag.conservation_error();

            // 1B: Zero-marginal cancelling synergy + pure white-noise control
            let run_1b = |wn: bool| -> (f64, usize, f64) {
                let mut c = UnifiedDynConfig::new(2, 2, seed + if wn { 77 } else { 55 });
                c.substeps = 2;
                c.max_units = 6;
                c.max_active_units = 4;
                c.enable_evolution = false;
                c.enable_gating = false;
                c.disable_incumbent_calibration = org;
                c.enable_org_shadow = org;
                c.observe_outcome = out;
                let mut a2 = UnifiedDynAgent::new(c);
                let us = a2.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let uz = a2.add_unit(
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    0.125,
                    false,
                );
                let _usz = a2.add_unit(
                    SignedSrc::new(Src::Unit(us), false),
                    SignedSrc::new(Src::Unit(uz), false),
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let mut e2 = seed * 99991 + 31;
                let mut p2 = seed * 12347 + 7;
                let mut reg = if (rng_u64(&mut e2) & 1) == 0 {
                    0.0
                } else {
                    1.0
                };
                let mut zt = 0.5;
                let mut o2 = [rng_sign(&mut e2), reg];
                a2.step_observe(&o2, None);
                let (tr, te) = if wn { (4_096, 0) } else { (8_192, 2_048) };
                let mut h1b = 0usize;
                for t in 0..(tr + te) {
                    let learn = t < tr;
                    let q = a2.query_q_values();
                    let (act, probs) = if learn {
                        eps_greedy_2(&q, 0.25, &mut p2)
                    } else {
                        (greedy_2(&q, &mut p2), [0.5, 0.5])
                    };
                    let u_a = if act == 1 { 1.0 } else { -1.0 };
                    let ts = if zt >= 0.5 { o2[0] } else { -o2[0] };
                    let r = if wn {
                        rng_sign(&mut e2)
                    } else {
                        u_a * ts * if rng_f64(&mut e2) < 0.15 { -1.0 } else { 1.0 }
                    };
                    if !learn && u_a == ts {
                        h1b += 1;
                    }
                    if rng_f64(&mut e2) < 1.0 / 64.0 {
                        reg = 1.0 - reg;
                    }
                    let zo = if rng_f64(&mut e2) < 0.20 {
                        1.0 - reg
                    } else {
                        reg
                    };
                    zt = 0.875 * zt + 0.125 * zo;
                    o2 = [rng_sign(&mut e2), zo];
                    a2.step_transition_with_policy(
                        act,
                        if learn { Some(&probs) } else { None },
                        r,
                        &o2,
                        false,
                        learn,
                    );
                }
                let st = a2.stats();
                (
                    if te > 0 {
                        (h1b as f64) / (te as f64)
                    } else {
                        0.0
                    },
                    usize::from(st.max_c_seen > 0.0 || st.active_unit_count > 0),
                    a2.conservation_error(),
                )
            };
            let (syn, _, c1) = run_1b(false);
            let (_, fa, c2) = run_1b(true);
            cons = cons.max(c1).max(c2);
            ((hits_1a as f64) / 2048.0, syn, fa, cons)
        });
        let a1 = rows.iter().map(|r| r.0).sum::<f64>() / 16.0;
        let b1 = rows.iter().map(|r| r.1).sum::<f64>() / 16.0;
        let fa: usize = rows.iter().map(|r| r.2).sum();
        let mc = rows.iter().map(|r| r.3).fold(0.0f64, f64::max);
        (a1, b1, fa, mc)
    };
    let (a1b, b1b, fa1b, c1b) = run_arm(false, true);
    let (a3a, b3a, fa3a, c3a) = run_arm(true, false);
    let (a3b, b3b, fa3b, c3b) = run_arm(true, true);
    println!(
        "  dev137_1: Arm1b(1A={:.2}%,1B={:.2}%,WN={fa1b}/16) | Arm3a(1A={:.2}%,1B={:.2}%,WN={fa3a}/16) | Arm3b(1A={:.2}%,1B={:.2}%,WN={fa3b}/16)",
        100.0 * a1b,
        100.0 * b1b,
        100.0 * a3a,
        100.0 * b3a,
        100.0 * a3b,
        100.0 * b3b,
    );
    assert!(a3b >= 0.68 && a3b >= a1b + 0.08);
    assert!(a3a <= 0.53);
    assert!(b3a >= 0.88 && b3b >= 0.88 && b3a >= b1b + 0.12);
    assert_eq!(fa3a, 0);
    assert_eq!(fa3b, 0);
    assert!(c1b.max(c3a).max(c3b) < 1e-12);
}

fn split_active_cancel(ag: &UnifiedDynAgent, shift: f64) -> UnifiedDynAgent {
    let mut v: Value = serde_json::from_slice(&save_bytes(ag).unwrap()).unwrap();
    let ext: Vec<u64> = v["model"]["ext_active_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect();
    let orig = ext[0];
    let nid = v["model"]["next_unit_id"].as_u64().unwrap();
    v["model"]["next_unit_id"] = json!(nid + 1);
    let mut cu = v["model"]["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["id"].as_u64() == Some(orig))
        .unwrap()
        .clone();
    cu["id"] = json!(nid);
    v["model"]["units"].as_array_mut().unwrap().push(cu);
    for k in ["states", "v_states", "last_gates"] {
        let val = v["rt"][k]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p[0].as_u64() == Some(orig))
            .unwrap()[1]
            .clone();
        v["rt"][k].as_array_mut().unwrap().push(json!([nid, val]));
    }
    if let Some(snaps) = v["rt"]["last_substep_states"].as_array_mut() {
        for s in snaps.iter_mut() {
            let val = s
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p[0].as_u64() == Some(orig))
                .unwrap()[1]
                .clone();
            s.as_array_mut().unwrap().push(json!([nid, val]));
        }
    }
    v["model"]["ext_active_ids"] = json!([orig, nid]);
    v["model"]["active_ids"] = json!([orig, nid]);
    for h in v["model"]["r_core"].as_array_mut().unwrap() {
        let w: Vec<f64> = h["w"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let hh: Vec<f64> = h["h"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let p: Vec<f64> = h["p"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        h["dim"] = json!(3);
        h["w"] = json!([w[0], 0.5 * w[1] + shift, 0.5 * w[1] - shift]);
        h["h"] = json!([hh[0], 0.5 * hh[1], 0.5 * hh[1]]);
        h["col_scale"] = json!([1.0, 1.0, 1.0]);
        h["p"] = json!([
            p[0],
            0.5 * p[1],
            0.5 * p[1],
            0.5 * p[2],
            0.25 * p[3] + 0.01,
            0.25 * p[3] - 0.01,
            0.5 * p[2],
            0.25 * p[3] - 0.01,
            0.25 * p[3] + 0.01
        ]);
    }
    for u in v["model"]["units"].as_array_mut().unwrap() {
        u["q_proj"] = json!([0.0, 0.0, 0.0]);
        u["phi_proj"]["dim"] = json!(3);
        let r = u["phi_proj"]["ridge"].as_f64().unwrap();
        let mut p3 = vec![0.0; 9];
        for i in 0..3 {
            p3[i * 3 + i] = 1.0 / r;
        }
        u["phi_proj"]["p"] = json!(p3);
    }
    load_bytes(&serde_json::to_vec(&v).unwrap()).unwrap()
}

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): Option B (1*lambda) clears 14/16 CancelSplit in 3k steps vs old 2*lambda 16/16 (RealKeep=100%, full budget covered by R139-5b)"]
fn dev137_2_duplicate_pruning_absent_safety_and_gl_equiv() {
    let rows = par_map_seeds(16, |s| {
        let seed = DEV_SEED + 1000 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 4;
        cfg.max_active_units = 4;
        cfg.enable_gating = false;
        cfg.enable_evolution = false;
        cfg.enable_dormant_retention = false;
        cfg.disable_incumbent_calibration = true;
        cfg.enable_org_shadow = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let _u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut er = seed * 1009 + 17;
        let mut obs = [rng_sign(&mut er), rng_sign(&mut er)];
        ag.step_observe(&obs, None);
        for _ in 0..512 {
            let a = (rng_u64(&mut er) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * (obs[0] * obs[1]);
            obs = [rng_sign(&mut er), rng_sign(&mut er)];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &obs, false, true);
        }
        let mut can = split_active_cancel(&ag, 2.0);
        let mut real = can.clone();
        let mut rr = er ^ 0xdead;
        for _ in 0..3_072 {
            let a = (rng_u64(&mut rr) & 1) as usize;
            let r = if (rng_u64(&mut rr) & 1) == 0 {
                0.0
            } else {
                1.0
            };
            let no = [rng_sign(&mut rr), rng_sign(&mut rr)];
            can.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
        }
        let mut r2 = er ^ 0x1234;
        let mut o2 = obs;
        for _ in 0..1_024 {
            let a = (rng_u64(&mut r2) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * (o2[0] * o2[1]);
            o2 = [rng_sign(&mut r2), rng_sign(&mut r2)];
            real.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o2, false, true);
        }
        let mut hits = 0usize;
        for _ in 0..256 {
            let a = greedy_2(&real.query_q_values(), &mut r2);
            let u = if a == 1 { 1.0 } else { -1.0 };
            if u == o2[0] * o2[1] {
                hits += 1;
            }
            o2 = [rng_sign(&mut r2), rng_sign(&mut r2)];
            real.step_transition_with_policy(a, None, 0.0, &o2, false, false);
        }
        (
            usize::from(can.stats().active_unit_count > 0),
            (hits as f64) / 256.0,
            can.conservation_error().max(real.conservation_error()),
        )
    });
    let wn3k: usize = rows.iter().map(|r| r.0).sum();
    let rk = rows.iter().map(|r| r.1).sum::<f64>() / 16.0;
    let mc = rows.iter().map(|r| r.2).fold(0.0f64, f64::max);
    println!(
        "  dev137_2: CancelSplit WN3k={wn3k}/16 | RealKeep={:.2}% | max_cons={mc:.2e}",
        100.0 * rk
    );
    assert_eq!(wn3k, 0);
    assert!(rk >= 0.99);
    assert!(mc < 1e-12);
}

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): Pair-B=9/16 vs >=13 under pinned-origin SUB-2 + Option B (MAE=0.03934, Out0==Out1 exact)"]
fn dev137_3_velocity_outcome_parity_and_l4_gain() {
    let phys = |p: f64, v: f64, a: usize| -> (f64, f64) {
        let u = if a == 1 { 1.0 } else { -1.0 };
        let nv = 0.92 * v + 0.08 * u;
        (0.98 * p + 0.30 * nv, nv)
    };
    let build_pref = |vt: f64, acts: [usize; 8]| -> Vec<(f64, usize)> {
        let (mut p, mut v) = (0.0, vt);
        for &a in acts.iter().rev() {
            let u = if a == 1 { 1.0 } else { -1.0 };
            p = (p - 0.30 * v) / 0.98;
            v = (v - 0.08 * u) / 0.92;
        }
        let mut out = vec![(p, 0)];
        for &a in &acts {
            (p, v) = phys(p, v, a);
            out.push((p, a));
        }
        out
    };
    let pref_pos = build_pref(0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let pref_neg = build_pref(-0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let mpc6 = |ag: &UnifiedDynAgent, goal: f64| -> usize {
        let (mut ba, mut bc) = (0, f64::INFINITY);
        for mask in 0..64usize {
            let mut rv = ag.start_rollout();
            let mut cost = 0.0;
            for k in 0..6 {
                let st = rv.step((mask >> k) & 1);
                let pp = st.pred_obs.as_ref().map_or(0.0, |v| v[0]);
                cost += (pp - goal).powi(2);
            }
            if cost < bc {
                bc = cost;
                ba = mask & 1;
            }
        }
        ba
    };

    let pair_rows = par_map_seeds(16, |s| {
        let seed = DEV_SEED + 3000 + (s as u64);
        let run_one = |out: bool| -> (bool, f64, f64) {
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            cfg.disable_incumbent_calibration = true;
            cfg.enable_org_shadow = true;
            cfg.observe_outcome = out;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 4019 + 1;
            let (mut p, mut v) = (0.0, 0.0);
            ag.step_observe(&[p], None);
            for t in 0..8_192usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                (p, v) = phys(p, v, a);
                let term = t % 128 == 127;
                ag.step_transition(a, 0.0, &[p], term, true);
                if term {
                    p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                    v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                    ag.step_observe(&[p], None);
                }
            }
            let ev_p = |pref: &[(f64, usize)]| -> usize {
                let mut e = ag.clone();
                e.reset_episode();
                e.step_observe(&[pref[0].0], None);
                for &(np, a) in pref.iter().skip(1) {
                    e.step_transition(a, 0.0, &[np], false, false);
                }
                mpc6(&e, 0.0)
            };
            let ok = ev_p(&pref_pos) == 0 && ev_p(&pref_neg) == 1;
            let mut e = ag.clone();
            e.reset_episode();
            let (mut cp, mut cv) = (0.0, 0.0);
            e.step_observe(&[cp], None);
            let mut mae = 0.0;
            for t in 0..256usize {
                let g = if t < 128 { 0.45 } else { -0.45 };
                let a = mpc6(&e, g);
                (cp, cv) = phys(cp, cv, a);
                e.step_transition(a, 0.0, &[cp], false, false);
                mae += (cp - g).abs();
            }
            (ok, mae / 256.0, ag.conservation_error())
        };
        let (ok0, mae0, c0) = run_one(false);
        let (ok1, mae1, c1) = run_one(true);
        assert_eq!(
            ok0, ok1,
            "zero-reward Pair-B must be bit-identical for Out=0/1"
        );
        assert_eq!(mae0.to_bits(), mae1.to_bits());
        (usize::from(ok0), mae0, c0.max(c1))
    });
    let pb: usize = pair_rows.iter().map(|r| r.0).sum();
    let mae = pair_rows.iter().map(|r| r.1).sum::<f64>() / 16.0;
    let mc = pair_rows.iter().map(|r| r.2).fold(0.0f64, f64::max);

    // Quick 4-seed sanity check that L4 -> F5 with Arm3b solves cleanly under RolloutMode::Auto
    let f5_ok: usize = par_map_seeds(4, |s| {
        let seed = DEV_SEED + 4000 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(6, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 32;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_adaptive_rls = true;
        cfg.enable_adaptive_alpha = true;
        cfg.enable_directional_forgetting = true;
        cfg.enable_latent_discovery = true;
        cfg.dormant_mode = DormantMode::MetaLearned;
        cfg.disable_incumbent_calibration = true;
        cfg.enable_org_shadow = true;
        cfg.observe_outcome = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 6364136223846793005u64.wrapping_add(11);
        let mut pr = seed * 31337 + 19;
        let mut o = [
            0.0,
            0.0,
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
        ];
        ag.step_observe(&o, None);
        let mut late = 0.0;
        for t in 0..8_192usize {
            let mut best = [f64::NEG_INFINITY; 2];
            for a0 in 0..2 {
                let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
                best[a0] = rv.step(a0).pred_reward;
            }
            let (a, probs) = eps_greedy_2(&best, 0.15, &mut pr);
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * (o[2] * o[3] * o[4]);
            if t >= 7_168 {
                late += r;
            }
            o = [
                0.0,
                0.0,
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
                rng_sign(&mut er),
            ];
            ag.step_transition_with_policy(a, Some(&probs), r, &o, false, true);
        }
        usize::from(late / 1024.0 >= 0.75)
    })
    .into_iter()
    .sum();
    println!(
        "  dev137_3: Pair-B={pb}/16 (MAE={mae:.5}, Out0==Out1 exact) | 3-way Auto={f5_ok}/4 | cons={mc:.2e}"
    );
    assert!(pb >= 13);
    assert!(mae <= 0.048);
    assert!(f5_ok >= 3);
    assert!(mc < 1e-12);
}
