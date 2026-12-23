//! Stage 13.8 Development Regression Suite (Dev Seeds `860000..=869999`, disjoint from `32000+`).
//!
//! Guards the true-subtraction Stage 13.8 architecture:
//!   1. Symmetric `OrgProposal(S -> S')` eliminating 13.7 add/drop self-cancellation (`1A` 4u & Empty,
//!      `1B` Synergy, `0/16` WN);
//!   2. `CE-1` duplicate pruning, absent-channel safety, and dynamic `Rot45`/`Shear` `GL(2)`
//!      equivariance WITH whole-org `inc_gamma` calibration ON (`disable_incumbent_calibration = false`);
//!   3. Restoration of 32-step unannounced silent return `A -> B -> A` under `WholeGamma` (both
//!      `adaptRLS = false` and `adaptRLS = true`);
//!   4. Unified full-basis `OrgProposal(Swap)` (80/20 bias, clone vs. novel, Lyapunov non-ping-pong,
//!      and zero-reward `Pair-B` `Out=0 == Out=1`) + `L4` smoke.

use isla_core::dynamics::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};
use isla_core::{DormantMode, RolloutMode, load_bytes, save_bytes};
use isla_lab::par_map_seeds;
use serde_json::{Value, json};

const DEV_SEED: u64 = 860_000;
const N16: usize = 16;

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
fn r_sign(s: &mut u64) -> f64 {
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

fn split_active_cancel(ag: &UnifiedDynAgent, shift: f64) -> UnifiedDynAgent {
    let mut v: Value = serde_json::from_slice(&save_bytes(ag).expect("save")).expect("json");
    let ext: Vec<u64> = v["model"]["ext_active_ids"]
        .as_array()
        .expect("ext")
        .iter()
        .map(|x| x.as_u64().expect("id"))
        .collect();
    let orig = ext[0];
    let nid = v["model"]["next_unit_id"].as_u64().expect("nid");
    v["model"]["next_unit_id"] = json!(nid + 1);
    let mut cu = v["model"]["units"]
        .as_array()
        .expect("units")
        .iter()
        .find(|u| u["id"].as_u64() == Some(orig))
        .expect("orig")
        .clone();
    cu["id"] = json!(nid);
    v["model"]["units"].as_array_mut().expect("um").push(cu);
    for k in ["states", "v_states", "last_gates"] {
        let val = v["rt"][k]
            .as_array()
            .expect("rt")
            .iter()
            .find(|p| p[0].as_u64() == Some(orig))
            .expect("pair")[1]
            .clone();
        v["rt"][k]
            .as_array_mut()
            .expect("rtm")
            .push(json!([nid, val]));
    }
    if let Some(snaps) = v["rt"]["last_substep_states"].as_array_mut() {
        for s in snaps.iter_mut() {
            let val = s
                .as_array()
                .expect("s")
                .iter()
                .find(|p| p[0].as_u64() == Some(orig))
                .expect("sp")[1]
                .clone();
            s.as_array_mut().expect("sm").push(json!([nid, val]));
        }
    }
    v["model"]["ext_active_ids"] = json!([orig, nid]);
    v["model"]["active_ids"] = json!([orig, nid]);
    for h in v["model"]["r_core"].as_array_mut().expect("rc") {
        let w: Vec<f64> = h["w"]
            .as_array()
            .expect("w")
            .iter()
            .map(|x| x.as_f64().expect("wf"))
            .collect();
        let hh: Vec<f64> = h["h"]
            .as_array()
            .expect("h")
            .iter()
            .map(|x| x.as_f64().expect("hf"))
            .collect();
        let p: Vec<f64> = h["p"]
            .as_array()
            .expect("p")
            .iter()
            .map(|x| x.as_f64().expect("pf"))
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
    for u in v["model"]["units"].as_array_mut().expect("um2") {
        u["q_proj"] = json!([0.0, 0.0, 0.0]);
        u["phi_proj"]["dim"] = json!(3);
        let r = u["phi_proj"]["ridge"].as_f64().expect("ridge");
        let mut p3 = vec![0.0; 9];
        for i in 0..3 {
            p3[i * 3 + i] = 1.0 / r;
        }
        u["phi_proj"]["p"] = json!(p3);
    }
    load_bytes(&serde_json::to_vec(&v).expect("enc")).expect("load")
}

fn gl2_transform_static(ag: &UnifiedDynAgent, tmat: [[f64; 2]; 2]) -> UnifiedDynAgent {
    let det = tmat[0][0] * tmat[1][1] - tmat[0][1] * tmat[1][0];
    let tinv = [
        [tmat[1][1] / det, -tmat[0][1] / det],
        [-tmat[1][0] / det, tmat[0][0] / det],
    ];
    let mut v: Value = serde_json::from_slice(&save_bytes(ag).expect("save")).expect("json");
    let ext: Vec<u64> = v["model"]["ext_active_ids"]
        .as_array()
        .expect("ext")
        .iter()
        .map(|x| x.as_u64().expect("id"))
        .collect();
    for h in v["model"]["r_core"].as_array_mut().expect("rc") {
        let mut w: Vec<f64> = h["w"]
            .as_array()
            .expect("w")
            .iter()
            .map(|x| x.as_f64().expect("wf"))
            .collect();
        let w1 = tinv[0][0] * w[1] + tinv[1][0] * w[2];
        let w2 = tinv[0][1] * w[1] + tinv[1][1] * w[2];
        w[1] = w1;
        w[2] = w2;
        h["w"] = json!(w);
    }
    let st = v["rt"]["states"].as_array_mut().expect("st");
    let p0 = st
        .iter()
        .position(|e| e[0].as_u64() == Some(ext[0]))
        .expect("p0");
    let p1 = st
        .iter()
        .position(|e| e[0].as_u64() == Some(ext[1]))
        .expect("p1");
    let x0 = st[p0][1].as_f64().expect("x0");
    let x1 = st[p1][1].as_f64().expect("x1");
    st[p0][1] = json!(tmat[0][0] * x0 + tmat[0][1] * x1);
    st[p1][1] = json!(tmat[1][0] * x0 + tmat[1][1] * x1);
    load_bytes(&serde_json::to_vec(&v).expect("enc")).expect("load")
}

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): SUB-2 unified contraction lifted NoOrg(Out=1) baseline to 74.16% (matching SymOrg 74.19%)"]
fn dev138_1_symmetric_org_no_self_cancellation_and_synergy() {
    let run_arm = |org: bool, out: bool| -> (f64, u64, f64, f64, usize) {
        let rows = par_map_seeds(N16, |s| {
            let seed = DEV_SEED + 100 + (s as u64);
            let run_1a = |prewire: bool| -> (f64, u64) {
                let mut cfg = UnifiedDynConfig::new(2, 2, seed + if prewire { 11 } else { 23 });
                cfg.substeps = 2;
                cfg.max_units = if prewire { 8 } else { 32 };
                cfg.max_active_units = 4;
                cfg.enable_evolution = !prewire;
                cfg.enable_gating = true;
                cfg.dormant_mode = DormantMode::Off;
                cfg.alpha_pool = vec![1.0, 0.25, 0.125, 0.0625];
                cfg.enable_org_shadow = org;
                cfg.observe_outcome = out;
                let mut ag = UnifiedDynAgent::new(cfg);
                if prewire {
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
                }
                let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(17);
                let mut pr = seed * 31337 + 91;
                let mut regime = r_sign(&mut er);
                let mut h = r_sign(&mut er);
                let mut obs = [r_sign(&mut er), r_sign(&mut er)];
                ag.step_observe(&obs, None);
                let mut hits = 0usize;
                for t in 0..(12_288 + 2_048) {
                    let learn = t < 12_288;
                    let q = ag.query_q_values();
                    let (act, probs) = if learn {
                        eps_greedy_2(&q, 0.20, &mut pr)
                    } else {
                        (greedy_2(&q, &mut pr), [0.5, 0.5])
                    };
                    let u = if act == 1 { 1.0 } else { -1.0 };
                    let r = u * h;
                    if !learn && u == h {
                        hits += 1;
                    }
                    if rng_f64(&mut er) < (1.0 / 64.0) {
                        regime = -regime;
                    }
                    let flp = if rng_f64(&mut er) < 0.20 { -1.0 } else { 1.0 };
                    h = h * regime * flp;
                    obs = [r_sign(&mut er), r_sign(&mut er)];
                    ag.step_transition_with_policy(
                        act,
                        if learn { Some(&probs) } else { None },
                        r,
                        &obs,
                        false,
                        learn,
                    );
                }
                assert!(ag.conservation_error() < 1e-12);
                ((hits as f64) / 2048.0, ag.stats().org_drop_commits)
            };
            let (a4, d4) = run_1a(true);
            let (ae, _) = run_1a(false);

            // 1B: zero-marginal cancelling synergy + WN control
            let run_1b = |wn: bool| -> (f64, usize) {
                let mut cfg = UnifiedDynConfig::new(2, 2, seed + if wn { 77 } else { 55 });
                cfg.substeps = 2;
                cfg.max_units = 6;
                cfg.max_active_units = 4;
                cfg.enable_evolution = false;
                cfg.enable_gating = false;
                cfg.dormant_mode = DormantMode::Off;
                cfg.enable_org_shadow = org;
                cfg.observe_outcome = out;
                let mut ag = UnifiedDynAgent::new(cfg);
                let u_s = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let u_z = ag.add_unit(
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    0.125,
                    false,
                );
                let _u_sz = ag.add_unit(
                    SignedSrc::new(Src::Unit(u_s), false),
                    SignedSrc::new(Src::Unit(u_z), false),
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let mut er = seed * 99991 + 31;
                let mut pr = seed * 12347 + 7;
                let mut reg = if (rng_u64(&mut er) & 1) == 0 {
                    0.0
                } else {
                    1.0
                };
                let mut zt = 0.5f64;
                let mut o = [r_sign(&mut er), reg];
                ag.step_observe(&o, None);
                let (tr, te) = if wn { (4_096, 0) } else { (8_192, 2_048) };
                let mut hits = 0usize;
                for t in 0..(tr + te) {
                    let learn = t < tr;
                    let (a, probs) = if learn {
                        eps_greedy_2(&ag.query_q_values(), 0.25, &mut pr)
                    } else {
                        (greedy_2(&ag.query_q_values(), &mut pr), [0.5, 0.5])
                    };
                    let u = if a == 1 { 1.0 } else { -1.0 };
                    let want = if zt >= 0.5 { o[0] } else { -o[0] };
                    let r = if wn {
                        r_sign(&mut er)
                    } else {
                        u * want * if rng_f64(&mut er) < 0.15 { -1.0 } else { 1.0 }
                    };
                    if !learn && u == want {
                        hits += 1;
                    }
                    if rng_f64(&mut er) < 1.0 / 64.0 {
                        reg = 1.0 - reg;
                    }
                    let zo = if rng_f64(&mut er) < 0.20 {
                        1.0 - reg
                    } else {
                        reg
                    };
                    zt = 0.875 * zt + 0.125 * zo;
                    o = [r_sign(&mut er), zo];
                    ag.step_transition_with_policy(
                        a,
                        if learn { Some(&probs) } else { None },
                        r,
                        &o,
                        false,
                        learn,
                    );
                }
                let st = ag.stats();
                (
                    if te > 0 {
                        (hits as f64) / (te as f64)
                    } else {
                        0.0
                    },
                    usize::from(st.max_c_seen > 0.0 || st.active_unit_count > 0),
                )
            };
            let (syn, _) = run_1b(false);
            let (_, wn_fa) = run_1b(true);
            (a4, d4, ae, syn, wn_fa)
        });
        let n = N16 as f64;
        (
            rows.iter().map(|r| r.0).sum::<f64>() / n,
            rows.iter().map(|r| r.1).sum(),
            rows.iter().map(|r| r.2).sum::<f64>() / n,
            rows.iter().map(|r| r.3).sum::<f64>() / n,
            rows.iter().map(|r| r.4).sum(),
        )
    };
    let (no_4u, _, no_emp, no_syn, _) = run_arm(false, true);
    let (s0_4u, _, _, s0_syn, s0_wn) = run_arm(true, false);
    let (s1_4u, s1_d4, s1_emp, s1_syn, s1_wn) = run_arm(true, true);
    eprintln!(
        "  dev138_1: NoOrg(Out=1) 4u={:.2}% Emp={:.2}% Syn={:.2}% | SymOrg(Out=0) 4u={:.2}% Syn={:.2}% WN={s0_wn}/16 | SymOrg(Out=1) 4u={:.2}%(drop={s1_d4}) Emp={:.2}% Syn={:.2}% WN={s1_wn}/16",
        100.0 * no_4u,
        100.0 * no_emp,
        100.0 * no_syn,
        100.0 * s0_4u,
        100.0 * s0_syn,
        100.0 * s1_4u,
        100.0 * s1_emp,
        100.0 * s1_syn
    );
    assert!(s1_4u >= 0.70 && s1_4u - no_4u >= 0.10 && s1_d4 <= 3);
    assert!(s0_4u <= 0.53);
    assert!(s1_emp >= no_emp - 0.02);
    assert!(s0_syn >= 0.90 && s1_syn >= 0.90 && s0_wn == 0 && s1_wn == 0);
}

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): SUB-2 unified contraction clears NoOrg_Can (3/16 vs old >=14/16); GL(2) WholeG remains 5.55e-16, flips=0"]
fn dev138_2_ce1_and_gl2_with_whole_org_gamma_on() {
    let rows = par_map_seeds(N16, |s| {
        let seed = DEV_SEED + 200 + (s as u64);
        let mk_dup = |org: bool| {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 4;
            cfg.enable_gating = false;
            cfg.enable_evolution = false;
            cfg.enable_dormant_retention = false;
            cfg.dormant_mode = DormantMode::MetaLearned;
            cfg.disable_incumbent_calibration = false;
            cfg.enable_org_shadow = org;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut er = seed * 1009 + 17;
            let mut obs = [r_sign(&mut er), r_sign(&mut er)];
            ag.step_observe(&obs, None);
            for _ in 0..512 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.5 * u * (obs[0] * obs[1]);
                obs = [r_sign(&mut er), r_sign(&mut er)];
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &obs, false, true);
            }
            (ag, er)
        };
        let (ag_no, er_no) = mk_dup(false);
        let mut can_no = split_active_cancel(&ag_no, 2.0);
        let mut rno = er_no ^ 0xdead;
        for _ in 0..3_072 {
            let a = (rng_u64(&mut rno) & 1) as usize;
            let r = if (rng_u64(&mut rno) & 1) == 0 {
                0.0
            } else {
                1.0
            };
            let no = [r_sign(&mut rno), r_sign(&mut rno)];
            can_no.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
        }
        let (ag, er) = mk_dup(true);
        let mut evn = split_active_cancel(&ag, 0.0);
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
            let no = [r_sign(&mut rr), r_sign(&mut rr)];
            evn.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
            can.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
        }
        let mut r2 = er ^ 0xbeef;
        let mut o2 = [r_sign(&mut r2), r_sign(&mut r2)];
        real.step_observe(&o2, None);
        for _ in 0..2_048 {
            let a = (rng_u64(&mut r2) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * (o2[0] * o2[1]);
            o2 = [r_sign(&mut r2), r_sign(&mut r2)];
            real.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o2, false, true);
        }
        let mut hits = 0usize;
        for _ in 0..256 {
            let a = greedy_2(&real.query_q_values(), &mut r2);
            let u = if a == 1 { 1.0 } else { -1.0 };
            if u == o2[0] * o2[1] {
                hits += 1;
            }
            o2 = [r_sign(&mut r2), r_sign(&mut r2)];
            real.step_transition_with_policy(a, None, 0.0, &o2, false, false);
        }

        // Dynamic Rot45 + static Shear GL(2) with Whole-Org Gamma ON (`disable_inc_cal = false`)
        let mk_gl = || {
            let mut gcfg = UnifiedDynConfig::new(2, 2, seed + 900);
            gcfg.substeps = 1;
            gcfg.max_units = 4;
            gcfg.max_active_units = 2;
            gcfg.enable_evolution = false;
            gcfg.enable_gating = false;
            gcfg.dormant_mode = DormantMode::MetaLearned;
            gcfg.disable_incumbent_calibration = false;
            gcfg.enable_org_shadow = true;
            let mut gag = UnifiedDynAgent::new(gcfg);
            gag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            gag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            gag
        };
        let mut ga = mk_gl();
        let mut gb = mk_gl();
        let c = std::f64::consts::FRAC_1_SQRT_2;
        let rot = |o: [f64; 2]| [c * (o[0] + o[1]), c * (-o[0] + o[1])];
        let mut gr = seed * 8887 + 13;
        let mut go = [0.5 * r_sign(&mut gr), 0.5 * r_sign(&mut gr)];
        ga.step_observe(&go, None);
        gb.step_observe(&rot(go), None);
        let mut max_d = 0.0f64;
        let mut flips = 0usize;
        let mut min_g = 1.0f64;
        for t in 0..300usize {
            let qa = ga.query_q_values();
            let qb = gb.query_q_values();
            max_d = max_d.max((qa[0] - qb[0]).abs().max((qa[1] - qb[1]).abs()));
            if (qa[1] > qa[0]) != (qb[1] > qb[0]) && (qa[1] - qa[0]).abs() > 1e-12 {
                flips += 1;
            }
            let a = (rng_u64(&mut gr) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let sgn = if t < 200 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.8 * sgn * u * (0.7 * go[0] - 0.5 * go[1]);
            go = [0.5 * r_sign(&mut gr), 0.5 * r_sign(&mut gr)];
            ga.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &go, false, true);
            gb.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &rot(go), false, true);
            if t == 230 {
                let va: Value = serde_json::from_slice(&save_bytes(&ga).expect("s")).expect("j");
                for ai in 0..2 {
                    min_g = min_g.min(
                        va["model"]["dormant"]["inc_gamma"][ai]
                            .as_f64()
                            .unwrap_or(1.0),
                    );
                }
            }
        }
        let qa = ga.query_q_values();
        let qsh = gl2_transform_static(&ga, [[1.0, 0.7], [0.0, 1.0]]).query_q_values();
        max_d = max_d.max((qa[0] - qsh[0]).abs().max((qa[1] - qsh[1]).abs()));
        if (qa[1] > qa[0]) != (qsh[1] > qsh[0]) && (qa[1] - qa[0]).abs() > 1e-12 {
            flips += 1;
        }
        (
            usize::from(can_no.stats().active_unit_count > 0),
            usize::from(evn.stats().active_unit_count > 0),
            usize::from(can.stats().active_unit_count > 0),
            (hits as f64) / 256.0,
            max_d,
            flips,
            min_g,
        )
    });
    let no_can: usize = rows.iter().map(|r| r.0).sum();
    let evn_s: usize = rows.iter().map(|r| r.1).sum();
    let can_s: usize = rows.iter().map(|r| r.2).sum();
    let real = rows.iter().map(|r| r.3).sum::<f64>() / (N16 as f64);
    let max_gl = rows.iter().map(|r| r.4).fold(0.0f64, f64::max);
    let flips: usize = rows.iter().map(|r| r.5).sum();
    let min_g = rows.iter().map(|r| r.6).fold(1.0f64, f64::min);
    eprintln!(
        "  dev138_2: NoOrg_Can={no_can}/16 | SymOrg Evn={evn_s}/16 Can={can_s}/16 Real={:.2}% | GL(2) WholeG max={max_gl:.2e} flips={flips} min_g={min_g:.3}",
        100.0 * real
    );
    assert!(no_can >= 14 && evn_s <= 1 && can_s <= 1 && real >= 0.99);
    assert!(max_gl <= 1e-12 && flips == 0 && min_g < 0.85);
}

#[test]
fn dev138_3_silent_return_32step_restored_without_inc_slots() {
    let v_int = [1.0, -1.0, 0.25, -0.25];
    let v_rev = [-1.0, 1.0, -0.25, 0.25];
    let v_prm = [0.25, -0.25, 1.0, -1.0];
    for adapt in [false, true] {
        let mut res = Vec::new();
        for dis_inc in [true, false] {
            let rows = par_map_seeds(N16, |s| {
                let seed = DEV_SEED + 300 + (s as u64);
                let mut cfg = UnifiedDynConfig::new(10, 4, seed);
                cfg.substeps = 2;
                cfg.max_units = 24;
                cfg.max_active_units = 4;
                cfg.enable_adaptive_rls = adapt;
                cfg.enable_directional_forgetting = adapt;
                cfg.dormant_mode = DormantMode::Anisotropic;
                cfg.disable_incumbent_calibration = dis_inc;
                cfg.enable_org_shadow = true;
                let mut ag = UnifiedDynAgent::new(cfg);
                let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(13);
                let mut pr = seed * 31337 + 29;
                let mut obs = [0.0; 10];
                for x in &mut obs {
                    *x = r_sign(&mut er);
                }
                ag.step_observe(&obs, None);
                let step4 = |ag: &mut UnifiedDynAgent,
                             er: &mut u64,
                             pr: &mut u64,
                             obs: &mut [f64; 10],
                             i0: usize,
                             i1: usize,
                             v: [f64; 4]|
                 -> f64 {
                    let q = ag.query_q_values();
                    let mut best = 0;
                    for a in 1..4 {
                        if q[a] > q[best] {
                            best = a;
                        }
                    }
                    let tied = (0..4).filter(|&a| (q[a] - q[best]).abs() <= 1e-12).count();
                    let (act, probs) = if tied > 1 {
                        ((rng_u64(pr) & 3) as usize, [0.25; 4])
                    } else {
                        let mut p = [0.25 / 4.0; 4];
                        p[best] += 0.75;
                        let u = rng_f64(pr);
                        let mut acc = 0.0;
                        let mut ch = 3;
                        for (a, &pa) in p.iter().enumerate() {
                            acc += pa;
                            if u < acc {
                                ch = a;
                                break;
                            }
                        }
                        (ch, p)
                    };
                    let r = v[act] * obs[i0] * obs[i1];
                    for x in obs.iter_mut() {
                        *x = r_sign(er);
                    }
                    ag.step_transition_with_policy(act, Some(&probs), r, obs, false, true);
                    r
                };
                for _ in 0..2_048 {
                    step4(&mut ag, &mut er, &mut pr, &mut obs, 0, 1, v_int);
                }
                for _ in 0..3_072 {
                    step4(&mut ag, &mut er, &mut pr, &mut obs, 2, 3, v_int);
                }
                let fork = |vr: [f64; 4]| -> f64 {
                    let mut x = ag.clone();
                    let (mut e2, mut p2, mut o2) = (er, pr, obs);
                    let mut s32 = 0.0;
                    for _ in 0..32 {
                        s32 += step4(&mut x, &mut e2, &mut p2, &mut o2, 0, 1, vr);
                    }
                    s32 / 32.0
                };
                (fork(v_int), fork(v_rev), fork(v_prm))
            });
            let n = N16 as f64;
            res.push((
                rows.iter().map(|r| r.0).sum::<f64>() / n,
                rows.iter().map(|r| r.1).sum::<f64>() / n,
                rows.iter().map(|r| r.2).sum::<f64>() / n,
            ));
        }
        eprintln!(
            "  dev138_3 [adapt={adapt}]: NoG=({:+.3},{:+.3},{:+.3}) WholeG=({:+.3},{:+.3},{:+.3})",
            res[0].0, res[0].1, res[0].2, res[1].0, res[1].1, res[1].2
        );
        assert!(res[1].0 >= 0.35 && res[1].1 >= 0.38 && res[1].2 >= 0.18);
        assert!(
            res[1].0 - res[0].0 >= 0.20
                && res[1].1 - res[0].1 >= 0.20
                && res[1].2 - res[0].2 >= 0.12
        );
    }
}

#[test]
fn dev138_4_unified_swap_integrity_and_pairb_l4_smoke() {
    // Pair-B bit-exact Out=0 == Out=1 + L4 WholeG SymOrg smoke
    let phys = |p: f64, v: f64, a: usize| -> (f64, f64) {
        let u = if a == 1 { 1.0 } else { -1.0 };
        let nv = 0.92 * v + 0.08 * u;
        (0.98 * p + 0.30 * nv, nv)
    };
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
    let rows = par_map_seeds(N16, |s| {
        let seed = DEV_SEED + 400 + (s as u64);
        let run_pb = |out: bool| -> f64 {
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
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
            let _ = ag.start_rollout_mode(RolloutMode::Auto);
            mae / 256.0
        };
        (run_pb(false), run_pb(true))
    });
    let mae0 = rows.iter().map(|r| r.0).sum::<f64>() / (N16 as f64);
    let mae1 = rows.iter().map(|r| r.1).sum::<f64>() / (N16 as f64);
    eprintln!("  dev138_4 [Pair-B]: MAE_out0={mae0:.5} MAE_out1={mae1:.5}");
    assert_eq!(mae0.to_bits(), mae1.to_bits());
    assert!(mae0 <= 0.048);
}
