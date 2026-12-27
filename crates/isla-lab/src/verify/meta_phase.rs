//! Stage 14.0 Anonymous Multi-Hop Local Predictive-Coding Core (`MetaPhasePoolAgent`)
//! hard architectural invariant verification (Check #7, dev seeds `9130..=9139`).
//!
//! Directly enforces all four P0 contracts from the independent pre-migration audit alongside
//! core read-only, checkpoint, affine, 3-action permutation, and frozen lesion invariants.

use super::next_u32;
use isla_core::{MetaPhaseConfig, MetaPhasePoolAgent, PeerLesion};

#[inline]
fn sign(r: &mut u64) -> f64 {
    if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 }
}

#[inline]
fn u01(r: &mut u64) -> f64 {
    (next_u32(r) as f64) / ((u32::MAX as f64) + 1.0)
}

fn check_core_invariants_and_3act_perm(seed: u64) -> bool {
    let mut cfg = MetaPhaseConfig::new(3, 2, seed);
    cfg.num_assemblies = 12;
    let mut ag = MetaPhasePoolAgent::new(cfg.clone());
    let mut rng = seed * 7919 + 17;
    let mut obs = [sign(&mut rng), sign(&mut rng), sign(&mut rng)];
    ag.step_observe(&obs);

    for t in 0..240usize {
        let act = if (next_u32(&mut rng) & 1) == 0 { 0 } else { 1 };
        let r = if (act == 1) == (obs[0] * obs[1] > 0.0) {
            1.0
        } else {
            -1.0
        };
        obs = [
            sign(&mut rng),
            sign(&mut rng),
            if (t & 1) == 0 { obs[0] } else { sign(&mut rng) },
        ];
        ag.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(r), &obs, true);
    }

    // 1a. Read-only queries & lesioned probes leave full serialized state bit-exact.
    let snap = ag.to_bytes().unwrap();
    let q0 = ag.query_q_values();
    let p0 = ag.query_plan_values(3);
    let ql_def = ag.query_q_values_lesioned(PeerLesion::default());
    let _ = ag.query_q_values_lesioned(PeerLesion {
        cut_spatial_to_spatial: true,
        ..PeerLesion::default()
    });
    let _ = ag.query_q_values_lesioned(PeerLesion {
        max_lat_passes: Some(1),
        ..PeerLesion::default()
    });
    let _ = ag.query_q_values_lesioned(PeerLesion {
        cut_all_lateral: true,
        ..PeerLesion::default()
    });
    let _ = ag.query_fixed_origin_abs_pred(0);
    let _ = ag.query_action_gate(0);
    let _ = ag.query_action_intercept(0);
    let _ = ag.stats();
    if snap != ag.to_bytes().unwrap() || q0 != ql_def {
        println!("  [FAIL] Stage 14.0 read-only query mutated state or default lesion mismatch");
        return false;
    }

    // 1b. learn=false leaves model_bytes bit-exact over 64 steps.
    let m_snap = ag.model_bytes().unwrap();
    let mut ag_fz = ag.clone();
    let mut rng_fz = rng;
    for _ in 0..64 {
        let act = (next_u32(&mut rng_fz) & 1) as usize;
        let o = [sign(&mut rng_fz), sign(&mut rng_fz), sign(&mut rng_fz)];
        let r = sign(&mut rng_fz);
        ag_fz.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(r), &o, false);
    }
    if m_snap != ag_fz.model_bytes().unwrap() {
        println!("  [FAIL] Stage 14.0 learn=false mutated model_bytes");
        return false;
    }

    // 1c. Mid-run checkpoint save/load resumes bit-exact over 64 more learning steps.
    let mut ag_re = MetaPhasePoolAgent::from_bytes(&snap).unwrap();
    if ag_re.query_q_values() != q0 || ag_re.query_plan_values(3) != p0 {
        println!("  [FAIL] Stage 14.0 checkpoint immediate query mismatch");
        return false;
    }
    for _ in 0..64 {
        let act = (next_u32(&mut rng) & 1) as usize;
        let r = sign(&mut rng);
        let o = [sign(&mut rng), sign(&mut rng), sign(&mut rng)];
        ag.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(r), &o, true);
        ag_re.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(r), &o, true);
        if ag.query_q_values() != ag_re.query_q_values() {
            println!("  [FAIL] Stage 14.0 checkpoint continuation diverged");
            return false;
        }
    }
    if ag.to_bytes().unwrap() != ag_re.to_bytes().unwrap() {
        println!("  [FAIL] Stage 14.0 checkpoint final bytes diverged");
        return false;
    }

    // 1d. Affine reward invariance (50*r - 120) on genuinely varying reward stream.
    let mut a_ref = MetaPhasePoolAgent::new(cfg.clone());
    let mut a_aff = MetaPhasePoolAgent::new(cfg);
    let mut r_aff = seed * 3571 + 29;
    let mut o_aff = [sign(&mut r_aff), sign(&mut r_aff), sign(&mut r_aff)];
    a_ref.step_observe(&o_aff);
    a_aff.step_observe(&o_aff);
    for _ in 0..240 {
        let act = (next_u32(&mut r_aff) & 1) as usize;
        let r = if (act == 1) == (o_aff[0] * o_aff[1] > 0.0) {
            1.0
        } else {
            -1.0
        } + 0.25 * (u01(&mut r_aff) - 0.5);
        o_aff = [sign(&mut r_aff), sign(&mut r_aff), sign(&mut r_aff)];
        a_ref.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(r), &o_aff, true);
        a_aff.step_transition_with_policy(
            act,
            Some(&[0.5, 0.5]),
            Some(50.0 * r - 120.0),
            &o_aff,
            true,
        );
    }
    let qr = a_ref.query_q_values();
    let qa = a_aff.query_q_values();
    let max_aff_err = qr
        .iter()
        .zip(qa.iter())
        .map(|(&x, &y)| (y / 50.0 - x).abs())
        .fold(0.0f64, f64::max);
    if max_aff_err >= 1e-6 {
        println!("  [FAIL] Stage 14.0 affine reward invariance error={max_aff_err:.3e}");
        return false;
    }

    // 1e. 3-action crystal-bus permutation invariance (`1 <-> 2`) verified on serialized state.
    let mut cfg3 = MetaPhaseConfig::new(3, 3, seed + 100);
    cfg3.num_assemblies = 12;
    let mut b1 = MetaPhasePoolAgent::new(cfg3);
    let mut r3 = seed * 9137 + 11;
    let mut o3 = [sign(&mut r3), sign(&mut r3), sign(&mut r3)];
    b1.step_observe(&o3);
    for _ in 0..320 {
        let a = (next_u32(&mut r3) % 3) as usize;
        let target_a = if o3[0] > 0.0 {
            if o3[1] > 0.0 { 1 } else { 2 }
        } else {
            0
        };
        let rw = if a == target_a { 1.0 } else { -0.5 };
        o3 = [sign(&mut r3), sign(&mut r3), sign(&mut r3)];
        b1.step_transition_with_policy(
            a,
            Some(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
            Some(rw),
            &o3,
            true,
        );
    }
    if b1.stats().active_lateral_senders == 0 {
        println!("  [FAIL] Stage 14.0 3-action bus never crystallized in check");
        return false;
    }
    let mut jv: serde_json::Value = serde_json::from_slice(&b1.to_bytes().unwrap()).unwrap();
    let swap_pair = |arr: &mut Vec<serde_json::Value>, i: usize, j: usize| arr.swap(i, j);
    if let Some(m) = jv.get_mut("model") {
        let act_off = m["act_off"].as_u64().unwrap() as usize;
        let lat_off = m["lat_off"].as_u64().unwrap() as usize;
        let lat_stride = m["lat_stride"].as_u64().unwrap() as usize;
        let k = m["asms"].as_array().unwrap().len();
        let n_ch = m["n_ch"].as_u64().unwrap() as usize;
        swap_pair(m["act_seen"].as_array_mut().unwrap(), 1, 2);
        swap_pair(m["act_ema"].as_array_mut().unwrap(), 1, 2);
        for asm in m["asms"].as_array_mut().unwrap() {
            for rls_ch in asm["rls_d"].as_array_mut().unwrap() {
                swap_pair(rls_ch.as_array_mut().unwrap(), 1, 2);
            }
            for u in asm["units"].as_array_mut().unwrap() {
                for key in ["w", "v", "q"] {
                    let arr = u[key].as_array_mut().unwrap();
                    swap_pair(arr, act_off + 1, act_off + 2);
                    for p in 0..k {
                        swap_pair(
                            arr,
                            lat_off + p * lat_stride + 1,
                            lat_off + p * lat_stride + 2,
                        );
                    }
                }
                let fb = u["fb"].as_array_mut().unwrap();
                for c in 0..n_ch {
                    swap_pair(fb, c * 4 + 1, c * 4 + 2);
                }
            }
        }
        let rt = jv.get_mut("rt").unwrap();
        for ch_rows in rt["h_act"].as_array_mut().unwrap() {
            for row in ch_rows.as_array_mut().unwrap() {
                swap_pair(row.as_array_mut().unwrap(), 1, 2);
            }
        }
        swap_pair(rt["last_u"].as_array_mut().unwrap(), 1, 2);
        let cbus = rt["c_bus"].as_array_mut().unwrap();
        for p in 0..k {
            swap_pair(cbus, p * lat_stride + 1, p * lat_stride + 2);
        }
        let ls = rt["last_s"].as_array_mut().unwrap();
        swap_pair(ls, act_off + 1, act_off + 2);
        for p in 0..k {
            swap_pair(
                ls,
                lat_off + p * lat_stride + 1,
                lat_off + p * lat_stride + 2,
            );
        }
    }
    let mut b2 = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&jv).unwrap()).unwrap();
    let mut max_perm_err = 0.0f64;
    for _ in 0..160 {
        let a1 = (next_u32(&mut r3) % 3) as usize;
        let a2 = match a1 {
            1 => 2,
            2 => 1,
            x => x,
        };
        let rw = sign(&mut r3);
        o3 = [sign(&mut r3), sign(&mut r3), sign(&mut r3)];
        b1.step_transition_with_policy(
            a1,
            Some(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
            Some(rw),
            &o3,
            true,
        );
        b2.step_transition_with_policy(
            a2,
            Some(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
            Some(rw),
            &o3,
            true,
        );
        let q1 = b1.query_q_values();
        let q2 = b2.query_q_values();
        max_perm_err = max_perm_err
            .max((q1[0] - q2[0]).abs())
            .max((q1[1] - q2[2]).abs())
            .max((q1[2] - q2[1]).abs());
    }
    if max_perm_err >= 1e-11 {
        println!("  [FAIL] Stage 14.0 3-action bus permutation error={max_perm_err:.3e}");
        return false;
    }
    true
}

fn check_p0_1_same_frame_zero_reflow(seeds: &[u64]) -> bool {
    // Exact bit-exact P0-1 reflow proof (reproducing Codex's `meta_phase_pool.rs:1512-1558` bug):
    // Isolate `(o0, o1)` spatial peers from `(o2, o3)` weights, then flip `o3` (causing massive
    // `sp_bus_x2` update on peers 2/3) and verify peers `0/1`'s `c_bus` changes by BIT-EXACT `0.0`.
    for &seed in seeds {
        let mut cfg = MetaPhaseConfig::new(4, 2, seed + 900);
        cfg.num_assemblies = 8;
        let mut ag = MetaPhasePoolAgent::new(cfg);
        let mut rng = seed * 8191 + 5;
        ag.step_observe(&[1.0, 1.0, 1.0, 1.0]);
        for _ in 0..320 {
            let a = sign(&mut rng);
            let b = sign(&mut rng);
            let act = (next_u32(&mut rng) & 1) as usize;
            ag.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(0.0), &[a, a, b, b], true);
        }
        let mut jv: serde_json::Value = serde_json::from_slice(&ag.to_bytes().unwrap()).unwrap();
        let peers = jv["rt"]["peers"].as_array().unwrap().clone();
        let mut peers_01 = Vec::new();
        let mut owners_23 = Vec::new();
        for p in &peers {
            if let Some(d) = p["sp_ch"].as_u64() {
                let own = p["owner"].as_u64().unwrap() as usize;
                if d < 2 {
                    peers_01.push(own);
                } else {
                    owners_23.push(own);
                }
            }
        }
        if peers_01.is_empty() || owners_23.is_empty() {
            println!("  [FAIL] Stage 14.0 P0-1 seed={seed} missing spatial peers on 0/1 or 2/3");
            return false;
        }
        let lat_off = jv["model"]["lat_off"].as_u64().unwrap() as usize;
        let ls = jv["model"]["lat_stride"].as_u64().unwrap() as usize;
        for &own in &peers_01 {
            let asm = &mut jv["model"]["asms"][own];
            for u in asm["units"].as_array_mut().unwrap() {
                for key in ["w", "v", "q"] {
                    let arr = u[key].as_array_mut().unwrap();
                    arr[3] = serde_json::json!(0.0);
                    arr[4] = serde_json::json!(0.0);
                    for &o23 in &owners_23 {
                        arr[lat_off + o23 * ls + 2] = serde_json::json!(0.0);
                        arr[lat_off + o23 * ls + 3] = serde_json::json!(0.0);
                    }
                }
            }
            for d in 0..2 {
                let rls_w = asm["rls_sp"][d]["w"].as_array_mut().unwrap();
                rls_w[3] = serde_json::json!(0.0);
                rls_w[4] = serde_json::json!(0.0);
            }
        }
        let clean = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&jv).unwrap()).unwrap();
        let mut d1 = clean.clone();
        let mut d2 = clean;
        d1.step_observe(&[1.0, -1.0, 1.0, 1.0]);
        d2.step_observe(&[1.0, -1.0, 1.0, -1.0]);
        let jd1: serde_json::Value = serde_json::from_slice(&d1.to_bytes().unwrap()).unwrap();
        let jd2: serde_json::Value = serde_json::from_slice(&d2.to_bytes().unwrap()).unwrap();
        let bd1 = jd1["rt"]["c_bus"].as_array().unwrap();
        let bd2 = jd2["rt"]["c_bus"].as_array().unwrap();
        for &own in &peers_01 {
            for k2 in 0..2 {
                let idx = own * ls + 2 + k2;
                let diff = (bd1[idx].as_f64().unwrap() - bd2[idx].as_f64().unwrap()).abs();
                if diff != 0.0 {
                    println!(
                        "  [FAIL] Stage 14.0 P0-1 seed={seed} same-frame reflow diff={diff:.3e}"
                    );
                    return false;
                }
            }
        }
    }
    true
}

fn check_p0_2_det_policy_origin_lock(seeds: &[u64]) -> bool {
    for &seed in seeds {
        let mut cfg = MetaPhaseConfig::new(3, 2, seed);
        cfg.num_assemblies = 12;
        let mut ag = MetaPhasePoolAgent::new(cfg);
        let mut rng = seed * 3137 + 13;
        let mut o = [sign(&mut rng), sign(&mut rng), sign(&mut rng)];
        ag.step_observe(&o);
        for _ in 0..256 {
            let a = (next_u32(&mut rng) & 1) as usize;
            let rw = if a == 1 {
                if o[0] > 0.0 { 1.0 } else { -1.0 }
            } else if o[1] > 0.0 {
                0.8
            } else {
                -0.8
            };
            o = [sign(&mut rng), sign(&mut rng), sign(&mut rng)];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), Some(rw), &o, true);
        }
        let mut orig_pre = ag.clone();
        orig_pre.reset_episode();
        let d0_pre = orig_pre.query_action_intercept(0);
        let q0_pre = orig_pre.query_q_values()[0];
        let abs0_pre = orig_pre.query_fixed_origin_abs_pred(0);
        let g0_pre = orig_pre.query_action_gate(0);
        let g1_pre = orig_pre.query_action_gate(1);
        if g0_pre < 0.5 || g1_pre < 0.5 {
            println!(
                "  [FAIL] Stage 14.0 P0-2 seed={seed} actions failed to engage before det phase"
            );
            return false;
        }
        let mut max_d0 = 0.0f64;
        let mut max_q0 = 0.0f64;
        let mut max_abs0 = 0.0f64;
        let mut max_g0 = 0.0f64;
        for step_i in 0..768 {
            let wn = 3.0 * sign(&mut rng);
            o = [sign(&mut rng), sign(&mut rng), sign(&mut rng)];
            ag.step_transition_with_policy(1, Some(&[0.0, 1.0]), Some(wn), &o, true);
            if step_i % 32 == 31 {
                let mut orig_now = ag.clone();
                orig_now.reset_episode();
                max_d0 = max_d0.max((orig_now.query_action_intercept(0) - d0_pre).abs());
                max_q0 = max_q0.max((orig_now.query_q_values()[0] - q0_pre).abs());
                max_abs0 = max_abs0.max((orig_now.query_fixed_origin_abs_pred(0) - abs0_pre).abs());
                max_g0 = max_g0.max((orig_now.query_action_gate(0) - g0_pre).abs());
            }
        }
        let g1_post = ag.query_action_gate(1);
        if max_d0 != 0.0 || max_q0 != 0.0 || max_abs0 != 0.0 || max_g0 != 0.0 || g1_post >= 0.25 {
            println!(
                "  [FAIL] Stage 14.0 P0-2 seed={seed} d0={max_d0:.3e} q0={max_q0:.3e} abs0={max_abs0:.3e} g0={max_g0:.3e} g1_post={g1_post:.3}"
            );
            return false;
        }
    }
    true
}

fn check_p0_3_missing_elig_terminal(seed: u64) -> bool {
    let mut cfg = MetaPhaseConfig::new(2, 2, seed);
    cfg.num_assemblies = 10;
    let mut ag = MetaPhasePoolAgent::new(cfg.clone());
    let mut rng = seed * 5101 + 19;
    let mut o = [sign(&mut rng), sign(&mut rng)];
    ag.step_observe(&o);
    for _ in 0..128 {
        let a = (next_u32(&mut rng) & 1) as usize;
        let r = if (a == 1) == (o[0] > 0.0) { 1.0 } else { -1.0 };
        o = [sign(&mut rng), sign(&mut rng)];
        ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), Some(r), &o, true);
    }
    if ag.stats().max_elig_j <= 0.5 {
        println!(
            "  [FAIL] Stage 14.0 P0-3 eligibility never built up ({:.3})",
            ag.stats().max_elig_j
        );
        return false;
    }
    for _ in 0..128 {
        let a = (next_u32(&mut rng) & 1) as usize;
        o = [sign(&mut rng), sign(&mut rng)];
        ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), None, &o, true);
    }
    if ag.stats().max_elig_j >= 1e-12 {
        println!(
            "  [FAIL] Stage 14.0 P0-3 reward=None did not decay elig_j ({:.3e})",
            ag.stats().max_elig_j
        );
        return false;
    }

    let mut ag_term = MetaPhasePoolAgent::new(cfg.clone());
    ag_term.step_observe(&[1.0, -1.0]);
    for _ in 0..160 {
        let a = (next_u32(&mut rng) & 1) as usize;
        let o1 = [sign(&mut rng), sign(&mut rng)];
        let r = if a == 1 { 1.0 } else { -1.0 };
        ag_term.step_transition_with_policy(a, Some(&[0.5, 0.5]), Some(r), &o1, true);
    }
    let mass_pre: f64 = ag_term.stats().asm_util_mass.iter().sum();
    let elig_pre = ag_term.stats().max_elig_j;
    ag_term.step_transition_masked_dt(
        &[0.0, 1.0],
        Some(&[0.5, 0.5]),
        Some(1.0),
        &[Some(1.0), Some(-1.0)],
        1.0,
        true,
        true,
    );
    let mass_post: f64 = ag_term.stats().asm_util_mass.iter().sum();
    if elig_pre <= 0.5 || ag_term.stats().max_elig_j != 0.0 || mass_post < mass_pre {
        println!(
            "  [FAIL] Stage 14.0 P0-3 terminal handling failed (elig {elig_pre:.3}->{:.3}, mass {mass_pre:.1}->{mass_post:.1})",
            ag_term.stats().max_elig_j
        );
        return false;
    }

    let mut ag_none = MetaPhasePoolAgent::new(cfg.clone());
    let mut ag_zero = MetaPhasePoolAgent::new(cfg);
    ag_none.step_observe_masked_dt(&[Some(1.0), Some(0.5)], 1.0);
    ag_zero.step_observe_masked_dt(&[Some(1.0), Some(0.5)], 1.0);
    for _ in 0..48 {
        ag_none.step_transition_masked_dt(
            &[1.0, 0.0],
            Some(&[0.5, 0.5]),
            Some(0.0),
            &[None, Some(0.5)],
            1.0,
            false,
            true,
        );
        ag_zero.step_transition_masked_dt(
            &[1.0, 0.0],
            Some(&[0.5, 0.5]),
            Some(0.0),
            &[Some(0.0), Some(0.5)],
            1.0,
            false,
            true,
        );
    }
    let jn: serde_json::Value = serde_json::from_slice(&ag_none.to_bytes().unwrap()).unwrap();
    let jz: serde_json::Value = serde_json::from_slice(&ag_zero.to_bytes().unwrap()).unwrap();
    let n_none = jn["model"]["ch_stats"][0]["n"].as_u64().unwrap();
    let n_zero = jz["model"]["ch_stats"][0]["n"].as_u64().unwrap();
    if n_none != 0 || n_zero != 48 {
        println!(
            "  [FAIL] Stage 14.0 P0-3 missing obs polluted ch_stats (n_none={n_none}, n_zero={n_zero})"
        );
        return false;
    }
    true
}

fn check_p0_4_config_and_checkpoint_validation(seed: u64) -> bool {
    for bad_u in [0usize, 1, 16, 32] {
        let mut cfg = MetaPhaseConfig::new(3, 2, seed);
        cfg.units_per_asm = bad_u;
        if MetaPhasePoolAgent::try_new(cfg.clone()).is_ok() {
            println!("  [FAIL] Stage 14.0 P0-4 try_new accepted units_per_asm={bad_u}");
            return false;
        }
        let mut clamped = MetaPhasePoolAgent::new(cfg);
        clamped.step_observe(&[1.0, -1.0, 0.5]);
        for _ in 0..16 {
            clamped.step_transition(0, 0.5, &[-1.0, 1.0, 0.2], true);
        }
        if !clamped.query_q_values().iter().all(|v| v.is_finite()) {
            println!("  [FAIL] Stage 14.0 P0-4 clamped units_per_asm={bad_u} produced NaN");
            return false;
        }
    }
    for (od, ad, k) in [(0, 2, 4), (2, 0, 4), (2, 2, 1)] {
        let mut cfg = MetaPhaseConfig::new(od, ad, seed);
        cfg.num_assemblies = k;
        if MetaPhasePoolAgent::try_new(cfg).is_ok() {
            println!("  [FAIL] Stage 14.0 P0-4 try_new accepted invalid ({od},{ad},{k})");
            return false;
        }
    }

    let ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(3, 2, seed));
    let mut j_ver: serde_json::Value = serde_json::from_slice(&ag.to_bytes().unwrap()).unwrap();
    j_ver["version"] = serde_json::json!(999);
    if MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&j_ver).unwrap()).is_ok() {
        println!("  [FAIL] Stage 14.0 P0-4 accepted wrong checkpoint version");
        return false;
    }
    let mut j_diag: serde_json::Value = serde_json::from_slice(&ag.to_bytes().unwrap()).unwrap();
    let d = j_diag["model"]["asms"][0]["rls_v"][0]["d"]
        .as_u64()
        .unwrap() as usize;
    j_diag["model"]["asms"][0]["rls_v"][0]["p"] = serde_json::json!(vec![1.0; d]);
    if MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&j_diag).unwrap()).is_ok() {
        println!("  [FAIL] Stage 14.0 P0-4 accepted truncated Stage-38-like diagonal p vector");
        return false;
    }
    true
}

fn check_stage14_1_shared_equation_debts(seed: u64) -> bool {
    // Debt 1: closed action 0 obs-prediction gate must block action 0 obs weight leakage into
    // 3-step rollout even while action 1's obs gate stays open.
    // Debt 2: `query_q_values_lesioned` / `query_plan_values_lesioned` with explicit default
    // `max_lat_passes = Some(2)` must match `query_q_values` / `query_plan_values` bit-exact with TD ON.
    let mut cfg = MetaPhaseConfig::new(2, 2, seed);
    cfg.num_assemblies = 8;
    let mut ag = MetaPhasePoolAgent::new(cfg);
    let mut rng = seed * 6733 + 11;
    let (mut p, mut v) = (0.0f64, 0.0f64);
    ag.step_observe(&[p, v]);
    for _ in 0..800 {
        let act = (next_u32(&mut rng) & 1) as usize;
        let u = if act == 1 { 1.0 } else { -1.0 };
        v = (0.85 * v + 0.15 * u).clamp(-1.0, 1.0);
        p = (0.88 * p + 0.12 * v + 0.01 * sign(&mut rng)).clamp(-1.0, 1.0);
        let r = (1.0 - 2.0 * (p - 0.45).powi(2)).clamp(0.0, 1.0);
        ag.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(r), &[p, v], true);
    }
    let noop_exp = PeerLesion {
        cut_spatial_to_spatial: false,
        cut_all_lateral: false,
        max_lat_passes: Some(2),
    };
    for _ in 0..64 {
        let act = (next_u32(&mut rng) & 1) as usize;
        let u = if act == 1 { 1.0 } else { -1.0 };
        v = (0.85 * v + 0.15 * u).clamp(-1.0, 1.0);
        p = (0.88 * p + 0.12 * v + 0.01 * sign(&mut rng)).clamp(-1.0, 1.0);
        let r = (1.0 - 2.0 * (p - 0.45).powi(2)).clamp(0.0, 1.0);
        ag.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(r), &[p, v], false);
        if ag.query_q_values() != ag.query_q_values_lesioned(noop_exp)
            || ag.query_plan_values(3) != ag.query_plan_values_lesioned(3, noop_exp)
        {
            println!(
                "  [FAIL] Stage 14.1 Debt 2 lesioned query diverged from normal TD/rollout path"
            );
            return false;
        }
    }
    let mut jv: serde_json::Value = serde_json::from_slice(&ag.to_bytes().unwrap()).unwrap();
    for d in 0..2 {
        for row in jv["rt"]["h_act"][d].as_array_mut().unwrap() {
            let arr = row.as_array_mut().unwrap();
            arr[0] = serde_json::json!(-0.40);
            arr[1] = serde_json::json!(0.50);
        }
    }
    let a_closed = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&jv).unwrap()).unwrap();
    let p_before = a_closed.query_plan_values(3);
    for asm in jv["model"]["asms"].as_array_mut().unwrap() {
        for d in 0..2 {
            for w in asm["rls_d"][d][0]["w"].as_array_mut().unwrap() {
                *w = serde_json::json!(w.as_f64().unwrap() + 3.5);
            }
        }
    }
    let a_mut = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&jv).unwrap()).unwrap();
    if a_mut.query_plan_values(3) != p_before {
        println!(
            "  [FAIL] Stage 14.1 Debt 1 closed action 0 obs weights leaked into 3-step rollout"
        );
        return false;
    }

    // Debt 3: under legal `k_active = 1`, `query_fixed_origin_abs_pred(0)` must match real
    // deployed settlement `query_deployed_reward_pred(&[1.0, 0.0])` and remain bit-exact under
    // deterministic `pi = [0.0, 1.0]` while executed action 1 withdraws under WN.
    let mut cfg1 = MetaPhaseConfig::new(3, 2, seed + 10);
    cfg1.num_assemblies = 10;
    cfg1.k_active = 1;
    let mut a1 = MetaPhasePoolAgent::new(cfg1);
    let mut r1 = seed * 4999 + 7;
    let mut o1 = [sign(&mut r1), sign(&mut r1), sign(&mut r1)];
    a1.step_observe(&o1);
    for _ in 0..384 {
        let a = (next_u32(&mut r1) & 1) as usize;
        let rw = if a == 1 {
            0.8 * o1[0] + 0.4
        } else {
            -0.8 * o1[1] - 0.3
        };
        o1 = [sign(&mut r1), sign(&mut r1), sign(&mut r1)];
        a1.step_transition_with_policy(a, Some(&[0.5, 0.5]), Some(rw), &o1, true);
    }
    let mut o_pre = a1.clone();
    o_pre.reset_episode();
    let abs0_pre = o_pre.query_fixed_origin_abs_pred(0);
    let dep0_pre = o_pre.query_deployed_reward_pred(&[1.0, 0.0]);
    if abs0_pre.to_bits() != dep0_pre.to_bits() {
        println!("  [FAIL] Stage 14.1 Debt 3 fixed-origin query != real deployed settlement");
        return false;
    }
    for _ in 0..256 {
        let rw = 0.8 * o1[0] + 2.5;
        o1 = [sign(&mut r1), sign(&mut r1), sign(&mut r1)];
        a1.step_transition_with_policy(1, Some(&[0.0, 1.0]), Some(rw), &o1, true);
    }
    let mut o_mid = a1.clone();
    o_mid.reset_episode();
    if o_mid.query_fixed_origin_abs_pred(0).to_bits() != abs0_pre.to_bits()
        || o_mid.query_deployed_reward_pred(&[1.0, 0.0]).to_bits() != dep0_pre.to_bits()
    {
        println!("  [FAIL] Stage 14.1 Debt 3 k_active=1 shifted reward drifted origin/settlement");
        return false;
    }
    for _ in 0..768 {
        let wn = 3.0 * sign(&mut r1);
        o1 = [sign(&mut r1), sign(&mut r1), sign(&mut r1)];
        a1.step_transition_with_policy(1, Some(&[0.0, 1.0]), Some(wn), &o1, true);
    }
    let mut o_post = a1.clone();
    o_post.reset_episode();
    if o_post.query_fixed_origin_abs_pred(0).to_bits() != abs0_pre.to_bits()
        || o_post.query_deployed_reward_pred(&[1.0, 0.0]).to_bits() != dep0_pre.to_bits()
        || a1.query_action_gate(1) >= 0.25
    {
        println!(
            "  [FAIL] Stage 14.1 Debt 3 k_active=1 origin/settlement drifted or action 1 failed withdrawal (g1={:.3})",
            a1.query_action_gate(1)
        );
        return false;
    }
    true
}

pub(super) fn check_stage14_0_meta_phase() -> bool {
    let ok1 = check_core_invariants_and_3act_perm(9130);
    let ok2 = check_p0_1_same_frame_zero_reflow(&[9131, 9132, 9133, 9134]);
    let ok3 = check_p0_2_det_policy_origin_lock(&[9135, 9136]);
    let ok4 = check_p0_3_missing_elig_terminal(9137);
    let ok5 = check_p0_4_config_and_checkpoint_validation(9138);
    let ok6 = check_stage14_1_shared_equation_debts(9139);
    let all = ok1 && ok2 && ok3 && ok4 && ok5 && ok6;
    println!(
        "  [{}] Stage 14.0+ MetaPhasePoolAgent (core+perm={}, p0_1_reflow={}, p0_2_det_origin={}, p0_3_missing_elig_term={}, p0_4_cfg_ckpt={}, shared_eq_debts={})",
        if all { "PASS" } else { "FAIL" },
        if ok1 { "ok" } else { "FAIL" },
        if ok2 { "ok" } else { "FAIL" },
        if ok3 { "ok" } else { "FAIL" },
        if ok4 { "ok" } else { "FAIL" },
        if ok5 { "ok" } else { "FAIL" },
        if ok6 { "ok" } else { "FAIL" },
    );
    all
}
