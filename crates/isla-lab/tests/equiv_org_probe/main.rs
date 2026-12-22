//! Read-Only Equivalent Organization Transformation Probe (T1-T5) on Stage 13.6.
//!
//! Strictly read-only JSON state transformations via `isla_core::{save_bytes, load_bytes}`
//! across all 6 observation surfaces (S1-S6) plus permanent P0-1 / P0-2 guards in T5.

mod helpers;

use helpers::*;
use isla_core::dynamics::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};
use isla_core::{DormantMode, RolloutMode};
use isla_lab::par_map_seeds;
use serde_json::{Value, json};

// ============================================================================
// T1: Active Column & Unit Order Permutation + Exact B2 Order-Leak Bisection
// ============================================================================

#[test]
fn t1_active_and_unit_permutation() {
    println!(
        "\n========================================================================================================="
    );
    println!(
        "T1: ACTIVE COLUMN & UNIT ORDER PERMUTATION (Level A Naive vs B1 BasisPerm vs B2 UnitPerm + Bisection)"
    );
    println!(
        "========================================================================================================="
    );

    let specs: Vec<(&str, u64, EarlyLife, UnseenFuture, usize)> = vec![
        (
            "810019 L4->F3@3072",
            810_019,
            EarlyLife::CompositionalScaffold,
            UnseenFuture::PureNoise,
            3072,
        ),
        (
            "810000 L1->F3@3072",
            810_000,
            EarlyLife::CozySuccess,
            UnseenFuture::PureNoise,
            3072,
        ),
        (
            "810000 L4->F1@512 ",
            810_000,
            EarlyLife::CompositionalScaffold,
            UnseenFuture::ShiftedInertial,
            512,
        ),
        (
            "810000 L4->F5@512 ",
            810_000,
            EarlyLife::CompositionalScaffold,
            UnseenFuture::Bootstrap4Way,
            512,
        ),
        (
            "810003 L4->F1@512 ",
            810_003,
            EarlyLife::CompositionalScaffold,
            UnseenFuture::ShiftedInertial,
            512,
        ),
        (
            "810007 L4->F5@512 ",
            810_007,
            EarlyLife::CompositionalScaffold,
            UnseenFuture::Bootstrap4Way,
            512,
        ),
    ];

    let results = par_map_seeds(specs.len(), |idx| {
        let (name, seed, life, fut, steps) = specs[idx];
        let early = run_early_life_exact(seed, life);
        let (ag, env) = advance_future_to(seed, &early, fut, steps);
        let v = to_json(&ag);
        let ext_len = as_u64_vec(&v["model"]["ext_active_ids"]).len();
        let act_len = as_u64_vec(&v["model"]["active_ids"]).len();
        let live_arb = !v["arbiter_ticket"].is_null();

        let naive = apply_naive_ext_reverse(&ag);
        let b1 = apply_basis_permutation(&ag, false);
        let b2 = apply_basis_permutation(&ag, true);

        let r_a = compare_surfaces(&ag, &naive, true);
        let r_b1 = compare_surfaces(&ag, &b1, true);
        let r_b2 = compare_surfaces(&ag, &b2, true);

        let d_b1 = eval_1step_and_256step(&ag, &b1, &env, 256);
        let d_b2 = eval_1step_and_256step(&ag, &b2, &env, 256);

        // If B2 diverges beyond floating-point noise while B1 does not, bisect WHICH array caused it!
        let mut bisect_msg = String::new();
        if d_b2.1 > 1e-9 || d_b2.6 > 0 {
            let only_u = apply_permutation_selective(&ag, false, true, false, false);
            let only_de = apply_permutation_selective(&ag, false, false, true, false);
            let only_rt = apply_permutation_selective(&ag, false, false, false, true);
            let du = eval_1step_and_256step(&ag, &only_u, &env, 256);
            let dde = eval_1step_and_256step(&ag, &only_de, &env, 256);
            let drt = eval_1step_and_256step(&ag, &only_rt, &env, 256);
            // Find exact first step where `only_u` diverges!
            let mut oa = ag.clone();
            let mut ua = only_u.clone();
            let mut e_rec = env.clone();
            let mut first_step = None;
            for t in 0..256 {
                let (act, probs) = act_mpc_auto_step(&oa, &mut e_rec.prng);
                let (no, r) = e_rec.step_env(act);
                let st_o_pre = oa.stats();
                oa.step_transition_with_policy(act, Some(&probs), r, &no, false, true);
                ua.step_transition_with_policy(act, Some(&probs), r, &no, false, true);
                let rep = compare_surfaces(&oa, &ua, false);
                if rep.s1_raw_r_diff > 1e-12 || rep.s2_cal_gd_diff > 1e-12 {
                    let st_o = oa.stats();
                    let st_u = ua.stats();
                    let ev_d = st_o.evictions_total != st_o_pre.evictions_total;
                    let mut_d = st_o.mutations_total != st_o_pre.mutations_total;
                    first_step = Some((
                        t,
                        rep.s1_raw_r_diff,
                        rep.s2_cal_gd_diff,
                        ev_d,
                        mut_d,
                        st_o.unit_count,
                        st_u.unit_count,
                        st_o.active_unit_count,
                        st_u.active_unit_count,
                    ));
                    break;
                }
            }
            bisect_msg = format!(
                "   [B2 Bisect] only_units(256R={:.2e},freeDiff={}) | only_dormEnt(256R={:.2e},freeDiff={}) | only_rt(256R={:.2e},freeDiff={}) | first_div={first_step:?}",
                du.1, du.6, dde.1, dde.6, drt.1, drt.6
            );
        }

        (
            name, ext_len, act_len, live_arb, r_a, r_b1, d_b1, r_b2, d_b2, bisect_msg,
        )
    });

    println!(
        "{:<19} | {:>3}/{:<1} {:>3} | {:>9} {:>6} | {:>9} {:>9} {:>9} {:>9} | {:>9} {:>4} {:>5} | {:>9} {:>4} {:>5}",
        "Checkpoint",
        "ext",
        "act",
        "arb",
        "A:rawR",
        "A:flp",
        "B1:rawR",
        "B1:calGD",
        "B1:rollA",
        "B1:1stR",
        "B1:256R",
        "flp",
        "fAct",
        "B2:256R",
        "flp",
        "fAct"
    );
    println!("{}", "-".repeat(138));
    for (name, ext_len, act_len, live_arb, r_a, r_b1, d_b1, _r_b2, d_b2, bisect_msg) in &results {
        println!(
            "{:<19} | {:>3}/{:<1} {:>3} | {:>9.2e} {:>6} | {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e} | {:>9.2e} {:>4} {:>5} | {:>9.2e} {:>4} {:>5}",
            name,
            ext_len,
            act_len,
            if *live_arb { "Y" } else { "N" },
            r_a.s1_raw_r_diff,
            r_a.s3_mpc_flip,
            r_b1.s1_raw_r_diff,
            r_b1.s2_cal_gd_diff,
            r_b1.s3_roll_r_auto,
            d_b1.0.s1_raw_r_diff,
            d_b1.1,
            d_b1.3,
            d_b1.6,
            d_b2.1,
            d_b2.3,
            d_b2.6,
        );
        if !bisect_msg.is_empty() {
            println!("{bisect_msg}");
        }
    }
}

// ============================================================================
// T2: Exact Duplicate Split, Merge & Weight Redistribution
// ============================================================================

fn find_exact_duplicate_pair(ag: &UnifiedDynAgent) -> Option<(u64, u64, f64)> {
    let v = to_json(ag);
    let ext = as_u64_vec(&v["model"]["ext_active_ids"]);
    let units = ag.units();
    let active: Vec<_> = ext
        .iter()
        .map(|id| units.iter().find(|u| u.id == *id).unwrap())
        .collect();
    for i in 0..active.len() {
        for j in (i + 1)..active.len() {
            let (x, y) = (active[i], active[j]);
            let sig = |u: &isla_core::UnifiedUnitInfo| {
                (
                    u.j.src.min(u.k.src),
                    u.j.src.max(u.k.src),
                    u.l,
                    u.alpha.to_bits(),
                )
            };
            if sig(x) != sig(y) {
                continue;
            }
            let sign = if x.j.neg ^ x.k.neg ^ y.j.neg ^ y.k.neg {
                -1.0
            } else {
                1.0
            };
            if (x.state - sign * y.state).abs() <= 1e-12 {
                return Some((x.id, y.id, sign));
            }
        }
    }
    None
}

fn apply_raw_weight_equalize(
    ag: &UnifiedDynAgent,
    id1: u64,
    id2: u64,
    sign: f64,
    include_obs: bool,
) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    let ext = as_u64_vec(&v["model"]["ext_active_ids"]);
    let i1 = ext.iter().position(|&id| id == id1).unwrap();
    let i2 = ext.iter().position(|&id| id == id2).unwrap();
    for head in v["model"]["r_core"].as_array_mut().unwrap() {
        let mut w = as_f64_vec(&head["w"]);
        let mid = 0.5 * (w[1 + i1] + sign * w[1 + i2]);
        w[1 + i1] = mid;
        w[1 + i2] = sign * mid;
        set_f64_vec(&mut head["w"], &w);
    }
    if include_obs {
        for row in v["model"]["obs_core"].as_array_mut().unwrap() {
            for head in row.as_array_mut().unwrap() {
                let mut w = as_f64_vec(&head["w"]);
                let mid = 0.5 * (w[1 + i1] + sign * w[1 + i2]);
                w[1 + i1] = mid;
                w[1 + i2] = sign * mid;
                set_f64_vec(&mut head["w"], &w);
            }
        }
    }
    from_json(&v)
}

fn measure_pair_loo_frozen(
    ag: &UnifiedDynAgent,
    id1: u64,
    id2: u64,
    env: &FutureEnv,
    steps: usize,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let v = to_json(ag);
    let ext = as_u64_vec(&v["model"]["ext_active_ids"]);
    let i1 = ext.iter().position(|&id| id == id1).unwrap();
    let i2 = ext.iter().position(|&id| id == id2).unwrap();
    let r_w: Vec<Vec<f64>> = (0..2)
        .map(|a| as_f64_vec(&v["model"]["r_core"][a]["w"]))
        .collect();
    let o_w: Vec<Vec<Vec<f64>>> = (0..2)
        .map(|a| {
            v["model"]["obs_core"][a]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| as_f64_vec(&h["w"]))
                .collect()
        })
        .collect();
    let units = ag.units();
    let u1_mean = units.iter().find(|u| u.id == id1).unwrap().x_mean;
    let u2_mean = units.iter().find(|u| u.id == id2).unwrap().x_mean;

    let mut frozen = ag.clone();
    let mut e = env.clone();
    let (mut sx, mut sy, mut sx2, mut sy2, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut lr1, mut lr2, mut lr12) = (0.0, 0.0, 0.0);
    let (mut lo1, mut lo2, mut lo12) = (0.0, 0.0, 0.0);

    for _ in 0..steps {
        let a = (rng_u64(&mut e.erng) & 1) as usize;
        let x1 = frozen.unit_state(id1).unwrap();
        let x2 = frozen.unit_state(id2).unwrap();
        sx += x1;
        sy += x2;
        sx2 += x1 * x1;
        sy2 += x2 * x2;
        sxy += x1 * x2;

        let mut raw_r = r_w[a][0];
        for (idx, &id) in ext.iter().enumerate() {
            raw_r += r_w[a][1 + idx] * frozen.unit_state(id).unwrap();
        }
        let raw_o = frozen.query_next_obs(a).unwrap();
        let (no, r) = e.step_env(a);

        let er = r - raw_r;
        let z1 = r_w[a][1 + i1] * (x1 - u1_mean);
        let z2 = r_w[a][1 + i2] * (x2 - u2_mean);
        lr1 += z1 * (2.0 * er + z1);
        lr2 += z2 * (2.0 * er + z2);
        lr12 += (z1 + z2) * (2.0 * er + z1 + z2);

        let (mut d1, mut d2, mut d12) = (0.0, 0.0, 0.0);
        for ch in 0..no.len() {
            let eo = no[ch] - raw_o[ch];
            let zo1 = o_w[a][ch][1 + i1] * (x1 - u1_mean);
            let zo2 = o_w[a][ch][1 + i2] * (x2 - u2_mean);
            d1 += zo1 * (2.0 * eo + zo1);
            d2 += zo2 * (2.0 * eo + zo2);
            d12 += (zo1 + zo2) * (2.0 * eo + zo1 + zo2);
        }
        lo1 += d1 / (no.len() as f64);
        lo2 += d2 / (no.len() as f64);
        lo12 += d12 / (no.len() as f64);

        frozen.step_transition_with_policy(a, None, r, &no, false, false);
    }
    let n = steps as f64;
    let mx = sx / n;
    let my = sy / n;
    let vx = (sx2 / n - mx * mx).max(0.0);
    let vy = (sy2 / n - my * my).max(0.0);
    let cov = sxy / n - mx * my;
    let corr = if vx > 1e-18 && vy > 1e-18 {
        (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (corr, lr1 / n, lr2 / n, lr12 / n, lo1 / n, lo2 / n, lo12 / n)
}

fn split_single_active_unit(
    ag: &UnifiedDynAgent,
    shift: f64,
    cov_matched: bool,
) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    let ext = as_u64_vec(&v["model"]["ext_active_ids"]);
    assert_eq!(ext.len(), 1);
    let orig_id = ext[0];
    let new_id = v["model"]["next_unit_id"].as_u64().unwrap();
    v["model"]["next_unit_id"] = json!(new_id + 1);

    let mut clone_u = v["model"]["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["id"].as_u64() == Some(orig_id))
        .unwrap()
        .clone();
    clone_u["id"] = json!(new_id);
    v["model"]["units"].as_array_mut().unwrap().push(clone_u);

    for rt_field in ["states", "v_states", "last_gates"] {
        let val = v["rt"][rt_field]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p[0].as_u64() == Some(orig_id))
            .unwrap()[1]
            .clone();
        v["rt"][rt_field]
            .as_array_mut()
            .unwrap()
            .push(json!([new_id, val]));
    }
    if let Some(snaps) = v["rt"]["last_substep_states"].as_array_mut() {
        for snap in snaps.iter_mut() {
            let val = snap
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p[0].as_u64() == Some(orig_id))
                .unwrap()[1]
                .clone();
            snap.as_array_mut().unwrap().push(json!([new_id, val]));
        }
    }

    set_u64_vec(&mut v["model"]["ext_active_ids"], &[orig_id, new_id]);
    set_u64_vec(&mut v["model"]["active_ids"], &[orig_id, new_id]);

    let split_rls = |head: &mut Value, apply_shift: bool| {
        let w = as_f64_vec(&head["w"]);
        let h = as_f64_vec(&head["h"]);
        let p = as_f64_vec(&head["p"]);
        let ridge = head["ridge"].as_f64().unwrap();
        let sh = if apply_shift { shift } else { 0.0 };
        let w_new = vec![w[0], 0.5 * w[1] + sh, 0.5 * w[1] - sh];
        let h_new = vec![h[0], 0.5 * h[1], 0.5 * h[1]];
        let p_new = if cov_matched {
            let eps = 0.01;
            vec![
                p[0],
                0.5 * p[1],
                0.5 * p[1],
                0.5 * p[2],
                0.25 * p[3] + eps,
                0.25 * p[3] - eps,
                0.5 * p[2],
                0.25 * p[3] - eps,
                0.25 * p[3] + eps,
            ]
        } else {
            let r_old = mat_inv(&p, 2).unwrap();
            let r00 = r_old[0];
            let r01 = r_old[1];
            let r11_d = (r_old[3] - ridge).max(0.0);
            let r_new = vec![
                r00,
                r01,
                r01,
                r01,
                r11_d + ridge,
                r11_d,
                r01,
                r11_d,
                r11_d + ridge,
            ];
            mat_inv(&r_new, 3).unwrap()
        };
        head["dim"] = json!(3);
        set_f64_vec(&mut head["w"], &w_new);
        set_f64_vec(&mut head["h"], &h_new);
        set_f64_vec(&mut head["col_scale"], &[1.0, 1.0, 1.0]);
        set_f64_vec(&mut head["p"], &p_new);
    };

    for head in v["model"]["r_core"].as_array_mut().unwrap() {
        split_rls(head, true);
    }
    for head in v["model"]["u_core"].as_array_mut().unwrap() {
        split_rls(head, false);
    }
    if v["model"]["v_state"]["dim"].as_u64() == Some(2) {
        split_rls(&mut v["model"]["v_state"], false);
    }
    for row in v["model"]["obs_core"].as_array_mut().unwrap() {
        for head in row.as_array_mut().unwrap() {
            split_rls(head, false);
        }
    }
    for row in v["model"]["state_core"].as_array_mut().unwrap() {
        let arr = row.as_array_mut().unwrap();
        if arr.len() == 1 {
            let mut dup = arr[0].clone();
            split_rls(&mut arr[0], false);
            split_rls(&mut dup, false);
            arr.push(dup);
        }
    }
    for u in v["model"]["units"].as_array_mut().unwrap() {
        set_f64_vec(&mut u["q_proj"], &[0.0, 0.0, 0.0]);
        u["phi_proj"]["dim"] = json!(3);
        let ridge = u["phi_proj"]["ridge"].as_f64().unwrap();
        let mut p3 = vec![0.0; 9];
        for i in 0..3 {
            p3[i * 3 + i] = 1.0 / ridge;
        }
        set_f64_vec(&mut u["phi_proj"]["p"], &p3);
    }
    if let Some(slots) = v["model"]["dormant"]["inc_slots"].as_array_mut()
        && let Some(orig_slot) = slots
            .iter()
            .find(|s| s["unit_id"].as_u64() == Some(orig_id))
            .cloned()
    {
        let mut new_slot = orig_slot;
        new_slot["unit_id"] = json!(new_id);
        slots.push(new_slot);
    }
    v["arbiter_ticket"] = Value::Null;
    v["composite_ticket"] = Value::Null;
    from_json(&v)
}

#[test]
fn t2_duplicate_split_merge_and_redistribution() {
    println!(
        "\n========================================================================================================="
    );
    println!(
        "T2A: NATURAL EXACT DUPLICATES (810019, 810013, 810022 on L4->F3@3072) -- RawEq vs MergeInfo vs SingleRidge"
    );
    println!(
        "========================================================================================================="
    );

    let dup_seeds = [810_019u64, 810_013, 810_022];
    let rows_2a = par_map_seeds(dup_seeds.len(), |idx| {
        let seed = dup_seeds[idx];
        let early = run_early_life_exact(seed, EarlyLife::CompositionalScaffold);
        let (ag, env) = advance_future_to(seed, &early, UnseenFuture::PureNoise, 3072);
        let Some((id1, id2, sign)) = find_exact_duplicate_pair(&ag) else {
            return (seed, None);
        };

        let v = to_json(&ag);
        let ext = as_u64_vec(&v["model"]["ext_active_ids"]);
        let i1 = ext.iter().position(|&id| id == id1).unwrap();
        let i2 = ext.iter().position(|&id| id == id2).unwrap();
        let mut w_info = Vec::new();
        for a in 0..2 {
            let w = as_f64_vec(&v["model"]["r_core"][a]["w"]);
            let w1 = w[1 + i1];
            let w2 = w[1 + i2];
            let g1 = v["model"]["dormant"]["inc_slots"]
                .as_array()
                .unwrap()
                .iter()
                .find(|s| s["unit_id"].as_u64() == Some(id1))
                .map_or(1.0, |s| s["gamma"][a].as_f64().unwrap());
            let g2 = v["model"]["dormant"]["inc_slots"]
                .as_array()
                .unwrap()
                .iter()
                .find(|s| s["unit_id"].as_u64() == Some(id2))
                .map_or(1.0, |s| s["gamma"][a].as_f64().unwrap());
            let w_sum = w1 + sign * w2;
            let w_cal = g1 * w1 + sign * g2 * w2;
            let g_req = if w_sum.abs() > 1e-12 {
                w_cal / w_sum
            } else {
                f64::NAN
            };
            w_info.push((w1, w2, g1, g2, w_sum, w_cal, g_req));
        }

        let loo_orig = measure_pair_loo_frozen(&ag, id1, id2, &env, 1024);

        let raw_eq = apply_raw_weight_equalize(&ag, id1, id2, sign, false);
        let merge_info = merge_active_pair(&ag, id1, id2, sign, true, "eff_clamped");
        let merge_single = merge_active_pair(&ag, id1, id2, sign, false, "eff_clamped");

        let eval_frozen_1024 = |cand: &UnifiedDynAgent| -> (f64, f64, usize, usize) {
            let mut fa = ag.clone();
            let mut fb = cand.clone();
            let sa = FastSnap::from_agent(&fa);
            let sb = FastSnap::from_agent(&fb);
            let mut e = env.clone();
            let mut max_raw = 0.0f64;
            let mut max_g = 0.0f64;
            let mut g_flips = 0usize;
            let mut mpc_flips = 0usize;
            for _ in 0..1024 {
                let ra = sa.raw_rewards(&fa);
                let rb = sb.raw_rewards(&fb);
                for (x, y) in ra.iter().zip(rb.iter()) {
                    max_raw = max_raw.max((x - y).abs());
                }
                let ga = fa.query_q_values_without_dormant();
                let gb = fb.query_q_values_without_dormant();
                for (x, y) in ga.iter().zip(gb.iter()) {
                    max_g = max_g.max((x - y).abs());
                }
                if greedy_choice(&ga) != greedy_choice(&gb) {
                    g_flips += 1;
                }
                let (_, _, ma) = mpc_action_dist(&fa, RolloutMode::Auto);
                let (_, _, mb) = mpc_action_dist(&fb, RolloutMode::Auto);
                if ma != mb {
                    mpc_flips += 1;
                }
                let (act, probs) = act_mpc_auto_step(&fa, &mut e.prng);
                let (no, r) = e.step_env(act);
                fa.step_transition_with_policy(act, Some(&probs), r, &no, false, false);
                fb.step_transition_with_policy(act, Some(&probs), r, &no, false, false);
            }
            (max_raw, max_g, g_flips, mpc_flips)
        };

        let fz_eq = eval_frozen_1024(&raw_eq);
        let fz_mi = eval_frozen_1024(&merge_info);
        let fz_ms = eval_frozen_1024(&merge_single);

        let dyn_eq = eval_1step_and_256step(&ag, &raw_eq, &env, 256);
        let dyn_mi = eval_1step_and_256step(&ag, &merge_info, &env, 256);
        let dyn_ms = eval_1step_and_256step(&ag, &merge_single, &env, 256);

        let run_noise_end = |start: &UnifiedDynAgent| -> (usize, bool) {
            let mut x = start.clone();
            let mut e = env.clone();
            for _ in 0..1024 {
                let (act, probs) = act_mpc_auto_step(&x, &mut e.prng);
                let (no, r) = e.step_env(act);
                x.step_transition_with_policy(act, Some(&probs), r, &no, false, true);
            }
            let ids: Vec<u64> = x
                .units()
                .into_iter()
                .filter(|u| u.c > 0.0)
                .map(|u| u.id)
                .collect();
            (ids.len(), ids.contains(&id1))
        };
        let end_orig = run_noise_end(&ag);
        let end_mi = run_noise_end(&merge_info);

        (
            seed,
            Some((
                id1, id2, sign, w_info, loo_orig, fz_eq, fz_mi, fz_ms, dyn_eq, dyn_mi, dyn_ms,
                end_orig, end_mi,
            )),
        )
    });

    for (seed, opt) in &rows_2a {
        let Some((
            id1,
            id2,
            sign,
            w_info,
            loo_orig,
            fz_eq,
            fz_mi,
            fz_ms,
            dyn_eq,
            dyn_mi,
            dyn_ms,
            end_orig,
            end_mi,
        )) = opt
        else {
            println!(
                "\n--- Seed {seed}: no exact duplicate pair at F3@3072 under current core ---"
            );
            continue;
        };
        println!(
            "\n--- Seed {seed}: Exact duplicate pair #{id1} & #{id2} (sign={sign:+.0}, frozen corr={:.6}) ---",
            loo_orig.0
        );
        for (a, &(w1, w2, g1, g2, ws, wc, gr)) in w_info.iter().enumerate() {
            let valid = gr.is_finite() && (0.0..=1.0).contains(&gr);
            println!(
                "  act={a}: w1={w1:+.4}, w2={w2:+.4} | g1={g1:.4}, g2={g2:.4} | w_sum={ws:+.4}, w_cal={wc:+.4} -> gamma_req={gr:+.4} [in [0,1]? {valid}]"
            );
        }
        println!(
            "  Frozen 1024 LOO MSE delta: Reward (u1={:+.5}, u2={:+.5}, JOINT={:+.5}) | Obs (u1={:+.5}, u2={:+.5}, JOINT={:+.5})",
            loo_orig.1, loo_orig.2, loo_orig.3, loo_orig.4, loo_orig.5, loo_orig.6
        );
        println!(
            "  RawEq (Level A)     | Frozen1k: maxRaw={:.2e}, maxG={:.2e}, G_flips={:>3}/1024, MPC_flips={:>3}/1024 | 1stRaw={:.2e}, 256Raw={:.2e}, 256MPCflp={:>3}/256",
            fz_eq.0, fz_eq.1, fz_eq.2, fz_eq.3, dyn_eq.0.s1_raw_r_diff, dyn_eq.1, dyn_eq.3
        );
        println!(
            "  MergeInfo (Level B1)| Frozen1k: maxRaw={:.2e}, maxG={:.2e}, G_flips={:>3}/1024, MPC_flips={:>3}/1024 | 1stRaw={:.2e}, 256Raw={:.2e}, 256MPCflp={:>3}/256",
            fz_mi.0, fz_mi.1, fz_mi.2, fz_mi.3, dyn_mi.0.s1_raw_r_diff, dyn_mi.1, dyn_mi.3
        );
        println!(
            "  Merge1Rdg (Level B2)| Frozen1k: maxRaw={:.2e}, maxG={:.2e}, G_flips={:>3}/1024, MPC_flips={:>3}/1024 | 1stRaw={:.2e}, 256Raw={:.2e}, 256MPCflp={:>3}/256",
            fz_ms.0, fz_ms.1, fz_ms.2, fz_ms.3, dyn_ms.0.s1_raw_r_diff, dyn_ms.1, dyn_ms.3
        );
        println!(
            "  After +1024 F3 noise learn: Orig active={} (#{id1} alive={}) vs MergeInfo active={} (#{id1} alive={})",
            end_orig.0, end_orig.1, end_mi.0, end_mi.1
        );
    }

    // ------------------------------------------------------------------------
    // T2B: Clean Synthetic Exact Duplicate SPLIT + 1,024-step White-Noise Immortality
    // ------------------------------------------------------------------------
    println!(
        "\n========================================================================================================="
    );
    println!(
        "T2B: SYNTHETIC EXACT SPLIT (1 unit u=o0*o1 -> 2 identical clones) + WHITE-NOISE IMMORTALITY (16 seeds)"
    );
    println!(
        "========================================================================================================="
    );

    for mode in [DormantMode::Off, DormantMode::MetaLearned] {
        let rows_2b = par_map_seeds(16, |s| {
            let seed = 820_000 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 4;
            cfg.predict_obs = false;
            cfg.enable_gating = false;
            cfg.enable_evolution = false;
            cfg.enable_residual_nomination = false;
            cfg.enable_second_order_nomination = false;
            cfg.enable_dormant_retention = false;
            cfg.enable_action_value = true;
            cfg.enable_predictive_survival = true;
            cfg.enable_predictive_baseline = false;
            cfg.enable_adaptive_rls = false;
            cfg.enable_adaptive_alpha = false;
            cfg.enable_directional_forgetting = false;
            cfg.dormant_mode = mode;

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
                let u_act = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.5 * u_act * (obs[0] * obs[1]);
                let no = [rng_sign(&mut er), rng_sign(&mut er)];
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
                obs = no;
            }
            assert_eq!(ag.stats().active_unit_count, 1);

            let even_cov = split_single_active_unit(&ag, 0.0, true);
            let even_rdg = split_single_active_unit(&ag, 0.0, false);
            let cancel_cov = split_single_active_unit(&ag, 2.0, true);

            let s0_ec = compare_surfaces(&ag, &even_cov, false);
            let s0_cc = compare_surfaces(&ag, &cancel_cov, false);

            let eval_task = |cand: &UnifiedDynAgent| -> (f64, f64, f64, f64, usize) {
                let mut oa = ag.clone();
                let mut ca = cand.clone();
                let mut r_rng = er;
                let mut o = obs;
                let (mut r1_raw, mut r1_g, mut r256_raw, mut r256_g) = (0.0, 0.0, 0.0f64, 0.0f64);
                let mut g_flips = 0usize;
                for t in 0..256 {
                    let a = (rng_u64(&mut r_rng) & 1) as usize;
                    let u_act = if a == 1 { 1.0 } else { -1.0 };
                    let r = 0.5 + 0.5 * u_act * (o[0] * o[1]);
                    let no = [rng_sign(&mut r_rng), rng_sign(&mut r_rng)];
                    oa.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
                    ca.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
                    let rep = compare_surfaces(&oa, &ca, false);
                    if t == 0 {
                        r1_raw = rep.s1_raw_r_diff;
                        r1_g = rep.s2_cal_g_diff;
                    }
                    r256_raw = r256_raw.max(rep.s1_raw_r_diff);
                    r256_g = r256_g.max(rep.s2_cal_g_diff);
                    if rep.s2_g_flip {
                        g_flips += 1;
                    }
                    o = no;
                }
                (r1_raw, r1_g, r256_raw, r256_g, g_flips)
            };

            let d_ec = eval_task(&even_cov);
            let d_er = eval_task(&even_rdg);
            let d_cc = eval_task(&cancel_cov);

            let run_wn = |start: &UnifiedDynAgent, steps: usize| -> (usize, f64) {
                let mut x = start.clone();
                let mut r_rng = er ^ 0xdead_beef;
                for _ in 0..steps {
                    let a = (rng_u64(&mut r_rng) & 1) as usize;
                    let r = if (rng_u64(&mut r_rng) & 1) == 0 {
                        0.0
                    } else {
                        1.0
                    };
                    let no = [rng_sign(&mut r_rng), rng_sign(&mut r_rng)];
                    x.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
                }
                let max_pg = x
                    .units()
                    .into_iter()
                    .filter(|u| u.c > 0.0)
                    .map(|u| u.pred_gain_mean)
                    .fold(0.0f64, f64::max);
                (x.stats().active_unit_count, max_pg)
            };
            let wn1_orig = run_wn(&ag, 1024);
            let wn1_ec = run_wn(&even_cov, 1024);
            let wn1_cc = run_wn(&cancel_cov, 1024);
            let wn3_orig = run_wn(&ag, 3072);
            let wn3_ec = run_wn(&even_cov, 3072);
            let wn3_cc = run_wn(&cancel_cov, 3072);
            (
                s0_ec, s0_cc, d_ec, d_er, d_cc, wn1_orig, wn1_ec, wn1_cc, wn3_orig, wn3_ec, wn3_cc,
            )
        });

        let (mut m0_r, mut m0_g, mut m1_r, mut m256_r, mut m256_g) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut m1_er, mut m256_er) = (0.0f64, 0.0f64);
        let (mut mc0_r, mut mc0_g, mut mc1_g, mut mc256_g) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut flp_cc, mut w1_o, mut w1_ec, mut w1_cc, mut w3_o, mut w3_ec, mut w3_cc) =
            (0usize, 0, 0, 0, 0, 0, 0);
        let (mut pg3_ec, mut pg3_cc) = (0.0f64, 0.0f64);
        for (s0_ec, s0_cc, d_ec, d_er, d_cc, w1o, w1e, w1c, w3o, w3e, w3c) in &rows_2b {
            m0_r = m0_r.max(s0_ec.s1_raw_r_diff);
            m0_g = m0_g.max(s0_ec.s2_cal_g_diff);
            m1_r = m1_r.max(d_ec.0);
            m256_r = m256_r.max(d_ec.2);
            m256_g = m256_g.max(d_ec.3);
            m1_er = m1_er.max(d_er.0);
            m256_er = m256_er.max(d_er.2);
            mc0_r = mc0_r.max(s0_cc.s1_raw_r_diff);
            mc0_g = mc0_g.max(s0_cc.s2_cal_g_diff);
            mc1_g = mc1_g.max(d_cc.1);
            mc256_g = mc256_g.max(d_cc.3);
            flp_cc += d_cc.4;
            if w1o.0 > 0 {
                w1_o += 1;
            }
            if w1e.0 > 0 {
                w1_ec += 1;
            }
            if w1c.0 > 0 {
                w1_cc += 1;
            }
            if w3o.0 > 0 {
                w3_o += 1;
            }
            if w3e.0 > 0 {
                w3_ec += 1;
            }
            if w3c.0 > 0 {
                w3_cc += 1;
            }
            pg3_ec = pg3_ec.max(w3e.1);
            pg3_cc = pg3_cc.max(w3c.1);
        }
        println!("Dormant={mode:?} (16 seeds):");
        println!(
            "  EvenSplit(CovMatch)   : s0_raw={m0_r:.2e} s0_G={m0_g:.2e} | 1st_raw={m1_r:.2e} 256_raw={m256_r:.2e} 256_G={m256_g:.2e} | WN1k={w1_ec}/16 WN3k={w3_ec}/16 (orig={w1_o}/{w3_o}, maxPG3k={pg3_ec:+.4})"
        );
        println!(
            "  EvenSplit(2xRidge)    : s0_raw=0.00e+00            | 1st_raw={m1_er:.2e} 256_raw={m256_er:.2e} (pure 2/3 vs 1/2 ridge gap)"
        );
        println!(
            "  CancelSplit(t=2.0,Cov): s0_raw={mc0_r:.2e} s0_G={mc0_g:.2e} | 1st_G  ={mc1_g:.2e} 256_G  ={mc256_g:.2e} G_flips={flp_cc}/{} | WN1k={w1_cc}/16 WN3k={w3_cc}/16 (maxPG3k={pg3_cc:+.4})",
            16 * 256
        );
    }
}

// ============================================================================
// T3: Invertible Coordinate Transforms phi' = T phi (Stationary + Non-Stationary!)
// ============================================================================

fn apply_linear_2d_transform(
    ag: &UnifiedDynAgent,
    t2: [f64; 4],
    use_obs_scale_diag: bool,
) -> UnifiedDynAgent {
    let mut v = to_json(ag);
    let ext = as_u64_vec(&v["model"]["ext_active_ids"]);
    assert_eq!(ext.len(), 2);

    let t_full = [1.0, 0.0, 0.0, 0.0, t2[0], t2[1], 0.0, t2[2], t2[3]];
    let t_inv = mat_inv(&t_full, 3).expect("invertible T");
    let t_inv_t = mat_transpose(&t_inv, 3, 3);
    let t2_inv = mat_inv(&t2, 2).unwrap();

    let id0 = ext[0];
    let id1 = ext[1];
    let transform_pair = |arr: &mut Value| {
        let a = arr.as_array_mut().unwrap();
        let x0 = a.iter().find(|p| p[0].as_u64() == Some(id0)).unwrap()[1]
            .as_f64()
            .unwrap();
        let x1 = a.iter().find(|p| p[0].as_u64() == Some(id1)).unwrap()[1]
            .as_f64()
            .unwrap();
        let y0 = t2[0] * x0 + t2[1] * x1;
        let y1 = t2[2] * x0 + t2[3] * x1;
        for p in a.iter_mut() {
            if p[0].as_u64() == Some(id0) {
                p[1] = json!(y0);
            } else if p[0].as_u64() == Some(id1) {
                p[1] = json!(y1);
            }
        }
    };
    transform_pair(&mut v["rt"]["states"]);
    transform_pair(&mut v["rt"]["v_states"]);
    let lo = as_f64_vec(&v["rt"]["last_obs"]);
    if lo.len() == 2 {
        if use_obs_scale_diag {
            set_f64_vec(&mut v["model"]["obs_scale"], &[1.0 / t2[0], 1.0 / t2[3]]);
        } else {
            let lo_new = [t2[0] * lo[0] + t2[1] * lo[1], t2[2] * lo[0] + t2[3] * lo[1]];
            set_f64_vec(&mut v["rt"]["last_obs"], &lo_new);
        }
    }

    let diag_scales_arr = [1.0, t2_inv[0], t2_inv[3]];
    let diag_scales: Option<&[f64]> = if use_obs_scale_diag {
        Some(&diag_scales_arr)
    } else {
        None
    };

    for head in v["model"]["r_core"].as_array_mut().unwrap() {
        transform_lin_rls_covariant(head, &t_inv_t, 3, diag_scales);
    }
    for head in v["model"]["u_core"].as_array_mut().unwrap() {
        transform_lin_rls_covariant(head, &t_inv_t, 3, diag_scales);
    }
    if v["model"]["v_state"]["dim"].as_u64() == Some(3) {
        transform_lin_rls_covariant(&mut v["model"]["v_state"], &t_inv_t, 3, diag_scales);
    }
    for row in v["model"]["obs_core"].as_array_mut().unwrap() {
        let arr = row.as_array_mut().unwrap();
        for head in arr.iter_mut() {
            transform_lin_rls_covariant(head, &t_inv_t, 3, diag_scales);
        }
        if !use_obs_scale_diag && arr.len() == 2 {
            let w0 = as_f64_vec(&arr[0]["w"]);
            let w1 = as_f64_vec(&arr[1]["w"]);
            let h0 = as_f64_vec(&arr[0]["h"]);
            let h1 = as_f64_vec(&arr[1]["h"]);
            let nw0: Vec<f64> = (0..3).map(|i| t2[0] * w0[i] + t2[1] * w1[i]).collect();
            let nw1: Vec<f64> = (0..3).map(|i| t2[2] * w0[i] + t2[3] * w1[i]).collect();
            let nh0: Vec<f64> = (0..3).map(|i| t2[0] * h0[i] + t2[1] * h1[i]).collect();
            let nh1: Vec<f64> = (0..3).map(|i| t2[2] * h0[i] + t2[3] * h1[i]).collect();
            set_f64_vec(&mut arr[0]["w"], &nw0);
            set_f64_vec(&mut arr[1]["w"], &nw1);
            set_f64_vec(&mut arr[0]["h"], &nh0);
            set_f64_vec(&mut arr[1]["h"], &nh1);
        }
    }
    for row in v["model"]["state_core"].as_array_mut().unwrap() {
        let arr = row.as_array_mut().unwrap();
        if arr.len() == 2 {
            for head in arr.iter_mut() {
                transform_lin_rls_covariant(head, &t_inv_t, 3, diag_scales);
            }
            let w0 = as_f64_vec(&arr[0]["w"]);
            let w1 = as_f64_vec(&arr[1]["w"]);
            let h0 = as_f64_vec(&arr[0]["h"]);
            let h1 = as_f64_vec(&arr[1]["h"]);
            let nw0: Vec<f64> = (0..3).map(|i| t2[0] * w0[i] + t2[1] * w1[i]).collect();
            let nw1: Vec<f64> = (0..3).map(|i| t2[2] * w0[i] + t2[3] * w1[i]).collect();
            let nh0: Vec<f64> = (0..3).map(|i| t2[0] * h0[i] + t2[1] * h1[i]).collect();
            let nh1: Vec<f64> = (0..3).map(|i| t2[2] * h0[i] + t2[3] * h1[i]).collect();
            set_f64_vec(&mut arr[0]["w"], &nw0);
            set_f64_vec(&mut arr[1]["w"], &nw1);
            set_f64_vec(&mut arr[0]["h"], &nh0);
            set_f64_vec(&mut arr[1]["h"], &nh1);
        }
    }
    let units = v["model"]["units"].as_array_mut().unwrap();
    let m0 = units
        .iter()
        .find(|u| u["id"].as_u64() == Some(id0))
        .unwrap()["x_mean"]
        .as_f64()
        .unwrap();
    let m1 = units
        .iter()
        .find(|u| u["id"].as_u64() == Some(id1))
        .unwrap()["x_mean"]
        .as_f64()
        .unwrap();
    for u in units.iter_mut() {
        if u["id"].as_u64() == Some(id0) {
            u["x_mean"] = json!(t2[0] * m0 + t2[1] * m1);
        } else if u["id"].as_u64() == Some(id1) {
            u["x_mean"] = json!(t2[2] * m0 + t2[3] * m1);
        }
    }
    v["arbiter_ticket"] = Value::Null;
    v["composite_ticket"] = Value::Null;
    from_json(&v)
}

#[test]
fn t3_invertible_coordinate_transforms() {
    println!(
        "\n========================================================================================================="
    );
    println!(
        "T3: INVERTIBLE COORDINATE TRANSFORMS phi' = T phi (Stationary + Low-Excitation Reversal Stress Test)"
    );
    println!(
        "========================================================================================================="
    );

    let c45 = std::f64::consts::FRAC_1_SQRT_2;
    let transforms: [(&str, [f64; 4], bool); 3] = [
        ("Scale4x (obs_scale)  ", [0.25, 0.0, 0.0, 1.0], true),
        ("Rot45   (orthogonal) ", [c45, -c45, c45, c45], false),
        ("Shear   ([[1,.6],0,1]", [1.0, 0.6, 0.0, 1.0], false),
    ];

    let ladder: [(&str, bool, bool, DormantMode, bool, f64); 6] = [
        (
            "1. Pure LinRls         ",
            false,
            false,
            DormantMode::Off,
            false,
            1.0,
        ),
        (
            "2. + adaptRLS          ",
            false,
            true,
            DormantMode::Off,
            false,
            1.0,
        ),
        (
            "3. + DirFrg            ",
            true,
            false,
            DormantMode::Off,
            false,
            1.0,
        ),
        (
            "4. + DirFrg + adaptRLS ",
            true,
            true,
            DormantMode::Off,
            false,
            1.0,
        ),
        (
            "5. + Dormant(G)        ",
            false,
            false,
            DormantMode::MetaLearned,
            false,
            1.0,
        ),
        (
            "6. + adaptAlpha(a=0.5) ",
            false,
            false,
            DormantMode::Off,
            true,
            0.5,
        ),
    ];

    for (regime_name, regime_id) in [
        ("Stationary Linear World", 0usize),
        (
            "Reversal + Low-Excitation Stress (triggers G shrinkage)",
            1usize,
        ),
        (
            "DirFrg p_cap Trigger (train lam=.9985 -> eval lam=.80, xpx < 1-lam!)",
            2usize,
        ),
    ] {
        println!("\n#################### REGIME: {regime_name} ####################");
        for (t_name, t2, use_obs_scale) in transforms {
            println!("\n--- Transform: {t_name} (16 seeds, 512 train + 256 eval) ---");
            println!(
                "{:<23} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9} {:>6} | {:>9} {:>9}",
                "Mechanism Ladder",
                "s0:rawR",
                "s0:calG",
                "1st:rawR",
                "1st:calG",
                "256:rawR",
                "256:calG",
                "Gflp",
                "256:LOO_d",
                "256:aDiff"
            );
            println!("{}", "-".repeat(122));

            for (l_name, dir_frg, adapt_rls, d_mode, adapt_alpha, init_alpha) in ladder {
                let rows = par_map_seeds(16, |s| {
                    let seed = 830_000 + (s as u64);
                    let mut cfg = UnifiedDynConfig::new(2, 2, seed);
                    cfg.substeps = 1;
                    cfg.max_units = 4;
                    cfg.max_active_units = 2;
                    cfg.predict_obs = true;
                    cfg.enable_gating = false;
                    cfg.enable_evolution = false;
                    cfg.enable_residual_nomination = false;
                    cfg.enable_second_order_nomination = false;
                    cfg.enable_dormant_retention = false;
                    cfg.enable_action_value = true;
                    cfg.enable_predictive_survival = false;
                    cfg.enable_predictive_baseline = false;
                    cfg.enable_adaptive_rls = adapt_rls;
                    cfg.enable_adaptive_alpha = adapt_alpha;
                    cfg.enable_directional_forgetting = dir_frg;
                    cfg.enable_latent_discovery = false;
                    cfg.dormant_mode = d_mode;
                    if regime_id == 1 {
                        cfg.readout_lambda = 0.80;
                    }

                    let mut ag = UnifiedDynAgent::new(cfg);
                    let _u0 = ag.add_unit(
                        SignedSrc::new(Src::Obs(0), false),
                        SignedSrc::ONE,
                        SignedSrc::ONE,
                        init_alpha,
                        true,
                    );
                    let _u1 = ag.add_unit(
                        SignedSrc::new(Src::Obs(1), false),
                        SignedSrc::ONE,
                        SignedSrc::ONE,
                        init_alpha,
                        true,
                    );

                    let mut er = seed * 3571 + 29;
                    let step_lin =
                        |o: [f64; 2], a: usize, rev: bool, rng: &mut u64| -> ([f64; 2], f64) {
                            let u = if a == 1 { 1.0 } else { -1.0 };
                            let (scale, r_sign) = if rev { (0.08, -1.0) } else { (1.0, 1.0) };
                            let n0 = 0.08 * scale * (2.0 * rng_f64(rng) - 1.0);
                            let n1 = 0.08 * scale * (2.0 * rng_f64(rng) - 1.0);
                            let no = [
                                (0.65 * o[0] + 0.15 * o[1] + 0.06 * scale * u + n0)
                                    .clamp(-0.45, 0.45),
                                (-0.10 * o[0] + 0.60 * o[1] - 0.05 * scale * u + n1)
                                    .clamp(-0.45, 0.45),
                            ];
                            let r = 0.5
                                + r_sign * 0.4 * u * (0.8 * o[0] - 0.5 * o[1])
                                + 0.05 * (o[0] + o[1]);
                            (no, r)
                        };

                    let mut o = [0.1, -0.1];
                    ag.step_observe(&o, None);
                    for _ in 0..512 {
                        let a = (rng_u64(&mut er) & 1) as usize;
                        let (no, r) = step_lin(o, a, false, &mut er);
                        ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
                        o = no;
                    }

                    if regime_id == 2 {
                        // Drop readout_lambda from 0.9985 to 0.80 so `xpx (~0.02) << 1 - lam (= 0.20)`
                        // genuinely exercises DirFrg's `p_cap` & `x2_orig` branches!
                        let mut vj = to_json(&ag);
                        vj["model"]["cfg"]["readout_lambda"] = json!(0.80);
                        ag = from_json(&vj);
                    }

                    let mut tr = apply_linear_2d_transform(&ag, t2, use_obs_scale);
                    let s0 = compare_surfaces(&ag, &tr, false);
                    let mut oa = ag.clone();
                    let (mut r1_raw, mut r1_g, mut r256_raw, mut r256_g) =
                        (0.0, 0.0, 0.0f64, 0.0f64);
                    let mut g_flips = 0usize;
                    let mut loo_diff = 0.0f64;
                    let mut alpha_diff = 0.0f64;

                    for step in 0..256 {
                        let a = (rng_u64(&mut er) & 1) as usize;
                        let (no, r) = step_lin(o, a, regime_id > 0, &mut er);
                        let no_tr = if use_obs_scale {
                            no
                        } else {
                            [t2[0] * no[0] + t2[1] * no[1], t2[2] * no[0] + t2[3] * no[1]]
                        };
                        oa.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
                        tr.step_transition_with_policy(
                            a,
                            Some(&[0.5, 0.5]),
                            r,
                            &no_tr,
                            false,
                            true,
                        );
                        let rep = compare_surfaces(&oa, &tr, false);
                        if step == 0 {
                            r1_raw = rep.s1_raw_r_diff;
                            r1_g = rep.s2_cal_g_diff;
                        }
                        r256_raw = r256_raw.max(rep.s1_raw_r_diff);
                        r256_g = r256_g.max(rep.s2_cal_g_diff);
                        if rep.s2_g_flip {
                            g_flips += 1;
                        }
                        loo_diff = loo_diff.max(rep.s4_loo_sum_abs_diff);
                        alpha_diff = alpha_diff.max(rep.s4_alpha_max_diff);
                        o = no;
                    }

                    (
                        s0.s1_raw_r_diff,
                        s0.s2_cal_g_diff,
                        r1_raw,
                        r1_g,
                        r256_raw,
                        r256_g,
                        g_flips,
                        loo_diff,
                        alpha_diff,
                    )
                });

                let mut m = [0.0f64; 8];
                let mut flp = 0usize;
                for r in &rows {
                    m[0] = m[0].max(r.0);
                    m[1] = m[1].max(r.1);
                    m[2] = m[2].max(r.2);
                    m[3] = m[3].max(r.3);
                    m[4] = m[4].max(r.4);
                    m[5] = m[5].max(r.5);
                    flp += r.6;
                    m[6] = m[6].max(r.7);
                    m[7] = m[7].max(r.8);
                }
                println!(
                    "{:<23} | {:>9.2e} {:>9.2e} | {:>9.2e} {:>9.2e} | {:>9.2e} {:>9.2e} {:>6} | {:>9.2e} {:>9.2e}",
                    l_name, m[0], m[1], m[2], m[3], m[4], m[5], flp, m[6], m[7]
                );
            }
        }
    }
}

// ============================================================================
// T4: Non-Equivalent Positive Controls (Pair-B True Velocity + 810000 Near-Collinear)
// ============================================================================

#[test]
fn t4_nonequivalent_positive_controls() {
    println!(
        "\n========================================================================================================="
    );
    println!(
        "T4A: NON-EQUIVALENT POSITIVE CONTROL -- Pair-B Hidden-Velocity Braking (16 seeds, dev131_4 protocol)"
    );
    println!(
        "========================================================================================================="
    );

    const H: usize = 6;
    let phys_step = |p: f64, v: f64, a: usize| -> (f64, f64) {
        let u = if a == 1 { 1.0 } else { -1.0 };
        let nv = 0.92 * v + 0.08 * u;
        let np = 0.98 * p + 0.30 * nv;
        (np, nv)
    };
    let mpc_rollout = |ag: &UnifiedDynAgent, goal: f64, horizon: usize| -> usize {
        let n_plans = 1usize << horizon;
        let mut best_a0 = 0usize;
        let mut best_cost = f64::INFINITY;
        for mask in 0..n_plans {
            let mut rv = ag.start_rollout();
            let mut cost = 0.0;
            for k in 0..horizon {
                let a = (mask >> k) & 1;
                let st = rv.step(a);
                let pred_p = st.pred_obs.as_ref().map_or(0.0, |v| v[0]);
                cost += (pred_p - goal).powi(2);
            }
            if cost < best_cost {
                best_cost = cost;
                best_a0 = mask & 1;
            }
        }
        best_a0
    };
    let build_brake_prefix = |target_vt: f64, actions: [usize; 8]| -> Vec<(f64, usize)> {
        let mut p_cur = 0.0f64;
        let mut v_cur = target_vt;
        for &a in actions.iter().rev() {
            let u = if a == 1 { 1.0 } else { -1.0 };
            let p_prev = (p_cur - 0.30 * v_cur) / 0.98;
            let v_prev = (v_cur - 0.08 * u) / 0.92;
            p_cur = p_prev;
            v_cur = v_prev;
        }
        let mut fp = p_cur;
        let mut fv = v_cur;
        let mut out = Vec::with_capacity(9);
        out.push((fp, 0));
        for &a in &actions {
            (fp, fv) = phys_step(fp, fv, a);
            out.push((fp, a));
        }
        out
    };
    let pref_b_pos = build_brake_prefix(0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let pref_b_neg = build_brake_prefix(-0.40, [1, 0, 1, 0, 1, 0, 1, 1]);

    let rows_4a = par_map_seeds(16, |s| {
        let seed = 9148 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 4019 + 1;
        let mut p = 0.0f64;
        let mut v = 0.0f64;
        ag.step_observe(&[p], None);
        for t in 0..8_192usize {
            let a = (rng_u64(&mut er) & 1) as usize;
            (p, v) = phys_step(p, v, a);
            let term = t % 128 == 127;
            ag.step_transition(a, 0.0, &[p], term, true);
            if term {
                p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                ag.step_observe(&[p], None);
            }
        }

        let vj = to_json(&ag);
        let ext = as_u64_vec(&vj["model"]["ext_active_ids"]);
        let m = ext.len();
        let mut traces = vec![Vec::with_capacity(512); m];
        let mut obs_err = Vec::with_capacity(512);
        let mut act_rec = Vec::with_capacity(512);
        let mut fr = ag.clone();
        let mut tr_rng = seed * 9991 + 5;
        let (mut tp, mut tv) = (0.0f64, 0.0f64);
        fr.reset_episode();
        fr.step_observe(&[tp], None);
        for t in 0..512usize {
            for (k, &id) in ext.iter().enumerate() {
                traces[k].push(fr.unit_state(id).unwrap_or(0.0));
            }
            let a = (rng_u64(&mut tr_rng) & 1) as usize;
            let pred_p = fr.query_next_obs(a).unwrap()[0];
            (tp, tv) = phys_step(tp, tv, a);
            obs_err.push(tp - pred_p);
            act_rec.push(a);
            let term = t % 128 == 127;
            fr.step_transition(a, 0.0, &[tp], term, false);
            if term {
                tp = 0.8 * (2.0 * rng_f64(&mut tr_rng) - 1.0);
                tv = 0.6 * (2.0 * rng_f64(&mut tr_rng) - 1.0);
                fr.step_observe(&[tp], None);
            }
        }

        let mut best_pair = None;
        let mut best_abs_r = -1.0f64;
        for i in 0..m {
            for j in (i + 1)..m {
                let mx = traces[i].iter().sum::<f64>() / 512.0;
                let my = traces[j].iter().sum::<f64>() / 512.0;
                let (mut vx, mut vy, mut cov) = (0.0, 0.0, 0.0);
                for t in 0..512 {
                    let dx = traces[i][t] - mx;
                    let dy = traces[j][t] - my;
                    vx += dx * dx;
                    vy += dy * dy;
                    cov += dx * dy;
                }
                if vx > 1e-12 && vy > 1e-12 {
                    let r = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);
                    if r.abs() > best_abs_r {
                        best_abs_r = r.abs();
                        best_pair = Some((i, j, r));
                    }
                }
            }
        }

        let eval_agent = |cand: &UnifiedDynAgent| -> (bool, f64) {
            let eval_pref = |pref: &[(f64, usize)]| -> usize {
                let mut ev = cand.clone();
                ev.reset_episode();
                ev.step_observe(&[pref[0].0], None);
                for &(np, a) in pref.iter().skip(1) {
                    ev.step_transition(a, 0.0, &[np], false, false);
                }
                mpc_rollout(&ev, 0.0, H)
            };
            let both_ok = eval_pref(&pref_b_pos) == 0 && eval_pref(&pref_b_neg) == 1;
            let mut ev = cand.clone();
            ev.reset_episode();
            let (mut cp, mut cv) = (0.0, 0.0);
            ev.step_observe(&[cp], None);
            let mut err_sum = 0.0;
            for t in 0..256usize {
                let goal = if t < 128 { 0.45 } else { -0.45 };
                let a = mpc_rollout(&ev, goal, H);
                (cp, cv) = phys_step(cp, cv, a);
                ev.step_transition(a, 0.0, &[cp], false, false);
                err_sum += (cp - goal).abs();
            }
            (both_ok, err_sum / 256.0)
        };

        let (base_ok, base_mae) = eval_agent(&ag);
        let perm_ag = apply_basis_permutation(&ag, true);
        let (perm_ok, perm_mae) = eval_agent(&perm_ag);

        let (corr, lo1, lo2, lo12, merged_ok, merged_mae) = if let Some((i, j, r)) = best_pair {
            let sign = if r >= 0.0 { 1.0 } else { -1.0 };
            let units = ag.units();
            let u1 = units.iter().find(|u| u.id == ext[i]).unwrap();
            let u2 = units.iter().find(|u| u.id == ext[j]).unwrap();
            let wo0 = as_f64_vec(&vj["model"]["obs_core"][0][0]["w"]);
            let wo1 = as_f64_vec(&vj["model"]["obs_core"][1][0]["w"]);
            let (mut d1, mut d2, mut d12) = (0.0, 0.0, 0.0);
            for t in 0..512 {
                let wo = if act_rec[t] == 0 { &wo0 } else { &wo1 };
                let e = obs_err[t];
                let z1 = wo[1 + i] * (traces[i][t] - u1.x_mean);
                let z2 = wo[1 + j] * (traces[j][t] - u2.x_mean);
                d1 += z1 * (2.0 * e + z1);
                d2 += z2 * (2.0 * e + z2);
                d12 += (z1 + z2) * (2.0 * e + z1 + z2);
            }
            let merged = merge_active_pair(&ag, ext[i], ext[j], sign, true, "keep");
            let (mok, mmae) = eval_agent(&merged);
            (r, d1 / 512.0, d2 / 512.0, d12 / 512.0, mok, mmae)
        } else {
            (0.0, 0.0, 0.0, 0.0, base_ok, base_mae)
        };

        (
            corr, lo1, lo2, lo12, base_ok, base_mae, perm_ok, perm_mae, merged_ok, merged_mae,
        )
    });

    let (mut base_cnt, mut perm_cnt, mut merge_cnt) = (0usize, 0, 0);
    let (mut sb, mut sp, mut sm, mut max_pd) = (0.0, 0.0, 0.0, 0.0f64);
    let (mut mc, mut m1, mut m2, mut m12) = (0.0, 0.0, 0.0, 0.0);
    for r in &rows_4a {
        if r.4 {
            base_cnt += 1;
        }
        if r.6 {
            perm_cnt += 1;
        }
        if r.8 {
            merge_cnt += 1;
        }
        sb += r.5 / 16.0;
        sp += r.7 / 16.0;
        sm += r.9 / 16.0;
        max_pd = max_pd.max((r.5 - r.7).abs());
        mc += r.0.abs() / 16.0;
        m1 += r.1 / 16.0;
        m2 += r.2 / 16.0;
        m12 += r.3 / 16.0;
    }
    println!("  Baseline          : Pair-B={base_cnt:>2}/16 | 256-step MAE={sb:.5}");
    println!(
        "  T1-Perm (Full+Uni): Pair-B={perm_cnt:>2}/16 | 256-step MAE={sp:.5} | max |MAE diff|={max_pd:.2e}"
    );
    println!(
        "  MergeHighestCorr  : Pair-B={merge_cnt:>2}/16 | 256-step MAE={sm:.5} (mean pair |r|={mc:.4})"
    );
    println!(
        "  Mean Obs LOO delta: u1={m1:+.5}, u2={m2:+.5}, JOINT={m12:+.5} (vs 810019 exact dup JOINT ~ -0.00103!)"
    );

    println!(
        "\n========================================================================================================="
    );
    println!(
        "T4B: NEAR-COLLINEAR NOISE PAIR -- 810000/L1 -> F3@3072 & @4096 (exact 3-step Auto MPC trajectory)"
    );
    println!(
        "========================================================================================================="
    );

    let early_810k = run_early_life_exact(810_000, EarlyLife::CozySuccess);
    for at_step in [3072usize, 4096usize] {
        let (ag, env) = advance_future_to(810_000, &early_810k, UnseenFuture::PureNoise, at_step);
        let v = to_json(&ag);
        let ext = as_u64_vec(&v["model"]["ext_active_ids"]);
        let units = ag.units();
        println!("  [810000/L1->F3@{at_step}] ext_active_ids={ext:?}");
        for &id in &ext {
            if let Some(u) = units.iter().find(|u| u.id == id) {
                println!(
                    "    unit #{id}: j={:?} k={:?} l={:?} alpha={:.6} state={:+.5} mean={:+.5}",
                    u.j, u.k, u.l, u.alpha, u.state, u.x_mean
                );
            }
        }
        let mut best_pair = None;
        let mut best_abs_r = -1.0f64;
        for i in 0..ext.len() {
            for j in (i + 1)..ext.len() {
                let loo = measure_pair_loo_frozen(&ag, ext[i], ext[j], &env, 1024);
                if loo.0.abs() > best_abs_r {
                    best_abs_r = loo.0.abs();
                    best_pair = Some((ext[i], ext[j], loo));
                }
            }
        }
        if let Some((id1, id2, loo)) = best_pair {
            let sign = if loo.0 >= 0.0 { 1.0 } else { -1.0 };
            println!(
                "  Top pair #{id1} & #{id2}: corr={:.6} | LOO_R=({:+.5}, {:+.5}, JOINT={:+.5}) | LOO_O=({:+.5}, {:+.5}, JOINT={:+.5})",
                loo.0, loo.1, loo.2, loo.3, loo.4, loo.5, loo.6
            );
            let perm = apply_basis_permutation(&ag, true);
            let req = apply_raw_weight_equalize(&ag, id1, id2, sign, false);
            let mrg = merge_active_pair(&ag, id1, id2, sign, true, "eff_clamped");
            let rp = compare_surfaces(&ag, &perm, true);
            let rr = compare_surfaces(&ag, &req, true);
            let rm = compare_surfaces(&ag, &mrg, true);
            let dp = eval_1step_and_256step(&ag, &perm, &env, 256);
            let dr = eval_1step_and_256step(&ag, &req, &env, 256);
            let dm = eval_1step_and_256step(&ag, &mrg, &env, 256);
            println!(
                "    T1-Perm : s0_raw={:.2e} s0_calGD={:.2e} s0_rollA={:.2e} | 1stRaw={:.2e} 256Raw={:.2e} 256MPCflp={}/256",
                rp.s1_raw_r_diff,
                rp.s2_cal_gd_diff,
                rp.s3_roll_r_auto,
                dp.0.s1_raw_r_diff,
                dp.1,
                dp.3
            );
            println!(
                "    RawEq   : s0_raw={:.2e} s0_calGD={:.2e} s0_rollA={:.2e} | 1stRaw={:.2e} 256Raw={:.2e} 256MPCflp={}/256",
                rr.s1_raw_r_diff,
                rr.s2_cal_gd_diff,
                rr.s3_roll_r_auto,
                dr.0.s1_raw_r_diff,
                dr.1,
                dr.3
            );
            println!(
                "    MergeInf: s0_raw={:.2e} s0_calGD={:.2e} s0_rollA={:.2e} | 1stRaw={:.2e} 256Raw={:.2e} 256MPCflp={}/256",
                rm.s1_raw_r_diff,
                rm.s2_cal_gd_diff,
                rm.s3_roll_r_auto,
                dm.0.s1_raw_r_diff,
                dm.1,
                dm.3
            );
        }
    }
}

// ============================================================================
// T5: Latent Rollout Dormant Read-Boundary Audit (V36-75 x D235-286)
// ============================================================================

fn audit_latent_dormant_boundary(ag: &UnifiedDynAgent) -> (bool, bool, f64, bool, f64, bool) {
    let snap = FastSnap::from_agent(ag);
    let mut d_k0 = false;
    let mut d_k12 = false;
    let mut max_diff_zero = 0.0f64;
    let mut max_diff_obs = 0.0f64;
    let mut best_nat = [f64::NEG_INFINITY; 2];
    let mut best_zero = [f64::NEG_INFINITY; 2];
    let mut best_obs = [f64::NEG_INFINITY; 2];

    for a0 in 0..2 {
        for a1 in 0..2 {
            for a2 in 0..2 {
                let plan = [a0, a1, a2];
                let disc = [1.0, 0.9, 0.81];
                let mut rv_lat = ag.start_rollout_mode(RolloutMode::Latent);
                let mut rv_of = ag.start_rollout_mode(RolloutMode::ObsFed);
                let (mut val_nat, mut val_zero, mut val_obs) = (0.0, 0.0, 0.0);
                for k in 0..3 {
                    let act = plan[k];
                    let inc_lat = snap.eval_inc_cal_rv(&rv_lat, act);
                    let inc_of = snap.eval_inc_cal_rv(&rv_of, act);
                    let st_lat = rv_lat.step(act);
                    let st_of = rv_of.step(act);
                    let d_lat = st_lat.pred_reward - inc_lat;
                    let d_of = st_of.pred_reward - inc_of;
                    if k == 0 && d_lat.abs() > 1e-12 {
                        d_k0 = true;
                    }
                    if k >= 1 && d_lat.abs() > 1e-12 {
                        d_k12 = true;
                    }
                    let r_nat = st_lat.pred_reward;
                    let r_zero = if k == 0 { r_nat } else { inc_lat };
                    let r_obs = if k == 0 { r_nat } else { inc_lat + d_of };
                    if k >= 1 {
                        max_diff_zero = max_diff_zero.max((r_nat - r_zero).abs());
                        max_diff_obs = max_diff_obs.max((r_nat - r_obs).abs());
                    }
                    val_nat += disc[k] * r_nat;
                    val_zero += disc[k] * r_zero;
                    val_obs += disc[k] * r_obs;
                }
                best_nat[a0] = best_nat[a0].max(val_nat);
                best_zero[a0] = best_zero[a0].max(val_zero);
                best_obs[a0] = best_obs[a0].max(val_obs);
            }
        }
    }
    let pick = |b: [f64; 2]| -> i32 {
        if (b[0] - b[1]).abs() <= 1e-12 {
            0
        } else if b[1] > b[0] {
            1
        } else {
            -1
        }
    };
    (
        d_k0,
        d_k12,
        max_diff_zero,
        pick(best_nat) != pick(best_zero),
        max_diff_obs,
        pick(best_nat) != pick(best_obs),
    )
}

#[test]
fn t5_latent_rollout_dormant_read_boundary() {
    println!(
        "\n========================================================================================================="
    );
    println!(
        "T5: LATENT ROLLOUT READ-BOUNDARY AUDIT (V36-75 x D235-286) -- 24 seeds L4 -> F1, F2, F5, F6 (every 32 steps)"
    );
    println!(
        "========================================================================================================="
    );

    let futs = [
        (UnseenFuture::ShiftedInertial, "F1:ShiftInert"),
        (UnseenFuture::TrapThenStorm, "F2:Trap+Storm"),
        (UnseenFuture::Bootstrap4Way, "F5:Boot4Way  "),
        (UnseenFuture::ChannelTransplant, "F6:ChanShift "),
    ];

    let per_seed = par_map_seeds(24, |s| {
        let seed = 810_000 + (s as u64);
        let early = run_early_life_exact(seed, EarlyLife::CompositionalScaffold);
        let mut out = Vec::with_capacity(futs.len());
        for &(fut, _) in &futs {
            let mut ag = early.clone();
            let mut env = FutureEnv::new(seed, fut);
            let mut tot = [0usize; 8];
            let mut max_dz = 0.0f64;
            let mut max_do = 0.0f64;
            let mut max_al = 0.0f64;
            let mut max_bf_end = 0.0f64;
            let mut worst_info = String::new();

            for t in 0..FUTURE_STEPS {
                if t % 32 == 0 {
                    tot[0] += 1;
                    let pref_lat = ag.stats().prefer_latent_rollout;
                    if pref_lat {
                        tot[1] += 1;
                    }
                    let (_dk0, dk12, dz, fz, dobs, fobs) = audit_latent_dormant_boundary(&ag);
                    if dk12 {
                        tot[2] += 1;
                        if dz > max_dz && dz > 5.0 {
                            let vj = to_json(&ag);
                            let mut max_q = 0.0f64;
                            let mut max_bf = 0.0f64;
                            let mut dm_uid = 0u64;
                            for e in vj["model"]["dormant"]["entries"].as_array().unwrap() {
                                let bf: f64 = as_f64_vec(&e["b_fast"])
                                    .into_iter()
                                    .map(f64::abs)
                                    .fold(0.0, f64::max);
                                if bf > max_bf {
                                    max_bf = bf;
                                    dm_uid = e["unit_id"].as_u64().unwrap_or(0);
                                }
                            }
                            if let Some(u) = vj["model"]["units"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .find(|u| u["id"].as_u64() == Some(dm_uid))
                            {
                                max_q = as_f64_vec(&u["q_proj"])
                                    .into_iter()
                                    .map(f64::abs)
                                    .fold(0.0, f64::max);
                            }
                            worst_info = format!(
                                "seed={seed} t={t} pref_lat={pref_lat} dz={dz:.2} dobs={dobs:.2} dorm_u=#{dm_uid} max|b_fast|={max_bf:.2} max|q_proj|={max_q:.2}"
                            );
                        }
                        max_dz = max_dz.max(dz);
                        max_do = max_do.max(dobs);
                        if fz {
                            tot[4] += 1;
                        }
                        if fobs {
                            tot[6] += 1;
                        }
                        if pref_lat {
                            tot[3] += 1;
                            max_al = max_al.max(dz.max(dobs));
                            if fz {
                                tot[5] += 1;
                            }
                            if fobs {
                                tot[7] += 1;
                            }
                        }
                    }
                }
                let (act, probs) = act_mpc_auto_step(&ag, &mut env.prng);
                let (no, r) = env.step_env(act);
                ag.step_transition_with_policy(act, Some(&probs), r, &no, false, true);
            }
            let vj_end = to_json(&ag);
            for e in vj_end["model"]["dormant"]["entries"].as_array().unwrap() {
                for bf in as_f64_vec(&e["b_fast"]) {
                    max_bf_end = max_bf_end.max(bf.abs());
                }
            }
            out.push((tot, max_dz, max_do, max_al, max_bf_end, worst_info));
        }
        out
    });

    println!(
        "{:<14} | {:>6} {:>7} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9} | {:>8} {:>8} {:>8} {:>8}",
        "Future (L4)",
        "Samples",
        "AutoLat",
        "Stale(All)",
        "Stale(AL)",
        "Flp0(All)",
        "Flp0(AL)",
        "FlpO(All)",
        "FlpO(AL)",
        "MaxDZ",
        "MaxDO",
        "MaxAL",
        "Max|bf|"
    );
    println!("{}", "-".repeat(144));
    for (fi, &(_, fname)) in futs.iter().enumerate() {
        let mut tot = [0usize; 8];
        let (mut mdz, mut mdo, mut mal, mut mbf) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut top_msg = String::new();
        for row in &per_seed {
            let (t, dz, dobs, al, bf_e, ref msg) = row[fi];
            for i in 0..8 {
                tot[i] += t[i];
            }
            if dz > mdz && !msg.is_empty() {
                top_msg = msg.clone();
            }
            mdz = mdz.max(dz);
            mdo = mdo.max(dobs);
            mal = mal.max(al);
            mbf = mbf.max(bf_e);
        }
        println!(
            "{:<14} | {:>6} {:>7} | {:>9} {:>9} | {:>9} {:>9} | {:>9} {:>9} | {:>8.4} {:>8.4} {:>8.4} {:>8.3}",
            fname,
            tot[0],
            tot[1],
            tot[2],
            tot[3],
            tot[4],
            tot[5],
            tot[6],
            tot[7],
            mdz,
            mdo,
            mal,
            mbf
        );
        if !top_msg.is_empty() {
            println!("   [Worst Spike] {top_msg}");
        }
        assert_eq!(
            tot[2], 0,
            "P0-2 violated on {fname}: stale Latent k>=1 dormant reads = {}",
            tot[2]
        );
        assert!(
            mdz <= 1e-12,
            "P0-2 violated on {fname}: max |d_dorm(Latent, k>=1)| = {mdz:.3e}"
        );
        assert!(
            mbf < 100.0,
            "P0-1 violated on {fname}: max |b_fast| at end = {mbf:.3}"
        );
    }
}
