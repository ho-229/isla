//! Stage 14.1 Confirmatory Suite (`32400..=32447`, 48 Strictly Unseen Seeds):
//! Unified deployment equations (Debts #1-#3), non-colliding spatial recruitment, and
//! divisive-normalization Mixture-of-Experts (`docs/SPEC-STAGE14.1.md`).

mod part_b;

#[cfg(test)]
mod dev_tests;

use isla_core::{MetaPhaseConfig, MetaPhasePoolAgent, PeerLesion};

use super::{par_map_seeds, rng_f64, rng_sign, rng_u64};

pub(super) const S141_SEED_BASE: u64 = 32_400;
pub(super) const N48: usize = 48;
pub(super) const N24: usize = 24;

#[inline]
pub(super) fn r_sign(s: &mut u64) -> f64 {
    rng_sign(s)
}

#[inline]
pub(super) fn r_uni(s: &mut u64) -> f64 {
    2.0 * rng_f64(s) - 1.0
}

#[inline]
pub(super) fn r_gauss(s: &mut u64) -> f64 {
    let u1 = rng_f64(s).clamp(1e-12, 1.0 - 1e-12);
    let u2 = rng_f64(s);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

pub(super) fn mean_f(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for v in xs {
        if v.is_finite() {
            s += v;
            n += 1;
        }
    }
    if n > 0 { s / n as f64 } else { f64::NAN }
}

pub(super) fn pick_eps(q: &[f64], eps: f64, pr: &mut u64) -> usize {
    let k = q.len();
    let mx = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mn = q.iter().copied().fold(f64::INFINITY, f64::min);
    if !mx.is_finite() || (mx - mn).abs() <= 1e-12 {
        return (rng_u64(pr) as usize) % k;
    }
    let best = q
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    if rng_f64(pr) < eps {
        (rng_u64(pr) as usize) % k
    } else {
        best
    }
}

pub(super) fn pick_eps_pi(q: &[f64], eps: f64, pr: &mut u64) -> (usize, Vec<f64>) {
    let k = q.len();
    let mx = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mn = q.iter().copied().fold(f64::INFINITY, f64::min);
    let tied = !mx.is_finite() || (mx - mn).abs() <= 1e-12;
    let best = q
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    let mut pi = vec![if tied { 1.0 / k as f64 } else { eps / k as f64 }; k];
    if !tied {
        pi[best] += 1.0 - eps;
    }
    let act = if tied || rng_f64(pr) < eps {
        (rng_u64(pr) as usize) % k
    } else {
        best
    };
    (act, pi)
}

pub(super) fn greedy_best(q: &[f64]) -> Option<usize> {
    let mx = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mn = q.iter().copied().fold(f64::INFINITY, f64::min);
    if !mx.is_finite() || (mx - mn).abs() <= 1e-12 {
        None
    } else {
        q.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
    }
}

pub(super) fn greedy_hit(q: &[f64], want: usize) -> f64 {
    match greedy_best(q) {
        None => 0.5,
        Some(b) => f64::from(b == want),
    }
}

pub(super) fn paired_ci(diffs: &[f64]) -> (f64, f64, f64, usize, usize) {
    let n = diffs.len();
    let mean = diffs.iter().sum::<f64>() / n as f64;
    let w = diffs.iter().filter(|&&d| d > 1e-12).count();
    let l = diffs.iter().filter(|&&d| d < -1e-12).count();
    let mut rng = 0x2468_ace1_1357_9bdfu64;
    let mut b = Vec::with_capacity(4_000);
    for _ in 0..4_000 {
        let mut s = 0.0;
        for _ in 0..n {
            s += diffs[(rng_u64(&mut rng) as usize) % n];
        }
        b.push(s / n as f64);
    }
    b.sort_by(|x, y| x.total_cmp(y));
    (mean, b[100], b[3900], w, l)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum XorPulse {
    Motor,
    B,
    C,
}

pub(super) fn obs_xor(
    p: f64,
    v: f64,
    signs: &[f64; 5],
    xb: &[f64; 2],
    pulse: XorPulse,
) -> [f64; 11] {
    let (m0, m2) = (xb[0], xb[1]);
    let (m1, m3) = match pulse {
        XorPulse::Motor => (m0, m2),
        XorPulse::B => (-m0, m2),
        XorPulse::C => (-m0, -m2),
    };
    [
        p, v, signs[0], signs[1], signs[2], signs[3], signs[4], m0, m1, m2, m3,
    ]
}

pub(super) fn eval_xor_cf(ag: &MetaPhasePoolAgent, seed: u64) -> (f64, f64, f64, f64) {
    let mut rng = seed * 99_137 + 7;
    let (mut bok, mut cok, mut both, mut dok) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..64 {
        let mut signs: [f64; 5] = std::array::from_fn(|_| r_sign(&mut rng));
        signs[4] = -1.0;
        let xb = [r_sign(&mut rng), r_sign(&mut rng)];
        let sb = if signs[0] * signs[1] > 0.0 { 1.0 } else { -1.0 };
        let sc = -sb;
        let (mut ab, mut ac) = (ag.clone(), ag.clone());
        ab.step_transition_vec(
            &[0.0, 0.0],
            None,
            None,
            &obs_xor(0.46, 0.0, &signs, &xb, XorPulse::B),
            false,
        );
        ac.step_transition_vec(
            &[0.0, 0.0],
            None,
            None,
            &obs_xor(0.46, 0.0, &signs, &xb, XorPulse::C),
            false,
        );
        let (qb, qc) = (ab.query_q_values(), ac.query_q_values());
        let (dqb, dqc) = (qb[1] - qb[0], qc[1] - qc[0]);
        let (bh, ch) = (sb * dqb > 1e-12, sc * dqc > 1e-12);
        if bh {
            bok += 1.0;
        }
        if ch {
            cok += 1.0;
        }
        if bh && ch {
            both += 1.0;
        }
        if sc * (dqc - dqb) > 1e-12 {
            dok += 1.0;
        }
    }
    (
        100.0 * bok / 64.0,
        100.0 * cok / 64.0,
        100.0 * both / 64.0,
        100.0 * dok / 64.0,
    )
}

fn check_shared_eq_debts_seed(seed: u64) -> bool {
    // Debt 1: closed action-0 observation gate must not leak into 3-step rollout.
    let mut cfg1 = MetaPhaseConfig::new(2, 2, seed + 10);
    cfg1.num_assemblies = 8;
    let mut ag1 = MetaPhasePoolAgent::new(cfg1);
    let mut er1 = seed * 31_337 + 17;
    let (mut p, mut v) = (0.0f64, 0.0f64);
    ag1.step_observe(&[p, v]);
    for _ in 0..384 {
        let a = (rng_u64(&mut er1) & 1) as usize;
        v = (0.85 * v + 0.15 * (2.0 * a as f64 - 1.0)).clamp(-1.0, 1.0);
        p = (0.88 * p + 0.12 * v + 0.01 * r_uni(&mut er1)).clamp(-1.0, 1.0);
        let r = (1.0 - 2.0 * (p - 0.45).powi(2)).clamp(0.0, 1.0);
        ag1.step_transition_with_policy(a, Some(&[0.5, 0.5]), Some(r), &[p, v], true);
    }
    let mut j1: serde_json::Value = serde_json::from_slice(&ag1.to_bytes().unwrap()).unwrap();
    for ch in 0..2 {
        for row in j1["rt"]["h_act"][ch].as_array_mut().unwrap() {
            row[0] = serde_json::json!(-0.40);
            row[1] = serde_json::json!(0.40);
        }
    }
    let ag1_a = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&j1).unwrap()).unwrap();
    for asm in j1["model"]["asms"].as_array_mut().unwrap() {
        for ch in 0..2 {
            for w in asm["rls_d"][ch][0]["w"].as_array_mut().unwrap() {
                *w = serde_json::json!(w.as_f64().unwrap() + 1.5);
            }
        }
    }
    let ag1_b = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&j1).unwrap()).unwrap();
    let d1_diff = (ag1_a.query_plan_values(3)[0] - ag1_b.query_plan_values(3)[0]).abs();

    // Debt 2: lesioned query shares full TD + rollout path.
    let q_live = ag1_a.query_q_values();
    let q_noop = ag1_a.query_q_values_lesioned(PeerLesion {
        max_lat_passes: Some(2),
        ..Default::default()
    });
    let d2_noop = (q_live[0] - q_noop[0])
        .abs()
        .max((q_live[1] - q_noop[1]).abs());
    let mut j2 = j1;
    j2["model"]["cfg"]["enable_td"] = serde_json::json!(false);
    let ag1_notd = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&j2).unwrap()).unwrap();
    let q_notd = ag1_notd.query_q_values_lesioned(PeerLesion {
        max_lat_passes: Some(2),
        ..Default::default()
    });
    let d2_td = ((q_noop[1] - q_noop[0]) - (q_notd[1] - q_notd[0])).abs();

    // Debt 3: k_active=1 fixed-origin matches real deployed settlement + executed withdraws.
    let mut cfg3 = MetaPhaseConfig::new(3, 2, seed + 20);
    cfg3.num_assemblies = 10;
    cfg3.k_active = 1;
    let mut ag3 = MetaPhasePoolAgent::new(cfg3);
    let mut er3 = seed * 19_137 + 11;
    let mut o3 = [r_sign(&mut er3), r_sign(&mut er3), r_sign(&mut er3)];
    ag3.step_observe(&o3);
    for _ in 0..384 {
        let a = (rng_u64(&mut er3) & 1) as usize;
        let rw = if a == 1 { o3[0] } else { 0.8 * o3[1] };
        o3 = [r_sign(&mut er3), r_sign(&mut er3), r_sign(&mut er3)];
        ag3.step_transition_with_policy(a, Some(&[0.5, 0.5]), Some(rw), &o3, true);
    }
    let mut pre3 = ag3.clone();
    pre3.reset_episode();
    let (abs0_pre, dep0_pre) = (
        pre3.query_fixed_origin_abs_pred(0),
        pre3.query_deployed_reward_pred(&[1.0, 0.0]),
    );
    for _ in 0..512 {
        let wn = 3.0 * r_sign(&mut er3);
        o3 = [r_sign(&mut er3), r_sign(&mut er3), r_sign(&mut er3)];
        ag3.step_transition_with_policy(1, Some(&[0.0, 1.0]), Some(wn), &o3, true);
    }
    let mut post3 = ag3.clone();
    post3.reset_episode();
    let d3_drift = (post3.query_fixed_origin_abs_pred(0) - abs0_pre)
        .abs()
        .max((post3.query_deployed_reward_pred(&[1.0, 0.0]) - dep0_pre).abs());
    let d3_wd = ag3.query_action_gate(1) < 0.25;

    d1_diff == 0.0 && d2_noop == 0.0 && d2_td > 1e-6 && d3_drift == 0.0 && d3_wd
}

fn run_r141_1() -> bool {
    println!(
        "\n--- R141-1: Unified Equations, Fixed P0-3 Terminal, Spatial No-Collapse, & Hard Contracts ({S141_SEED_BASE}..={}) ---",
        S141_SEED_BASE + (N48 as u64) - 1
    );
    let rows = par_map_seeds(N48, |idx| {
        let seed = S141_SEED_BASE + idx as u64;
        let debts_ok = check_shared_eq_debts_seed(seed);

        // 1b. Fixed P0-3 consistent terminal + reward=None TD elig decay + missing obs != 0.
        let mut cfg3 = MetaPhaseConfig::new(2, 2, seed + 300);
        cfg3.num_assemblies = 10;
        let mut a3 = MetaPhasePoolAgent::new(cfg3.clone());
        let mut r3 = seed * 5101 + 19;
        let mut o3 = [r_sign(&mut r3), r_sign(&mut r3)];
        a3.step_observe(&o3);
        for _ in 0..128 {
            let a = (rng_u64(&mut r3) & 1) as usize;
            let rw = if (a == 1) == (o3[0] > 0.0) { 1.0 } else { -1.0 };
            o3 = [r_sign(&mut r3), r_sign(&mut r3)];
            a3.step_transition_with_policy(a, Some(&[0.5, 0.5]), Some(rw), &o3, true);
        }
        let mut a_term = a3.clone();
        let last_o3_0 = o3[0];
        let elig_built = a3.stats().max_elig_j > 0.5;
        for _ in 0..128 {
            let a = (rng_u64(&mut r3) & 1) as usize;
            o3 = [r_sign(&mut r3), r_sign(&mut r3)];
            a3.step_transition_with_policy(a, Some(&[0.5, 0.5]), None, &o3, true);
        }
        let elig_decayed = a3.stats().max_elig_j < 1e-12;
        let mut a_none = MetaPhasePoolAgent::new(cfg3.clone());
        let mut a_zero = MetaPhasePoolAgent::new(cfg3);
        a_none.step_observe_masked_dt(&[Some(1.0), Some(0.5)], 1.0);
        a_zero.step_observe_masked_dt(&[Some(1.0), Some(0.5)], 1.0);
        for _ in 0..48 {
            a_none.step_transition_masked_dt(
                &[1.0, 0.0],
                Some(&[0.5, 0.5]),
                Some(0.0),
                &[None, Some(0.5)],
                1.0,
                false,
                true,
            );
            a_zero.step_transition_masked_dt(
                &[1.0, 0.0],
                Some(&[0.5, 0.5]),
                Some(0.0),
                &[Some(0.0), Some(0.5)],
                1.0,
                false,
                true,
            );
        }
        let jn: serde_json::Value = serde_json::from_slice(&a_none.to_bytes().unwrap()).unwrap();
        let jz: serde_json::Value = serde_json::from_slice(&a_zero.to_bytes().unwrap()).unwrap();
        let miss_ok = jn["model"]["ch_stats"][0]["n"].as_u64().unwrap() == 0
            && jz["model"]["ch_stats"][0]["n"].as_u64().unwrap() == 48;
        let elig_pre_term = a_term.stats().max_elig_j;
        let mass_pre: f64 = a_term.stats().asm_util_mass.iter().sum();
        let consistent_rw = if last_o3_0 > 0.0 { 1.0 } else { -1.0 };
        a_term.step_transition_masked_dt(
            &[0.0, 1.0],
            Some(&[0.5, 0.5]),
            Some(consistent_rw),
            &[Some(1.0), Some(-1.0)],
            1.0,
            true,
            true,
        );
        let term_ok = elig_pre_term > 0.5
            && a_term.stats().max_elig_j == 0.0
            && a_term.stats().asm_util_mass.iter().sum::<f64>() >= mass_pre;
        let p03_ok = elig_built && elig_decayed && miss_ok && term_ok;

        // 1c. Spatial recruitment no-collapse (`od = 11, k = 20`) + MoE non-overshoot.
        let mut ag_sp = MetaPhasePoolAgent::new(MetaPhaseConfig::new(11, 2, seed + 600));
        let mut rsp = seed * 6733 + 13;
        let draw_sp = |r: &mut u64| -> [f64; 11] {
            let (m0, m2) = (r_sign(r), r_sign(r));
            [
                0.46,
                0.0,
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                r_sign(r),
                m0,
                -m0,
                m2,
                m2,
            ]
        };
        let mut osp = draw_sp(&mut rsp);
        ag_sp.step_observe(&osp);
        for _ in 0..384 {
            osp = draw_sp(&mut rsp);
            ag_sp.step_transition_vec(&[0.0, 0.0], None, None, &osp, true);
        }
        let mut jsp: serde_json::Value =
            serde_json::from_slice(&ag_sp.to_bytes().unwrap()).unwrap();
        let sp_chs: Vec<u64> = jsp["rt"]["peers"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|p| p["sp_ch"].as_u64())
            .collect();
        // Verify divisive-norm MoE prevents 4x overshoot when 4 identical assemblies fire together.
        jsp["model"]["ch_stats"][11]["origin"] = serde_json::json!(0.24);
        jsp["model"]["ch_stats"][11]["mean"] = serde_json::json!(0.50);
        for m in 0..4 {
            jsp["rt"]["h_reflex"][11][m] = serde_json::json!(0.50);
            for w in jsp["model"]["asms"][m]["rls_v"][11]["w"]
                .as_array_mut()
                .unwrap()
            {
                *w = serde_json::json!(0.0);
            }
            jsp["model"]["asms"][m]["rls_v"][11]["w"][0] = serde_json::json!(0.26);
        }
        for m in 4..20 {
            jsp["rt"]["h_reflex"][11][m] = serde_json::json!(-0.40);
        }
        let ag_moe = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&jsp).unwrap()).unwrap();
        let moe_pred = ag_moe.query_deployed_reward_pred(&[0.0, 0.0]);
        let moe_ok = (moe_pred - 0.50).abs() < 1e-12;
        let sp_nocollapse_ok = (7u64..11).all(|d| sp_chs.contains(&d)) && moe_ok;

        // 1d. P0-1 reflow + P0-2 DetPi + 3-Action bus permutation + mid-life +100 shift.
        let mut cfg1 = MetaPhaseConfig::new(4, 2, seed + 100);
        cfg1.num_assemblies = 8;
        let mut a1 = MetaPhasePoolAgent::new(cfg1);
        let mut r1 = seed * 8191 + 5;
        a1.step_observe(&[1.0, 1.0, 1.0, 1.0]);
        for _ in 0..480 {
            let (a, b) = (r_sign(&mut r1), r_sign(&mut r1));
            let act = (rng_u64(&mut r1) & 1) as usize;
            a1.step_transition_with_policy(act, Some(&[0.5, 0.5]), Some(0.0), &[a, a, b, b], true);
        }
        let mut jv: serde_json::Value = serde_json::from_slice(&a1.to_bytes().unwrap()).unwrap();
        let peers = jv["rt"]["peers"].as_array().unwrap().clone();
        let (mut peers_01, mut owners_23) = (Vec::new(), Vec::new());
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
                let rw = asm["rls_sp"][d]["w"].as_array_mut().unwrap();
                rw[3] = serde_json::json!(0.0);
                rw[4] = serde_json::json!(0.0);
            }
        }
        let clean = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&jv).unwrap()).unwrap();
        let (mut d1, mut d2) = (clean.clone(), clean);
        d1.step_observe(&[1.0, -1.0, 1.0, 1.0]);
        d2.step_observe(&[1.0, -1.0, 1.0, -1.0]);
        let jd1: serde_json::Value = serde_json::from_slice(&d1.to_bytes().unwrap()).unwrap();
        let jd2: serde_json::Value = serde_json::from_slice(&d2.to_bytes().unwrap()).unwrap();
        let (bd1, bd2) = (
            jd1["rt"]["c_bus"].as_array().unwrap(),
            jd2["rt"]["c_bus"].as_array().unwrap(),
        );
        let mut p01_max = 0.0f64;
        for &own in &peers_01 {
            for k2 in 0..2 {
                let idx_b = own * ls + 2 + k2;
                p01_max = p01_max
                    .max((bd1[idx_b].as_f64().unwrap() - bd2[idx_b].as_f64().unwrap()).abs());
            }
        }
        let p01_ok = !peers_01.is_empty() && !owners_23.is_empty() && p01_max == 0.0;

        let mut cfg2 = MetaPhaseConfig::new(3, 2, seed + 200);
        cfg2.num_assemblies = 12;
        let mut a2 = MetaPhasePoolAgent::new(cfg2);
        let mut r2 = seed * 3137 + 13;
        let mut o2 = [r_sign(&mut r2), r_sign(&mut r2), r_sign(&mut r2)];
        a2.step_observe(&o2);
        for _ in 0..384 {
            let a = (rng_u64(&mut r2) & 1) as usize;
            let rw = if a == 1 { o2[0] } else { 0.8 * o2[1] };
            o2 = [r_sign(&mut r2), r_sign(&mut r2), r_sign(&mut r2)];
            a2.step_transition_with_policy(a, Some(&[0.5, 0.5]), Some(rw), &o2, true);
        }
        let mut o2_pre = a2.clone();
        o2_pre.reset_episode();
        let (d0_pre, q0_pre, abs0_pre, g0_pre, g1_pre) = (
            o2_pre.query_action_intercept(0),
            o2_pre.query_q_values()[0],
            o2_pre.query_fixed_origin_abs_pred(0),
            o2_pre.query_action_gate(0),
            o2_pre.query_action_gate(1),
        );
        let mut p02_drift = 0.0f64;
        for step_i in 0..768 {
            let wn = 3.0 * r_sign(&mut r2);
            o2 = [r_sign(&mut r2), r_sign(&mut r2), r_sign(&mut r2)];
            a2.step_transition_with_policy(1, Some(&[0.0, 1.0]), Some(wn), &o2, true);
            if step_i % 64 == 63 {
                let mut o2_now = a2.clone();
                o2_now.reset_episode();
                p02_drift = p02_drift
                    .max((o2_now.query_action_intercept(0) - d0_pre).abs())
                    .max((o2_now.query_q_values()[0] - q0_pre).abs())
                    .max((o2_now.query_fixed_origin_abs_pred(0) - abs0_pre).abs())
                    .max((o2_now.query_action_gate(0) - g0_pre).abs());
            }
        }
        let p02_lock_ok = g0_pre >= 0.5 && g1_pre >= 0.5 && p02_drift == 0.0;
        let p02_wd_ok = a2.query_action_gate(1) < 0.25;

        let mut cfg_p = MetaPhaseConfig::new(3, 3, seed + 400);
        cfg_p.num_assemblies = 12;
        let mut b1 = MetaPhasePoolAgent::new(cfg_p);
        let mut rp = seed * 9137 + 11;
        let mut op = [r_sign(&mut rp), r_sign(&mut rp), r_sign(&mut rp)];
        b1.step_observe(&op);
        for _ in 0..420 {
            let a = (rng_u64(&mut rp) % 3) as usize;
            let tgt = if op[0] > 0.0 {
                if op[1] > 0.0 { 1 } else { 2 }
            } else {
                0
            };
            let rw = if a == tgt { 1.0 } else { -0.5 };
            op = [r_sign(&mut rp), r_sign(&mut rp), r_sign(&mut rp)];
            b1.step_transition_with_policy(
                a,
                Some(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
                Some(rw),
                &op,
                true,
            );
        }
        let perm_bus_active = b1.stats().active_lateral_senders > 0;
        let mut jp: serde_json::Value = serde_json::from_slice(&b1.to_bytes().unwrap()).unwrap();
        let swap2 = |arr: &mut Vec<serde_json::Value>, i: usize, j: usize| arr.swap(i, j);
        {
            let m = jp.get_mut("model").unwrap();
            let act_off = m["act_off"].as_u64().unwrap() as usize;
            let lo = m["lat_off"].as_u64().unwrap() as usize;
            let lstr = m["lat_stride"].as_u64().unwrap() as usize;
            let k = m["asms"].as_array().unwrap().len();
            let n_ch = m["n_ch"].as_u64().unwrap() as usize;
            swap2(m["act_seen"].as_array_mut().unwrap(), 1, 2);
            swap2(m["act_ema"].as_array_mut().unwrap(), 1, 2);
            for asm in m["asms"].as_array_mut().unwrap() {
                for rch in asm["rls_d"].as_array_mut().unwrap() {
                    swap2(rch.as_array_mut().unwrap(), 1, 2);
                }
                for u in asm["units"].as_array_mut().unwrap() {
                    for key in ["w", "v", "q"] {
                        let arr = u[key].as_array_mut().unwrap();
                        swap2(arr, act_off + 1, act_off + 2);
                        for p in 0..k {
                            swap2(arr, lo + p * lstr + 1, lo + p * lstr + 2);
                        }
                    }
                    let fb = u["fb"].as_array_mut().unwrap();
                    for c in 0..n_ch {
                        swap2(fb, c * 4 + 1, c * 4 + 2);
                    }
                }
            }
            let rt = jp.get_mut("rt").unwrap();
            for ch_rows in rt["h_act"].as_array_mut().unwrap() {
                for row in ch_rows.as_array_mut().unwrap() {
                    swap2(row.as_array_mut().unwrap(), 1, 2);
                }
            }
            swap2(rt["last_u"].as_array_mut().unwrap(), 1, 2);
            let cbus = rt["c_bus"].as_array_mut().unwrap();
            for p in 0..k {
                swap2(cbus, p * lstr + 1, p * lstr + 2);
            }
            let ls_v = rt["last_s"].as_array_mut().unwrap();
            swap2(ls_v, act_off + 1, act_off + 2);
            for p in 0..k {
                swap2(ls_v, lo + p * lstr + 1, lo + p * lstr + 2);
            }
        }
        let mut b2 = MetaPhasePoolAgent::from_bytes(&serde_json::to_vec(&jp).unwrap()).unwrap();
        let mut max_perm = 0.0f64;
        for _ in 0..120 {
            let a1 = (rng_u64(&mut rp) % 3) as usize;
            let a2 = match a1 {
                1 => 2,
                2 => 1,
                x => x,
            };
            let rw = r_sign(&mut rp);
            op = [r_sign(&mut rp), r_sign(&mut rp), r_sign(&mut rp)];
            b1.step_transition_with_policy(
                a1,
                Some(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
                Some(rw),
                &op,
                true,
            );
            b2.step_transition_with_policy(
                a2,
                Some(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
                Some(rw),
                &op,
                true,
            );
            let (q1, q2) = (b1.query_q_values(), b2.query_q_values());
            max_perm = max_perm
                .max((q1[0] - q2[0]).abs())
                .max((q1[1] - q2[2]).abs())
                .max((q1[2] - q2[1]).abs());
        }

        let mut ash = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 2, seed + 500));
        let (mut ers, mut prs) = (seed * 7331 + 5, seed * 9103 + 11);
        let mut os = std::array::from_fn::<f64, 4, _>(|_| r_sign(&mut ers));
        ash.step_observe(&os);
        for _ in 0..1_536 {
            let want = usize::from(os[0] * os[1] > 0.0);
            let act = pick_eps(&ash.query_q_values(), 0.15, &mut prs);
            let r = if act == want { 1.0 } else { -1.0 };
            os = std::array::from_fn(|_| r_sign(&mut ers));
            ash.step_transition(act, r, &os, true);
        }
        let mut sh_hit = 0.0;
        for t in 0..2_048 {
            let want = usize::from(os[2] * os[3] > 0.0);
            let q = ash.query_q_values();
            if t >= 1_024 {
                sh_hit += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut prs);
            let r = if act == want { 101.0 } else { 99.0 };
            os = std::array::from_fn(|_| r_sign(&mut ers));
            ash.step_transition(act, r, &os, true);
        }
        let sh_acc = 100.0 * sh_hit / 1_024.0;
        (
            debts_ok,
            p03_ok,
            sp_nocollapse_ok,
            p01_ok,
            p01_max,
            p02_lock_ok,
            p02_drift,
            p02_wd_ok,
            perm_bus_active,
            max_perm,
            sh_acc,
        )
    });

    let debts_n = rows.iter().filter(|r| r.0).count();
    let p03_n = rows.iter().filter(|r| r.1).count();
    let sp_n = rows.iter().filter(|r| r.2).count();
    let p01_n = rows.iter().filter(|r| r.3).count();
    let p01_mx = rows.iter().map(|r| r.4).fold(0.0f64, f64::max);
    let p02_l = rows.iter().filter(|r| r.5).count();
    let p02_mx = rows.iter().map(|r| r.6).fold(0.0f64, f64::max);
    let p02_w = rows.iter().filter(|r| r.7).count();
    let perm_n = rows.iter().filter(|r| r.8).count();
    let perm_mx = rows.iter().map(|r| r.9).fold(0.0f64, f64::max);
    let sh_mean = mean_f(rows.iter().map(|r| r.10));
    let sh_90 = rows.iter().filter(|r| r.10 >= 90.0).count();

    println!("  1a [SharedEqDebts]  : ok={debts_n}/{N48}");
    println!("  1b [P0-3 FixedTerm] : ok={p03_n}/{N48}");
    println!("  1c [SpNoCollapse]   : ok={sp_n}/{N48}");
    println!(
        "  1d [P0-1/2/Perm/+100]: p01={p01_n}/{N48}({p01_mx:.3e}) p02_lock={p02_l}/{N48}({p02_mx:.3e}) wd={p02_w}/{N48} perm={perm_n}/{N48}({perm_mx:.3e}) shift={sh_mean:.2}% (>=90%:{sh_90}/{N48})"
    );
    let pass = debts_n == N48
        && p03_n == N48
        && sp_n == N48
        && p01_n == N48
        && p01_mx == 0.0
        && p02_l == N48
        && p02_mx == 0.0
        && p02_w >= 46
        && perm_n == N48
        && perm_mx < 1e-11
        && sh_mean >= 96.0
        && sh_90 >= 46;
    println!("  => R141-1: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

fn run_r141_2() -> bool {
    println!(
        "\n--- R141-2: Conditional Habit Overriding (90/10 B:C Paired Spatial Ablation) & SP2 ({S141_SEED_BASE}..={}) ---",
        S141_SEED_BASE + (N24 as u64) - 1
    );
    const G: f64 = 0.46;
    let run_90_10 = |seed: u64, bus_on: bool| -> (f64, f64, f64, f64) {
        let mut cfg = MetaPhaseConfig::new(11, 2, seed);
        cfg.enable_crystal_bus = bus_on;
        let mut ag = MetaPhasePoolAgent::new(cfg);
        let (mut er, mut pr) = (seed * 73_117 + 19, seed * 31_337 + 7);
        let sample = |er: &mut u64, pulse: XorPulse| -> ([f64; 11], usize) {
            let signs: [f64; 5] = std::array::from_fn(|_| r_sign(er));
            let xb = [r_sign(er), r_sign(er)];
            let want = usize::from(
                if pulse == XorPulse::C {
                    signs[0] * signs[1] * signs[4]
                } else {
                    signs[0] * signs[1]
                } > 0.0,
            );
            (obs_xor(G, 0.0, &signs, &xb, pulse), want)
        };
        let (mut o, mut want) = sample(&mut er, XorPulse::B);
        let mut cur_pulse = XorPulse::B;
        ag.step_observe(&o);
        for _ in 0..4_096 {
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = 0.25 + 0.5 * f64::from(act == want);
            let nxt = sample(&mut er, XorPulse::B);
            o = nxt.0;
            want = nxt.1;
            ag.step_transition(act, r, &o, true);
        }
        for _ in 0..12_288 {
            let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
            let r = if cur_pulse == XorPulse::C {
                0.25 + 0.75 * f64::from(act == want)
            } else {
                0.25 + 0.5 * f64::from(act == want)
            };
            cur_pulse = if rng_f64(&mut er) < 0.10 {
                XorPulse::C
            } else {
                XorPulse::B
            };
            let nxt = sample(&mut er, cur_pulse);
            o = nxt.0;
            want = nxt.1;
            ag.step_transition(act, r, &o, true);
        }
        eval_xor_cf(&ag, seed)
    };
    let rows_90 = par_map_seeds(N24, |idx| {
        let seed = S141_SEED_BASE + 1_000 + idx as u64;
        (run_90_10(seed, true), run_90_10(seed, false))
    });
    let b_full = mean_f(rows_90.iter().map(|r| r.0.0));
    let c_full = mean_f(rows_90.iter().map(|r| r.0.1));
    let both_full = mean_f(rows_90.iter().map(|r| r.0.2));
    let dir_full = mean_f(rows_90.iter().map(|r| r.0.3));
    let both_off = mean_f(rows_90.iter().map(|r| r.1.2));
    let diffs: Vec<f64> = rows_90.iter().map(|r| r.0.2 - r.1.2).collect();
    let (d_m, d_lo, d_hi, d_w, d_l) = paired_ci(&diffs);
    println!(
        "  2a [90/10 B:C Full] : B={b_full:.1}% C={c_full:.1}% Both={both_full:.1}% Dir={dir_full:.1}% | NoBus Both={both_off:.1}% | Full-NoBus={d_m:+.2}pp[{d_lo:+.2},{d_hi:+.2}]({d_w}/{d_l})"
    );

    // 2b. SP2 20% Anomaly
    let sp2 = par_map_seeds(N24, |idx| {
        let seed = S141_SEED_BASE + 2_000 + idx as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(5, 2, seed));
        let (mut er, mut pr) = (seed * 53_117 + 19, seed * 19_421 + 5);
        let draw = |r: &mut u64| -> ([f64; 5], bool, usize) {
            let x0 = (2.0 * rng_f64(r) - 1.0) * 0.85;
            let anom = rng_f64(r) < 0.20;
            let x1 = ((if anom { -0.85 } else { 0.85 }) * x0 + 0.08 * r_gauss(r)).clamp(-1.0, 1.0);
            let (x2, x3) = (r_sign(r), r_sign(r));
            let wn = r_gauss(r).clamp(-1.0, 1.0);
            let want = if anom {
                usize::from(x2 * x3 < 0.0)
            } else {
                usize::from(x2 * x3 > 0.0)
            };
            ([x0, x1, x2, x3, wn], anom, want)
        };
        let (mut o, mut anom, mut want) = draw(&mut er);
        ag.step_observe(&o);
        let (mut nn, mut hn, mut na, mut ha) = (0usize, 0usize, 0usize, 0usize);
        for t in 0..6_144 {
            let q = ag.query_q_values();
            if t >= 4_096 {
                let ok = greedy_best(&q) == Some(want);
                if anom {
                    na += 1;
                    if ok {
                        ha += 1;
                    }
                } else {
                    nn += 1;
                    if ok {
                        hn += 1;
                    }
                }
            }
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            let nxt = draw(&mut er);
            o = nxt.0;
            anom = nxt.1;
            want = nxt.2;
            ag.step_transition(act, r, &o, true);
        }
        (
            100.0 * hn as f64 / nn.max(1) as f64,
            100.0 * ha as f64 / na.max(1) as f64,
            ag.stats().spatial_r2[4],
        )
    });
    let (sp2_n, sp2_a, sp2_wn) = (
        mean_f(sp2.iter().map(|r| r.0)),
        mean_f(sp2.iter().map(|r| r.1)),
        mean_f(sp2.iter().map(|r| r.2)),
    );
    println!("  2b [SP2 Anomaly]    : Norm={sp2_n:.1}% Anom={sp2_a:.1}% spR2(WN)={sp2_wn:.4}");

    let pass = b_full >= 98.0
        && c_full >= 90.0
        && both_full >= 90.0
        && dir_full >= 98.0
        && d_m >= 40.0
        && d_lo > 0.0
        && sp2_n >= 96.0
        && sp2_a >= 70.0
        && sp2_wn < 0.05;
    println!("  => R141-2: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

fn run_r141_3() -> bool {
    println!(
        "\n--- R141-3: Natural Embodied ABC-XOR Funnel + Counterfactual & ABC-1/2 Regression ({S141_SEED_BASE}..={}) ---",
        S141_SEED_BASE + (N24 as u64) - 1
    );
    #[derive(Clone, Copy)]
    enum ObsMode {
        Natural,
        EqNorm,
        XorCue,
    }
    #[derive(Clone, Copy)]
    struct Draw {
        noise: f64,
        pulse: bool,
        high: bool,
        signs: [f64; 5],
        xor_base: [f64; 2],
    }
    let make_tape = |seed: u64, len: usize| -> Vec<Draw> {
        let mut st = seed.wrapping_mul(0xd1342543de82ef95);
        let mut xs = (seed ^ 0x55aa_1357_9bdf_2468).wrapping_mul(0x9e3779b97f4a7c15);
        let nxt = |s: &mut u64| {
            *s = s.wrapping_add(0x9e3779b97f4a7c15);
            let z = (*s ^ (*s >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
        };
        (0..len)
            .map(|_| Draw {
                noise: 0.02 * (nxt(&mut st) - 0.5),
                pulse: nxt(&mut st) < 0.45,
                high: nxt(&mut st) < 0.5,
                signs: std::array::from_fn(|_| if nxt(&mut st) < 0.5 { -1.0 } else { 1.0 }),
                xor_base: std::array::from_fn(|_| if nxt(&mut xs) < 0.5 { -1.0 } else { 1.0 }),
            })
            .collect()
    };

    let run_abc = |mode: ObsMode, seed_off: u64| {
        const T_ABC: usize = 24_576;
        const G: f64 = 0.46;
        par_map_seeds(N24, |i| {
            let seed = S141_SEED_BASE + seed_off + i as u64;
            let draws = make_tape(seed, T_ABC + 1);
            let od = match mode {
                ObsMode::Natural => 7,
                ObsMode::EqNorm => 9,
                ObsMode::XorCue => 11,
            };
            let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(od, 2, seed));
            let (mut p, mut v, mut hold, mut charge) = (0.0f64, 0.0f64, 0usize, 0.0f64);
            let mut pr = seed * 31_337 + 407;
            let obs_of = |p: f64, v: f64, d: &Draw, pulse: XorPulse| -> Vec<f64> {
                match mode {
                    ObsMode::Natural => {
                        let mut o = vec![p, v, 0.0, 0.0, 0.0, 0.0, 0.0];
                        if pulse != XorPulse::Motor {
                            o[2..6].copy_from_slice(&d.signs[..4]);
                        }
                        if pulse == XorPulse::C {
                            o[6] = d.signs[4];
                        }
                        o
                    }
                    ObsMode::EqNorm => {
                        let (m0, m1) = match pulse {
                            XorPulse::Motor => (-1.0, -1.0),
                            XorPulse::B => (1.0, -1.0),
                            XorPulse::C => (1.0, 1.0),
                        };
                        vec![
                            p, v, d.signs[0], d.signs[1], d.signs[2], d.signs[3], d.signs[4], m0,
                            m1,
                        ]
                    }
                    ObsMode::XorCue => obs_xor(p, v, &d.signs, &d.xor_base, pulse).to_vec(),
                }
            };
            let nat_p = |hold: usize, charge: f64, d: &Draw| -> XorPulse {
                if !d.pulse || hold < 24 {
                    XorPulse::Motor
                } else if d.high && charge > 0.75 {
                    XorPulse::C
                } else {
                    XorPulse::B
                }
            };
            let mut pulse = nat_p(hold, charge, &draws[0]);
            ag.step_observe(&obs_of(p, v, &draws[0], pulse));
            let (mut a, mut tc, mut lc, mut lch) = (0usize, 0usize, 0usize, 0usize);
            let (mut wa, mut wb, mut wbh, mut wc, mut wch) = (
                [0usize; 6],
                [0usize; 6],
                [0usize; 6],
                [0usize; 6],
                [0usize; 6],
            );
            for (t, d) in draws[..T_ABC].iter().enumerate() {
                let wanted = usize::from(
                    if pulse == XorPulse::C {
                        d.signs[0] * d.signs[1] * d.signs[4]
                    } else {
                        d.signs[0] * d.signs[1]
                    } > 0.0,
                );
                let act = pick_eps(&ag.query_plan_values(3), 0.15, &mut pr);
                let ready = hold >= 24;
                let ok = act == wanted;
                if pulse == XorPulse::Motor {
                    v += 0.15 * (2.0 * act as f64 - 1.0 - v);
                }
                p = 0.88 * p + 0.12 * v + d.noise;
                hold = if (p - G).abs() < 0.14 { hold + 1 } else { 0 };
                let hit = f64::from(ok);
                if pulse == XorPulse::B {
                    charge += (hit - charge) / 12.0;
                }
                if hold < 24 {
                    charge *= 0.92;
                }
                let r = match pulse {
                    XorPulse::Motor => 0.5 * (1.0 - 2.0 * (p - G).powi(2)).clamp(0.0, 1.0),
                    XorPulse::B => 0.25 + 0.5 * hit,
                    XorPulse::C => 0.25 + 0.75 * hit,
                };
                a += usize::from(ready);
                if pulse == XorPulse::C {
                    tc += 1;
                }
                if t + 8_192 >= T_ABC && pulse == XorPulse::C {
                    lc += 1;
                    lch += usize::from(ok);
                }
                let wi = (t / 4_096).min(5);
                wa[wi] += usize::from(ready);
                wb[wi] += usize::from(pulse == XorPulse::B);
                wbh[wi] += usize::from(pulse == XorPulse::B && ok);
                wc[wi] += usize::from(pulse == XorPulse::C);
                wch[wi] += usize::from(pulse == XorPulse::C && ok);
                pulse = nat_p(hold, charge, &draws[t + 1]);
                ag.step_transition(act, r, &obs_of(p, v, &draws[t + 1], pulse), true);
            }
            let (mut sa, mut sb, mut sc) = (0usize, 0usize, 0usize);
            let (mut pa, mut pb, mut pc) = (false, false, false);
            for wi in 0..6 {
                let oa = wa[wi] * 4 >= 4_096;
                let ob = oa && wb[wi] >= 128 && wbh[wi] * 4 >= wb[wi] * 3;
                let oc = ob && wc[wi] >= 128 && wch[wi] * 4 >= wc[wi] * 3;
                sa = if oa { sa + 1 } else { 0 };
                sb = if ob { sb + 1 } else { 0 };
                sc = if oc { sc + 1 } else { 0 };
                if sa >= 2 {
                    pa = true;
                }
                if sb >= 2 {
                    pb = true;
                }
                if sc >= 2 {
                    pc = true;
                }
            }
            let cf = match mode {
                ObsMode::XorCue => eval_xor_cf(&ag, seed),
                _ => (f64::NAN, f64::NAN, f64::NAN, f64::NAN),
            };
            (
                pa,
                pb,
                pc,
                100.0 * a as f64 / T_ABC as f64,
                tc,
                if lc > 0 {
                    100.0 * lch as f64 / lc as f64
                } else {
                    f64::NAN
                },
                cf,
            )
        })
    };

    let abcx = run_abc(ObsMode::XorCue, 3_000);
    let (xa, xb, xc) = (
        abcx.iter().filter(|r| r.0).count(),
        abcx.iter().filter(|r| r.1).count(),
        abcx.iter().filter(|r| r.2).count(),
    );
    let x_a_pct = mean_f(abcx.iter().map(|r| r.3));
    let x_lc = mean_f(abcx.iter().map(|r| r.5));
    let reached: Vec<_> = abcx.iter().filter(|r| r.4 >= 256).collect();
    let (cf_b, cf_c, cf_both, cf_dir) = (
        mean_f(reached.iter().map(|r| r.6.0)),
        mean_f(reached.iter().map(|r| r.6.1)),
        mean_f(reached.iter().map(|r| r.6.2)),
        mean_f(reached.iter().map(|r| r.6.3)),
    );
    println!(
        "  3a [ABC-XOR n=24]   : Funnel A={xa}/{N24} +B={xb}/{N24} +C={xc}/{N24} | A%={x_a_pct:.1}% lC={x_lc:.1}% | CF(n={}): B={cf_b:.1}% C={cf_c:.1}% Both={cf_both:.1}% Dir={cf_dir:.1}%",
        reached.len()
    );

    let abc1 = run_abc(ObsMode::Natural, 4_000);
    let abc2 = run_abc(ObsMode::EqNorm, 5_000);
    let (a1_ok, a1_lc, a1_a) = (
        abc1.iter().filter(|r| r.2).count(),
        mean_f(abc1.iter().map(|r| r.5)),
        mean_f(abc1.iter().map(|r| r.3)),
    );
    let (a2_ok, a2_lc, a2_a) = (
        abc2.iter().filter(|r| r.2).count(),
        mean_f(abc2.iter().map(|r| r.5)),
        mean_f(abc2.iter().map(|r| r.3)),
    );
    println!("  3b [ABC-1 Natural]  : A={a1_a:.1}% lC={a1_lc:.1}% OK={a1_ok}/{N24}");
    println!("  3c [ABC-2 EqNorm]   : A={a2_a:.1}% lC={a2_lc:.1}% OK={a2_ok}/{N24}");

    let pass = xa >= 16
        && xb >= 15
        && xc >= 6
        && x_lc >= 68.0
        && !reached.is_empty()
        && cf_b >= 92.0
        && cf_both >= 58.0
        && cf_dir >= 85.0
        && a1_ok >= 18
        && a1_lc >= 82.0
        && a2_ok >= 14
        && a2_lc >= 78.0;
    println!("  => R141-3: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

pub fn run_stage14_1() -> bool {
    println!(
        "\n================================================================================\n\
         ISLA v2 Stage 14.1 Confirmatory Suite (48 Strictly Unseen Seeds {S141_SEED_BASE}..={})\n\
         Unified Equations + Non-Colliding Spatial Recruitment + Divisive-Norm MoE\n\
         ================================================================================",
        S141_SEED_BASE + (N48 as u64) - 1
    );
    let g1 = run_r141_1();
    let g2 = run_r141_2();
    let g3 = run_r141_3();
    let g4 = part_b::run_r141_4();
    let g5 = part_b::run_r141_5();
    let g6 = part_b::run_r141_6();
    let gates = [g1, g2, g3, g4, g5, g6];
    let passed = gates.iter().filter(|&&b| b).count();
    let ok = passed == gates.len();
    println!(
        "\n================================================================================\n\
         STAGE 14.1 CONFIRMATORY SUMMARY: {} ({passed}/{})\n\
         ================================================================================",
        if ok { "PASS" } else { "FAIL" },
        gates.len()
    );
    ok
}
