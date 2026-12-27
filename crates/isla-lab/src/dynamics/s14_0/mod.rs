//! Stage 14.0 Confirmatory Suite (`32300..=32347`, 48 Strictly Unseen Seeds):
//! Anonymous Multi-Hop Local Predictive-Coding Core (`MetaPhasePoolAgent`) with P0-1..P0-4
//! Hard Contracts, Frozen Path-Specific Causal Lesion Proof (`PeerLesion`), Unsupervised
//! Spatio-Temporal Predictive Coding, High-Load Routing, Continuous-Time Invariance, and
//! Unscheduled Embodied Recursive Bootstrapping (`docs/SPEC-STAGE14.0.md`).

mod part_b;

#[cfg(test)]
mod dev_tests;

use isla_core::{MetaPhaseConfig, MetaPhasePoolAgent, PeerLesion};

use super::{par_map_seeds, rng_f64, rng_sign, rng_u64};

pub(super) const S140_SEED_BASE: u64 = 32_300;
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
    let mut rng = 0x1357_9bdf_2468_ace3u64;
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

fn run_r140_1() -> bool {
    println!(
        "\n--- R140-1: P0-1..P0-4 Hard Contracts, 3-Action Bus Permutation, & Mid-Life +100 Shift ({S140_SEED_BASE}..={}) ---",
        S140_SEED_BASE + (N48 as u64) - 1
    );
    let rows = par_map_seeds(N48, |idx| {
        let seed = S140_SEED_BASE + idx as u64;

        // 1a. P0-1 same-frame spatial broadcast zero reflow.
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

        // 1b. P0-2 deterministic pi=[0,1] unexecuted fixed-origin lock + executed WN withdrawal.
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
        let p02_g1_post = a2.query_action_gate(1);
        let p02_lock_ok = g0_pre >= 0.5 && g1_pre >= 0.5 && p02_drift == 0.0;
        let p02_wd_ok = p02_g1_post < 0.25;

        // 1c. P0-3 reward=None TD eligibility decay + missing obs != 0 + terminal.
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
        a_term.step_transition_masked_dt(
            &[0.0, 1.0],
            Some(&[0.5, 0.5]),
            Some(1.0),
            &[Some(1.0), Some(-1.0)],
            1.0,
            true,
            true,
        );
        let term_ok = elig_pre_term > 0.5
            && a_term.stats().max_elig_j == 0.0
            && a_term.stats().asm_util_mass.iter().sum::<f64>() >= mass_pre;
        let p03_ok = elig_built && elig_decayed && miss_ok && term_ok;

        // 1d. 3-action bus permutation & mid-life +100 reward shift recovery.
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
            if t >= 1_536 {
                sh_hit += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut prs);
            let r = 100.0 + if act == want { 1.0 } else { -1.0 };
            os = std::array::from_fn(|_| r_sign(&mut ers));
            ash.step_transition(act, r, &os, true);
        }
        (
            p01_ok,
            p01_max,
            p02_lock_ok,
            p02_wd_ok,
            p02_drift,
            p03_ok,
            if perm_bus_active { max_perm } else { 1.0 },
            100.0 * sh_hit / 512.0,
        )
    });

    let p01_n = rows.iter().filter(|r| r.0).count();
    let p01_mx = rows.iter().map(|r| r.1).fold(0.0f64, f64::max);
    let p02_l = rows.iter().filter(|r| r.2).count();
    let p02_w = rows.iter().filter(|r| r.3).count();
    let p02_mx = rows.iter().map(|r| r.4).fold(0.0f64, f64::max);
    let p03_n = rows.iter().filter(|r| r.5).count();
    let perm_mx = rows.iter().map(|r| r.6).fold(0.0f64, f64::max);
    let shift_m = mean_f(rows.iter().map(|r| r.7));
    let shift_ge90 = rows.iter().filter(|r| r.7 >= 90.0).count();

    println!("  1a [P0-1 Reflow]    : ok={p01_n}/{N48}, max_reflow={p01_mx:.3e}");
    println!(
        "  1b [P0-2 DetPi]     : lock_ok={p02_l}/{N48} (max_drift={p02_mx:.3e}), wd_ok={p02_w}/{N48}"
    );
    println!("  1c [P0-3 Elig/Miss] : ok={p03_n}/{N48}");
    println!(
        "  1d [3ActPerm/+100]  : max_perm_err={perm_mx:.3e}, midlife+100={shift_m:.2}% (>=90%:{shift_ge90}/{N48})"
    );
    let pass = p01_n == N48
        && p01_mx == 0.0
        && p02_l == N48
        && p02_mx == 0.0
        && p02_w >= 46
        && p03_n == N48
        && perm_mx < 1e-11
        && shift_m >= 96.0
        && shift_ge90 >= 46;
    println!("  => R140-1: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

fn run_r140_2() -> bool {
    println!(
        "\n--- R140-2: Multi-Hop Recursive Bootstrapping (MB1 & MB2) + Frozen Path-Specific Causal Lesions ({S140_SEED_BASE}..={}) ---",
        S140_SEED_BASE + (N24 as u64) - 1
    );
    let les_full = PeerLesion::default();
    let les_sp2sp = PeerLesion {
        cut_spatial_to_spatial: true,
        ..PeerLesion::default()
    };
    let les_1pass = PeerLesion {
        max_lat_passes: Some(1),
        ..PeerLesion::default()
    };
    let les_all = PeerLesion {
        cut_all_lateral: true,
        ..PeerLesion::default()
    };

    // 2a. MB1 (L0 -> L1 -> L2 -> L3 5-XOR)
    let run_mb1 = |mode: usize| {
        par_map_seeds(N24, |idx| {
            let seed = S140_SEED_BASE + idx as u64;
            let mut cfg = MetaPhaseConfig::new(10, 2, seed);
            cfg.num_assemblies = 24;
            cfg.enable_crystal_bus = mode != 2;
            let mut ag = MetaPhasePoolAgent::new(cfg);
            let (mut er, mut pr) = (seed * 71_111 + 13, seed * 31_337 + 7);
            let draw_p1 = |r: &mut u64| -> [f64; 10] {
                let (x0, x1, x3, x5, x6, x7, x8) = (
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                );
                [
                    x0,
                    x1,
                    x0 * x1,
                    x3,
                    r_gauss(r).clamp(-1.0, 1.0),
                    x5,
                    x6,
                    x7,
                    x8,
                    r_gauss(r).clamp(-1.0, 1.0),
                ]
            };
            let mut o = draw_p1(&mut er);
            ag.step_observe(&o);
            for _ in 0..2_000 {
                o = draw_p1(&mut er);
                ag.step_transition_opt(0, None, &o, true);
            }
            let r2_l1 = ag.stats().spatial_r2[2];
            let draw_p2 = |r: &mut u64| -> [f64; 10] {
                let (x0, x1, x3, x5, x6, x7, x8) = (
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                );
                let y4 = if mode == 1 {
                    x7 * x8
                } else {
                    x0 * x1 * x3 * x5
                };
                [
                    x0,
                    x1,
                    0.0,
                    x3,
                    y4,
                    x5,
                    x6,
                    x7,
                    x8,
                    r_gauss(r).clamp(-1.0, 1.0),
                ]
            };
            for _ in 0..3_000 {
                o = draw_p2(&mut er);
                ag.step_transition_opt(0, None, &o, true);
            }
            let r2_l2 = ag.stats().spatial_r2[4];
            let mut er3 = seed * 99_111 + 29;
            let draw_p3 = |r: &mut u64| -> ([f64; 10], usize) {
                let (x0, x1, x3, x5, x6, x7, x8) = (
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                    r_sign(r),
                );
                let want = usize::from(x0 * x1 * x3 * x5 * x6 > 0.0);
                (
                    [
                        x0,
                        x1,
                        0.0,
                        x3,
                        0.0,
                        x5,
                        x6,
                        x7,
                        x8,
                        r_gauss(r).clamp(-1.0, 1.0),
                    ],
                    want,
                )
            };
            let (mut o3, mut want) = draw_p3(&mut er3);
            ag.step_observe(&o3);
            let (mut he, mut hl) = (0.0, 0.0);
            for t in 0..2_048 {
                let q = ag.query_q_values();
                let gh = greedy_hit(&q, want);
                if t < 512 {
                    he += gh;
                }
                if t >= 1_536 {
                    hl += gh;
                }
                let act = pick_eps(&q, 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                let nxt = draw_p3(&mut er3);
                o3 = nxt.0;
                want = nxt.1;
                ag.step_transition(act, r, &o3, true);
            }
            let (mut ff, mut fsp, mut f1p, mut fal) = (0.0, 0.0, 0.0, 0.0);
            if mode == 0 {
                for _ in 0..256 {
                    let (oe, we) = draw_p3(&mut er3);
                    ag.step_transition_vec(&[0.0, 0.0], None, None, &oe, false);
                    ff += greedy_hit(&ag.query_q_values_lesioned(les_full), we);
                    fsp += greedy_hit(&ag.query_q_values_lesioned(les_sp2sp), we);
                    f1p += greedy_hit(&ag.query_q_values_lesioned(les_1pass), we);
                    fal += greedy_hit(&ag.query_q_values_lesioned(les_all), we);
                }
            }
            (
                r2_l1,
                r2_l2,
                100.0 * he / 512.0,
                100.0 * hl / 512.0,
                100.0 * ff / 256.0,
                100.0 * fsp / 256.0,
                100.0 * f1p / 256.0,
                100.0 * fal / 256.0,
            )
        })
    };
    let mb1_f = run_mb1(0);
    let mb1_u = run_mb1(1);
    let mb1_n = run_mb1(2);
    let mb1_diffs: Vec<f64> = mb1_f.iter().zip(&mb1_u).map(|(a, b)| a.3 - b.3).collect();
    let (m1_d, m1_lo, m1_hi, m1_w, m1_l) = paired_ci(&mb1_diffs);
    let (mb1_late, mb1_ff, mb1_fsp, mb1_f1p, mb1_fal) = (
        mean_f(mb1_f.iter().map(|r| r.3)),
        mean_f(mb1_f.iter().map(|r| r.4)),
        mean_f(mb1_f.iter().map(|r| r.5)),
        mean_f(mb1_f.iter().map(|r| r.6)),
        mean_f(mb1_f.iter().map(|r| r.7)),
    );
    println!(
        "  2a [MB1 Full]       : spR2(L1={:.3},L2={:.3}) | P3 early={:.1}% late={mb1_late:.1}% | Unrel={:.1}% NoBus={:.1}% | Full-Unrel={m1_d:+.2}pp[{m1_lo:+.2},{m1_hi:+.2}]({m1_w}/{m1_l})",
        mean_f(mb1_f.iter().map(|r| r.0)),
        mean_f(mb1_f.iter().map(|r| r.1)),
        mean_f(mb1_f.iter().map(|r| r.2)),
        mean_f(mb1_u.iter().map(|r| r.3)),
        mean_f(mb1_n.iter().map(|r| r.3)),
    );
    println!(
        "  2a [MB1 FrozenLes]  : full={mb1_ff:.2}% | cut_sp2sp={mb1_fsp:.2}% | 1pass={mb1_f1p:.2}% | cut_all={mb1_fal:.2}%"
    );

    // 2b. MB2 (U1 -> U2 -> U3 4-XOR)
    let run_mb2 = |mode: usize| {
        par_map_seeds(N24, |idx| {
            let seed = S140_SEED_BASE + 1_000 + idx as u64;
            let mut cfg = MetaPhaseConfig::new(6, 2, seed);
            cfg.num_assemblies = 24;
            cfg.enable_crystal_bus = mode != 2;
            let mut ag = MetaPhasePoolAgent::new(cfg);
            let (mut er, mut pr) = (seed * 41_333 + 17, seed * 29_111 + 3);
            let mut o = std::array::from_fn::<f64, 6, _>(|_| r_sign(&mut er));
            ag.step_observe(&o);
            for _ in 0..2_560 {
                let want = usize::from(o[0] * o[1] > 0.0);
                let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                o = std::array::from_fn(|_| r_sign(&mut er));
                ag.step_transition(act, r, &o, true);
            }
            for _ in 0..2_560 {
                let want = if mode == 1 {
                    usize::from(o[4] * o[5] > 0.0)
                } else {
                    usize::from(o[0] * o[1] * o[2] > 0.0)
                };
                let act = pick_eps(&ag.query_q_values(), 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                o = std::array::from_fn(|_| r_sign(&mut er));
                ag.step_transition(act, r, &o, true);
            }
            let (mut h1k, mut h2k) = (0.0, 0.0);
            for t in 0..2_048 {
                let want = usize::from(o[0] * o[1] * o[2] * o[3] > 0.0);
                let q = ag.query_q_values();
                let gh = greedy_hit(&q, want);
                if t < 1_024 {
                    h1k += gh;
                } else {
                    h2k += gh;
                }
                let act = pick_eps(&q, 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                o = std::array::from_fn(|_| r_sign(&mut er));
                ag.step_transition(act, r, &o, true);
            }
            let (mut ff, mut fsp, mut f1p, mut fal) = (0.0, 0.0, 0.0, 0.0);
            if mode == 0 {
                for _ in 0..256 {
                    let oe = std::array::from_fn::<f64, 6, _>(|_| r_sign(&mut er));
                    let we = usize::from(oe[0] * oe[1] * oe[2] * oe[3] > 0.0);
                    ag.step_transition_vec(&[0.0, 0.0], None, None, &oe, false);
                    ff += greedy_hit(&ag.query_q_values_lesioned(les_full), we);
                    fsp += greedy_hit(&ag.query_q_values_lesioned(les_sp2sp), we);
                    f1p += greedy_hit(&ag.query_q_values_lesioned(les_1pass), we);
                    fal += greedy_hit(&ag.query_q_values_lesioned(les_all), we);
                }
            }
            (
                100.0 * h1k / 1_024.0,
                100.0 * h2k / 1_024.0,
                100.0 * ff / 256.0,
                100.0 * fsp / 256.0,
                100.0 * f1p / 256.0,
                100.0 * fal / 256.0,
            )
        })
    };
    let mb2_f = run_mb2(0);
    let mb2_u = run_mb2(1);
    let mb2_diffs: Vec<f64> = mb2_f.iter().zip(&mb2_u).map(|(a, b)| a.1 - b.1).collect();
    let (m2_d, m2_lo, m2_hi, m2_w, m2_l) = paired_ci(&mb2_diffs);
    let (mb2_2k, mb2_ff, mb2_fsp, mb2_f1p, mb2_fal) = (
        mean_f(mb2_f.iter().map(|r| r.1)),
        mean_f(mb2_f.iter().map(|r| r.2)),
        mean_f(mb2_f.iter().map(|r| r.3)),
        mean_f(mb2_f.iter().map(|r| r.4)),
        mean_f(mb2_f.iter().map(|r| r.5)),
    );
    println!(
        "  2b [MB2 Full]       : P3 1k={:.1}% 2k={mb2_2k:.1}% | Unrel2k={:.1}% | Full-Unrel={m2_d:+.2}pp[{m2_lo:+.2},{m2_hi:+.2}]({m2_w}/{m2_l})",
        mean_f(mb2_f.iter().map(|r| r.0)),
        mean_f(mb2_u.iter().map(|r| r.1)),
    );
    println!(
        "  2b [MB2 FrozenLes]  : full={mb2_ff:.2}% | cut_sp2sp={mb2_fsp:.2}% | 1pass={mb2_f1p:.2}% | cut_all={mb2_fal:.2}%"
    );

    let ok1 = mb1_late >= 85.0
        && m1_d >= 25.0
        && m1_lo > 0.0
        && mb1_ff >= 85.0
        && (mb1_ff - mb1_fsp) >= 10.0
        && (mb1_ff - mb1_f1p).abs() < 1.0
        && mb1_fal < 60.0;
    let ok2 = mb2_2k >= 95.0
        && m2_d >= 20.0
        && m2_lo > 0.0
        && mb2_ff >= 95.0
        && (mb2_ff - mb2_fsp).abs() < 1.0
        && mb2_f1p < 60.0
        && mb2_fal < 60.0;
    let pass = ok1 && ok2;
    println!("  => R140-2: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

fn run_r140_3() -> bool {
    println!(
        "\n--- R140-3: Unsupervised Spatio-Temporal Predictive Coding (SP1..SP4, {S140_SEED_BASE}..={}) ---",
        S140_SEED_BASE + (N24 as u64) - 1
    );
    // 3a. SP1 Occluded & Corrupted
    let run_sp1 = |bus_on: bool| {
        par_map_seeds(N24, |idx| {
            let seed = S140_SEED_BASE + 2_000 + idx as u64;
            let mut cfg = MetaPhaseConfig::new(6, 2, seed);
            cfg.enable_crystal_bus = bus_on;
            let mut ag = MetaPhasePoolAgent::new(cfg);
            let (mut er, mut pr) = (seed * 71_111 + 13, seed * 31_337 + 7);
            let draw_p1 = |r: &mut u64| -> [f64; 6] {
                let (x0, x1, x3) = (r_sign(r), r_sign(r), r_sign(r));
                [
                    x0,
                    x1,
                    x0 * x1,
                    x3,
                    r_gauss(r).clamp(-1.0, 1.0),
                    r_gauss(r).clamp(-1.0, 1.0),
                ]
            };
            let mut o = draw_p1(&mut er);
            ag.step_observe(&o);
            for _ in 0..2_000 {
                o = draw_p1(&mut er);
                ag.step_transition_opt(0, None, &o, true);
            }
            let mut ag_occ = ag.clone();
            let (mut er_a, mut pr_a) = (seed * 99_111 + 29, pr);
            let mut oa = [
                r_sign(&mut er_a),
                r_sign(&mut er_a),
                0.0,
                r_sign(&mut er_a),
                r_gauss(&mut er_a).clamp(-1.0, 1.0),
                r_gauss(&mut er_a).clamp(-1.0, 1.0),
            ];
            ag_occ.step_observe(&oa);
            let (mut oe, mut ol) = (0.0, 0.0);
            for t in 0..1_536 {
                let q = ag_occ.query_q_values();
                let want = usize::from(oa[0] * oa[1] * oa[3] > 0.0);
                if t < 512 {
                    oe += greedy_hit(&q, want);
                }
                if t >= 1_024 {
                    ol += greedy_hit(&q, want);
                }
                let act = pick_eps(&q, 0.15, &mut pr_a);
                let r = if act == want { 1.0 } else { -1.0 };
                oa = [
                    r_sign(&mut er_a),
                    r_sign(&mut er_a),
                    0.0,
                    r_sign(&mut er_a),
                    r_gauss(&mut er_a).clamp(-1.0, 1.0),
                    r_gauss(&mut er_a).clamp(-1.0, 1.0),
                ];
                ag_occ.step_transition(act, r, &oa, true);
            }
            let mut ag_rnd = ag;
            let mut er_b = seed * 99_222 + 37;
            let mut ob = [
                r_sign(&mut er_b),
                r_sign(&mut er_b),
                r_sign(&mut er_b),
                r_sign(&mut er_b),
                r_gauss(&mut er_b).clamp(-1.0, 1.0),
                r_gauss(&mut er_b).clamp(-1.0, 1.0),
            ];
            ag_rnd.step_observe(&ob);
            let (mut re, mut rl) = (0.0, 0.0);
            for t in 0..1_536 {
                let q = ag_rnd.query_q_values();
                let want = usize::from(ob[0] * ob[1] * ob[3] > 0.0);
                if t < 512 {
                    re += greedy_hit(&q, want);
                }
                if t >= 1_024 {
                    rl += greedy_hit(&q, want);
                }
                let act = pick_eps(&q, 0.15, &mut pr);
                let r = if act == want { 1.0 } else { -1.0 };
                ob = [
                    r_sign(&mut er_b),
                    r_sign(&mut er_b),
                    r_sign(&mut er_b),
                    r_sign(&mut er_b),
                    r_gauss(&mut er_b).clamp(-1.0, 1.0),
                    r_gauss(&mut er_b).clamp(-1.0, 1.0),
                ];
                ag_rnd.step_transition(act, r, &ob, true);
            }
            (
                100.0 * oe / 512.0,
                100.0 * ol / 512.0,
                100.0 * re / 512.0,
                100.0 * rl / 512.0,
            )
        })
    };
    let sp1_on = run_sp1(true);
    let sp1_off = run_sp1(false);
    let (sp1_oe, sp1_ol, sp1_rl) = (
        mean_f(sp1_on.iter().map(|r| r.0)),
        mean_f(sp1_on.iter().map(|r| r.1)),
        mean_f(sp1_on.iter().map(|r| r.3)),
    );
    let sp1_off_oe = mean_f(sp1_off.iter().map(|r| r.0));
    println!(
        "  3a [SP1]            : ON Occ={sp1_oe:.1}%/{sp1_ol:.1}% Corr={:.1}%/{sp1_rl:.1}% | OFF Occ={sp1_off_oe:.1}%/{:.1}%",
        mean_f(sp1_on.iter().map(|r| r.2)),
        mean_f(sp1_off.iter().map(|r| r.1)),
    );

    // 3b. SP2 20% Anomaly
    let sp2 = par_map_seeds(N24, |idx| {
        let seed = S140_SEED_BASE + 3_000 + idx as u64;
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
        let st = ag.stats();
        (
            100.0 * hn as f64 / nn.max(1) as f64,
            100.0 * ha as f64 / na.max(1) as f64,
            st.spatial_r2[4],
        )
    });
    let (sp2_norm, sp2_anom, sp2_wn) = (
        mean_f(sp2.iter().map(|r| r.0)),
        mean_f(sp2.iter().map(|r| r.1)),
        mean_f(sp2.iter().map(|r| r.2)),
    );
    println!(
        "  3b [SP2 Anomaly]    : Norm={sp2_norm:.1}% Anom={sp2_anom:.1}% spR2(WN)={sp2_wn:.4}"
    );

    // 3c. SP3 State-Only (gated) & PureNoise (disclosed verbatim)
    let run_sp3 = |noise_r: bool| {
        par_map_seeds(N24, |idx| {
            let seed = S140_SEED_BASE + 4_000 + idx as u64;
            let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(6, 2, seed));
            let (mut er, mut pr) = (seed * 41_999 + 11, seed * 29_111 + 3);
            let draw = |r: &mut u64| -> ([f64; 6], f64) {
                let (x0, x1) = (r_sign(r), r_sign(r));
                let d0 = (2.0 * rng_f64(r) - 1.0) * 0.9;
                let rew = if noise_r { r_gauss(r) } else { x0 * x1 };
                ([x0, x1, d0, d0, -d0, (d0 * d0 - 0.3).clamp(-1.0, 1.0)], rew)
            };
            let (mut o, mut r_cur) = draw(&mut er);
            ag.step_observe(&o);
            let (mut dq2, mut g_sum, mut cnt) = (0.0, 0.0, 0usize);
            for t in 0..4_096 {
                let q = ag.query_q_values();
                if t >= 2_048 {
                    dq2 += (q[1] - q[0]).powi(2);
                    g_sum += ag.stats().util_act_gate;
                    cnt += 1;
                }
                let act = pick_eps(&q, 0.15, &mut pr);
                let nxt = draw(&mut er);
                let r = r_cur;
                o = nxt.0;
                r_cur = nxt.1;
                ag.step_transition(act, r, &o, true);
            }
            let rms = (dq2 / cnt as f64).sqrt();
            let mg = g_sum / cnt as f64;
            (rms, mg, usize::from(rms > 0.02 || mg > 0.05))
        })
    };
    let sp3_st = run_sp3(false);
    let sp3_wn = run_sp3(true);
    let (sp3_st_rms, sp3_st_g, sp3_st_bad): (f64, f64, usize) = (
        mean_f(sp3_st.iter().map(|r| r.0)),
        mean_f(sp3_st.iter().map(|r| r.1)),
        sp3_st.iter().map(|r| r.2).sum(),
    );
    let sp3_wn_bad: usize = sp3_wn.iter().map(|r| r.2).sum();
    println!(
        "  3c [SP3 Silence]    : StateOnly rms={sp3_st_rms:.4} gate={sp3_st_g:.4} bad={sp3_st_bad}/{N24} | PureNoise(disclosed) rms={:.4} bad={sp3_wn_bad}/{N24}",
        mean_f(sp3_wn.iter().map(|r| r.0))
    );

    // 3d. SP4 Continuous Relative Offset
    let sp4 = par_map_seeds(N24, |idx| {
        let seed = S140_SEED_BASE + 5_000 + idx as u64;
        let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(5, 2, seed));
        let (mut er, mut pr) = (seed * 61_331 + 23, seed * 17_291 + 9);
        for _ in 0..1_000 {
            let x = (2.0 * rng_f64(&mut er) - 1.0) * 0.75;
            let y = (0.8 * x + 0.05 * r_gauss(&mut er)).clamp(-1.0, 1.0);
            let o = [
                x,
                y,
                r_sign(&mut er),
                r_gauss(&mut er).clamp(-1.0, 1.0),
                r_gauss(&mut er).clamp(-1.0, 1.0),
            ];
            ag.step_transition_opt(0, None, &o, true);
        }
        let draw_p2 = |r: &mut u64| -> ([f64; 5], usize) {
            let x = (2.0 * rng_f64(r) - 1.0) * 0.70;
            let off = 0.25 * r_sign(r);
            let y = (0.8 * x + off + 0.03 * r_gauss(r)).clamp(-1.0, 1.0);
            let x2 = r_sign(r);
            let want = usize::from(off * x2 > 0.0);
            (
                [
                    x,
                    y,
                    x2,
                    r_gauss(r).clamp(-1.0, 1.0),
                    r_gauss(r).clamp(-1.0, 1.0),
                ],
                want,
            )
        };
        let (mut o, mut want) = draw_p2(&mut er);
        ag.step_observe(&o);
        let (mut he, mut hl) = (0.0, 0.0);
        for t in 0..2_048 {
            let q = ag.query_q_values();
            if t < 512 {
                he += greedy_hit(&q, want);
            }
            if t >= 1_536 {
                hl += greedy_hit(&q, want);
            }
            let act = pick_eps(&q, 0.15, &mut pr);
            let r = if act == want { 1.0 } else { -1.0 };
            let nxt = draw_p2(&mut er);
            o = nxt.0;
            want = nxt.1;
            ag.step_transition(act, r, &o, true);
        }
        (100.0 * he / 512.0, 100.0 * hl / 512.0)
    });
    let (sp4_e, sp4_l) = (
        mean_f(sp4.iter().map(|r| r.0)),
        mean_f(sp4.iter().map(|r| r.1)),
    );
    println!("  3d [SP4 Offset]     : early={sp4_e:.1}% late={sp4_l:.1}%");

    let pass = sp1_ol >= 98.0
        && sp1_rl >= 94.0
        && (sp1_oe - sp1_off_oe) >= 10.0
        && sp2_norm >= 96.0
        && sp2_anom >= 70.0
        && sp2_wn < 0.05
        && sp3_st_bad == 0
        && sp3_st_rms <= 0.01
        && sp3_st_g <= 0.02
        && sp4_e >= 62.0
        && sp4_l >= 98.0;
    println!("  => R140-3: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

pub fn run_stage14_0() -> bool {
    println!("=== ISLA v2 Dynamics Stage 14.0 Confirmatory Suite (Unseen Seeds 32300..=32347) ===");
    let r1 = run_r140_1();
    let r2 = run_r140_2();
    let r3 = run_r140_3();
    let r4 = part_b::run_r140_4();
    let r5 = part_b::run_r140_5();
    let r6 = part_b::run_r140_6();
    let all = r1 && r2 && r3 && r4 && r5 && r6;
    println!(
        "\nSTAGE 14.0 SUMMARY: R140-1={} R140-2={} R140-3={} R140-4={} R140-5={} R140-6={} => {}",
        if r1 { "PASS" } else { "FAIL" },
        if r2 { "PASS" } else { "FAIL" },
        if r3 { "PASS" } else { "FAIL" },
        if r4 { "PASS" } else { "FAIL" },
        if r5 { "PASS" } else { "FAIL" },
        if r6 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" },
    );
    all
}
