//! Stage 13.9 Confirmatory Suite (`32100..=32147`, 48 Strictly Unseen Seeds):
//! Full-Lifecycle Pinned-Origin Deployment Consistency, Actual Deployed Perturbation
//! (`D_deploy_old` vs. `D_deploy_full`), Unified SUB-2 External Exit, & Paired
//! `B (1*lambda)` Baseline vs. `A (2*lambda)` Control (`docs/SPEC-STAGE13.9.md`).

use isla_core::{
    DormantMode, OrgCommitKind, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig, save_bytes,
};
mod part_b;

use serde_json::Value;

use super::{par_map_seeds, rng_f64, rng_sign, rng_u64};

const S139_SEED_BASE: u64 = 32_100;
const N48: usize = 48;
const N24: usize = 24;

fn sample_policy(ps: &[f64], s: &mut u64) -> usize {
    let mut u = rng_f64(s);
    for (i, &p) in ps.iter().enumerate() {
        if u < p || i + 1 == ps.len() {
            return i;
        }
        u -= p;
    }
    0
}

fn percentile_f64(xs: &[f64], pct: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = (((v.len() - 1) as f64) * pct).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn percentile_u64(xs: &[u64], pct: f64) -> u64 {
    if xs.is_empty() {
        return 0;
    }
    let mut v = xs.to_vec();
    v.sort_unstable();
    let idx = (((v.len() - 1) as f64) * pct).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn mean_ci95(diffs: &[f64]) -> (f64, f64) {
    let n = diffs.len() as f64;
    if diffs.len() < 2 {
        return (diffs.first().copied().unwrap_or(0.0), 0.0);
    }
    let m = diffs.iter().sum::<f64>() / n;
    let var = diffs.iter().map(|d| (d - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, 1.96 * (var / n).sqrt())
}

fn run_r139_1() -> bool {
    println!(
        "\n--- R139-1: Zero Coverage, Partial Coverage (k=0/15/16/32), Free-Slot Join & Non-Zero Gamma=0.8 Origin Invariance ({S139_SEED_BASE}..={}) ---",
        S139_SEED_BASE + (N48 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    // 1a. Opposite-mean-shift swaps (`±1` & `{0,1}`, `gamma = 0.0 / 0.8`, 48 seeds each)
    for &(gamma, zero_one, shift, label) in &[
        (0.0f64, false, -0.8f64, "1a g=0.0 ±1  NegShift"),
        (0.0, false, 0.8, "1a g=0.0 ±1  PosShift"),
        (0.8, false, -0.8, "1a g=0.8 ±1  NegShift"),
        (0.8, false, 0.8, "1a g=0.8 ±1  PosShift"),
        (0.8, true, 0.1, "1a g=0.8 0/1 NegShift"),
        (0.8, true, 0.9, "1a g=0.8 0/1 PosShift"),
    ] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 1;
            cfg.gamma = gamma;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9103 + 17;
            let draw0 = |r: &mut u64| -> f64 {
                if zero_one {
                    f64::from((rng_u64(r) & 1) as u32)
                } else {
                    rng_sign(r)
                }
            };
            let mut x0 = draw0(&mut rng);
            let mut x1 = rng_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_024usize {
                let a = t & 1;
                let r = if zero_one { 0.9 * x0 } else { 0.5 + 0.5 * x0 };
                let nx0 = draw0(&mut rng);
                let nx1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(a, None, r, &[nx0, nx1], false, true);
                x0 = nx0;
                x1 = nx1;
            }
            let probe = |a_ref: &UnifiedDynAgent| -> (f64, f64, [f64; 2]) {
                let mut z = a_ref.clone();
                z.step_observe(&[0.0, 0.0], None);
                let o0 = z.query_next_obs(0).unwrap();
                (z.query_reward(0), z.query_q_values()[0], [o0[0], o0[1]])
            };
            let (r_pre, q_pre, o_pre) = probe(&ag);
            let sw_pre = ag.stats().swaps_total;
            let _u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            for _ in 0..2_048usize {
                let r = 0.5 + 0.95 * x1;
                let nx0 = if zero_one {
                    if rng_f64(&mut rng) < shift { 1.0 } else { 0.0 }
                } else {
                    (shift + 0.2 * rng_sign(&mut rng)).clamp(-1.0, 1.0)
                };
                let nx1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(1, None, r, &[nx0, nx1], false, true);
                x1 = nx1;
            }
            let (r_post, q_post, o_post) = probe(&ag);
            let cap_d = ag
                .stats()
                .last_org_commit
                .is_some_and(|c| c.kind == OrgCommitKind::CapacityDisplacement);
            (
                usize::from(ag.stats().swaps_total > sw_pre),
                usize::from(cap_d),
                usize::from(r_pre.to_bits() != r_post.to_bits()),
                usize::from(q_pre.to_bits() != q_post.to_bits()),
                usize::from(
                    o_pre[0].to_bits() != o_post[0].to_bits()
                        || o_pre[1].to_bits() != o_post[1].to_bits(),
                ),
                q_pre,
                q_post,
                ag.conservation_error(),
            )
        });
        let sw: usize = rows.iter().map(|r| r.0).sum();
        let cd: usize = rows.iter().map(|r| r.1).sum();
        let rd: usize = rows.iter().map(|r| r.2).sum();
        let qd: usize = rows.iter().map(|r| r.3).sum();
        let od: usize = rows.iter().map(|r| r.4).sum();
        let qp = rows.iter().map(|r| r.5).sum::<f64>() / (N48 as f64);
        let qq = rows.iter().map(|r| r.6).sum::<f64>() / (N48 as f64);
        max_cons = max_cons.max(rows.iter().map(|r| r.7).fold(0.0f64, f64::max));
        println!(
            "  {label} | swaps={sw:>2}/{N48} (CapD={cd:>2}) | drift(R/Q/Obs)=({rd}/{qd}/{od}) | q0: {qp:.4}->{qq:.4}"
        );
        ok &= sw == N48 && cd == N48 && rd == 0 && qd == 0 && od == 0;
    }

    // 1b. Partial coverage inside active proposal (24 seeds x 16 = 384 branches)
    let mut part_sw_min = N24;
    let mut part_dr_tot = 0usize;
    for &(gamma, adapt_dirf) in &[(0.0f64, false), (0.8, false), (0.0, true), (0.8, true)] {
        for &k_a0 in &[0usize, 15, 16, 32] {
            let rows = par_map_seeds(N24, |s| {
                let seed = S139_SEED_BASE + (s as u64);
                let mut cfg = UnifiedDynConfig::new(2, 2, seed);
                cfg.substeps = 1;
                cfg.max_units = 2;
                cfg.max_active_units = 1;
                cfg.gamma = gamma;
                cfg.predict_obs = true;
                cfg.enable_adaptive_rls = adapt_dirf;
                cfg.enable_directional_forgetting = adapt_dirf;
                cfg.enable_evolution = false;
                cfg.enable_gating = false;
                cfg.enable_action_value = false;
                cfg.enable_org_shadow = true;
                let mut ag = UnifiedDynAgent::new(cfg);
                let _u0 = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let mut rng = seed * 9209 + 31;
                let mut x0 = rng_sign(&mut rng);
                let mut x1 = rng_sign(&mut rng);
                ag.step_observe(&[x0, x1], None);
                for t in 0..1_024usize {
                    let a = t & 1;
                    let r = 0.5 + 0.45 * x0;
                    let nx0 = rng_sign(&mut rng);
                    let nx1 = rng_sign(&mut rng);
                    ag.step_transition_with_policy(a, None, r, &[nx0, nx1], false, true);
                    x0 = nx0;
                    x1 = nx1;
                }
                let sw_pre = ag.stats().swaps_total;
                let _u1 = ag.add_unit(
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                for _ in 0..64usize {
                    let r = 0.5 + 0.95 * x1;
                    let nx0 = rng_sign(&mut rng);
                    let nx1 = rng_sign(&mut rng);
                    ag.step_transition_with_policy(1, None, r, &[nx0, nx1], false, true);
                    x0 = nx0;
                    x1 = nx1;
                    let v: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
                    if !v["model"]["org_shadow"]["expand"].is_null() {
                        break;
                    }
                }
                for _ in 0..k_a0 {
                    let r = -0.4 + 0.2 * x0;
                    let nx0 = (0.75 + 0.25 * rng_sign(&mut rng)).clamp(-1.0, 1.0);
                    let nx1 = rng_sign(&mut rng);
                    ag.step_transition_with_policy(0, None, r, &[nx0, nx1], false, true);
                    x0 = nx0;
                    x1 = nx1;
                }
                let probe = |a_ref: &UnifiedDynAgent| -> (f64, f64, [f64; 2]) {
                    let mut z = a_ref.clone();
                    z.step_observe(&[0.0, 0.0], None);
                    let o0 = z.query_next_obs(0).unwrap();
                    (z.query_reward(0), z.query_q_values()[0], [o0[0], o0[1]])
                };
                let (r_ref, q_ref, o_ref) = probe(&ag);
                let mut drifted = false;
                for _ in 0..2_048usize {
                    let r = 0.5 + 0.95 * x1;
                    let nx0 = (0.8 + 0.2 * rng_sign(&mut rng)).clamp(-1.0, 1.0);
                    let nx1 = rng_sign(&mut rng);
                    ag.step_transition_with_policy(1, None, r, &[nx0, nx1], false, true);
                    x1 = nx1;
                    let (rn, qn, on) = probe(&ag);
                    if rn.to_bits() != r_ref.to_bits()
                        || qn.to_bits() != q_ref.to_bits()
                        || on[0].to_bits() != o_ref[0].to_bits()
                        || on[1].to_bits() != o_ref[1].to_bits()
                    {
                        drifted = true;
                    }
                    if ag.stats().swaps_total > sw_pre {
                        break;
                    }
                }
                (
                    usize::from(ag.stats().swaps_total > sw_pre),
                    usize::from(drifted),
                    ag.conservation_error(),
                )
            });
            let sw: usize = rows.iter().map(|r| r.0).sum();
            let dr: usize = rows.iter().map(|r| r.1).sum();
            max_cons = max_cons.max(rows.iter().map(|r| r.2).fold(0.0f64, f64::max));
            part_sw_min = part_sw_min.min(sw);
            part_dr_tot += dr;
            ok &= sw >= 22 && dr == 0;
        }
    }
    println!(
        "  1b PartialCov (16 combos x 24 = 384 branches) | min_swaps={part_sw_min}/{N24} | total_drift(R/Q/Obs)={part_dr_tot}/384"
    );

    // 1c. Shifted free-slot join isolation (48 seeds)
    let j2 = par_map_seeds(N48, |s| {
        let seed = S139_SEED_BASE + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 2;
        cfg.max_active_units = 2;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.enable_action_value = false;
        cfg.enable_org_shadow = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let _u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let u1 = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = seed * 9203 + 29;
        let mut x0 = rng_sign(&mut rng);
        let mut x1 = rng_sign(&mut rng);
        ag.step_observe(&[x0, x1], None);
        for t in 0..640usize {
            let a = t & 1;
            let r = 0.5 + 0.5 * x0;
            x0 = rng_sign(&mut rng);
            x1 = rng_sign(&mut rng);
            ag.step_transition_with_policy(a, None, r, &[x0, x1], false, true);
        }
        let q0_at = |a_ref: &UnifiedDynAgent, o: [f64; 2]| -> f64 {
            let mut z = a_ref.clone();
            z.step_observe(&o, None);
            z.query_reward(0)
        };
        let pre_0 = q0_at(&ag, [0.0, 0.0]);
        let pre_1 = q0_at(&ag, [0.7, 0.9]);
        for _ in 0..1_024usize {
            let r = 0.5 + 0.9 * x1;
            x0 = rng_sign(&mut rng);
            x1 = (0.8 + 0.2 * rng_sign(&mut rng)).clamp(-1.0, 1.0);
            ag.step_transition_with_policy(1, None, r, &[x0, x1], false, true);
            if ag.units().iter().any(|u| u.id == u1 && u.ext_grounded) {
                break;
            }
        }
        let joined = ag.units().iter().any(|u| u.id == u1 && u.ext_grounded);
        let post_0 = q0_at(&ag, [0.0, 0.0]);
        let post_1 = q0_at(&ag, [0.7, 0.9]);
        (
            usize::from(joined),
            usize::from(pre_0.to_bits() != post_0.to_bits()),
            usize::from(pre_1.to_bits() != post_1.to_bits()),
            ag.conservation_error(),
        )
    });
    let j_ok: usize = j2.iter().map(|r| r.0).sum();
    let j_d0: usize = j2.iter().map(|r| r.1).sum();
    let j_dp: usize = j2.iter().map(|r| r.2).sum();
    max_cons = max_cons.max(j2.iter().map(|r| r.3).fold(0.0f64, f64::max));
    println!(
        "  1c Shifted FreeSlotJoin | joined={j_ok}/{N48} | A0_orig_drift={j_d0}/{N48} | A0_pt_drift={j_dp}/{N48} | max_cons={max_cons:.2e}"
    );
    ok &= j_ok == N48 && j_d0 == 0 && j_dp == 0 && max_cons < 1e-12;
    println!("  R139-1 => {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_r139_2() -> bool {
    println!(
        "\n--- R139-2: Validation == Deployment Pinned-Origin Lock & D_deploy_old vs D_deploy_full ({S139_SEED_BASE}..={}) ---",
        S139_SEED_BASE + (N48 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    // 2a. Live pinned-origin check + A0/A1 old-basis vs full-function black-box verification (48 seeds)
    let r2a = par_map_seeds(N48, |s| {
        let seed = S139_SEED_BASE + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 2;
        cfg.max_active_units = 1;
        cfg.predict_obs = true;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.enable_action_value = false;
        cfg.enable_org_shadow = true;
        cfg.readout_lambda = 0.99;
        let mut ag = UnifiedDynAgent::new(cfg);
        let _u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = seed * 9431 + 19;
        let mut x0 = f64::from((rng_u64(&mut rng) & 1) as u32);
        let mut x1 = rng_sign(&mut rng);
        ag.step_observe(&[x0, x1], None);
        for t in 0..1_024usize {
            let a = t & 1;
            let r = if a == 0 { 0.8 * x0 } else { 0.3 + 0.4 * x0 };
            let nx0 = f64::from((rng_u64(&mut rng) & 1) as u32);
            let nx1 = rng_sign(&mut rng);
            ag.step_transition_with_policy(a, None, r, &[nx0, nx1], false, true);
            x0 = nx0;
            x1 = nx1;
        }
        let sw_pre = ag.stats().swaps_total;
        let _u1 = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut mismatches = 0usize;
        let mut checked = 0usize;
        let mut pre_ag = ag.clone();
        let mut cov_old_0 = Vec::new();
        let mut cov_old_1 = Vec::new();
        let mut cov_union_1 = Vec::new();
        for t in 0..2_048usize {
            let snap_before = ag.clone();
            let v_before: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
            let act = if (30..46).contains(&t) { 0 } else { 1 };
            let r_use = if act == 0 { 0.8 * x0 } else { 0.3 + 0.95 * x1 };
            let nx0 = f64::from((rng_u64(&mut rng) & 1) as u32);
            let nx1 = rng_sign(&mut rng);
            ag.step_transition_with_policy(act, None, r_use, &[nx0, nx1], false, true);
            x0 = nx0;
            x1 = nx1;
            if ag.stats().swaps_total > sw_pre {
                pre_ag = snap_before;
                cov_old_0 = v_before["model"]["r_core"][0]["cov"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect();
                cov_old_1 = v_before["model"]["r_core"][1]["cov"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect();
                cov_union_1 = v_before["model"]["org_shadow"]["expand"]["cov_union_r"][1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect();
                break;
            }
            let v_now: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
            if let Some(prop_v) = v_now["model"]["org_shadow"]["expand"].as_object() {
                checked += 1;
                for a in 0..2 {
                    if v_now["model"]["r_core"][a]["w"][0]
                        .as_f64()
                        .unwrap()
                        .to_bits()
                        != prop_v["r_heads"][a]["w"][0].as_f64().unwrap().to_bits()
                    {
                        mismatches += 1;
                    }
                    for d in 0..2 {
                        if v_now["model"]["obs_core"][a][d]["w"][0]
                            .as_f64()
                            .unwrap()
                            .to_bits()
                            != prop_v["obs_heads"][a][d]["w"][0]
                                .as_f64()
                                .unwrap()
                                .to_bits()
                        {
                            mismatches += 1;
                        }
                    }
                }
            }
        }
        let audit = ag.stats().last_org_commit.expect("audit");
        let q_at = |a_ref: &UnifiedDynAgent, act: usize, pt: [f64; 2]| -> f64 {
            let mut p = a_ref.clone();
            p.step_observe(&pt, None);
            p.query_reward(act)
        };
        let g0_0 = q_at(&ag, 0, [0.0, 0.0]) - q_at(&pre_ag, 0, [0.0, 0.0]);
        let g0_1 = (q_at(&ag, 0, [1.0, 0.0]) - q_at(&pre_ag, 0, [1.0, 0.0])) - g0_0;
        let dw0 = [g0_0, g0_1];
        let mut pw0_old = 0.0;
        for i in 0..2 {
            for j in 0..2 {
                pw0_old += dw0[i] * cov_old_0[i * 2 + j] * dw0[j];
            }
        }
        let g1_0 = q_at(&ag, 1, [0.0, 0.0]) - q_at(&pre_ag, 1, [0.0, 0.0]);
        let g1_old = (q_at(&ag, 1, [1.0, 0.0]) - q_at(&pre_ag, 1, [1.0, 0.0])) - g1_0;
        let g1_new = (q_at(&ag, 1, [0.0, 1.0]) - q_at(&pre_ag, 1, [0.0, 1.0])) - g1_0;
        let dw1_old = [g1_0, g1_old];
        let dw1_full = [g1_0, g1_old, g1_new];
        let mut pw1_old = 0.0;
        for i in 0..2 {
            for j in 0..2 {
                pw1_old += dw1_old[i] * cov_old_1[i * 2 + j] * dw1_old[j];
            }
        }
        let mut pw1_full = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                pw1_full += dw1_full[i] * cov_union_1[i * 3 + j] * dw1_full[j];
            }
        }
        let a0_dr = q_at(&ag, 0, [0.0, 0.0]).to_bits() != q_at(&pre_ag, 0, [0.0, 0.0]).to_bits();
        (
            mismatches,
            checked,
            usize::from(a0_dr),
            (audit.action_pert_r[0].1 - pw0_old).abs(),
            audit.action_pert_r[1].1,
            audit.action_pert_r[1].2,
            pw1_old,
            pw1_full,
            ag.conservation_error(),
        )
    });
    let tot_mm: usize = r2a.iter().map(|r| r.0).sum();
    let tot_chk: usize = r2a.iter().map(|r| r.1).sum();
    let tot_dr: usize = r2a.iter().map(|r| r.2).sum();
    let max_a0_err = r2a.iter().map(|r| r.3).fold(0.0f64, f64::max);
    let m_a1_old = r2a.iter().map(|r| r.4).sum::<f64>() / (N48 as f64);
    let m_a1_full = r2a.iter().map(|r| r.5).sum::<f64>() / (N48 as f64);
    let m_pw1_old = r2a.iter().map(|r| r.6).sum::<f64>() / (N48 as f64);
    let m_pw1_full = r2a.iter().map(|r| r.7).sum::<f64>() / (N48 as f64);
    max_cons = max_cons.max(r2a.iter().map(|r| r.8).fold(0.0f64, f64::max));
    println!(
        "  2a Live lock: mm={tot_mm}/{tot_chk} | A0_dr={tot_dr}/{N48} | A0_old_err={max_a0_err:.2e} | A1_old={m_a1_old:.5}(pw={m_pw1_old:.5}) << A1_full={m_a1_full:.5}(pw={m_pw1_full:.5})"
    );
    ok &= tot_mm == 0
        && tot_dr == 0
        && max_a0_err < 1e-12
        && m_a1_full > m_a1_old + 0.50
        && (m_a1_full - m_pw1_full).abs() < 5e-3;

    // 2b. Geometric perturbation decomposition: {0,1}, {0.2,1}, Correlated Shear S1 vs S2, Collinear Twins
    for &(label, lo, hi, b0, b1, exp_opt, exp_dep) in &[
        (
            "2b {0,1}  y=0.9*x    ",
            0.0f64,
            1.0f64,
            0.0f64,
            0.9f64,
            0.2025f64,
            0.4050f64,
        ),
        ("2b {.2,1} y=-.3+.8*x ", 0.2, 1.0, -0.3, 0.8, 0.1024, 0.3328),
    ] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_org_shadow = true;
            cfg.readout_lambda = 0.99;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9311 + 5;
            let mut x0 = lo;
            let mut x1 = rng_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_024usize {
                let a = t & 1;
                let r = b0 + b1 * x0;
                x0 = if (t / 2) % 2 == 0 { hi } else { lo };
                x1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(a, None, r, &[x0, x1], false, true);
            }
            let snap_pre: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
            let cov0: Vec<f64> = snap_pre["model"]["r_core"][0]["cov"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            let w_hi = (cov0[1] - lo) / (hi - lo);
            let emp_w = [1.0 - w_hi, w_hi];
            let pre_p: Vec<f64> = [lo, hi]
                .iter()
                .map(|&xv| {
                    let mut p = ag.clone();
                    p.step_observe(&[xv, 0.0], None);
                    p.query_reward(0)
                })
                .collect();
            let prev = ag.preview_org_drop_perturbation(&[u0]);
            let aud = prev
                .iter()
                .find(|h| h.action == 0 && h.obs_channel.is_none())
                .unwrap();
            let _u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            for _ in 0..2_048usize {
                let r = 0.5 + 1.1 * x1;
                x0 = if (rng_u64(&mut rng) & 1) == 0 { lo } else { hi };
                x1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(1, None, r, &[x0, x1], false, true);
                if ag.stats().swaps_total > 0 {
                    break;
                }
            }
            let sq: Vec<f64> = [lo, hi]
                .iter()
                .zip(pre_p.iter())
                .map(|(&xv, &yp)| {
                    let mut p = ag.clone();
                    p.step_observe(&[xv, 0.0], None);
                    (p.query_reward(0) - yp).powi(2)
                })
                .collect();
            let pw_emp = sq[0] * emp_w[0] + sq[1] * emp_w[1];
            (
                usize::from(ag.stats().swaps_total > 0),
                aud.schur_opt,
                aud.deployed_pert_old,
                (aud.deployed_pert_old - pw_emp).abs(),
                ag.conservation_error(),
            )
        });
        let sw: usize = rows.iter().map(|r| r.0).sum();
        let mo = rows.iter().map(|r| r.1).sum::<f64>() / (N48 as f64);
        let md = rows.iter().map(|r| r.2).sum::<f64>() / (N48 as f64);
        let me = rows.iter().map(|r| r.3).fold(0.0f64, f64::max);
        max_cons = max_cons.max(rows.iter().map(|r| r.4).fold(0.0f64, f64::max));
        println!(
            "  {label} | sw={sw}/{N48} | opt={mo:.4}(th={exp_opt:.4}) dep={md:.4}(th={exp_dep:.4}) | max|err|={me:.2e}"
        );
        ok &= sw == N48 && (mo - exp_opt).abs() < 5e-3 && (md - exp_dep).abs() < 5e-3 && me < 1e-11;
    }

    // Correlated Shear S1 vs S2 (48 seeds)
    let sh_rows = par_map_seeds(N48, |s| {
        let seed = S139_SEED_BASE + (s as u64);
        let run_b = |mixed: bool| -> (f64, f64, f64, f64) {
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 3;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_org_shadow = true;
            cfg.readout_lambda = 0.99;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9403 + 7;
            let cycle = [
                (1.0, 1.0),
                (-1.0, -1.0),
                (1.0, 1.0),
                (-1.0, -1.0),
                (1.0, 1.0),
                (-1.0, -1.0),
                (1.0, -1.0),
                (-1.0, 1.0),
            ];
            let mut idx = 0usize;
            let mut x3 = rng_sign(&mut rng);
            let (mut x, mut z) = cycle[0];
            ag.step_observe(&[x, if mixed { 0.5 * (x + z) } else { 0.5 * z }, x3], None);
            for t in 0..1_280usize {
                let a = t & 1;
                let r = 0.4 + 0.7 * z + if a == 0 { 0.25 * x } else { 0.0 };
                if a == 1 {
                    idx = (idx + 1) % cycle.len();
                }
                (x, z) = cycle[idx];
                x3 = rng_sign(&mut rng);
                ag.step_transition_with_policy(
                    a,
                    None,
                    r,
                    &[x, if mixed { 0.5 * (x + z) } else { 0.5 * z }, x3],
                    false,
                    true,
                );
            }
            let snap_pre: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
            let cov0: Vec<f64> = snap_pre["model"]["r_core"][0]["cov"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
            let pre_b: Vec<f64> = pts
                .iter()
                .map(|pt| {
                    let mut p = ag.clone();
                    p.step_observe(pt, None);
                    p.query_reward(0)
                })
                .collect();
            let prev = ag.preview_org_drop_perturbation(&[u1]);
            let aud = prev
                .iter()
                .find(|h| h.action == 0 && h.obs_channel.is_none())
                .unwrap();
            let _u2 = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            for _ in 0..2_048usize {
                let r = 0.4 + 1.1 * x3;
                idx = (idx + 1) % cycle.len();
                (x, z) = cycle[idx];
                x3 = rng_sign(&mut rng);
                ag.step_transition_with_policy(
                    1,
                    None,
                    r,
                    &[x, if mixed { 0.5 * (x + z) } else { 0.5 * z }, x3],
                    false,
                    true,
                );
                if ag.stats().swaps_total > 0 {
                    break;
                }
            }
            let pw = if ag.stats().swaps_total > 0
                && !ag.units().iter().any(|u| u.id == u1 && u.ext_grounded)
            {
                let post_b: Vec<f64> = pts
                    .iter()
                    .map(|pt| {
                        let mut p = ag.clone();
                        p.step_observe(pt, None);
                        p.query_reward(0)
                    })
                    .collect();
                let g0 = post_b[0] - pre_b[0];
                let dw = [g0, (post_b[1] - pre_b[1]) - g0, (post_b[2] - pre_b[2]) - g0];
                let mut q = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        q += dw[i] * cov0[i * 3 + j] * dw[j];
                    }
                }
                q
            } else {
                -1.0
            };
            (
                aud.schur_opt,
                aud.deployed_pert_old,
                pw,
                ag.conservation_error(),
            )
        };
        (run_b(true), run_b(false))
    });
    let mut sh_both = 0usize;
    let mut sh_err = 0.0f64;
    let mut sh_gap = 0.0f64;
    for ((o1, d1, pw1, c1), (o2, d2, pw2, c2)) in &sh_rows {
        max_cons = max_cons.max(*c1).max(*c2);
        if *pw1 >= 0.0 && *pw2 >= 0.0 {
            sh_both += 1;
            sh_err = sh_err.max((d1 - pw1).abs()).max((d2 - pw2).abs());
            sh_gap = sh_gap.max((d1 - d2).abs()).max((o1 - o2).abs());
        }
    }
    println!(
        "  2b Shear S1 vs S2 | both={sh_both}/{N48} | max|err|={sh_err:.2e} | max|S1-S2|={sh_gap:.2e}"
    );
    ok &= sh_both >= 44 && sh_err < 1e-11 && sh_gap < 5e-3;

    // Collinear twins (48 seeds)
    let tw_rows = par_map_seeds(N48, |s| {
        let seed = S139_SEED_BASE + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 3;
        cfg.max_active_units = 2;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.enable_action_value = false;
        cfg.enable_org_shadow = true;
        cfg.readout_lambda = 1.0;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = seed * 9511 + 19;
        let mut x0 = rng_sign(&mut rng);
        let mut x1 = rng_sign(&mut rng);
        ag.step_observe(&[x0, x1], None);
        for t in 0..640usize {
            let a = t & 1;
            let r = 0.3 + 0.8 * x0;
            x0 = rng_sign(&mut rng);
            x1 = rng_sign(&mut rng);
            ag.step_transition_with_policy(a, None, r, &[x0, x1], false, true);
        }
        let mut v: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
        let u1 = v["model"]["next_unit_id"].as_u64().unwrap();
        v["model"]["next_unit_id"] = serde_json::json!(u1 + 1);
        let mut cu = v["model"]["units"].as_array().unwrap()[0].clone();
        cu["id"] = serde_json::json!(u1);
        v["model"]["units"].as_array_mut().unwrap().push(cu);
        for k in ["states", "v_states", "last_gates"] {
            let val = v["rt"][k].as_array().unwrap()[0][1].clone();
            v["rt"][k]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!([u1, val]));
        }
        v["model"]["ext_active_ids"] = serde_json::json!([u0, u1]);
        v["model"]["active_ids"] = serde_json::json!([u0, u1]);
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
            let c: Vec<f64> = h["cov"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            h["dim"] = serde_json::json!(3);
            h["w"] = serde_json::json!([w[0], 0.5 * w[1] + 1.5, 0.5 * w[1] - 1.5]);
            h["h"] = serde_json::json!([hh[0], 0.5 * hh[1], 0.5 * hh[1]]);
            h["col_scale"] = serde_json::json!([1.0, 1.0, 1.0]);
            h["p"] = serde_json::json!([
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
            h["cov"] = serde_json::json!([c[0], c[1], c[1], c[2], c[3], c[3], c[2], c[3], c[3]]);
        }
        for u in v["model"]["units"].as_array_mut().unwrap() {
            u["q_proj"] = serde_json::json!([0.0, 0.0, 0.0]);
            u["phi_proj"]["dim"] = serde_json::json!(3);
            let r = u["phi_proj"]["ridge"].as_f64().unwrap();
            let mut p3 = vec![0.0; 9];
            for i in 0..3 {
                p3[i * 3 + i] = 1.0 / r;
            }
            u["phi_proj"]["p"] = serde_json::json!(p3);
        }
        let mut ag: UnifiedDynAgent =
            isla_core::load_bytes(&serde_json::to_vec(&v).unwrap()).unwrap();
        let pre_p: Vec<f64> = [-1.0, 1.0]
            .iter()
            .map(|&xv| {
                let mut p = ag.clone();
                p.step_observe(&[xv, 0.0], None);
                p.query_reward(0)
            })
            .collect();
        let p0 = ag.preview_org_drop_perturbation(&[u0]);
        let p1 = ag.preview_org_drop_perturbation(&[u1]);
        let a0 = p0
            .iter()
            .find(|h| h.action == 0 && h.obs_channel.is_none())
            .unwrap();
        let a1 = p1
            .iter()
            .find(|h| h.action == 0 && h.obs_channel.is_none())
            .unwrap();
        let _u2 = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        for _ in 0..2_048usize {
            let r = 0.3 + 0.8 * x0 + 0.8 * x1;
            x0 = rng_sign(&mut rng);
            x1 = rng_sign(&mut rng);
            ag.step_transition_with_policy(1, None, r, &[x0, x1], false, true);
            if !ag.units().iter().any(|u| u.id == u0 && u.ext_grounded)
                || !ag.units().iter().any(|u| u.id == u1 && u.ext_grounded)
            {
                break;
            }
        }
        let u0_in = ag.units().iter().any(|u| u.id == u0 && u.ext_grounded);
        let u1_in = ag.units().iter().any(|u| u.id == u1 && u.ext_grounded);
        let dropped = !u0_in || !u1_in;
        let aud = if !u1_in { a1 } else { a0 };
        let pw: f64 = [-1.0, 1.0]
            .iter()
            .zip(pre_p.iter())
            .map(|(&xv, &yp)| {
                let mut p = ag.clone();
                p.step_observe(&[xv, 0.0], None);
                (p.query_reward(0) - yp).powi(2)
            })
            .sum::<f64>()
            / 2.0;
        (
            usize::from(dropped),
            aud.schur_opt.max(aud.deployed_pert_old).max(pw),
            ag.conservation_error(),
        )
    });
    let tw_sw: usize = tw_rows.iter().map(|r| r.0).sum();
    let tw_err = tw_rows.iter().map(|r| r.1).fold(0.0f64, f64::max);
    max_cons = max_cons.max(tw_rows.iter().map(|r| r.2).fold(0.0f64, f64::max));
    println!(
        "  2b Twins | sw={tw_sw}/{N48} | max(opt,dep,pw)={tw_err:.2e} | max_cons={max_cons:.2e}"
    );
    ok &= tw_sw == N48 && tw_err < 1e-11 && max_cons < 1e-12;
    println!("  R139-2 => {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_r139_3() -> bool {
    println!(
        "\n--- R139-3: Actual-Cost Swap Frontier, 3-Act act_pass Risk, Uncovered/Terminal Protection & Behavioral Protection ({S139_SEED_BASE}..={}) ---",
        S139_SEED_BASE + (N48 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    // 3a. {0,1} swap frontier (Weak 0.35, Mid 0.42, Strong 0.95)
    for &(label, amp1, lo_sw, hi_sw) in &[
        ("3a {0,1} Weak  (0.35)", 0.35f64, 0usize, 0usize),
        ("3a {0,1} Mid   (0.42)", 0.42, 0, 1),
        ("3a {0,1} Strong(0.95)", 0.95, 46, N48),
    ] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9613 + 3;
            let mut x0 = f64::from((rng_u64(&mut rng) & 1) as u32);
            let mut x1 = rng_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_024usize {
                let a = t & 1;
                let r = if a == 0 { 0.9 * x0 } else { 0.5 };
                x0 = f64::from((rng_u64(&mut rng) & 1) as u32);
                x1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(a, None, r, &[x0, x1], false, true);
            }
            let mut z0 = ag.clone();
            z0.step_observe(&[0.0, 0.0], None);
            let q0_pre = z0.query_reward(0);
            let sw_pre = ag.stats().swaps_total;
            let _u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            for _ in 0..2_048usize {
                let r = 0.5 + amp1 * x1;
                x0 = f64::from((rng_u64(&mut rng) & 1) as u32);
                x1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(1, None, r, &[x0, x1], false, true);
            }
            let mut z1 = ag.clone();
            z1.step_observe(&[0.0, 0.0], None);
            (
                usize::from(ag.stats().swaps_total > sw_pre),
                usize::from(q0_pre.to_bits() != z1.query_reward(0).to_bits()),
                ag.conservation_error(),
            )
        });
        let sw: usize = rows.iter().map(|r| r.0).sum();
        let dr: usize = rows.iter().map(|r| r.1).sum();
        max_cons = max_cons.max(rows.iter().map(|r| r.2).fold(0.0f64, f64::max));
        println!("  {label} | swaps={sw:>2}/{N48} | A0_orig_drift={dr}/{N48}");
        ok &= sw >= lo_sw && sw <= hi_sw && dr == 0;
    }

    // 3b. 3-action `act_pass` risk pricing
    for &(label, amp12, expect_strong) in &[
        ("3b 3-Act Weak  (0.15)", 0.15f64, false),
        ("3b 3-Act Strong(0.95)", 0.95, true),
    ] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 3, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = true;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9719 + 11;
            let mut x0 = rng_sign(&mut rng);
            let mut x1 = rng_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_536usize {
                let a = t % 3;
                let r = if a == 0 { 0.5 + 0.9 * x0 } else { 0.5 };
                x0 = rng_sign(&mut rng);
                x1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(a, Some(&[1.0 / 3.0; 3]), r, &[x0, x1], false, true);
            }
            let mut z0 = ag.clone();
            z0.step_observe(&[0.0, 0.0], None);
            let q0_pre = z0.query_reward(0);
            let sw_pre = ag.stats().swaps_total;
            let _u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            for t in 0..2_048usize {
                let a = 1 + (t & 1);
                let u12 = if a == 2 { 1.0 } else { -1.0 };
                let r = 0.5 + amp12 * u12 * x1;
                x0 = rng_sign(&mut rng);
                x1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(
                    a,
                    Some(&[0.0, 0.5, 0.5]),
                    r,
                    &[x0, x1],
                    false,
                    true,
                );
            }
            let mut z1 = ag.clone();
            z1.step_observe(&[0.0, 0.0], None);
            let by_act = ag
                .stats()
                .last_org_commit
                .is_some_and(|c| c.by_action_value);
            (
                usize::from(ag.stats().swaps_total > sw_pre),
                usize::from(by_act),
                usize::from(q0_pre.to_bits() != z1.query_reward(0).to_bits()),
                ag.conservation_error(),
            )
        });
        let sw: usize = rows.iter().map(|r| r.0).sum();
        let ba: usize = rows.iter().map(|r| r.1).sum();
        let dr: usize = rows.iter().map(|r| r.2).sum();
        max_cons = max_cons.max(rows.iter().map(|r| r.3).fold(0.0f64, f64::max));
        println!("  {label} | swaps={sw:>2}/{N48} (by_act={ba:>2}) | A0_orig_drift={dr}/{N48}");
        ok &= dr == 0
            && if expect_strong {
                sw >= 44 && ba >= 40
            } else {
                sw == 0
            };
    }

    // 3c. Low-prob action (0%, 0.5%, 5%), Terminal obs (TermA0, TermA1), Mixed absent (z=0), & Sparse 1/8 dead cleanup
    let mut lowp_drops = 0usize;
    for &(act_val, p1) in &[
        (true, 0.0f64),
        (true, 0.005),
        (true, 0.05),
        (false, 0.0),
        (false, 0.05),
    ] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 4;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = act_val;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 7127 + 9;
            let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
            ag.step_observe(&o, None);
            for t in 0..1_024usize {
                let a = t & 1;
                let r = if a == 1 { 0.5 + 0.45 * o[0] } else { 0.5 };
                o = [rng_sign(&mut rng), rng_sign(&mut rng)];
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            }
            for _ in 0..2_048usize {
                let a = usize::from(rng_f64(&mut rng) < p1);
                let ps = [1.0 - p1, p1];
                let r = if a == 1 { 0.5 + 0.45 * o[0] } else { 0.5 };
                o = [rng_sign(&mut rng), rng_sign(&mut rng)];
                ag.step_transition_with_policy(a, Some(&ps), r, &o, false, true);
            }
            usize::from(!ag.units().iter().any(|u| u.id == u0 && u.ext_grounded))
        });
        lowp_drops += rows.iter().sum::<usize>();
    }
    let mut term_prot_drops = 0usize;
    let mut sparse_dead_drops = 0usize;
    for &(mode, steps_p2) in &[(1usize, 1_600usize), (2, 2_400), (3, 4_096)] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S139_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 2;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 6007 + 23;
            let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
            ag.step_observe(&o, None);
            for t in 0..1_024usize {
                let a = t & 1;
                let r = f64::from((rng_u64(&mut rng) & 1) as u32);
                let nx = if a == 1 { -o[0] } else { rng_sign(&mut rng) };
                o = [nx, rng_sign(&mut rng)];
                ag.step_transition_with_policy(a, None, r, &o, false, true);
            }
            for t in 0..steps_p2 {
                let a = if mode == 1 { 0 } else { t & 1 };
                let term = match mode {
                    1 => true,
                    2 => a == 1,
                    _ => rng_f64(&mut rng) >= 0.125,
                };
                let r = f64::from((rng_u64(&mut rng) & 1) as u32);
                let nx = if mode == 3 {
                    rng_sign(&mut rng)
                } else if a == 1 {
                    -o[0]
                } else {
                    rng_sign(&mut rng)
                };
                o = [nx, rng_sign(&mut rng)];
                ag.step_transition_with_policy(a, None, r, &o, term, true);
                if term {
                    o = [rng_sign(&mut rng), rng_sign(&mut rng)];
                    ag.step_observe(&o, None);
                }
            }
            usize::from(!ag.units().iter().any(|u| u.id == u0 && u.ext_grounded))
        });
        let dr: usize = rows.iter().sum();
        if mode == 3 {
            sparse_dead_drops = dr;
        } else {
            term_prot_drops += dr;
        }
    }
    let mixed_abs_drops: usize = par_map_seeds(N48, |s| {
        let seed = S139_SEED_BASE + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 4;
        cfg.max_active_units = 2;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.enable_action_value = false;
        cfg.enable_adaptive_rls = true;
        cfg.enable_directional_forgetting = true;
        cfg.dormant_mode = DormantMode::MetaLearned;
        cfg.enable_org_shadow = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let _u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u1 = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = seed * 6553 + 17;
        let mut x = rng_sign(&mut rng);
        let mut z = rng_sign(&mut rng);
        ag.step_observe(&[x, 0.5 * (x + z)], None);
        for t in 0..1_024usize {
            let a = t & 1;
            let r = 0.5 + 0.5 * z;
            x = rng_sign(&mut rng);
            z = rng_sign(&mut rng);
            ag.step_transition_with_policy(a, None, r, &[x, 0.5 * (x + z)], false, true);
        }
        for t in 0..2_048usize {
            let a = t & 1;
            let r = 0.5;
            x = rng_sign(&mut rng);
            ag.step_transition_with_policy(a, None, r, &[x, 0.5 * x], false, true);
        }
        usize::from(!ag.units().iter().any(|u| u.id == u1 && u.ext_grounded))
    })
    .iter()
    .sum();
    println!(
        "  3c Protection: low_prob_drops={lowp_drops}/240 | term_obs_drops={term_prot_drops}/96 | mixed_absent_drops={mixed_abs_drops}/{N48} | sparse_1/8_dead_drops={sparse_dead_drops}/{N48}"
    );
    ok &=
        lowp_drops == 0 && term_prot_drops == 0 && mixed_abs_drops == 0 && sparse_dead_drops >= 40;

    // 3d. Persistent behavioral protection under low exploration (`eps = 0.01`, `dev131_3b` protocol)
    let r3d = par_map_seeds(N48, |s| {
        let seed = S139_SEED_BASE + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 1;
        cfg.predict_obs = true;
        cfg.enable_action_value = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 3167 + 1;
        let mut pr = seed * 3167 + 2;
        let mut d_sig = rng_sign(&mut er);
        let mut b_sig = rng_sign(&mut er);
        ag.step_observe(&[d_sig, b_sig], None);
        let mut hits_p2 = 0.0;
        let mut cnt_p2 = 0.0;
        let mut p1_prot_id: Option<u64> = None;
        let mut p2_held = true;
        for t in 0..15_000usize {
            let eps = if (5_000..9_000).contains(&t) {
                0.01
            } else {
                0.20
            };
            let (ps, _) = ag.query_action_policy(eps);
            let a = sample_policy(&ps, &mut pr);
            let want = usize::from(d_sig > 0.0);
            if (5_000..9_000).contains(&t) {
                if a == want {
                    hits_p2 += 1.0;
                }
                cnt_p2 += 1.0;
            }
            let r = if t < 9_000 {
                let good = a == want;
                let noisy = rng_f64(&mut er) < 0.25;
                f64::from(good ^ noisy)
            } else {
                f64::from((rng_u64(&mut er) & 1) as u32)
            };
            d_sig = rng_sign(&mut er);
            b_sig = -b_sig;
            ag.step_transition_with_policy(a, Some(&ps), r, &[d_sig, b_sig], false, true);
            if t == 4_999 {
                p1_prot_id = ag
                    .units()
                    .into_iter()
                    .find(|u| {
                        u.c > 0.0
                            && u.act_proven
                            && (u.j.src == Src::Obs(0) || u.k.src == Src::Obs(0))
                    })
                    .map(|u| u.id);
            } else if (5_000..9_000).contains(&t)
                && let Some(pid) = p1_prot_id
                && !ag
                    .units()
                    .iter()
                    .any(|u| u.id == pid && u.c > 0.0 && u.act_proven)
            {
                p2_held = false;
            }
        }
        let end_prot = ag.units().iter().any(|u| u.c > 0.0 && u.act_proven);
        let end_b = ag
            .units()
            .iter()
            .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)));
        (
            usize::from(p1_prot_id.is_some()),
            usize::from(p1_prot_id.is_some() && p2_held),
            hits_p2 / cnt_p2,
            usize::from(end_prot),
            usize::from(end_b),
            ag.conservation_error(),
        )
    });
    let p1p: usize = r3d.iter().map(|r| r.0).sum();
    let p2s: usize = r3d.iter().map(|r| r.1).sum();
    let p2acc = r3d.iter().map(|r| r.2).sum::<f64>() / (N48 as f64);
    let p3p: usize = r3d.iter().map(|r| r.3).sum();
    let p3b: usize = r3d.iter().map(|r| r.4).sum();
    max_cons = max_cons.max(r3d.iter().map(|r| r.5).fold(0.0f64, f64::max));
    println!(
        "  3d BehavioralProt: p1_prot={p1p}/{N48} | p2_same_id={p2s}/{p1p} | p2_acc={p2acc:.4} | p3_prot={p3p}/{N48} | p3_B={p3b}/{N48} | max_cons={max_cons:.2e}"
    );
    ok &= p1p >= 24 && p2s == p1p && p2acc >= 0.88 && p3p == 0 && max_cons < 1e-12;
    println!("  R139-3 => {}", if ok { "PASS" } else { "FAIL" });
    ok
}

pub fn run_stage13_9() -> bool {
    println!("=========================================================================");
    println!(
        "ISLA v2 Stage 13.9 Confirmatory Suite (Unseen Seeds {S139_SEED_BASE}..={})",
        S139_SEED_BASE + (N48 as u64) - 1
    );
    println!("=========================================================================");
    let r1 = run_r139_1();
    let r2 = run_r139_2();
    let r3 = run_r139_3();
    let r4 = part_b::run_r139_4();
    let r5 = part_b::run_r139_5();
    let r6 = part_b::run_r139_6();
    let pass_cnt = [r1, r2, r3, r4, r5, r6].into_iter().filter(|&b| b).count();
    let all_ok = pass_cnt == 6;
    println!("=========================================================================");
    println!(
        "STAGE 13.9 SUMMARY: R139-1={} R139-2={} R139-3={} R139-4={} R139-5={} R139-6={} => {} ({pass_cnt}/6)",
        if r1 { "PASS" } else { "FAIL" },
        if r2 { "PASS" } else { "FAIL" },
        if r3 { "PASS" } else { "FAIL" },
        if r4 { "PASS" } else { "FAIL" },
        if r5 { "PASS" } else { "FAIL" },
        if r6 { "PASS" } else { "FAIL" },
        if all_ok { "PASS" } else { "FAIL" },
    );
    println!("=========================================================================");
    all_ok
}
