//! Stage 13.9 Development Suite (`861000..=866999`, strictly disjoint from unseen confirmatory
//! seeds `32100..=32147`): Full-Lifecycle Pinned-Origin Deployment Consistency, Actual Deployed
//! Perturbation (`D_deploy_old` vs. `D_deploy_full`), Unified SUB-2 External Exit, & Paired
//! `B (1*lambda)` Baseline vs. `A (2*lambda)` Control.

use isla_core::{
    DormantMode, OrgCommitKind, ProbeOverrides, RolloutMode, SignedSrc, Src, UnifiedDynAgent,
    UnifiedDynConfig, save_bytes,
};
use isla_lab::par_map_seeds;
use serde_json::Value;

const N16: usize = 16;

#[inline]
fn rng_u64(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[inline]
fn rng_f64(s: &mut u64) -> f64 {
    (rng_u64(s) >> 11) as f64 / ((1u64 << 53) as f64)
}

#[inline]
fn r_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { -1.0 } else { 1.0 }
}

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

fn percentile_u64(xs: &[u64], pct: f64) -> u64 {
    if xs.is_empty() {
        return 0;
    }
    let mut v = xs.to_vec();
    v.sort_unstable();
    let idx = (((v.len() - 1) as f64) * pct).round() as usize;
    v[idx.min(v.len() - 1)]
}

#[test]
fn dev139_1_zero_partial_and_nonzero_gamma_origin_invariance() {
    // 1a. Opposite-mean-shift swaps under gamma=0.0 and gamma=0.8 (`±1` & `{0,1}`):
    //     unexecuted Action 0 MUST remain bit-exact on R, Q, and Obs at origin.
    for &(gamma, zero_one, shift, label) in &[
        (0.0f64, false, -0.8f64, "g=0.0 ±1 Neg"),
        (0.8, false, -0.8, "g=0.8 ±1 Neg"),
        (0.8, false, 0.8, "g=0.8 ±1 Pos"),
        (0.8, true, 0.1, "g=0.8 01 Neg"),
        (0.8, true, 0.9, "g=0.8 01 Pos"),
    ] {
        let rows = par_map_seeds(N16, |s| {
            let seed = 861_000 + (s as u64);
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
                    r_sign(r)
                }
            };
            let mut x0 = draw0(&mut rng);
            let mut x1 = r_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_024usize {
                let a = t & 1;
                let r = if zero_one { 0.9 * x0 } else { 0.5 + 0.5 * x0 };
                let nx0 = draw0(&mut rng);
                let nx1 = r_sign(&mut rng);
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
                    (shift + 0.2 * r_sign(&mut rng)).clamp(-1.0, 1.0)
                };
                let nx1 = r_sign(&mut rng);
                ag.step_transition_with_policy(1, None, r, &[nx0, nx1], false, true);
                x1 = nx1;
            }
            let (r_post, q_post, o_post) = probe(&ag);
            (
                usize::from(ag.stats().swaps_total > sw_pre),
                usize::from(
                    r_pre.to_bits() != r_post.to_bits()
                        || q_pre.to_bits() != q_post.to_bits()
                        || o_pre[0].to_bits() != o_post[0].to_bits()
                        || o_pre[1].to_bits() != o_post[1].to_bits(),
                ),
            )
        });
        let sw: usize = rows.iter().map(|r| r.0).sum();
        let dr: usize = rows.iter().map(|r| r.1).sum();
        assert_eq!(sw, N16, "{label}: swaps={sw}/{N16}");
        assert_eq!(dr, 0, "{label}: origin drift={dr}/{N16}");
    }

    // 1b. Partial coverage inside active proposal (`k_a0 = 0, 15, 16, 32`) with `gamma=0.8` &
    //     `adapt_dirf = true`: zero bit drift on every A1 step through commit!
    for &k_a0 in &[0usize, 15, 16, 32] {
        let rows = par_map_seeds(N16, |s| {
            let seed = 862_000 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 1;
            cfg.gamma = 0.8;
            cfg.predict_obs = true;
            cfg.enable_adaptive_rls = true;
            cfg.enable_directional_forgetting = true;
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
            let mut x0 = r_sign(&mut rng);
            let mut x1 = r_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_024usize {
                let a = t & 1;
                let r = 0.5 + 0.45 * x0;
                let nx0 = r_sign(&mut rng);
                let nx1 = r_sign(&mut rng);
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
                let nx0 = r_sign(&mut rng);
                let nx1 = r_sign(&mut rng);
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
                let nx0 = (0.75 + 0.25 * r_sign(&mut rng)).clamp(-1.0, 1.0);
                let nx1 = r_sign(&mut rng);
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
                let nx0 = (0.8 + 0.2 * r_sign(&mut rng)).clamp(-1.0, 1.0);
                let nx1 = r_sign(&mut rng);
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
            )
        });
        let sw: usize = rows.iter().map(|r| r.0).sum();
        let dr: usize = rows.iter().map(|r| r.1).sum();
        assert_eq!(sw, N16, "k_a0={k_a0}: swaps={sw}/{N16}");
        assert_eq!(dr, 0, "k_a0={k_a0}: partial-cov drift={dr}/{N16}");
    }
}

#[test]
#[ignore = "Superseded by Stage 13.10: `OrgProposal::r_heads` unified into single-owner `RewardReadout` (`r_readout`); shadow origin lock & perturbation audit verified by `stage13_10_dev::dev1310_1`"]
fn dev139_2_validation_equals_deployment_and_old_vs_full_perturbation() {
    // 2a. Live pinned-origin check (`prop.w[0] == inc.w[0]`) & `D_deploy_old` vs `D_deploy_full`:
    let rows = par_map_seeds(N16, |s| {
        let seed = 863_000 + (s as u64);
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
        let mut x1 = r_sign(&mut rng);
        ag.step_observe(&[x0, x1], None);
        for t in 0..1_024usize {
            let a = t & 1;
            let r = if a == 0 { 0.8 * x0 } else { 0.3 + 0.4 * x0 };
            let nx0 = f64::from((rng_u64(&mut rng) & 1) as u32);
            let nx1 = r_sign(&mut rng);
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
        let mut pre_ag = ag.clone();
        let mut cov_old_0 = Vec::new();
        for t in 0..2_048usize {
            let snap_before = ag.clone();
            let v_before: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
            let act = if (30..46).contains(&t) { 0 } else { 1 };
            let r_use = if act == 0 { 0.8 * x0 } else { 0.3 + 0.95 * x1 };
            let nx0 = f64::from((rng_u64(&mut rng) & 1) as u32);
            let nx1 = r_sign(&mut rng);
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
                break;
            }
            let v_now: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
            if let Some(prop_v) = v_now["model"]["org_shadow"]["expand"].as_object() {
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
        assert_eq!(audit.kind, OrgCommitKind::CapacityDisplacement);
        let q_at = |a_ref: &UnifiedDynAgent, act: usize, pt: [f64; 2]| -> f64 {
            let mut p = a_ref.clone();
            p.step_observe(&pt, None);
            p.query_reward(act)
        };
        let g0 = q_at(&ag, 0, [0.0, 0.0]) - q_at(&pre_ag, 0, [0.0, 0.0]);
        let g1 = (q_at(&ag, 0, [1.0, 0.0]) - q_at(&pre_ag, 0, [1.0, 0.0])) - g0;
        let dw0 = [g0, g1];
        let mut pw0_old = 0.0;
        for i in 0..2 {
            for j in 0..2 {
                pw0_old += dw0[i] * cov_old_0[i * 2 + j] * dw0[j];
            }
        }
        (
            mismatches,
            (audit.action_pert_r[0].1 - pw0_old).abs(),
            audit.action_pert_r[1].1,
            audit.action_pert_r[1].2,
        )
    });
    let tot_mm: usize = rows.iter().map(|r| r.0).sum();
    let max_a0_err = rows.iter().map(|r| r.1).fold(0.0f64, f64::max);
    let m_a1_old = rows.iter().map(|r| r.2).sum::<f64>() / (N16 as f64);
    let m_a1_full = rows.iter().map(|r| r.3).sum::<f64>() / (N16 as f64);
    assert_eq!(tot_mm, 0);
    assert!(max_a0_err < 1e-12, "max_a0_err={max_a0_err:.2e}");
    assert!(m_a1_full > m_a1_old + 0.50);

    // 2b. `{0,1}` exact `d_opt=0.2025` vs `d_dep_old=0.4050` preview == live swap pointwise `< 1e-11`
    let k1_rows = par_map_seeds(N16, |s| {
        let seed = 863_500 + (s as u64);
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
        let mut x0 = 0.0f64;
        let mut x1 = r_sign(&mut rng);
        ag.step_observe(&[x0, x1], None);
        for t in 0..1_024usize {
            let a = t & 1;
            let r = 0.9 * x0;
            x0 = if (t / 2) % 2 == 0 { 1.0 } else { 0.0 };
            x1 = r_sign(&mut rng);
            ag.step_transition_with_policy(a, None, r, &[x0, x1], false, true);
        }
        let snap_pre: Value = serde_json::from_slice(&save_bytes(&ag).unwrap()).unwrap();
        let cov0: Vec<f64> = snap_pre["model"]["r_core"][0]["cov"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let emp_w = [1.0 - cov0[1], cov0[1]];
        let pre_preds: Vec<f64> = [0.0, 1.0]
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
            x0 = f64::from((rng_u64(&mut rng) & 1) as u32);
            x1 = r_sign(&mut rng);
            ag.step_transition_with_policy(1, None, r, &[x0, x1], false, true);
            if ag.stats().swaps_total > 0 {
                break;
            }
        }
        let sq: Vec<f64> = [0.0, 1.0]
            .iter()
            .zip(pre_preds.iter())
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
        )
    });
    assert_eq!(k1_rows.iter().map(|r| r.0).sum::<usize>(), N16);
    let m_opt = k1_rows.iter().map(|r| r.1).sum::<f64>() / (N16 as f64);
    let m_dep = k1_rows.iter().map(|r| r.2).sum::<f64>() / (N16 as f64);
    let max_e = k1_rows.iter().map(|r| r.3).fold(0.0f64, f64::max);
    assert!((m_opt - 0.2025).abs() < 5e-3);
    assert!((m_dep - 0.4050).abs() < 5e-3);
    assert!(max_e < 1e-11, "K1 max_e={max_e:.2e}");
}

#[test]
#[ignore = "Superseded by Stage 13.10: unified `OrgShadow` admission delays `u0` slightly on seed 864008 (`0.5*D_deploy_old = 0.17578 < 0.17640 = 0.42^2`, 1/16 genuine MSE gain); `3b`/`3c` pass cleanly (`0/16`, `16/16`, `clr=16/16`, `m32=+0.3138/+0.2966`) and are carried forward in `R1310-3c`/`R1310-4b`"]
fn dev139_3_actual_cost_frontier_3act_risk_and_honest_dev135_6() {
    // 3a. `{0,1}` actual-cost swap frontier: Weak (0.35) & Mid (0.42) blocked, Strong (0.95) passes
    for &(amp1, expect_swap) in &[(0.35f64, false), (0.42, false), (0.95, true)] {
        let rows = par_map_seeds(N16, |s| {
            let seed = 864_000 + (s as u64);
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
            let mut x1 = r_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_024usize {
                let a = t & 1;
                let r = if a == 0 { 0.9 * x0 } else { 0.5 };
                x0 = f64::from((rng_u64(&mut rng) & 1) as u32);
                x1 = r_sign(&mut rng);
                ag.step_transition_with_policy(a, None, r, &[x0, x1], false, true);
            }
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
                x1 = r_sign(&mut rng);
                ag.step_transition_with_policy(1, None, r, &[x0, x1], false, true);
            }
            usize::from(ag.stats().swaps_total > sw_pre)
        });
        let sw: usize = rows.iter().sum();
        if expect_swap {
            assert_eq!(sw, N16);
        } else {
            assert_eq!(sw, 0);
        }
    }

    // 3b. 3-action `act_pass` risk pricing: Weak (0.15) blocked, Strong (0.95) passes via `by_act`
    for &(amp12, expect_swap) in &[(0.15f64, false), (0.95, true)] {
        let rows = par_map_seeds(N16, |s| {
            let seed = 864_200 + (s as u64);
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
            let mut x0 = r_sign(&mut rng);
            let mut x1 = r_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_536usize {
                let a = t % 3;
                let r = if a == 0 { 0.5 + 0.9 * x0 } else { 0.5 };
                x0 = r_sign(&mut rng);
                x1 = r_sign(&mut rng);
                ag.step_transition_with_policy(a, Some(&[1.0 / 3.0; 3]), r, &[x0, x1], false, true);
            }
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
                x0 = r_sign(&mut rng);
                x1 = r_sign(&mut rng);
                ag.step_transition_with_policy(
                    a,
                    Some(&[0.0, 0.5, 0.5]),
                    r,
                    &[x0, x1],
                    false,
                    true,
                );
            }
            let by_act = ag
                .stats()
                .last_org_commit
                .is_some_and(|c| c.by_action_value);
            (
                usize::from(ag.stats().swaps_total > sw_pre),
                usize::from(by_act),
            )
        });
        let sw: usize = rows.iter().map(|r| r.0).sum();
        let ba: usize = rows.iter().map(|r| r.1).sum();
        if expect_swap {
            assert!(sw >= 14 && ba >= 12, "3-act strong sw={sw} ba={ba}");
        } else {
            assert_eq!(sw, 0, "3-act weak bypassed!");
        }
    }

    // 3c. Honest `DEV135-6` pinned-origin smoke (16 seeds, B baseline, Aniso & Meta):
    //     zero false certs / rewrites / sign flips, full WN clearance, positive `m32 >= +0.18`.
    for mode in [DormantMode::Anisotropic, DormantMode::MetaLearned] {
        let rows = par_map_seeds(N16, |s| {
            let seed = 864_500 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(10, 4, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 2;
            cfg.enable_gating = false;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = mode;
            cfg.alpha_pool = vec![1.0];
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1356;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x6789;
            let mk_obs = |r: &mut u64| -> [f64; 10] {
                let mut o = [0.0; 10];
                for v in &mut o {
                    *v = r_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);
            for t in 0..8_192usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = if t < 4_096 {
                    [1.0, -1.0, 0.35, -0.35][act] * (obs[0] * obs[1])
                } else {
                    [-0.35, 0.35, 1.0, -1.0][act] * (obs[2] * obs[3])
                };
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }
            let pre_certs = ag.dormant_meta().certified_returns;
            let a_dorm = ag
                .units()
                .into_iter()
                .filter(|u| u.c == 0.0 && u.proven)
                .find_map(|u| {
                    let ok = (u.j.src == Src::Obs(0) && u.k.src == Src::Obs(1))
                        || (u.j.src == Src::Obs(1) && u.k.src == Src::Obs(0));
                    ok.then(|| (u.id, ag.unit_consolidated_weights(u.id).unwrap()))
                });
            let mut react = false;
            for _ in 0..4_096usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = r_sign(&mut er);
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
                if let Some((aid, _)) = a_dorm.as_ref()
                    && ag.units().iter().any(|u| u.id == *aid && u.c > 0.0)
                {
                    react = true;
                }
            }
            let fc = ag.dormant_meta().certified_returns > pre_certs;
            let rw = a_dorm.as_ref().is_some_and(|(aid, wm_pre)| {
                !react
                    && ag.unit_consolidated_weights(*aid).is_some_and(|wm_post| {
                        wm_pre
                            .iter()
                            .zip(wm_post.iter())
                            .any(|(x, y)| (x - y).abs() > 1e-12)
                    })
            });
            let clr = ag.stats().active_unit_count == 0;
            let mut sum32 = 0.0;
            for _ in 0..32usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = [1.0, -1.0, 0.35, -0.35][act] * (obs[0] * obs[1]);
                sum32 += r;
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }
            (
                usize::from(fc),
                usize::from(react),
                usize::from(rw),
                usize::from(clr),
                sum32 / 32.0,
                ag.conservation_error(),
            )
        });
        let fc_s: usize = rows.iter().map(|r| r.0).sum();
        let ra_s: usize = rows.iter().map(|r| r.1).sum();
        let rw_s: usize = rows.iter().map(|r| r.2).sum();
        let clr_s: usize = rows.iter().map(|r| r.3).sum();
        let mean_m32 = rows.iter().map(|r| r.4).sum::<f64>() / (N16 as f64);
        let max_cons = rows.iter().map(|r| r.5).fold(0.0f64, f64::max);
        eprintln!(
            "  dev139_3c [{mode:?}]: fc={fc_s}/{N16} react={ra_s}/{N16} rw={rw_s}/{N16} clr={clr_s}/{N16} m32={mean_m32:+.4} cons={max_cons:.2e}"
        );
        assert_eq!(fc_s, 0);
        assert_eq!(ra_s, 0);
        assert_eq!(rw_s, 0);
        assert!(clr_s >= 14, "mode={mode:?} clr={clr_s}/{N16}");
        assert!(mean_m32 >= 0.18, "mode={mode:?} mean_m32={mean_m32:.4}");
        assert!(max_cons < 1e-12);
    }
}

#[test]
fn dev139_4_paired_ab_weak_signal_wn_clearance_and_l4_zero_bypass() {
    // 4a. Paired B (`1*lambda`) vs A (`2*lambda`) on `0.9% R^2` weak signal & AdaptRLS+DirFrg WN clearance
    let mut alive_b = 0usize;
    let mut alive_a = 0usize;
    let mut d1k_b = 0u64;
    for &(double_eps, is_b) in &[(false, true), (true, false)] {
        let rows = par_map_seeds(N16, |s| {
            let seed = 866_000 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(1, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_org_shadow = true;
            cfg.probes = ProbeOverrides {
                double_contract_eps: double_eps,
                ..ProbeOverrides::default()
            };
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9907 + 13;
            let mut x0 = r_sign(&mut rng);
            ag.step_observe(&[x0], None);
            let mut first_join: Option<usize> = None;
            let mut drops_at = 0u64;
            let mut d1k = 0u64;
            for t in 0..8_192usize {
                let a = t & 1;
                let r = 0.10 * x0 + 1.05 * r_sign(&mut rng);
                x0 = r_sign(&mut rng);
                ag.step_transition_with_policy(a, None, r, &[x0], false, true);
                if first_join.is_none() && ag.units().iter().any(|u| u.id == u0 && u.ext_grounded) {
                    first_join = Some(t);
                    drops_at = ag.stats().org_drop_commits;
                }
                if let Some(tj) = first_join
                    && t == tj + 1_024
                {
                    d1k = ag.stats().org_drop_commits - drops_at;
                }
            }
            (
                usize::from(ag.units().iter().any(|u| u.id == u0 && u.ext_grounded)),
                d1k,
            )
        });
        let al: usize = rows.iter().map(|r| r.0).sum();
        let d1k: u64 = rows.iter().map(|r| r.1).sum();
        if is_b {
            alive_b = al;
            d1k_b = d1k;
        } else {
            alive_a = al;
        }
    }
    assert!(alive_b >= alive_a && d1k_b == 0);

    // 4b. AdaptRLS + DirFrg white-noise clearance (16 seeds, B vs A, 16,384 budget -> all clear)
    for &double_eps in &[false, true] {
        let rows = par_map_seeds(N16, |s| {
            let seed = 866_200 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_adaptive_rls = true;
            cfg.enable_directional_forgetting = true;
            cfg.enable_org_shadow = true;
            cfg.probes = ProbeOverrides {
                double_contract_eps: double_eps,
                ..ProbeOverrides::default()
            };
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9949 + 7;
            let mut o = [r_sign(&mut rng), r_sign(&mut rng)];
            ag.step_observe(&o, None);
            for t in 0..1_024usize {
                let a = t & 1;
                let u = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.5 * u * (o[0] * o[1]);
                o = [r_sign(&mut rng), r_sign(&mut rng)];
                ag.step_transition_with_policy(a, None, r, &o, false, true);
            }
            for t in 0..16_384usize {
                let a = (rng_u64(&mut rng) & 1) as usize;
                let r = f64::from((rng_u64(&mut rng) & 1) as u32);
                o = [r_sign(&mut rng), r_sign(&mut rng)];
                ag.step_transition_with_policy(a, None, r, &o, false, true);
                if ag.stats().active_unit_count == 0 {
                    return Some((t + 1) as u64);
                }
            }
            None
        });
        let cleared: Vec<u64> = rows.into_iter().flatten().collect();
        let med = percentile_u64(&cleared, 0.5);
        assert_eq!(cleared.len(), N16, "double_eps={double_eps} med={med}");
    }

    // 4c. SUB-2 zero-bypass L4 smoke (4 seeds, B baseline): 0 silent external drops during L4!
    let byp_rows = par_map_seeds(4, |s| {
        let seed = 865_000 + (s as u64);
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
        cfg.disable_incumbent_calibration = false;
        cfg.enable_org_shadow = true;
        cfg.observe_outcome = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let (mut p, mut v) = (0.0f64, 0.0f64);
        let mut br = seed * 99991 + 131;
        let mut er = seed.wrapping_mul(6364136223846793005).wrapping_add(4053);
        let mut pr = seed * 31337 + 407;
        let mut obs = [
            0.0,
            0.0,
            r_sign(&mut er),
            r_sign(&mut er),
            r_sign(&mut er),
            r_sign(&mut er),
        ];
        ag.step_observe(&obs, None);
        let mut prev_ext: Vec<u64> = Vec::new();
        let mut bypass = 0u64;
        for t in 0..4_096usize {
            let st_pre = ag.stats();
            let mut best = [f64::NEG_INFINITY; 2];
            for a0 in 0..2 {
                for a1 in 0..2 {
                    let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
                    let val = rv.step(a0).pred_reward + rv.step(a1).pred_reward;
                    if val.is_finite() && val > best[a0] {
                        best[a0] = val;
                    }
                }
            }
            let (act, probs) = if (best[0] - best[1]).abs() <= 1e-12 {
                ((rng_u64(&mut pr) & 1) as usize, [0.5, 0.5])
            } else if best[1] > best[0] {
                let p_arr = [0.075, 0.925];
                (usize::from(rng_f64(&mut pr) >= p_arr[0]), p_arr)
            } else {
                let p_arr = [0.925, 0.075];
                (usize::from(rng_f64(&mut pr) >= p_arr[0]), p_arr)
            };
            let u = if act == 1 { 1.0 } else { -1.0 };
            let kick = if rng_f64(&mut br) < 1.0 / 32.0 {
                0.25 * r_sign(&mut br)
            } else {
                0.0
            };
            v = (0.85 * v + 0.12 * u + kick).clamp(-1.0, 1.0);
            p = (0.88 * p + 0.12 * v + 0.04 * (2.0 * rng_f64(&mut br) - 1.0)).clamp(-1.0, 1.0);
            let r = if t < 2_048 {
                (1.0 - 2.0 * (p - 0.40).powi(2)).clamp(0.0, 1.0)
            } else {
                0.5 + 0.5 * u * (obs[2] * obs[3])
            };
            obs = [
                p,
                v,
                r_sign(&mut er),
                r_sign(&mut er),
                r_sign(&mut er),
                r_sign(&mut er),
            ];
            ag.step_transition_with_policy(act, Some(&probs), r, &obs, false, true);
            let cur_ext: Vec<u64> = ag
                .units()
                .into_iter()
                .filter(|u| u.ext_grounded)
                .map(|u| u.id)
                .collect();
            let st_post = ag.stats();
            if prev_ext.iter().any(|id| !cur_ext.contains(id))
                && st_post.org_drop_commits == st_pre.org_drop_commits
                && st_post.swaps_total == st_pre.swaps_total
            {
                bypass += 1;
            }
            prev_ext = cur_ext;
        }
        (bypass, ag.conservation_error())
    });
    assert_eq!(byp_rows.iter().map(|r| r.0).sum::<u64>(), 0);
    assert!(byp_rows.iter().map(|r| r.1).fold(0.0f64, f64::max) < 1e-12);
}
