//! Hard architectural invariant verification for the unified 4-pillar dynamical core
//! (`Stage 13.0`, dev seeds `9090..=9098`):
//! 1. `check_coordinate_and_rollout` (fixed-origin cross-action invariance + read-only `RolloutView`).
//! 2. `check_equation_conservation_and_triple` (boundedness, 2-step sub, 3-cycle Kahan `< 1e-12`,
//!    active-cap consistency, zero dangling refs, read-only / frozen / checkpoint parity with `predict_obs`).
//! 3. `check_epistemic_and_wn_silence` (Harvest/Famine IPW, 60/40 swap trap, 3-act positivity,
//!    and triple discrete + sparse + continuous-obs full-trajectory white-noise silence).
//! 4. `check_plasticity_invariants` (bit-exact step-1 plasticity swaps + `1e-3..1e+3` scale invariance).

use super::next_u32;
use isla_core::{
    CompositePolicy, DormantMode, RolloutMode, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig,
    load_bytes, save_bytes,
};

#[inline]
fn u01(r: &mut u64) -> f64 {
    (next_u32(r) as f64) / ((u32::MAX as f64) + 1.0)
}

#[inline]
fn sign(r: &mut u64) -> f64 {
    if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 }
}

fn sample_p(ps: &[f64], r: &mut u64) -> usize {
    let u = u01(r);
    let mut acc = 0.0;
    for (i, &p) in ps.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    ps.len().saturating_sub(1)
}

pub(super) fn check_coordinate_and_rollout() -> bool {
    // 1. Cross-action fixed-origin coordinate invariance (seed 9090):
    //    Balanced training of actions 0 & 1 on y = 0.5 + 0.4x, then train ONLY action 1 at x = 1.0
    //    for 160 steps. Action 0's prediction at x = 0.0 MUST stay bit-exact ON EVERY SINGLE STEP
    //    (both with `DormantMode::Off` and `DormantMode::Anisotropic`)!
    for d_mode in [DormantMode::Off, DormantMode::Anisotropic] {
        let mut cfg = UnifiedDynConfig::new(1, 2, 9090);
        cfg.substeps = 1;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.dormant_mode = d_mode;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let xs = [-1.0, -0.5, 0.0, 0.5, 1.0];
        for rep in 0..40usize {
            for &x in &xs {
                for act in 0..2usize {
                    let y = 0.5 + 0.4 * x;
                    let nx = xs[(rep + act) % xs.len()];
                    ag.step_observe(&[x], None);
                    ag.step_transition(act, y, &[nx], false, true);
                }
            }
        }
        ag.step_observe(&[0.0], None);
        let q0_before = ag.query_reward(0);
        if (q0_before - 0.5).abs() > 1e-3 {
            println!("  [FAIL] Initial fixed-origin q0_before={q0_before:.6}");
            return false;
        }
        for step in 0..160usize {
            let target = if step < 80 { 0.9 } else { -0.3 };
            ag.step_observe(&[1.0], None);
            ag.step_transition(1, target, &[1.0], false, true);
            let mut probe = ag.clone();
            probe.step_observe(&[0.0], None);
            let q0_step = probe.query_reward(0);
            if q0_before.to_bits() != q0_step.to_bits() {
                println!(
                    "  [FAIL] Step-by-step coordinate drift at step={step} mode={d_mode:?}: q0_before={q0_before:.6} q0_step={q0_step:.6}"
                );
                return false;
            }
        }
    }

    // 1b. Non-zero-mean real dormant-return fixed-origin invariance (all unit states == 0):
    //     even when dormant unit has non-zero `q_proj[0]` and open gate `g_eff > 0`, updating
    //     executed action `act` must NEVER drift unexecuted action `1 - act` at `states == 0`.
    for d_mode in [DormantMode::Anisotropic, DormantMode::MetaLearned] {
        let mut cfg = UnifiedDynConfig::new(2, 2, 9095);
        cfg.substeps = 1;
        cfg.max_units = 4;
        cfg.max_active_units = 1;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.enable_directional_forgetting = true;
        cfg.dormant_mode = d_mode;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u_a = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u_b = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut er = 9095u64 * 1009 + 7;
        let mut obs = [
            f64::from(next_u32(&mut er) & 1),
            f64::from(next_u32(&mut er) & 1),
        ];
        ag.step_observe(&obs, None);
        let ps = [0.5, 0.5];
        let mut awake_checked = 0usize;
        for t in 0..3_200usize {
            let act = t & 1;
            let sgn = if act == 1 { 1.0 } else { -1.0 };
            let r = if t < 1_000 || t >= 2_400 {
                0.5 + sgn * (2.0 * obs[0] - 1.0)
            } else {
                0.5 + sgn * (2.0 * obs[1] - 1.0)
            };
            let act_before: Vec<u64> = ag
                .units()
                .into_iter()
                .filter(|u| u.c > 0.0)
                .map(|u| u.id)
                .collect();
            let mut z_before = ag.clone();
            z_before.set_unit_state(u_a, 0.0);
            z_before.set_unit_state(u_b, 0.0);
            let q_un_before = z_before.query_reward(1 - act);
            let next_obs = [
                f64::from(next_u32(&mut er) & 1),
                f64::from(next_u32(&mut er) & 1),
            ];
            ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
            obs = next_obs;
            let act_after: Vec<u64> = ag
                .units()
                .into_iter()
                .filter(|u| u.c > 0.0)
                .map(|u| u.id)
                .collect();
            if t >= 2_400 && act_before == act_after {
                if ag.dormant_meta().active_dormant_gate > 0.0 {
                    awake_checked += 1;
                }
                let mut z_after = ag.clone();
                z_after.set_unit_state(u_a, 0.0);
                z_after.set_unit_state(u_b, 0.0);
                let q_un_after = z_after.query_reward(1 - act);
                if q_un_before.to_bits() != q_un_after.to_bits() {
                    println!(
                        "  [FAIL] Dormant-return fixed-origin drift at t={t} mode={d_mode:?}: {q_un_before:.6} -> {q_un_after:.6}"
                    );
                    return false;
                }
            }
        }
        if awake_checked < 20 {
            println!(
                "  [FAIL] Dormant-return verify check vacuous for mode={d_mode:?} (awake_checked={awake_checked})"
            );
            return false;
        }
    }

    // 1c. Stage 13.6 P0 read-boundary & directional-credit invariants:
    //     (i) `Latent` rollout at `k >= 1` must never read un-advanced dormant pool states;
    //     (ii) pure `state_promo` latent units must NEVER enter `ext_active_ids` (`G_0`).
    {
        let mut cfg = UnifiedDynConfig::new(3, 2, 9097);
        cfg.predict_obs = true;
        cfg.substeps = 2;
        cfg.max_units = 8;
        cfg.max_active_units = 4;
        cfg.mutate_interval = 1_000_000;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            0.5,
            false,
        );
        let u1 = ag.add_unit(
            SignedSrc::new(Src::Obs(2), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut er = 9097u64 * 1009 + 3;
        let mut o0 = sign(&mut er);
        let mut o1 = sign(&mut er);
        let mut o2 = sign(&mut er);
        ag.step_observe(&[o0, o1, o2], None);
        let mut u1_promoted_latent = false;
        for _ in 0..6_000 {
            let a = (next_u32(&mut er) & 1) as usize;
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.4 * a_sign * ag.unit_state(u0).unwrap_or(0.0);
            let xi = sign(&mut er);
            o0 = xi;
            o1 = xi * o2;
            o2 = sign(&mut er);
            ag.step_transition_with_prob(a, Some(0.5), r, &[o0, o1, o2], false, true);
            if let Some(u1_info) = ag.units().into_iter().find(|u| u.id == u1) {
                if u1_info.ext_grounded {
                    println!(
                        "  [FAIL] Stage 13.6 G_0/L boundary violated: state-only unit entered ext_active_ids"
                    );
                    return false;
                }
                if u1_info.c > 0.0 {
                    u1_promoted_latent = true;
                }
            }
        }
        if !u1_promoted_latent {
            println!("  [FAIL] Stage 13.6 G_0/L check vacuous: latent unit never promoted");
            return false;
        }
    }

    // 1d. Stage 13.7 whole-organization shadow (`enable_org_shadow` + `disable_incumbent_calibration`
    //     + `observe_outcome`): unexecuted-action fixed-origin isolation across `AddPair` commit,
    //     compile-time read-only RolloutView, `learn = false` byte-identity, & mid-shadow checkpoint.
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, 9098);
        cfg.substeps = 2;
        cfg.max_units = 6;
        cfg.max_active_units = 4;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.observe_outcome = true;
        cfg.disable_incumbent_calibration = true;
        cfg.enable_org_shadow = true;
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
        let mut er = 9098u64 * 1009 + 11;
        let mut reg = 1.0f64;
        let mut z_true = 0.5f64;
        let mut o = [sign(&mut er), reg];
        ag.step_observe(&o, None);
        let r0_before = ag.query_reward(0);
        let mut ckpt: Option<UnifiedDynAgent> = None;
        for t in 0..2_048usize {
            let target = if z_true >= 0.5 { o[0] } else { -o[0] };
            if t % 64 == 63 {
                reg = 1.0 - reg;
            }
            let zo = if (t % 7) == 0 { 1.0 - reg } else { reg };
            z_true = 0.875 * z_true + 0.125 * zo;
            o = [sign(&mut er), zo];
            ag.step_transition_with_policy(1, None, target, &o, false, true);
            if let Some(c) = ckpt.as_mut() {
                c.step_transition_with_policy(1, None, target, &o, false, true);
            }
            if t == 256 {
                let b_pre = save_bytes(&ag).expect("save s137");
                let mb_pre = ag.model_bytes().expect("mb s137");
                let mut rv = ag.start_rollout();
                let _ = rv.step(0);
                let _ = rv.step(1);
                if save_bytes(&ag).expect("save post-rv") != b_pre {
                    println!("  [FAIL] Stage 13.7 RolloutView mutated mid-shadow state");
                    return false;
                }
                let mut fz = ag.clone();
                fz.step_transition_with_policy(1, None, target, &o, false, false);
                if fz.model_bytes().expect("mb fz") != mb_pre {
                    println!("  [FAIL] Stage 13.7 learn=false mutated model_bytes");
                    return false;
                }
                ckpt = Some(load_bytes(&b_pre).expect("load s137"));
            }
        }
        if ag.stats().org_add_commits == 0 {
            println!("  [FAIL] Stage 13.7 OrgShadow check vacuous: AddPair never committed");
            return false;
        }
        if ag.query_reward(0).to_bits() != r0_before.to_bits() {
            println!("  [FAIL] Stage 13.7 OrgShadow drifted unexecuted action 0 origin");
            return false;
        }
        if save_bytes(&ag).expect("save end")
            != save_bytes(ckpt.as_ref().unwrap()).expect("save ck")
        {
            println!("  [FAIL] Stage 13.7 OrgShadow mid-shadow checkpoint continuation drifted");
            return false;
        }
    }

    // 1e. Stage 13.7 P0 regression guards (16 seeds each):
    //     (i) `next_obs` scale expansion (`0.25 -> 8.0`) must NEVER leak backward into current-step
    //         shadow reward credit (`AddPairShadow` & `DropShadow`) and must covariantly rescale;
    //     (ii) `terminal = true` on a `DropShadow` decision tick must NEVER erase accumulated
    //         historical `keep_obs_stats` or drop a valid obs predictor.
    {
        for seed in 9100u64..9116 {
            // (i-a) AddPairShadow next_obs scale expansion isolation
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 6;
            cfg.max_active_units = 4;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.disable_incumbent_calibration = true;
            cfg.enable_org_shadow = true;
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
            let mut er = seed * 1009 + 17;
            let mut reg = 1.0f64;
            let mut z_true = 0.5f64;
            let mut o = [sign(&mut er), reg];
            ag.step_observe(&o, None);
            let mut checked_add = false;
            for t in 0..800usize {
                let target = if z_true >= 0.5 { o[0] } else { -o[0] };
                if t % 64 == 63 {
                    reg = 1.0 - reg;
                }
                let zo = if (t % 7) == 0 { 1.0 - reg } else { reg };
                z_true = 0.875 * z_true + 0.125 * zo;
                if t >= 80 && t % 8 == 0 {
                    let v: serde_json::Value =
                        serde_json::from_slice(&save_bytes(&ag).expect("save")).expect("json");
                    let ready = v["model"]["org_shadow"]["expand"]["n_act"][1]
                        .as_u64()
                        .is_some_and(|n| n >= 16);
                    if ready {
                        let mut b_s = ag.clone();
                        let mut b_b = ag.clone();
                        b_s.step_transition_with_policy(1, None, target, &[0.25, zo], false, true);
                        b_b.step_transition_with_policy(1, None, target, &[8.0, zo], false, true);
                        let vs: serde_json::Value =
                            serde_json::from_slice(&save_bytes(&b_s).expect("save")).expect("json");
                        let vb: serde_json::Value =
                            serde_json::from_slice(&save_bytes(&b_b).expect("save")).expect("json");
                        if vs["model"]["obs_scale"][0].as_f64() != Some(1.0)
                            || vb["model"]["obs_scale"][0].as_f64() != Some(8.0)
                        {
                            println!(
                                "  [FAIL] OrgShadow AddPair obs_scale check vacuous seed={seed}"
                            );
                            return false;
                        }
                        if vs["model"]["org_shadow"]["expand"]["util_r_stat"]
                            != vb["model"]["org_shadow"]["expand"]["util_r_stat"]
                            || vs["model"]["org_shadow"]["expand"]["loo_r_stats"]
                                != vb["model"]["org_shadow"]["expand"]["loo_r_stats"]
                        {
                            println!(
                                "  [FAIL] next_obs scale expand leaked into AddPair reward credit (seed={seed})"
                            );
                            return false;
                        }
                        checked_add = true;
                        break;
                    }
                }
                o = [sign(&mut er), zo];
                ag.step_transition_with_policy(1, None, target, &o, false, true);
            }
            if !checked_add {
                println!(
                    "  [FAIL] OrgShadow AddPair obs_scale check never triggered (seed={seed})"
                );
                return false;
            }

            // (i-b) DropShadow next_obs scale expansion (`0.25 -> 32.0`) isolation
            let mut dcfg = UnifiedDynConfig::new(2, 2, seed + 100);
            dcfg.substeps = 1;
            dcfg.max_units = 4;
            dcfg.max_active_units = 2;
            dcfg.enable_evolution = false;
            dcfg.enable_gating = false;
            dcfg.disable_incumbent_calibration = true;
            dcfg.enable_org_shadow = true;
            let mut dag = UnifiedDynAgent::new(dcfg);
            let _du0 = dag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut dr = seed * 2029 + 3;
            let mut dobs = [0.25 * sign(&mut dr), sign(&mut dr)];
            dag.step_observe(&dobs, None);
            let mut checked_drop = false;
            for t in 0..1_200usize {
                let a = t & 1;
                let u = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.5 * u * dobs[0].signum();
                if t >= 300 && t % 8 == 0 {
                    let v: serde_json::Value =
                        serde_json::from_slice(&save_bytes(&dag).expect("save")).expect("json");
                    let ready = v["model"]["org_shadow"]["contract"]["n_act"][a]
                        .as_u64()
                        .is_some_and(|n| n >= 16);
                    if ready {
                        let mut ds = dag.clone();
                        let mut db = dag.clone();
                        ds.step_transition_with_policy(
                            a,
                            Some(&[0.5, 0.5]),
                            r,
                            &[0.25, 0.0],
                            false,
                            true,
                        );
                        db.step_transition_with_policy(
                            a,
                            Some(&[0.5, 0.5]),
                            r,
                            &[32.0, 0.0],
                            false,
                            true,
                        );
                        let vs: serde_json::Value =
                            serde_json::from_slice(&save_bytes(&ds).expect("save")).expect("json");
                        let vb: serde_json::Value =
                            serde_json::from_slice(&save_bytes(&db).expect("save")).expect("json");
                        if vs["model"]["obs_scale"][0].as_f64() != Some(1.0)
                            || vb["model"]["obs_scale"][0].as_f64() != Some(32.0)
                            || vs["model"]["org_shadow"]["contract"]["exc_steps"]
                                != vb["model"]["org_shadow"]["contract"]["exc_steps"]
                            || vs["model"]["org_shadow"]["contract"]["util_r_stat"]
                                != vb["model"]["org_shadow"]["contract"]["util_r_stat"]
                        {
                            println!(
                                "  [FAIL] next_obs scale expand leaked into DropShadow reward credit (seed={seed})"
                            );
                            return false;
                        }
                        checked_drop = true;
                        break;
                    }
                }
                dobs = [0.25 * sign(&mut dr), sign(&mut dr)];
                dag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &dobs, false, true);
            }
            if !checked_drop {
                println!(
                    "  [FAIL] OrgShadow DropShadow obs_scale check never triggered (seed={seed})"
                );
                return false;
            }

            // (ii) DropShadow terminal=true preserves historical keep_obs_stats
            let mut tcfg = UnifiedDynConfig::new(2, 2, seed + 50);
            tcfg.substeps = 1;
            tcfg.predict_obs = true;
            tcfg.max_units = 4;
            tcfg.max_active_units = 2;
            tcfg.enable_evolution = false;
            tcfg.enable_gating = false;
            tcfg.disable_incumbent_calibration = true;
            tcfg.enable_org_shadow = true;
            let mut tag = UnifiedDynAgent::new(tcfg);
            let tu0 = tag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut tr = seed * 3037 + 19;
            let mut x = 0.0f64;
            tag.step_observe(&[x, sign(&mut tr)], None);
            let mut checked_term = false;
            for t in 0..2_500usize {
                let a = (next_u32(&mut tr) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                let nx = (0.75 * x + 0.25 * u).clamp(-1.0, 1.0);
                let r = 0.5 * sign(&mut tr);
                let next_o = [nx, sign(&mut tr)];
                if t >= 300 {
                    let v: serde_json::Value =
                        serde_json::from_slice(&save_bytes(&tag).expect("save")).expect("json");
                    let dp = &v["model"]["org_shadow"]["contract"];
                    let near_dec = !dp.is_null()
                        && (dp["util_r_stat"]["eval_n"].as_u64().is_some_and(|b| b >= 3)
                            || dp["util_obs_stats"].as_array().is_some_and(|arr| {
                                arr.iter()
                                    .any(|s| s["eval_n"].as_u64().is_some_and(|b| b >= 3))
                            }));
                    if near_dec {
                        let mut b_cont = tag.clone();
                        b_cont.step_transition_with_policy(a, None, r, &next_o, false, true);
                        let vc: serde_json::Value =
                            serde_json::from_slice(&save_bytes(&b_cont).expect("save"))
                                .expect("json");
                        if vc["model"]["org_shadow"]["contract"].is_null() {
                            let mut b_term = tag.clone();
                            b_term.step_transition_with_policy(a, None, r, &next_o, true, true);
                            if b_cont.stats().org_drop_commits != 0
                                || b_term.stats().org_drop_commits != 0
                                || !b_term.units().iter().any(|u| u.id == tu0 && u.ext_grounded)
                            {
                                println!(
                                    "  [FAIL] DropShadow terminal=true erased keep_obs_stats (seed={seed})"
                                );
                                return false;
                            }
                            checked_term = true;
                            break;
                        }
                    }
                }
                x = nx;
                tag.step_transition_with_policy(a, None, r, &next_o, false, true);
            }
            if !checked_term {
                println!(
                    "  [FAIL] OrgShadow DropShadow terminal check never triggered (seed={seed})"
                );
                return false;
            }
        }
    }

    // 1f. Stage 13.8 Convergence Invariants:
    //     (i) Whole-organization scalar `inc_gamma` (`disable_incumbent_calibration = false`) is
    //         strictly `GL(2)`-equivariant (`Rot45` & `Shear`, `<= 1e-12`, `0` greedy flips) across
    //         live reversal training while genuinely engaging (`min_gamma < 0.75`);
    //     (ii) Unified `OrgProposal(Swap)` preserves bit-exact unexecuted-action fixed-origin
    //         invariance on real upgrades and never swaps collinear clones.
    {
        // (i) Dynamic Rot45 + Shear reversal equivariance WITH calibration ON
        let mk_gl = |seed: u64| {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.dormant_mode = DormantMode::MetaLearned;
            cfg.disable_incumbent_calibration = false;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            ag
        };
        let mut ag_a = mk_gl(9120);
        let mut ag_b = mk_gl(9120);
        let c = std::f64::consts::FRAC_1_SQRT_2;
        let rot = |o: [f64; 2]| [c * (o[0] + o[1]), c * (-o[0] + o[1])];
        let mut gr = 9120u64 * 4001 + 13;
        let mut o = [0.5 * sign(&mut gr), 0.5 * sign(&mut gr)];
        ag_a.step_observe(&o, None);
        ag_b.step_observe(&rot(o), None);
        let mut min_g = 1.0f64;
        for t in 0..320usize {
            let qa = ag_a.query_q_values();
            let qb = ag_b.query_q_values();
            if (qa[0] - qb[0]).abs().max((qa[1] - qb[1]).abs()) > 1e-12
                || ((qa[1] > qa[0]) != (qb[1] > qb[0]) && (qa[1] - qa[0]).abs() > 1e-12)
            {
                println!("  [FAIL] Stage 13.8 whole-org inc_gamma Rot45 diverged at t={t}");
                return false;
            }
            let a = t & 1;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let sgn = if t < 200 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.8 * sgn * u * (0.7 * o[0] - 0.5 * o[1]);
            o = [0.5 * sign(&mut gr), 0.5 * sign(&mut gr)];
            ag_a.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            ag_b.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &rot(o), false, true);
            if t >= 200 {
                let va: serde_json::Value =
                    serde_json::from_slice(&save_bytes(&ag_a).expect("sa")).expect("ja");
                let vb: serde_json::Value =
                    serde_json::from_slice(&save_bytes(&ag_b).expect("sb")).expect("jb");
                for act_i in 0..2 {
                    let ga = va["model"]["dormant"]["inc_gamma"][act_i]
                        .as_f64()
                        .unwrap_or(1.0);
                    let gb = vb["model"]["dormant"]["inc_gamma"][act_i]
                        .as_f64()
                        .unwrap_or(1.0);
                    min_g = min_g.min(ga);
                    if (ga - gb).abs() > 1e-12 {
                        println!("  [FAIL] Stage 13.8 inc_gamma Rot45 mismatch at t={t}");
                        return false;
                    }
                }
            }
        }
        // Shear GL(2) static + dynamic transform check right at reversal checkpoint
        let shear = [[1.0, 0.5], [0.0, 1.0]];
        let det = shear[0][0] * shear[1][1] - shear[0][1] * shear[1][0];
        let tinv = [
            [shear[1][1] / det, -shear[0][1] / det],
            [-shear[1][0] / det, shear[0][0] / det],
        ];
        let mut vs: serde_json::Value =
            serde_json::from_slice(&save_bytes(&ag_a).expect("sa2")).expect("ja2");
        let ext: Vec<u64> = vs["model"]["ext_active_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        for h in vs["model"]["r_core"].as_array_mut().unwrap() {
            let mut w: Vec<f64> = h["w"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect();
            let w1 = tinv[0][0] * w[1] + tinv[1][0] * w[2];
            let w2 = tinv[0][1] * w[1] + tinv[1][1] * w[2];
            w[1] = w1;
            w[2] = w2;
            h["w"] = serde_json::json!(w);
        }
        let st = vs["rt"]["states"].as_array_mut().unwrap();
        let p0 = st
            .iter()
            .position(|e| e[0].as_u64() == Some(ext[0]))
            .unwrap();
        let p1 = st
            .iter()
            .position(|e| e[0].as_u64() == Some(ext[1]))
            .unwrap();
        let x0 = st[p0][1].as_f64().unwrap();
        let x1 = st[p1][1].as_f64().unwrap();
        st[p0][1] = serde_json::json!(shear[0][0] * x0 + shear[0][1] * x1);
        st[p1][1] = serde_json::json!(shear[1][0] * x0 + shear[1][1] * x1);
        let ag_sh: UnifiedDynAgent =
            load_bytes(&serde_json::to_vec(&vs).expect("enc sh")).expect("load sh");
        let qa = ag_a.query_q_values();
        let qs = ag_sh.query_q_values();
        if min_g >= 0.75 || (qa[0] - qs[0]).abs().max((qa[1] - qs[1]).abs()) > 1e-12 {
            println!(
                "  [FAIL] Stage 13.8 whole-org inc_gamma Shear failed min_g={min_g:.3} diff={:.3e}",
                (qa[0] - qs[0]).abs().max((qa[1] - qs[1]).abs())
            );
            return false;
        }

        // (ii) Unified OrgProposal(Swap) fixed-origin unexecuted action & clone immunity
        let mut scfg = UnifiedDynConfig::new(2, 2, 9121);
        scfg.substeps = 1;
        scfg.max_units = 4;
        scfg.max_active_units = 1;
        scfg.enable_evolution = false;
        scfg.enable_gating = false;
        scfg.enable_org_shadow = false;
        let mut sag = UnifiedDynAgent::new(scfg);
        let sw0 = sag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut sr = 9121u64 * 1009 + 7;
        let mut so = [sign(&mut sr), sign(&mut sr)];
        sag.step_observe(&so, None);
        for _ in 0..600 {
            let r = 0.5 + 0.5 * so[0];
            so = [sign(&mut sr), sign(&mut sr)];
            sag.step_transition_with_policy(1, None, r, &so, false, true);
        }
        let sw1 = sag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let r0_pre = sag.query_reward(0);
        for _ in 0..1_200 {
            let r = 0.5 + 0.15 * so[0] + 0.35 * so[1];
            so = [sign(&mut sr), sign(&mut sr)];
            sag.step_transition_with_policy(1, None, r, &so, false, true);
        }
        if sag.stats().swaps_total == 0
            || !sag.units().iter().any(|u| u.id == sw1 && u.ext_grounded)
            || sag.units().iter().any(|u| u.id == sw0 && u.ext_grounded)
            || sag.query_reward(0).to_bits() != r0_pre.to_bits()
        {
            println!("  [FAIL] Stage 13.8 unified OrgProposal(Swap) fixed-origin invariant failed");
            return false;
        }
    }

    // 1g. Stage 13.9 full-lifecycle pinned-origin deployment consistency (`gamma=0.8` TD head +
    //     partial coverage `k_a0=16` inside active proposal + `D_deploy_old` vs `D_deploy_full`, seed 9122).
    {
        let mut pcfg = UnifiedDynConfig::new(2, 2, 9122);
        pcfg.substeps = 1;
        pcfg.max_units = 2;
        pcfg.max_active_units = 1;
        pcfg.gamma = 0.8;
        pcfg.predict_obs = true;
        pcfg.enable_adaptive_rls = true;
        pcfg.enable_directional_forgetting = true;
        pcfg.enable_evolution = false;
        pcfg.enable_gating = false;
        pcfg.enable_action_value = false;
        pcfg.enable_org_shadow = true;
        let mut pag = UnifiedDynAgent::new(pcfg);
        let _u0 = pag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut pr = 9122u64 * 9209 + 31;
        let mut x0 = sign(&mut pr);
        let mut x1 = sign(&mut pr);
        pag.step_observe(&[x0, x1], None);
        for t in 0..1_024usize {
            let a = t & 1;
            let r = 0.5 + 0.45 * x0;
            let nx0 = sign(&mut pr);
            let nx1 = sign(&mut pr);
            pag.step_transition_with_policy(a, None, r, &[nx0, nx1], false, true);
            x0 = nx0;
            x1 = nx1;
        }
        let sw_pre = pag.stats().swaps_total;
        let _u1 = pag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        for _ in 0..64usize {
            let r = 0.5 + 0.95 * x1;
            let nx0 = sign(&mut pr);
            let nx1 = sign(&mut pr);
            pag.step_transition_with_policy(1, None, r, &[nx0, nx1], false, true);
            x0 = nx0;
            x1 = nx1;
            let v: serde_json::Value =
                serde_json::from_slice(&save_bytes(&pag).expect("s139")).expect("j139");
            if !v["model"]["org_shadow"]["expand"].is_null() {
                break;
            }
        }
        for _ in 0..16usize {
            let r = -0.4 + 0.2 * x0;
            let nx0 = (0.75 + 0.25 * sign(&mut pr)).clamp(-1.0, 1.0);
            let nx1 = sign(&mut pr);
            pag.step_transition_with_policy(0, None, r, &[nx0, nx1], false, true);
            x0 = nx0;
            x1 = nx1;
        }
        let probe_origin = |a_ref: &UnifiedDynAgent| -> (f64, f64, [f64; 2]) {
            let mut z = a_ref.clone();
            z.step_observe(&[0.0, 0.0], None);
            let o0 = z.query_next_obs(0).unwrap();
            (z.query_reward(0), z.query_q_values()[0], [o0[0], o0[1]])
        };
        let (r_ref, q_ref, o_ref) = probe_origin(&pag);
        for _ in 0..2_048usize {
            let r = 0.5 + 0.95 * x1;
            let nx0 = (0.8 + 0.2 * sign(&mut pr)).clamp(-1.0, 1.0);
            let nx1 = sign(&mut pr);
            pag.step_transition_with_policy(1, None, r, &[nx0, nx1], false, true);
            x1 = nx1;
            let (rn, qn, on) = probe_origin(&pag);
            if rn.to_bits() != r_ref.to_bits()
                || qn.to_bits() != q_ref.to_bits()
                || on[0].to_bits() != o_ref[0].to_bits()
                || on[1].to_bits() != o_ref[1].to_bits()
            {
                println!(
                    "  [FAIL] Stage 13.9 gamma=0.8 partial-coverage (k=16) fixed-origin drifted!"
                );
                return false;
            }
            if pag.stats().swaps_total > sw_pre {
                break;
            }
        }
        let audit_ok = pag.stats().last_org_commit.is_some_and(|c| {
            c.action_pert_r.len() == 2 && c.action_pert_r[1].2 > c.action_pert_r[1].1 + 0.4
        });
        let ext_ledger_ok = pag.stats().step_ext_transitions.len() == 1
            && pag.stats().step_ext_transitions[0].source
                == isla_core::ExtTransitionSource::OrgShadow(
                    isla_core::OrgCommitKind::CapacityDisplacement,
                )
            && pag.stats().step_ext_transitions[0].added.len() == 1
            && pag.stats().step_ext_transitions[0].dropped.len() == 1;
        if pag.stats().swaps_total == sw_pre || !audit_ok || !ext_ledger_ok {
            println!(
                "  [FAIL] Stage 13.9 pinned-origin swap, D_old/D_full, or unified ext ledger audit failed!"
            );
            return false;
        }
    }

    // 1h. Stage 13.10 unified `OrgShadow` admission, orthogonal carryover, & single-owner
    //     `ActionEffectMode::BdK2OverlapOrigin` invariants (seed 9123):
    //     (i) `ext_free_joins_total == 0` (all external G_0 joins go through `OrgShadow`);
    //     (ii) bit-exact action-relabeling symmetry (`0 <-> 1` under 7.5%/92.5% asymmetric policy)
    //          across free-slot admission + carryover (`max|dQ| == 0.0`, identical membership);
    //     (iii) zero unexecuted-action origin drift across `BdK2` partial-cov swap, read-only
    //          RolloutView, `learn = false` invariance, & mid-carryover checkpoint exactness.
    {
        let run_relabel = |swap_act: bool| -> Option<(UnifiedDynAgent, Vec<u64>, [f64; 2])> {
            let mut cfg = UnifiedDynConfig::new(2, 2, 9123);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 3;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_org_shadow = true;
            cfg.action_effect_mode = isla_core::ActionEffectMode::BdK2OverlapOrigin;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let _u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut er = 9123u64 * 9311 + 19;
            let mut o0 = sign(&mut er);
            let mut o1 = 0.5 + 0.4 * sign(&mut er);
            ag.step_observe(&[o0, o1], None);
            let mut ckpt_ok = true;
            for t in 0..2_048usize {
                let u_draw = f64::from(next_u32(&mut er) & 0xffff) / 65536.0;
                let phys_a = usize::from(u_draw >= 0.075);
                let act = if swap_act { 1 - phys_a } else { phys_a };
                let probs = if swap_act {
                    [0.925, 0.075]
                } else {
                    [0.075, 0.925]
                };
                let eff = if phys_a == 1 { 0.45 } else { -0.45 };
                let r = 0.25 + 0.65 * o0 + 0.50 * (o1 * o1) + eff * o0;
                let no0 = sign(&mut er);
                let no1 = 0.5 + 0.4 * sign(&mut er);
                ag.step_transition_with_policy(act, Some(&probs), r, &[no0, no1], false, true);
                o0 = no0;
                o1 = no1;
                if !swap_act && t == 320 {
                    let snap = save_bytes(&ag).expect("s1310 snap");
                    let mb = ag.model_bytes().expect("s1310 mb");
                    let _ = ag.rollout_plan(&[0, 1, 0]);
                    if save_bytes(&ag).expect("s1310 post ro") != snap {
                        ckpt_ok = false;
                    }
                    let mut fz = ag.clone();
                    fz.step_transition_with_policy(act, Some(&probs), r, &[no0, no1], false, false);
                    if fz.model_bytes().expect("s1310 fz") != mb {
                        ckpt_ok = false;
                    }
                    let mut rel: UnifiedDynAgent = load_bytes(&snap).expect("s1310 rel");
                    let mut c1 = ag.clone();
                    let mut er_c = er;
                    for _ in 0..16usize {
                        let a_c = (next_u32(&mut er_c) & 1) as usize;
                        let n0 = sign(&mut er_c);
                        let n1 = 0.5 + 0.4 * sign(&mut er_c);
                        c1.step_transition_with_policy(
                            a_c,
                            Some(&[0.5, 0.5]),
                            0.3,
                            &[n0, n1],
                            false,
                            true,
                        );
                        rel.step_transition_with_policy(
                            a_c,
                            Some(&[0.5, 0.5]),
                            0.3,
                            &[n0, n1],
                            false,
                            true,
                        );
                    }
                    if save_bytes(&c1).expect("c1") != save_bytes(&rel).expect("rel") {
                        ckpt_ok = false;
                    }
                }
            }
            if !ckpt_ok
                || ag.stats().ext_free_joins_total != 0
                || ag.conservation_error() >= 1e-12
                || !ag.active_set_consistent()
            {
                return None;
            }
            let g0: Vec<u64> = ag
                .units()
                .into_iter()
                .filter(|u| u.ext_grounded)
                .map(|u| u.id)
                .collect();
            let mut probe = ag.clone();
            probe.step_observe(&[0.7, 0.9], None);
            let q = [
                probe.query_reward(usize::from(swap_act)),
                probe.query_reward(usize::from(!swap_act)),
            ];
            Some((ag, g0, q))
        };
        let Some((ag_a, g0_a, q_a)) = run_relabel(false) else {
            println!(
                "  [FAIL] Stage 13.10 BdK2 unified-admission / checkpoint / zero-FreeSlotJoin failed!"
            );
            return false;
        };
        let Some((_, g0_b, q_b)) = run_relabel(true) else {
            println!("  [FAIL] Stage 13.10 BdK2 relabeled run failed!");
            return false;
        };
        let dq = (q_a[0] - q_b[0]).abs().max((q_a[1] - q_b[1]).abs());
        if g0_a.len() != 2 || g0_a != g0_b || dq > 0.0 || ag_a.stats().org_add_commits < 2 {
            println!(
                "  [FAIL] Stage 13.10 BdK2 relabeling symmetry or unified OrgShadow admission failed: g0={g0_a:?} vs {g0_b:?} dq={dq:.3e} expands={}",
                ag_a.stats().org_add_commits
            );
            return false;
        }
    }

    // 2. Compile-time read-only RolloutView isolation & 16-step inertial rollout accuracy (seed 9091).
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, 9091);
        cfg.substeps = 1;
        cfg.predict_obs = true;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut er = 9091u64 * 1009 + 1;
        let mut p = 0.0f64;
        let mut v = 0.0f64;
        ag.step_observe(&[p, v], None);
        for _ in 0..4_000 {
            let act = (next_u32(&mut er) & 1) as usize;
            let u = if act == 1 { 1.0 } else { -1.0 };
            v = 0.8 * v + 0.2 * u;
            p = 0.7 * p + 0.3 * v;
            ag.step_transition(act, 0.0, &[p, v], false, true);
        }
        let snap_full = save_bytes(&ag).unwrap();
        let snap_model = ag.model_bytes().unwrap();
        let plan = [1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1];
        let roll = ag.rollout_plan(&plan);
        let _roll_lat = ag.rollout_plan_mode(&plan, RolloutMode::Latent);
        let _roll_auto = ag.rollout_plan_mode(&plan, RolloutMode::Auto);
        let _roll_cal = ag.rollout_plan_calibrated(&[0, 1], CompositePolicy::Compete);
        let _roll_dec = ag.rollout_plan_calibrated(&[0, 1], CompositePolicy::Decision);
        if snap_full != save_bytes(&ag).unwrap()
            || snap_model != ag.model_bytes().unwrap()
            || ag.conservation_error() >= 1e-12
        {
            println!("  [FAIL] RolloutView mutated live state or model_bytes");
            return false;
        }
        let mut tp = p;
        let mut tv = v;
        let mut sq = 0.0;
        for (&a, st) in plan.iter().zip(roll.iter()) {
            let Some(po) = st.pred_obs.as_ref() else {
                println!("  [FAIL] RolloutStep::pred_obs unexpectedly None when predict_obs=true");
                return false;
            };
            let u = if a == 1 { 1.0 } else { -1.0 };
            tv = 0.8 * tv + 0.2 * u;
            tp = 0.7 * tp + 0.3 * tv;
            sq += (po[0] - tp).powi(2) + (po[1] - tv).powi(2);
        }
        // Verify P1 explicit `None` when predict_obs=false or act >= act_dim
        let mut rv_oob = ag.start_rollout();
        if rv_oob.step(99).pred_obs.is_some() {
            println!("  [FAIL] Out-of-bounds rollout action returned Some(pred_obs)");
            return false;
        }
        let mut cfg_off = UnifiedDynConfig::new(2, 2, 9091);
        cfg_off.predict_obs = false;
        let mut ag_off = UnifiedDynAgent::new(cfg_off);
        ag_off.step_observe(&[0.2, -0.3], None);
        let mut rv_off = ag_off.start_rollout();
        if rv_off.step_with_obs(0, &[0.9, 0.9]).pred_obs.is_some()
            || rv_off.step(0).pred_obs.is_some()
        {
            println!("  [FAIL] predict_obs=false returned Some(pred_obs)");
            return false;
        }
        let rmse = (sq / (2.0 * plan.len() as f64)).sqrt();
        if rmse >= 1e-3 {
            println!("  [FAIL] 16-step continuous inertial rollout rmse={rmse:.6}");
            return false;
        }
    }

    println!(
        "  [PASS] Coordinate invariance & rollout isolation (bit-exact cross-action origin / 16-step read-only RolloutView)"
    );
    true
}

pub(super) fn check_equation_conservation_and_triple() -> bool {
    // 1. Exact 2-step continuous subtraction `(a - b) / 2` from the single unit equation (< 1e-14).
    {
        let mut cfg = UnifiedDynConfig::new(2, 1, 9092);
        cfg.substeps = 1;
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let ux = ag.add_unit(
            SignedSrc::ONE,
            SignedSrc::ONE,
            SignedSrc::new(Src::Obs(0), false),
            1.0,
            true,
        );
        let uz = ag.add_unit(
            SignedSrc::new(Src::ConstOne, true),
            SignedSrc::ONE,
            SignedSrc::new(Src::Obs(1), false),
            1.0,
            true,
        );
        // Re-wire ux so j = Unit(uz), k = 1, l = Obs(0)
        let mut cfg2 = UnifiedDynConfig::new(2, 1, 9092);
        cfg2.substeps = 1;
        cfg2.enable_evolution = false;
        let mut ag2 = UnifiedDynAgent::new(cfg2);
        let _ = (ux, uz);
        let z_id = ag2.add_unit(
            SignedSrc::new(Src::ConstOne, true),
            SignedSrc::ONE,
            SignedSrc::new(Src::Obs(1), false),
            1.0,
            true,
        );
        let x_id = ag2.add_unit(
            SignedSrc::new(Src::Unit(z_id), false),
            SignedSrc::ONE,
            SignedSrc::new(Src::Obs(0), false),
            1.0,
            true,
        );
        let mut max_err = 0.0f64;
        for ai in -10..=10 {
            for bi in -10..=10 {
                let a = (ai as f64) * 0.1;
                let b = (bi as f64) * 0.1;
                ag2.set_unit_state(x_id, -1.0);
                ag2.set_unit_state(z_id, 1.0);
                ag2.step_observe(&[a, b], None);
                ag2.step_observe(&[0.0, 0.0], None);
                let got = ag2.unit_state(x_id).unwrap();
                max_err = max_err.max((got - 0.5 * (a - b)).abs());
            }
        }
        if max_err >= 1e-14 {
            println!("  [FAIL] 2-step continuous subtraction max_err={max_err:.3e}");
            return false;
        }
    }

    // 2. Active-cap stress, directed 3-cycle Kahan conservation (< 1e-12), zero dangling refs,
    //    and triple contract (read-only / frozen model_bytes / 64-step ckpt) with `predict_obs + adaptive` (seed 9093).
    {
        let mut cfg = UnifiedDynConfig::new(4, 2, 9093);
        cfg.substeps = 2;
        cfg.max_units = 18;
        cfg.max_active_units = 2;
        cfg.predict_obs = true;
        cfg.enable_adaptive_rls = true;
        cfg.enable_adaptive_alpha = true;
        cfg.grace_steps = 48;
        cfg.mutate_interval = 4;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = 9093u64 * 2017 + 1;
        let mut pr = 9093u64 * 2017 + 2;
        let mut obs = [sign(&mut er), sign(&mut er), sign(&mut er), sign(&mut er)];
        ag.step_observe(&obs, None);
        for t in 0..3_000usize {
            let (ps, _) = ag.query_action_policy(0.20);
            let a = sample_p(&ps, &mut pr);
            let r = if (a == 1) == (obs[0] * obs[1] > 0.0) {
                1.0
            } else {
                0.0
            };
            let next_obs = [
                0.6 * obs[0] + 0.4 * if a == 1 { 1.0 } else { -1.0 },
                0.5 * obs[1] + 0.5 * obs[0],
                sign(&mut er),
                sign(&mut er),
            ];
            ag.step_transition_with_policy(a, Some(&ps), r, &next_obs, false, true);
            obs = next_obs;
            if !ag.active_set_consistent()
                || ag.dangling_ref_count() != 0
                || ag.conservation_error() >= 1e-12
            {
                println!("  [FAIL] Core structural/conservation invariant violated at t={t}");
                return false;
            }
            if t == 1_500 {
                let snap = save_bytes(&ag).unwrap();
                let _ = ag.query_q_values();
                let _ = ag.query_next_obs(0);
                let _ = ag.query_action_policy(0.20);
                let _ = ag.stats();
                let _ = ag.rollout_plan(&[0, 1, 0, 1]);
                if snap != save_bytes(&ag).unwrap() {
                    println!("  [FAIL] Read-only query or rollout mutated UnifiedDynAgent");
                    return false;
                }
                let mb = ag.model_bytes().unwrap();
                let mut fz = ag.clone();
                fz.step_transition(0, 1.0, &obs, false, false);
                if mb != fz.model_bytes().unwrap() {
                    println!("  [FAIL] Frozen step (learn=false) mutated model_bytes");
                    return false;
                }
                let mut copy: UnifiedDynAgent = load_bytes(&snap).unwrap();
                let mut er_c = er;
                let mut pr_c = pr;
                let mut obs_c = obs;
                for _ in 0..64 {
                    let (p1, _) = ag.query_action_policy(0.20);
                    let (p2, _) = copy.query_action_policy(0.20);
                    if p1 != p2 {
                        println!("  [FAIL] Mid-run checkpoint policy diverged");
                        return false;
                    }
                    let a1 = sample_p(&p1, &mut pr);
                    let a2 = sample_p(&p2, &mut pr_c);
                    let r1 = if (a1 == 1) == (obs[0] * obs[1] > 0.0) {
                        1.0
                    } else {
                        0.0
                    };
                    let r2 = if (a2 == 1) == (obs_c[0] * obs_c[1] > 0.0) {
                        1.0
                    } else {
                        0.0
                    };
                    let no1 = [
                        0.6 * obs[0] + 0.4 * if a1 == 1 { 1.0 } else { -1.0 },
                        0.5 * obs[1] + 0.5 * obs[0],
                        sign(&mut er),
                        sign(&mut er),
                    ];
                    let no2 = [
                        0.6 * obs_c[0] + 0.4 * if a2 == 1 { 1.0 } else { -1.0 },
                        0.5 * obs_c[1] + 0.5 * obs_c[0],
                        sign(&mut er_c),
                        sign(&mut er_c),
                    ];
                    ag.step_transition_with_policy(a1, Some(&p1), r1, &no1, false, true);
                    copy.step_transition_with_policy(a2, Some(&p2), r2, &no2, false, true);
                    obs = no1;
                    obs_c = no2;
                }
                if save_bytes(&ag).unwrap() != save_bytes(&copy).unwrap() {
                    println!("  [FAIL] Mid-run checkpoint 64-step continuation diverged");
                    return false;
                }
            }
        }
    }

    println!(
        "  [PASS] Equation, conservation, & triple contract (2-step sub <1e-14 / Kahan <1e-12 / zero-dangling / predict_obs+adaptive ckpt)"
    );
    true
}

pub(super) fn check_epistemic_and_wn_silence() -> bool {
    // 1. Harvest/Famine IPW zero gain + 3-action (0.97, 0.015, 0.015) positivity safety (seed 9094).
    {
        let mut cfg = UnifiedDynConfig::new(2, 3, 9094);
        cfg.substeps = 1;
        cfg.enable_evolution = false;
        cfg.max_active_units = 1;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u_bad = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut er = 9094u64 * 3001 + 1;
        let mut x = [sign(&mut er), sign(&mut er)];
        ag.step_observe(&x, None);
        for _ in 0..2_000 {
            let ps = [0.97, 0.015, 0.015];
            let a = sample_p(&ps, &mut er);
            let r = if x[0] > 0.0 { 1.0 } else { 0.0 };
            x = [sign(&mut er), sign(&mut er)];
            ag.step_transition_with_policy(a, Some(&ps), r, &x, false, true);
        }
        let u = ag.units().into_iter().find(|u| u.id == u_bad).unwrap();
        if u.act_gain_mean.abs() > 1e-12 || ag.stats().swaps_total != 0 {
            println!(
                "  [FAIL] 3-action positivity violated: act_gain={}",
                u.act_gain_mean
            );
            return false;
        }
    }

    // 2. Triple full-trajectory white-noise silence (6,000 steps):
    //    (a) 5-ch 2-act fair discrete, (b) 5-ch 3-act 5%-sparse, (c) 4-ch continuous `predict_obs = true`.
    for (mode, seed) in [(0usize, 9095u64), (1usize, 9096u64), (2usize, 9097u64)] {
        let (obs_dim, act_dim, pred_obs) = match mode {
            0 => (5, 2, false),
            1 => (5, 3, false),
            _ => (4, 2, true),
        };
        let mut cfg = UnifiedDynConfig::new(obs_dim, act_dim, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 4;
        cfg.predict_obs = pred_obs;
        cfg.enable_adaptive_rls = mode == 1;
        cfg.enable_adaptive_alpha = mode == 1;
        cfg.dormant_mode = match mode {
            0 => DormantMode::Anisotropic,
            1 => DormantMode::MetaLearned,
            _ => DormantMode::Off,
        };
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 5003 + 1;
        let mut pr = seed * 5003 + 2;
        let mk_obs = |r: &mut u64| -> Vec<f64> {
            (0..obs_dim)
                .map(|_| {
                    if pred_obs {
                        2.0 * u01(r) - 1.0
                    } else {
                        sign(r)
                    }
                })
                .collect()
        };
        let o0 = mk_obs(&mut er);
        ag.step_observe(&o0, None);
        for _ in 0..6_000 {
            let (ps, _) = ag.query_action_policy(0.20);
            let a = sample_p(&ps, &mut pr);
            let r = match mode {
                0 => f64::from(next_u32(&mut er) & 1),
                1 => {
                    if u01(&mut er) < 0.05 {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            };
            let no = mk_obs(&mut er);
            ag.step_transition_with_policy(a, Some(&ps), r, &no, false, true);
        }
        let st = ag.stats();
        if st.max_c_seen > 0.0
            || st.active_steps_total != 0
            || st.dormant_evals_total != 0
            || ag.conservation_error() >= 1e-12
            || !ag.active_set_consistent()
            || ag.dangling_ref_count() != 0
        {
            println!(
                "  [FAIL] White-noise silence violated mode={mode} max_c={} act_steps={}",
                st.max_c_seen, st.active_steps_total
            );
            return false;
        }
    }

    // Zero-evidence absent-channel non-chattering invariant (seed 9097, Scalar & DirFrg):
    // when Obs(1) is strictly 0.0 for 2,048 steps after prior training, Obs(1) units must never
    // oscillate `c: 0 -> 1` in the absence of new Obs(1) evidence.
    for dir_f in [false, true] {
        let mut cfg = UnifiedDynConfig::new(2, 2, 9097);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = false;
        cfg.enable_gating = false;
        cfg.enable_adaptive_rls = true;
        cfg.enable_directional_forgetting = dir_f;
        cfg.alpha_pool = vec![1.0, 0.5];
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = 9097u64 * 65537 + 3;
        for t in 0..4096usize {
            let sv = sign(&mut er);
            let obs = if (t & 1) == 0 { [sv, 0.0] } else { [0.0, sv] };
            ag.step_observe(&obs, None);
            let q = ag.query_q_values();
            let best = if (q[1] - q[0]).abs() <= 1e-12 {
                (next_u32(&mut er) & 1) as usize
            } else {
                usize::from(q[1] > q[0])
            };
            let act = if (next_u32(&mut er) & 3) == 0 {
                (next_u32(&mut er) & 1) as usize
            } else {
                best
            };
            let mu = if (q[1] - q[0]).abs() <= 1e-12 {
                0.5
            } else if act == best {
                0.875
            } else {
                0.125
            };
            let u = if act == 1 { 1.0 } else { -1.0 };
            ag.step_transition_with_prob(act, Some(mu), u * sv, &obs, false, true);
        }
        let us0 = ag.units();
        let mut c1_ids: Vec<u64> = us0
            .iter()
            .filter(|u| {
                [u.j.src, u.k.src, u.l.src]
                    .iter()
                    .any(|s| matches!(s, Src::Obs(1)))
            })
            .map(|u| u.id)
            .collect();
        for _ in 0..4 {
            for u in &us0 {
                if !c1_ids.contains(&u.id)
                    && [u.j.src, u.k.src, u.l.src]
                        .iter()
                        .any(|s| matches!(s, Src::Unit(pid) if c1_ids.contains(pid)))
                {
                    c1_ids.push(u.id);
                }
            }
        }
        let mut prev_c: Vec<(u64, bool)> = us0
            .iter()
            .filter(|u| c1_ids.contains(&u.id))
            .map(|u| (u.id, u.c > 0.0))
            .collect();
        let mut reactivations = 0usize;
        for _ in 0..2048usize {
            let sv = sign(&mut er);
            let obs = [sv, 0.0];
            ag.step_observe(&obs, None);
            let q = ag.query_q_values();
            let best = if (q[1] - q[0]).abs() <= 1e-12 {
                (next_u32(&mut er) & 1) as usize
            } else {
                usize::from(q[1] > q[0])
            };
            let act = if (next_u32(&mut er) & 3) == 0 {
                (next_u32(&mut er) & 1) as usize
            } else {
                best
            };
            let mu = if (q[1] - q[0]).abs() <= 1e-12 {
                0.5
            } else if act == best {
                0.875
            } else {
                0.125
            };
            let u = if act == 1 { 1.0 } else { -1.0 };
            ag.step_transition_with_prob(act, Some(mu), -u * sv, &obs, false, true);
            let now_us = ag.units();
            for (id, was_on) in &mut prev_c {
                let is_on = now_us
                    .iter()
                    .find(|u| u.id == *id)
                    .is_some_and(|u| u.c > 0.0);
                if !*was_on && is_on {
                    reactivations += 1;
                }
                *was_on = is_on;
            }
        }
        if reactivations > 0
            || ag.conservation_error() >= 1e-12
            || !ag.active_set_consistent()
            || ag.dangling_ref_count() != 0
        {
            println!(
                "  [FAIL] Zero-evidence absent-channel chattering detected dir_f={dir_f} reactivations={reactivations}"
            );
            return false;
        }
    }

    println!(
        "  [PASS] Epistemic & white-noise silence (3-act positivity / fair + 5%-sparse + continuous predict_obs WN / zero-evidence non-chattering)"
    );
    true
}

pub(super) fn check_plasticity_invariants() -> bool {
    // Bit-exact step-1 Q identity across plasticity swaps + 1e-3..1e+3 reward-scale invariance
    // under both Scalar and opt-in Directional Forgetting (seed 9098), plus rollout/checkpoint
    // bit-exactness and covariant `obs_scale` expansion hygiene.
    let scales = [1e-3f64, 1.0, 1e3];
    for dir_f in [false, true] {
        let mut lams = Vec::new();
        let mut alphas = Vec::new();
        for &sc in &scales {
            let mut cfg = UnifiedDynConfig::new(1, 2, 9098);
            cfg.substeps = 1;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = true;
            cfg.enable_adaptive_alpha = true;
            cfg.enable_directional_forgetting = dir_f;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                0.25,
                true,
            );
            let mut er = 9098u64 * 7001 + 1;
            let mut x = [sign(&mut er)];
            ag.step_observe(&x, None);
            for t in 0..800usize {
                let a = (t & 1) as usize;
                let flip = if t >= 400 { -1.0 } else { 1.0 };
                let r = sc
                    * if (a == 1) == (x[0] * flip > 0.0) {
                        1.0
                    } else {
                        0.0
                    };
                x = [sign(&mut er)];
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &x, false, true);
            }
            lams.push(ag.readout_lambdas()[0]);
            alphas.push(ag.unit_alpha(u0).unwrap());

            // Bit-exact step-1 Q invariance under plasticity swap
            let mut other = ag.clone();
            for _ in 0..100 {
                let x2 = [sign(&mut er)];
                other.step_transition_with_policy(0, Some(&[0.5, 0.5]), sc, &x2, false, true);
            }
            let q_before = ag.query_q_values();
            let mut swapped = ag.clone();
            swapped.swap_readout_plasticity_from(&other);
            if swapped.query_q_values() != q_before {
                println!("  [FAIL] Plasticity swap mutated step-1 Q values dir_f={dir_f}");
                return false;
            }
        }
        let lam_spread = (lams[0] - lams[1]).abs().max((lams[1] - lams[2]).abs());
        let alpha_spread = (alphas[0] - alphas[1])
            .abs()
            .max((alphas[1] - alphas[2]).abs());
        if lam_spread >= 1e-12 || alpha_spread >= 1e-12 {
            println!(
                "  [FAIL] Plasticity scale invariance violated dir_f={dir_f} lam_spread={lam_spread:.3e} alpha_spread={alpha_spread:.3e}"
            );
            return false;
        }
    }

    // Directional forgetting + predict_obs + obs_scale expansion (1 -> 4): read-only rollout,
    // mid-run save_bytes/load_bytes bit-exactness, and finite non-exploding continuation.
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, 9099);
        cfg.substeps = 2;
        cfg.max_units = 20;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_adaptive_rls = true;
        cfg.enable_adaptive_alpha = true;
        cfg.enable_directional_forgetting = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = 9099u64 * 4099 + 7;
        let mut p = 0.0f64;
        let mut v = 0.0f64;
        ag.step_observe(&[p, 0.5], None);
        for t in 0..600usize {
            let a = (next_u32(&mut er) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            v = (0.85 * v + 0.12 * u).clamp(-1.0, 1.0);
            p = (0.88 * p + 0.12 * v).clamp(-0.9, 0.9);
            let scale = if t < 300 { 1.0 } else { 4.0 };
            let obs = [scale * p, scale * 0.5];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), 1.0 - p * p, &obs, false, true);
        }
        let snap = save_bytes(&ag).expect("save dir_f");
        let ro = ag.rollout_plan(&[0, 1, 0, 1]);
        if save_bytes(&ag).expect("save post ro") != snap
            || ro.iter().any(|s| !s.pred_reward.is_finite())
        {
            println!(
                "  [FAIL] Directional forgetting rollout mutated state or produced non-finite"
            );
            return false;
        }
        let mut restored: UnifiedDynAgent = load_bytes(&snap).expect("load dir_f");
        for _ in 0..100 {
            let a = (next_u32(&mut er) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            v = (0.85 * v + 0.12 * u).clamp(-1.0, 1.0);
            p = (0.88 * p + 0.12 * v).clamp(-0.9, 0.9);
            let obs = [4.0 * p, 2.0];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), 1.0 - p * p, &obs, false, true);
            restored.step_transition_with_policy(
                a,
                Some(&[0.5, 0.5]),
                1.0 - p * p,
                &obs,
                false,
                true,
            );
        }
        if save_bytes(&ag).expect("s1") != save_bytes(&restored).expect("s2")
            || ag.conservation_error() >= 1e-12
            || !ag.active_set_consistent()
        {
            println!("  [FAIL] Directional forgetting checkpoint continuation or ledger mismatch");
            return false;
        }
    }

    // Dormant memory geometry (`Anisotropic` & `MetaLearned`): 1e-3..1e+3 reward-scale invariance,
    // read-only query/rollout byte-identity, frozen model_bytes identity, and mid-return ckpt parity.
    for d_mode in [DormantMode::Anisotropic, DormantMode::MetaLearned] {
        let mut metas = Vec::new();
        let mut norm_qs = Vec::new();
        for &sc in &scales {
            let mut cfg = UnifiedDynConfig::new(4, 4, 9098);
            cfg.substeps = 1;
            cfg.max_units = 16;
            cfg.max_active_units = 1;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = d_mode;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = 9098u64 * 4099 + 17;
            let mut obs = [sign(&mut er), sign(&mut er), sign(&mut er), sign(&mut er)];
            ag.step_observe(&obs, None);
            for t in 0..2_200usize {
                let act = t % 4;
                let ps = [0.25, 0.25, 0.25, 0.25];
                let r_raw = if !(750..1_650).contains(&t) {
                    let z = obs[0] * obs[1];
                    match act {
                        0 => z,
                        1 => -z,
                        _ => 0.0,
                    }
                } else {
                    let z = obs[2] * obs[3];
                    match act {
                        2 => z,
                        3 => -z,
                        _ => 0.0,
                    }
                };
                let no = [sign(&mut er), sign(&mut er), sign(&mut er), sign(&mut er)];
                ag.step_transition_with_policy(act, Some(&ps), sc * r_raw, &no, false, true);
                obs = no;
                if (sc - 1.0).abs() < 1e-12 && t == 1_670 {
                    let snap = save_bytes(&ag).expect("dormant save");
                    let mb = ag.model_bytes().expect("dormant mb");
                    let _ = ag.query_q_values();
                    let _ = ag.dormant_meta();
                    let _ = ag.rollout_plan(&[0, 1, 2, 3]);
                    if save_bytes(&ag).expect("post query") != snap
                        || ag.model_bytes().expect("post mb") != mb
                    {
                        println!("  [FAIL] Dormant read-only query/rollout mutated state");
                        return false;
                    }
                    let mut fz = ag.clone();
                    fz.step_transition(0, 1.0, &obs, false, false);
                    if fz.model_bytes().expect("fz mb") != mb {
                        println!("  [FAIL] Dormant frozen step mutated model_bytes");
                        return false;
                    }
                    let mut restored: UnifiedDynAgent = load_bytes(&snap).expect("dormant load");
                    let mut c1 = ag.clone();
                    let mut er_c = er;
                    let mut o_c = obs;
                    for k in 0..24usize {
                        let ak = k % 4;
                        let nok = [
                            sign(&mut er_c),
                            sign(&mut er_c),
                            sign(&mut er_c),
                            sign(&mut er_c),
                        ];
                        let z = o_c[0] * o_c[1];
                        let rk = match ak {
                            0 => z,
                            1 => -z,
                            _ => 0.0,
                        };
                        c1.step_transition_with_policy(ak, Some(&ps), rk, &nok, false, true);
                        restored.step_transition_with_policy(ak, Some(&ps), rk, &nok, false, true);
                        o_c = nok;
                    }
                    if save_bytes(&c1).expect("c1") != save_bytes(&restored).expect("rest") {
                        println!("  [FAIL] Dormant mid-return checkpoint continuation diverged");
                        return false;
                    }
                }
            }
            if ag.conservation_error() >= 1e-12 || !ag.active_set_consistent() {
                println!("  [FAIL] Dormant conservation or active_set invariant failed");
                return false;
            }
            metas.push(ag.dormant_meta());
            norm_qs.push(
                ag.query_q_values()
                    .into_iter()
                    .map(|q| q / sc)
                    .collect::<Vec<_>>(),
            );
        }
        for i in 1..scales.len() {
            let dm = (metas[0].gamma0 - metas[i].gamma0)
                .abs()
                .max((metas[0].eta - metas[i].eta).abs())
                .max((metas[0].aperture - metas[i].aperture).abs())
                .max((metas[0].active_dormant_gate - metas[i].active_dormant_gate).abs());
            let dq = (0..4)
                .map(|a| (norm_qs[0][a] - norm_qs[i][a]).abs())
                .fold(0.0f64, f64::max);
            if dm >= 1e-12 || dq >= 1e-10 {
                println!(
                    "  [FAIL] Dormant scale invariance violated mode={d_mode:?} dm={dm:.3e} dq={dq:.3e}"
                );
                return false;
            }
        }
    }

    println!(
        "  [PASS] Plasticity invariants (Scalar & DirFrg bit-exact swap / 1e-3..1e+3 scale <1e-12 / obs_scale+ckpt exact)"
    );
    true
}
