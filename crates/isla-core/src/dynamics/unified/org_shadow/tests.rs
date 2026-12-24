use super::*;
use crate::dynamics::{SignedSrc, Src, UnifiedDynConfig};
use crate::{load_bytes, save_bytes};

fn rng_sign(r: &mut u64) -> f64 {
    *r ^= *r << 13;
    *r ^= *r >> 7;
    *r ^= *r << 17;
    if (*r & 1) == 0 { -1.0 } else { 1.0 }
}

#[test]
fn org_shadow_add_pair_respects_unexecuted_origin_readonly_and_ckpt() {
    let mut cfg = UnifiedDynConfig::new(2, 2, 13701);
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
    let mut rng = 13701_9991u64;
    let mut reg = 1.0;
    let mut z_true = 0.5;
    let mut o = [rng_sign(&mut rng), reg];
    ag.step_observe(&o, None);
    let r0_origin_before = ag.query_reward(0);
    let mut ckpt_clone: Option<UnifiedDynAgent> = None;
    for t in 0..2_048usize {
        let target = if z_true >= 0.5 { o[0] } else { -o[0] };
        if t % 64 == 63 {
            reg = 1.0 - reg;
        }
        let zo = if (t % 7) == 0 { 1.0 - reg } else { reg };
        z_true = 0.875 * z_true + 0.125 * zo;
        o = [rng_sign(&mut rng), zo];
        ag.step_transition_with_policy(1, None, target, &o, false, true);
        if let Some(c) = ckpt_clone.as_mut() {
            c.step_transition_with_policy(1, None, target, &o, false, true);
        }
        if t == 256 {
            let pre = save_bytes(&ag).unwrap();
            let mut rv = ag.start_rollout();
            let _ = rv.step(0);
            let _ = rv.step(1);
            assert_eq!(pre, save_bytes(&ag).unwrap());
            ckpt_clone = Some(load_bytes(&pre).unwrap());
        }
    }
    assert!(ag.stats().org_add_commits >= 1);
    assert_eq!(
        save_bytes(&ag).unwrap(),
        save_bytes(ckpt_clone.as_ref().unwrap()).unwrap()
    );
    assert_eq!(ag.query_reward(0).to_bits(), r0_origin_before.to_bits());
}

#[test]
fn org_shadow_drop_preserves_absent_channel_and_prunes_wn_duplicates() {
    let mut cfg = UnifiedDynConfig::new(2, 2, 13702);
    cfg.substeps = 1;
    cfg.max_units = 4;
    cfg.max_active_units = 2;
    cfg.enable_evolution = false;
    cfg.enable_gating = false;
    cfg.disable_incumbent_calibration = true;
    cfg.enable_org_shadow = true;
    let mut ag = UnifiedDynAgent::new(cfg);
    let u0 = ag.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        1.0,
        false,
    );
    let mut rng = 13702_777u64;
    let mut o = [rng_sign(&mut rng), 0.0];
    ag.step_observe(&o, None);
    for t in 0..600 {
        let a = t & 1;
        let u = if a == 1 { 1.0 } else { -1.0 };
        let r = 0.5 + 0.5 * u * o[0];
        o = [rng_sign(&mut rng), 0.0];
        ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
    }
    assert!(ag.units().iter().any(|u| u.id == u0 && u.ext_grounded));
    for t in 0..1_200 {
        let a = t & 1;
        let r = if (t & 2) == 0 { 0.0 } else { 1.0 };
        let o2 = [0.0, rng_sign(&mut rng)];
        ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o2, false, true);
    }
    assert_eq!(ag.stats().org_drop_commits, 0);
}

#[test]
fn org_shadow_next_obs_scale_expand_does_not_leak_into_reward_credit() {
    for seed in 13710u64..13726 {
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
        let mut rng = seed * 1009 + 17;
        let mut reg = 1.0;
        let mut z_true = 0.5;
        let mut o = [rng_sign(&mut rng), reg];
        ag.step_observe(&o, None);
        let mut checked_add = false;
        for t in 0..800usize {
            let target = if z_true >= 0.5 { o[0] } else { -o[0] };
            if t % 64 == 63 {
                reg = 1.0 - reg;
            }
            let zo = if (t % 7) == 0 { 1.0 - reg } else { reg };
            z_true = 0.875 * z_true + 0.125 * zo;
            if ag
                .model
                .org_shadow
                .expand
                .iter()
                .chain(ag.model.org_shadow.expand_alts.iter())
                .any(|p| p.cand_ext.contains(&u_s) && p.n_act[1] >= SHADOW_WARMUP)
            {
                let mut b_small = ag.clone();
                let mut b_big = ag.clone();
                b_small.step_transition_with_policy(1, None, target, &[0.25, zo], false, true);
                b_big.step_transition_with_policy(1, None, target, &[8.0, zo], false, true);
                assert_eq!(b_small.model.obs_scale[0], 1.0);
                assert_eq!(b_big.model.obs_scale[0], 8.0);
                let ps = b_small
                    .model
                    .org_shadow
                    .expand
                    .iter()
                    .chain(b_small.model.org_shadow.expand_alts.iter())
                    .find(|p| p.cand_ext.contains(&u_s))
                    .unwrap();
                let pb = b_big
                    .model
                    .org_shadow
                    .expand
                    .iter()
                    .chain(b_big.model.org_shadow.expand_alts.iter())
                    .find(|p| p.cand_ext.contains(&u_s))
                    .unwrap();
                assert_eq!(
                    ps.util_r_stat.gain_mean().to_bits(),
                    pb.util_r_stat.gain_mean().to_bits()
                );
                assert_eq!(
                    ps.loo_r_stats[0].gain_mean().to_bits(),
                    pb.loo_r_stats[0].gain_mean().to_bits()
                );
                let cp_s = pb.cand_ext.iter().position(|&id| id == u_s).unwrap();
                let ws = ps.r_readout.action_col_weight(1 + cp_s, 1);
                let wb = pb.r_readout.action_col_weight(1 + cp_s, 1);
                assert!((wb - ws * 8.0).abs() <= 1e-9 * (1.0 + wb.abs()));
                checked_add = true;
                break;
            }
            o = [rng_sign(&mut rng), zo];
            ag.step_transition_with_policy(1, None, target, &o, false, true);
        }
        assert!(checked_add, "seed={seed}: expand obs-scale check vacuous");

        let mut dcfg = UnifiedDynConfig::new(2, 2, seed + 100);
        dcfg.substeps = 1;
        dcfg.max_units = 4;
        dcfg.max_active_units = 2;
        dcfg.enable_evolution = false;
        dcfg.enable_gating = false;
        dcfg.disable_incumbent_calibration = true;
        dcfg.enable_org_shadow = true;
        let mut dag = UnifiedDynAgent::new(dcfg);
        let du0 = dag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut drng = seed * 2029 + 3;
        let mut dobs = [0.25 * rng_sign(&mut drng), rng_sign(&mut drng)];
        dag.step_observe(&dobs, None);
        let mut checked_drop = false;
        for t in 0..1_200usize {
            let a = t & 1;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * dobs[0].signum();
            if dag
                .model
                .org_shadow
                .contract
                .as_ref()
                .is_some_and(|p| p.dropped.contains(&du0) && p.n_act[a] >= SHADOW_WARMUP)
            {
                let mut ds = dag.clone();
                let mut db = dag.clone();
                ds.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &[0.25, 0.0], false, true);
                db.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &[32.0, 0.0], false, true);
                let ps = ds.model.org_shadow.contract.as_ref().unwrap();
                let pb = db.model.org_shadow.contract.as_ref().unwrap();
                assert_eq!(ps.exc_steps, pb.exc_steps);
                assert_eq!(
                    ps.util_r_stat.gain_mean().to_bits(),
                    pb.util_r_stat.gain_mean().to_bits()
                );
                checked_drop = true;
                break;
            }
            dobs = [0.25 * rng_sign(&mut drng), rng_sign(&mut drng)];
            dag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &dobs, false, true);
        }
        assert!(
            checked_drop,
            "seed={seed}: contract obs-scale check vacuous"
        );
    }
}

#[test]
fn org_shadow_drop_terminal_does_not_wipe_historical_obs_credit() {
    for seed in 13730u64..13746 {
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.predict_obs = true;
        cfg.max_units = 4;
        cfg.max_active_units = 2;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.disable_incumbent_calibration = true;
        cfg.enable_org_shadow = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = seed * 3037 + 19;
        let mut x = 0.0f64;
        ag.step_observe(&[x, rng_sign(&mut rng)], None);
        let mut checked = false;
        for _ in 0..2_500usize {
            let a = if rng_sign(&mut rng) > 0.0 { 1 } else { 0 };
            let u = if a == 1 { 1.0 } else { -1.0 };
            let nx = (0.75 * x + 0.25 * u).clamp(-1.0, 1.0);
            let r = 0.5 * rng_sign(&mut rng);
            let next_o = [nx, rng_sign(&mut rng)];
            let near_decision = ag.model.org_shadow.contract.as_ref().is_some_and(|p| {
                p.dropped.contains(&u0)
                    && (p.util_r_stat.blocks() >= 3
                        || p.util_obs_stats.iter().any(|s| s.blocks() >= 3))
            });
            if near_decision {
                let mut b_cont = ag.clone();
                b_cont.step_transition_with_policy(a, None, r, &next_o, false, true);
                if b_cont.model.org_shadow.contract.is_none() {
                    let mut b_term = ag.clone();
                    b_term.step_transition_with_policy(a, None, r, &next_o, true, true);
                    assert_eq!(b_cont.stats().org_drop_commits, 0);
                    assert_eq!(b_term.stats().org_drop_commits, 0);
                    assert!(b_term.units().iter().any(|u| u.id == u0 && u.ext_grounded));
                    checked = true;
                    break;
                }
            }
            x = nx;
            ag.step_transition_with_policy(a, None, r, &next_o, false, true);
        }
        assert!(checked, "seed={seed}: terminal contract check vacuous");
    }
}

#[test]
fn unified_org_proposal_swap_preserves_unexecuted_action_origin_and_rejects_clones() {
    // 1. Full-cap (`cap=1`) swap via unified `OrgProposal` (even with `enable_org_shadow = false`)
    //    upgrades weak -> strong while keeping unexecuted action 0 fixed-origin bit-exact!
    let mut cfg = UnifiedDynConfig::new(2, 2, 13801);
    cfg.substeps = 1;
    cfg.max_units = 4;
    cfg.max_active_units = 1;
    cfg.enable_evolution = false;
    cfg.enable_gating = false;
    cfg.enable_org_shadow = false;
    let mut ag = UnifiedDynAgent::new(cfg);
    let u_weak = ag.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        1.0,
        false,
    );
    let mut rng = 13801u64 * 1009 + 7;
    let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
    ag.step_observe(&o, None);
    for _ in 0..600 {
        let r = 0.5 + 0.5 * o[0];
        o = [rng_sign(&mut rng), rng_sign(&mut rng)];
        ag.step_transition_with_policy(1, None, r, &o, false, true);
    }
    assert!(ag.units().iter().any(|u| u.id == u_weak && u.ext_grounded));
    let u_strong = ag.add_unit(
        SignedSrc::new(Src::Obs(1), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        1.0,
        false,
    );
    let r0_before = ag.query_reward(0);
    for _ in 0..1_200 {
        let r = 0.5 + 0.15 * o[0] + 0.35 * o[1];
        o = [rng_sign(&mut rng), rng_sign(&mut rng)];
        ag.step_transition_with_policy(1, None, r, &o, false, true);
    }
    assert!(ag.stats().swaps_total >= 1, "expected full-basis swap");
    assert!(
        ag.units()
            .iter()
            .any(|u| u.id == u_strong && u.ext_grounded),
        "strong candidate did not activate"
    );
    assert_eq!(
        ag.query_reward(0).to_bits(),
        r0_before.to_bits(),
        "full-basis swap drifted unexecuted action 0 fixed origin"
    );

    // 2. Collinear clone candidate at full cap must NEVER swap (`swaps_total == 0`).
    let mut ccfg = UnifiedDynConfig::new(2, 2, 13802);
    ccfg.substeps = 1;
    ccfg.max_units = 4;
    ccfg.max_active_units = 1;
    ccfg.enable_evolution = false;
    ccfg.enable_gating = false;
    ccfg.enable_org_shadow = false;
    let mut cag = UnifiedDynAgent::new(ccfg);
    let u0 = cag.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        1.0,
        false,
    );
    let mut crng = 13802u64 * 1009 + 7;
    let mut co = [rng_sign(&mut crng), rng_sign(&mut crng)];
    cag.step_observe(&co, None);
    for t in 0..600 {
        let a = t & 1;
        let u = if a == 1 { 1.0 } else { -1.0 };
        let r = 0.5 + 0.5 * u * co[0];
        co = [rng_sign(&mut crng), rng_sign(&mut crng)];
        cag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &co, false, true);
    }
    assert!(cag.units().iter().any(|u| u.id == u0 && u.ext_grounded));
    let _u_clone = cag.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        1.0,
        false,
    );
    for t in 0..1_200 {
        let a = t & 1;
        let u = if a == 1 { 1.0 } else { -1.0 };
        let r = 0.5 + 0.5 * u * co[0];
        co = [rng_sign(&mut crng), rng_sign(&mut crng)];
        cag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &co, false, true);
    }
    assert_eq!(cag.stats().swaps_total, 0, "collinear clone swapped!");
}

#[test]
fn pinned_origin_shadow_preserves_partial_cov_and_gamma_td_origin() {
    // Stage 13.9: gamma=0.8 TD head + partial coverage (`k_a0=16` steps inside active proposal
    // before A0 stops and A1 finishes swap) MUST keep A0's R/Q/Obs fixed origin bit-exact, keep
    // live `prop.w[0] == inc.w[0]` at every step, and separate `D_deploy_old` vs `D_deploy_full`.
    let mut cfg = UnifiedDynConfig::new(2, 2, 13_901);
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
    let mut rng = 13_901u64 * 9209 + 31;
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
        if ag.model.org_shadow.expand.is_some() || !ag.model.org_shadow.expand_alts.is_empty() {
            break;
        }
    }
    assert!(ag.model.org_shadow.expand.is_some() || !ag.model.org_shadow.expand_alts.is_empty());
    for _ in 0..16usize {
        let r = -0.4 + 0.2 * x0;
        let nx0 = (0.75 + 0.25 * rng_sign(&mut rng)).clamp(-1.0, 1.0);
        let nx1 = rng_sign(&mut rng);
        ag.step_transition_with_policy(0, None, r, &[nx0, nx1], false, true);
        x0 = nx0;
        x1 = nx1;
    }
    let probe_a0 = |a_ref: &UnifiedDynAgent| -> (f64, f64, [f64; 2]) {
        let mut z = a_ref.clone();
        z.step_observe(&[0.0, 0.0], None);
        let o0 = z.query_next_obs(0).unwrap();
        (z.query_reward(0), z.query_q_values()[0], [o0[0], o0[1]])
    };
    let (r_ref, q_ref, o_ref) = probe_a0(&ag);
    for _ in 0..2_048usize {
        let r = 0.5 + 0.95 * x1;
        let nx0 = (0.8 + 0.2 * rng_sign(&mut rng)).clamp(-1.0, 1.0);
        let nx1 = rng_sign(&mut rng);
        ag.step_transition_with_policy(1, None, r, &[nx0, nx1], false, true);
        x1 = nx1;
        for prop in ag
            .model
            .org_shadow
            .expand
            .iter()
            .chain(ag.model.org_shadow.expand_alts.iter())
        {
            // Unexecuted actions inside an active shadow keep bit-exact origin parity with live;
            // executed actions adapt freely under deployed `update_live` geometry and commit
            // strictly to `exec_act` (preserving unexecuted `a0` origin below!).
            let (beq, md) = prop
                .r_readout
                .unexecuted_origin_audit(&ag.model.r_core, &prop.n_act);
            assert!(beq && md == 0.0);
        }
        let (rn, qn, on) = probe_a0(&ag);
        assert_eq!(rn.to_bits(), r_ref.to_bits());
        assert_eq!(qn.to_bits(), q_ref.to_bits());
        assert_eq!(on[0].to_bits(), o_ref[0].to_bits());
        assert_eq!(on[1].to_bits(), o_ref[1].to_bits());
        if ag.stats().swaps_total > sw_pre {
            break;
        }
    }
    assert!(ag.stats().swaps_total > sw_pre);
    let audit = ag.stats().last_org_commit.expect("audit");
    assert_eq!(audit.kind, OrgCommitKind::CapacityDisplacement);
    assert!(audit.action_pert_r[1].2 > audit.action_pert_r[1].1 + 0.4);
}

#[test]
fn unified_ext_membership_commit_attributes_all_deltas_with_zero_duplicates() {
    use crate::dynamics::unified_stats::{ExtMembershipCommit, ExtTransitionSource};

    let check_step = |prev: &[u64], cur: &[u64], commits: &[ExtMembershipCommit]| {
        let mut sim = prev.to_vec();
        for c in commits {
            let mut seen_a = Vec::new();
            for &id in &c.added {
                assert!(!seen_a.contains(&id), "duplicate added id {id}");
                seen_a.push(id);
                assert!(!sim.contains(&id), "added id {id} already active");
                sim.push(id);
            }
            let mut seen_d = Vec::new();
            for &id in &c.dropped {
                assert!(!seen_d.contains(&id), "duplicate dropped id {id}");
                seen_d.push(id);
                let pos = sim
                    .iter()
                    .position(|&x| x == id)
                    .expect("dropped id absent");
                sim.remove(pos);
            }
        }
        sim.sort_unstable();
        let mut cur_s = cur.to_vec();
        cur_s.sort_unstable();
        assert_eq!(sim, cur_s, "unattributed ext_active_ids delta!");
    };

    // 1. FixedSeedInit + FreeSlotJoin + OrgShadow (Swap & Contraction)
    let mut cfg = UnifiedDynConfig::new(2, 2, 13909);
    cfg.substeps = 1;
    cfg.max_units = 6;
    cfg.max_active_units = 2;
    cfg.enable_evolution = false;
    cfg.enable_gating = false;
    cfg.enable_org_shadow = true;
    cfg.dormant_mode = crate::dynamics::unified_stats::DormantMode::MetaLearned;
    let mut ag = UnifiedDynAgent::new(cfg);
    let u0 = ag.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        1.0,
        true,
    );
    let ext0: Vec<u64> = ag
        .units()
        .into_iter()
        .filter(|u| u.ext_grounded)
        .map(|u| u.id)
        .collect();
    assert_eq!(ext0, vec![u0]);
    assert_eq!(ag.stats().step_ext_transitions.len(), 1);
    assert_eq!(
        ag.stats().step_ext_transitions[0].source,
        ExtTransitionSource::FixedSeedInit
    );

    let _u1 = ag.add_unit(
        SignedSrc::new(Src::Obs(1), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        1.0,
        false,
    );
    let mut rng = 0x5152_1399u64;
    let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
    ag.step_observe(&o, None);
    let mut prev_ext = ext0;
    let mut saw_free_join = false;
    let mut saw_org_drop = false;
    for t in 0..3_200usize {
        let a = t & 1;
        let r = if t < 1_000 {
            if a == 0 { 0.8 * o[0] } else { 0.8 * o[1] }
        } else {
            0.2 * rng_sign(&mut rng)
        };
        o = [rng_sign(&mut rng), rng_sign(&mut rng)];
        ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
        let cur_ext: Vec<u64> = ag
            .units()
            .into_iter()
            .filter(|u| u.ext_grounded)
            .map(|u| u.id)
            .collect();
        let st = ag.stats();
        check_step(&prev_ext, &cur_ext, &st.step_ext_transitions);
        for c in &st.step_ext_transitions {
            if c.source == ExtTransitionSource::FreeSlotJoin
                || c.source == ExtTransitionSource::OrgShadow(OrgCommitKind::Expansion)
            {
                saw_free_join = true;
            }
            if matches!(
                c.source,
                ExtTransitionSource::OrgShadow(
                    OrgCommitKind::EpistemicContraction | OrgCommitKind::RiskOvercomeContraction
                )
            ) {
                saw_org_drop = true;
            }
        }
        prev_ext = cur_ext;
        if t == 600 {
            // Mid-run save/load byte-exact continuation + learn=false model_bytes() identity
            let b_pre = save_bytes(&ag).expect("save");
            let m_pre = ag.model_bytes();
            let mut frozen = load_bytes::<UnifiedDynAgent>(&b_pre).expect("load");
            frozen.step_transition_with_policy(
                0,
                Some(&[0.5, 0.5]),
                0.1,
                &[0.5, -0.5],
                false,
                false,
            );
            assert_eq!(frozen.model_bytes(), m_pre);
        }
    }
    assert!(saw_free_join, "expected unified Free-Slot expansion commit");
    assert!(saw_org_drop, "expected OrgShadow contraction commit");
    assert!(ag.stats().ext_free_joins_total + ag.stats().org_add_commits >= 1);

    // 2. ConeEviction attribution when trophic_share == 0.0 starves an active descendant's root
    let mut ecfg = UnifiedDynConfig::new(2, 2, 9100);
    ecfg.substeps = 2;
    ecfg.max_units = 3;
    ecfg.max_active_units = 2;
    ecfg.grace_steps = 400;
    ecfg.mutate_interval = 4;
    ecfg.enable_gating = false;
    ecfg.trophic_share = 0.0;
    let mut eag = UnifiedDynAgent::new(ecfg);
    let ur = eag.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        1.0,
        false,
    );
    let _uc = eag.add_unit(
        SignedSrc::new(Src::Unit(ur), false),
        SignedSrc::new(Src::Obs(1), false),
        SignedSrc::ONE,
        1.0,
        false,
    );
    let _ud = eag.add_unit(
        SignedSrc::new(Src::Obs(1), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        0.5,
        false,
    );
    let mut er = 9100u64 * 1009 + 1;
    let mut eo = [rng_sign(&mut er), rng_sign(&mut er)];
    eag.step_observe(&eo, None);
    let mut eprev = Vec::new();
    let mut saw_cone_evict = false;
    for _ in 0..4_000usize {
        er ^= er << 13;
        er ^= er >> 7;
        er ^= er << 17;
        let a = (er & 1) as usize;
        let r = f64::from((a == 1) == (eo[0] * eo[1] > 0.0));
        eo = [rng_sign(&mut er), rng_sign(&mut er)];
        eag.step_transition(a, r, &eo, false, true);
        let ecur: Vec<u64> = eag
            .units()
            .into_iter()
            .filter(|u| u.ext_grounded)
            .map(|u| u.id)
            .collect();
        let st = eag.stats();
        check_step(&eprev, &ecur, &st.step_ext_transitions);
        if st
            .step_ext_transitions
            .iter()
            .any(|c| c.source == ExtTransitionSource::ConeEviction)
        {
            saw_cone_evict = true;
            break;
        }
        eprev = ecur;
    }
    assert!(saw_cone_evict, "expected ConeEviction commit record");
    assert!(eag.stats().ext_cone_evicts_total >= 1);
}

#[test]
fn s9b2_free_slot_twin_clone_rejected_across_carryover() {
    // Hard contract: two IDENTICAL free-slot twin units (`Obs(0)` and its exact clone) compete
    // concurrently in `expand` & `expand_alt`. When Twin A commits, carryover MUST discard Twin B
    // (multiple `R^2 = 1.0 >= MAX_CARRYOVER_R2`), so Twin B NEVER rides in behind Twin A!
    let mut single_ok = 0usize;
    let mut twin_leaks = 0usize;
    for seed in 9600u64..9624 {
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 6;
        cfg.max_active_units = 4;
        cfg.enable_evolution = false;
        cfg.enable_org_shadow = true;
        cfg.enable_action_value = true;
        cfg.action_effect_mode =
            crate::dynamics::unified_stats::ActionEffectMode::BdK2OverlapOrigin;
        cfg.predict_obs = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u1 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u2 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = seed * 6364136223846793005 + 1442695040888963407;
        let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
        ag.step_observe(&o, None);
        let mut both_ever = false;
        for _ in 0..1_200usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let a = (rng & 1) as usize;
            let r = if a == 1 { o[0] } else { -o[0] };
            o = [rng_sign(&mut rng), rng_sign(&mut rng)];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            let ext = &ag.model.ext_active_ids;
            if ext.contains(&u1) && ext.contains(&u2) {
                both_ever = true;
            }
        }
        assert_eq!(ag.stats().ext_free_joins_total, 0);
        if both_ever {
            twin_leaks += 1;
        }
        if ag.model.ext_active_ids.len() == 1
            && (ag.model.ext_active_ids[0] == u1 || ag.model.ext_active_ids[0] == u2)
        {
            single_ok += 1;
        }
    }
    assert_eq!(
        twin_leaks, 0,
        "redundant twin MUST NEVER leak through carryover"
    );
    assert_eq!(
        single_ok, 24,
        "exactly 1 twin should occupy G_0 across all 24 seeds"
    );
}

#[test]
fn s9b2_orthogonal_carryover_preserves_progress_and_unexecuted_origin() {
    // Hard contract: two orthogonal units (`Obs(0)` and `Obs(1)`) run concurrently under ONLY
    // action 1 executed (`action 0` NEVER executed!). When the first commits, the second MUST
    // carry over onto `S_1` (`min_commit_age > 0`), commit within ~100 steps of the first (far
    // faster than ~340 steps serial restart), and keep unexecuted action 0's origin BIT-EXACT!
    let mut carried_and_fast = 0usize;
    let mut max_origin_drift = 0.0f64;
    for seed in 9700u64..9724 {
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 6;
        cfg.max_active_units = 4;
        cfg.enable_evolution = false;
        cfg.enable_org_shadow = true;
        cfg.enable_action_value = false;
        cfg.action_effect_mode =
            crate::dynamics::unified_stats::ActionEffectMode::BdK2OverlapOrigin;
        cfg.predict_obs = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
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
        let mut rng = seed * 6364136223846793005 + 1;
        let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
        ag.step_observe(&o, None);
        let a0_origin_init = ag.model.r_core.origin(0);
        let mut t_first: Option<usize> = None;
        let mut t_second: Option<usize> = None;
        let mut saw_carryover = false;
        for t in 0..900usize {
            let r = 0.7 * o[0] + 0.7 * o[1];
            o = [rng_sign(&mut rng), rng_sign(&mut rng)];
            // Strictly execute ONLY action 1 (`action 0` is NEVER executed!).
            ag.step_transition(1, r, &o, false, true);
            let a0_o = ag.model.r_core.origin(0);
            assert_eq!(
                a0_o.to_bits(),
                a0_origin_init.to_bits(),
                "unexecuted action 0 origin drifted across carryover at step {t}"
            );
            if let Some((beq, md)) = ag.model.org_shadow.shadow_origin_audit(&ag.model.r_core) {
                assert!(beq, "shadow unexecuted origin drifted at step {t}: {md}");
                max_origin_drift = max_origin_drift.max(md);
            }
            if ag
                .model
                .org_shadow
                .expand
                .as_ref()
                .is_some_and(|p| p.min_commit_age > 0)
            {
                saw_carryover = true;
            }
            let n_ext = ag.model.ext_active_ids.len();
            if n_ext >= 1 && t_first.is_none() {
                t_first = Some(t);
            }
            if n_ext >= 2 && t_second.is_none() {
                t_second = Some(t);
            }
        }
        assert!(
            ag.model.ext_active_ids.contains(&u0) && ag.model.ext_active_ids.contains(&u1),
            "both orthogonal units must enter G_0 on seed {seed}"
        );
        let gap = t_second.unwrap().saturating_sub(t_first.unwrap());
        if gap == 0 || (saw_carryover && gap <= 128) {
            carried_and_fast += 1;
        } else {
            panic!(
                "seed={seed}: unexpected slow onboarding t1={:?} t2={:?} gap={gap} saw_carry={saw_carryover}",
                t_first, t_second
            );
        }
    }
    assert_eq!(max_origin_drift, 0.0);
    assert_eq!(
        carried_and_fast, 24,
        "all 24 seeds should onboard second orthogonal unit via carryover (<=128 steps) or simultaneous pair"
    );
}
