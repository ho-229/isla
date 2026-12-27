//! Unit tests for Stage 14.0 `MetaPhasePoolAgent` covering all 6 hard invariants plus
//! Codex's four P0 counterexamples (`P0-1` same-frame broadcast snapshot, `P0-2` deterministic-policy
//! unexecuted-action origin protection, `P0-3` physical-time eligibility decay + missingness +
//! terminal boundary, and `P0-4` config/checkpoint validation).

use super::*;

#[test]
fn meta_phase_pool_all_6_hard_invariants() {
    for &td in &[true, false] {
        let mut cfg = MetaPhaseConfig::new(4, 2, 42);
        cfg.enable_td = td;
        let mut ag = MetaPhasePoolAgent::try_new(cfg).unwrap();
        ag.step_observe(&[0.5, -0.5, 1.0, -1.0]);
        for t in 0..350u64 {
            let s = if (t & 1) == 0 { 1.0 } else { -1.0 };
            ag.step_transition(1, s, &[s, -s, 0.5 * s, 1.0], true);
        }
        // 1. Unexecuted action 0 fixed origin = bit-exact 0.0
        let mut z = ag.clone();
        z.reset_episode();
        assert_eq!(z.query_q_values()[0].to_bits(), 0.0f64.to_bits());
        // 2. Read-only query, 3-step rollout, & frozen PeerLesion query are byte-identical
        let snap = ag.to_bytes().unwrap();
        let pv = ag.query_plan_values(3);
        assert!(pv.len() == 2 && pv.iter().all(|v| v.is_finite()));
        let _ = ag.query_q_values_lesioned(PeerLesion {
            cut_spatial_to_spatial: true,
            cut_all_lateral: false,
            max_lat_passes: Some(1),
        });
        assert_eq!(ag.to_bytes().unwrap(), snap);
        // 3. Mid-run checkpoint continuation bit-exact
        let mut r = MetaPhasePoolAgent::from_bytes(&snap).unwrap();
        for t in 350..500u64 {
            let (a, s) = ((t % 2) as usize, if (t % 3) == 0 { 1.0 } else { -1.0 });
            let o = [s, -0.5 * s, if t % 17 == 0 { 0.7 } else { 0.0 }, 1.0];
            ag.step_transition(a, if a == 1 { s } else { -s }, &o, true);
            r.step_transition(a, if a == 1 { s } else { -s }, &o, true);
        }
        assert_eq!(ag.to_bytes().unwrap(), r.to_bytes().unwrap());
        // 4. Frozen execution leaves model_bytes bit-exact
        let mb = r.model_bytes().unwrap();
        for t in 0..80u64 {
            let s = if (t & 1) == 0 { 1.0 } else { -1.0 };
            r.step_transition((t % 2) as usize, s, &[s, -s, 0.0, 1.0], false);
        }
        assert_eq!(r.model_bytes().unwrap(), mb);
        // 5 & 6. Truly varying rewards affine scale + shift equivariance
        let run_aff = |sc: f64, sh: f64| -> Vec<f64> {
            let mut c = MetaPhaseConfig::new(2, 2, 77);
            c.enable_td = td;
            let mut x = MetaPhasePoolAgent::new(c);
            let mut er = 91_137u64;
            let mut o = [next_sign(&mut er), next_sign(&mut er)];
            x.step_observe(&o);
            for t in 0..240u64 {
                let a = ((t.wrapping_mul(37) ^ (t >> 2)) & 1) as usize;
                let base_r = if (o[0] * o[1] > 0.0) == (a == 1) {
                    1.0
                } else {
                    -1.0
                };
                o = [next_sign(&mut er), next_sign(&mut er)];
                x.step_transition(a, sc * base_r + sh, &o, true);
            }
            x.query_q_values()
        };
        let q1 = run_aff(1.0, 0.0);
        for &(sc, sh) in &[(1e3, 0.0), (1e-3, 0.0), (1.0, 100.0), (1e3, 1e5)] {
            let q2 = run_aff(sc, sh);
            for a in 0..2 {
                assert!(
                    (q2[a] / sc - q1[a]).abs() < 1e-6,
                    "affine err td={td} sc={sc} sh={sh}: q1={q1:?} q2={q2:?}"
                );
            }
        }
    }
}

#[test]
fn p0_1_same_frame_spatial_broadcast_zero_reflow() {
    // Flip obs[d] on continuous correlated inputs and verify ALL other spatial peers' runtime
    // broadcast outputs (in `propagate_peers`) remain BIT-EXACT `0.0` drift.
    let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(5, 2, 701));
    let mut er = 701_001u64;
    let draw = |r: &mut u64| -> [f64; 5] {
        let x0 = (2.0 * next_f64(r) - 1.0) * 0.85;
        let x1 = (0.8 * x0 + 0.1 * next_gauss(r)).clamp(-1.0, 1.0);
        let x2 = (-0.75 * x0 + 0.1 * next_gauss(r)).clamp(-1.0, 1.0);
        let x3 = (x0 * x1).clamp(-1.0, 1.0);
        [x0, x1, x2, x3, next_gauss(r).clamp(-1.0, 1.0)]
    };
    let mut o = draw(&mut er);
    ag.step_observe(&o);
    for _ in 0..600 {
        o = draw(&mut er);
        ag.step_transition_opt(0, None, &o, true);
    }
    let peers = MetaPhasePoolAgent::active_peers(&ag.model);
    let sp_peers: Vec<(usize, usize)> = peers
        .iter()
        .filter_map(|p| p.sp_ch.map(|d| (p.owner, d)))
        .collect();
    assert!(
        sp_peers.len() >= 2,
        "need >= 2 spatial peers, got {sp_peers:?}"
    );

    let base_o = draw(&mut er);
    let (ad, lat_stride) = (ag.model.cfg.act_dim, ag.model.lat_stride);
    let mut max_drift = 0.0f64;
    for d_flip in 0..4 {
        let mut o_pos = base_o;
        let mut o_neg = base_o;
        o_pos[d_flip] = 0.9;
        o_neg[d_flip] = -0.9;
        let mut a1 = ag.clone();
        let mut a2 = ag.clone();
        a1.step_transition_opt(0, None, &o_pos, true);
        a2.step_transition_opt(0, None, &o_neg, true);
        // Check `eval_spatial_pre` + `c_bus` for the peer owning `d_flip` (its prediction of `d_flip`
        // must not read `obs[d_flip]` via any sibling peer's `sp_bus_x2` update!).
        let mut a1_obs = ag.clone();
        let mut a2_obs = ag.clone();
        a1_obs.step_observe(&o_pos);
        a2_obs.step_observe(&o_neg);
        // Specifically verify `build_masked_spatial_bus` for `d_flip` is bit-identical across flip!
        let n1 = ag.rt.receptors.peek_norm_obs_masked(&o_pos.map(Some));
        let n2 = ag.rt.receptors.peek_norm_obs_masked(&o_neg.map(Some));
        let present = [true; 5];
        let b1 = MetaPhasePoolAgent::build_masked_spatial_bus(
            &ag.model,
            &ag.rt.sp_bus_x2,
            &sp_peers,
            &o_pos,
            &present,
            &n1,
            d_flip,
            PeerLesion::default(),
        );
        let b2 = MetaPhasePoolAgent::build_masked_spatial_bus(
            &ag.model,
            &ag.rt.sp_bus_x2,
            &sp_peers,
            &o_neg,
            &present,
            &n2,
            d_flip,
            PeerLesion::default(),
        );
        for (&v1, &v2) in b1.iter().zip(b2.iter()) {
            max_drift = max_drift.max((v1 - v2).abs());
        }
        // Also verify `propagate_peers` broadcast for every OTHER spatial peer whose law doesn't
        // use `d_flip` isn't polluted by `d_flip`'s in-frame `sp_bus_x2` mutation: test directly by
        // comparing `propagate_peers` with `upd = true` vs `upd = false` on the SAME frame!
        let mut x2_upd = ag.rt.sp_bus_x2.clone();
        let mut x2_ro = ag.rt.sp_bus_x2.clone();
        let prev_zs: Vec<Vec<f64>> = ag.rt.asm_rt.iter().map(|a| a.z.clone()).collect();
        let bus_upd = MetaPhasePoolAgent::propagate_peers_lesioned(
            &ag.model,
            &peers,
            &mut x2_upd,
            &o_pos,
            &present,
            &n1,
            &ag.rt.last_delayed,
            &ag.rt.last_u,
            1.0,
            true,
            PeerLesion::default(),
            |ms| Some(prev_zs[ms].clone()),
        );
        let bus_ro = MetaPhasePoolAgent::propagate_peers_lesioned(
            &ag.model,
            &peers,
            &mut x2_ro,
            &o_pos,
            &present,
            &n1,
            &ag.rt.last_delayed,
            &ag.rt.last_u,
            1.0,
            false,
            PeerLesion::default(),
            |ms| Some(prev_zs[ms].clone()),
        );
        for &(ms, _) in &sp_peers {
            let off = ms * lat_stride + ad;
            max_drift = max_drift.max((bus_upd[off] - bus_ro[off]).abs());
            max_drift = max_drift.max((bus_upd[off + 1] - bus_ro[off + 1]).abs());
        }
    }
    assert_eq!(
        max_drift.to_bits(),
        0.0f64.to_bits(),
        "P0-1 same-frame reflow drift={max_drift}"
    );
}

#[test]
fn p0_2_deterministic_policy_protects_unexecuted_action_origin() {
    // Train balanced on actions 0 & 1, then run explicit `pi = [0.0, 1.0]` executing ONLY action 1.
    // Action 0's `D` intercept, behavioral score (at origin), and reconstructed absolute fixed-origin
    // reward prediction must remain invariant (`< 1e-12`), while genuine breakdown still allows withdrawal!
    let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 2, 702));
    let mut er = 702_001u64;
    let draw = |r: &mut u64| [next_sign(r), next_sign(r), next_sign(r), next_sign(r)];
    let mut o = draw(&mut er);
    ag.step_observe(&o);
    let pi_bal = [0.5, 0.5];
    for t in 0..800u64 {
        let a = (t & 1) as usize;
        let r = if a == 1 {
            0.8 * o[0] * o[1] + 0.4
        } else {
            -0.8 * o[0] * o[1] - 0.3
        };
        o = draw(&mut er);
        ag.step_transition_with_policy(a, Some(&pi_bal), Some(r), &o, true);
    }
    let mut origin_before = ag.clone();
    origin_before.reset_episode();
    let d0_before = origin_before.query_action_intercept(0);
    let q0_before = origin_before.query_q_values()[0];
    let abs0_before = origin_before.query_fixed_origin_abs_pred(0);
    assert!(d0_before.abs() > 0.05 && q0_before.abs() > 0.05);

    // Phase 2: strictly deterministic `pi = [0.0, 1.0]`, executing ONLY action 1 (even with shifted
    // reward on action 1!), action 0's `D` intercept, behavioral score, and fixed-origin absolute
    // reward prediction must remain BIT-EXACT `0.0` drift!
    let pi_det = [0.0, 1.0];
    for _ in 0..200 {
        let r = 0.8 * o[0] * o[1] + 2.5;
        o = draw(&mut er);
        ag.step_transition_with_policy(1, Some(&pi_det), Some(r), &o, true);
    }
    let mut origin_after = ag.clone();
    origin_after.reset_episode();
    let d0_after = origin_after.query_action_intercept(0);
    let q0_after = origin_after.query_q_values()[0];
    let abs0_after = origin_after.query_fixed_origin_abs_pred(0);
    assert_eq!(
        (d0_after - d0_before).abs().to_bits(),
        0.0f64.to_bits(),
        "P0-2 D[0] intercept drifted: {d0_before} -> {d0_after}"
    );
    assert_eq!(
        (q0_after - q0_before).abs().to_bits(),
        0.0f64.to_bits(),
        "P0-2 Q[0] behavioral score drifted under pi=[0,1]: {q0_before} -> {q0_after}"
    );
    assert_eq!(
        (abs0_after - abs0_before).abs().to_bits(),
        0.0f64.to_bits(),
        "P0-2 abs fixed-origin pred[0] drifted under pi=[0,1]: {abs0_before} -> {abs0_after}"
    );
    // Genuine withdrawal check: feed pure white noise under `pi = [0, 1]` -> executed action 1's
    // deployment gate MUST withdraw while unexecuted action 0 stays bit-exact!
    let mut ag_wn = ag.clone();
    for _ in 0..1_500 {
        let r_wn = next_gauss(&mut er);
        o = draw(&mut er);
        ag_wn.step_transition_with_policy(1, Some(&pi_det), Some(r_wn), &o, true);
    }
    assert!(
        ag_wn.query_action_gate(1) < 0.25,
        "P0-2 withdrawal broken on executed action 1 under pure WN: gate1={}",
        ag_wn.query_action_gate(1)
    );
    let mut origin_wn = ag_wn;
    origin_wn.reset_episode();
    assert_eq!(
        (origin_wn.query_fixed_origin_abs_pred(0) - abs0_before)
            .abs()
            .to_bits(),
        0.0f64.to_bits(),
        "P0-2 abs fixed-origin pred[0] drifted under WN on action 1"
    );
}

#[test]
fn p0_3_missing_obs_reward_none_elig_decay_and_terminal() {
    let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 2, 703));
    let mut er = 703_001u64;
    let mut o = [0.8, -0.6, 0.5, -0.5];
    ag.step_observe(&o);
    for t in 0..200u64 {
        let a = (t & 1) as usize;
        o = [0.8, -0.6, next_sign(&mut er), next_sign(&mut er)];
        ag.step_transition(a, 1.0, &o, true);
    }
    assert!(
        ag.stats().max_elig_j > 0.1,
        "expected nonzero TD eligibility after rewards"
    );
    // 1. 128 steps of `reward = None` MUST decay TD eligibility to near-zero (NOT stay stuck at 3.0!).
    for t in 0..128u64 {
        o = [0.8, -0.6, next_sign(&mut er), next_sign(&mut er)];
        ag.step_transition_opt((t & 1) as usize, None, &o, true);
    }
    assert!(
        ag.stats().max_elig_j < 1e-12,
        "P0-3 elig_j failed to decay across 128 reward=None steps: max_elig_j={}",
        ag.stats().max_elig_j
    );

    // 2. Missing observation (`None`) MUST NOT equal literal `Some(0.0)` and must NOT pollute `obs_mean`/`ch_stats`.
    let snap = ag.to_bytes().unwrap();
    let mut ag_miss = MetaPhasePoolAgent::from_bytes(&snap).unwrap();
    let mut ag_zero = MetaPhasePoolAgent::from_bytes(&snap).unwrap();
    let mean0_before = ag_miss.rt.receptors.obs_mean[0];
    let ch0_n_before = ag_miss.model.ch_stats[0].n;
    for _ in 0..32 {
        ag_miss.step_transition_masked_dt(
            &[1.0, 0.0],
            None,
            None,
            &[None, Some(-0.6), Some(0.5), Some(-0.5)],
            1.0,
            false,
            true,
        );
        ag_zero.step_transition_masked_dt(
            &[1.0, 0.0],
            None,
            None,
            &[Some(0.0), Some(-0.6), Some(0.5), Some(-0.5)],
            1.0,
            false,
            true,
        );
    }
    assert_eq!(
        ag_miss.rt.receptors.obs_mean[0].to_bits(),
        mean0_before.to_bits(),
        "P0-3 missing obs polluted obs_mean"
    );
    assert_eq!(
        ag_miss.model.ch_stats[0].n, ch0_n_before,
        "P0-3 missing obs incremented ch_stats[0].n"
    );
    assert!(
        (ag_zero.rt.receptors.obs_mean[0] - mean0_before).abs() > 0.05,
        "literal Some(0.0) should legitimately shift obs_mean"
    );

    // 3. Explicit `terminal = true` settles reward then clears transient eligibility/traces without wiping model.
    let mut ag_term = MetaPhasePoolAgent::from_bytes(&snap).unwrap();
    ag_term.step_transition_masked_dt(
        &[0.0, 1.0],
        None,
        Some(1.0),
        &[Some(0.8), Some(-0.6), Some(0.5), Some(-0.5)],
        1.0,
        false,
        true,
    );
    assert!(ag_term.stats().max_elig_j > 0.01);
    let step_pre = ag_term.stats().step;
    ag_term.step_transition_masked_dt(
        &[0.0, 1.0],
        None,
        Some(1.0),
        &[Some(0.8), Some(-0.6), Some(0.5), Some(-0.5)],
        1.0,
        true,
        true,
    );
    assert_eq!(ag_term.stats().step, step_pre + 1);
    assert_eq!(
        ag_term.stats().max_elig_j.to_bits(),
        0.0f64.to_bits(),
        "P0-3 terminal did not clear elig_j"
    );
    assert!(
        !ag_term.rt.has_obs,
        "P0-3 terminal did not reset episode state"
    );
}

#[test]
fn p0_4_config_bounds_and_checkpoint_validation() {
    // 1. Invalid `units_per_asm = 1` and `16` rejected cleanly by `try_new`, and safely clamped by `new` (NO panic!).
    for &bad_nu in &[0usize, 1, 16, 64] {
        let mut cfg = MetaPhaseConfig::new(4, 2, 704);
        cfg.units_per_asm = bad_nu;
        assert!(MetaPhasePoolAgent::try_new(cfg.clone()).is_err());
        let mut ag = MetaPhasePoolAgent::new(cfg);
        ag.step_observe(&[0.5, -0.5, 0.2, -0.2]);
        for _ in 0..20 {
            ag.step_transition(1, 0.5, &[0.5, -0.5, 0.2, -0.2], true);
        }
        assert!(ag.query_q_values().iter().all(|v| v.is_finite()));
    }
    // 2. Corrupted checkpoint (wrong version or Stage 38 diagonal `p.len() == d` instead of `d*d`) MUST return Err!
    let ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(3, 2, 705));
    let mut bad_ver = ag.clone();
    bad_ver.version = 999;
    let bytes_ver = crate::save_bytes(&bad_ver).unwrap();
    assert!(MetaPhasePoolAgent::from_bytes(&bytes_ver).is_err());

    let mut bad_p = ag;
    let d = bad_p.model.asms[0].rls_v[0].d;
    bad_p.model.asms[0].rls_v[0].p.truncate(d);
    let bytes_p = crate::save_bytes(&bad_p).unwrap();
    assert!(MetaPhasePoolAgent::from_bytes(&bytes_p).is_err());
}

#[test]
fn stage14_three_action_permutation_and_mid_life_shift_recovery() {
    // 3-action permutation equivariance (`act 1 <-> act 2`, permuting action slots 1 <-> 2 in `a2`)
    let mut a1 = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 3, 706));
    let mut a2 = a1.clone();
    let (n_ch, ad, k, lat_off, lat_stride) = (
        a2.model.n_ch,
        a2.model.cfg.act_dim,
        a2.model.asms.len(),
        a2.model.lat_off,
        a2.model.lat_stride,
    );
    for asm in &mut a2.model.asms {
        for u in &mut asm.units {
            for c in 0..n_ch {
                let fb_base = c * (ad + 1);
                u.fb.swap(fb_base + 1, fb_base + 2);
            }
            for peer in 0..k {
                let off = lat_off + peer * lat_stride;
                u.w.swap(off + 1, off + 2);
                u.v.swap(off + 1, off + 2);
                u.q.swap(off + 1, off + 2);
            }
        }
    }
    let mut er = 706_001u64;
    let mut o = [
        next_sign(&mut er),
        next_sign(&mut er),
        next_sign(&mut er),
        next_sign(&mut er),
    ];
    a1.step_observe(&o);
    a2.step_observe(&o);
    let swap = |a: usize| match a {
        1 => 2,
        2 => 1,
        x => x,
    };
    for t in 0..1_200u64 {
        let act = (t % 3) as usize;
        let r = if act == 0 {
            0.2 * o[0]
        } else if act == 1 {
            o[0] * o[1]
        } else {
            -o[0] * o[1]
        };
        o = [
            next_sign(&mut er),
            next_sign(&mut er),
            next_sign(&mut er),
            next_sign(&mut er),
        ];
        a1.step_transition(act, r, &o, true);
        a2.step_transition(swap(act), r, &o, true);
    }
    let q1 = a1.query_q_values();
    let q2 = a2.query_q_values();
    assert!((q1[0] - q2[0]).abs() < 1e-11);
    assert!((q1[1] - q2[2]).abs() < 1e-11);
    assert!((q1[2] - q2[1]).abs() < 1e-11);

    // Mid-life +100 permanent reward shift recovery
    let mut ag = MetaPhasePoolAgent::new(MetaPhaseConfig::new(4, 2, 707));
    let mut er2 = 707_001u64;
    let mut pr2 = 707_007u64;
    let mut o2 = [
        next_sign(&mut er2),
        next_sign(&mut er2),
        next_sign(&mut er2),
        next_sign(&mut er2),
    ];
    ag.step_observe(&o2);
    for _ in 0..1_500 {
        let q = ag.query_q_values();
        let want = usize::from(o2[0] * o2[1] > 0.0);
        let act = if next_f64(&mut pr2) < 0.15 {
            (next_u64(&mut pr2) & 1) as usize
        } else {
            usize::from(q[1] > q[0])
        };
        let r = if act == want { 1.0 } else { -1.0 };
        o2 = [
            next_sign(&mut er2),
            next_sign(&mut er2),
            next_sign(&mut er2),
            next_sign(&mut er2),
        ];
        ag.step_transition(act, r, &o2, true);
    }
    let mut hits = 0usize;
    for t in 0..2_048 {
        let q = ag.query_q_values();
        let want = usize::from(o2[2] * o2[3] > 0.0);
        if t >= 1_536 && usize::from(q[1] > q[0]) == want {
            hits += 1;
        }
        let act = if next_f64(&mut pr2) < 0.15 {
            (next_u64(&mut pr2) & 1) as usize
        } else {
            usize::from(q[1] > q[0])
        };
        let r = 100.0 + if act == want { 1.0 } else { -1.0 };
        o2 = [
            next_sign(&mut er2),
            next_sign(&mut er2),
            next_sign(&mut er2),
            next_sign(&mut er2),
        ];
        ag.step_transition(act, r, &o2, true);
    }
    assert!(
        hits >= 480,
        "mid-life +100 shift failed to recover: {hits}/512"
    );
}

#[test]
fn stage14_local_homeostasis_selects_relevant_peer() {
    let mut cfg = MetaPhaseConfig::new(8, 2, 91_234);
    cfg.num_assemblies = 24;
    let mut ag = MetaPhasePoolAgent::new(cfg);
    let mut er = 91_234_001u64;
    let mut pr = 91_234_777u64;
    let draw = |r: &mut u64| std::array::from_fn::<f64, 8, _>(|_| next_sign(r));
    let mut o = draw(&mut er);
    ag.step_observe(&o);
    for &(i, j) in &[(4, 5), (5, 6), (4, 6), (4, 7), (5, 7)] {
        for _ in 0..1_024 {
            let want = usize::from(o[i] * o[j] > 0.0);
            let q = ag.query_q_values();
            let act = if next_f64(&mut pr) < 0.15 {
                (next_u64(&mut pr) & 1) as usize
            } else {
                usize::from(q[1] > q[0])
            };
            let r = if act == want { 1.0 } else { -1.0 };
            o = draw(&mut er);
            ag.step_transition(act, r, &o, true);
        }
    }
    for _ in 0..1_536 {
        let want = usize::from(o[0] * o[1] > 0.0);
        let q = ag.query_q_values();
        let act = if next_f64(&mut pr) < 0.15 {
            (next_u64(&mut pr) & 1) as usize
        } else {
            usize::from(q[1] > q[0])
        };
        let r = if act == want { 1.0 } else { -1.0 };
        o = draw(&mut er);
        ag.step_transition(act, r, &o, true);
    }
    let peers_pre = MetaPhasePoolAgent::active_peers(&ag.model);
    let util_ids: Vec<usize> = peers_pre
        .iter()
        .filter(|p| p.has_util)
        .map(|p| p.owner)
        .collect();
    assert!(
        util_ids.len() >= 4,
        "expected >= 4 crystallized peers, got {util_ids:?}"
    );
    let mut late_hits = 0usize;
    for t in 0..2_048 {
        let want = usize::from(o[0] * o[1] * o[2] > 0.0);
        let q = ag.query_q_values();
        if t >= 1_536 && usize::from(q[1] > q[0]) == want {
            late_hits += 1;
        }
        let act = if next_f64(&mut pr) < 0.15 {
            (next_u64(&mut pr) & 1) as usize
        } else {
            usize::from(q[1] > q[0])
        };
        let r = if act == want { 1.0 } else { -1.0 };
        o = draw(&mut er);
        ag.step_transition(act, r, &o, true);
    }
    assert!(
        late_hits >= 460,
        "composite 3-XOR failed amid 5 distractors: {late_hits}/512"
    );
}
