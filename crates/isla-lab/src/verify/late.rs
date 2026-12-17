//! Late-stage hard architectural invariant checks (Stages 8.2–11.2).

use isla_core::expr::next_u32;
use isla_core::relation::affine::RlsAffine;
use isla_core::{
    GeoPredKind, HypId, LearningValueProbe, MetaRegulator, ModeGraph, ModeRule, Perm, PurposeAgent,
    PurposeConfig, PurposeSource, RelationAgent, RelationConfig, StateInput, StateMode,
    ThinkPolicy, TransKey, load_bytes, save_bytes,
};

pub(super) fn check_stage8_2_reversibility() -> bool {
    let mut rng = 9280u64;
    let unif = |r: &mut u64, lo: f64, hi: f64| -> f64 {
        lo + (f64::from(next_u32(r)) / f64::from(u32::MAX)) * (hi - lo)
    };

    // 1. Unified pure-classification reversibility + frozen-definition preservation + read-only parity.
    let mut ag_cls = RelationAgent::new(RelationConfig::binary(2, 0, 0, 9281));
    for _ in 0..1000 {
        let x = [unif(&mut rng, -5.0, 5.0), unif(&mut rng, -5.0, 5.0)];
        let _ = ag_cls.observe(&x, &[], None, None, Some(&[f64::from(x[0] > 0.0)]), true);
    }
    let c0_id = ag_cls.active_concept_of_mode(0);
    let c0_bytes = c0_id.and_then(|id| {
        ag_cls
            .export_concepts()
            .into_iter()
            .find(|p| p.id == id)
            .map(|p| save_bytes(&p).unwrap())
    });
    for _ in 0..500 {
        let x = [unif(&mut rng, -5.0, 5.0), unif(&mut rng, -5.0, 5.0)];
        let _ = ag_cls.observe(&x, &[], None, None, Some(&[f64::from(x[0] <= 0.0)]), true);
    }
    let m_snap = ag_cls.model_bytes().unwrap();
    let qp = ag_cls.query(&[-3.0, 0.0], &[], None, None);
    let fp = ag_cls.clone().step_frozen(&[-3.0, 0.0], &[], None, None);
    let c0_after = c0_id.and_then(|id| {
        ag_cls
            .export_concepts()
            .into_iter()
            .find(|p| p.id == id)
            .map(|p| save_bytes(&p).unwrap())
    });
    if c0_id.is_none()
        || c0_bytes != c0_after
        || qp != fp
        || qp.values[0] <= 0.80
        || m_snap != ag_cls.model_bytes().unwrap()
    {
        println!("  [FAIL] Stage 8.2 pure-cls reversal / frozen-D invariance failed");
        return false;
    }

    // 2. Per-action continuous affine isolation: flipping action 0 must NOT wipe action 1.
    let mut ag_act = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_latch: false,
        ..RelationConfig::continuous(1, 0, 2, 1, 9282)
    });
    for i in 0..400usize {
        let a = (i & 1) as u16;
        let x = unif(&mut rng, -4.0, 4.0);
        let y = if a == 0 { x } else { 2.0 * x };
        let _ = ag_act.observe(&[x], &[], None, Some(a), Some(&[y]), true);
    }
    let a1_before = ag_act.mode_action_affine_updates(0, Some(1));
    for _ in 0..200 {
        let x = unif(&mut rng, -4.0, 4.0);
        let _ = ag_act.observe(&[x], &[], None, Some(0), Some(&[-x]), true);
    }
    let a1_after = ag_act.mode_action_affine_updates(0, Some(1));
    let p1 = ag_act.query(&[1.0], &[], None, Some(1));
    let p0 = ag_act.query(&[1.0], &[], None, Some(0));
    if a1_after != a1_before
        || p1.perm != Perm::Predict
        || (p1.values[0] - 2.0).abs() > 0.05
        || (p0.values[0] + 1.0).abs() > 0.15
    {
        println!("  [FAIL] Stage 8.2 per-action continuous isolation violated");
        return false;
    }

    // 3. RlsAffine::drop_col exact Schur-complement precision + finite-capacity latch archival & reactivation.
    let mut rls_full = RlsAffine::new(3, 1, 0.05);
    let mut rls_sub = RlsAffine::new(2, 1, 0.05);
    for _ in 0..80 {
        let z0 = unif(&mut rng, -3.0, 3.0);
        let z1 = unif(&mut rng, -3.0, 3.0);
        let z2 = unif(&mut rng, -3.0, 3.0);
        let y = 1.5 * z0 - 2.0 * z2 + 0.4 + unif(&mut rng, -0.05, 0.05);
        rls_full.update(&[z0, z1, z2], &[y]);
        rls_sub.update(&[z0, z2], &[y]);
    }
    let dropped = rls_full.drop_col(1);
    let schur_err = (dropped.predict(&[2.0, -1.5])[0] - rls_sub.predict(&[2.0, -1.5])[0]).abs();
    if schur_err > 1e-10 {
        println!("  [FAIL] Stage 8.2 RlsAffine::drop_col Schur error too large ({schur_err:.3e})");
        return false;
    }
    let mut ag_l = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(5, 1, 0, 1, 9283)
    });
    let mut dim0_id = None;
    for (ph, &dim) in [0usize, 1, 2, 3, 4, 0].iter().enumerate() {
        for _ in 0..500 {
            ag_l.reset_episode();
            let cue: Vec<f64> = (0..5).map(|_| unif(&mut rng, -5.0, 5.0)).collect();
            let _ = ag_l.observe(&cue, &[1], None, None, None, true);
            let n1: Vec<f64> = (0..5).map(|_| unif(&mut rng, -5.0, 5.0)).collect();
            let _ = ag_l.observe(&n1, &[0], None, None, None, true);
            let qx: Vec<f64> = (0..5).map(|_| unif(&mut rng, -5.0, 5.0)).collect();
            let _ = ag_l.observe(&qx, &[0], None, None, Some(&[cue[dim]]), true);
        }
        if ph == 0 {
            dim0_id = ag_l.active_latch_ids().first().copied();
        }
        if ag_l.latched_slots() > 4 {
            println!("  [FAIL] Stage 8.2 latch capacity exceeded");
            return false;
        }
    }
    if ag_l.dormant_latches() == 0
        || ag_l.telemetry().latch_reactivations == 0
        || !dim0_id.is_some_and(|id| ag_l.active_latch_ids().contains(&id))
    {
        println!("  [FAIL] Stage 8.2 latch archival / reactivation contract failed");
        return false;
    }

    // 4. Reversible coalition minority unilateral exit (15% minority).
    let g_ctx = ModeGraph(vec![
        ModeRule {
            key: TransKey::Disc(0),
            next0: 0,
            next1: 1,
        },
        ModeRule {
            key: TransKey::Disc(0),
            next0: 0,
            next1: 1,
        },
    ]);
    let mut ag_m = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_latch: false,
        enable_geo_predicates: false,
        ..RelationConfig::binary(0, 1, 2, 9284)
    })
    .fork_with_mode_graph(g_ctx);
    for _ in 0..320 {
        let q = u8::from((next_u32(&mut rng) % 100) < 15);
        let a = (next_u32(&mut rng) & 1) as u16;
        let _ = ag_m.observe(&[], &[q], None, Some(a), Some(&[f64::from(a == 0)]), true);
        if ag_m.coalition_count() >= 1 {
            break;
        }
    }
    let joined = ag_m.coalition_count() >= 1;
    for _ in 0..600 {
        let q = u8::from((next_u32(&mut rng) % 100) < 15);
        let a = (next_u32(&mut rng) & 1) as u16;
        let prefer = u16::from(q == 1);
        let r = f64::from(unif(&mut rng, 0.0, 1.0) < if a == prefer { 0.85 } else { 0.15 });
        let _ = ag_m.observe(&[], &[q], None, Some(a), Some(&[r]), true);
    }
    if !joined
        || ag_m.n_modes() != 2
        || ag_m.stats().coalition_exits == 0
        || ag_m.query_action(&[], &[0], None) != Some(0)
        || ag_m.query_action(&[], &[1], None) != Some(1)
    {
        println!(
            "  [FAIL] Stage 8.2 reversible coalition minority exit failed (joined={joined} modes={} exits={} qa0={:?} qa1={:?})",
            ag_m.n_modes(),
            ag_m.stats().coalition_exits,
            ag_m.query_action(&[], &[0], None),
            ag_m.query_action(&[], &[1], None),
        );
        return false;
    }

    // 5. PlanGate fast veto, wrong-prep counterfactual safety, and passive-triggered reactivation.
    let g_key = ModeGraph(vec![
        ModeRule {
            key: TransKey::PrevAct(0),
            next0: 0,
            next1: 1,
        },
        ModeRule {
            key: TransKey::PrevAct(1),
            next0: 1,
            next1: 0,
        },
    ]);
    let mut ag_p = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_latch: false,
        enable_geo_predicates: false,
        enable_bisim: false,
        ..RelationConfig::binary(0, 0, 3, 9286)
    })
    .fork_with_mode_graph(g_key);
    let run_plan_ep = |a: &mut RelationAgent, ok_plan: bool, exp_pct: u32| {
        a.reset_episode();
        let mut s = 0u8;
        let (mut pa, mut pr) = (None, 0.0);
        for _ in 0..4 {
            let act = a.step_control(&[], &[], pa, pr, exp_pct, true);
            if s == 0 && act == 0 {
                s = 1;
                pr = 0.0;
            } else if s == 1 && act == 1 {
                s = 0;
                pr = f64::from(ok_plan);
            } else {
                pr = 0.0;
            }
            pa = Some(act);
        }
        let _ = a.step_control(&[], &[], pa, pr, exp_pct, true);
    };
    for _ in 0..220 {
        run_plan_ep(&mut ag_p, true, 30);
    }
    for _ in 0..16 {
        run_plan_ep(&mut ag_p, false, 0);
    }
    let vetoed_after_break = ag_p.plan_gate_vetoed(0, 1);
    // Counterfactual wrong-prep (prep=2 -> goal=1) never re-enables vetoed (0 -> 1).
    let mut cf_p = ag_p.clone();
    for _ in 0..12 {
        cf_p.reset_episode();
        let _ = cf_p.observe(&[], &[], None, Some(2), Some(&[0.0]), true);
        let _ = cf_p.observe(&[], &[], Some(2), Some(1), Some(&[1.0]), true);
    }
    let cf_stayed_vetoed = cf_p.plan_gate_vetoed(0, 1);
    for _ in 0..450 {
        run_plan_ep(&mut ag_p, true, 40);
    }
    let mut pf = ag_p.clone();
    pf.reset_runtime();
    let f0 = pf.select_action_frozen(&[], &[], None);
    let f1 = pf.select_action_frozen(&[], &[], f0);
    if !vetoed_after_break
        || !cf_stayed_vetoed
        || ag_p.plan_gate_vetoed(0, 1)
        || ag_p.stats().plan_reactivations == 0
        || f0 != Some(0)
        || f1 != Some(1)
    {
        println!(
            "  [FAIL] Stage 8.2 PlanGate veto/re-entry failed (veto={vetoed_after_break} cf={cf_stayed_vetoed} still_veto={} react={} f=({f0:?},{f1:?}))",
            ag_p.plan_gate_vetoed(0, 1),
            ag_p.stats().plan_reactivations
        );
        return false;
    }

    // 6. LearningValueProbe::structural exact zero identity bias on a mature agent.
    let g_tog = ModeGraph(vec![
        ModeRule {
            key: TransKey::Disc(0),
            next0: 0,
            next1: 1,
        },
        ModeRule {
            key: TransKey::Disc(0),
            next0: 1,
            next1: 0,
        },
    ]);
    let mut mature = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_latch: false,
        enable_bisim: false,
        ..RelationConfig::binary(1, 1, 2, 9285)
    })
    .fork_with_mode_graph(g_tog);
    let mut q = 0u8;
    for _ in 0..400 {
        let tog = (next_u32(&mut rng) & 1) as u8;
        q ^= tog;
        let x = unif(&mut rng, -5.0, 5.0);
        let a = (next_u32(&mut rng) & 1) as u16;
        let r = f64::from(a == u16::from((x > 0.0) ^ (q == 1)));
        let _ = mature.observe(&[x], &[tog], None, Some(a), Some(&[r]), true);
    }
    let same = mature.mode_graph().clone();
    let mut ps = LearningValueProbe::structural(&mature, same.clone());
    let mut pn = LearningValueProbe::net_adoption(&mature, same);
    for _ in 0..64 {
        let tog = (next_u32(&mut rng) & 1) as u8;
        q ^= tog;
        let x = unif(&mut rng, -5.0, 5.0);
        let a = (next_u32(&mut rng) & 1) as u16;
        let r = f64::from(a == u16::from((x > 0.0) ^ (q == 1)));
        ps.observe_reward(&[x], &[tog], None, Some(a), r);
        pn.observe_reward(&[x], &[tog], None, Some(a), r);
    }
    let ss = ps.summary();
    let sn = pn.summary();
    if ss.horizon_gain[0].is_none_or(|v| v.abs() > 1e-12)
        || ss.with_evals != ss.without_evals
        || sn.horizon_gain[0].is_none_or(|v| v >= -0.05)
    {
        println!("  [FAIL] Stage 8.2 LearningValueProbe structural/net decomposition failed");
        return false;
    }

    println!(
        "  [PASS] Stage 8.2 reversible lifecycle (pure-cls / per-action affine / latch archival / coalition exit / unbiased V_struct)"
    );
    true
}

pub(super) fn check_stage9_budget_and_recurrence() -> bool {
    let mut rng = 9180u64;
    let unif = |r: &mut u64, lo: f64, hi: f64| -> f64 {
        lo + (f64::from(next_u32(r)) / f64::from(u32::MAX)) * (hi - lo)
    };

    // 1. Binary per-action `bin_cont` isolation: flipping action 0 must NOT wipe action 1.
    let mut ag_b = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_geo_predicates: false,
        enable_latch: false,
        ..RelationConfig::binary(1, 0, 2, 9181)
    });
    for i in 0..512usize {
        let a = (i & 1) as u16;
        let x = unif(&mut rng, -4.0, 4.0);
        let _ = ag_b.observe(&[x], &[], None, Some(a), Some(&[f64::from(x > 0.0)]), true);
    }
    let a1_before = ag_b.mode_action_affine_updates(0, Some(1));
    for _ in 0..256 {
        let x = unif(&mut rng, -4.0, 4.0);
        let _ = ag_b.observe(&[x], &[], None, Some(0), Some(&[f64::from(x <= 0.0)]), true);
    }
    let a1_after = ag_b.mode_action_affine_updates(0, Some(1));
    let p1_pos = ag_b.query(&[3.0], &[], None, Some(1));
    let p0_neg = ag_b.query(&[-3.0], &[], None, Some(0));
    if a1_before != 256
        || a1_after != a1_before
        || p1_pos.perm != Perm::Predict
        || p1_pos.values[0] < 0.75
        || p0_neg.perm != Perm::Predict
        || p0_neg.values[0] < 0.75
    {
        println!(
            "  [FAIL] Stage 9 binary per-action bin_cont isolation failed (cnt={a1_before}->{a1_after} p1={:.3}/{:?} p0={:.3}/{:?})",
            p1_pos.values[0], p1_pos.perm, p0_neg.values[0], p0_neg.perm
        );
        return false;
    }

    // 2. Exact capacity-replacement validation (`deploy == validate`): reject k=0.75, accept k=2.0.
    let mut base = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(5, 1, 0, 1, 9182)
    });
    for _ in 0..1000 {
        base.reset_episode();
        let c: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let _ = base.observe(&c, &[1], None, None, None, true);
        let n1: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let _ = base.observe(&n1, &[0], None, None, None, true);
        let qx: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let _ = base.observe(
            &qx,
            &[0],
            None,
            None,
            Some(&[c[0] + c[1] + c[2] + c[3]]),
            true,
        );
    }
    let pre_ids = base.active_latch_ids();
    let mut b075 = base.clone();
    let mut b200 = base.clone();
    for _ in 0..600 {
        b075.reset_episode();
        b200.reset_episode();
        let c: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let _ = b075.observe(&c, &[1], None, None, None, true);
        let _ = b200.observe(&c, &[1], None, None, None, true);
        let n1: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let _ = b075.observe(&n1, &[0], None, None, None, true);
        let _ = b200.observe(&n1, &[0], None, None, None, true);
        let qx: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let s4 = c[0] + c[1] + c[2] + c[3];
        let _ = b075.observe(&qx, &[0], None, None, Some(&[s4 + 0.75 * c[4]]), true);
        let _ = b200.observe(&qx, &[0], None, None, Some(&[s4 + 2.0 * c[4]]), true);
    }
    if pre_ids.len() != 4
        || b075.active_latch_ids() != pre_ids
        || b200.active_latch_ids() == pre_ids
    {
        println!(
            "  [FAIL] Stage 9 exact capacity-replacement monotonicity failed (pre={pre_ids:?} k075={:?} k200={:?})",
            b075.active_latch_ids(),
            b200.active_latch_ids()
        );
        return false;
    }

    // 3. Compositional recurrent state node (`a - b`) read-only `query == step_frozen` & `model_bytes()` parity.
    let mut ag_c = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(2, 1, 0, 1, 9183)
    });
    for _ in 0..600 {
        ag_c.reset_episode();
        let a_v = unif(&mut rng, -4.0, 4.0);
        let b_v = unif(&mut rng, -4.0, 4.0);
        let _ = ag_c.observe(&[a_v, 0.0], &[1], None, None, None, true);
        let _ = ag_c.observe(&[0.0, 0.0], &[0], None, None, None, true);
        let _ = ag_c.observe(&[b_v, 0.0], &[1], None, None, None, true);
        let _ = ag_c.observe(&[0.0, 0.0], &[0], None, None, Some(&[a_v - b_v]), true);
    }
    let m_snap = ag_c.model_bytes().unwrap();
    let mut f1 = ag_c.clone();
    f1.reset_runtime();
    let _ = f1.step_frozen(&[3.0, 0.0], &[1], None, None);
    let _ = f1.step_frozen(&[0.0, 0.0], &[0], None, None);
    let _ = f1.step_frozen(&[-1.5, 0.0], &[1], None, None);
    let qp = f1.query(&[0.0, 0.0], &[0], None, None);
    let fp = f1.clone().step_frozen(&[0.0, 0.0], &[0], None, None);
    if qp != fp
        || (qp.values[0] - 4.5).abs() > 0.05
        || m_snap != ag_c.model_bytes().unwrap()
        || f1.model_bytes().unwrap() != m_snap
    {
        println!(
            "  [FAIL] Stage 9 compositional recurrent read-only parity failed (pred={:.4}, expected=4.5)",
            qp.values[0]
        );
        return false;
    }

    println!(
        "  [PASS] Stage 9 budget & recurrence (binary per-action isolation / exact k=0.75 vs 2.0 swap / compositional query==frozen parity)"
    );
    true
}

/// Stage 9.1 hard invariants (disjoint dev seeds `9080..=9089`):
/// 1. Hard `PrevState` dependency closure under full-capacity replacement across all 4 channels;
/// 2. Compound `Perm::Think` shadow isolation (zero premature authority before promotion) +
///    bit-exact `query == step_frozen` / `model_bytes()` parity across depth-2 compound promotion;
/// 3. Dormant constructive reactivation preserving exact original `HypId` + checkpoint parity;
/// 4. Exact `k = 0.75` zero false swap with compound `Think` enabled.
pub(super) fn check_stage9_1_compound_and_deps() -> bool {
    let mut rng = 9080u64;
    let unif = |r: &mut u64, lo: f64, hi: f64| -> f64 {
        lo + (f64::from(next_u32(r)) / f64::from(u32::MAX)) * (hi - lo)
    };

    // 1. Full-capacity 4-slot base -> PrevState swap on all 4 channels with zero dependency breakage.
    let mut base = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(5, 1, 0, 1, 9081)
    });
    for _ in 0..1000 {
        base.reset_episode();
        let c: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let _ = base.observe(&c, &[1], None, None, None, true);
        let n1: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let _ = base.observe(&n1, &[0], None, None, None, true);
        let qx: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let _ = base.observe(
            &qx,
            &[0],
            None,
            None,
            Some(&[c[0] + c[1] + c[2] + c[3]]),
            true,
        );
    }
    if base.latched_slots() != 4 || !base.active_state_deps_valid() {
        println!(
            "  [FAIL] Stage 9.1 base failed to fill 4 valid slots (slots={})",
            base.latched_slots()
        );
        return false;
    }
    for ch in 0..4usize {
        let mut ag = base.clone();
        let mut r = 9082u64 ^ ((ch as u64 + 1) * 19);
        let mut saw_prev = false;
        for _ in 0..400 {
            ag.reset_episode();
            let n = 2 + (next_u32(&mut r) as usize % 4);
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                let c: Vec<f64> = (0..5).map(|_| unif(&mut r, -4.0, 4.0)).collect();
                vals.push(c[ch]);
                let _ = ag.observe(&c, &[1], None, None, None, true);
                let no: Vec<f64> = (0..5).map(|_| unif(&mut r, -4.0, 4.0)).collect();
                let _ = ag.observe(&no, &[0], None, None, None, true);
            }
            let qx: Vec<f64> = (0..5).map(|_| unif(&mut r, -4.0, 4.0)).collect();
            let _ = ag.observe(
                &qx,
                &[0],
                None,
                None,
                Some(&[vals[n - 2] - vals[n - 1]]),
                true,
            );
            if !ag.active_state_deps_valid() {
                println!("  [FAIL] Stage 9.1 PrevState dependency broken on ch={ch}");
                return false;
            }
            if !saw_prev
                && ag
                    .active_state_specs()
                    .iter()
                    .any(|(_, s)| matches!(s.input, StateInput::PrevState(_)))
            {
                saw_prev = true;
                let mut f = ag.clone();
                f.reset_runtime();
                let mut c1 = [0.0; 5];
                let mut c2 = [0.0; 5];
                c1[ch] = 3.0;
                c2[ch] = -1.5;
                let _ = f.step_frozen(&c1, &[1], None, None);
                let _ = f.step_frozen(&[0.0; 5], &[0], None, None);
                let _ = f.step_frozen(&c2, &[1], None, None);
                let pred = f.step_frozen(&[0.0; 5], &[0], None, None).values[0];
                if (pred - 4.5).abs() > 0.1 {
                    println!(
                        "  [FAIL] Stage 9.1 immediate post-PrevState prediction damaged on ch={ch} (pred={pred:.4}, expected=4.5)"
                    );
                    return false;
                }
            }
        }
        if !saw_prev {
            println!("  [FAIL] Stage 9.1 ch={ch} did not promote PrevState within 400 eps");
            return false;
        }
    }

    // 2. Compound `Perm::Think` shadow isolation before promotion + bit-exact parity after promotion.
    let mut ag_comp = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(2, 2, 0, 1, 9085)
    });
    for ep in 0..1400usize {
        ag_comp.reset_episode();
        let n = 3 + (next_u32(&mut rng) as usize % 4);
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            let x = unif(&mut rng, -4.0, 4.0);
            vals.push(x);
            let _ = ag_comp.observe(
                &[x, unif(&mut rng, -4.0, 4.0)],
                &[1, 0],
                None,
                None,
                None,
                true,
            );
            let _ = ag_comp.observe(&[0.0, 0.0], &[0, 1], None, None, None, true);
        }
        let _ = ag_comp.observe(
            &[0.0, 0.0],
            &[0, 0],
            None,
            None,
            Some(&[vals[n - 2] - vals[n - 3]]),
            true,
        );
        if ep == 20 {
            // While shadows are strictly unvalidated (`Perm::Think`), read-only query stays `Think`
            // and never leaks unvalidated compound weights.
            let m_mid = ag_comp.model_bytes().unwrap();
            let q_mid = ag_comp.query(&[1.0, 0.0], &[0, 0], None, None);
            if q_mid.perm != Perm::Think || ag_comp.model_bytes().unwrap() != m_mid {
                println!(
                    "  [FAIL] Stage 9.1 compound Think shadow leaked premature authority ({:?})",
                    q_mid.perm
                );
                return false;
            }
        }
        if !ag_comp.active_state_deps_valid() {
            println!("  [FAIL] Stage 9.1 compound run broke dependency invariant");
            return false;
        }
    }
    let m_comp = ag_comp.model_bytes().unwrap();
    let mut fc = ag_comp.clone();
    fc.reset_runtime();
    for &x in &[1.0, 2.0, -1.0, 3.0, 0.5] {
        let _ = fc.step_frozen(&[x, 0.0], &[1, 0], None, None);
        let _ = fc.step_frozen(&[0.0, 0.0], &[0, 0], None, None);
    }
    // vals[n-2] - vals[n-3] = 3.0 - (-1.0) = 4.0
    let qp = fc.query(&[0.0, 0.0], &[0, 0], None, None);
    let fp = fc.clone().step_frozen(&[0.0, 0.0], &[0, 0], None, None);
    if ag_comp.stats().compound_promotions == 0
        || qp != fp
        || (qp.values[0] - 4.0).abs() > 0.05
        || ag_comp.model_bytes().unwrap() != m_comp
        || fc.model_bytes().unwrap() != m_comp
    {
        println!(
            "  [FAIL] Stage 9.1 compound promotion or read-only parity failed (comp={}, pred={:.4})",
            ag_comp.stats().compound_promotions,
            qp.values[0]
        );
        return false;
    }

    // 3. Constructive dormant reactivation preserves exact original `HypId` + checkpoint parity.
    let mut ag_d = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(5, 1, 0, 1, 9087)
    });
    for _ in 0..400 {
        ag_d.reset_episode();
        let c: Vec<f64> = (0..5).map(|_| unif(&mut rng, -4.0, 4.0)).collect();
        let _ = ag_d.observe(&c, &[1], None, None, None, true);
        let _ = ag_d.observe(&[0.0; 5], &[0], None, None, Some(&[c[0]]), true);
    }
    let orig_id: Option<HypId> = ag_d
        .active_state_specs()
        .into_iter()
        .find(|(_, s)| s.mode == StateMode::Assign && s.input == StateInput::Raw(0))
        .map(|(id, _)| id);
    for _ in 0..1000 {
        ag_d.reset_episode();
        let c: Vec<f64> = (0..5).map(|_| unif(&mut rng, -4.0, 4.0)).collect();
        let _ = ag_d.observe(&c, &[1], None, None, None, true);
        let _ = ag_d.observe(
            &[0.0; 5],
            &[0],
            None,
            None,
            Some(&[c[1] + c[2] + c[3] + c[4]]),
            true,
        );
    }
    let was_dormant = orig_id.is_some()
        && ag_d.dormant_latches() >= 1
        && !ag_d
            .active_state_specs()
            .iter()
            .any(|(_, s)| s.input == StateInput::Raw(0));
    for _ in 0..1400 {
        ag_d.reset_episode();
        let n = 3 + (next_u32(&mut rng) as usize % 4);
        let mut vals = Vec::with_capacity(n);
        for _ in 0..n {
            let c: Vec<f64> = (0..5).map(|_| unif(&mut rng, -4.0, 4.0)).collect();
            vals.push(c[0]);
            let _ = ag_d.observe(&c, &[1], None, None, None, true);
            let _ = ag_d.observe(&[0.0; 5], &[0], None, None, None, true);
        }
        let _ = ag_d.observe(
            &[0.0; 5],
            &[0],
            None,
            None,
            Some(&[vals[n - 2] - vals[n - 3]]),
            true,
        );
        if !ag_d.active_state_deps_valid() {
            println!("  [FAIL] Stage 9.1 dormant constructive run broke dependency invariant");
            return false;
        }
    }
    let ckpt = save_bytes(&ag_d).unwrap();
    let ag_d2: RelationAgent = load_bytes(&ckpt).unwrap();
    if !was_dormant
        || !orig_id.is_some_and(|oid| ag_d.active_latch_ids().contains(&oid))
        || ag_d.stats().dormant_constructive_reactivations == 0
        || save_bytes(&ag_d2).unwrap() != ckpt
    {
        println!(
            "  [FAIL] Stage 9.1 dormant constructive reactivation or checkpoint failed (was_dorm={was_dormant}, react={})",
            ag_d.stats().dormant_constructive_reactivations
        );
        return false;
    }

    // 4. Exact k = 0.75 zero false swap holds with compound Think active.
    let pre_ids = base.active_latch_ids();
    let mut b075 = base.clone();
    for _ in 0..600 {
        b075.reset_episode();
        let c: Vec<f64> = (0..5).map(|_| unif(&mut rng, -1.0, 1.0)).collect();
        let _ = b075.observe(&c, &[1], None, None, None, true);
        let _ = b075.observe(&[0.0; 5], &[0], None, None, None, true);
        let _ = b075.observe(
            &[0.0; 5],
            &[0],
            None,
            None,
            Some(&[c[0] + c[1] + c[2] + c[3] + 0.75 * c[4]]),
            true,
        );
    }
    if b075.active_latch_ids() != pre_ids || !b075.active_state_deps_valid() {
        println!("  [FAIL] Stage 9.1 k=0.75 false swap under compound Think");
        return false;
    }

    println!(
        "  [PASS] Stage 9.1 compound Think & hard deps (0 broken PrevState / Think isolation / dormant HypId constructive reactivation / k=0.75 safe)"
    );
    true
}

/// Check #14 (Stage 10): Second-order metacognition hard contracts (strictly on dev seeds `8980..=8989`):
/// 1. Epistemic boundary: `ThinkPolicy::{ReuseFirst, ExploreFirst}` cannot bypass `PrequentialTest`
///    or promote first-order latches/concepts on pure white noise.
/// 2. Triple contract on `MetaRegulator`: read-only `query_policy`, `query_policy == select_policy_frozen`,
///    `model_bytes()` invariance across frozen calls, and byte-exact `save_bytes`/`load_bytes` continuation.
/// 3. Unpredictable meta-noise silence: 0 false meta-concepts & 0 flips on 50/50 noise (`> 2*MIN_PROPOSE_BUF`),
///    and 100% `Unknown` (`None`) on all-fail noise.
/// 4. Paired-fork tie neutrality & `learn=false` read-only safety.
/// 5. Internal self-monitor purity: `step_frozen` updates runtime self-monitors with zero `model_bytes()` mutation.
pub(super) fn check_stage10_metacognition() -> bool {
    let mut rng = 8980u64;
    let unif = |r: &mut u64, lo: f64, hi: f64| -> f64 {
        lo + (f64::from(next_u32(r)) / f64::from(u32::MAX)) * (hi - lo)
    };

    // 1. First-order white-noise epistemic boundary under BOTH ThinkPolicy values.
    for (idx, pol) in [ThinkPolicy::ReuseFirst, ThinkPolicy::ExploreFirst]
        .into_iter()
        .enumerate()
    {
        let mut ag = RelationAgent::new(RelationConfig {
            enable_modes: false,
            think_policy: pol,
            ..RelationConfig::continuous(4, 2, 0, 1, 8981 + idx as u64)
        });
        for _ in 0..320 {
            ag.reset_episode();
            let c: Vec<f64> = (0..4).map(|_| unif(&mut rng, -2.0, 2.0)).collect();
            let _ = ag.observe(&c, &[1, 0], None, None, None, true);
            let qx: Vec<f64> = (0..4).map(|_| unif(&mut rng, -2.0, 2.0)).collect();
            let y = unif(&mut rng, -2.0, 2.0);
            let _ = ag.observe(&qx, &[0, 0], None, None, Some(&[y]), true);
        }
        if ag.latched_slots() != 0 || !ag.concept_infos().is_empty() {
            println!(
                "  [FAIL] Stage 10 white-noise promotion under {pol:?} (latches={}, concepts={})",
                ag.latched_slots(),
                ag.concept_infos().len()
            );
            return false;
        }
    }

    // 2. MetaRegulator triple contract + checkpoint continuation + learn=false safety.
    let mut meta = MetaRegulator::new(5, 0, 8983);
    for t in 0..220usize {
        let high = (t & 1) == 0;
        let x = [
            1.0,
            1.0,
            0.0,
            if high { 0.45 } else { 0.0 },
            if high { 0.80 } else { 0.20 },
        ];
        let pol = ThinkPolicy::from_action(((t / 2) & 1) as u16);
        let ok =
            (high && pol == ThinkPolicy::ReuseFirst) || (!high && pol == ThinkPolicy::ExploreFirst);
        meta.observe_outcome(&x, &[], pol, ok, 1000, true);
    }
    let bytes_before = save_bytes(&meta).unwrap();
    let model_before = meta.model_bytes().unwrap();
    let q_hi = meta.query_policy(&[1.0, 1.0, 0.0, 0.45, 0.80], &[]);
    let q_lo = meta.query_policy(&[1.0, 1.0, 0.0, 0.0, 0.20], &[]);
    if save_bytes(&meta).unwrap() != bytes_before {
        println!("  [FAIL] Stage 10 MetaRegulator::query_policy mutated state");
        return false;
    }
    let mut meta_f = meta.clone();
    let sf_hi = meta_f.select_policy_frozen(&[1.0, 1.0, 0.0, 0.45, 0.80], &[]);
    let sf_lo = meta_f.select_policy_frozen(&[1.0, 1.0, 0.0, 0.0, 0.20], &[]);
    if q_hi != sf_hi || q_lo != sf_lo || meta_f.model_bytes().unwrap() != model_before {
        println!("  [FAIL] Stage 10 MetaRegulator frozen selection parity or model_bytes failed");
        return false;
    }
    let mut meta_nl = meta.clone();
    meta_nl.observe_outcome(
        &[1.0, 1.0, 0.0, 0.45, 0.80],
        &[],
        ThinkPolicy::ExploreFirst,
        true,
        500,
        false,
    );
    let _ =
        meta_nl.observe_paired_fork(&[1.0, 1.0, 0.0, 0.45, 0.80], &[], 0.1, 0.9, 500, 0.2, false);
    if meta_nl.model_bytes().unwrap() != model_before
        || meta_nl.decisions() != meta.decisions()
        || meta_nl.fo_evals() != meta.fo_evals()
        || meta_nl.fork_evals() != meta.fork_evals()
    {
        println!("  [FAIL] Stage 10 MetaRegulator learn=false mutated model or accounting");
        return false;
    }
    let mut meta_copy: MetaRegulator = load_bytes(&bytes_before).unwrap();
    for t in 0..40usize {
        let high = (t & 1) == 0;
        let x = [
            1.0,
            1.0,
            0.0,
            if high { 0.45 } else { 0.0 },
            if high { 0.80 } else { 0.20 },
        ];
        let pol = ThinkPolicy::from_action(((t / 2) & 1) as u16);
        let ok =
            (high && pol == ThinkPolicy::ReuseFirst) || (!high && pol == ThinkPolicy::ExploreFirst);
        meta.observe_outcome(&x, &[], pol, ok, 500, true);
        meta_copy.observe_outcome(&x, &[], pol, ok, 500, true);
        if meta.query_policy(&x, &[]) != meta_copy.query_policy(&x, &[]) {
            println!("  [FAIL] Stage 10 MetaRegulator checkpoint continuation diverged");
            return false;
        }
    }
    if save_bytes(&meta).unwrap() != save_bytes(&meta_copy).unwrap() {
        println!("  [FAIL] Stage 10 MetaRegulator post-checkpoint bytes diverged");
        return false;
    }

    // 3. Unpredictable meta-noise silence (50/50 random noise AND all-fail noise).
    let mut meta_wn = MetaRegulator::new(5, 0, 8984);
    for t in 0..280usize {
        let high = (next_u32(&mut rng) & 1) == 0;
        let x = [
            1.0,
            1.0,
            0.0,
            if high { 0.45 } else { 0.0 },
            if high { 0.80 } else { 0.20 },
        ];
        let pol = ThinkPolicy::from_action((t & 1) as u16);
        let ok = (next_u32(&mut rng) & 1) == 0;
        meta_wn.observe_outcome(&x, &[], pol, ok, 1000, true);
    }
    let p_a = meta_wn.query_policy(&[1.0, 1.0, 0.0, 0.45, 0.80], &[]);
    let p_b = meta_wn.query_policy(&[1.0, 1.0, 0.0, 0.0, 0.20], &[]);
    if meta_wn.meta_concepts() != 0 || meta_wn.meta_modes() != 1 || p_a != p_b {
        println!(
            "  [FAIL] Stage 10 MetaRegulator invented context self-model on 50/50 noise (c={}, m={}, pa={p_a:?}, pb={p_b:?})",
            meta_wn.meta_concepts(),
            meta_wn.meta_modes()
        );
        return false;
    }
    let mut meta_fail = MetaRegulator::new(5, 0, 8985);
    for t in 0..160usize {
        let high = (t & 1) == 0;
        let x = [
            1.0,
            1.0,
            0.0,
            if high { 0.45 } else { 0.0 },
            if high { 0.80 } else { 0.20 },
        ];
        meta_fail.observe_outcome(
            &x,
            &[],
            ThinkPolicy::from_action((t & 1) as u16),
            false,
            500,
            true,
        );
    }
    if meta_fail
        .query_policy(&[1.0, 1.0, 0.0, 0.45, 0.80], &[])
        .is_some()
        || meta_fail
            .query_policy(&[1.0, 1.0, 0.0, 0.0, 0.20], &[])
            .is_some()
        || meta_fail.meta_concepts() != 0
    {
        println!("  [FAIL] Stage 10 MetaRegulator did not stay Unknown on all-fail noise");
        return false;
    }

    // 4. Paired-fork tie neutrality & honest fork_evals accounting.
    let mut meta_tie = MetaRegulator::new(5, 0, 8986);
    for t in 0..80usize {
        let x = [1.0, 1.0, 0.0, if (t & 1) == 0 { 0.45 } else { 0.0 }, 0.20];
        let res = meta_tie.observe_paired_fork(&x, &[], 0.50, 0.54, 120, 0.20, true);
        if res.is_some() {
            println!("  [FAIL] Stage 10 observe_paired_fork credited a tie within min_rel_margin");
            return false;
        }
    }
    if meta_tie.decisions() != 0
        || meta_tie.fork_evals() != 80 * 120
        || meta_tie.meta_concepts() != 0
        || meta_tie
            .query_policy(&[1.0, 1.0, 0.0, 0.45, 0.20], &[])
            .is_some()
    {
        println!("  [FAIL] Stage 10 paired-fork tie accounting or silence failed");
        return false;
    }

    // 5. Internal self-monitor purity: `step_frozen` updates runtime EMAs with invariant `model_bytes()`.
    let mut ag_m = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(4, 2, 0, 1, 8987)
    });
    for _ in 0..240 {
        ag_m.reset_episode();
        let c: Vec<f64> = (0..4).map(|_| unif(&mut rng, -2.0, 2.0)).collect();
        let _ = ag_m.observe(&c, &[1, 0], None, None, None, true);
        let qx: Vec<f64> = (0..4).map(|_| unif(&mut rng, -2.0, 2.0)).collect();
        let _ = ag_m.observe(&qx, &[0, 0], None, None, Some(&[c[0]]), true);
    }
    let m_bytes = ag_m.model_bytes().unwrap();
    let full_before = save_bytes(&ag_m).unwrap();
    let _ = ag_m.query(&[10.0; 4], &[1, 0], None, None);
    if save_bytes(&ag_m).unwrap() != full_before {
        println!("  [FAIL] Stage 10 RelationAgent::query mutated runtime self-monitors");
        return false;
    }
    ag_m.reset_runtime();
    for _ in 0..20 {
        let _ = ag_m.step_frozen(&[12.0; 4], &[1, 0], None, None);
    }
    let f_sh = ag_m.internal_state_features();
    if ag_m.model_bytes().unwrap() != m_bytes || f_sh.obs_shift_norm < 0.50 {
        println!(
            "  [FAIL] Stage 10 step_frozen self-monitor purity failed (obs_shift_norm={:.3})",
            f_sh.obs_shift_norm
        );
        return false;
    }

    println!(
        "  [PASS] Stage 10 metacognition (FO noise boundary / MetaRegulator triple+ckpt / meta-noise silence / tie neutrality / monitor purity)"
    );
    true
}

/// Check #15 (Stage 10.1): P0/P1/P2 fixes, dormant referential integrity, and paid-probe purity (`8880..=8899`).
pub(super) fn check_stage10_1_self_knowledge() -> bool {
    let mut rng = 8880u64;
    let u = |r: &mut u64, lo: f64, hi: f64| {
        lo + (f64::from(next_u32(r)) / f64::from(u32::MAX)) * (hi - lo)
    };

    // 1. P0: Repeated/alternating set_think_policy every 16 eps preserves accumulating shadows.
    for alt in [false, true] {
        let mut ag = RelationAgent::new(RelationConfig {
            enable_modes: false,
            state_eval_budget: 24,
            ..RelationConfig::continuous(3, 1, 0, 1, 8881 + u64::from(alt))
        });
        for ep in 0..120usize {
            if ep % 16 == 0 {
                ag.set_think_policy(if alt && ((ep / 16) & 1) == 1 {
                    ThinkPolicy::ExploreFirst
                } else {
                    ThinkPolicy::ReuseFirst
                });
            }
            ag.reset_episode();
            let c = [
                u(&mut rng, -2.0, 2.0),
                u(&mut rng, -2.0, 2.0),
                u(&mut rng, -2.0, 2.0),
            ];
            let _ = ag.observe(&c, &[1], None, None, None, true);
            let _ = ag.observe(&[0.0; 3], &[0], None, None, Some(&[c[0]]), true);
        }
        let mut sq = 0.0;
        for _ in 0..20 {
            let mut p = ag.clone();
            p.reset_runtime();
            let c = [
                u(&mut rng, -2.0, 2.0),
                u(&mut rng, -2.0, 2.0),
                u(&mut rng, -2.0, 2.0),
            ];
            let _ = p.step_frozen(&c, &[1], None, None);
            sq += (p.step_frozen(&[0.0; 3], &[0], None, None).values[0] - c[0]).powi(2);
        }
        if sq / 20.0 >= 0.05 {
            println!("  [FAIL] Stage 10.1 P0 set_think_policy(alt={alt}) starved learning");
            return false;
        }
    }
    // 2. P1: Action-conditioned continuous live_err_norm (large white noise vs small copy).
    let (mut ag_w, mut ag_c) = (
        RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::continuous(2, 0, 2, 1, 8883)
        }),
        RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_latch: false,
            ..RelationConfig::continuous(2, 0, 2, 1, 8884)
        }),
    );
    for t in 0..200usize {
        let act = (t & 1) as u16;
        let xw = [u(&mut rng, -10.0, 10.0), u(&mut rng, -10.0, 10.0)];
        let _ = ag_w.observe(
            &xw,
            &[],
            None,
            Some(act),
            Some(&[u(&mut rng, -10.0, 10.0)]),
            true,
        );
        let xc = [u(&mut rng, -1.0, 1.0), u(&mut rng, -1.0, 1.0)];
        let _ = ag_c.observe(
            &xc,
            &[],
            None,
            Some(act),
            Some(&[0.01 * xc[usize::from(act)]]),
            true,
        );
        if t >= 40 && ag_w.internal_state_features().live_err_norm < 0.04 {
            println!("  [FAIL] Stage 10.1 P1 action-conditioned white noise false solved");
            return false;
        }
        if t >= 120 && ag_c.internal_state_features().live_err_norm >= 0.04 {
            println!("  [FAIL] Stage 10.1 P1 action-conditioned small copy missed");
            return false;
        }
    }
    // 3. P2: observe_paired_fork exact tie with min_rel_margin=0.0 returns None, 0 decisions.
    let mut m_tie = MetaRegulator::new(5, 0, 8885);
    for _ in 0..16 {
        if m_tie
            .observe_paired_fork(&[0.5; 5], &[], 0.5, 0.5, 50, 0.0, true)
            .is_some()
        {
            println!("  [FAIL] Stage 10.1 P2 exact tie credited an arm");
            return false;
        }
    }
    if m_tie.decisions() != 0 || m_tie.fork_evals() != 800 {
        println!("  [FAIL] Stage 10.1 P2 exact tie accounting diverged");
        return false;
    }
    // 4. Dormant referential integrity (0 PrevState orphans) + read-only probe_traction + WN commit purity.
    let mut ag_d = RelationAgent::new(RelationConfig {
        enable_modes: false,
        state_eval_budget: 36,
        ..RelationConfig::continuous(5, 1, 0, 1, 8886)
    });
    for ep in 0..420usize {
        ag_d.reset_episode();
        let (mut prev, mut last) = (0.0, 0.0);
        for _ in 0..5 {
            let c: Vec<f64> = (0..5).map(|_| u(&mut rng, -2.0, 2.0)).collect();
            prev = last;
            last = c[ep / 140];
            let _ = ag_d.observe(&c, &[1], None, None, None, true);
            let _ = ag_d.observe(&[0.0; 5], &[0], None, None, None, true);
        }
        let y = if ep < 280 { prev } else { last };
        let _ = ag_d.observe(&[0.0; 5], &[0], None, None, Some(&[y]), true);
    }
    if ag_d
        .dormant_state_specs()
        .iter()
        .any(|(_, s)| matches!(s.input, StateInput::PrevState(_)))
    {
        println!("  [FAIL] Stage 10.1 dormant archive admitted PrevState orphan");
        return false;
    }
    let snap = save_bytes(&ag_d).unwrap();
    let _ = ag_d.internal_state_features().as_extended_cont_vec();
    if save_bytes(&ag_d).unwrap() != snap {
        println!("  [FAIL] Stage 10.1 probe_traction mutated state");
        return false;
    }
    let mut ag_n = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(4, 1, 0, 1, 8887)
    });
    for ep in 0..240usize {
        if ep % 30 == 0 {
            ag_n.commit_think_policy(if (ep / 30) & 1 == 0 {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            });
        }
        ag_n.reset_episode();
        let c: Vec<f64> = (0..4).map(|_| u(&mut rng, -2.0, 2.0)).collect();
        let _ = ag_n.observe(&c, &[1], None, None, None, true);
        let _ = ag_n.observe(
            &[0.0; 4],
            &[0],
            None,
            None,
            Some(&[u(&mut rng, -2.0, 2.0)]),
            true,
        );
    }
    if ag_n.latched_slots() != 0 {
        println!("  [FAIL] Stage 10.1 commit_think_policy promoted on white noise");
        return false;
    }
    println!(
        "  [PASS] Stage 10.1 self-knowledge (P0/P1/P2 fixes / dormant integrity / read-only traction / WN commit purity)"
    );
    true
}

/// Check #16 (Stage 11.0): Action-delay multi-column state contracts, `VectorScale` recent variance,
/// actionless boundary, white-noise purity, and mid-stream `PrevAct` `HypId` preservation (`8780..=8799`).
pub(super) fn check_stage11_0_action_delay_and_scale() -> bool {
    let mut env_rng = 8780u64;
    let mut pol_rng = 8790u64;
    let u = |r: &mut u64, lo: f64, hi: f64| {
        lo + (f64::from(next_u32(r)) / f64::from(u32::MAX)) * (hi - lo)
    };
    let thrusts = [
        [0.35, 0.0],
        [0.0, 0.35],
        [-0.35, 0.0],
        [0.0, -0.35],
        [0.0, 0.0],
    ];

    // 1. 2-step hidden action delay: multi-col PrevAct -> PrevState chain, query == step_frozen,
    //    model_bytes() invariance across rollouts, and byte-exact checkpoint continuation.
    let mut ag = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, 8781));
    let (mut st, mut q1, mut q2, mut pa): ([f64; 4], Option<u16>, Option<u16>, Option<u16>) =
        ([0.0; 4], None, None, None);
    for t in 0..960usize {
        if t % 40 == 0 {
            st = [
                u(&mut env_rng, -3.0, 3.0),
                u(&mut env_rng, -3.0, 3.0),
                0.0,
                0.0,
            ];
            (q1, q2, pa) = (None, None, None);
            ag.reset_episode();
        }
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let eff = q2;
        q2 = q1;
        q1 = Some(a);
        let th = eff.map_or([0.0, 0.0], |k| thrusts[usize::from(k)]);
        let nxt = [
            st[0] + 0.85 * st[2] + th[0],
            st[1] + 0.85 * st[3] + th[1],
            0.85 * st[2] + th[0],
            0.85 * st[3] + th[1],
        ];
        let _ = ag.observe(&st, &[], pa, Some(a), Some(&nxt), true);
        st = nxt;
        pa = Some(a);
    }
    let specs = ag.active_state_specs();
    let has_chain = specs.iter().any(|(_, sp)| {
        matches!(sp.input, StateInput::PrevState(pid) if specs.iter().any(|(id, psp)| *id == pid && psp.input == StateInput::PrevAct))
    });
    if !has_chain || !ag.active_state_deps_valid() || ag.n_modes() != 1 {
        println!(
            "  [FAIL] Stage 11.0 2-step delay chain or deps invalid (chain={has_chain}, modes={})",
            ag.n_modes()
        );
        return false;
    }
    let full_snap = save_bytes(&ag).unwrap();
    let model_snap = ag.model_bytes().unwrap();
    let qp = ag.query(&st, &[], pa, Some(0));
    if save_bytes(&ag).unwrap() != full_snap {
        println!("  [FAIL] Stage 11.0 query mutated multi-col PrevAct state");
        return false;
    }
    let mut fz = ag.clone();
    let fp = fz.step_frozen(&st, &[], pa, Some(0));
    let _ = fz.step_frozen(&fp.values, &[], Some(0), Some(1));
    if qp != fp || fz.model_bytes().unwrap() != model_snap {
        println!("  [FAIL] Stage 11.0 query != step_frozen or model_bytes mutated across rollout");
        return false;
    }
    let mut ag_copy: RelationAgent = load_bytes(&full_snap).unwrap();
    for step in 0..20usize {
        let a = (step % 5) as u16;
        let p1 = ag.observe(&st, &[], pa, Some(a), Some(&st), true);
        let p2 = ag_copy.observe(&st, &[], pa, Some(a), Some(&st), true);
        if p1 != p2 {
            println!("  [FAIL] Stage 11.0 checkpoint continuation diverged");
            return false;
        }
        pa = Some(a);
    }
    if save_bytes(&ag).unwrap() != save_bytes(&ag_copy).unwrap() {
        println!("  [FAIL] Stage 11.0 post-checkpoint bytes diverged");
        return false;
    }

    // 2. Scale-shift live_err_norm fix: [-8, 8] -> unsolved [-2, 2] must NOT report < 0.04.
    let mut ag_sc = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_latch: false,
        ..RelationConfig::continuous(2, 0, 0, 1, 8782)
    });
    for _ in 0..240 {
        let x = [u(&mut env_rng, -8.0, 8.0), u(&mut env_rng, -8.0, 8.0)];
        let _ = ag_sc.observe(&x, &[], None, None, Some(&[x[0]]), true);
    }
    for t in 0..100usize {
        let x = [u(&mut env_rng, -2.0, 2.0), u(&mut env_rng, -2.0, 2.0)];
        let y = u(&mut env_rng, -2.0, 2.0);
        let _ = ag_sc.observe(&x, &[], None, None, Some(&[y]), true);
        if t >= 60 && ag_sc.internal_state_features().live_err_norm < 0.04 {
            println!("  [FAIL] Stage 11.0 VectorScale recent_var failed scale-shift live_err_norm");
            return false;
        }
    }

    // 3. Actionless credit boundary & 4D 5-action continuous white-noise purity (default config).
    let mut ag_actless = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, 8783));
    for _ in 0..160 {
        let x = [
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
        ];
        let _ = ag_actless.observe(&x, &[], None, None, Some(&x), true);
    }
    if ag_actless.latched_slots() != 0
        || ag_actless.n_modes() != 1
        || ag_actless.stats().promoted_relations != 0
    {
        println!("  [FAIL] Stage 11.0 actionless continuous observe promoted structure");
        return false;
    }
    let mut ag_wn = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, 8784));
    let mut paw = None;
    for _ in 0..600 {
        let x = [
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
        ];
        let y = [
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
        ];
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let _ = ag_wn.observe(&x, &[], paw, Some(a), Some(&y), true);
        paw = Some(a);
    }
    if ag_wn.latched_slots() != 0 || ag_wn.n_modes() != 1 {
        println!(
            "  [FAIL] Stage 11.0 4D 5-action white noise promoted structure (lat={}, modes={})",
            ag_wn.latched_slots(),
            ag_wn.n_modes()
        );
        return false;
    }

    println!(
        "  [PASS] Stage 11.0 action delay & scale (2-step chain triple+ckpt / VectorScale recent_var / actionless / 4D 5-act WN)"
    );
    true
}

/// Check #17 (Stage 11.1): `PrevRaw` + `PrevAct` triple contract & episode-start translation
/// invariance, `SubspaceQuad` continuous `distance()` & sparse-noise purity, and
/// `SpatialRegimePool` (`CurrentState + PredNext`) triple contract & WN/15%-failure immunity (`8580..=8599`).
pub(super) fn check_stage11_1_relations_and_regimes() -> bool {
    let mut env_rng = 8580u64;
    let mut pol_rng = 8590u64;
    let u = |r: &mut u64, lo: f64, hi: f64| {
        lo + (f64::from(next_u32(r)) / f64::from(u32::MAX)) * (hi - lo)
    };
    let thrusts = [
        [0.35, 0.0],
        [0.0, 0.35],
        [-0.35, 0.0],
        [0.0, -0.35],
        [0.0, 0.0],
    ];

    // 1. Position-only [px, py] + delay=1: PrevRaw(0), PrevRaw(1), PrevAct triple contract,
    //    episode-start translation invariance, and byte-exact checkpoint continuation.
    let mut ag_pr = RelationAgent::new(RelationConfig::continuous(2, 0, 5, 2, 8581));
    let (mut st, mut q1, mut pa): ([f64; 4], Option<u16>, Option<u16>) = ([0.0; 4], None, None);
    for t in 0..1000usize {
        if t % 40 == 0 {
            st = [
                u(&mut env_rng, -3.0, 3.0),
                u(&mut env_rng, -3.0, 3.0),
                0.0,
                0.0,
            ];
            (q1, pa) = (None, None);
            ag_pr.reset_episode();
        }
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let th = q1.map_or([0.0, 0.0], |k| thrusts[usize::from(k)]);
        q1 = Some(a);
        let vx = 0.85 * st[2] + th[0];
        let vy = 0.85 * st[3] + th[1];
        let nxt = [st[0] + vx, st[1] + vy, vx, vy];
        let _ = ag_pr.observe(
            &[st[0], st[1]],
            &[],
            pa,
            Some(a),
            Some(&[nxt[0], nxt[1]]),
            true,
        );
        st = nxt;
        pa = Some(a);
    }
    let sp = ag_pr.active_state_specs();
    let has_pr0 = sp.iter().any(|(_, s)| s.input == StateInput::PrevRaw(0));
    let has_pr1 = sp.iter().any(|(_, s)| s.input == StateInput::PrevRaw(1));
    let has_pa = sp.iter().any(|(_, s)| s.input == StateInput::PrevAct);
    if !has_pr0 || !has_pr1 || !has_pa || !ag_pr.active_state_deps_valid() || ag_pr.n_modes() != 1 {
        println!(
            "  [FAIL] Stage 11.1 PrevRaw+PrevAct discovery failed (pr0={has_pr0} pr1={has_pr1} pa={has_pa} modes={})",
            ag_pr.n_modes()
        );
        return false;
    }
    let snap_pr = save_bytes(&ag_pr).unwrap();
    let mod_pr = ag_pr.model_bytes().unwrap();
    let qp_pr = ag_pr.query(&[st[0], st[1]], &[], pa, Some(0));
    if save_bytes(&ag_pr).unwrap() != snap_pr {
        println!("  [FAIL] Stage 11.1 PrevRaw query mutated state");
        return false;
    }
    let mut fz_pr = ag_pr.clone();
    let fp_pr = fz_pr.step_frozen(&[st[0], st[1]], &[], pa, Some(0));
    let _ = fz_pr.step_frozen(&fp_pr.values, &[], Some(0), Some(1));
    if qp_pr != fp_pr || fz_pr.model_bytes().unwrap() != mod_pr {
        println!("  [FAIL] Stage 11.1 PrevRaw query != step_frozen or model_bytes mutated");
        return false;
    }
    // Episode-start translation invariance (no artificial PrevRaw = 0.0 spike at t = 0).
    let mut t0 = ag_pr.clone();
    t0.reset_runtime();
    let p_org = t0.query(&[0.0, 0.0], &[], None, Some(0)).values;
    let p_sh = t0.query(&[5.0, -3.0], &[], None, Some(0)).values;
    let disp_err = ((p_sh[0] - 5.0) - p_org[0]).abs() + ((p_sh[1] + 3.0) - p_org[1]).abs();
    if disp_err > 2e-2 {
        println!(
            "  [FAIL] Stage 11.1 PrevRaw broke episode-start translation invariance ({disp_err:.4})"
        );
        return false;
    }
    let mut ag_pr_copy: RelationAgent = load_bytes(&snap_pr).unwrap();
    for step in 0..16usize {
        let a = (step % 5) as u16;
        let x = [0.2 * step as f64, -0.1 * step as f64];
        let p1 = ag_pr.observe(&x, &[], pa, Some(a), Some(&x), true);
        let p2 = ag_pr_copy.observe(&x, &[], pa, Some(a), Some(&x), true);
        if p1 != p2 {
            println!("  [FAIL] Stage 11.1 PrevRaw checkpoint continuation diverged");
            return false;
        }
        pa = Some(a);
    }
    if save_bytes(&ag_pr).unwrap() != save_bytes(&ag_pr_copy).unwrap() {
        println!("  [FAIL] Stage 11.1 PrevRaw post-checkpoint bytes diverged");
        return false;
    }

    // 2. SubspaceQuad continuous distance(), triple contract on |by - py| <= 0.14, & 5% sparse noise.
    let mut ag_sq = RelationAgent::new(RelationConfig::binary(2, 0, 0, 8582));
    for _ in 0..1000 {
        let py = u(&mut env_rng, 0.12, 0.88);
        let want = (next_u32(&mut env_rng) & 1) == 0;
        let by = if want {
            (py + u(&mut env_rng, -0.14, 0.14)).clamp(0.0, 1.0)
        } else {
            let mut v = u(&mut env_rng, 0.0, 1.0);
            while (v - py).abs() <= 0.14 {
                v = u(&mut env_rng, 0.0, 1.0);
            }
            v
        };
        let _ = ag_sq.observe(&[by, py], &[], None, None, Some(&[f64::from(want)]), true);
    }
    let cid_opt = ag_sq.active_concept_of_mode(0);
    let snap_sq = save_bytes(&ag_sq).unwrap();
    let d_in = cid_opt.and_then(|c| ag_sq.concept_distance(c, &[0.5, 0.5], &[], None));
    let d_out = cid_opt.and_then(|c| ag_sq.concept_distance(c, &[0.1, 0.9], &[], None));
    let qp_sq = ag_sq.query(&[0.5, 0.52], &[], None, None);
    let fp_sq = ag_sq.clone().step_frozen(&[0.5, 0.52], &[], None, None);
    if ag_sq.active_geo_kind() != Some(GeoPredKind::SubspaceQuad)
        || d_in.zip(d_out).is_none_or(|(di, do_)| !(di < do_))
        || save_bytes(&ag_sq).unwrap() != snap_sq
        || qp_sq != fp_sq
    {
        println!(
            "  [FAIL] Stage 11.1 SubspaceQuad contract failed (kind={:?} d_in={d_in:?} d_out={d_out:?})",
            ag_sq.active_geo_kind()
        );
        return false;
    }
    let mut ag_sn = RelationAgent::new(RelationConfig::binary(4, 0, 0, 8583));
    for _ in 0..1000 {
        let x = [
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
        ];
        let y = f64::from((next_u32(&mut env_rng) % 20) == 0);
        let _ = ag_sn.observe(&x, &[], None, None, Some(&[y]), true);
    }
    if !ag_sn.concept_infos().is_empty() || ag_sn.active_concept_of_mode(0).is_some() {
        println!("  [FAIL] Stage 11.1 5% sparse unsolvable noise promoted a concept");
        return false;
    }

    // 3. SpatialRegimePool triple contract on BoxWalls + 4D5A WN & 15% failure immunity.
    let mut ag_reg = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, 8584));
    let mut wst = [0.0f64; 4];
    let mut wpa = None;
    for t in 0..2400usize {
        if t % 40 == 0 {
            wst = [
                u(&mut env_rng, -2.8, 2.8),
                u(&mut env_rng, -2.8, 2.8),
                0.0,
                0.0,
            ];
            wpa = None;
            ag_reg.reset_episode();
        }
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let th = thrusts[usize::from(a)];
        let mut vx = 0.85 * wst[2] + th[0];
        let mut vy = 0.85 * wst[3] + th[1];
        let mut px = wst[0] + vx;
        let mut py = wst[1] + vy;
        if px > 3.0 {
            px = 3.0 - (px - 3.0).min(0.5);
            vx = -0.8 * vx.abs();
        } else if px < -3.0 {
            px = -3.0 + (-3.0 - px).min(0.5);
            vx = 0.8 * vx.abs();
        }
        if py > 3.0 {
            py = 3.0 - (py - 3.0).min(0.5);
            vy = -0.8 * vy.abs();
        } else if py < -3.0 {
            py = -3.0 + (-3.0 - py).min(0.5);
            vy = 0.8 * vy.abs();
        }
        let nxt = [px, py, vx, vy];
        let _ = ag_reg.observe(&wst, &[], wpa, Some(a), Some(&nxt), true);
        wst = nxt;
        wpa = Some(a);
    }
    let snap_reg = save_bytes(&ag_reg).unwrap();
    let mod_reg = ag_reg.model_bytes().unwrap();
    let _ = ag_reg.active_spatial_regime(&[2.9, 0.0, 0.8, 0.0], &[], wpa, Some(0));
    let qp_reg = ag_reg.query(&[2.9, 0.0, 0.8, 0.0], &[], wpa, Some(0));
    if ag_reg.spatial_regime_count() == 0 || save_bytes(&ag_reg).unwrap() != snap_reg {
        println!(
            "  [FAIL] Stage 11.1 SpatialRegimePool failed discovery or mutated on read-only query (regs={})",
            ag_reg.spatial_regime_count()
        );
        return false;
    }
    let mut fz_reg = ag_reg.clone();
    let fp_reg = fz_reg.step_frozen(&[2.9, 0.0, 0.8, 0.0], &[], wpa, Some(0));
    let _ = fz_reg.step_frozen(&fp_reg.values, &[], Some(0), Some(1));
    if qp_reg != fp_reg || fz_reg.model_bytes().unwrap() != mod_reg {
        println!(
            "  [FAIL] Stage 11.1 SpatialRegimePool query != step_frozen or model_bytes mutated"
        );
        return false;
    }
    let mut ag_reg_copy: RelationAgent = load_bytes(&snap_reg).unwrap();
    for step in 0..16usize {
        let a = (step % 5) as u16;
        let x = [2.8, 0.1 * step as f64, 0.6, 0.0];
        let p1 = ag_reg.observe(&x, &[], wpa, Some(a), Some(&x), true);
        let p2 = ag_reg_copy.observe(&x, &[], wpa, Some(a), Some(&x), true);
        if p1 != p2 {
            println!("  [FAIL] Stage 11.1 SpatialRegimePool checkpoint continuation diverged");
            return false;
        }
        wpa = Some(a);
    }
    if save_bytes(&ag_reg).unwrap() != save_bytes(&ag_reg_copy).unwrap() {
        println!("  [FAIL] Stage 11.1 SpatialRegimePool post-checkpoint bytes diverged");
        return false;
    }

    // 4. 4D 5-action continuous white noise & 15% stochastic action failure immunity.
    let mut ag_wn = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, 8585));
    let mut wn_pa = None;
    for _ in 0..600 {
        let x = [
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
        ];
        let y = [
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
        ];
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let _ = ag_wn.observe(&x, &[], wn_pa, Some(a), Some(&y), true);
        wn_pa = Some(a);
    }
    let mut ag_f = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, 8586));
    let (mut fst, mut fpa) = ([0.0f64; 4], None);
    for t in 0..600usize {
        if t % 40 == 0 {
            fst = [
                u(&mut env_rng, -3.0, 3.0),
                u(&mut env_rng, -3.0, 3.0),
                0.0,
                0.0,
            ];
            fpa = None;
            ag_f.reset_episode();
        }
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let failed = (next_u32(&mut env_rng) % 100) < 15;
        let th = if failed {
            [0.0, 0.0]
        } else {
            thrusts[usize::from(a)]
        };
        let vx = 0.85 * fst[2] + th[0];
        let vy = 0.85 * fst[3] + th[1];
        let nxt = [fst[0] + vx, fst[1] + vy, vx, vy];
        let _ = ag_f.observe(&fst, &[], fpa, Some(a), Some(&nxt), true);
        fst = nxt;
        fpa = Some(a);
    }
    if ag_wn.spatial_regime_count() != 0
        || ag_wn.latched_slots() != 0
        || ag_wn.n_modes() != 1
        || ag_f.spatial_regime_count() != 0
        || ag_f.stats().revocations > 1
    {
        println!(
            "  [FAIL] Stage 11.1 WN/15%-failure immunity failed (wn_reg={} wn_lat={} f_reg={} f_rev={})",
            ag_wn.spatial_regime_count(),
            ag_wn.latched_slots(),
            ag_f.spatial_regime_count(),
            ag_f.stats().revocations,
        );
        return false;
    }

    println!(
        "  [PASS] Stage 11.1 relations & regimes (PrevRaw+PrevAct triple+invariance / SubspaceQuad distance+sparse-noise / SpatialRegime triple+WN+15%-fail)"
    );
    true
}

/// Check #18 (Stage 11.2): P0-B compositional permission monotonicity, `RuntimeCursor` bit-exact
/// parity, `PurposeAgent` triple+checkpoint contract, uncontrollable-cue blocking, and noise silence (`8480..=8499`).
pub(super) fn check_stage11_2_purpose_and_cursor() -> bool {
    let mut env_rng = 8480u64;
    let mut pol_rng = 8490u64;
    let u = |r: &mut u64, lo: f64, hi: f64| {
        lo + (f64::from(next_u32(r)) / f64::from(u32::MAX)) * (hi - lo)
    };
    let thrusts = [
        [0.35, 0.0],
        [-0.35, 0.0],
        [0.0, 0.35],
        [0.0, -0.35],
        [0.0, 0.0],
    ];

    // 1. P0-B Compositional permission monotonicity: base `Perm::Think` blocks regime overlay.
    let mut ag_p0 = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, 8481));
    let mut st = [0.0f64; 4];
    let mut pa = None;
    let mut think_checked = 0usize;
    for t in 0..2400usize {
        if t % 40 == 0 {
            st = [
                u(&mut env_rng, -2.8, 2.8),
                u(&mut env_rng, -2.8, 2.8),
                0.0,
                0.0,
            ];
            pa = None;
            ag_p0.reset_episode();
        }
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let flip = if t >= 1800 { -1.0 } else { 1.0 };
        let th = [
            flip * thrusts[usize::from(a)][0],
            flip * thrusts[usize::from(a)][1],
        ];
        let mut vx = 0.85 * st[2] + th[0];
        let mut vy = 0.85 * st[3] + th[1];
        let mut px = st[0] + vx;
        let mut py = st[1] + vy;
        if px > 3.0 {
            px = 3.0 - (px - 3.0).min(0.5);
            vx = -0.8 * vx.abs();
        } else if px < -3.0 {
            px = -3.0 + (-3.0 - px).min(0.5);
            vx = 0.8 * vx.abs();
        }
        if py > 3.0 {
            py = 3.0 - (py - 3.0).min(0.5);
            vy = -0.8 * vy.abs();
        } else if py < -3.0 {
            py = -3.0 + (-3.0 - py).min(0.5);
            vy = 0.8 * vy.abs();
        }
        if ag_p0.cont_perm_for(0, Some(a)) == Perm::Think {
            let qp = ag_p0.query(&st, &[], pa, Some(a));
            let reg = ag_p0.active_spatial_regime(&st, &[], pa, Some(a));
            if qp.perm != Perm::Think || reg.is_some() {
                println!(
                    "  [FAIL] Stage 11.2 P0-B violated: base Think forged {:?} (reg={reg:?})",
                    qp.perm
                );
                return false;
            }
            if t >= 1800 && ag_p0.spatial_regime_count() > 0 {
                think_checked += 1;
            }
        }
        let nxt = [px, py, vx, vy];
        let _ = ag_p0.observe(&st, &[], pa, Some(a), Some(&nxt), true);
        st = nxt;
        pa = Some(a);
    }
    if ag_p0.spatial_regime_count() == 0 || think_checked == 0 {
        println!(
            "  [FAIL] Stage 11.2 P0-B check vacuous (regs={}, think_checked={think_checked})",
            ag_p0.spatial_regime_count()
        );
        return false;
    }

    // 2. RuntimeCursor bit-exact parity + delay=1 rollout parity + model_bytes invariance.
    let mut ag_cur = RelationAgent::new(RelationConfig::continuous(4, 0, 5, 4, 8482));
    let (mut cst, mut cpa, mut queued) = ([0.0f64; 4], None, None::<u16>);
    for t in 0..900usize {
        if t % 30 == 0 {
            cst = [
                u(&mut env_rng, -2.5, 2.5),
                u(&mut env_rng, -2.5, 2.5),
                0.0,
                0.0,
            ];
            cpa = None;
            queued = None;
            ag_cur.reset_episode();
        }
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let eff = queued.unwrap_or(4);
        queued = Some(a);
        let th = thrusts[usize::from(eff)];
        let vx = 0.85 * cst[2] + th[0];
        let vy = 0.85 * cst[3] + th[1];
        let nxt = [cst[0] + vx, cst[1] + vy, vx, vy];
        let _ = ag_cur.observe(&cst, &[], cpa, Some(a), Some(&nxt), true);
        cst = nxt;
        cpa = Some(a);
    }
    let full_cur_before = save_bytes(&ag_cur).unwrap();
    let model_cur_before = ag_cur.model_bytes().unwrap();
    for a0 in 0..5u16 {
        let seq = [a0, (a0 + 1) % 5, 4];
        let fast = ag_cur.rollout_frozen(&cst, &[], cpa, &seq);
        let mut slow_ag = ag_cur.clone();
        let mut slow = Vec::new();
        let (mut cur_s, mut cur_pa) = (cst.to_vec(), cpa);
        for &a in &seq {
            let p = slow_ag.step_frozen(&cur_s, &[], cur_pa, Some(a));
            cur_s = p.values.clone();
            cur_pa = Some(a);
            slow.push(p);
        }
        if fast != slow {
            println!("  [FAIL] Stage 11.2 RuntimeCursor rollout_frozen diverged from clone");
            return false;
        }
    }
    let snap_rt = ag_cur.snapshot_runtime();
    let _ = ag_cur.step_frozen(&cst, &[], cpa, Some(0));
    ag_cur.restore_runtime(&snap_rt);
    if ag_cur.inferred_action_delay() != 1
        || save_bytes(&ag_cur).unwrap() != full_cur_before
        || ag_cur.model_bytes().unwrap() != model_cur_before
    {
        println!(
            "  [FAIL] Stage 11.2 RuntimeCursor restore or delay=1 check failed (del={})",
            ag_cur.inferred_action_delay()
        );
        return false;
    }

    // 3. PurposeAgent triple contract + checkpoint continuation + learn=false safety.
    let mut pa_ag = PurposeAgent::new(PurposeConfig::new(4, 0, 5, 8483));
    let goal = [1.2, -1.1];
    let (mut pst, mut ppa) = ([0.0f64; 4], None);
    for t in 0..3400usize {
        if t % 40 == 0 {
            pst = [
                u(&mut env_rng, -2.8, 2.8),
                u(&mut env_rng, -2.8, 2.8),
                0.0,
                0.0,
            ];
            ppa = None;
            pa_ag.reset_episode();
        }
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let th = thrusts[usize::from(a)];
        let vx = 0.85 * pst[2] + th[0];
        let vy = 0.85 * pst[3] + th[1];
        let nxt = [
            (pst[0] + vx).clamp(-3.8, 3.8),
            (pst[1] + vy).clamp(-3.8, 3.8),
            vx,
            vy,
        ];
        let u_val =
            f64::from(((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt() < 0.85);
        let _ = pa_ag.observe_step(
            &pst,
            &[],
            ppa,
            a,
            Some(&nxt),
            u_val,
            f64::from(a != 4),
            true,
        );
        pst = nxt;
        ppa = Some(a);
    }
    let pa_full = pa_ag.save_bytes().unwrap();
    let pa_model = pa_ag.model_bytes().unwrap();
    let q_dec = pa_ag.query_action(&pst, &[], ppa);
    let q_same = pa_ag.save_bytes().unwrap() == pa_full;
    if pa_ag.active_purposes().is_empty() || q_dec.is_none() || !q_same {
        println!(
            "  [FAIL] Stage 11.2 PurposeAgent goal/query failed (act={}, q={}, same={q_same})",
            pa_ag.active_purposes().len(),
            q_dec.is_some()
        );
        return false;
    }
    let mut pa_fz = pa_ag.clone();
    let f_dec = pa_fz.select_action_frozen(&pst, &[], ppa);
    let _ = pa_fz.observe_step(&pst, &[], ppa, 0, Some(&pst), 1.0, 1.0, false);
    if q_dec != f_dec || pa_fz.model_bytes().unwrap() != pa_model {
        println!("  [FAIL] Stage 11.2 PurposeAgent query != frozen or learn=false mutated model");
        return false;
    }
    let mut pa_copy = PurposeAgent::load_bytes(&pa_full).unwrap();
    for step in 0..24usize {
        let a = (step % 5) as u16;
        let th = thrusts[usize::from(a)];
        let vx = 0.85 * pst[2] + th[0];
        let vy = 0.85 * pst[3] + th[1];
        let nxt = [
            (pst[0] + vx).clamp(-3.5, 3.5),
            (pst[1] + vy).clamp(-3.5, 3.5),
            vx,
            vy,
        ];
        let u_val =
            f64::from(((nxt[0] - goal[0]).powi(2) + (nxt[1] - goal[1]).powi(2)).sqrt() < 0.85);
        let p1 = pa_ag.observe_step(
            &pst,
            &[],
            ppa,
            a,
            Some(&nxt),
            u_val,
            f64::from(a != 4),
            true,
        );
        let p2 = pa_copy.observe_step(
            &pst,
            &[],
            ppa,
            a,
            Some(&nxt),
            u_val,
            f64::from(a != 4),
            true,
        );
        if p1 != p2
            || pa_ag.query_action(&nxt, &[], Some(a)) != pa_copy.query_action(&nxt, &[], Some(a))
        {
            println!("  [FAIL] Stage 11.2 PurposeAgent checkpoint continuation diverged");
            return false;
        }
        pst = nxt;
        ppa = Some(a);
    }
    if pa_ag.save_bytes().unwrap() != pa_copy.save_bytes().unwrap() {
        println!("  [FAIL] Stage 11.2 PurposeAgent post-checkpoint bytes diverged");
        return false;
    }

    // 4. Uncontrollable danger cue (`t_ramp >= 0.90`) blocked by `K_R` + 5% sparse WN silence.
    let mut pa_uc = PurposeAgent::new(PurposeConfig::new(2, 0, 3, 8484));
    let (mut ramp, mut py, mut upa) = (0.0f64, 0.5f64, None);
    for _ in 0..1600 {
        let s = [ramp, py];
        let a = (next_u32(&mut pol_rng) % 3) as u16;
        let dy = match a {
            0 => -0.07,
            1 => 0.0,
            _ => 0.07,
        };
        let n_ramp = ramp + 0.06;
        let n_py = (py + dy).clamp(0.1, 0.9);
        if n_ramp >= 0.96 {
            let _ = pa_uc.observe_step(&s, &[], upa, a, None, -1.0, f64::from(a != 1), true);
            pa_uc.reset_episode();
            ramp = u(&mut env_rng, 0.0, 0.3);
            py = u(&mut env_rng, 0.2, 0.8);
            upa = None;
        } else {
            let nxt = [n_ramp, n_py];
            let _ = pa_uc.observe_step(&s, &[], upa, a, Some(&nxt), 0.0, f64::from(a != 1), true);
            ramp = n_ramp;
            py = n_py;
            upa = Some(a);
        }
    }
    let uc_danger_active = pa_uc
        .active_purposes()
        .iter()
        .any(|p| p.source == PurposeSource::DangerAvoid);
    let mut pa_wn = PurposeAgent::new(PurposeConfig::new(4, 0, 5, 8485));
    let mut wn_pa = None;
    for _ in 0..1000 {
        let s = [
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
        ];
        let nxt = [
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
            u(&mut env_rng, -2.0, 2.0),
        ];
        let a = (next_u32(&mut pol_rng) % 5) as u16;
        let u_val = f64::from((next_u32(&mut env_rng) % 20) == 0);
        let _ = pa_wn.observe_step(&s, &[], wn_pa, a, Some(&nxt), u_val, 1.0, true);
        wn_pa = Some(a);
    }
    if pa_uc.neg_ctx().active_concept_of_mode(0).is_none()
        || uc_danger_active
        || !pa_wn.active_purposes().is_empty()
        || pa_wn.query_action(&[0.0; 4], &[], wn_pa).is_some()
    {
        println!(
            "  [FAIL] Stage 11.2 uncontrollability or WN silence failed (neg={:?}, uc_act={uc_danger_active}, wn_act={})",
            pa_uc.neg_ctx().active_concept_of_mode(0),
            pa_wn.active_purposes().len()
        );
        return false;
    }

    println!(
        "  [PASS] Stage 11.2 purpose & cursor (P0-B Think monotonicity / RuntimeCursor parity / PurposeAgent triple+ckpt / K_R uncontrollability / 5%-WN silence)"
    );
    true
}
