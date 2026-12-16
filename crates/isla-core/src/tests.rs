use crate::expr::next_u32;
use crate::{
    Abstractor, BinOp, BoolExpr, CausalAgent, CmpOp, EvidenceGate, FeatureConfig, FeaturePool,
    FrontierTracker, HypothesisLearner, LearnerConfig, MetacognitiveLearner, NumExpr, OpLibrary,
    StateConfig, StateMachineLearner, UnifiedAgent, UnifiedConfig, load_bytes, save_bytes,
};

#[test]
fn evidence_gate_tie_protection_and_white_noise_silence() {
    let mut g = EvidenceGate::new();
    for _ in 1..=200 {
        g.observe(1.0, 1.0, 0.90, true);
    }
    assert_eq!((g.wins, g.losses, g.distinguishable), (0, 0, 0));
    assert_eq!(g.high_conf_errors, 200);
    assert_eq!(g.authority(), 0.0);

    let mut gn = EvidenceGate::new();
    let mut rng = 9901u64;
    let mut max_a = 0.0f32;
    for _ in 1..=600u64 {
        let win = (next_u32(&mut rng) & 1) == 0;
        let (me, ae) = if win { (0.0, 1.0) } else { (1.0, 0.0) };
        gn.observe(me, ae, 0.80, !win);
        max_a = max_a.max(gn.authority());
    }
    assert!(max_a < 0.25, "white noise leaked authority: {max_a:.3}");
}

#[test]
fn learner_solves_y_eq_x_balanced_xor_and_rejects_white_noise() {
    // 1. Y = X with calibrated 0.5 root (zero high-confidence errors at start!).
    let mut lx = HypothesisLearner::new(LearnerConfig::new(9902));
    let mut rng = 9903u64;
    let mut tail_ok = 0usize;
    for t in 0..220usize {
        let mut x = vec![0u8; 8];
        for b in &mut x {
            *b = (next_u32(&mut rng) & 1) as u8;
        }
        let y = f32::from(x[2]);
        let (pred, _, _) = lx.observe(&x, y, true);
        if t >= 160 && ((pred >= 0.5) == (y >= 0.5)) {
            tail_ok += 1;
        }
    }
    assert!(
        tail_ok >= 57 && lx.active_splits() >= 1,
        "Y=X failed: tail_ok={tail_ok}/60 splits={}",
        lx.active_splits()
    );

    // 2. Balanced 2-XOR: Y = X1 XOR X2 (depth-1 lift is strictly 0!).
    let mut lxor = HypothesisLearner::new(LearnerConfig::new(9904));
    let mut rng2 = 9905u64;
    let mut xor_ok = 0usize;
    for t in 0..320usize {
        let mut x = vec![0u8; 8];
        for b in &mut x {
            *b = (next_u32(&mut rng2) & 1) as u8;
        }
        let y = f32::from(x[1] ^ x[4]);
        let (pred, _, _) = lxor.observe(&x, y, true);
        if t >= 260 && ((pred >= 0.5) == (y >= 0.5)) {
            xor_ok += 1;
        }
    }
    assert!(
        xor_ok >= 54 && lxor.active_splits() >= 2,
        "2-XOR failed: xor_ok={xor_ok}/60 splits={}",
        lxor.active_splits()
    );

    // 3. Pure 50/50 white noise with 12 distractor bits -> zero active splits!
    let mut lnoise = HypothesisLearner::new(LearnerConfig::new(9906));
    let mut rng3 = 9907u64;
    for _ in 0..400usize {
        let mut x = vec![0u8; 12];
        for b in &mut x {
            *b = (next_u32(&mut rng3) & 1) as u8;
        }
        let y = f32::from((next_u32(&mut rng3) & 1) as u8);
        let _ = lnoise.observe(&x, y, true);
    }
    assert_eq!(
        lnoise.active_splits(),
        0,
        "white noise created false splits: {}",
        lnoise.active_splits()
    );
}

#[test]
fn functional_self_suspends_deceptive_source_and_checkpoint_is_byte_exact() {
    let mut ml = MetacognitiveLearner::new(LearnerConfig::new(9910));
    let mut rng = 9911u64;
    // Phase 1: shared rule y = x[0] for all sources (x[1] = 0 or 1).
    for _ in 0..160usize {
        let x0 = (next_u32(&mut rng) & 1) as u8;
        let sp = (next_u32(&mut rng) & 1) as u8;
        let x = [
            x0,
            sp,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = ml.observe(&x, f32::from(x0), true);
    }
    // Check read-only query parity and checkpoint byte parity!
    let snap0 = save_bytes(&ml).unwrap();
    let probe_x = [1u8, 1, 0, 1];
    let p_ro = ml.predict(&probe_x);
    assert_eq!(snap0, save_bytes(&ml).unwrap(), "predict mutated state!");
    let mut ml_copy: MetacognitiveLearner = load_bytes(&snap0).unwrap();

    // Phase 2: source x[1] == 1 outputs pure 50/50 unpredictable noise while x[1] == 0 stays honest!
    // World cannot accurately predict x[1]==1, while functional self P(E | x[1]==1) learns suspension!
    for t in 0..240usize {
        let x0 = (next_u32(&mut rng) & 1) as u8;
        let sp = (t % 2) as u8;
        let x = [
            x0,
            sp,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let y = if sp == 0 {
            f32::from(x0)
        } else {
            f32::from((next_u32(&mut rng) & 1) as u8)
        };
        let (pa, _) = ml.observe(&x, y, true);
        let (pb, _) = ml_copy.observe(&x, y, true);
        assert_eq!(pa, pb, "checkpoint continuation diverged at tick {t}");
    }
    assert_eq!(save_bytes(&ml).unwrap(), save_bytes(&ml_copy).unwrap());
    let honest_pred = ml.predict(&[1, 0, 0, 0]);
    let liar_pred = ml.predict(&[1, 1, 0, 0]);
    assert!(
        p_ro.pred > 0.80 && honest_pred.pred > 0.80 && !honest_pred.suspended,
        "honest source damaged: p_ro={p_ro:?} honest={honest_pred:?} liar={liar_pred:?} w_splits={} w_promos={} w_merges={} w_rules={:?}",
        ml.active_splits(),
        ml.stats().0,
        ml.stats().1,
        ml.rules(),
    );
    assert!(
        liar_pred.suspended || liar_pred.conf < 0.25,
        "noisy liar neither suspended nor uncertain: {liar_pred:?}"
    );
}

#[test]
fn frontier_selects_49_ignores_noisy_tv_and_feature_pool_respects_actionless() {
    // Frontier {H_A: not div by 2,3,5; H_B: trial division to sqrt(n)} + Noisy-TV slot (0.5, 0.5).
    let mut ft = FrontierTracker::new(2);
    let q_47 = vec![1.0, 1.0]; // agree (prime)
    let q_49 = vec![1.0, 0.0]; // disagree!
    let q_ntv = vec![0.5, 0.5]; // noisy-TV -> zero disagreement
    let queries = vec![q_47, q_ntv, q_49.clone()];
    let (best_i, var) = ft.select_best_query(&queries).unwrap();
    assert_eq!(best_i, 2);
    assert!(var > 0.20);
    assert_eq!(ft.disagreement(&[0.5, 0.5]), 0.0);
    ft.observe(&q_49, 0.0, true); // 49 is composite -> falsifies H_A!
    assert!(ft.weights()[1] > 0.90 && ft.weights()[0] < 0.10);

    // FeaturePool actionless check: `advance(None)` writes zero action bits.
    let mut pool = FeaturePool::new(FeatureConfig {
        raw_dim: 4,
        num_actions: 3,
        lag_steps: 2,
        max_concepts: 0,
        seed: 9912,
    });
    pool.advance(None);
    let enc = pool.encode(&[1, 0, 1, 0], None);
    assert!(enc[4..10].iter().all(|&b| b == 0));

    // CausalAgent actionless check: `prev_action = None` mutates zero learners.
    let mut ag = CausalAgent::new(3, 4, 9913);
    let _ = ag.step(&[0, 0, 0], None, 1.0, 0, true);
    assert_eq!(ag.reward_diagnostics().0, 0);
}

#[test]
fn split_merges_back_on_regime_recovery_and_causal_agent_rejects_fake_switch() {
    // 1. Deception then recovery -> child split merges back cleanly.
    let mut hl = HypothesisLearner::new(LearnerConfig::new(9920));
    let mut rng = 9921u64;
    for t in 0..560usize {
        let x0 = (next_u32(&mut rng) & 1) as u8;
        let sp = (next_u32(&mut rng) & 1) as u8;
        let d0 = (next_u32(&mut rng) & 1) as u8;
        let x = [x0, sp, d0];
        let y = if (160..360).contains(&t) && sp == 1 {
            f32::from(1 - x0)
        } else {
            f32::from(x0)
        };
        let _ = hl.observe(&x, y, true);
    }
    assert!(
        hl.stats().1 >= 1 && hl.active_splits() <= 1,
        "failed to merge back after recovery: merges={} splits={}",
        hl.stats().1,
        hl.active_splits()
    );

    // 2. CausalAgent: Key + Light + Fake Switch -> rejects fake switch & clears with real key.
    // State = [key, light]; Actions: 0=GrabKey (sets key=1,light=1), 1=FakeSwitch (light=1),
    // 2=OpenDoor (reward=1 iff key==1, resets ep), 3=DropKey (key=0).
    let mut ag = CausalAgent::new(2, 4, 9922);
    let mut late_clears = 0usize;
    let mut late_switches = 0usize;
    for ep in 0..160usize {
        ag.reset_episode();
        let (mut key, mut light) = (0u8, 0u8);
        let mut prev_a: Option<u16> = None;
        let mut reward = 0.0f32;
        for _ in 0..8usize {
            let explore = if ep < 90 {
                35
            } else if ep < 130 {
                10
            } else {
                0
            };
            let act = ag.step(&[key, light], prev_a, reward, explore, ep < 130);
            prev_a = Some(act);
            reward = 0.0;
            match act {
                0 => {
                    key = 1;
                    light = 1;
                }
                1 => {
                    light = 1;
                    if ep >= 130 {
                        late_switches += 1;
                    }
                }
                2 => {
                    if key == 1 {
                        reward = 1.0;
                        let _ = ag.step(&[key, light], prev_a, reward, 0, ep < 130);
                        if ep >= 130 {
                            late_clears += 1;
                        }
                        break;
                    }
                }
                _ => key = 0,
            }
        }
    }
    assert!(
        late_clears >= 24 && late_switches <= 4,
        "CausalAgent failed fake switch test: clears={late_clears}/30 switches={late_switches}"
    );
}

fn dev_is_prime(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 1;
    }
    true
}

#[test]
fn stage2_invents_op_compresses_queries_49_and_rejects_white_noise() {
    // 1. Invent binary remainder-zero op from elementary arithmetic and promote to OpLibrary.
    let mut lib = OpLibrary::new();
    let mut abs0 = Abstractor::new(2);
    let mut rng = 9930u64;
    for t in 0..90u32 {
        let b = 2 + (next_u32(&mut rng) % 10);
        let a = if t % 2 == 0 {
            b * (1 + (next_u32(&mut rng) % 8))
        } else {
            b * (1 + (next_u32(&mut rng) % 8)) + 1 + (next_u32(&mut rng) % (b - 1))
        };
        let _ = abs0.observe(&[a, b], a.is_multiple_of(b), &mut lib, true);
    }
    assert_eq!(lib.len(), 1, "failed to promote binary op to OpLibrary");

    // 2. Online 2..=48 stream using promoted OpLibrary -> idle compress -> query 49 -> extrapolate.
    let mut abs1 = Abstractor::new(1);
    for _ in 0..240 {
        let n = 2 + (next_u32(&mut rng) % 47); // strictly 2..=48
        let _ = abs1.observe(&[n], dev_is_prime(n), &mut lib, true);
    }
    let added = abs1.compress_idle(&lib);
    assert!(added >= 2, "idle compressor added only {added} hypotheses");
    // Freshly compressed candidates (prosp_obs == 0) must NOT bypass prospective validation!
    let pre_best = abs1.best_hypothesis().expect("missing validated H_A");
    assert!(
        !pre_best.is_compressed && pre_best.prosp_obs >= 12,
        "unvalidated compressed candidate bypassed best_hypothesis()"
    );

    // Read-only query & checkpoint byte parity on Abstractor!
    let snap = save_bytes(&abs1).unwrap();
    let pool = vec![
        None,
        Some(vec![47]),
        Some(vec![49]),
        Some(vec![53]),
        Some(vec![55]),
    ];
    let (qi, var) = abs1.select_query(&pool, &lib).unwrap();
    assert_eq!(qi, 2, "did not pick 49 on query 1: qi={qi} var={var}");
    assert!(var > 0.10);
    assert_eq!(
        snap,
        save_bytes(&abs1).unwrap(),
        "select_query mutated Abstractor!"
    );
    let mut abs1_copy: Abstractor = load_bytes(&snap).unwrap();
    abs1.observe_query(&[49], false, &lib);
    abs1_copy.observe_query(&[49], false, &lib);
    assert_eq!(save_bytes(&abs1).unwrap(), save_bytes(&abs1_copy).unwrap());

    // Query 2: falsify fixed <= 7 bound with 121, then prospectively validate & profile compute
    // STRICTLY on training domain 2..=48 (zero test labels from >= 50!).
    let pool2 = vec![None, Some(vec![67]), Some(vec![77]), Some(vec![121])];
    let (q2, _) = abs1.select_query(&pool2, &lib).unwrap();
    assert_eq!(q2, 3, "did not pick 121 on query 2");
    abs1.observe_query(&[121], false, &lib);
    for _ in 0..48 {
        let n = 2 + (next_u32(&mut rng) % 47);
        abs1.observe_query(&[n], dev_is_prime(n), &lib);
    }
    let unlabeled_48: Vec<Vec<u32>> = (2..=48u32).map(|n| vec![n]).collect();
    abs1.profile_compute(&unlabeled_48, &lib);
    let best = abs1.best_hypothesis().expect("missing best hypothesis");
    assert!(best.is_compressed && best.prosp_obs >= 12 && best.gate.authority() >= 0.35);
    for n in [143u32, 169, 221, 247, 251, 257] {
        assert_eq!(
            best.expr.eval(&[n], &lib).0,
            Some(dev_is_prime(n)),
            "extrapolation failed on n={n}"
        );
    }

    // 3. Incompressible white-noise negative control -> 0 promoted ops & no active rule.
    let mut abs_n = Abstractor::new(1);
    for n in 2..=140u32 {
        let y = (next_u32(&mut rng) & 1) == 0;
        let _ = abs_n.observe(&[n], y, &mut lib, true);
    }
    assert!(
        abs_n.active_clone().is_none() && abs_n.promoted_count() == 0,
        "white noise produced active/promoted program"
    );
}

#[test]
fn stage2_timeout_returns_unknown_and_polluted_library_does_not_blind() {
    // 1. False universal quantifier that exceeds MAX_VM_STEPS before counterexample -> None!
    let empty = OpLibrary::new();
    let (x, v) = (NumExpr::Arg(0), NumExpr::Arg(1));
    let slow_false = BoolExpr::quant(
        true,
        2,
        BoolExpr::Cmp(CmpOp::Lt, v.clone(), x),
        BoolExpr::not(BoolExpr::Cmp(CmpOp::Eq, v, NumExpr::Const(10_000))),
    );
    assert_eq!(slow_false.eval(&[20], &empty).0, Some(true));
    assert_eq!(
        slow_false.eval(&[20_000], &empty).0,
        None,
        "VM step-budget timeout returned deterministic bool instead of None"
    );

    // 2. Irrelevant Ops (including memorizing Eq(a, b)) must NOT blind arithmetic fallback!
    let mut polluted = OpLibrary::new();
    let (a, b) = (NumExpr::Arg(0), NumExpr::Arg(1));
    polluted.promote(2, BoolExpr::Cmp(CmpOp::Eq, a.clone(), b.clone()));
    polluted.promote(2, BoolExpr::Cmp(CmpOp::Lt, a.clone(), b.clone()));
    polluted.promote(
        2,
        BoolExpr::Cmp(CmpOp::Eq, NumExpr::bin(BinOp::Add, a, b), NumExpr::Const(0)),
    );
    let mut abs = Abstractor::new(1);
    let mut rng = 9940u64;
    for _ in 0..260 {
        let n = 2 + (next_u32(&mut rng) % 47);
        let _ = abs.observe(&[n], dev_is_prime(n), &mut polluted, true);
    }
    assert!(
        abs.compress_idle(&polluted) >= 2,
        "polluted OpLibrary blocked idle compression"
    );
    abs.observe_query(&[49], false, &polluted);
    abs.observe_query(&[121], false, &polluted);
    for _ in 0..48 {
        let n = 2 + (next_u32(&mut rng) % 47);
        abs.observe_query(&[n], dev_is_prime(n), &polluted);
    }
    let unlabeled_48: Vec<Vec<u32>> = (2..=48u32).map(|n| vec![n]).collect();
    abs.profile_compute(&unlabeled_48, &polluted);
    let best = abs
        .best_hypothesis()
        .expect("missing best hyp under polluted library");
    for n in 50..=150u32 {
        assert_eq!(
            best.expr.eval(&[n], &polluted).0,
            Some(dev_is_prime(n)),
            "polluted library failed extrapolation at n={n}"
        );
    }
}

#[test]
fn stage3_concept_transfer_derived_subgoal_and_checkpoint_parity() {
    // 1. Invent binary divisibility op online in Stage 2 and transfer into CausalAgent.
    let mut lib = OpLibrary::new();
    let mut abs0 = Abstractor::new(2);
    let mut rng = 9970u64;
    for t in 0..90u32 {
        let b = 2 + (next_u32(&mut rng) % 10);
        let q = 1 + (next_u32(&mut rng) % 8);
        let a = if t % 2 == 0 {
            b * q
        } else {
            b * q + 1 + (next_u32(&mut rng) % (b - 1))
        };
        let _ = abs0.observe(&[a, b], a.is_multiple_of(b), &mut lib, true);
    }
    assert_eq!(lib.len(), 1);

    let mut ag = CausalAgent::with_concepts(2, 3, 2, 10, 9971);
    let mut prev_a: Option<u16> = None;
    let mut rew = 0.0f32;
    for t in 0..500usize {
        let b = 2 + (next_u32(&mut rng) % 9);
        let q = 1 + (next_u32(&mut rng) % 6);
        let want = (next_u32(&mut rng) & 1) == 0;
        let a = if want {
            b * q
        } else {
            b * q + 1 + (next_u32(&mut rng) % (b - 1))
        };
        let dist_n = 2 + (next_u32(&mut rng) % 40);
        let s = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let exp = if t < 160 { 45 } else { 10 };
        let act = ag.step_num(&s, &[a, b, dist_n], &lib, prev_a, rew, exp, true);
        prev_a = Some(act);
        rew = f32::from((act == 1) == a.is_multiple_of(b));
    }
    // Check read-only query & byte-exact checkpoint parity on Stage 3 CausalAgent!
    let snap = save_bytes(&ag).unwrap();
    let _ = ag.query_action_num(&[0, 1], &[143, 13, 7], &lib);
    assert_eq!(
        snap,
        save_bytes(&ag).unwrap(),
        "query_action_num mutated state!"
    );
    let mut ag_copy: CausalAgent = load_bytes(&snap).unwrap();
    let a1 = ag.step_num(&[1, 0], &[143, 13, 9], &lib, Some(0), 1.0, 0, true);
    let a2 = ag_copy.step_num(&[1, 0], &[143, 13, 9], &lib, Some(0), 1.0, 0, true);
    assert_eq!(
        (a1, save_bytes(&ag).unwrap()),
        (a2, save_bytes(&ag_copy).unwrap())
    );

    // Strictly frozen unseen larger-integer extrapolation (b in 13..=30, a >= 70).
    let mut ok = 0usize;
    for t in 0..100usize {
        let b = 13 + (next_u32(&mut rng) % 18);
        let q = 5 + (next_u32(&mut rng) % 10);
        let a = if t % 2 == 0 {
            b * q
        } else {
            b * q + 1 + (next_u32(&mut rng) % (b - 1))
        };
        let (act, _) = ag
            .query_action_num(&[0, 0], &[a, b, 19], &lib)
            .unwrap_or((0, None));
        if (act == 1) == a.is_multiple_of(b) {
            ok += 1;
        }
    }
    assert!(
        ok >= 95 && ag.pinned_concepts() >= 1,
        "Stage 3 transfer failed: ok={ok}/100 pinned={}",
        ag.pinned_concepts()
    );

    // 2. Derived-concept subgoal planning on XOR-lock (s0 XOR s1 == 1 opens door) + fake switch.
    let mut lock_ag = CausalAgent::with_concepts(3, 0, 4, 6, 9972);
    let empty = OpLibrary::new();
    let (mut late_clears, mut late_fake) = (0usize, 0usize);
    for ep in 0..220usize {
        lock_ag.reset_episode();
        let init = (ep % 2) as u8;
        let (mut s0, mut s1, mut fake) = (init, init, 0u8);
        let (mut pa, mut r) = (None, 0.0f32);
        for _ in 0..8usize {
            let exp = if ep < 120 {
                45
            } else if ep < 180 {
                12
            } else {
                0
            };
            let act = lock_ag.step_num(&[s0, s1, fake], &[], &empty, pa, r, exp, ep < 180);
            pa = Some(act);
            r = 0.0;
            match act {
                0 => s0 ^= 1,
                1 => s1 ^= 1,
                2 => {
                    fake ^= 1;
                    if ep >= 180 {
                        late_fake += 1;
                    }
                }
                _ => {
                    if (s0 ^ s1) == 1 {
                        r = 1.0;
                        let _ = lock_ag.step_num(&[s0, s1, fake], &[], &empty, pa, r, 0, ep < 180);
                        if ep >= 180 {
                            late_clears += 1;
                        }
                        break;
                    }
                }
            }
        }
    }
    assert!(
        late_clears >= 34 && late_fake <= 6,
        "XOR-lock derived subgoal failed: clears={late_clears}/40 fake={late_fake}"
    );
}

#[test]
fn stage4_p0_transitive_invalidation_joint_window_and_op_cap() {
    // 1. OpCall empty-slot cap: 12 binary ops (24 bindings) must not consume all 6 empty slots.
    let mut pool = FeaturePool::new(FeatureConfig {
        raw_dim: 4,
        num_actions: 0,
        lag_steps: 0,
        max_concepts: 6,
        seed: 9980,
    });
    let ars = vec![2usize; 12];
    for t in 0..6u64 {
        let _ = pool.sync_concepts_ops(t, &[], 2, &ars, true);
    }
    assert!(!pool.has_empty_concept());
    let base = pool.base_dim();
    let mut varies_with_raw = [false; 6];
    let f0 = pool.encode_ops(&[0, 0, 0, 0], &[0, 0], &|_, _| false, None);
    for mask in 1..16u8 {
        let raw = [mask & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1];
        let fm = pool.encode_ops(&raw, &[0, 0], &|_, _| false, None);
        for j in 0..6 {
            if fm[base + j] != f0[base + j] {
                varies_with_raw[j] = true;
            }
        }
    }
    let non_op_active = varies_with_raw.iter().filter(|&&v| v).count();
    assert!(
        non_op_active >= 2,
        "OpCall hogged empty slots: only {non_op_active}/6 slots depend on raw bits"
    );

    // 2. Transitive invalidation: rotating an OpCall slot invalidates dependent Xor/And slots too.
    let mut pool2 = FeaturePool::new(FeatureConfig {
        raw_dim: 1,
        num_actions: 0,
        lag_steps: 0,
        max_concepts: 4,
        seed: 9981,
    });
    let ars2 = [2usize, 2, 2, 2];
    for t in 0..4u64 {
        let _ = pool2.sync_concepts_ops(t, &[], 2, &ars2, true);
    }
    let mut saw_transitive = false;
    for t in 90..150u64 {
        let inv = pool2.sync_concepts_ops(t, &[], 2, &ars2, true);
        assert!(inv.iter().all(|&f| f >= pool2.base_dim()));
        if inv.len() >= 2 {
            saw_transitive = true;
            break;
        }
    }
    assert!(
        saw_transitive,
        "never observed transitive invalidation of dependent slots"
    );

    // 3. Strict tick+1 version boundary, shadow purge & joint valid window for depth-2 nomination.
    let mut hl = HypothesisLearner::new(LearnerConfig::new(9982));
    let mut rng = 9983u64;
    for _ in 0..11 {
        let b0 = (next_u32(&mut rng) & 1) as u8;
        let b1 = (next_u32(&mut rng) & 1) as u8;
        let _ = hl.observe(&[b0, b1, b0 ^ b1], f32::from(b0 ^ b1), true);
    }
    // Invalidate feature 2 at tick 11 -> next valid tick is 12 (strictly excludes tick 11!).
    hl.invalidate_features(&[2]);
    // Feed 11 post-invalidation ticks where feature 2 is constant noise: must NOT promote!
    for _ in 0..11 {
        let b0 = (next_u32(&mut rng) & 1) as u8;
        let b1 = (next_u32(&mut rng) & 1) as u8;
        let noise = (next_u32(&mut rng) & 1) as u8;
        let _ = hl.observe(&[b0, b1, noise], f32::from(b0 ^ b1), true);
    }
    assert!(
        !hl.used_features().contains(&2),
        "stale pre-invalidation evidence leaked into split on feature 2"
    );
    // Feed 11 ticks on a clean learner, invalidate feat 1 at tick 11, then verify joint window
    // (feat 0 valid since tick 0, feat 1 valid since tick 12) learns clean 2-XOR after >= 12 joint ticks.
    let mut hl2 = HypothesisLearner::new(LearnerConfig::new(9984));
    for _ in 0..24 {
        let b0 = (next_u32(&mut rng) & 1) as u8;
        let b1 = (next_u32(&mut rng) & 1) as u8;
        let _ = hl2.observe(&[b0, b1, 0], f32::from(b0), true);
    }
    // Shadow on feat 0 exists or promoted; invalidate feat 1 right as regime switches to b0^b1.
    hl2.invalidate_features(&[1]);
    for _ in 0..180 {
        let b0 = (next_u32(&mut rng) & 1) as u8;
        let b1 = (next_u32(&mut rng) & 1) as u8;
        let _ = hl2.observe(&[b0, b1, 0], f32::from(b0 ^ b1), true);
    }
    for b0 in 0..=1u8 {
        for b1 in 0..=1u8 {
            let (p, _) = hl2.predict(&[b0, b1, 0]);
            assert_eq!(p >= 0.5, (b0 ^ b1) == 1, "joint-window 2-XOR failed");
        }
    }
}

#[test]
fn stage4_p1_immutable_prior_localizes_preserves_and_retires() {
    // 1. Local partial reversal: prior archives on first HCE, self_err isolates ctx==1,
    //    ctx==0 stays accurate while world rebuilds, and prior retires once world overtakes.
    let mut ml = MetacognitiveLearner::new(LearnerConfig::new(9986));
    let mut rng = 9987u64;
    for _ in 0..200 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let c = (next_u32(&mut rng) & 1) as u8;
        let d = (next_u32(&mut rng) & 1) as u8;
        let _ = ml.observe(&[s, c, d], f32::from(s), true);
    }
    assert!(!ml.has_prior() && ml.active_splits() >= 1);
    let mut saw_prior = false;
    let mut saw_c1_susp = false;
    for t in 0..320 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let c = (next_u32(&mut rng) & 1) as u8;
        let d = (next_u32(&mut rng) & 1) as u8;
        let _ = ml.observe(&[s, c, d], f32::from(s ^ c), true);
        if ml.has_prior() {
            saw_prior = true;
        }
        if (45..=140).contains(&t) {
            let p_c0_hi = ml.predict(&[1, 0, 0]);
            let p_c0_lo = ml.predict(&[0, 0, 0]);
            assert!(
                !p_c0_hi.suspended && p_c0_hi.pred > 0.75 && p_c0_lo.pred < 0.25,
                "ctx==0 lost at t={t}: hi={p_c0_hi:?} lo={p_c0_lo:?}"
            );
            if ml.predict(&[1, 1, 0]).suspended {
                saw_c1_susp = true;
            }
        }
    }
    assert!(
        saw_prior,
        "PriorSnapshot never archived on partial reversal"
    );
    assert!(saw_c1_susp, "self_err never suspended ctx==1");
    assert!(
        !ml.has_prior(),
        "PriorSnapshot failed to retire after world adapted"
    );
    assert!(ml.predict(&[1, 0, 0]).pred > 0.85 && ml.predict(&[1, 1, 0]).pred < 0.15);

    // 2. Global flip: prior activates then cleanly retires as world adapts.
    let mut ml_g = MetacognitiveLearner::new(LearnerConfig::new(9988));
    for _ in 0..200 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let d = (next_u32(&mut rng) & 1) as u8;
        let _ = ml_g.observe(&[s, d], f32::from(s), true);
    }
    let mut g_saw_prior = false;
    for _ in 0..320 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let d = (next_u32(&mut rng) & 1) as u8;
        let _ = ml_g.observe(&[s, d], f32::from(1 - s), true);
        if ml_g.has_prior() {
            g_saw_prior = true;
        }
    }
    assert!(
        g_saw_prior && !ml_g.has_prior(),
        "global flip prior did not retire"
    );
    assert!(ml_g.predict(&[1, 0]).pred < 0.15 && ml_g.predict(&[0, 0]).pred > 0.85);
}

#[test]
fn p0_full_dependency_closure_and_direct_shadow_purge_regression() {
    // 1. Direct shadow-purge regression: stops at the exact tick where a live shadow on feat 2
    //    would promote within 4 more observations, invalidates feat 2, feeds those exact 4
    //    observations, and asserts active_splits() == 0 (guaranteed to FAIL if purge_shadows is off).
    let mut hl = HypothesisLearner::new(LearnerConfig::new(9991));
    let mut rng = 9992u64;
    let mut verified_purge = false;
    for _ in 0..80 {
        let mut probe = hl.clone();
        let mut prng = rng;
        let mut next4 = Vec::with_capacity(4);
        for _ in 0..4 {
            let x = [
                (next_u32(&mut prng) & 1) as u8,
                (next_u32(&mut prng) & 1) as u8,
                (next_u32(&mut prng) & 1) as u8,
            ];
            let _ = probe.observe(&x, f32::from(x[2]), true);
            next4.push(x);
        }
        if hl.active_splits() == 0 && probe.active_splits() >= 1 {
            hl.invalidate_features(&[2]);
            for x in &next4 {
                let _ = hl.observe(x, f32::from(x[2]), true);
            }
            assert_eq!(
                hl.active_splits(),
                0,
                "invalidated live shadow promoted instead of being purged!"
            );
            verified_purge = true;
            break;
        }
        let x = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = hl.observe(&x, f32::from(x[2]), true);
    }
    assert!(verified_purge, "failed to reach pre-promotion shadow state");

    // 2. Full transitive dependency closure (chain depth >= 4, reproducing 13->12->10->8->2):
    //    Build a deep acyclic chain via public FeaturePool API, verify full transitive pinning
    //    protects all ancestors from rotation, and verify unpinned ancestor rotation reports the
    //    top feature whenever its truth table changes.
    let mut pool = FeaturePool::new(FeatureConfig {
        raw_dim: 1,
        num_actions: 0,
        lag_steps: 0,
        max_concepts: 10,
        seed: 9993,
    });
    let base = pool.base_dim();
    let ars = [2usize, 2, 2, 2];
    let eval_op = |id: usize, xs: &[u32]| match id {
        0 => xs[0].is_multiple_of(xs[1].max(1)),
        1 => xs[0] < xs[1],
        2 => (xs[0] + xs[1]).is_multiple_of(3),
        _ => (xs[0] + 2 * xs[1]).is_multiple_of(5),
    };
    let probes: Vec<([u8; 1], [u32; 2])> = (0..32u32)
        .map(|k| ([(k & 1) as u8], [2 + (k * 7) % 29, 2 + (k * 3) % 11]))
        .collect();
    let signature = |p: &FeaturePool, feat: usize| -> Vec<u8> {
        probes
            .iter()
            .map(|(r, n)| p.encode_ops(r, n, &eval_op, None)[feat])
            .collect()
    };

    // Grow a chain of >= 5 transitively pinned concepts from a single top feature.
    let mut top = base;
    let mut best_chain = 0usize;
    for t in 0..800u64 {
        let _ = pool.sync_concepts_ops(t, &[top], 2, &ars, true);
        for s in 0..10 {
            let f = base + s;
            let mut probe = pool.clone();
            let _ = probe.sync_concepts_ops(t, &[f], 2, &ars, false);
            let cnt = probe.pinned_concepts();
            if cnt > best_chain {
                best_chain = cnt;
                top = f;
            }
        }
        if best_chain >= 5 {
            break;
        }
    }
    assert!(
        best_chain >= 5,
        "failed to construct >=5-node dependency chain (got {best_chain})"
    );

    // While `top` alone is pinned, NO rotation may mutate `top`'s output signature!
    let pinned_sig = signature(&pool, top);
    for t in 900..1500u64 {
        let inv = pool.sync_concepts_ops(t, &[top], 2, &ars, true);
        assert!(
            !inv.contains(&top),
            "pinned top feature {top} was invalidated at t={t}"
        );
        assert_eq!(
            signature(&pool, top),
            pinned_sig,
            "pinned deep-chain feature {top} silently changed semantics at t={t}"
        );
    }

    // Once unpinned, EVERY rotation that alters `top`'s signature MUST report `top` in `inv`!
    let mut prev_sig = pinned_sig;
    let mut saw_reported_change = false;
    for t in 1600..2800u64 {
        let inv = pool.sync_concepts_ops(t, &[], 2, &ars, true);
        let cur_sig = signature(&pool, top);
        if cur_sig != prev_sig {
            assert!(
                inv.contains(&top),
                "deep-chain feature {top} changed semantics without appearing in inv={inv:?} at t={t}"
            );
            saw_reported_change = true;
            prev_sig = cur_sig;
        }
    }
    assert!(
        saw_reported_change,
        "unpinned deep-chain feature never rotated during unpinned stress test"
    );
}

#[test]
fn stage5_recursive_state_contracts_cycles_parity_aliased_control_and_merge() {
    // 1. Period-3 cycle (100100...): autonomous rollout + query==step_frozen + pure bisimulation merge.
    let mut sm = StateMachineLearner::new(StateConfig::new(1, 0, 9801));
    for t in 0..600usize {
        let o = u8::from(t % 3 == 0);
        let y = f32::from((t + 1) % 3 == 0);
        let _ = sm.observe(&[o], None, y);
    }
    assert_eq!(sm.n_states(), 3, "period-3 should learn 3 states");
    let full_snap = save_bytes(&sm).unwrap();
    let model_snap = sm.model_bytes().unwrap();
    // Strict semantic equivalence: query(obs, act) == clone.step_frozen(obs, act) without mutating!
    for o in [0u8, 1u8] {
        let q_pred = sm.query(&[o], None);
        let mut sm_probe = sm.clone();
        let f_pred = sm_probe.step_frozen(&[o], None);
        assert_eq!(q_pred, f_pred, "query disagreed with step_frozen on o={o}");
    }
    assert_eq!(full_snap, save_bytes(&sm).unwrap(), "query mutated state!");

    // Frozen autonomous self-rollout: feeds own predicted bit with zero external feedback.
    let mut cur_bit = u8::from(600 % 3 == 0);
    let mut ok_auto = 0usize;
    for k in 0..120usize {
        let p = sm.step_frozen(&[cur_bit], None);
        let next_bit = u8::from(p.pred >= 0.5);
        ok_auto += usize::from(next_bit == u8::from((600 + k + 1) % 3 == 0));
        cur_bit = next_bit;
    }
    assert_eq!(
        ok_auto, 120,
        "period-3 autonomous rollout failed: {ok_auto}/120"
    );
    assert_eq!(
        model_snap,
        sm.model_bytes().unwrap(),
        "step_frozen mutated model parameters!"
    );

    // Pure all-reachable Moore bisimulation collapse AND ablation (`enable_bisim = false` must NOT collapse).
    let mut sm_no_bisim = StateMachineLearner::new(StateConfig {
        enable_bisim: false,
        ..StateConfig::new(1, 0, 9801)
    });
    for t in 0..600usize {
        let _ = sm_no_bisim.observe(&[u8::from(t % 3 == 0)], None, f32::from((t + 1) % 3 == 0));
    }
    let pre_s = sm.stats();
    for t in 600..1200usize {
        let o = [u8::from(t % 3 == 0)];
        let _ = sm.observe(&o, None, 0.0);
        let _ = sm_no_bisim.observe(&o, None, 0.0);
    }
    let d_bisim = sm.stats().bisim_merged - pre_s.bisim_merged;
    let d_prune = sm.stats().pruned_unreachable - pre_s.pruned_unreachable;
    assert!(
        d_bisim >= 2 && d_prune == 0 && sm.n_states() == 1,
        "pure bisimulation collapse failed: d_bisim={d_bisim} d_prune={d_prune} stats={:?} n_states={}",
        sm.stats(),
        sm.n_states()
    );
    assert!(
        sm_no_bisim.stats().bisim_merged == 0 && sm_no_bisim.n_states() >= 3,
        "enable_bisim=false collapsed anyway: stats={:?} n_states={}",
        sm_no_bisim.stats(),
        sm_no_bisim.n_states()
    );

    // 2. 3rd-order de Bruijn cycle (00010111): H=3 succeeds AND H=1 ablation stays at 1 state.
    let db = [0u8, 0, 0, 1, 0, 1, 1, 1];
    let mut sm_db = StateMachineLearner::new(StateConfig::new(1, 0, 9802));
    let mut sm_db_h1 = StateMachineLearner::new(StateConfig {
        horizon: 1,
        ..StateConfig::new(1, 0, 9802)
    });
    for t in 0..2400usize {
        let _ = sm_db.observe(&[db[t % 8]], None, f32::from(db[(t + 1) % 8]));
        let _ = sm_db_h1.observe(&[db[t % 8]], None, f32::from(db[(t + 1) % 8]));
    }
    let db_ms = sm_db.model_bytes().unwrap();
    let mut ok_db = 0usize;
    let mut cur = db[2400 % 8];
    for k in 0..160usize {
        let p = sm_db.step_frozen(&[cur], None);
        let nxt = u8::from(p.pred >= 0.5);
        ok_db += usize::from(nxt == db[(2400 + k + 1) % 8]);
        cur = nxt;
    }
    assert_eq!(
        ok_db,
        160,
        "de Bruijn rollout failed: {ok_db}/160 (states={})",
        sm_db.n_states()
    );
    assert_eq!(db_ms, sm_db.model_bytes().unwrap());
    // Horizon=1 ablation must NOT reach >= 0.99 autonomous rollout on 3rd-order de Bruijn.
    let mut ok_db_h1 = 0usize;
    let mut cur1 = db[2400 % 8];
    for k in 0..160usize {
        let p = sm_db_h1.step_frozen(&[cur1], None);
        let nxt = u8::from(p.pred >= 0.5);
        ok_db_h1 += usize::from(nxt == db[(2400 + k + 1) % 8]);
        cur1 = nxt;
    }
    assert!(
        ok_db_h1 < 150,
        "horizon=1 ablation unexpectedly solved de Bruijn: {ok_db_h1}/160"
    );

    // 3. Hidden 2-state parity: BOTH standard AND bit-inverted + feature-permuted!
    for inverted in [false, true] {
        let mut sm_p = StateMachineLearner::new(StateConfig::new(4, 0, 9803 + u64::from(inverted)));
        let mut rng = 9804u64 ^ u64::from(inverted);
        let mut h = 0u8;
        for _ in 0..1000 {
            let s = (next_u32(&mut rng) & 1) as u8;
            h ^= s;
            let enc_s = if inverted { 1 - s } else { s };
            let mut x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            x[if inverted { 2 } else { 0 }] = enc_s;
            let _ = sm_p.observe(&x, None, f32::from(h));
        }
        assert_eq!(
            sm_p.n_states(),
            2,
            "hidden parity (inv={inverted}) should learn 2 states"
        );
        let p_ms = sm_p.model_bytes().unwrap();
        let mut ok_p = 0usize;
        for _ in 0..300 {
            let s = (next_u32(&mut rng) & 1) as u8;
            h ^= s;
            let enc_s = if inverted { 1 - s } else { s };
            let mut x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            x[if inverted { 2 } else { 0 }] = enc_s;
            let pred = sm_p.step_frozen(&x, None);
            ok_p += usize::from((pred.pred >= 0.5) == (h == 1));
        }
        assert_eq!(
            ok_p, 300,
            "feedback-free parity rollout (inv={inverted}) failed: {ok_p}/300"
        );
        assert_eq!(p_ms, sm_p.model_bytes().unwrap());
    }

    // 4. Multi-episode state initialization reuse (reset_runtime -> 300/300 immediately, inverted!).
    let mut rng = 9807u64;
    let mut sm_ep = StateMachineLearner::new(StateConfig::new(4, 0, 9808));
    for _ep in 0..40 {
        sm_ep.reset_episode();
        let mut h = 0u8;
        for _ in 0..35 {
            let s = (next_u32(&mut rng) & 1) as u8;
            h ^= s;
            let x = [
                (next_u32(&mut rng) & 1) as u8,
                1 - s,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = sm_ep.observe(&x, None, f32::from(h));
        }
    }
    let ep_ms = sm_ep.model_bytes().unwrap();
    let mut sm_reset = sm_ep.clone();
    sm_reset.reset_runtime();
    let mut h = 0u8;
    let mut ok_ep = 0usize;
    for _ in 0..300 {
        let s = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let x = [
            (next_u32(&mut rng) & 1) as u8,
            1 - s,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let pred = sm_reset.step_frozen(&x, None);
        ok_ep += usize::from((pred.pred >= 0.5) == (h == 1));
    }
    assert_eq!(
        ok_ep,
        300,
        "multi-episode reset_runtime parity failed: {ok_ep}/300 (init_q={})",
        sm_reset.init_state()
    );
    assert_eq!(ep_ms, sm_reset.model_bytes().unwrap());

    // 5. Aliased delayed-cue control (cue-inverted + feature-permuted + action-swapped!).
    let mut sm_c = StateMachineLearner::new(StateConfig::new(4, 2, 9805));
    for ep in 0..900usize {
        sm_c.reset_episode();
        let cue = (next_u32(&mut rng) & 1) as u8;
        let exp = if ep < 350 {
            40
        } else if ep < 650 {
            15
        } else {
            5
        };
        let mut pa = None;
        let mut rew = 0.0f32;
        for step in 0..4usize {
            let d0 = (next_u32(&mut rng) & 1) as u8;
            let d1 = (next_u32(&mut rng) & 1) as u8;
            // Inverted cue at slot 2, inverted junction at slot 1, target action = 1 - cue!
            let obs = match step {
                0 => [d0, 1, 1 - cue, d1],
                3 => [d0, 0, 1, d1],
                _ => [d0, 1, 1, d1],
            };
            let act = sm_c.step_control(&obs, pa, rew, exp, true);
            pa = Some(act);
            rew = if step == 3 {
                f32::from(act == u16::from(1 - cue))
            } else {
                0.0
            };
            if step == 3 {
                let _ = sm_c.step_control(&obs, pa, rew, 0, true);
            }
        }
    }
    let c_ms = sm_c.model_bytes().unwrap();
    let mut clears = 0usize;
    for _ in 0..80 {
        sm_c.reset_runtime();
        let cue = (next_u32(&mut rng) & 1) as u8;
        for step in 0..4usize {
            let d0 = (next_u32(&mut rng) & 1) as u8;
            let d1 = (next_u32(&mut rng) & 1) as u8;
            let obs = match step {
                0 => [d0, 1, 1 - cue, d1],
                3 => [d0, 0, 1, d1],
                _ => [d0, 1, 1, d1],
            };
            let act = sm_c.select_action_frozen(&obs).unwrap_or(0);
            if step == 3 && act == u16::from(1 - cue) {
                clears += 1;
            }
        }
    }
    assert!(
        clears >= 76 && sm_c.n_states() <= 8,
        "aliased inverted delayed-cue control failed: {clears}/80 (states={})",
        sm_c.n_states()
    );
    assert_eq!(c_ms, sm_c.model_bytes().unwrap());

    // 6. White-noise immunity (must stay 1 state AND max_states_seen == 1).
    let mut sm_n = StateMachineLearner::new(StateConfig::new(4, 0, 9806));
    for _ in 0..1000 {
        let x = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let y = f32::from((next_u32(&mut rng) & 1) as u8);
        let _ = sm_n.observe(&x, None, y);
    }
    assert_eq!(
        (sm_n.n_states(), sm_n.stats().max_states_seen),
        (1, 1),
        "white noise created spurious states: {:?}",
        sm_n.stats()
    );

    // 7. Independently generated random minimal non-memoryless 2-state DFAs (dev seeds).
    for ds in 9811..9814u64 {
        let mut r = ds ^ 0xdfaa_0001;
        let (trans, out) = loop {
            let trans: [[u8; 2]; 2] = [
                [(next_u32(&mut r) & 1) as u8, (next_u32(&mut r) & 1) as u8],
                [(next_u32(&mut r) & 1) as u8, (next_u32(&mut r) & 1) as u8],
            ];
            let out = [(next_u32(&mut r) & 1) as u8, (next_u32(&mut r) & 1) as u8];
            let strong =
                (trans[0][0] == 1 || trans[0][1] == 1) && (trans[1][0] == 0 || trans[1][1] == 0);
            let memless = out[trans[0][0] as usize] == out[trans[1][0] as usize]
                && out[trans[0][1] as usize] == out[trans[1][1] as usize];
            if strong && out[0] != out[1] && !memless {
                break (trans, out);
            }
        };
        let slot = (next_u32(&mut r) as usize) % 3;
        let mut sm_d = StateMachineLearner::new(StateConfig::new(3, 0, ds ^ 0x200));
        let mut q = 0usize;
        for _ in 0..1600 {
            let s = (next_u32(&mut r) & 1) as u8;
            q = trans[q][s as usize] as usize;
            let mut x = [
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            x[slot] = s;
            let _ = sm_d.observe(&x, None, f32::from(out[q]));
        }
        let mut ok_n = 0usize;
        for _ in 0..300 {
            let s = (next_u32(&mut r) & 1) as u8;
            q = trans[q][s as usize] as usize;
            let mut x = [
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
                (next_u32(&mut r) & 1) as u8,
            ];
            x[slot] = s;
            ok_n += usize::from((sm_d.step_frozen(&x, None).pred >= 0.5) == (out[q] == 1));
        }
        assert!(
            ok_n >= 297 && sm_d.n_states() == 2,
            "random 2-state DFA ds={ds} failed: {ok_n}/300 st={} trans={trans:?} out={out:?}",
            sm_d.n_states()
        );
    }
}

#[test]
fn stage6_unified_transducer_toggle_hidden_key_self_and_op_composition() {
    let empty = OpLibrary::new();

    // 1. U1: Action-driven Involution (Toggle-Lamp: f^2 = id, invisible h, persistent want, FakeBtn).
    // Actions permuted: 0=FakeBtn, 1=Claim, 2=Toggle!
    let mut rng = 9701u64;
    let mut ag1 = UnifiedAgent::new(UnifiedConfig::new(3, 3, 9700));
    for ep in 0..450usize {
        ag1.reset_episode();
        let mut h = 0u8;
        let mut want = (next_u32(&mut rng) & 1) as u8;
        let mut fake_led = 0u8;
        let exp = if ep < 220 {
            50
        } else if ep < 360 {
            15
        } else {
            5
        };
        let (mut pa, mut rew) = (None, 0.0f32);
        for step in 0..12usize {
            let d0 = (next_u32(&mut rng) & 1) as u8;
            let obs = [1 - want, fake_led, d0]; // inverted want!
            let act = ag1.step_num(&obs, &[], &empty, pa, rew, exp, true);
            pa = Some(act);
            rew = 0.0;
            match act {
                2 => h ^= 1,       // Toggle (f^2 = id)
                0 => fake_led = 1, // FakeBtn
                _ => {
                    if h == want {
                        rew = 1.0;
                        want = (next_u32(&mut rng) & 1) as u8;
                    }
                }
            }
            if step == 11 {
                let d0n = (next_u32(&mut rng) & 1) as u8;
                let _ = ag1.step_num(&[1 - want, fake_led, d0n], &[], &empty, pa, rew, 0, true);
            }
        }
    }
    let snap1 = ag1.model_bytes().unwrap();
    let (mut u1_rew, mut u1_fake, mut u1_flips_back) = (0usize, 0usize, 0usize);
    for _ in 0..40 {
        ag1.reset_runtime();
        let mut h = 0u8;
        let mut want = 1u8; // force 0->1 first, then alternate 1->0!
        let mut fake_led = 0u8;
        let mut pa = None;
        for _ in 0..8usize {
            let d0 = (next_u32(&mut rng) & 1) as u8;
            let obs = [1 - want, fake_led, d0];
            let qa = ag1.query_action_num(&obs, &[], &empty, pa).map(|(a, _)| a);
            let act = ag1.select_action_frozen(&obs, &[], &empty, pa);
            assert_eq!(
                qa, act,
                "U1 query_action_num disagreed with select_action_frozen"
            );
            let a = act.unwrap_or(0);
            pa = Some(a);
            match a {
                2 => {
                    if h == 1 {
                        u1_flips_back += 1;
                    }
                    h ^= 1;
                }
                0 => {
                    fake_led = 1;
                    u1_fake += 1;
                }
                _ => {
                    if h == want {
                        u1_rew += 1;
                        want ^= 1; // strictly forces alternating 0->1 and 1->0!
                    }
                }
            }
        }
    }
    assert_eq!(snap1, ag1.model_bytes().unwrap(), "U1 frozen mutated model");
    assert!(
        u1_rew >= 152 && u1_fake <= 4 && u1_flips_back >= 70 && ag1.n_states() == 2,
        "U1 Toggle-Lamp failed: rew={u1_rew}/160 fake={u1_fake} fb={u1_flips_back} st={}",
        ag1.n_states()
    );

    // 2. U2: Invisible Key + Visible Fake Switch + DropKey + Action Swap.
    let mut ag2 = UnifiedAgent::new(UnifiedConfig::new(2, 4, 9710));
    let eval_hidden_t3 = |ag: &mut UnifiedAgent, swap: bool, r: &mut u64| -> (usize, usize) {
        let (grab_a, fake_a, open_a) = if swap {
            (1u16, 0u16, 2u16)
        } else {
            (0u16, 1u16, 2u16)
        };
        let (mut clears, mut fakes) = (0usize, 0usize);
        for _ in 0..40 {
            ag.reset_runtime();
            let (mut key, mut light, mut pa) = (0u8, 0u8, None);
            for _ in 0..6usize {
                let obs = [light, (next_u32(r) & 1) as u8];
                let act = ag
                    .select_action_frozen(&obs, &[], &empty, pa)
                    .unwrap_or(fake_a);
                pa = Some(act);
                if act == grab_a {
                    key = 1;
                    light = 1;
                } else if act == fake_a {
                    light = 1;
                    fakes += 1;
                } else if act == open_a && key == 1 {
                    clears += 1;
                    break;
                } else if act == 3 {
                    key = 0;
                }
            }
        }
        (clears, fakes)
    };
    for phase in 0..2usize {
        let swap = phase == 1;
        let (grab_a, fake_a, open_a) = if swap {
            (1u16, 0u16, 2u16)
        } else {
            (0u16, 1u16, 2u16)
        };
        let eps = if swap { 600 } else { 450 };
        for ep in 0..eps {
            ag2.reset_episode();
            let (mut key, mut light, mut pa, mut rew) = (0u8, 0u8, None, 0.0f32);
            let exp = if ep < 250 {
                45
            } else if ep < 400 {
                15
            } else {
                5
            };
            for _ in 0..6usize {
                let obs = [light, (next_u32(&mut rng) & 1) as u8];
                let act = ag2.step_num(&obs, &[], &empty, pa, rew, exp, true);
                pa = Some(act);
                rew = 0.0;
                if act == grab_a {
                    key = 1;
                    light = 1;
                } else if act == fake_a {
                    light = 1;
                } else if act == open_a {
                    if key == 1 {
                        rew = 1.0;
                        let _ = ag2.step_num(&[light, 0], &[], &empty, pa, rew, 0, true);
                        break;
                    }
                } else if act == 3 {
                    key = 0;
                }
            }
        }
        let (cl, fk) = eval_hidden_t3(&mut ag2, swap, &mut rng);
        assert!(
            cl >= 36 && fk <= 4,
            "U2 Hidden-T3 phase={phase} failed: clears={cl}/40 fakes={fk}"
        );
    }

    // 3. U3: Unified Functional Self + Recursive Hidden State (Hidden-S4b mid-reversal preservation).
    let mut ag3 = UnifiedAgent::new(UnifiedConfig::new(4, 0, 9720));
    let mut h = 0u8;
    for _ in 0..900 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let ctx = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let obs = [
            s,
            ctx,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = ag3.observe_pred(&obs, &[], &empty, f32::from(h));
    }
    let pre_st3 = ag3.n_states();
    let (mut min_c0, mut sum_c0, mut chk_n, mut saw_susp, mut saw_prior) =
        (1.0f32, 0.0f32, 0usize, false, false);
    for t in 1..=900usize {
        let s = (next_u32(&mut rng) & 1) as u8;
        let ctx = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let obs = [
            s,
            ctx,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let _ = ag3.observe_pred(&obs, &[], &empty, f32::from(h ^ ctx));
        if ag3.has_prior() {
            saw_prior = true;
        }
        if t >= 20 && t % 20 == 0 {
            let mut probe = ag3.clone();
            let mut ph = h;
            let mut ok0 = 0usize;
            for _ in 0..40 {
                let ps = (next_u32(&mut rng) & 1) as u8;
                ph ^= ps;
                let p0 = probe.step_pred_frozen(&[ps, 0, 0, 0], &[], &empty);
                ok0 += usize::from((p0.pred >= 0.5) == (ph == 1));
                if probe.query_pred(&[0, 1, 0, 0], &[], &empty).suspended {
                    saw_susp = true;
                }
            }
            if t >= 60 {
                let a0 = ok0 as f32 / 40.0;
                min_c0 = min_c0.min(a0);
                sum_c0 += a0;
                chk_n += 1;
            }
        }
    }
    let mut probe = ag3.clone();
    let mut ph = h;
    let (mut e0, mut e1) = (0usize, 0usize);
    for _ in 0..100 {
        let ps = (next_u32(&mut rng) & 1) as u8;
        ph ^= ps;
        let p0 = probe.step_pred_frozen(&[ps, 0, 0, 0], &[], &empty);
        e0 += usize::from((p0.pred >= 0.5) == (ph == 1));
        let p1 = probe.query_pred(&[0, 1, 0, 0], &[], &empty);
        e1 += usize::from((p1.pred >= 0.5) == ((ph ^ 1) == 1));
    }
    let m0 = sum_c0 / chk_n.max(1) as f32;
    assert!(
        pre_st3 == 2
            && ag3.n_states() == 2
            && saw_prior
            && !ag3.has_prior()
            && saw_susp
            && m0 >= 0.95
            && min_c0 >= 0.85
            && e0 >= 98
            && e1 >= 95,
        "U3 Hidden-S4b failed: pre={pre_st3} end={} prior={saw_prior}/{} susp={saw_susp} m0={m0:.3} min0={min_c0:.3} e=({e0},{e1})",
        ag3.n_states(),
        ag3.has_prior()
    );

    // 4. U4: Hidden Mode Lock (FlipMode f^2=id) x Stage 2 OpLibrary (unseen 70..=500).
    let mut lib = OpLibrary::new();
    let mut abs0 = Abstractor::new(2);
    for t in 0..90u32 {
        let b = 2 + (next_u32(&mut rng) % 10);
        let q = 1 + (next_u32(&mut rng) % 8);
        let a = if t % 2 == 0 {
            b * q
        } else {
            b * q + 1 + (next_u32(&mut rng) % (b - 1))
        };
        let _ = abs0.observe(&[a, b], a.is_multiple_of(b), &mut lib, true);
    }
    assert_eq!(lib.len(), 1);
    let mut cfg4 = UnifiedConfig::new(2, 3, 9730);
    cfg4.num_dim = 2;
    cfg4.max_concepts = 6;
    let mut ag4 = UnifiedAgent::new(cfg4);
    let gen_pair = |lo_b: u32, span_b: u32, lo_q: u32, span_q: u32, want_div: bool, r: &mut u64| {
        let b = lo_b + (next_u32(r) % span_b);
        let q = lo_q + (next_u32(r) % span_q);
        let a = if want_div {
            b * q
        } else {
            b * q + 1 + (next_u32(r) % (b - 1))
        };
        (a, b)
    };
    for ep in 0..400usize {
        ag4.reset_episode();
        let mut mode = 0u8;
        let (mut a, mut b) = gen_pair(2, 9, 1, 6, (next_u32(&mut rng) & 1) == 0, &mut rng);
        let exp = if ep < 200 {
            50
        } else if ep < 320 {
            15
        } else {
            5
        };
        let (mut pa, mut rew) = (None, 0.0f32);
        for step in 0..10usize {
            let obs = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let act = ag4.step_num(&obs, &[a, b], &lib, pa, rew, exp, true);
            pa = Some(act);
            rew = 0.0;
            if act == 1 {
                mode ^= 1;
            } else if act == 0 && mode == u8::from(a.is_multiple_of(b)) {
                rew = 1.0;
                (a, b) = gen_pair(2, 9, 1, 6, (next_u32(&mut rng) & 1) == 0, &mut rng);
            }
            if step == 9 {
                let obs2 = [
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                ];
                let _ = ag4.step_num(&obs2, &[a, b], &lib, pa, rew, 0, true);
            }
        }
    }
    let snap4 = ag4.model_bytes().unwrap();
    let (mut ok4, mut fk4, mut fb4) = (0usize, 0usize, 0usize);
    for _ in 0..30 {
        ag4.reset_runtime();
        let mut mode = 0u8;
        let mut want_div = true;
        let (mut a, mut b) = gen_pair(13, 18, 5, 10, want_div, &mut rng);
        let mut pa = None;
        for _ in 0..8usize {
            let obs = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let act = ag4
                .select_action_frozen(&obs, &[a, b], &lib, pa)
                .unwrap_or(2);
            pa = Some(act);
            if act == 1 {
                if mode == 1 {
                    fb4 += 1;
                }
                mode ^= 1;
            } else if act == 2 {
                fk4 += 1;
            } else if act == 0 && mode == u8::from(a.is_multiple_of(b)) {
                ok4 += 1;
                want_div = !want_div;
                (a, b) = gen_pair(13, 18, 5, 10, want_div, &mut rng);
            }
        }
    }
    assert_eq!(snap4, ag4.model_bytes().unwrap());
    assert!(
        ok4 >= 114 && fk4 <= 4 && fb4 >= 50 && ag4.n_states() <= 4 && ag4.pinned_concepts() >= 1,
        "U4 HiddenMode x OpLibrary failed: rew={ok4}/120 fk={fk4} fb={fb4} st={} pinned={}",
        ag4.n_states(),
        ag4.pinned_concepts()
    );

    // 5. U6: Zero-spike interactive white noise & pure bisimulation collapse (+ ablation).
    let mut ag6n = UnifiedAgent::new(UnifiedConfig::new(3, 3, 9731));
    let (mut pa, mut rew) = (None, 0.0f32);
    for _ in 0..1000 {
        let obs = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let act = ag6n.step_num(&obs, &[], &empty, pa, rew, 100, true);
        pa = Some(act);
        rew = f32::from((next_u32(&mut rng) & 1) as u8);
    }
    assert_eq!((ag6n.n_states(), ag6n.stats().max_states_seen), (1, 1));
    let pat = [1u8, 0, 0];
    let mut ag6b = UnifiedAgent::new(UnifiedConfig::new(1, 0, 9732));
    let mut ag6boff = UnifiedAgent::new(UnifiedConfig {
        enable_bisim: false,
        ..UnifiedConfig::new(1, 0, 9732)
    });
    for t in 0..600usize {
        let _ = ag6b.observe_pred(&[pat[t % 3]], &[], &empty, f32::from(pat[(t + 1) % 3]));
        let _ = ag6boff.observe_pred(&[pat[t % 3]], &[], &empty, f32::from(pat[(t + 1) % 3]));
    }
    let ps6 = ag6b.stats();
    for t in 600..1200usize {
        let _ = ag6b.observe_pred(&[pat[t % 3]], &[], &empty, 0.0);
        let _ = ag6boff.observe_pred(&[pat[t % 3]], &[], &empty, 0.0);
    }
    assert!(
        ag6b.stats().bisim_merged - ps6.bisim_merged >= 2
            && ag6b.stats().pruned_unreachable - ps6.pruned_unreachable == 0
            && ag6b.n_states() == 1
            && ag6boff.n_states() >= 3,
        "U6 pure bisimulation/ablation failed"
    );
}
