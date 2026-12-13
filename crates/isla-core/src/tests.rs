use crate::expr::next_u32;
use crate::{
    Abstractor, BinOp, BoolExpr, CausalAgent, CmpOp, EvidenceGate, FeatureConfig, FeaturePool,
    FrontierTracker, HypothesisLearner, LearnerConfig, MetacognitiveLearner, NumExpr, OpLibrary,
    load_bytes, save_bytes,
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
        "honest source damaged: p_ro={p_ro:?} honest={honest_pred:?} liar={liar_pred:?} w_splits={} w_promos={} w_merges={} w_rules={:?} s_rules={:?}",
        ml.world.active_splits(),
        ml.world.stats().0,
        ml.world.stats().1,
        ml.world.rules(),
        ml.self_err.rules(),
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
    assert_eq!(ag.reward_learner.world.active_splits(), 0);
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
