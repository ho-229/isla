//! Section 2 hard architectural invariant checks (`isla-lab verify`).

use isla_core::expr::next_u32;
use isla_core::relation::affine::RlsAffine;
use isla_core::{
    Abstractor, CausalAgent, EquivState, FeatureConfig, FeaturePool, FrontierTracker, HypId,
    HypothesisLearner, LearnerConfig, LearningValueProbe, MetaRegulator, MetacognitiveLearner,
    ModeGraph, ModeRule, OpLibrary, Perm, RelationAgent, RelationConfig, StateConfig, StateInput,
    StateMachineLearner, StateMode, ThinkPolicy, TransKey, UnifiedAgent, UnifiedConfig, load_bytes,
    save_bytes,
};

pub fn run_verify() -> bool {
    println!("=== ISLA v2 Hard Architectural Invariant Verification ===");
    let c1 = check_readonly_and_checkpoint();
    let c2 = check_actionless_credit_boundary();
    let c3 = check_white_noise_and_noisy_tv();
    let c4 = check_stage4_p0_p1_invariants();
    let c5 = check_stage5_recursive_state_contracts();
    let c6 = check_stage6_unified_transducer_contracts();
    let c7 = check_stage7_relation_contracts();
    let c71 = check_stage7_1_lifecycle_contracts();
    let c80 = check_stage8_0_identity_and_coexistence();
    let c81 = check_stage8_1_visibility_and_cont_equiv();
    let c82 = check_stage8_2_reversibility();
    let c9 = check_stage9_budget_and_recurrence();
    let c91 = check_stage9_1_compound_and_deps();
    let c10 = check_stage10_metacognition();
    let all =
        c1 && c2 && c3 && c4 && c5 && c6 && c7 && c71 && c80 && c81 && c82 && c9 && c91 && c10;
    println!(
        "VERIFY SUMMARY: readonly+checkpoint={} actionless={} noise_immunity={} stage4_p0_p1={} stage5_state={} stage6_unified={} stage7_relation={} stage7_1_lifecycle={} stage8_0_coexistence={} stage8_1_visibility={} stage8_2_reversibility={} stage9_budget_recurrence={} stage9_1_compound_deps={} stage10_metacognition={} => {}",
        ok_str(c1),
        ok_str(c2),
        ok_str(c3),
        ok_str(c4),
        ok_str(c5),
        ok_str(c6),
        ok_str(c7),
        ok_str(c71),
        ok_str(c80),
        ok_str(c81),
        ok_str(c82),
        ok_str(c9),
        ok_str(c91),
        ok_str(c10),
        if all { "PASS" } else { "FAIL" }
    );
    all
}

fn ok_str(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}

fn check_readonly_and_checkpoint() -> bool {
    let mut ml = MetacognitiveLearner::new(LearnerConfig::new(9950));
    let mut rng = 9951u64;
    for _ in 0..150 {
        let x: Vec<u8> = (0..6).map(|_| (next_u32(&mut rng) & 1) as u8).collect();
        let _ = ml.observe(&x, f32::from(x[0] ^ x[1]), true);
    }
    let before = save_bytes(&ml).unwrap();
    let _ = ml.predict(&[1, 0, 1, 0, 1, 0]);
    let _ = ml.frontier_predictions(&[1, 0, 1, 0, 1, 0], 6);
    if before != save_bytes(&ml).unwrap() {
        println!("  [FAIL] MetacognitiveLearner read-only query mutated state");
        return false;
    }
    let mut ml_copy: MetacognitiveLearner = load_bytes(&before).unwrap();
    for _ in 0..100 {
        let x: Vec<u8> = (0..6).map(|_| (next_u32(&mut rng) & 1) as u8).collect();
        let y = f32::from(x[0] ^ x[1]);
        if ml.observe(&x, y, true) != ml_copy.observe(&x, y, true) {
            println!("  [FAIL] MetacognitiveLearner checkpoint continuation diverged");
            return false;
        }
    }
    if save_bytes(&ml).unwrap() != save_bytes(&ml_copy).unwrap() {
        println!("  [FAIL] MetacognitiveLearner post-checkpoint state bytes diverged");
        return false;
    }

    let mut ag = CausalAgent::new(3, 4, 9952);
    for t in 0..60u64 {
        let s = [(t & 1) as u8, ((t >> 1) & 1) as u8, ((t >> 2) & 1) as u8];
        let a = ag.step(&s, Some((t % 4) as u16), f32::from(s[0]), 25, true);
        let _ = a;
    }
    let ag_bytes = save_bytes(&ag).unwrap();
    let _ = ag.query_action(&[0, 1, 0]);
    let _ = ag.query_epistemic_action(&[1, 1, 0]);
    if ag_bytes != save_bytes(&ag).unwrap() {
        println!("  [FAIL] CausalAgent read-only query mutated state");
        return false;
    }
    let mut ag_copy: CausalAgent = load_bytes(&ag_bytes).unwrap();
    for t in 60..110u64 {
        let s = [(t & 1) as u8, ((t >> 1) & 1) as u8, ((t >> 2) & 1) as u8];
        let a1 = ag.step(&s, Some((t % 4) as u16), f32::from(s[0]), 15, true);
        let a2 = ag_copy.step(&s, Some((t % 4) as u16), f32::from(s[0]), 15, true);
        if a1 != a2 {
            println!("  [FAIL] CausalAgent checkpoint continuation diverged");
            return false;
        }
    }
    if save_bytes(&ag).unwrap() != save_bytes(&ag_copy).unwrap() {
        println!("  [FAIL] CausalAgent post-checkpoint state bytes diverged");
        return false;
    }

    let mut lib = OpLibrary::new();
    let mut abs = Abstractor::new(2);
    for t in 0..70u32 {
        let b = 2 + (t % 7);
        let a = if t % 2 == 0 { b * 3 } else { b * 3 + 1 };
        let _ = abs.observe(&[a, b], a.is_multiple_of(b), &mut lib, true);
    }
    let abs_snap = save_bytes(&abs).unwrap();
    let _ = abs.predict(&[15, 5], &lib);
    let _ = abs.select_query(&[None, Some(vec![15, 5])], &lib);
    if abs_snap != save_bytes(&abs).unwrap() {
        println!("  [FAIL] Abstractor read-only query mutated state");
        return false;
    }
    let mut abs_copy: Abstractor = load_bytes(&abs_snap).unwrap();
    let mut lib_copy: OpLibrary = load_bytes(&save_bytes(&lib).unwrap()).unwrap();
    for t in 70..100u32 {
        let b = 2 + (t % 7);
        let a = if t % 2 == 0 { b * 4 } else { b * 4 + 1 };
        if abs.observe(&[a, b], a.is_multiple_of(b), &mut lib, true)
            != abs_copy.observe(&[a, b], a.is_multiple_of(b), &mut lib_copy, true)
        {
            println!("  [FAIL] Abstractor checkpoint continuation diverged");
            return false;
        }
    }
    if save_bytes(&abs).unwrap() != save_bytes(&abs_copy).unwrap() {
        println!("  [FAIL] Abstractor post-checkpoint state bytes diverged");
        return false;
    }

    // Stage 3 CausalAgent with concepts & OpLibrary read-only + checkpoint byte parity.
    let mut s3 = CausalAgent::with_concepts(2, 2, 2, 6, 9955);
    for t in 0..50u32 {
        let s = [(t & 1) as u8, ((t >> 1) & 1) as u8];
        let _ = s3.step_num(&s, &[12 + t, 3], &lib, Some((t % 2) as u16), 1.0, 20, true);
    }
    let s3_snap = save_bytes(&s3).unwrap();
    let _ = s3.query_action_num(&[1, 0], &[18, 3], &lib);
    if s3_snap != save_bytes(&s3).unwrap() {
        println!("  [FAIL] Stage 3 CausalAgent read-only query mutated state");
        return false;
    }
    let mut s3_copy: CausalAgent = load_bytes(&s3_snap).unwrap();
    for t in 50..80u32 {
        let s = [(t & 1) as u8, ((t >> 1) & 1) as u8];
        let a1 = s3.step_num(&s, &[12 + t, 3], &lib, Some((t % 2) as u16), 1.0, 10, true);
        let a2 = s3_copy.step_num(&s, &[12 + t, 3], &lib, Some((t % 2) as u16), 1.0, 10, true);
        if a1 != a2 {
            println!("  [FAIL] Stage 3 CausalAgent checkpoint continuation diverged");
            return false;
        }
    }
    if save_bytes(&s3).unwrap() != save_bytes(&s3_copy).unwrap() {
        println!("  [FAIL] Stage 3 CausalAgent post-checkpoint state bytes diverged");
        return false;
    }
    println!(
        "  [PASS] Read-only queries and mid-run checkpoints are byte-exact (Stage 1 + Stage 2 + Stage 3)"
    );
    true
}

fn check_actionless_credit_boundary() -> bool {
    let mut pool = FeaturePool::new(FeatureConfig {
        raw_dim: 4,
        num_actions: 4,
        lag_steps: 3,
        max_concepts: 0,
        seed: 9953,
    });
    pool.advance(None);
    let enc = pool.encode(&[1, 0, 1, 0], None);
    if !enc[4..].iter().all(|&b| b == 0) {
        println!("  [FAIL] FeaturePool wrote nonzero action bits for None");
        return false;
    }
    let mut ag = CausalAgent::new(3, 4, 9954);
    for t in 0..80 {
        let s = [(t & 1) as u8, 1, 0];
        let _ = ag.step(&s, None, 1.0, 0, true);
    }
    let (splits, _, _, proms) = ag.reward_diagnostics();
    if splits != 0 || proms != 0 {
        println!("  [FAIL] CausalAgent learned from prev_action = None");
        return false;
    }
    println!("  [PASS] Zero action credit without executed action");
    true
}

fn check_white_noise_and_noisy_tv() -> bool {
    for seed in 9960..9966u64 {
        let mut hl = HypothesisLearner::new(LearnerConfig::new(seed));
        let mut rng = seed ^ 0xbeef_1234;
        for _ in 0..400 {
            let x: Vec<u8> = (0..16).map(|_| (next_u32(&mut rng) & 1) as u8).collect();
            let y = f32::from((next_u32(&mut rng) & 1) as u8);
            let _ = hl.observe(&x, y, true);
        }
        if hl.active_splits() != 0 {
            println!(
                "  [FAIL] White noise created {} splits on seed {seed}",
                hl.active_splits()
            );
            return false;
        }
    }
    let ft = FrontierTracker::new(3);
    if ft.disagreement(&[0.5, 0.5, 0.5]) != 0.0 {
        println!("  [FAIL] Noisy-TV had nonzero frontier disagreement");
        return false;
    }
    println!("  [PASS] White-noise splits == 0 across 6 seeds & Noisy-TV disagreement == 0.0");
    true
}

fn check_stage4_p0_p1_invariants() -> bool {
    // 1. P0 transitive invalidation & shadow purge.
    let mut pool = FeaturePool::new(FeatureConfig {
        raw_dim: 1,
        num_actions: 0,
        lag_steps: 0,
        max_concepts: 4,
        seed: 9970,
    });
    let ars = [2usize, 2, 2, 2];
    for t in 0..4u64 {
        let _ = pool.sync_concepts_ops(t, &[], 2, &ars, true);
    }
    let mut transitive_ok = false;
    for t in 90..150u64 {
        if pool.sync_concepts_ops(t, &[], 2, &ars, true).len() >= 2 {
            transitive_ok = true;
            break;
        }
    }
    if !transitive_ok {
        println!("  [FAIL] P0 transitive invalidation did not report dependent slots");
        return false;
    }

    // 2. P1 active-prior read-only predict & mid-run checkpoint byte parity.
    let mut ml = MetacognitiveLearner::new(LearnerConfig::new(9971));
    let mut rng = 9972u64;
    for _ in 0..200 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let c = (next_u32(&mut rng) & 1) as u8;
        let _ = ml.observe(&[s, c, 0], f32::from(s), true);
    }
    for _ in 0..45 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let c = (next_u32(&mut rng) & 1) as u8;
        let _ = ml.observe(&[s, c, 0], f32::from(s ^ c), true);
    }
    if !ml.has_prior() {
        println!("  [FAIL] P1 PriorSnapshot did not activate under partial reversal");
        return false;
    }
    let snap = save_bytes(&ml).unwrap();
    let _ = ml.predict(&[1, 0, 0]);
    let _ = ml.predict(&[1, 1, 0]);
    let _ = ml.frontier_predictions(&[1, 0, 0], 3);
    if snap != save_bytes(&ml).unwrap() {
        println!("  [FAIL] P1 active-prior read-only predict mutated state");
        return false;
    }
    let mut ml_copy: MetacognitiveLearner = load_bytes(&snap).unwrap();
    for _ in 0..80 {
        let s = (next_u32(&mut rng) & 1) as u8;
        let c = (next_u32(&mut rng) & 1) as u8;
        let y = f32::from(s ^ c);
        if ml.observe(&[s, c, 0], y, true) != ml_copy.observe(&[s, c, 0], y, true) {
            println!("  [FAIL] P1 active-prior checkpoint continuation diverged");
            return false;
        }
    }
    if save_bytes(&ml).unwrap() != save_bytes(&ml_copy).unwrap() {
        println!("  [FAIL] P1 active-prior post-checkpoint state bytes diverged");
        return false;
    }
    println!(
        "  [PASS] Stage 4 P0 transitive invalidation & P1 active-prior read-only/checkpoint parity"
    );
    true
}

fn check_stage5_recursive_state_contracts() -> bool {
    let mut sm = StateMachineLearner::new(StateConfig::new(1, 0, 9975));
    for t in 0..400usize {
        let _ = sm.observe(&[u8::from(t % 3 == 0)], None, f32::from((t + 1) % 3 == 0));
    }
    if sm.n_states() < 2 {
        println!("  [FAIL] StateMachineLearner did not learn states in verify");
        return false;
    }
    // 1. Read-only query must mutate neither model nor runtime state AND match step_frozen(obs, act).
    let full = save_bytes(&sm).unwrap();
    for o in [0u8, 1u8] {
        let qp = sm.query(&[o], None);
        let mut probe = sm.clone();
        let fp = probe.step_frozen(&[o], None);
        if qp != fp {
            println!(
                "  [FAIL] StateMachineLearner::query disagreed with step_frozen on o={o}: {qp:?} vs {fp:?}"
            );
            return false;
        }
    }
    if full != save_bytes(&sm).unwrap() {
        println!("  [FAIL] StateMachineLearner::query mutated state");
        return false;
    }
    // 2. step_frozen must advance running state while keeping model_bytes() byte-exact.
    let m_snap = sm.model_bytes().unwrap();
    let mut saw_change = false;
    let init_q = sm.current_state();
    for t in 0..12usize {
        let _ = sm.step_frozen(&[u8::from(t % 3 == 0)], None);
        if sm.current_state() != init_q {
            saw_change = true;
        }
    }
    if !saw_change || m_snap != sm.model_bytes().unwrap() {
        println!("  [FAIL] StateMachineLearner::step_frozen violated parameter invariance");
        return false;
    }
    // 3. Mid-run checkpoint byte-exact continuation.
    let mut sm_a: StateMachineLearner = load_bytes(&full).unwrap();
    let mut sm_b: StateMachineLearner = load_bytes(&full).unwrap();
    for t in 400..480usize {
        let o = [u8::from(t % 3 == 0)];
        let y = f32::from((t + 1) % 3 == 0);
        if sm_a.observe(&o, None, y) != sm_b.observe(&o, None, y) {
            println!("  [FAIL] StateMachineLearner checkpoint continuation diverged");
            return false;
        }
    }
    if save_bytes(&sm_a).unwrap() != save_bytes(&sm_b).unwrap() {
        println!("  [FAIL] StateMachineLearner post-checkpoint bytes diverged");
        return false;
    }
    // 4. Zero action credit when prev_act = None in step_control.
    let mut ctrl = StateMachineLearner::new(StateConfig::new(2, 2, 9976));
    for t in 0..80usize {
        let _ = ctrl.step_control(&[(t & 1) as u8, 1], None, 1.0, 0, true);
    }
    if ctrl.n_states() != 1 || ctrl.stats().promotions != 0 || ctrl.stats().bisim_merged != 0 {
        println!("  [FAIL] StateMachineLearner::step_control learned with prev_act = None");
        return false;
    }
    println!(
        "  [PASS] Stage 5 StateMachineLearner triple contract (query / step_frozen / checkpoint / actionless)"
    );
    true
}

fn check_stage6_unified_transducer_contracts() -> bool {
    let empty = OpLibrary::new();
    let mut ag = UnifiedAgent::new(UnifiedConfig::new(1, 0, 9977));
    for t in 0..400usize {
        let _ = ag.observe_pred(
            &[u8::from(t % 3 == 0)],
            &[],
            &empty,
            f32::from((t + 1) % 3 == 0),
        );
    }
    if ag.n_states() < 2 {
        println!("  [FAIL] UnifiedAgent did not learn states in verify");
        return false;
    }
    // 1. Read-only query_pred must equal clone().step_pred_frozen() AND mutate zero bytes.
    let full = save_bytes(&ag).unwrap();
    for o in [0u8, 1u8] {
        let qp = ag.query_pred(&[o], &[], &empty);
        let fp = ag.clone().step_pred_frozen(&[o], &[], &empty);
        if qp != fp {
            println!("  [FAIL] UnifiedAgent::query_pred disagreed with step_pred_frozen on o={o}");
            return false;
        }
    }
    if full != save_bytes(&ag).unwrap() {
        println!("  [FAIL] UnifiedAgent::query_pred mutated state");
        return false;
    }
    // 2. step_pred_frozen advances cur_q while keeping model_bytes() byte-exact.
    let m_snap = ag.model_bytes().unwrap();
    let init_q = ag.current_state();
    let mut saw_change = false;
    for t in 0..12usize {
        let _ = ag.step_pred_frozen(&[u8::from(t % 3 == 0)], &[], &empty);
        if ag.current_state() != init_q {
            saw_change = true;
        }
    }
    if !saw_change || m_snap != ag.model_bytes().unwrap() {
        println!("  [FAIL] UnifiedAgent::step_pred_frozen violated parameter invariance");
        return false;
    }
    // 3. Mid-run checkpoint byte-exact continuation.
    let mut ag_a: UnifiedAgent = load_bytes(&full).unwrap();
    let mut ag_b: UnifiedAgent = load_bytes(&full).unwrap();
    for t in 400..480usize {
        let o = [u8::from(t % 3 == 0)];
        let y = f32::from((t + 1) % 3 == 0);
        if ag_a.observe_pred(&o, &[], &empty, y) != ag_b.observe_pred(&o, &[], &empty, y) {
            println!("  [FAIL] UnifiedAgent checkpoint continuation diverged");
            return false;
        }
    }
    if save_bytes(&ag_a).unwrap() != save_bytes(&ag_b).unwrap() {
        println!("  [FAIL] UnifiedAgent post-checkpoint bytes diverged");
        return false;
    }
    // 4. Zero action/state credit when prev_act = None in step_num & query_action_num == select_action_frozen.
    let mut ctrl = UnifiedAgent::new(UnifiedConfig::new(2, 3, 9978));
    for t in 0..80usize {
        let o = [(t & 1) as u8, 1];
        let qa = ctrl.query_action_num(&o, &[], &empty, None).map(|(a, _)| a);
        let fa = ctrl.clone().select_action_frozen(&o, &[], &empty, None);
        if qa != fa {
            println!("  [FAIL] UnifiedAgent::query_action_num disagreed with select_action_frozen");
            return false;
        }
        let _ = ctrl.step_num(&o, &[], &empty, None, 1.0, 0, true);
    }
    if ctrl.n_states() != 1
        || ctrl.stats().promotions != 0
        || ctrl.stats().bisim_merged != 0
        || ctrl.reward_diagnostics().0 != 0
    {
        println!("  [FAIL] UnifiedAgent::step_num learned with prev_act = None");
        return false;
    }
    println!(
        "  [PASS] Stage 6 UnifiedAgent triple contract (query==frozen / model_bytes / checkpoint / actionless)"
    );
    true
}

fn check_stage7_relation_contracts() -> bool {
    let mut ag = RelationAgent::new(RelationConfig::binary(0, 1, 0, 9690));
    for t in 0..450usize {
        let o = [u8::from(t % 3 == 0)];
        let y = [f64::from(u8::from((t + 1) % 3 == 0))];
        let _ = ag.observe(&[], &o, None, None, Some(&y), true);
    }
    if ag.n_modes() < 2 {
        println!("  [FAIL] RelationAgent did not learn modes in verify");
        return false;
    }
    let full = save_bytes(&ag).unwrap();
    for o in [0u8, 1u8] {
        let qp = ag.query(&[], &[o], None, None);
        let fp = ag.clone().step_frozen(&[], &[o], None, None);
        if qp != fp {
            println!("  [FAIL] RelationAgent::query disagreed with step_frozen on o={o}");
            return false;
        }
    }
    if full != save_bytes(&ag).unwrap() {
        println!("  [FAIL] RelationAgent::query mutated state");
        return false;
    }
    let m_snap = ag.model_bytes().unwrap();
    let mut saw_mode_change = false;
    let first_m = ag.query(&[], &[0], None, None).mode;
    for t in 0..12usize {
        let p = ag.step_frozen(&[], &[u8::from(t % 3 == 0)], None, None);
        if p.mode != first_m {
            saw_mode_change = true;
        }
    }
    if !saw_mode_change || m_snap != ag.model_bytes().unwrap() {
        println!("  [FAIL] RelationAgent::step_frozen violated model_bytes invariance");
        return false;
    }
    let mut ag_a: RelationAgent = load_bytes(&full).unwrap();
    let mut ag_b: RelationAgent = load_bytes(&full).unwrap();
    for t in 450..530usize {
        let o = [u8::from(t % 3 == 0)];
        let y = [f64::from(u8::from((t + 1) % 3 == 0))];
        if ag_a.observe(&[], &o, None, None, Some(&y), true)
            != ag_b.observe(&[], &o, None, None, Some(&y), true)
        {
            println!("  [FAIL] RelationAgent checkpoint continuation diverged");
            return false;
        }
    }
    if save_bytes(&ag_a).unwrap() != save_bytes(&ag_b).unwrap() {
        println!("  [FAIL] RelationAgent post-checkpoint bytes diverged");
        return false;
    }
    let mut ctrl = RelationAgent::new(RelationConfig::binary(0, 2, 2, 9691));
    for t in 0..80usize {
        let o = [(t & 1) as u8, 1];
        let qa = ctrl.query_action(&[], &o, None);
        let fa = ctrl.clone().select_action_frozen(&[], &o, None);
        if qa != fa {
            println!("  [FAIL] RelationAgent::query_action != select_action_frozen");
            return false;
        }
        let _ = ctrl.step_control(&[], &o, None, 1.0, 0, true);
    }
    let st = ctrl.stats();
    if st.n_modes != 1 || st.promoted_relations != 0 || st.bisim_merged != 0 {
        println!("  [FAIL] RelationAgent::step_control learned with prev_act = None");
        return false;
    }
    println!(
        "  [PASS] Stage 7 RelationAgent triple contract (query==frozen / model_bytes / checkpoint / actionless)"
    );
    true
}

fn check_stage7_1_lifecycle_contracts() -> bool {
    let mut rng = 9590u64;
    let gauss = |r: &mut u64| -> f64 {
        let u1 = (f64::from(next_u32(r)) + 1.0) / (f64::from(u32::MAX) + 2.0);
        let u2 = (f64::from(next_u32(r)) + 1.0) / (f64::from(u32::MAX) + 2.0);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };

    // 1. Single-update-per-sample on GeoPredicate promotion + zero Think leakage before promotion.
    let mut ag_g = RelationAgent::new(RelationConfig::binary(3, 0, 0, 9591));
    let mut saw_geo_promo = false;
    for t in 0..500u64 {
        let x = [gauss(&mut rng), gauss(&mut rng), gauss(&mut rng)];
        let y = [f64::from(u8::from(x[0] > 0.0))];
        let pre_prom = ag_g.stats().promoted_predicates;
        if pre_prom == 0 {
            let p_pos = ag_g.query(&[3.0, 0.0, 0.0], &[], None, None).values[0];
            let p_neg = ag_g.query(&[-3.0, 0.0, 0.0], &[], None, None).values[0];
            if (p_pos - p_neg).abs() > 1e-12 {
                println!(
                    "  [FAIL] Stage 7.1 Think GeoPredicate leaked into output before promotion"
                );
                return false;
            }
        }
        let _ = ag_g.observe(&x, &[], None, None, Some(&y), true);
        if ag_g.stats().promoted_predicates > pre_prom {
            let cnt = ag_g.active_geo_update_count();
            if cnt > t + 1 {
                println!("  [FAIL] Stage 7.1 GeoPredicate double-updated on promotion tick");
                return false;
            }
            // Next single step must increment update_count by at most 1.
            let x2 = [gauss(&mut rng), gauss(&mut rng), gauss(&mut rng)];
            let y2 = [f64::from(u8::from(x2[0] > 0.0))];
            let _ = ag_g.observe(&x2, &[], None, None, Some(&y2), true);
            if ag_g.active_geo_update_count() != cnt + 1 {
                println!("  [FAIL] Stage 7.1 post-promotion update count diverged");
                return false;
            }
            saw_geo_promo = true;
            break;
        }
    }
    if !saw_geo_promo {
        println!("  [FAIL] Stage 7.1 GeoPredicate failed to promote in verify");
        return false;
    }

    // 2. Scale invariance (1e-3x and 1e+3x) on continuous 2D hidden dynamics discovery.
    for scale in [1e-3f64, 1e3f64] {
        let mut ag_s = RelationAgent::new(RelationConfig::continuous(2, 3, 2, 2, 9592));
        let (mut q, mut pa) = (0u8, None);
        for _ in 0..900 {
            let p = (next_u32(&mut rng) & 1) as u8;
            q ^= p;
            let disc = [
                p,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let a = (next_u32(&mut rng) & 1) as u16;
            let s = (if q == 0 { 1.0 } else { -1.0 }) * (if a == 1 { 1.0 } else { -1.0 });
            let dx = [scale * s, scale * 0.5 * s];
            let _ = ag_s.observe(&[0.0, 0.0], &disc, pa, Some(a), Some(&dx), true);
            pa = Some(a);
        }
        if ag_s.n_modes() != 2 {
            println!(
                "  [FAIL] Stage 7.1 scale={scale} failed mode discovery (modes={})",
                ag_s.n_modes()
            );
            return false;
        }
    }

    // 3. Verified 2-step PlanGate counterfactual: plan `prep -> goal`, execute WRONG action `2 -> goal`
    //    => PlanGate(prep, goal) MUST receive zero credit!
    let mut ag_p = RelationAgent::new(RelationConfig::binary(0, 1, 3, 9593));
    for _ in 0..300 {
        ag_p.reset_episode();
        let (mut h, mut pa, mut rew) = (0u8, None, 0.0);
        for step in 0..4usize {
            let a = ag_p.step_control(&[], &[0], pa, rew, 100, true);
            pa = Some(a);
            rew = 0.0;
            if a == 0 {
                h = 1;
            } else if a == 1 && h == 1 {
                rew = 1.0;
                let _ = ag_p.step_control(&[], &[0], pa, rew, 0, true);
                break;
            }
            if step == 3 {
                let _ = ag_p.step_control(&[], &[0], pa, rew, 0, true);
            }
        }
    }
    ag_p.reset_runtime();
    let _ = ag_p.step_control(&[], &[0], None, 0.0, 0, true);
    if let Some((prep, goal, false)) = ag_p.active_plan() {
        let before = ag_p.plan_gate_count(prep, goal);
        let wrong = (0..3u16).find(|&x| x != prep && x != goal).unwrap();
        // Inject wrong executed preparation action `wrong` instead of `prep`, then `goal` with reward 1.0!
        let _ = ag_p.step_control(&[], &[0], Some(wrong), 0.0, 0, true);
        let _ = ag_p.step_control(&[], &[0], Some(goal), 1.0, 0, true);
        if ag_p.plan_gate_count(prep, goal) != before {
            println!("  [FAIL] Stage 7.1 PlanGate credited mismatched preparation action!");
            return false;
        }
    }

    // 4. Continuous query_action == select_action_frozen & model_bytes invariance.
    let mut ag_c = RelationAgent::new(RelationConfig::binary(3, 0, 2, 9594));
    let (mut pac, mut rwc) = (None, 0.0);
    for _ in 0..600 {
        let x = [gauss(&mut rng), gauss(&mut rng), gauss(&mut rng)];
        let a = ag_c.step_control(&x, &[], pac, rwc, 100, true);
        pac = Some(a);
        rwc = f64::from(u8::from(a == u16::from(x[0] > 0.0)));
    }
    let m_snap = ag_c.model_bytes().unwrap();
    for v in [-2.5f64, 2.5f64] {
        let qa = ag_c.query_action(&[v, 0.0, 0.0], &[], pac);
        let fa = ag_c.clone().select_action_frozen(&[v, 0.0, 0.0], &[], pac);
        if qa != fa {
            println!("  [FAIL] Stage 7.1 continuous query_action != select_action_frozen");
            return false;
        }
    }
    if m_snap != ag_c.model_bytes().unwrap() {
        println!("  [FAIL] Stage 7.1 continuous query_action mutated model_bytes");
        return false;
    }
    println!(
        "  [PASS] Stage 7.1 lifecycle (single-update / 1e-3..1e3 scale / Think gate / PlanGate / cont-act)"
    );
    true
}

fn check_stage8_0_identity_and_coexistence() -> bool {
    let mut rng = 9480u64;
    let unif = |r: &mut u64, lo: f64, hi: f64| -> f64 {
        let u = f64::from(next_u32(r)) / f64::from(u32::MAX);
        lo + u * (hi - lo)
    };

    // 1. Structural-change consistency: graph shrink must flush stale init_probes & latch_shadows
    //    (regression guard for seed 27604 out-of-bounds panic).
    let mut ag = RelationAgent::new(RelationConfig::binary(2, 2, 2, 9481));
    for ep in 0..220usize {
        ag.reset_episode();
        let (mut q, mut pa) = (0u8, None);
        for _ in 0..4 {
            let p = (next_u32(&mut rng) & 1) as u8;
            q ^= p;
            let d = [p, (next_u32(&mut rng) & 1) as u8];
            let x = [unif(&mut rng, -2.0, 2.0), unif(&mut rng, -2.0, 2.0)];
            let a = ag.step_control(&x, &d, pa, 0.0, 40, true);
            let r = if ep < 120 {
                f64::from(a == u16::from(q))
            } else {
                f64::from(next_u32(&mut rng) & 1)
            };
            pa = Some(a);
            let _ = ag.observe(&x, &d, pa, Some(a), Some(&[r]), true);
        }
    }
    let mut pa = None;
    for _ in 0..1400 {
        let prev_n = ag.n_modes();
        let d = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let x = [unif(&mut rng, -2.0, 2.0), unif(&mut rng, -2.0, 2.0)];
        let r = f64::from(next_u32(&mut rng) & 1);
        let a = ag.step_control(&x, &d, pa, r, 50, true);
        pa = Some(a);
        if ag.n_modes() < prev_n && (ag.init_probe_count() != 0 || ag.latch_shadow_count() != 0) {
            println!("  [FAIL] Stage 8.0 shrink left stale init_probes or latch_shadows");
            return false;
        }
    }

    // 2. TransKey stability & imported concept zero pre-bound authority (`Perm::Think`).
    let mut donor = RelationAgent::new(RelationConfig::binary(4, 0, 2, 9482));
    let (mut pad, mut prd) = (None, 0.0);
    for _ in 0..700 {
        let x = [
            unif(&mut rng, -5.0, 5.0),
            unif(&mut rng, -5.0, 5.0),
            unif(&mut rng, -5.0, 5.0),
            unif(&mut rng, -5.0, 5.0),
        ];
        let a = donor.step_control(&x, &[], pad, prd, 15, true);
        prd = f64::from(a == u16::from(x[0] > 0.0));
        pad = Some(a);
    }
    let exported = donor.export_concepts();
    if exported.is_empty() {
        println!("  [FAIL] Stage 8.0 donor failed to learn exportable concept");
        return false;
    }

    let mut host = RelationAgent::new(RelationConfig::binary(4, 2, 2, 9483));
    let (mut qh, mut pah) = (0u8, None);
    for _ in 0..500 {
        let p = (next_u32(&mut rng) & 1) as u8;
        qh ^= p;
        let d = [p, (next_u32(&mut rng) & 1) as u8];
        let r = pah.map_or(0.0, |a: u16| f64::from(a == u16::from(qh)));
        let a = host.step_control(&[0.0; 4], &d, pah, r, 35, true);
        pah = Some(a);
    }
    let rules_before = host.mode_rules().to_vec();
    let imported = host.import_concepts(&exported);
    if imported.len() != exported.len() {
        println!("  [FAIL] Stage 8.0 import_concepts count mismatch");
        return false;
    }
    if host.mode_rules() != rules_before.as_slice() {
        println!("  [FAIL] Stage 8.0 concept import shifted existing ModeRule TransKeys");
        return false;
    }
    if host
        .mode_rules()
        .iter()
        .any(|r| matches!(r.key, TransKey::Concept(_)))
    {
        println!("  [FAIL] Stage 8.0 non-concept rules corrupted into Concept keys");
        return false;
    }
    for &cid in &imported {
        if host.binding_perm(0, cid) != Some(Perm::Think) {
            println!("  [FAIL] Stage 8.0 imported concept bypassed Perm::Think boundary");
            return false;
        }
    }

    // 3. Version-immutable concept coexistence & frozen query / model_bytes parity.
    let mut coex = RelationAgent::new(RelationConfig::binary(4, 0, 2, 9484));
    let (mut pac, mut prc) = (None, 0.0);
    for t in 0..1800usize {
        let x = [
            unif(&mut rng, -5.0, 5.0),
            unif(&mut rng, -5.0, 5.0),
            unif(&mut rng, -5.0, 5.0),
            unif(&mut rng, -5.0, 5.0),
        ];
        let a = coex.step_control(&x, &[], pac, prc, 15, true);
        let a_star = if t < 700 {
            u16::from(x[0] > 0.0)
        } else {
            u16::from(x[1] > 0.0)
        };
        prc = f64::from(a == a_star);
        pac = Some(a);
    }
    if coex.concept_infos().len() < 2 {
        println!("  [FAIL] Stage 8.0 failed to retain coexisting concepts across channel shift");
        return false;
    }
    let m_snap = coex.model_bytes().unwrap();
    let x_probe = [3.0, -3.0, 0.0, 0.0];
    let qa = coex.query_action(&x_probe, &[], None);
    let fa = coex.clone().select_action_frozen(&x_probe, &[], None);
    if qa != fa || m_snap != coex.model_bytes().unwrap() {
        println!("  [FAIL] Stage 8.0 coexisting query_action violated frozen/byte invariance");
        return false;
    }
    println!(
        "  [PASS] Stage 8.0 coexistence (shrink-flush / TransKey stability / Think import / multi-concept parity)"
    );
    true
}

fn check_stage8_1_visibility_and_cont_equiv() -> bool {
    let mut rng = 9380u64;
    let unif = |r: &mut u64, lo: f64, hi: f64| -> f64 {
        let u = f64::from(next_u32(r)) / f64::from(u32::MAX);
        lo + u * (hi - lo)
    };

    // 1. Continuous-response equivalence guard: opposite slopes with identical 0.50 marginal
    //    reward must classify `Distinguishable` with zero false merges, then collapse `2 -> 1`
    //    when switched to fair-coin noise (`bisim_on` only).
    let mut ag = RelationAgent::new(RelationConfig::binary(2, 2, 2, 9381));
    let mut ag_off = RelationAgent::new(RelationConfig {
        enable_bisim: false,
        ..RelationConfig::binary(2, 2, 2, 9381)
    });
    let (mut q, mut pa, mut pr, mut pao, mut pro) = (0u8, None, 0.0, None, 0.0);
    for _ in 0..1400 {
        let tog = (next_u32(&mut rng) & 1) as u8;
        q ^= tog;
        let x0 = unif(&mut rng, -5.0, 5.0);
        let x = [x0, unif(&mut rng, -5.0, 5.0)];
        let d = [tog, (next_u32(&mut rng) & 1) as u8];
        let a = ag.step_control(&x, &d, pa, pr, 15, true);
        let ao = ag_off.step_control(&x, &d, pao, pro, 15, true);
        let a_star = u16::from((x0 > 0.0) ^ (q == 1));
        pr = f64::from(a == a_star);
        pro = f64::from(ao == a_star);
        pa = Some(a);
        pao = Some(ao);
    }
    if ag.n_modes() != 2
        || ag.stats().bisim_merged != 0
        || !matches!(ag.classify_pair(0, 1), EquivState::Distinguishable { .. })
    {
        println!(
            "  [FAIL] Stage 8.1 opposite-slope equivalence guard failed (modes={} merged={} state={:?})",
            ag.n_modes(),
            ag.stats().bisim_merged,
            ag.classify_pair(0, 1)
        );
        return false;
    }
    let mut ag_on = ag.clone();
    let (mut pa1, mut pr1, mut pa2, mut pr2) = (None, 0.0, None, 0.0);
    for _ in 0..1600 {
        let d = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let x = [unif(&mut rng, -5.0, 5.0), unif(&mut rng, -5.0, 5.0)];
        let r = f64::from(next_u32(&mut rng) & 1);
        let a1 = ag_on.step_control(&x, &d, pa1, pr1, 40, true);
        let a2 = ag_off.step_control(&x, &d, pa2, pr2, 40, true);
        pa1 = Some(a1);
        pr1 = r;
        pa2 = Some(a2);
        pr2 = r;
    }
    if ag_on.n_modes() != 1 || ag_off.n_modes() != 2 {
        println!(
            "  [FAIL] Stage 8.1 continuous fair-coin collapse failed (on={} off={})",
            ag_on.n_modes(),
            ag_off.n_modes()
        );
        return false;
    }

    // 2. ModeScreener + continuous readout white-noise silence (600 steps -> 0 promotions).
    let mut ag_n = RelationAgent::new(RelationConfig::binary(3, 3, 2, 9382));
    let (mut pan, mut prn) = (None, 0.0);
    for _ in 0..600 {
        let x = [
            unif(&mut rng, -5.0, 5.0),
            unif(&mut rng, -5.0, 5.0),
            unif(&mut rng, -5.0, 5.0),
        ];
        let d = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        let a = ag_n.step_control(&x, &d, pan, prn, 20, true);
        prn = f64::from(next_u32(&mut rng) & 1);
        pan = Some(a);
    }
    if ag_n.n_modes() != 1 || ag_n.latched_slots() != 0 || !ag_n.concept_infos().is_empty() {
        println!("  [FAIL] Stage 8.1 ModeScreener promoted on continuous white noise");
        return false;
    }

    // 3. `bin_cont` stays strictly `Perm::Predict` (never bypasses concept-gated `Perm::Act`),
    //    and obeys read-only `query == step_frozen` & `model_bytes()` invariance.
    let mut ag_bc = RelationAgent::new(RelationConfig {
        enable_geo_predicates: false,
        enable_modes: false,
        ..RelationConfig::binary(2, 0, 2, 9383)
    });
    let (mut pab, mut prb) = (None, 0.0);
    for _ in 0..240 {
        let x = [unif(&mut rng, -5.0, 5.0), unif(&mut rng, -5.0, 5.0)];
        let a = ag_bc.step_control(&x, &[], pab, prb, 50, true);
        prb = f64::from(a == u16::from(x[0] > 0.0));
        pab = Some(a);
    }
    let m_snap = ag_bc.model_bytes().unwrap();
    let qp_pos = ag_bc.query(&[3.0, 0.0], &[], None, Some(1));
    let qp_neg = ag_bc.query(&[-3.0, 0.0], &[], None, Some(1));
    let fp_pos = ag_bc.clone().step_frozen(&[3.0, 0.0], &[], None, Some(1));
    let qa_pos = ag_bc.query_action(&[3.0, 0.0], &[], None);
    let qa_neg = ag_bc.query_action(&[-3.0, 0.0], &[], None);
    if qp_pos != fp_pos
        || qp_pos.perm != Perm::Predict
        || qp_pos.values[0] <= 0.70
        || qp_neg.values[0] >= 0.30
        || qa_pos != qa_neg
        || m_snap != ag_bc.model_bytes().unwrap()
    {
        println!(
            "  [FAIL] Stage 8.1 bin_cont Predict-tier / read-only boundary violated (perm={:?} pos={:.3} neg={:.3} qa={qa_pos:?}/{qa_neg:?})",
            qp_pos.perm, qp_pos.values[0], qp_neg.values[0]
        );
        return false;
    }

    // 4. LearningValueProbe fork isolation + incomplete-horizon `None` (`Unknown`) contract.
    let src = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::binary(2, 2, 2, 9384)
    });
    let src_bytes = src.model_bytes().unwrap();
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
    let mut probe = LearningValueProbe::new(src.fork_with_mode_graph(g_tog), src.clone());
    for _ in 0..48 {
        let x = [unif(&mut rng, -5.0, 5.0), unif(&mut rng, -5.0, 5.0)];
        let d = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        probe.observe_reward(&x, &d, None, Some(1), f64::from(x[0] > 0.0));
    }
    let s = probe.summary();
    if src_bytes != src.model_bytes().unwrap()
        || s.n_steps != 48
        || s.horizon_gain[0].is_none()
        || s.horizon_gain[1].is_some()
        || s.horizon_gain[2].is_some()
        || s.horizon_gain[3].is_some()
    {
        println!(
            "  [FAIL] Stage 8.1 LearningValueProbe isolation / Unknown horizon contract violated"
        );
        return false;
    }
    println!(
        "  [PASS] Stage 8.1 visibility & equivalence (cont-equiv / screener silence / bin_cont Predict-only / V_learning Unknown)"
    );
    true
}

fn check_stage8_2_reversibility() -> bool {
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

fn check_stage9_budget_and_recurrence() -> bool {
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
fn check_stage9_1_compound_and_deps() -> bool {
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
fn check_stage10_metacognition() -> bool {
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
