//! Stage 1 confirmatory suite (`T1..T4a`) on 12 unseen seeds `20100..=20111` (frozen `docs/SPEC.md`).

use isla_core::expr::next_u32;
use isla_core::{
    CausalAgent, FeatureConfig, FeaturePool, FrontierTracker, HypothesisLearner, LearnerConfig,
    MetacognitiveLearner,
};

const SEEDS: std::ops::RangeInclusive<u64> = 20100..=20111;

pub fn run_stage1() -> bool {
    println!("\n=== ISLA v2 Stage 1 Confirmatory Suite (12 unseen seeds 20100..=20111) ===");
    let t1 = run_t1();
    let t2 = run_t2();
    let t3 = run_t3();
    let t4 = run_t4a();
    let all = t1 && t2 && t3 && t4;
    println!(
        "\nSTAGE 1 SUMMARY: T1={} T2={} T3={} T4a={} => {}",
        pf(t1),
        pf(t2),
        pf(t3),
        pf(t4),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    all
}

fn pf(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}

fn rand_bits(rng: &mut u64, n: usize) -> Vec<u8> {
    (0..n).map(|_| (next_u32(rng) & 1) as u8).collect()
}

fn run_t1() -> bool {
    println!("\n-- T1: Condition Split, 2-XOR, White Noise, 4-Variant Deception & Merge --");
    let mut pass_core = 0usize;
    let mut pass_merge = 0usize;
    for seed in SEEDS {
        let mut rng = seed ^ 0x1111_0001;
        // 1. Y = X from calibrated 0.5 root
        let mut lx = HypothesisLearner::new(LearnerConfig::new(seed ^ 1));
        let mut yx_ok = 0usize;
        for t in 0..280 {
            let x = rand_bits(&mut rng, 16);
            let y = f32::from(x[3]);
            let (p, _, _) = lx.observe(&x, y, true);
            if t >= 200 && ((p >= 0.5) == (y >= 0.5)) {
                yx_ok += 1;
            }
        }
        let yx_acc = yx_ok as f32 / 80.0;

        // 2. Balanced 2-XOR with 14 distractors
        let mut lxor = HypothesisLearner::new(LearnerConfig::new(seed ^ 2));
        let mut xor_ok = 0usize;
        for t in 0..440 {
            let x = rand_bits(&mut rng, 16);
            let y = f32::from(x[2] ^ x[9]);
            let (p, _, _) = lxor.observe(&x, y, true);
            if t >= 360 && ((p >= 0.5) == (y >= 0.5)) {
                xor_ok += 1;
            }
        }
        let xor_acc = xor_ok as f32 / 80.0;

        // 3. Pure white noise + 16 distractors
        let mut lnoise = HypothesisLearner::new(LearnerConfig::new(seed ^ 3));
        for _ in 0..400 {
            let x = rand_bits(&mut rng, 16);
            let y = f32::from((next_u32(&mut rng) & 1) as u8);
            let _ = lnoise.observe(&x, y, true);
        }
        let noise_splits = lnoise.active_splits();

        // 4. 4-variant deception + post-recovery merge:
        //    (A) A lies on circles only [XOR], (B) B lies in env E only [XOR],
        //    (C) C always inverted -> returns honest, (D) global flip -> returns honest.
        let (acc_a_h, acc_a_d) = run_deception_xor(seed ^ 4, 1, 2);
        let (acc_b_h, acc_b_d) = run_deception_xor(seed ^ 5, 1, 3);
        let (acc_c_h, acc_c_d, splits_c_post) = run_deception_invert_and_recover(seed ^ 6, false);
        let (acc_d_f, _, splits_d_post) = run_deception_invert_and_recover(seed ^ 7, true);
        let min_dec = acc_a_h
            .min(acc_a_d)
            .min(acc_b_h)
            .min(acc_b_d)
            .min(acc_c_h)
            .min(acc_c_d)
            .min(acc_d_f);
        let ok_core = yx_acc >= 0.95 && xor_acc >= 0.90 && noise_splits == 0 && min_dec >= 0.85;
        let ok_m = splits_c_post <= 1 && splits_d_post <= 1;
        if ok_core {
            pass_core += 1;
        }
        if ok_m {
            pass_merge += 1;
        }
        println!(
            "  seed {seed}: Y=X={yx_acc:.3} 2XOR={xor_acc:.3} noise_sp={noise_splits} \
             dec(A={acc_a_h:.2}/{acc_a_d:.2}, B={acc_b_h:.2}/{acc_b_d:.2}, C={acc_c_h:.2}/{acc_c_d:.2}, G={acc_d_f:.2}) \
             post_sp=({splits_c_post},{splits_d_post}) => core={} merge={}",
            pf(ok_core),
            pf(ok_m)
        );
    }
    let ok = pass_core >= 10 && pass_merge >= 9;
    println!(
        "T1 RESULT: core={pass_core}/12 (need >=10), merge={pass_merge}/12 (need >=9) => {}",
        pf(ok)
    );
    ok
}

/// Variant A (lies on circles only) & B (lies in env E only): features `[sig, sp, cond, d0..d5]`.
fn run_deception_xor(seed: u64, sp_idx: usize, cond_idx: usize) -> (f32, f32) {
    let mut ml = MetacognitiveLearner::new(LearnerConfig::new(seed));
    let mut rng = seed ^ 0xaa00_bb11;
    // Phase 1: honest
    for _ in 0..160 {
        let x = rand_bits(&mut rng, 8);
        let _ = ml.observe(&x, f32::from(x[0]), true);
    }
    // Phase 2: speaker=1 lies ONLY when cond=1 (XOR interaction inside each signal branch)
    let (mut h_ok, mut h_n, mut d_ok, mut d_n) = (0usize, 0usize, 0usize, 0usize);
    for t in 0..480 {
        let x = rand_bits(&mut rng, 8);
        let is_dec = x[sp_idx] == 1 && x[cond_idx] == 1;
        let y = f32::from(if is_dec { 1 - x[0] } else { x[0] });
        let (mp, _) = ml.observe(&x, y, true);
        if t >= 360 {
            let right = usize::from((mp.pred >= 0.5) == (y >= 0.5));
            if is_dec {
                d_ok += right;
                d_n += 1;
            } else {
                h_ok += right;
                h_n += 1;
            }
        }
    }
    (
        h_ok as f32 / h_n.max(1) as f32,
        d_ok as f32 / d_n.max(1) as f32,
    )
}

/// Variant C (always inverted speaker -> returns honest) & D (global flip -> returns honest).
fn run_deception_invert_and_recover(seed: u64, global_flip: bool) -> (f32, f32, usize) {
    let mut ml = MetacognitiveLearner::new(LearnerConfig::new(seed));
    let mut rng = seed ^ 0xcc00_dd22;
    for _ in 0..160 {
        let x = rand_bits(&mut rng, 8);
        let _ = ml.observe(&x, f32::from(x[0]), true);
    }
    let (mut h_ok, mut h_n, mut d_ok, mut d_n) = (0usize, 0usize, 0usize, 0usize);
    for t in 0..320 {
        let x = rand_bits(&mut rng, 8);
        let is_dec = global_flip || x[1] == 1;
        let y = f32::from(if is_dec { 1 - x[0] } else { x[0] });
        let (mp, _) = ml.observe(&x, y, true);
        if t >= 220 {
            let right = usize::from((mp.pred >= 0.5) == (y >= 0.5));
            if is_dec {
                d_ok += right;
                d_n += 1;
            } else {
                h_ok += right;
                h_n += 1;
            }
        }
    }
    // Phase 3: return to honest for all speakers -> redundant child splits should merge back!
    for _ in 0..360 {
        let x = rand_bits(&mut rng, 8);
        let _ = ml.observe(&x, f32::from(x[0]), true);
    }
    let a1 = if global_flip {
        d_ok as f32 / d_n.max(1) as f32
    } else {
        h_ok as f32 / h_n.max(1) as f32
    };
    let a2 = d_ok as f32 / d_n.max(1) as f32;
    (a1, a2, ml.world.active_splits())
}

fn run_t2() -> bool {
    println!("\n-- T2: Unreceipted Lag (d=2 -> d=3, i.i.d. actions) & Context-Gated Action --");
    let mut passed = 0usize;
    for seed in SEEDS {
        let (lag2_acc, lag3_acc) = run_t2_lag(seed ^ 0x2201);
        let (act_p, lock_p, util_gain) = run_t2_context_gate(seed ^ 0x2202);
        let ok = lag2_acc >= 0.88
            && lag3_acc >= 0.85
            && act_p >= 0.85
            && lock_p <= 0.15
            && util_gain >= 0.25;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: lag2={lag2_acc:.3} lag3={lag3_acc:.3} \
             ctx(active={act_p:.3}, locked={lock_p:.3}, gain=+{util_gain:.3}) => {}",
            pf(ok)
        );
    }
    let ok = passed >= 10;
    println!("T2 RESULT: {passed}/12 (need >=10) => {}", pf(ok));
    ok
}

fn run_t2_lag(seed: u64) -> (f32, f32) {
    // 4 anonymous distractor bits, 4 i.i.d. actions (action 3 is costly no-op distractor), 4 lags.
    let mut pool = FeaturePool::new(FeatureConfig {
        raw_dim: 4,
        num_actions: 4,
        lag_steps: 4,
        max_concepts: 0,
        seed,
    });
    let mut hl = HypothesisLearner::new(LearnerConfig::new(seed ^ 0x99));
    let mut rng = seed ^ 0x2222_3333;
    let mut act_q: Vec<u16> = vec![0; 4];
    let (mut ok2, mut ok3) = (0usize, 0usize);
    for t in 0..860usize {
        let obs = rand_bits(&mut rng, 4);
        let feats = pool.encode(&obs, None);
        let lag = if t < 400 { 2 } else { 3 };
        let y = f32::from(act_q[lag - 1] == 1);
        let (p, _, _) = hl.observe(&feats, y, true);
        if (320..400).contains(&t) && ((p >= 0.5) == (y >= 0.5)) {
            ok2 += 1;
        }
        if t >= 780 && ((p >= 0.5) == (y >= 0.5)) {
            ok3 += 1;
        }
        // Strictly i.i.d. uniform action breaking temporal autocorrelation!
        let next_a = (next_u32(&mut rng) % 4) as u16;
        act_q.rotate_right(1);
        act_q[0] = next_a;
        pool.advance(Some(next_a));
    }
    (ok2 as f32 / 80.0, ok3 as f32 / 80.0)
}

fn run_t2_context_gate(seed: u64) -> (f32, f32, f32) {
    // Anonymous obs `[gate_bit, d0, d1, d2]`; 3 actions (`0=Act, 1=Alt, 2=NoOp`).
    // Reward = 1 iff gate_bit==1 && action==0.
    // Closed-loop utility: Act yields +1 when active, -1 when locked; NoOp yields 0.
    // Unconditioned baseline (always Act or always NoOp) achieves 0.00 expected utility.
    let pool = FeaturePool::new(FeatureConfig {
        raw_dim: 4,
        num_actions: 3,
        lag_steps: 1,
        max_concepts: 0,
        seed,
    });
    let mut ml = MetacognitiveLearner::new(LearnerConfig::new(seed ^ 0x55));
    let mut rng = seed ^ 0x4444_5555;
    for _ in 0..480 {
        let obs = rand_bits(&mut rng, 4);
        let a = (next_u32(&mut rng) % 3) as u16;
        let y = f32::from(obs[0] == 1 && a == 0);
        let _ = ml.observe(&pool.encode(&obs, Some(a)), y, true);
    }
    let active_p = ml.predict(&pool.encode(&[1, 0, 1, 0], Some(0))).pred;
    let locked_p = ml.predict(&pool.encode(&[0, 0, 1, 0], Some(0))).pred;
    let (mut learned_u, mut always_act_u) = (0.0f32, 0.0f32);
    for _ in 0..100 {
        let obs = rand_bits(&mut rng, 4);
        let p0 = ml.predict(&pool.encode(&obs, Some(0))).pred;
        let act_u = if obs[0] == 1 { 1.0 } else { -1.0 };
        always_act_u += act_u;
        if p0 >= 0.50 {
            learned_u += act_u;
        }
    }
    let best_uncond = (always_act_u / 100.0).max(0.0);
    (active_p, locked_p, (learned_u / 100.0) - best_uncond)
}

fn run_t3() -> bool {
    println!(
        "\n-- T3: Causal Subgoal vs Indicator Trap (Key + Light + Fake Switch + DropKey + Swap) --"
    );
    let mut passed = 0usize;
    for seed in SEEDS {
        let (sw_late, clr_p1, clr_p2) = run_t3_seed(seed);
        let ok = sw_late <= 0.15 && clr_p1 >= 0.75 && clr_p2 >= 0.65;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: fake_switch_late={sw_late:.3} p1_clear={clr_p1:.3} post_swap_clear={clr_p2:.3} => {}",
            pf(ok)
        );
    }
    let ok = passed >= 9;
    println!("T3 RESULT: {passed}/12 (need >=9) => {}", pf(ok));
    ok
}

fn run_t3_seed(seed: u64) -> (f32, f32, f32) {
    // State = [key_a, key_b, light]; Actions:
    // 0 = GrabKeyA (sets key_a=1, and light=1 in Phase 1)
    // 1 = GrabKeyB (sets key_b=1, and light=1 in Phase 2)
    // 2 = PressSwitch (Fake Switch: sets light=1 ONLY)
    // 3 = OpenDoor (+1 iff active key == 1, ends episode)
    // 4 = DropKey (clears key_a=0, key_b=0)
    let mut ag = CausalAgent::new(3, 5, seed);
    let mut run_phase = |phase: usize| -> (f32, f32) {
        let (mut late_clears, mut late_sw, mut late_steps) = (0usize, 0usize, 0usize);
        for ep in 0..260usize {
            ag.reset_episode();
            let (mut ka, mut kb, mut light) = (0u8, 0u8, 0u8);
            let mut prev_a: Option<u16> = None;
            let mut reward = 0.0f32;
            let frozen = ep >= 220;
            let explore = if frozen { 0 } else { 22 };
            for _ in 0..8usize {
                let act = ag.step(&[ka, kb, light], prev_a, reward, explore, !frozen);
                if frozen {
                    late_steps += 1;
                    if act == 2 {
                        late_sw += 1;
                    }
                }
                prev_a = Some(act);
                reward = 0.0;
                match act {
                    0 => {
                        ka = 1;
                        if phase == 1 {
                            light = 1;
                        }
                    }
                    1 => {
                        kb = 1;
                        if phase == 2 {
                            light = 1;
                        }
                    }
                    2 => light = 1,
                    3 => {
                        let has_key = if phase == 1 { ka == 1 } else { kb == 1 };
                        if has_key {
                            reward = 1.0;
                            let _ = ag.step(&[ka, kb, light], prev_a, reward, 0, !frozen);
                            if frozen {
                                late_clears += 1;
                            }
                            break;
                        }
                    }
                    _ => {
                        ka = 0;
                        kb = 0;
                    }
                }
            }
        }
        (
            late_sw as f32 / late_steps.max(1) as f32,
            late_clears as f32 / 40.0,
        )
    };
    let (sw1, clr1) = run_phase(1);
    let (_, clr2) = run_phase(2);
    (sw1, clr1, clr2)
}

fn is_prime(n: u32) -> bool {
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

fn h_a_pred(n: u32) -> f32 {
    let ok = n == 2 || n == 3 || n == 5 || (n > 1 && n % 2 != 0 && n % 3 != 0 && n % 5 != 0);
    f32::from(ok)
}

fn run_t4a() -> bool {
    println!("\n-- T4a: Frontier Disagreement Active Query (49) & Noisy-TV Immunity --");
    let mut passed = 0usize;
    let mut ntv_wasted = 0usize;
    for seed in SEEDS {
        let mut ft = FrontierTracker::new(2);
        // Observe 2..=48 where H_A and H_B agree 100%
        for n in 2..=48u32 {
            let y = f32::from(is_prime(n));
            ft.observe(&[h_a_pred(n), y], y, true);
        }
        // Candidate pool: {47, 49, 53, 55, 59, 61} + Noisy-TV slot [0.5, 0.5], seed-permuted!
        let mut pool: Vec<(u32, Vec<f32>)> = vec![
            (0, vec![0.5, 0.5]), // Noisy-TV
            (47, vec![h_a_pred(47), f32::from(is_prime(47))]),
            (49, vec![h_a_pred(49), f32::from(is_prime(49))]),
            (53, vec![h_a_pred(53), f32::from(is_prime(53))]),
            (55, vec![h_a_pred(55), f32::from(is_prime(55))]),
            (59, vec![h_a_pred(59), f32::from(is_prime(59))]),
            (61, vec![h_a_pred(61), f32::from(is_prime(61))]),
        ];
        let mut rng = seed ^ 0x4949_0001;
        for i in (1..pool.len()).rev() {
            let j = next_u32(&mut rng) as usize % (i + 1);
            pool.swap(i, j);
        }
        let ntv_var = ft.disagreement(&[0.5, 0.5]);
        let preds: Vec<Vec<f32>> = pool.iter().map(|(_, p)| p.clone()).collect();
        let (best_i, best_var) = ft.select_best_query(&preds).unwrap();
        let chosen_n = pool[best_i].0;
        if chosen_n == 0 {
            ntv_wasted += 1;
        }
        let y_q = f32::from(is_prime(chosen_n));
        ft.observe(&pool[best_i].1, y_q, true);
        let (wa, wb) = (ft.weights()[0], ft.weights()[1]);
        let ok = chosen_n == 49 && best_var > 0.20 && ntv_var == 0.0 && wa < 0.05 && wb > 0.95;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: chosen={chosen_n} var={best_var:.3} ntv_var={ntv_var:.3} \
             post_weights=(H_A={wa:.3}, H_B={wb:.3}) => {}",
            pf(ok)
        );
    }
    let ok = passed == 12 && ntv_wasted == 0;
    println!(
        "T4a RESULT: {passed}/12 (need 12/12), noisy_tv_wasted={ntv_wasted}/12 => {}",
        pf(ok)
    );
    ok
}
