//! Stage 5 confirmatory suite (`R1..R5` on 12 unseen seeds `23000..=23011`):
//! deterministic recursive predictive state discovery, multi-horizon symmetry breaking,
//! feedback-free rollout, observation-aliased opposite-action control, and spurious-state immunity.

use isla_core::expr::next_u32;
use isla_core::{StateConfig, StateMachineLearner};

const S5_SEEDS: std::ops::RangeInclusive<u64> = 23000..=23011;

pub fn run_stage5() -> bool {
    println!("\n=== ISLA v2 Stage 5 Confirmatory Suite (12 unseen seeds 23000..=23011) ===");
    let r1 = run_r1_period3_cycle();
    let r2 = run_r2_debruijn3_cycle();
    let r3 = run_r3_hidden_parity_feedback_free();
    let r4 = run_r4_aliased_delayed_cue_control();
    let r5 = run_r5_spurious_state_immunity_and_merge();
    let all = r1 && r2 && r3 && r4 && r5;
    println!(
        "\nSTAGE 5 SUMMARY: R1={} R2={} R3={} R4={} R5={} => {}",
        pf(r1),
        pf(r2),
        pf(r3),
        pf(r4),
        pf(r5),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    all
}

fn pf(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}

fn eval_cycle_rollouts(
    sm: &mut StateMachineLearner,
    pat: &[u8],
    start_t: usize,
    steps: usize,
) -> (f32, f32) {
    let p = pat.len();
    let m_snap = sm.model_bytes().unwrap();
    // 1. Observed frozen rollout (clone so autonomous rollout starts from exact same synced state).
    let mut sm_obs = sm.clone();
    let mut ok_obs = 0usize;
    for k in 0..steps {
        let cur = pat[(start_t + k) % p];
        let pred = sm_obs.step_frozen(&[cur], None);
        ok_obs += usize::from(u8::from(pred.pred >= 0.5) == pat[(start_t + k + 1) % p]);
    }
    assert_eq!(
        m_snap,
        sm_obs.model_bytes().unwrap(),
        "observed step_frozen mutated model!"
    );

    // 2. Autonomous feedback-free self-rollout (feeds own predicted bit back in).
    let mut sm_auto = sm.clone();
    let mut cur = pat[start_t % p];
    let mut ok_auto = 0usize;
    for k in 0..steps {
        let pred = sm_auto.step_frozen(&[cur], None);
        let nxt = u8::from(pred.pred >= 0.5);
        ok_auto += usize::from(nxt == pat[(start_t + k + 1) % p]);
        cur = nxt;
    }
    assert_eq!(
        m_snap,
        sm_auto.model_bytes().unwrap(),
        "autonomous step_frozen mutated model!"
    );
    (ok_obs as f32 / steps as f32, ok_auto as f32 / steps as f32)
}

/// R1: Period-3 cycle `100100...` — observed & autonomous feedback-free rollout.
fn run_r1_period3_cycle() -> bool {
    println!("\n-- R1: Period-3 Cycle (100100...) & Autonomous Self-Rollout --");
    let pat = [1u8, 0, 0];
    let (mut passed, mut s_obs, mut s_auto) = (0usize, 0.0f32, 0.0f32);
    for seed in S5_SEEDS {
        let mut sm = StateMachineLearner::new(StateConfig::new(1, 0, seed ^ 0x5100));
        for t in 0..600usize {
            let _ = sm.observe(&[pat[t % 3]], None, f32::from(pat[(t + 1) % 3]));
        }
        let (obs_acc, auto_acc) = eval_cycle_rollouts(&mut sm, &pat, 600, 200);
        s_obs += obs_acc;
        s_auto += auto_acc;
        let ok = obs_acc >= 0.99 && auto_acc >= 0.99 && sm.n_states() == 3;
        passed += usize::from(ok);
        println!(
            "  seed {seed}: obs={obs_acc:.3} auto={auto_acc:.3} states={} stats={:?} => {}",
            sm.n_states(),
            sm.stats(),
            pf(ok)
        );
    }
    let ok = passed >= 10;
    println!(
        "R1 RESULT: {passed}/12 (need >=10), means=(obs={:.3}, auto={:.3}) => {}",
        s_obs / 12.0,
        s_auto / 12.0,
        pf(ok)
    );
    ok
}

/// R2: 3rd-order binary de Bruijn cycle `00010111...` (zero 1-step & zero 2-step marginal gain).
fn run_r2_debruijn3_cycle() -> bool {
    println!("\n-- R2: 3rd-Order de Bruijn Cycle (00010111...) via Multi-Horizon H=3 --");
    let pat = [0u8, 0, 0, 1, 0, 1, 1, 1];
    let (mut passed, mut s_obs, mut s_auto) = (0usize, 0.0f32, 0.0f32);
    for seed in S5_SEEDS {
        let mut sm = StateMachineLearner::new(StateConfig::new(1, 0, seed ^ 0x5200));
        for t in 0..2400usize {
            let _ = sm.observe(&[pat[t % 8]], None, f32::from(pat[(t + 1) % 8]));
        }
        let (obs_acc, auto_acc) = eval_cycle_rollouts(&mut sm, &pat, 2400, 200);
        s_obs += obs_acc;
        s_auto += auto_acc;
        let ok = obs_acc >= 0.99 && auto_acc >= 0.99 && sm.n_states() <= 10;
        passed += usize::from(ok);
        println!(
            "  seed {seed}: obs={obs_acc:.3} auto={auto_acc:.3} states={} stats={:?} => {}",
            sm.n_states(),
            sm.stats(),
            pf(ok)
        );
    }
    let ok = passed >= 10;
    println!(
        "R2 RESULT: {passed}/12 (need >=10), means=(obs={:.3}, auto={:.3}) => {}",
        s_obs / 12.0,
        s_auto / 12.0,
        pf(ok)
    );
    ok
}

/// R3: Hidden 2-state parity automaton (`h_t = h_{t-1} ^ s_t` + 3 distractors), 300-step feedback-free rollout.
fn run_r3_hidden_parity_feedback_free() -> bool {
    println!("\n-- R3: Hidden 2-State Parity Automaton (300-Step Feedback-Free Rollout) --");
    let (mut passed, mut sum_acc) = (0usize, 0.0f32);
    for seed in S5_SEEDS {
        let mut rng = seed ^ 0x5300_0001;
        let mut sm = StateMachineLearner::new(StateConfig::new(4, 0, seed ^ 0x5300));
        let mut h = 0u8;
        for _ in 0..800 {
            let s = (next_u32(&mut rng) & 1) as u8;
            h ^= s;
            let x = [
                s,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = sm.observe(&x, None, f32::from(h));
        }
        let m_snap = sm.model_bytes().unwrap();
        let mut ok_n = 0usize;
        for _ in 0..300 {
            let s = (next_u32(&mut rng) & 1) as u8;
            h ^= s;
            let x = [
                s,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let p = sm.step_frozen(&x, None);
            ok_n += usize::from((p.pred >= 0.5) == (h == 1));
        }
        assert_eq!(
            m_snap,
            sm.model_bytes().unwrap(),
            "R3 step_frozen mutated model!"
        );
        let acc = ok_n as f32 / 300.0;
        sum_acc += acc;
        let ok = acc >= 0.99 && sm.n_states() == 2;
        passed += usize::from(ok);
        println!(
            "  seed {seed}: rollout300={acc:.3} states={} stats={:?} => {}",
            sm.n_states(),
            sm.stats(),
            pf(ok)
        );
    }
    let ok = passed >= 10;
    println!(
        "R3 RESULT: {passed}/12 (need >=10), mean_rollout300={:.3} => {}",
        sum_acc / 12.0,
        pf(ok)
    );
    ok
}

/// R4: Aliased delayed-cue control (2-step corridor, identical junction obs, opposite actions).
fn run_r4_aliased_delayed_cue_control() -> bool {
    println!("\n-- R4: Aliased Delayed-Cue Control (Memoryless Ceiling = 0.500) --");
    let (mut passed, mut sum_clr) = (0usize, 0.0f32);
    for seed in S5_SEEDS {
        let mut rng = seed ^ 0x5400_0001;
        let mut sm = StateMachineLearner::new(StateConfig::new(4, 2, seed ^ 0x5400));
        for ep in 0..900usize {
            sm.reset_episode();
            let cue = (next_u32(&mut rng) & 1) as u8;
            let exp = if ep < 350 {
                40
            } else if ep < 650 {
                15
            } else {
                5
            };
            let (mut pa, mut rew) = (None, 0.0f32);
            for step in 0..4usize {
                let d0 = (next_u32(&mut rng) & 1) as u8;
                let d1 = (next_u32(&mut rng) & 1) as u8;
                let obs = match step {
                    0 => [cue, 0, d0, d1],
                    3 => [0, 1, d0, d1],
                    _ => [0, 0, d0, d1],
                };
                let act = sm.step_control(&obs, pa, rew, exp, true);
                pa = Some(act);
                rew = if step == 3 {
                    f32::from(act == u16::from(cue))
                } else {
                    0.0
                };
                if step == 3 {
                    let _ = sm.step_control(&obs, pa, rew, 0, true);
                }
            }
        }
        let m_snap = sm.model_bytes().unwrap();
        let (mut clears, mut props) = (0usize, 0usize);
        for _ in 0..100 {
            sm.reset_runtime();
            let cue = (next_u32(&mut rng) & 1) as u8;
            for step in 0..4usize {
                let d0 = (next_u32(&mut rng) & 1) as u8;
                let d1 = (next_u32(&mut rng) & 1) as u8;
                let obs = match step {
                    0 => [cue, 0, d0, d1],
                    3 => [0, 1, d0, d1],
                    _ => [0, 0, d0, d1],
                };
                let q = sm.select_action_frozen(&obs);
                if step == 3 {
                    props += usize::from(q.is_some());
                    clears += usize::from(q.unwrap_or(0) == u16::from(cue));
                }
            }
        }
        assert_eq!(
            m_snap,
            sm.model_bytes().unwrap(),
            "R4 frozen eval mutated model!"
        );
        let clr = clears as f32 / 100.0;
        let prop = props as f32 / 100.0;
        sum_clr += clr;
        let ok = clr >= 0.95 && sm.n_states() <= 4;
        passed += usize::from(ok);
        println!(
            "  seed {seed}: clear={clr:.3} prop={prop:.2} states={} stats={:?} => {}",
            sm.n_states(),
            sm.stats(),
            pf(ok)
        );
    }
    let ok = passed >= 10;
    println!(
        "R4 RESULT: {passed}/12 (need >=10), mean_clear={:.3} (memoryless_ceil=0.500) => {}",
        sum_clr / 12.0,
        pf(ok)
    );
    ok
}

/// R5: White-noise immunity, period-3 + 4 random distractors, and bisimulation recovery merge.
fn run_r5_spurious_state_immunity_and_merge() -> bool {
    println!("\n-- R5: Spurious State Immunity (White Noise, Mixed Stream, Bisimulation Merge) --");
    let mut passed = 0usize;
    for seed in S5_SEEDS {
        let mut rng = seed ^ 0x5500_0001;
        // (a) Pure white noise (4 random bits, 1,000 steps) -> n_states == 1.
        let mut sm_n = StateMachineLearner::new(StateConfig::new(4, 0, seed ^ 0x5501));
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
        let ok_a = sm_n.n_states() == 1;

        // (b) Mixed stream: period-3 + 4 random distractor bits (1,200 steps) -> n_states == 3, acc >= 0.99.
        let pat = [1u8, 0, 0];
        let mut sm_m = StateMachineLearner::new(StateConfig::new(5, 0, seed ^ 0x5502));
        for t in 0..1200usize {
            let x = [
                pat[t % 3],
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = sm_m.observe(&x, None, f32::from(pat[(t + 1) % 3]));
        }
        let mut ok_mix = 0usize;
        for k in 0..200usize {
            let x = [
                pat[(1200 + k) % 3],
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let p = sm_m.step_frozen(&x, None);
            ok_mix += usize::from(u8::from(p.pred >= 0.5) == pat[(1200 + k + 1) % 3]);
        }
        let mix_acc = ok_mix as f32 / 200.0;
        let ok_b = sm_m.n_states() == 3 && mix_acc >= 0.99;

        // (c) Regime collapse (period-3 for 600 steps -> constant 0 target for 600 steps) -> bisimulation merge.
        let mut sm_c = StateMachineLearner::new(StateConfig::new(1, 0, seed ^ 0x5503));
        for t in 0..600usize {
            let _ = sm_c.observe(&[pat[t % 3]], None, f32::from(pat[(t + 1) % 3]));
        }
        let pre_st = sm_c.n_states();
        for t in 600..1200usize {
            let _ = sm_c.observe(&[pat[t % 3]], None, 0.0);
        }
        let ok_c = pre_st == 3 && sm_c.stats().bisim_merged >= 1 && sm_c.n_states() <= 2;

        let ok = ok_a && ok_b && ok_c;
        passed += usize::from(ok);
        println!(
            "  seed {seed}: noise_st={} | mix(st={}, acc={mix_acc:.3}) | collapse({pre_st}->{}, merges={}) => {}",
            sm_n.n_states(),
            sm_m.n_states(),
            sm_c.n_states(),
            sm_c.stats().bisim_merged,
            pf(ok)
        );
    }
    let ok = passed >= 10;
    println!("R5 RESULT: {passed}/12 (need >=10) => {}", pf(ok));
    ok
}
