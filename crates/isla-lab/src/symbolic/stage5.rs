//! Stage 5.1 confirmatory suite (`R1..R8` on 24 strictly unseen seeds `24000..=24023`):
//! deterministic recursive state discovery, multi-horizon symmetry breaking (+ H=1 ablation),
//! feedback-free rollout, aliased delayed-cue control, white-noise zero-spike immunity & pure
//! all-reachable Moore bisimulation (+ enable_bisim=false ablation), encoding symmetry
//! (bit inversion + feature permutation + action swap), multi-episode `init_q` reuse, and
//! independently generated random minimal 2-state (confirmatory) & 3-state (diagnostic) DFAs.

use isla_core::expr::next_u32;
use isla_core::{StateConfig, StateMachineLearner};

const S51_SEEDS: std::ops::RangeInclusive<u64> = 24000..=24023;
const N_SEEDS: usize = 24;

pub fn run_stage5() -> bool {
    println!(
        "\n=== ISLA v2 Stage 5.1 Confirmatory Suite (24 strictly unseen seeds 24000..=24023) ==="
    );
    let r1 = run_r1_period3_cycle();
    let r2 = run_r2_debruijn3_and_ablation();
    let r3 = run_r3_hidden_parity_continuous();
    let r4 = run_r4_aliased_delayed_cue_control();
    let r5 = run_r5_noise_mix_and_pure_bisim();
    let r6 = run_r6_encoding_symmetry();
    let r7 = run_r7_multi_episode_init_reuse();
    let r8a = run_r8_random_dfas(2, 2000, true);
    let _r8b_diag = run_r8_random_dfas(3, 2400, false);
    let all = r1 && r2 && r3 && r4 && r5 && r6 && r7 && r8a;
    println!(
        "\nSTAGE 5.1 SUMMARY: R1={} R2={} R3={} R4={} R5={} R6={} R7={} R8a={} (R8b=DIAG) => {}",
        pf(r1),
        pf(r2),
        pf(r3),
        pf(r4),
        pf(r5),
        pf(r6),
        pf(r7),
        pf(r8a),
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
    for o in [0u8, 1u8] {
        let qp = sm.query(&[o], None);
        let fp = sm.clone().step_frozen(&[o], None);
        assert_eq!(qp, fp, "query disagreed with step_frozen on o={o}");
    }
    let mut sm_obs = sm.clone();
    let mut ok_obs = 0usize;
    for k in 0..steps {
        let cur = pat[(start_t + k) % p];
        let pred = sm_obs.step_frozen(&[cur], None);
        ok_obs += usize::from(u8::from(pred.pred >= 0.5) == pat[(start_t + k + 1) % p]);
    }
    assert_eq!(m_snap, sm_obs.model_bytes().unwrap());

    let mut sm_auto = sm.clone();
    let mut cur = pat[start_t % p];
    let mut ok_auto = 0usize;
    for k in 0..steps {
        let pred = sm_auto.step_frozen(&[cur], None);
        let nxt = u8::from(pred.pred >= 0.5);
        ok_auto += usize::from(nxt == pat[(start_t + k + 1) % p]);
        cur = nxt;
    }
    assert_eq!(m_snap, sm_auto.model_bytes().unwrap());
    (ok_obs as f32 / steps as f32, ok_auto as f32 / steps as f32)
}

fn run_r1_period3_cycle() -> bool {
    println!("\n-- R1: Period-3 Cycle (100100...) & Autonomous Self-Rollout --");
    let pat = [1u8, 0, 0];
    let (mut passed, mut s_obs, mut s_auto) = (0usize, 0.0f32, 0.0f32);
    for seed in S51_SEEDS {
        let mut sm = StateMachineLearner::new(StateConfig::new(1, 0, seed ^ 0x5100));
        for t in 0..600usize {
            let _ = sm.observe(&[pat[t % 3]], None, f32::from(pat[(t + 1) % 3]));
        }
        let (obs_acc, auto_acc) = eval_cycle_rollouts(&mut sm, &pat, 600, 200);
        s_obs += obs_acc;
        s_auto += auto_acc;
        let ok = obs_acc >= 0.99 && auto_acc >= 0.99 && sm.n_states() == 3;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: obs={obs_acc:.3} auto={auto_acc:.3} st={}",
                sm.n_states()
            );
        }
    }
    let ok = passed >= 20;
    println!(
        "R1 RESULT: {passed}/{N_SEEDS} (need >=20), means=(obs={:.3}, auto={:.3}) => {}",
        s_obs / N_SEEDS as f32,
        s_auto / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn run_r2_debruijn3_and_ablation() -> bool {
    println!("\n-- R2: 3rd-Order de Bruijn (00010111...) + H=1 Necessity Ablation --");
    let pat = [0u8, 0, 0, 1, 0, 1, 1, 1];
    let (mut passed, mut h1_passed) = (0usize, 0usize);
    let (mut s_obs, mut s_auto, mut s_h1) = (0.0f32, 0.0f32, 0.0f32);
    for seed in S51_SEEDS {
        let mut sm = StateMachineLearner::new(StateConfig::new(1, 0, seed ^ 0x5200));
        let mut sm_h1 = StateMachineLearner::new(StateConfig {
            horizon: 1,
            ..StateConfig::new(1, 0, seed ^ 0x5200)
        });
        for t in 0..2400usize {
            let o = [pat[t % 8]];
            let y = f32::from(pat[(t + 1) % 8]);
            let _ = sm.observe(&o, None, y);
            let _ = sm_h1.observe(&o, None, y);
        }
        let (obs_acc, auto_acc) = eval_cycle_rollouts(&mut sm, &pat, 2400, 200);
        let (h1_obs, h1_auto) = eval_cycle_rollouts(&mut sm_h1, &pat, 2400, 200);
        s_obs += obs_acc;
        s_auto += auto_acc;
        s_h1 += h1_auto;
        let ok = obs_acc >= 0.99 && auto_acc >= 0.99 && sm.n_states() <= 10;
        let ok_h1 = h1_obs >= 0.99 && h1_auto >= 0.99;
        passed += usize::from(ok);
        h1_passed += usize::from(ok_h1);
        if !ok {
            println!(
                "  MISS(H=3) seed {seed}: obs={obs_acc:.3} auto={auto_acc:.3} st={}",
                sm.n_states()
            );
        }
    }
    let ok = passed >= 19 && h1_passed <= 4;
    println!(
        "R2 RESULT: H=3 {passed}/{N_SEEDS} (need >=19, obs={:.3} auto={:.3}) | H=1 ablation {h1_passed}/{N_SEEDS} (need <=4, auto={:.3}) => {}",
        s_obs / N_SEEDS as f32,
        s_auto / N_SEEDS as f32,
        s_h1 / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn eval_parity_stream(seed: u64, inverted_perm: bool) -> (f32, usize) {
    let mut rng = seed ^ 0x5300_0001 ^ u64::from(inverted_perm);
    let mut sm = StateMachineLearner::new(StateConfig::new(
        4,
        0,
        seed ^ 0x5300 ^ (u64::from(inverted_perm) << 4),
    ));
    let slot = if inverted_perm {
        (next_u32(&mut rng) as usize) % 4
    } else {
        0
    };
    let mut h = 0u8;
    for _ in 0..1000 {
        let s = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let mut x = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        x[slot] = if inverted_perm { 1 - s } else { s };
        let _ = sm.observe(&x, None, f32::from(h));
    }
    let m_snap = sm.model_bytes().unwrap();
    let mut ok_n = 0usize;
    for _ in 0..300 {
        let s = (next_u32(&mut rng) & 1) as u8;
        h ^= s;
        let mut x = [
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        x[slot] = if inverted_perm { 1 - s } else { s };
        let p = sm.step_frozen(&x, None);
        ok_n += usize::from((p.pred >= 0.5) == (h == 1));
    }
    assert_eq!(m_snap, sm.model_bytes().unwrap());
    (ok_n as f32 / 300.0, sm.n_states())
}

fn run_r3_hidden_parity_continuous() -> bool {
    println!("\n-- R3: Hidden 2-State Parity (300-Step Feedback-Free Rollout) --");
    let (mut passed, mut sum_acc) = (0usize, 0.0f32);
    for seed in S51_SEEDS {
        let (acc, st) = eval_parity_stream(seed, false);
        sum_acc += acc;
        let ok = acc >= 0.99 && st == 2;
        passed += usize::from(ok);
        if !ok {
            println!("  MISS seed {seed}: rollout300={acc:.3} st={st}");
        }
    }
    let ok = passed >= 20;
    println!(
        "R3 RESULT: {passed}/{N_SEEDS} (need >=20), mean_rollout300={:.3} => {}",
        sum_acc / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn eval_delayed_cue_control(seed: u64, inverted_perm_swap: bool) -> (f32, f32, usize) {
    let mut rng = seed ^ 0x5400_0001 ^ u64::from(inverted_perm_swap);
    let (cue_slot, junc_slot) = if inverted_perm_swap {
        let cs = (next_u32(&mut rng) as usize) % 4;
        let js = (cs + 1 + (next_u32(&mut rng) as usize) % 3) % 4;
        (cs, js)
    } else {
        (0usize, 1usize)
    };
    let make_obs = |step: usize, cue: u8, rng: &mut u64| -> [u8; 4] {
        let mut obs = [
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
        ];
        let cue_val = if step == 0 { cue } else { 0 };
        let junc_val = u8::from(step == 3);
        obs[cue_slot] = if inverted_perm_swap {
            1 - cue_val
        } else {
            cue_val
        };
        obs[junc_slot] = if inverted_perm_swap {
            1 - junc_val
        } else {
            junc_val
        };
        obs
    };
    let mut sm = StateMachineLearner::new(StateConfig::new(
        4,
        2,
        seed ^ 0x5400 ^ (u64::from(inverted_perm_swap) << 4),
    ));
    for ep in 0..900usize {
        sm.reset_episode();
        let cue = (next_u32(&mut rng) & 1) as u8;
        let want = u16::from(if inverted_perm_swap { 1 - cue } else { cue });
        let exp = if ep < 350 {
            40
        } else if ep < 650 {
            15
        } else {
            5
        };
        let (mut pa, mut rew) = (None, 0.0f32);
        for step in 0..4usize {
            let obs = make_obs(step, cue, &mut rng);
            let act = sm.step_control(&obs, pa, rew, exp, true);
            pa = Some(act);
            rew = if step == 3 {
                f32::from(act == want)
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
        let want = u16::from(if inverted_perm_swap { 1 - cue } else { cue });
        for step in 0..4usize {
            let obs = make_obs(step, cue, &mut rng);
            let q = sm.select_action_frozen(&obs);
            if step == 3 {
                props += usize::from(q.is_some());
                clears += usize::from(q.unwrap_or(0) == want);
            }
        }
    }
    assert_eq!(m_snap, sm.model_bytes().unwrap());
    (clears as f32 / 100.0, props as f32 / 100.0, sm.n_states())
}

fn run_r4_aliased_delayed_cue_control() -> bool {
    println!("\n-- R4: Aliased Delayed-Cue Control (Memoryless Ceiling = 0.500) --");
    let (mut passed, mut sum_clr) = (0usize, 0.0f32);
    for seed in S51_SEEDS {
        let (clr, prop, st) = eval_delayed_cue_control(seed, false);
        sum_clr += clr;
        let ok = clr >= 0.95 && st <= 8;
        passed += usize::from(ok);
        if !ok {
            println!("  MISS seed {seed}: clear={clr:.3} prop={prop:.2} st={st}");
        }
    }
    let ok = passed >= 20;
    println!(
        "R4 RESULT: {passed}/{N_SEEDS} (need >=20), mean_clear={:.3} (memoryless_ceil=0.500) => {}",
        sum_clr / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn run_r5_noise_mix_and_pure_bisim() -> bool {
    println!("\n-- R5: White-Noise Zero-Spike, Mixed Stream & Pure Bisimulation (+ Ablation) --");
    let pat = [1u8, 0, 0];
    let (mut passed, mut ok_a_n, mut ok_b_n, mut ok_c_n, mut off_collapse_n) = (0, 0, 0, 0, 0);
    for seed in S51_SEEDS {
        let mut rng = seed ^ 0x5500_0001;
        // (a) Pure white noise: must stay n_states == 1 AND max_states_seen == 1.
        let mut sm_n = StateMachineLearner::new(StateConfig::new(4, 0, seed ^ 0x5501));
        for _ in 0..1000 {
            let x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = sm_n.observe(&x, None, f32::from((next_u32(&mut rng) & 1) as u8));
        }
        let ok_a = sm_n.n_states() == 1 && sm_n.stats().max_states_seen == 1;
        ok_a_n += usize::from(ok_a);

        // (b) Period-3 + 4 random distractors.
        let mut sm_m = StateMachineLearner::new(StateConfig::new(5, 0, seed ^ 0x5502));
        for t in 0..1600usize {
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
                pat[(1600 + k) % 3],
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let p = sm_m.step_frozen(&x, None);
            ok_mix += usize::from(u8::from(p.pred >= 0.5) == pat[(1600 + k + 1) % 3]);
        }
        let mix_acc = ok_mix as f32 / 200.0;
        let ok_b = sm_m.n_states() == 3 && mix_acc >= 0.99;
        ok_b_n += usize::from(ok_b);

        // (c) Pure all-reachable Moore bisimulation collapse + enable_bisim=false ablation.
        let mut sm_c = StateMachineLearner::new(StateConfig::new(1, 0, seed ^ 0x5503));
        let mut sm_off = StateMachineLearner::new(StateConfig {
            enable_bisim: false,
            ..StateConfig::new(1, 0, seed ^ 0x5503)
        });
        for t in 0..600usize {
            let o = [pat[t % 3]];
            let y = f32::from(pat[(t + 1) % 3]);
            let _ = sm_c.observe(&o, None, y);
            let _ = sm_off.observe(&o, None, y);
        }
        let pre_st = sm_c.n_states();
        let pre_stats = sm_c.stats();
        for t in 600..1200usize {
            let o = [pat[t % 3]];
            let _ = sm_c.observe(&o, None, 0.0);
            let _ = sm_off.observe(&o, None, 0.0);
        }
        let d_bisim = sm_c.stats().bisim_merged - pre_stats.bisim_merged;
        let d_prune = sm_c.stats().pruned_unreachable - pre_stats.pruned_unreachable;
        let ok_c = pre_st == 3 && d_bisim >= 2 && d_prune == 0 && sm_c.n_states() == 1;
        ok_c_n += usize::from(ok_c);
        off_collapse_n += usize::from(sm_off.n_states() <= 2);

        let ok = ok_a && ok_b && ok_c;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: noise(st={},max={}) | mix(st={},acc={mix_acc:.3}) | bisim(pre={pre_st}->end={},db={d_bisim},dp={d_prune})",
                sm_n.n_states(),
                sm_n.stats().max_states_seen,
                sm_m.n_states(),
                sm_c.n_states(),
            );
        }
    }
    let ok = passed >= 20 && off_collapse_n <= 2;
    println!(
        "R5 RESULT: {passed}/{N_SEEDS} all-3 (need >=20: a_zero_spike={ok_a_n}, b_mix={ok_b_n}, c_pure_bisim={ok_c_n}) | bisim_off collapse={off_collapse_n}/{N_SEEDS} (need <=2) => {}",
        pf(ok)
    );
    ok
}

fn run_r6_encoding_symmetry() -> bool {
    println!("\n-- R6: Encoding Symmetry (Bit Inversion + Feature Permutation + Action Swap) --");
    let (mut ok_a, mut ok_b, mut sum_a, mut sum_b) = (0usize, 0usize, 0.0f32, 0.0f32);
    for seed in S51_SEEDS {
        let (acc_a, st_a) = eval_parity_stream(seed, true);
        sum_a += acc_a;
        let pa = acc_a >= 0.99 && st_a == 2;
        ok_a += usize::from(pa);
        let (clr_b, _, st_b) = eval_delayed_cue_control(seed, true);
        sum_b += clr_b;
        let pb = clr_b >= 0.95 && st_b <= 8;
        ok_b += usize::from(pb);
        if !pa || !pb {
            println!(
                "  MISS seed {seed}: inv_parity=({acc_a:.3},st={st_a}) inv_ctrl=({clr_b:.3},st={st_b})"
            );
        }
    }
    let ok = ok_a >= 20 && ok_b >= 20;
    println!(
        "R6 RESULT: inv_perm_parity={ok_a}/{N_SEEDS} (mean={:.3}, need >=20) | inv_perm_swap_ctrl={ok_b}/{N_SEEDS} (mean={:.3}, need >=20) => {}",
        sum_a / N_SEEDS as f32,
        sum_b / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn run_r7_multi_episode_init_reuse() -> bool {
    println!(
        "\n-- R7: Multi-Episode State Initialization Reuse (reset_runtime -> 300-Step Rollout) --"
    );
    let (mut passed, mut sum_acc) = (0usize, 0.0f32);
    for seed in S51_SEEDS {
        let mut rng = seed ^ 0x5700_0001;
        let slot = (next_u32(&mut rng) as usize) % 4;
        let mut sm = StateMachineLearner::new(StateConfig::new(4, 0, seed ^ 0x5700));
        for _ep in 0..40 {
            sm.reset_episode();
            let mut h = 0u8;
            for _ in 0..35 {
                let s = (next_u32(&mut rng) & 1) as u8;
                h ^= s;
                let mut x = [
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                ];
                x[slot] = 1 - s;
                let _ = sm.observe(&x, None, f32::from(h));
            }
        }
        let m_snap = sm.model_bytes().unwrap();
        let mut sm_r = sm.clone();
        sm_r.reset_runtime();
        let mut h = 0u8;
        let mut ok_n = 0usize;
        for _ in 0..300 {
            let s = (next_u32(&mut rng) & 1) as u8;
            h ^= s;
            let mut x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            x[slot] = 1 - s;
            ok_n += usize::from((sm_r.step_frozen(&x, None).pred >= 0.5) == (h == 1));
        }
        assert_eq!(m_snap, sm_r.model_bytes().unwrap());
        let acc = ok_n as f32 / 300.0;
        sum_acc += acc;
        let ok = acc >= 0.99 && sm_r.n_states() == 2;
        passed += usize::from(ok);
        if !ok {
            println!(
                "  MISS seed {seed}: post_reset={acc:.3} st={} init_q={}",
                sm_r.n_states(),
                sm_r.init_state()
            );
        }
    }
    let ok = passed >= 20;
    println!(
        "R7 RESULT: {passed}/{N_SEEDS} (need >=20), mean_post_reset={:.3} => {}",
        sum_acc / N_SEEDS as f32,
        pf(ok)
    );
    ok
}

fn gen_random_minimal_dfa(k: usize, rng: &mut u64) -> (Vec<[u8; 2]>, Vec<u8>) {
    loop {
        let trans: Vec<[u8; 2]> = (0..k)
            .map(|_| {
                [
                    (next_u32(rng) as usize % k) as u8,
                    (next_u32(rng) as usize % k) as u8,
                ]
            })
            .collect();
        let out: Vec<u8> = (0..k).map(|_| (next_u32(rng) & 1) as u8).collect();
        let strong = (0..k).all(|s| {
            let (mut vis, mut stk) = (vec![false; k], vec![s]);
            while let Some(u) = stk.pop() {
                if !vis[u] {
                    vis[u] = true;
                    stk.push(trans[u][0] as usize);
                    stk.push(trans[u][1] as usize);
                }
            }
            vis.into_iter().all(|v| v)
        });
        if !strong {
            continue;
        }
        let mut cls = out.clone();
        for _ in 0..k {
            let (mut sigs, mut nxt) = (Vec::new(), vec![0u8; k]);
            for q in 0..k {
                let s = (cls[q], cls[trans[q][0] as usize], cls[trans[q][1] as usize]);
                nxt[q] = sigs.iter().position(|x| *x == s).unwrap_or_else(|| {
                    sigs.push(s);
                    sigs.len() - 1
                }) as u8;
            }
            cls = nxt;
        }
        let n_cls = (*cls.iter().max().unwrap_or(&0) as usize) + 1;
        if n_cls != k {
            continue;
        }
        let memless = (0..k).all(|q| out[trans[q][0] as usize] == out[trans[0][0] as usize])
            && (0..k).all(|q| out[trans[q][1] as usize] == out[trans[0][1] as usize]);
        if !memless {
            return (trans, out);
        }
    }
}

fn run_r8_random_dfas(k: usize, train_steps: usize, confirmatory: bool) -> bool {
    let label = if confirmatory {
        format!("R8a: Random Minimal {k}-State DFAs (Confirmatory)")
    } else {
        format!("R8b: Random Minimal {k}-State DFAs (Honest Diagnostic)")
    };
    println!("\n-- {label} --");
    let (mut passed, mut sum_acc, mut sum_mem) = (0usize, 0.0f32, 0.0f32);
    for seed in S51_SEEDS {
        let mut rng = seed ^ ((k as u64) << 16) ^ 0x5800_0001;
        let (trans, out) = gen_random_minimal_dfa(k, &mut rng);
        let slot = (next_u32(&mut rng) as usize) % 3;
        let mut sm =
            StateMachineLearner::new(StateConfig::new(3, 0, seed ^ 0x5800 ^ ((k as u64) << 8)));
        let mut q = 0usize;
        for _ in 0..train_steps {
            let s = (next_u32(&mut rng) & 1) as u8;
            q = trans[q][s as usize] as usize;
            let mut x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            x[slot] = s;
            let _ = sm.observe(&x, None, f32::from(out[q]));
        }
        let m_snap = sm.model_bytes().unwrap();
        let (mut ok_n, mut c0, mut c1, mut cx, mut cnx) = (0usize, 0, 0, 0, 0);
        for _ in 0..300 {
            let s = (next_u32(&mut rng) & 1) as u8;
            q = trans[q][s as usize] as usize;
            let y = out[q];
            let mut x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            x[slot] = s;
            ok_n += usize::from((sm.step_frozen(&x, None).pred >= 0.5) == (y == 1));
            c0 += usize::from(y == 0);
            c1 += usize::from(y == 1);
            cx += usize::from(y == s);
            cnx += usize::from(y == 1 - s);
        }
        assert_eq!(m_snap, sm.model_bytes().unwrap());
        let acc = ok_n as f32 / 300.0;
        let mem_ceil = c0.max(c1).max(cx).max(cnx) as f32 / 300.0;
        sum_acc += acc;
        sum_mem += mem_ceil;
        let ok = acc >= 0.99 && (!confirmatory || sm.n_states() == k);
        passed += usize::from(ok);
        if !ok && confirmatory {
            println!(
                "  MISS seed {seed}: acc={acc:.3} mem={mem_ceil:.3} st={} trans={trans:?} out={out:?}",
                sm.n_states()
            );
        }
    }
    let ok = passed >= 20;
    if confirmatory {
        println!(
            "R8a RESULT: {passed}/{N_SEEDS} (need >=20), mean_acc={:.3} (memoryless_ceil={:.3}) => {}",
            sum_acc / N_SEEDS as f32,
            sum_mem / N_SEEDS as f32,
            pf(ok)
        );
    } else {
        println!(
            "R8b DIAGNOSTIC: {passed}/{N_SEEDS} exact (>=0.99), mean_acc={:.3} (memoryless_ceil={:.3})",
            sum_acc / N_SEEDS as f32,
            sum_mem / N_SEEDS as f32
        );
    }
    ok
}
