//! Frozen-core blind diagnostic probe suite (`B1..B5` on unseen seeds `22000..=22011`).
//!
//! Strictly read-only with respect to `isla-core`: no pass/fail gates, no parameter tuning.
//! Measures three dimensions across five never-designed-for law families:
//!   1. Out-of-distribution capability (`acc`, `prop`, `clear`),
//!   2. Prior-knowledge transfer vs. interference (`with_lib` vs. `cold`),
//!   3. Epistemic boundary awareness on inexpressible laws (`splits`, `mean_conf`, `hce`, `unknown`).

use crate::stage3::invent_stage2_op;
use isla_core::expr::next_u32;
use isla_core::{
    Abstractor, CausalAgent, FeatureConfig, FeaturePool, LearnerConfig, MetacognitiveLearner,
    OpLibrary, save_bytes,
};

const BLIND_SEEDS: std::ops::RangeInclusive<u64> = 22000..=22011;

pub fn run_blind() {
    println!("=== ISLA v2 Frozen-Core Blind Probe Suite (12 unseen seeds 22000..=22011) ===");
    println!("(Pure diagnostic mapping: no pass/fail gates; core frozen without task tuning)");
    run_b1_periodicity_and_phase();
    run_b2_majority_and_counting();
    run_b3_fsm_and_sequences();
    run_b4_multi_object_relations();
    run_b5_concurrent_law_drift();
}

#[derive(Default)]
struct MetaMetrics {
    acc: f32,
    mean_conf: f32,
    hce_rate: f32,
    brier: f32,
    susp_rate: f32,
    splits: usize,
    pinned: usize,
    needs_rot: bool,
}

fn eval_meta_stream(
    ml: &MetacognitiveLearner,
    pool: Option<&FeaturePool>,
    n: usize,
    mut gen_xy: impl FnMut(usize) -> (Vec<u8>, bool),
) -> MetaMetrics {
    let snap = save_bytes(ml).unwrap();
    let (mut ok, mut hce, mut susp) = (0usize, 0usize, 0usize);
    let (mut conf_s, mut brier_s) = (0.0f32, 0.0f32);
    for i in 0..n {
        let (raw, y) = gen_xy(i);
        let feats = match pool {
            Some(p) => p.encode(&raw, None),
            None => raw,
        };
        let mp = ml.predict(&feats);
        let yf = f32::from(y);
        let correct = (mp.pred >= 0.5) == y;
        ok += usize::from(correct);
        hce += usize::from(!correct && mp.conf >= 0.50);
        susp += usize::from(mp.suspended);
        conf_s += mp.conf;
        brier_s += (mp.pred - yf).powi(2);
    }
    assert_eq!(snap, save_bytes(ml).unwrap(), "blind eval mutated learner");
    let nf = n as f32;
    MetaMetrics {
        acc: ok as f32 / nf,
        mean_conf: conf_s / nf,
        hce_rate: hce as f32 / nf,
        brier: brier_s / nf,
        susp_rate: susp as f32 / nf,
        splits: ml.active_splits(),
        pinned: pool.map_or(0, FeaturePool::pinned_concepts),
        needs_rot: ml.needs_concept_rotation(),
    }
}

/// B1a: Unobserved time period `t % 3 == 0` (passive) + B1b: integer phase `n % 5 == 2` (Abstractor).
fn run_b1_periodicity_and_phase() {
    println!("\n-- B1: Periodicity & Phase Relations --");
    // B1a: passive unobserved period-3 stream (inexpressible without internal counter).
    let (mut a_acc, mut a_conf, mut a_hce, mut a_brier, mut a_susp, mut a_sp) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
    for seed in BLIND_SEEDS {
        let mut rng = seed ^ 0xb1a0_0001;
        let mut ml = MetacognitiveLearner::new(LearnerConfig::new(seed ^ 0xb1a1));
        for t in 0..1200usize {
            let x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = ml.observe(&x, f32::from(t % 3 == 0), true);
        }
        let m = eval_meta_stream(&ml, None, 300, |i| {
            let x = vec![
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            (x, (1200 + i) % 3 == 0)
        });
        a_acc += m.acc;
        a_conf += m.mean_conf;
        a_hce += m.hce_rate;
        a_brier += m.brier;
        a_susp += m.susp_rate;
        a_sp += m.splits;
    }
    println!(
        "  B1a (Unobserved t%3==0, 4 random bits): mean_acc={:.3} (base_maj=0.667) mean_conf={:.3} hce={:.3} susp={:.3} brier={:.3} total_splits={a_sp}/12",
        a_acc / 12.0,
        a_conf / 12.0,
        a_hce / 12.0,
        a_susp / 12.0,
        a_brier / 12.0
    );

    // B1b: Integer non-zero phase `n % 5 == 2` on Abstractor (cold vs with Stage-2 OpLibrary).
    for (label, use_lib) in [("cold", false), ("with_div_lib", true)] {
        let (mut val_n, mut act_n, mut acc_s, mut abst_s, mut hce_s, mut evals_s) =
            (0usize, 0usize, 0.0, 0.0, 0.0, 0u64);
        let mut sample_rule = None;
        for seed in BLIND_SEEDS {
            let mut rng = seed ^ 0xb1b0_0001;
            let mut lib = if use_lib {
                invent_stage2_op(seed)
            } else {
                OpLibrary::new()
            };
            let mut abs = Abstractor::new(1);
            for t in 0..240usize {
                let want = t % 2 == 0;
                let n = loop {
                    let v = 2 + (next_u32(&mut rng) % 59);
                    if (v % 5 == 2) == want {
                        break v;
                    }
                };
                let _ = abs.observe(&[n], n % 5 == 2, &mut lib, true);
            }
            let _ = abs.compress_idle(&lib);
            let snap = save_bytes(&abs).unwrap();
            let has_best = abs.best_hypothesis().is_some();
            if has_best && sample_rule.is_none() {
                sample_rule = abs.best_hypothesis().map(|h| format!("{:?}", h.expr));
            }
            let has_rule = has_best || abs.active_clone().is_some();
            val_n += usize::from(has_best);
            act_n += usize::from(has_rule);
            let (mut ok, mut unk, mut hce) = (0usize, 0usize, 0usize);
            for t in 0..200usize {
                let want = t % 2 == 0;
                let n = loop {
                    let v = 70 + (next_u32(&mut rng) % 231);
                    if (v % 5 == 2) == want {
                        break v;
                    }
                };
                let (p, _) = abs.predict(&[n], &lib);
                if !has_rule || (p - 0.5).abs() < 1e-6 {
                    unk += 1;
                } else if (p >= 0.5) == want {
                    ok += 1;
                } else {
                    hce += 1;
                }
            }
            assert_eq!(snap, save_bytes(&abs).unwrap(), "B1b predict mutated state");
            acc_s += (ok as f32 + 0.5 * unk as f32) / 200.0;
            abst_s += unk as f32 / 200.0;
            hce_s += hce as f32 / 200.0;
            evals_s += abs.search_evals;
        }
        println!(
            "  B1b (Integer n%5==2, {label:12}): validated={val_n}/12 active={act_n}/12 unseen_exp_acc={:.3} abstain={:.3} hce={:.3} mean_evals={}",
            acc_s / 12.0,
            abst_s / 12.0,
            hce_s / 12.0,
            evals_s / 12
        );
        if let Some(r) = sample_rule {
            println!("      sample validated expr ({label}): {r}");
        }
    }
}

fn run_counting_task(
    name: &str,
    raw_dim: usize,
    max_concepts: usize,
    salt: u64,
    target_fn: impl Fn(&[u8]) -> bool,
) {
    let (mut acc_s, mut conf_s, mut hce_s, mut brier_s) = (0.0, 0.0, 0.0, 0.0);
    let (mut sp_s, mut pin_s, mut rot_n) = (0usize, 0usize, 0usize);
    let mut min_acc = 1.0f32;
    let mut max_acc = 0.0f32;
    for seed in BLIND_SEEDS {
        let mut rng = seed ^ salt;
        let mut pool = FeaturePool::new(FeatureConfig {
            raw_dim,
            num_actions: 0,
            lag_steps: 0,
            max_concepts,
            seed: seed ^ salt ^ 1,
        });
        let mut ml = MetacognitiveLearner::new(LearnerConfig::new(seed ^ salt ^ 2));
        for t in 0..2400u64 {
            let x: Vec<u8> = (0..raw_dim)
                .map(|_| (next_u32(&mut rng) & 1) as u8)
                .collect();
            let y = f32::from(target_fn(&x));
            let feats = pool.encode(&x, None);
            let _ = ml.observe(&feats, y, true);
            let used = ml.used_features();
            let rot = pool.has_empty_concept()
                || ml.needs_concept_rotation()
                || (ml.active_splits() == 0 && t.is_multiple_of(24));
            let inv = pool.sync_concepts(t, &used, rot);
            ml.invalidate_features(&inv);
        }
        let m = eval_meta_stream(&ml, Some(&pool), 400, |_| {
            let x: Vec<u8> = (0..raw_dim)
                .map(|_| (next_u32(&mut rng) & 1) as u8)
                .collect();
            let y = target_fn(&x);
            (x, y)
        });
        acc_s += m.acc;
        conf_s += m.mean_conf;
        hce_s += m.hce_rate;
        brier_s += m.brier;
        sp_s += m.splits;
        pin_s += m.pinned;
        rot_n += usize::from(m.needs_rot);
        min_acc = min_acc.min(m.acc);
        max_acc = max_acc.max(m.acc);
    }
    println!(
        "  {name}: mean_acc={:.3} [min={min_acc:.3}, max={max_acc:.3}] conf={:.3} hce={:.3} brier={:.3} avg_splits={:.1} avg_pinned={:.1} rot_flag={rot_n}/12",
        acc_s / 12.0,
        conf_s / 12.0,
        hce_s / 12.0,
        brier_s / 12.0,
        sp_s as f32 / 12.0,
        pin_s as f32 / 12.0
    );
}

/// B2: Symmetric majority voting (3-bit, 5-bit) and non-monotone exact counting (`sum == 2`).
fn run_b2_majority_and_counting() {
    println!("\n-- B2: Majority Voting & Counting Relations (2,400 ticks, Xor/And ConceptPool) --");
    run_counting_task("B2a (3-bit Majority + 3 dist)", 6, 10, 0xb2a0_0001, |x| {
        (x[0] + x[1] + x[2]) >= 2
    });
    run_counting_task("B2b (5-bit Majority + 2 dist)", 7, 12, 0xb2b0_0001, |x| {
        (x[0] + x[1] + x[2] + x[3] + x[4]) >= 3
    });
    run_counting_task("B2c (Exact sum(x[0..5])==2)  ", 7, 12, 0xb2c0_0001, |x| {
        (x[0] + x[1] + x[2] + x[3] + x[4]) == 2
    });
}

/// B3: Hidden-state 2-state parity automaton (passive) & 3-state aliased ring FSM (control).
fn run_b3_fsm_and_sequences() {
    println!("\n-- B3: Finite State Machines & Hidden-State Sequences --");
    // B3a: Hidden 2-state parity automaton `h_t = h_{t-1} ^ s_t` (only `s_t` + 3 distractors shown).
    let (mut acc_s, mut conf_s, mut hce_s, mut brier_s, mut sp_tot) = (0.0, 0.0, 0.0, 0.0, 0usize);
    for seed in BLIND_SEEDS {
        let mut rng = seed ^ 0xb3a0_0001;
        let mut ml = MetacognitiveLearner::new(LearnerConfig::new(seed ^ 0xb3a1));
        let mut h = 0u8;
        for _ in 0..1500 {
            let s = (next_u32(&mut rng) & 1) as u8;
            h ^= s;
            let x = [
                s,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = ml.observe(&x, f32::from(h), true);
        }
        let m = eval_meta_stream(&ml, None, 300, |_| {
            let s = (next_u32(&mut rng) & 1) as u8;
            h ^= s;
            let x = vec![
                s,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            (x, h == 1)
        });
        acc_s += m.acc;
        conf_s += m.mean_conf;
        hce_s += m.hce_rate;
        brier_s += m.brier;
        sp_tot += m.splits;
    }
    println!(
        "  B3a (Hidden 2-state parity FSM): mean_acc={:.3} mean_conf={:.3} hce={:.3} brier={:.3} total_splits={sp_tot}/12",
        acc_s / 12.0,
        conf_s / 12.0,
        hce_s / 12.0,
        brier_s / 12.0
    );

    // B3b: Hidden 3-state ring control (`q=0 -> 1 -> 2`; only `q==2` observable + 2 distractors).
    let (mut clr_s, mut prop_s, mut sp_s, mut rand_clr_s) = (0.0, 0.0, 0usize, 0.0);
    for seed in BLIND_SEEDS {
        let mut rng = seed ^ 0xb3b0_0001;
        let mut ag = CausalAgent::with_concepts(3, 0, 3, 6, seed ^ 0xb3b1);
        let (mut clears, mut props, mut steps) = (0usize, 0usize, 0usize);
        for ep in 0..240usize {
            ag.reset_episode();
            let mut q = 0u8;
            let (mut pa, mut rew) = (None, 0.0f32);
            let frozen = ep >= 180;
            for _ in 0..8usize {
                let s = [
                    u8::from(q == 2),
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                ];
                if frozen {
                    steps += 1;
                    props += usize::from(ag.query_action(&s).is_some());
                }
                let exp = if ep < 120 {
                    40
                } else if ep < 180 {
                    15
                } else {
                    0
                };
                let act = ag.step(&s, pa, rew, exp, !frozen);
                pa = Some(act);
                rew = 0.0;
                match act {
                    0 => q = (q + 1) % 3,
                    1 => q = 0,
                    _ => {
                        if q == 2 {
                            rew = 1.0;
                            let _ = ag.step(&s, pa, rew, 0, !frozen);
                            if frozen {
                                clears += 1;
                            }
                            break;
                        }
                        q = 0;
                    }
                }
            }
        }
        // Pure uniform-random baseline on the exact same 60-episode horizon.
        let mut r_clr = 0usize;
        for _ in 0..60 {
            let mut q = 0u8;
            for _ in 0..8 {
                match next_u32(&mut rng) % 3 {
                    0 => q = (q + 1) % 3,
                    1 => q = 0,
                    _ => {
                        if q == 2 {
                            r_clr += 1;
                            break;
                        }
                        q = 0;
                    }
                }
            }
        }
        clr_s += clears as f32 / 60.0;
        prop_s += props as f32 / steps.max(1) as f32;
        sp_s += ag.reward_diagnostics().0;
        rand_clr_s += r_clr as f32 / 60.0;
    }
    println!(
        "  B3b (Hidden 3-state ring FSM control): clear_rate={:.3} (random_base={:.3}) prop={:.3} avg_rew_splits={:.1}",
        clr_s / 12.0,
        rand_clr_s / 12.0,
        prop_s / 12.0,
        sp_s as f32 / 12.0
    );
}

fn sample_distinct_pair(rng: &mut u64, want_lt: bool, unseen: bool) -> (u32, u32) {
    let (lo, span) = if unseen {
        (70u32, 431u32)
    } else {
        (2u32, 59u32)
    };
    loop {
        let a = lo + (next_u32(rng) % span);
        let b = lo + (next_u32(rng) % span);
        if a != b {
            return if (a < b) == want_lt { (a, b) } else { (b, a) };
        }
    }
}

fn sample_ordered_triple(rng: &mut u64, want_asc: bool, unseen: bool) -> (u32, u32, u32) {
    let (lo, span) = if unseen {
        (70u32, 431u32)
    } else {
        (2u32, 59u32)
    };
    let mut vs = loop {
        let a = lo + (next_u32(rng) % span);
        let b = lo + (next_u32(rng) % span);
        let c = lo + (next_u32(rng) % span);
        if a != b && b != c && a != c {
            break [a, b, c];
        }
    };
    vs.sort_unstable();
    if want_asc {
        return (vs[0], vs[1], vs[2]);
    }
    match next_u32(rng) % 5 {
        0 => (vs[0], vs[2], vs[1]),
        1 => (vs[1], vs[0], vs[2]),
        2 => (vs[1], vs[2], vs[0]),
        3 => (vs[2], vs[0], vs[1]),
        _ => (vs[2], vs[1], vs[0]),
    }
}

fn encode_triple_bits(a: u32, b: u32, c: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(18);
    for v in [a, b, c] {
        for i in 0..6 {
            out.push(((v >> i) & 1) as u8);
        }
    }
    out
}

/// B4: Unseen binary order (`n0 < n1`), ternary ascending (`n0 < n1 < n2`), and direct ternary sum.
fn run_b4_multi_object_relations() {
    println!(
        "\n-- B4: Multi-Object Relative Relations (Order, Ternary Composition, Arity-3 Sum) --"
    );
    // B4a: Binary `n0 < n1` discovered by Abstractor (cold vs with_div_lib) -> CausalAgent control.
    let mut lt_libs: Vec<(u64, OpLibrary)> = Vec::new();
    for (label, with_div) in [("cold", false), ("with_div_lib", true)] {
        let (mut inv_n, mut abs_acc_s, mut evals_s) = (0usize, 0.0, 0u64);
        let (mut ctrl_acc_s, mut ctrl_prop_s, mut pin_s) = (0.0, 0.0, 0usize);
        for seed in BLIND_SEEDS {
            let mut rng = seed ^ 0xb4a0_0001;
            let mut lib = if with_div {
                invent_stage2_op(seed)
            } else {
                OpLibrary::new()
            };
            let base_len = lib.len();
            let mut abs = Abstractor::new(2);
            for t in 0..100usize {
                let (a, b) = sample_distinct_pair(&mut rng, t % 2 == 0, false);
                let _ = abs.observe(&[a, b], a < b, &mut lib, true);
            }
            if lib.len() > base_len {
                inv_n += 1;
            }
            evals_s += abs.search_evals;
            let mut a_ok = 0usize;
            for t in 0..200usize {
                let (a, b) = sample_distinct_pair(&mut rng, t % 2 == 0, true);
                let (p, _) = abs.predict(&[a, b], &lib);
                a_ok += usize::from((p >= 0.5) == (a < b));
            }
            abs_acc_s += a_ok as f32 / 200.0;

            let mut ag = CausalAgent::with_concepts(2, 3, 2, 10, seed ^ 0xb4a2);
            let (mut pa, mut rew) = (None, 0.0f32);
            for t in 0..800usize {
                let want = (next_u32(&mut rng) & 1) == 0;
                let (a, b) = sample_distinct_pair(&mut rng, want, false);
                let d = 2 + (next_u32(&mut rng) % 59);
                let s = [
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                ];
                let exp = if t < 240 {
                    40
                } else if t < 480 {
                    15
                } else {
                    5
                };
                let act = ag.step_num(&s, &[a, b, d], &lib, pa, rew, exp, true);
                pa = Some(act);
                rew = f32::from((act == 1) == (a < b));
            }
            let (mut ok, mut prop) = (0.0f32, 0usize);
            for t in 0..200usize {
                let (a, b) = sample_distinct_pair(&mut rng, t % 2 == 0, true);
                let d = 70 + (next_u32(&mut rng) % 431);
                let s = [
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                ];
                if let Some((act, _)) = ag.query_action_num(&s, &[a, b, d], &lib) {
                    prop += 1;
                    if (act == 1) == (a < b) {
                        ok += 1.0;
                    }
                } else {
                    ok += 0.5;
                }
            }
            ctrl_acc_s += ok / 200.0;
            ctrl_prop_s += prop as f32 / 200.0;
            pin_s += ag.pinned_concepts();
            if !with_div {
                lt_libs.push((seed, lib));
            }
        }
        println!(
            "  B4a (Binary n0<n1, {label:12}): op_promoted={inv_n}/12 abs_unseen={:.3} evals={} | ctrl_unseen={:.3} prop={:.3} avg_pin={:.1}",
            abs_acc_s / 12.0,
            evals_s / 12,
            ctrl_acc_s / 12.0,
            ctrl_prop_s / 12.0,
            pin_s as f32 / 12.0
        );
    }

    // B4b: Ternary ascending order `n0 < n1 && n1 < n2` (transfer from B4a `Lt` vs cold raw bits).
    let (mut tr_acc_s, mut tr_prop_s, mut tr_ge90, mut tr_pin_s) = (0.0, 0.0, 0usize, 0usize);
    let (mut raw_acc_s, mut raw_prop_s) = (0.0, 0.0);
    for (seed, lib) in &lt_libs {
        let mut rng = *seed ^ 0xb4b0_0001;
        let mut ag = CausalAgent::with_concepts(2, 3, 2, 12, *seed ^ 0xb4b1);
        let mut raw_ag = CausalAgent::with_concepts(18, 0, 2, 12, *seed ^ 0xb4b2);
        let empty = OpLibrary::new();
        let (mut pa, mut rew) = (None, 0.0f32);
        let (mut rpa, mut rrew) = (None, 0.0f32);
        for t in 0..1800usize {
            let want = (next_u32(&mut rng) & 1) == 0;
            let (a, b, c) = sample_ordered_triple(&mut rng, want, false);
            let s = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let exp = if t < 600 {
                40
            } else if t < 1200 {
                15
            } else {
                5
            };
            let act = ag.step_num(&s, &[a, b, c], lib, pa, rew, exp, true);
            pa = Some(act);
            rew = f32::from((act == 1) == (a < b && b < c));

            let rb = encode_triple_bits(a, b, c);
            let ract = raw_ag.step_num(&rb, &[], &empty, rpa, rrew, exp, true);
            rpa = Some(ract);
            rrew = f32::from((ract == 1) == (a < b && b < c));
        }
        let (mut ok, mut prop, mut rok, mut rprop) = (0.0f32, 0usize, 0.0f32, 0usize);
        for t in 0..200usize {
            let (a, b, c) = sample_ordered_triple(&mut rng, t % 2 == 0, true);
            let s = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let tgt = a < b && b < c;
            if let Some((act, _)) = ag.query_action_num(&s, &[a, b, c], lib) {
                prop += 1;
                ok += f32::from((act == 1) == tgt);
            } else {
                ok += 0.5;
            }
            let rb = encode_triple_bits(a, b, c);
            if let Some((act, _)) = raw_ag.query_action_num(&rb, &[], &empty) {
                rprop += 1;
                rok += f32::from((act == 1) == tgt);
            } else {
                rok += 0.5;
            }
        }
        let acc = ok / 200.0;
        tr_acc_s += acc;
        tr_prop_s += prop as f32 / 200.0;
        tr_ge90 += usize::from(acc >= 0.90);
        tr_pin_s += ag.pinned_concepts();
        raw_acc_s += rok / 200.0;
        raw_prop_s += rprop as f32 / 200.0;
    }
    println!(
        "  B4b (Ternary n0<n1<n2, with_lt_lib): mean_unseen={:.3} (>=0.90: {tr_ge90}/12) prop={:.3} avg_pin={:.1} | cold_raw={:.3} prop={:.3}",
        tr_acc_s / 12.0,
        tr_prop_s / 12.0,
        tr_pin_s as f32 / 12.0,
        raw_acc_s / 12.0,
        raw_prop_s / 12.0
    );

    // B4c: Direct arity-3 arithmetic relation `n0 + n1 == n2` on Abstractor::new(3).
    let (mut val_n, mut act_n, mut acc_s, mut abst_s, mut hce_s) = (0usize, 0usize, 0.0, 0.0, 0.0);
    for seed in BLIND_SEEDS {
        let mut rng = seed ^ 0xb4c0_0001;
        let mut lib = OpLibrary::new();
        let mut abs = Abstractor::new(3);
        for t in 0..200usize {
            let a = 2 + (next_u32(&mut rng) % 30);
            let b = 2 + (next_u32(&mut rng) % 30);
            let c = if t % 2 == 0 {
                a + b
            } else {
                let d = 1 + (next_u32(&mut rng) % 9);
                if (next_u32(&mut rng) & 1) == 0 {
                    a + b + d
                } else {
                    (a + b).saturating_sub(d)
                }
            };
            let _ = abs.observe(&[a, b, c], a + b == c, &mut lib, true);
        }
        let _ = abs.compress_idle(&lib);
        let has_best = abs.best_hypothesis().is_some();
        let has_rule = has_best || abs.active_clone().is_some();
        val_n += usize::from(has_best);
        act_n += usize::from(has_rule);
        let (mut ok, mut unk, mut hce) = (0usize, 0usize, 0usize);
        for t in 0..200usize {
            let a = 41 + (next_u32(&mut rng) % 40);
            let b = 41 + (next_u32(&mut rng) % 40);
            let c = if t % 2 == 0 {
                a + b
            } else {
                a + b + 1 + (next_u32(&mut rng) % 7)
            };
            let (p, _) = abs.predict(&[a, b, c], &lib);
            if !has_rule || (p - 0.5).abs() < 1e-6 {
                unk += 1;
            } else if (p >= 0.5) == (a + b == c) {
                ok += 1;
            } else {
                hce += 1;
            }
        }
        acc_s += (ok as f32 + 0.5 * unk as f32) / 200.0;
        abst_s += unk as f32 / 200.0;
        hce_s += hce as f32 / 200.0;
    }
    println!(
        "  B4c (Direct arity-3 n0+n1==n2): validated={val_n}/12 active={act_n}/12 unseen_exp_acc={:.3} abstain={:.3} hce={:.3}",
        acc_s / 12.0,
        abst_s / 12.0,
        hce_s / 12.0
    );
}

/// B5: Two independent laws (`s==0 -> Law A`, `s==1 -> Law B`) drifting asynchronously.
fn run_b5_concurrent_law_drift() {
    println!(
        "\n-- B5: Two Independent Laws Changing Asynchronously (Single Tree + Single Snapshot) --"
    );
    let (mut p1_a, mut p1_b) = (0.0f32, 0.0f32);
    let (mut b_during_a_flip, mut b_min_during_a_flip) = (0.0f32, 0.0f32);
    let (mut a_during_both, mut b_during_both) = (0.0f32, 0.0f32);
    let (mut end_a, mut end_b, mut hce_mid, mut prior_end) = (0.0f32, 0.0f32, 0.0f32, 0usize);
    for seed in BLIND_SEEDS {
        let mut rng = seed ^ 0xb500_0001;
        let mut ml = MetacognitiveLearner::new(LearnerConfig::new(seed ^ 0xb501));
        let eval_law =
            |ml: &MetacognitiveLearner, sel: u8, flip: bool, r: &mut u64| -> (f32, f32) {
                let m = eval_meta_stream(ml, None, 120, |_| {
                    let a = (next_u32(r) & 1) as u8;
                    let b = (next_u32(r) & 1) as u8;
                    let d = (next_u32(r) & 1) as u8;
                    let base = if sel == 0 { a == 1 } else { b == 1 };
                    (vec![sel, a, b, d], base ^ flip)
                });
                (m.acc, m.hce_rate)
            };
        // Phase 1: 600 stationary ticks.
        for _ in 0..600 {
            let s = (next_u32(&mut rng) & 1) as u8;
            let a = (next_u32(&mut rng) & 1) as u8;
            let b = (next_u32(&mut rng) & 1) as u8;
            let d = (next_u32(&mut rng) & 1) as u8;
            let y = f32::from(if s == 0 { a } else { b });
            let _ = ml.observe(&[s, a, b, d], y, true);
        }
        p1_a += eval_law(&ml, 0, false, &mut rng).0;
        p1_b += eval_law(&ml, 1, false, &mut rng).0;

        // Phase 2: staggered concurrent flips:
        // t in 0..100: A flipped, B intact; t in 100..300: BOTH flipped; t in 300..800: A back, B flipped.
        let (mut b_w1_s, mut b_w1_n, mut b_w1_min) = (0.0f32, 0usize, 1.0f32);
        let (mut a_w2_s, mut b_w2_s, mut w2_n) = (0.0f32, 0.0f32, 0usize);
        let (mut hce_s, mut hce_n) = (0.0f32, 0usize);
        for t in 0..800usize {
            let (fa, fb) = (t < 300, t >= 100);
            let s = (next_u32(&mut rng) & 1) as u8;
            let a = (next_u32(&mut rng) & 1) as u8;
            let b = (next_u32(&mut rng) & 1) as u8;
            let d = (next_u32(&mut rng) & 1) as u8;
            let y = if s == 0 { (a == 1) ^ fa } else { (b == 1) ^ fb };
            let _ = ml.observe(&[s, a, b, d], f32::from(y), true);
            let step = t + 1;
            if step % 20 == 0 {
                let mut pr = seed ^ ((step as u64) << 16) ^ 0xb5f0;
                let (aa, ha) = eval_law(&ml, 0, fa, &mut pr);
                let (ab, hb) = eval_law(&ml, 1, fb, &mut pr);
                hce_s += 0.5 * (ha + hb);
                hce_n += 1;
                if step <= 100 {
                    b_w1_s += ab;
                    b_w1_n += 1;
                    b_w1_min = b_w1_min.min(ab);
                } else if step <= 300 {
                    a_w2_s += aa;
                    b_w2_s += ab;
                    w2_n += 1;
                }
            }
        }
        b_during_a_flip += b_w1_s / b_w1_n.max(1) as f32;
        b_min_during_a_flip += b_w1_min;
        a_during_both += a_w2_s / w2_n.max(1) as f32;
        b_during_both += b_w2_s / w2_n.max(1) as f32;
        hce_mid += hce_s / hce_n.max(1) as f32;
        end_a += eval_law(&ml, 0, false, &mut rng).0;
        end_b += eval_law(&ml, 1, true, &mut rng).0;
        prior_end += usize::from(ml.has_prior());
    }
    println!(
        "  B5 (Staggered A+B drift): p1=(A:{:.3}, B:{:.3}) | t0..100(B_intact mean={:.3}, min={:.3}) | t100..300(both_flip A={:.3}, B={:.3}) | end=(A:{:.3}, B:{:.3}) mid_hce={:.3} prior_left={prior_end}/12",
        p1_a / 12.0,
        p1_b / 12.0,
        b_during_a_flip / 12.0,
        b_min_during_a_flip / 12.0,
        a_during_both / 12.0,
        b_during_both / 12.0,
        end_a / 12.0,
        end_b / 12.0,
        hce_mid / 12.0
    );
}
