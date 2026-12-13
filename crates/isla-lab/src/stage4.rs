//! Stage 4 Round 1 confirmatory suite (`S4a`, `S4b`, `S4c` on unseen seeds `20900..=20911`)
//! and noisy mid-reversal trajectory boundary probe (`D6` on unseen seeds `21000..=21011`).

use crate::stage3::{eval_pair_frozen_cov, invent_stage2_op, sample_pair};
use isla_core::expr::next_u32;
use isla_core::{
    BinOp, BoolExpr, CausalAgent, CmpOp, FeatureConfig, FeaturePool, LearnerConfig,
    MetacognitiveLearner, NumExpr, OpLibrary, save_bytes,
};

const S4_SEEDS: std::ops::RangeInclusive<u64> = 20900..=20911;
const D6_SEEDS: std::ops::RangeInclusive<u64> = 21000..=21011;

pub fn run_stage4() -> bool {
    println!(
        "\n=== ISLA v2 Stage 4 Round 1 Confirmatory Suite (12 unseen seeds 20900..=20911) ==="
    );
    let libs: Vec<(u64, OpLibrary)> = S4_SEEDS.map(|s| (s, invent_stage2_op(s))).collect();
    let s4a = run_s4a_distinct_distractors(&libs);
    let s4b = run_s4b_trajectory_preservation(&libs);
    let s4c = run_s4c_clean_retirement();
    let all = s4a && s4b && s4c;
    println!(
        "\nSTAGE 4 SUMMARY: S4a={} S4b={} S4c={} => {}",
        pf(s4a),
        pf(s4b),
        pf(s4c),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    run_d6_noisy_trajectory_probe();
    all
}

fn pf(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}

/// Builds 12 asymmetric binary predicates whose 24 ordered bindings `(op, 0, 1)` and `(op, 1, 0)`
/// are verified non-constant and pairwise distinct (and distinct from divisibility) on `2..=60`.
fn build_distinct_distractor_lib(useful: Option<BoolExpr>, seed: u64) -> OpLibrary {
    let (a, b) = (NumExpr::Arg(0), NumExpr::Arg(1));
    let specs: [(u32, u32, u32); 12] = [
        (2, 5, 2),
        (2, 7, 3),
        (3, 7, 3),
        (4, 7, 3),
        (2, 9, 4),
        (4, 9, 4),
        (2, 11, 5),
        (3, 11, 5),
        (4, 11, 5),
        (5, 11, 5),
        (2, 13, 6),
        (3, 13, 6),
    ];
    let mut ops: Vec<BoolExpr> = specs
        .iter()
        .map(|&(c, m, k)| {
            let lin = NumExpr::bin(
                BinOp::Add,
                a.clone(),
                NumExpr::bin(BinOp::Mul, b.clone(), NumExpr::Const(c)),
            );
            let rem = NumExpr::bin(BinOp::RepeatSub, lin, NumExpr::Const(m));
            BoolExpr::Cmp(CmpOp::Lt, rem, NumExpr::Const(k))
        })
        .collect();
    // Verify all 24 ordered bindings are non-constant and pairwise distinct on training support.
    let mut check_lib = OpLibrary::new();
    for e in &ops {
        check_lib.promote(2, e.clone());
    }
    let mut prng = 0x54a0_0001u64;
    let probe: Vec<(u32, u32)> = (0..256)
        .map(|t| sample_pair(&mut prng, t % 2 == 0, false))
        .collect();
    let div_tt: Vec<bool> = probe.iter().map(|&(x, y)| x.is_multiple_of(y)).collect();
    let mut tables: Vec<Vec<bool>> = Vec::with_capacity(24);
    for id in 0..check_lib.len() {
        let (_, expr) = check_lib.get(id).unwrap();
        for &(i0, i1) in &[(0usize, 1usize), (1, 0)] {
            let tt: Vec<bool> = probe
                .iter()
                .map(|&(x, y)| {
                    let args = [x, y];
                    expr.eval(&[args[i0], args[i1]], &check_lib).0 == Some(true)
                })
                .collect();
            let trues = tt.iter().filter(|&&v| v).count();
            assert!(
                (25..=231).contains(&trues),
                "distractor ({id}, {i0}, {i1}) near-constant: {trues}/256"
            );
            assert_ne!(
                tt, div_tt,
                "distractor ({id}, {i0}, {i1}) matched target divisibility"
            );
            assert!(
                !tables.contains(&tt),
                "duplicate distractor truth table on ({id}, {i0}, {i1})"
            );
            tables.push(tt);
        }
    }
    if let Some(u) = useful {
        let pos = (seed as usize * 7 + 5) % (ops.len() + 1);
        ops.insert(pos, u);
    }
    let mut lib = OpLibrary::new();
    for e in ops {
        lib.promote(2, e);
    }
    lib
}

/// S4a: P0 identity consistency & 24 non-constant distinct distractor stress test.
fn run_s4a_distinct_distractors(libs: &[(u64, OpLibrary)]) -> bool {
    println!("\n-- S4a: 24 Non-Constant Distinct Distractors (Transfer & Raw 3-Bit Parity) --");
    let (mut pass_a, mut pass_b, mut sum_a, mut sum_b) = (0usize, 0usize, 0.0f32, 0.0f32);
    for (seed, base_lib) in libs {
        let useful = base_lib.get(0).map(|x| x.1.clone());
        let pol_a = build_distinct_distractor_lib(useful, *seed);
        let mut rng = *seed ^ 0x4a00_0001;
        let mut ag = CausalAgent::with_concepts(2, 2, 2, 12, *seed);
        let (mut pa, mut rew) = (None, 0.0f32);
        for t in 0..1600usize {
            let want = (next_u32(&mut rng) & 1) == 0;
            let (a, b) = sample_pair(&mut rng, want, false);
            let s = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let exp = if t < 600 {
                40
            } else if t < 1100 {
                15
            } else {
                5
            };
            let act = ag.step_num(&s, &[a, b], &pol_a, pa, rew, exp, true);
            pa = Some(act);
            rew = f32::from((act == 1) == a.is_multiple_of(b));
        }
        let (acc_a, prop_a) = eval_pair_frozen_cov(&ag, &pol_a, &mut rng, None, false, false);
        sum_a += acc_a;
        let ok_a = acc_a >= 0.92;
        if ok_a {
            pass_a += 1;
        }

        let pol_b = build_distinct_distractor_lib(None, *seed);
        let ars: Vec<usize> = (0..pol_b.len())
            .filter_map(|i| pol_b.get(i).map(|x| x.0))
            .collect();
        let eval_op = |id: usize, xs: &[u32]| {
            pol_b
                .get(id)
                .is_some_and(|(_, e)| e.eval(xs, &pol_b).0 == Some(true))
        };
        let mut pool = FeaturePool::new(FeatureConfig {
            raw_dim: 7,
            num_actions: 0,
            lag_steps: 0,
            max_concepts: 12,
            seed: *seed ^ 0x4ab0,
        });
        let mut ml = MetacognitiveLearner::new(LearnerConfig::new(*seed ^ 0x4ab1));
        let (mut ok_tail, mut n_tail) = (0usize, 0usize);
        for t in 0..2400u64 {
            let x: Vec<u8> = (0..7).map(|_| (next_u32(&mut rng) & 1) as u8).collect();
            let want = (next_u32(&mut rng) & 1) == 0;
            let (a, b) = sample_pair(&mut rng, want, false);
            let y = f32::from(x[0] ^ x[1] ^ x[2]);
            let feats = pool.encode_ops(&x, &[a, b], &eval_op, None);
            let (mp, _) = ml.observe(&feats, y, true);
            if t >= 2100 {
                n_tail += 1;
                ok_tail += usize::from((mp.pred >= 0.5) == (y >= 0.5));
            }
            let used = ml.used_features();
            let rot = pool.has_empty_concept()
                || ml.needs_concept_rotation()
                || (ml.active_splits() == 0 && t.is_multiple_of(24));
            let inv = pool.sync_concepts_ops(t, &used, 2, &ars, rot);
            ml.invalidate_features(&inv);
        }
        let acc_b = ok_tail as f32 / n_tail as f32;
        sum_b += acc_b;
        let ok_b = acc_b >= 0.85;
        if ok_b {
            pass_b += 1;
        }
        println!(
            "  seed {seed}: transfer={acc_a:.3} prop={prop_a:.3} pinned={} | parity={acc_b:.3} => a={} b={}",
            ag.pinned_concepts(),
            pf(ok_a),
            pf(ok_b)
        );
    }
    let ok = pass_a >= 10 && pass_b >= 10;
    println!(
        "S4a RESULT: transfer={pass_a}/12 (mean={:.3}), parity={pass_b}/12 (mean={:.3}) => {}",
        sum_a / 12.0,
        sum_b / 12.0,
        pf(ok)
    );
    ok
}

struct TrajectoryStats {
    p1: f32,
    p2_c0: f32,
    p2_c1: f32,
    p3: f32,
    t20_acc: f32,
    t20_prop: f32,
    t40_acc: f32,
    t40_prop: f32,
    post_mean_acc: f32,
    post_min_acc: f32,
    post_min_prop: f32,
    c1_suspended: bool,
    first_susp_step: Option<usize>,
}

fn eval_c0_expected(ag: &CausalAgent, lib: &OpLibrary, mut rng: u64) -> (f32, f32) {
    let mut exp_ok = 0.0f32;
    let mut prop = 0usize;
    for t in 0..200usize {
        let (a, b) = sample_pair(&mut rng, t % 2 == 0, true);
        let s = [
            0u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        if let Some((act, _)) = ag.query_action_num(&s, &[a, b], lib) {
            prop += 1;
            if (act == 1) == a.is_multiple_of(b) {
                exp_ok += 1.0;
            }
        } else {
            exp_ok += 0.5;
        }
    }
    (exp_ok / 200.0, prop as f32 / 200.0)
}

fn check_c1_suspended(ag: &CausalAgent, lib: &OpLibrary, mut rng: u64) -> bool {
    for t in 0..40usize {
        let (a, b) = sample_pair(&mut rng, t % 2 == 0, true);
        let s = [
            1u8,
            (next_u32(&mut rng) & 1) as u8,
            (next_u32(&mut rng) & 1) as u8,
        ];
        if ag.predict_reward(&s, &[a, b], lib, 0).2 || ag.predict_reward(&s, &[a, b], lib, 1).2 {
            return true;
        }
    }
    false
}

fn run_trajectory_protocol(seed: u64, lib: &OpLibrary, noise_pct: u32) -> TrajectoryStats {
    let mut rng = seed ^ 0x7000_0001;
    let mut ag = CausalAgent::with_concepts(3, 2, 2, 12, seed);
    let (mut pa, mut rew) = (None, 0.0f32);
    let mut step_once = |ag: &mut CausalAgent, rng: &mut u64, t: usize, ticks: usize, rev: bool| {
        let want = (next_u32(rng) & 1) == 0;
        let (a, b) = sample_pair(rng, want, false);
        let ctx = (next_u32(rng) & 1) as u8;
        let s = [ctx, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8];
        let exp = if t < ticks / 3 {
            35
        } else if t < (2 * ticks) / 3 {
            15
        } else {
            5
        };
        let act = ag.step_num(&s, &[a, b], lib, pa, rew, exp, true);
        pa = Some(act);
        let mut tgt = a.is_multiple_of(b) ^ (rev && ctx == 1);
        if noise_pct > 0 && (next_u32(rng) % 100) < noise_pct {
            tgt = !tgt;
        }
        rew = f32::from((act == 1) == tgt);
    };
    for t in 0..900 {
        step_once(&mut ag, &mut rng, t, 900, false);
    }
    let p1 = eval_pair_frozen_cov(&ag, lib, &mut rng, Some(0), false, false).0;
    let (mut t20_acc, mut t20_prop, mut t40_acc, mut t40_prop) = (0.0, 0.0, 0.0, 0.0);
    let (mut post_sum, mut post_n) = (0.0f32, 0usize);
    let (mut post_min_acc, mut post_min_prop) = (1.0f32, 1.0f32);
    let mut first_susp_step = None;
    for t in 0..1400 {
        step_once(&mut ag, &mut rng, t, 1400, true);
        let step = t + 1;
        if step % 20 == 0 {
            let snap = save_bytes(&ag).unwrap();
            let (acc, prop) = eval_c0_expected(&ag, lib, seed ^ ((step as u64) << 16) ^ 0xc000);
            if first_susp_step.is_none()
                && check_c1_suspended(&ag, lib, seed ^ ((step as u64) << 20) ^ 0xc100)
            {
                first_susp_step = Some(step);
            }
            assert_eq!(
                snap,
                save_bytes(&ag).unwrap(),
                "trajectory probe mutated agent"
            );
            if step == 20 {
                (t20_acc, t20_prop) = (acc, prop);
            } else if step == 40 {
                (t40_acc, t40_prop) = (acc, prop);
            } else if step >= 60 {
                post_sum += acc;
                post_n += 1;
                post_min_acc = post_min_acc.min(acc);
                post_min_prop = post_min_prop.min(prop);
            }
        }
    }
    let p2_c0 = eval_pair_frozen_cov(&ag, lib, &mut rng, Some(0), false, false).0;
    let p2_c1 = eval_pair_frozen_cov(&ag, lib, &mut rng, Some(1), true, false).0;
    for t in 0..900 {
        step_once(&mut ag, &mut rng, t, 900, false);
    }
    let p3 = eval_pair_frozen_cov(&ag, lib, &mut rng, Some(1), false, false).0;
    TrajectoryStats {
        p1,
        p2_c0,
        p2_c1,
        p3,
        t20_acc,
        t20_prop,
        t40_acc,
        t40_prop,
        post_mean_acc: post_sum / post_n.max(1) as f32,
        post_min_acc,
        post_min_prop,
        c1_suspended: first_susp_step.is_some(),
        first_susp_step,
    }
}

/// S4b: P1 every-20-step mid-reversal preservation trajectory on T7 (unseen seeds 20900..=20911).
fn run_s4b_trajectory_preservation(libs: &[(u64, OpLibrary)]) -> bool {
    println!(
        "\n-- S4b: Mid-Reversal ctx==0 Preservation Trajectory (Every 20 Steps, 20900..=20911) --"
    );
    let (mut passed, mut susp_n) = (0usize, 0usize);
    let (mut s20, mut s40, mut smean, mut smin, mut sprop) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (seed, lib) in libs {
        let st = run_trajectory_protocol(*seed, lib, 0);
        s20 += st.t20_acc;
        s40 += st.t40_acc;
        smean += st.post_mean_acc;
        smin += st.post_min_acc;
        sprop += st.post_min_prop;
        susp_n += usize::from(st.c1_suspended);
        let ok = st.p1 >= 0.95
            && st.p2_c0 >= 0.90
            && st.p2_c1 >= 0.90
            && st.p3 >= 0.95
            && st.c1_suspended
            && st.post_mean_acc >= 0.95
            && st.post_min_acc >= 0.85
            && st.post_min_prop >= 0.85;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: t20={:.3}(p={:.2}) t40={:.3}(p={:.2}) | t60..1400(mean={:.3} min={:.3} min_p={:.2}) susp={:?} end=({:.2},{:.2},{:.2},{:.2}) => {}",
            st.t20_acc,
            st.t20_prop,
            st.t40_acc,
            st.t40_prop,
            st.post_mean_acc,
            st.post_min_acc,
            st.post_min_prop,
            st.first_susp_step,
            st.p1,
            st.p2_c0,
            st.p2_c1,
            st.p3,
            pf(ok)
        );
    }
    let ok = passed >= 10;
    println!(
        "S4b RESULT: {passed}/12 (need >=10), c1_susp={susp_n}/12, means=(t20={:.3}, t40={:.3}, post_mean={:.3}, post_min={:.3}, min_prop={:.3}) => {}",
        s20 / 12.0,
        s40 / 12.0,
        smean / 12.0,
        smin / 12.0,
        sprop / 12.0,
        pf(ok)
    );
    ok
}

fn eval_meta_bits(ml: &MetacognitiveLearner, flip_all: bool, rng: &mut u64) -> f32 {
    let mut ok = 0usize;
    for _ in 0..200 {
        let x = [
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
            (next_u32(rng) & 1) as u8,
        ];
        let tgt = if flip_all { x[0] == 0 } else { x[0] == 1 };
        let mp = ml.predict(&x);
        if !mp.suspended && (mp.pred >= 0.5) == tgt {
            ok += 1;
        }
    }
    ok as f32 / 200.0
}

/// S4c: Clean PriorSnapshot retirement on global flip and local reversal + Phase 3 recovery.
fn run_s4c_clean_retirement() -> bool {
    println!("\n-- S4c: Clean PriorSnapshot Retirement (Global Flip & Local Recovery Merge) --");
    let mut passed = 0usize;
    for seed in S4_SEEDS {
        let mut rng = seed ^ 0x4c00_0001;
        // 1. Global flip: y = x[0] -> y = 1 - x[0].
        let mut ml_g = MetacognitiveLearner::new(LearnerConfig::new(seed ^ 0x4c01));
        for _ in 0..300 {
            let x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = ml_g.observe(&x, f32::from(x[0]), true);
        }
        let mut g_saw = false;
        for _ in 0..400 {
            let x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = ml_g.observe(&x, f32::from(1 - x[0]), true);
            g_saw |= ml_g.has_prior();
        }
        let g_acc = eval_meta_bits(&ml_g, true, &mut rng);
        let g_ok = g_saw && !ml_g.has_prior() && g_acc >= 0.95;

        // 2. Local reversal + recovery merge: y = x[0] -> y = x[0] ^ x[1] -> y = x[0].
        let mut ml_l = MetacognitiveLearner::new(LearnerConfig::new(seed ^ 0x4c02));
        for _ in 0..300 {
            let x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = ml_l.observe(&x, f32::from(x[0]), true);
        }
        let mut l_saw = false;
        for _ in 0..600 {
            let x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = ml_l.observe(&x, f32::from(x[0] ^ x[1]), true);
            l_saw |= ml_l.has_prior();
        }
        for _ in 0..600 {
            let x = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let _ = ml_l.observe(&x, f32::from(x[0]), true);
        }
        let l_acc = eval_meta_bits(&ml_l, false, &mut rng);
        let l_sp = ml_l.active_splits();
        let l_ok = l_saw && !ml_l.has_prior() && l_acc >= 0.95 && l_sp <= 1;
        let ok = g_ok && l_ok;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: global(acc={g_acc:.3} saw={g_saw} active={}) | local_rec(acc={l_acc:.3} saw={l_saw} active={} sp={l_sp}) => {}",
            ml_g.has_prior(),
            ml_l.has_prior(),
            pf(ok)
        );
    }
    let ok = passed >= 10;
    println!("S4c RESULT: {passed}/12 (need >=10) => {}", pf(ok));
    ok
}

/// D6 (Non-Gating Boundary Probe): S4b every-20-step trajectory under 10% stochastic reward noise.
fn run_d6_noisy_trajectory_probe() {
    println!("\n-- D6 (Probe): Mid-Reversal Trajectory under 10% Reward Noise (21000..=21011) --");
    let (mut full_ok, mut end_ok, mut susp_n) = (0usize, 0usize, 0usize);
    let (mut s20, mut s40, mut smean, mut smin, mut sprop) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for seed in D6_SEEDS {
        let lib = invent_stage2_op(seed);
        let st = run_trajectory_protocol(seed, &lib, 10);
        s20 += st.t20_acc;
        s40 += st.t40_acc;
        smean += st.post_mean_acc;
        smin += st.post_min_acc;
        sprop += st.post_min_prop;
        susp_n += usize::from(st.c1_suspended);
        let eok = st.p1 >= 0.95 && st.p2_c0 >= 0.90 && st.p2_c1 >= 0.90 && st.p3 >= 0.95;
        let fok = eok
            && st.c1_suspended
            && st.post_mean_acc >= 0.95
            && st.post_min_acc >= 0.85
            && st.post_min_prop >= 0.85;
        end_ok += usize::from(eok);
        full_ok += usize::from(fok);
        println!(
            "  seed {seed}: t20={:.3}(p={:.2}) t40={:.3}(p={:.2}) | t60..1400(mean={:.3} min={:.3} min_p={:.2}) susp={:?} end=({:.2},{:.2},{:.2},{:.2}) ok={fok}",
            st.t20_acc,
            st.t20_prop,
            st.t40_acc,
            st.t40_prop,
            st.post_mean_acc,
            st.post_min_acc,
            st.post_min_prop,
            st.first_susp_step,
            st.p1,
            st.p2_c0,
            st.p2_c1,
            st.p3
        );
    }
    println!(
        "D6 SUMMARY: full_ok={full_ok}/12, end_ok={end_ok}/12, c1_susp={susp_n}/12, means=(t20={:.3}, t40={:.3}, post_mean={:.3}, post_min={:.3}, min_prop={:.3})",
        s20 / 12.0,
        s40 / 12.0,
        smean / 12.0,
        smin / 12.0,
        sprop / 12.0
    );
}
