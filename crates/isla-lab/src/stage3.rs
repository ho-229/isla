//! Stage 3 confirmatory suite (`T6`, `T7`, `T8`, `T9` on unseen seeds `20500..=20511`)
//! and noisy-reward local-reversal boundary probe (`D5` on unseen seeds `20600..=20611`).

use isla_core::expr::next_u32;
use isla_core::{
    Abstractor, BinOp, BoolExpr, CausalAgent, CmpOp, FeatureConfig, FeaturePool, LearnerConfig,
    MetacognitiveLearner, NumExpr, OpLibrary, save_bytes,
};

const S3_SEEDS: std::ops::RangeInclusive<u64> = 20500..=20511;
const D5_SEEDS: std::ops::RangeInclusive<u64> = 20600..=20611;

pub fn run_stage3() -> bool {
    println!("\n=== ISLA v2 Stage 3 Confirmatory Suite (12 unseen seeds 20500..=20511) ===");
    let libs: Vec<(u64, OpLibrary)> = S3_SEEDS.map(|s| (s, invent_stage2_op(s))).collect();
    let t6 = run_t6_concept_transfer(&libs);
    let t7 = run_t7_local_reversal(&libs);
    let t8 = run_t8_recursive_and_subgoal(&libs);
    let t9 = run_t9_negative_transfer(&libs);
    let all = t6 && t7 && t8 && t9;
    println!(
        "\nSTAGE 3 SUMMARY: T6={} T7={} T8={} T9={} => {}",
        pf(t6),
        pf(t7),
        pf(t8),
        pf(t9),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    run_d5_noisy_reversal_probe();
    all
}

fn pf(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub(crate) fn sample_pair(rng: &mut u64, want_true: bool, unseen_large: bool) -> (u32, u32) {
    let b = if unseen_large {
        13 + (next_u32(rng) % 23)
    } else {
        2 + (next_u32(rng) % 11)
    };
    let (min_q, max_a) = if unseen_large {
        (70u32.div_ceil(b), 500u32)
    } else {
        (1u32, 60u32)
    };
    let max_q = if want_true {
        max_a / b
    } else {
        (max_a - (b - 1)) / b
    }
    .max(min_q);
    let q = min_q + (next_u32(rng) % (max_q - min_q + 1));
    let a = if want_true {
        b * q
    } else {
        b * q + 1 + (next_u32(rng) % (b - 1))
    };
    (a, b)
}

fn sample_coprime_triple(rng: &mut u64, w1: bool, w2: bool, unseen_large: bool) -> (u32, u32, u32) {
    loop {
        let (n1, n2) = if unseen_large {
            (13 + (next_u32(rng) % 11), 24 + (next_u32(rng) % 14))
        } else {
            (2 + (next_u32(rng) % 6), 8 + (next_u32(rng) % 6))
        };
        if gcd(n1, n2) != 1 {
            continue;
        }
        let lo = if unseen_large { 100 } else { 2 };
        let span = n1 * n2;
        for _ in 0..80 {
            let n0 = lo + (next_u32(rng) % (span * 2).max(20));
            if n0.is_multiple_of(n1) == w1 && n0.is_multiple_of(n2) == w2 {
                return (n0, n1, n2);
            }
        }
    }
}

fn encode_pair_bits(a: u32, b: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    for i in 0..10 {
        out.push(((a >> i) & 1) as u8);
    }
    for i in 0..6 {
        out.push(((b >> i) & 1) as u8);
    }
    out
}

pub(crate) fn invent_stage2_op(seed: u64) -> OpLibrary {
    let mut rng = seed ^ 0x3000_0001;
    let mut lib = OpLibrary::new();
    let mut abs = Abstractor::new(2);
    for t in 0..100u32 {
        let (a, b) = sample_pair(&mut rng, t % 2 == 0, false);
        let _ = abs.observe(&[a, b], a.is_multiple_of(b), &mut lib, true);
    }
    assert_eq!(lib.len(), 1, "Stage 2 failed to invent Op 0 on seed {seed}");
    lib
}

fn build_polluted_lib(useful: Option<BoolExpr>, seed: u64) -> OpLibrary {
    let (a, b) = (NumExpr::Arg(0), NumExpr::Arg(1));
    let (z, o) = (NumExpr::Const(0), NumExpr::Const(1));
    let distractors = vec![
        BoolExpr::Cmp(CmpOp::Eq, a.clone(), b.clone()),
        BoolExpr::Cmp(CmpOp::Lt, a.clone(), b.clone()),
        BoolExpr::Cmp(CmpOp::Le, a.clone(), b.clone()),
        BoolExpr::Cmp(
            CmpOp::Eq,
            NumExpr::bin(BinOp::Add, a.clone(), b.clone()),
            z.clone(),
        ),
        BoolExpr::Cmp(
            CmpOp::Eq,
            NumExpr::bin(BinOp::Add, a.clone(), b.clone()),
            o.clone(),
        ),
        BoolExpr::Cmp(
            CmpOp::Eq,
            NumExpr::bin(BinOp::Sub, a.clone(), b.clone()),
            z.clone(),
        ),
        BoolExpr::Cmp(
            CmpOp::Eq,
            NumExpr::bin(BinOp::Sub, a.clone(), b.clone()),
            o.clone(),
        ),
        BoolExpr::Cmp(
            CmpOp::Lt,
            NumExpr::bin(BinOp::Sub, a.clone(), b.clone()),
            o.clone(),
        ),
        BoolExpr::Cmp(
            CmpOp::Eq,
            NumExpr::bin(BinOp::Mul, a.clone(), b.clone()),
            z.clone(),
        ),
        BoolExpr::Cmp(CmpOp::Eq, NumExpr::bin(BinOp::Mul, a.clone(), b.clone()), o),
        BoolExpr::Cmp(
            CmpOp::Lt,
            NumExpr::bin(BinOp::Add, a.clone(), b.clone()),
            a.clone(),
        ),
        BoolExpr::Cmp(CmpOp::Lt, NumExpr::bin(BinOp::Mul, a, b.clone()), b),
    ];
    let mut ops = distractors;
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

pub(crate) fn eval_pair_frozen_cov(
    ag: &CausalAgent,
    lib: &OpLibrary,
    rng: &mut u64,
    ctx_opt: Option<u8>,
    flip: bool,
    extra_num: bool,
) -> (f32, f32) {
    let snap = save_bytes(ag).unwrap();
    let (mut ok, mut prop) = (0usize, 0usize);
    for t in 0..200usize {
        let want = t % 2 == 0;
        let (a, b) = sample_pair(rng, want, true);
        let nums = if extra_num {
            vec![a, b, 13 + (next_u32(rng) % 40)]
        } else {
            vec![a, b]
        };
        let state = match ctx_opt {
            Some(c) => vec![c, (next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8],
            None => vec![(next_u32(rng) & 1) as u8, (next_u32(rng) & 1) as u8],
        };
        let q = ag.query_action_num(&state, &nums, lib);
        prop += usize::from(q.is_some());
        let act = q.map_or(0, |(a, _)| a);
        let tgt = a.is_multiple_of(b) ^ flip;
        if (act == 1) == tgt {
            ok += 1;
        }
    }
    assert_eq!(snap, save_bytes(ag).unwrap(), "frozen eval mutated agent!");
    (ok as f32 / 200.0, prop as f32 / 200.0)
}

fn eval_pair_frozen(
    ag: &CausalAgent,
    lib: &OpLibrary,
    rng: &mut u64,
    ctx_opt: Option<u8>,
    flip: bool,
    extra_num: bool,
) -> f32 {
    eval_pair_frozen_cov(ag, lib, rng, ctx_opt, flip, extra_num).0
}

/// T6: Concept transfer into closed-loop control vs raw binary-bit baseline.
fn run_t6_concept_transfer(libs: &[(u64, OpLibrary)]) -> bool {
    println!("\n-- T6: OpLibrary Concept Transfer into Closed-Loop Control (Unseen 70..=500) --");
    let (mut passed, mut sum_tr, mut sum_raw, mut sum_ptr, mut sum_praw) =
        (0usize, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (seed, lib) in libs {
        let mut rng = *seed ^ 0x6000_0001;
        let mut ag = CausalAgent::with_concepts(2, 3, 2, 10, *seed);
        let mut raw_ag = CausalAgent::with_concepts(16, 0, 2, 8, *seed);
        let empty = OpLibrary::new();
        let (mut pa, mut rew) = (None, 0.0f32);
        let (mut r_pa, mut r_rew) = (None, 0.0f32);
        for t in 0..800usize {
            let want = (next_u32(&mut rng) & 1) == 0;
            let (a, b) = sample_pair(&mut rng, want, false);
            let dist_n = 2 + (next_u32(&mut rng) % 40);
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
            let act = ag.step_num(&s, &[a, b, dist_n], lib, pa, rew, exp, true);
            pa = Some(act);
            rew = f32::from((act == 1) == a.is_multiple_of(b));

            let rbits = encode_pair_bits(a, b);
            let ract = raw_ag.step_num(&rbits, &[], &empty, r_pa, r_rew, exp, true);
            r_pa = Some(ract);
            r_rew = f32::from((ract == 1) == a.is_multiple_of(b));
        }
        let (acc_tr, prop_tr) = eval_pair_frozen_cov(&ag, lib, &mut rng, None, false, true);
        let (mut raw_ok, mut raw_prop) = (0usize, 0usize);
        for t in 0..200usize {
            let (a, b) = sample_pair(&mut rng, t % 2 == 0, true);
            let rbits = encode_pair_bits(a, b);
            let q = raw_ag.query_action_num(&rbits, &[], &empty);
            raw_prop += usize::from(q.is_some());
            let act = q.map_or(0, |(x, _)| x);
            if (act == 1) == a.is_multiple_of(b) {
                raw_ok += 1;
            }
        }
        let (acc_raw, prop_raw) = (raw_ok as f32 / 200.0, raw_prop as f32 / 200.0);
        sum_tr += acc_tr;
        sum_raw += acc_raw;
        sum_ptr += prop_tr;
        sum_praw += prop_raw;
        let ok = acc_tr >= 0.95 && ag.pinned_concepts() >= 1;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: transfer_unseen={acc_tr:.3} prop={prop_tr:.3} pinned={} | raw_bits_unseen={acc_raw:.3} prop={prop_raw:.3} => {}",
            ag.pinned_concepts(),
            pf(ok)
        );
    }
    let ok = passed >= 10 && (sum_raw / 12.0) <= 0.60;
    println!(
        "T6 RESULT: {passed}/12 (need >=10), mean_transfer={:.3} (prop={:.3}), mean_raw_bits={:.3} (prop={:.3}) => {}",
        sum_tr / 12.0,
        sum_ptr / 12.0,
        sum_raw / 12.0,
        sum_praw / 12.0,
        pf(ok)
    );
    ok
}

fn run_reversal_protocol(seed: u64, lib: &OpLibrary, noise_pct: u32) -> (f32, f32, f32, f32) {
    let mut rng = seed ^ 0x7000_0001;
    let mut ag = CausalAgent::with_concepts(3, 2, 2, 12, seed);
    let (mut pa, mut rew) = (None, 0.0f32);
    let mut run_phase = |ag: &mut CausalAgent, rng: &mut u64, ticks: usize, local_rev: bool| {
        for t in 0..ticks {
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
            let mut tgt = a.is_multiple_of(b) ^ (local_rev && ctx == 1);
            if noise_pct > 0 && (next_u32(rng) % 100) < noise_pct {
                tgt = !tgt;
            }
            rew = f32::from((act == 1) == tgt);
        }
    };
    run_phase(&mut ag, &mut rng, 900, false);
    let p1 = eval_pair_frozen(&ag, lib, &mut rng, Some(0), false, false);
    run_phase(&mut ag, &mut rng, 1400, true);
    let p2_c0 = eval_pair_frozen(&ag, lib, &mut rng, Some(0), false, false);
    let p2_c1 = eval_pair_frozen(&ag, lib, &mut rng, Some(1), true, false);
    run_phase(&mut ag, &mut rng, 900, false);
    let p3 = eval_pair_frozen(&ag, lib, &mut rng, Some(1), false, false);
    (p1, p2_c0, p2_c1, p3)
}

/// T7: Local reversal on ctx == 1 only, preserving ctx == 0, then recovering on unseen integers.
fn run_t7_local_reversal(libs: &[(u64, OpLibrary)]) -> bool {
    println!("\n-- T7: Local Context Reversal, Preservation & Recovery (Zero Manual XOR) --");
    let mut passed = 0usize;
    let (mut sp1, mut sc0, mut sc1, mut sp3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (seed, lib) in libs {
        let (p1, c0, c1, p3) = run_reversal_protocol(*seed, lib, 0);
        sp1 += p1;
        sc0 += c0;
        sc1 += c1;
        sp3 += p3;
        let ok = p1 >= 0.95 && c0 >= 0.90 && c1 >= 0.90 && p3 >= 0.95;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: p1={p1:.3} p2(ctx0={c0:.3}, ctx1_rev={c1:.3}) p3_rec={p3:.3} => {}",
            pf(ok)
        );
    }
    let ok = passed >= 10;
    println!(
        "T7 RESULT: {passed}/12 (need >=10), means=(p1={:.3}, c0={:.3}, c1={:.3}, p3={:.3}) => {}",
        sp1 / 12.0,
        sc0 / 12.0,
        sc1 / 12.0,
        sp3 / 12.0,
        pf(ok)
    );
    ok
}

/// T8: (T8a) Recursive Op0(n0,n1) XOR Op0(n0,n2) vs non-recursive control + (T8b) XOR-lock subgoal.
fn run_t8_recursive_and_subgoal(libs: &[(u64, OpLibrary)]) -> bool {
    println!("\n-- T8: Recursive Concept Composition (T8a) & Derived-Concept Subgoal (T8b) --");
    let (mut pass_a, mut pass_b, mut sum_rec, mut sum_norec, mut sum_pr, mut sum_pnr) =
        (0usize, 0usize, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (seed, lib) in libs {
        let mut rng = *seed ^ 0x8000_0001;
        let mut ag = CausalAgent::with_concepts(2, 3, 2, 12, *seed);
        let mut nr = CausalAgent::with_concepts(2, 3, 2, 12, *seed);
        nr.disable_recursion();
        let (mut pa, mut rew) = (None, 0.0f32);
        let (mut npa, mut nrew) = (None, 0.0f32);
        for t in 0..1800usize {
            let (w1, w2) = ((next_u32(&mut rng) & 1) == 0, (next_u32(&mut rng) & 1) == 0);
            let (n0, n1, n2) = sample_coprime_triple(&mut rng, w1, w2, false);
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
            let act = ag.step_num(&s, &[n0, n1, n2], lib, pa, rew, exp, true);
            pa = Some(act);
            rew = f32::from((act == 1) == (w1 ^ w2));

            let nact = nr.step_num(&s, &[n0, n1, n2], lib, npa, nrew, exp, true);
            npa = Some(nact);
            nrew = f32::from((nact == 1) == (w1 ^ w2));
        }
        let (mut ok_r, mut ok_nr, mut pr_r, mut pr_nr) = (0usize, 0usize, 0usize, 0usize);
        for t in 0..200usize {
            let (w1, w2) = ((t & 1) == 0, ((t >> 1) & 1) == 0);
            let (n0, n1, n2) = sample_coprime_triple(&mut rng, w1, w2, true);
            let s = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let qr = ag.query_action_num(&s, &[n0, n1, n2], lib);
            let qn = nr.query_action_num(&s, &[n0, n1, n2], lib);
            pr_r += usize::from(qr.is_some());
            pr_nr += usize::from(qn.is_some());
            let (ar, an) = (qr.map_or(0, |(a, _)| a), qn.map_or(0, |(a, _)| a));
            ok_r += usize::from((ar == 1) == (w1 ^ w2));
            ok_nr += usize::from((an == 1) == (w1 ^ w2));
        }
        let (acc_r, acc_nr) = (ok_r as f32 / 200.0, ok_nr as f32 / 200.0);
        let (cov_r, cov_nr) = (pr_r as f32 / 200.0, pr_nr as f32 / 200.0);
        sum_rec += acc_r;
        sum_norec += acc_nr;
        sum_pr += cov_r;
        sum_pnr += cov_nr;
        let ok_a = acc_r >= 0.92 && ag.pinned_concepts() >= 3;
        if ok_a {
            pass_a += 1;
        }

        // T8b: 2-step derived-concept subgoal on XOR-lock (s0 XOR s1 == 1) + fake switch.
        let mut lock = CausalAgent::with_concepts(3, 0, 4, 6, *seed ^ 0x8b00);
        let empty = OpLibrary::new();
        let (mut clears, mut fake_steps, mut total_steps) = (0usize, 0usize, 0usize);
        for ep in 0..260usize {
            lock.reset_episode();
            let init = (ep % 2) as u8;
            let (mut s0, mut s1, mut fk) = (init, init, 0u8);
            let (mut lpa, mut lrew) = (None, 0.0f32);
            let frozen = ep >= 200;
            for _ in 0..8usize {
                let exp = if ep < 140 {
                    45
                } else if ep < 200 {
                    12
                } else {
                    0
                };
                let act = lock.step_num(&[s0, s1, fk], &[], &empty, lpa, lrew, exp, !frozen);
                lpa = Some(act);
                lrew = 0.0;
                if frozen {
                    total_steps += 1;
                }
                match act {
                    0 => s0 ^= 1,
                    1 => s1 ^= 1,
                    2 => {
                        fk ^= 1;
                        if frozen {
                            fake_steps += 1;
                        }
                    }
                    _ => {
                        if (s0 ^ s1) == 1 {
                            lrew = 1.0;
                            let _ =
                                lock.step_num(&[s0, s1, fk], &[], &empty, lpa, lrew, 0, !frozen);
                            if frozen {
                                clears += 1;
                            }
                            break;
                        }
                    }
                }
            }
        }
        let clr_rate = clears as f32 / 60.0;
        let fake_rate = fake_steps as f32 / total_steps.max(1) as f32;
        let ok_b = clr_rate >= 0.85 && fake_rate <= 0.10;
        if ok_b {
            pass_b += 1;
        }
        println!(
            "  seed {seed}: T8a(rec={acc_r:.3} prop={cov_r:.3} pinned={}, norec={acc_nr:.3} prop={cov_nr:.3}) | T8b(clear={clr_rate:.3}, fake={fake_rate:.3}) => a={} b={}",
            ag.pinned_concepts(),
            pf(ok_a),
            pf(ok_b)
        );
    }
    let ok = pass_a >= 10 && (sum_norec / 12.0) <= 0.60 && pass_b >= 10;
    println!(
        "T8 RESULT: T8a={pass_a}/12 (mean_rec={:.3} prop={:.3} vs norec={:.3} prop={:.3}), T8b={pass_b}/12 => {}",
        sum_rec / 12.0,
        sum_pr / 12.0,
        sum_norec / 12.0,
        sum_pnr / 12.0,
        pf(ok)
    );
    ok
}

/// T9: Multi-Op negative-transfer immunity (12 irrelevant ops > max_concepts).
fn run_t9_negative_transfer(libs: &[(u64, OpLibrary)]) -> bool {
    println!("\n-- T9: Multi-Op Negative-Transfer Immunity (12 Irrelevant Ops > Concept Slots) --");
    let (mut pass_a, mut pass_b, mut sum_a, mut sum_b) = (0usize, 0usize, 0.0f32, 0.0f32);
    for (seed, base_lib) in libs {
        // T9a: 1 useful op hidden at shuffled index among 12 irrelevant ops (26 bindings > 12 slots!).
        let useful = base_lib.get(0).map(|x| x.1.clone());
        let pol_a = build_polluted_lib(useful, *seed);
        let mut rng = *seed ^ 0x9000_0001;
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
        let acc_a = eval_pair_frozen(&ag, &pol_a, &mut rng, None, false, false);
        sum_a += acc_a;
        let ok_a = acc_a >= 0.92;
        if ok_a {
            pass_a += 1;
        }

        // T9b: 12 irrelevant ops ONLY while learning 3-bit raw parity (b0^b1^b2 + 4 distractors).
        let pol_b = build_polluted_lib(None, *seed);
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
            seed: *seed ^ 0x9b00,
        });
        let mut ml = MetacognitiveLearner::new(LearnerConfig::new(*seed ^ 0x9b01));
        let (mut ok_tail, mut n_tail) = (0usize, 0usize);
        for t in 0..2400u64 {
            let x: Vec<u8> = (0..7).map(|_| (next_u32(&mut rng) & 1) as u8).collect();
            let ns = [2 + (next_u32(&mut rng) % 40), 2 + (next_u32(&mut rng) % 12)];
            let y = f32::from(x[0] ^ x[1] ^ x[2]);
            let feats = pool.encode_ops(&x, &ns, &eval_op, None);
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
            "  seed {seed}: T9a(13_ops_unseen={acc_a:.3} pinned={}) | T9b(12_irr_parity={acc_b:.3}) => a={} b={}",
            ag.pinned_concepts(),
            pf(ok_a),
            pf(ok_b)
        );
    }
    let ok = pass_a >= 10 && pass_b >= 10;
    println!(
        "T9 RESULT: T9a={pass_a}/12 (mean={:.3}), T9b={pass_b}/12 (mean={:.3}) => {}",
        sum_a / 12.0,
        sum_b / 12.0,
        pf(ok)
    );
    ok
}

/// D5 (Non-Gating Boundary Probe): Local reversal under 10% i.i.d. training reward flip noise.
fn run_d5_noisy_reversal_probe() {
    println!("\n-- D5 (Probe): Local Reversal under 10% Reward Noise (20600..=20611) --");
    let (mut full_ok, mut sp1, mut sc0, mut sc1, mut sp3) =
        (0usize, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for seed in D5_SEEDS {
        let lib = invent_stage2_op(seed);
        let (p1, c0, c1, p3) = run_reversal_protocol(seed, &lib, 10);
        sp1 += p1;
        sc0 += c0;
        sc1 += c1;
        sp3 += p3;
        let ok = p1 >= 0.90 && c0 >= 0.85 && c1 >= 0.85 && p3 >= 0.90;
        if ok {
            full_ok += 1;
        }
        println!(
            "  seed {seed}: p1={p1:.3} p2(ctx0={c0:.3}, ctx1_rev={c1:.3}) p3_rec={p3:.3} ok={ok}"
        );
    }
    println!(
        "D5 SUMMARY: full_noisy_ok={full_ok}/12, means=(p1={:.3}, c0={:.3}, c1={:.3}, p3={:.3})",
        sp1 / 12.0,
        sc0 / 12.0,
        sc1 / 12.0,
        sp3 / 12.0
    );
}
