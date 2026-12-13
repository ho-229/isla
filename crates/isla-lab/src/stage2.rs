//! Stage 2 confirmatory suite (`T5a`, `T4b`, `T5b`, `T5c` on unseen seeds `20300..=20311`)
//! and cold-start boundary probe (`D4` on unseen seeds `20400..=20411`).

use isla_core::expr::next_u32;
use isla_core::{Abstractor, BinOp, BoolExpr, CmpOp, NumExpr, OpLibrary, save_bytes};

const S2_SEEDS: std::ops::RangeInclusive<u64> = 20300..=20311;
const D4_SEEDS: std::ops::RangeInclusive<u64> = 20400..=20411;

pub fn run_stage2() -> bool {
    println!("\n=== ISLA v2 Stage 2 Confirmatory Suite (12 unseen seeds 20300..=20311) ===");
    let (t5a, libs, _) = run_t5a_and_collect_libs();
    let (t4b, t5b, t4b_mean_evals) = run_t4b_and_t5b(&libs);
    let t5c = run_t5c_noise_control(&libs);
    let t5d = run_t5d_polluted_library_control();
    let all = t5a && t4b && t5b && t5c && t5d;
    println!(
        "\nSTAGE 2 SUMMARY: T5a={} T4b={} T5b={} T5c={} T5d={} => {}",
        pf(t5a),
        pf(t4b),
        pf(t5b),
        pf(t5c),
        pf(t5d),
        if all { "ALL PASS" } else { "PARTIAL / FAIL" }
    );
    run_d4_cold_start_probe(t4b_mean_evals);
    all
}

fn pf(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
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

fn is_nonsquare_semiprime(n: u32) -> bool {
    let mut d = 2;
    while d * d < n {
        if n.is_multiple_of(d) {
            let q = n / d;
            return is_prime(d) && is_prime(q) && d != q;
        }
        d += 1;
    }
    false
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn shuffle<T>(rng: &mut u64, xs: &mut [T]) {
    for i in (1..xs.len()).rev() {
        let j = next_u32(rng) as usize % (i + 1);
        xs.swap(i, j);
    }
}

fn sample_pair_multiple(rng: &mut u64, want_true: bool, max_b: u32, max_q: u32) -> (u32, u32) {
    let b = 2 + (next_u32(rng) % max_b);
    let q = 1 + (next_u32(rng) % max_q);
    let a = if want_true {
        b * q
    } else {
        b * q + 1 + (next_u32(rng) % (b - 1))
    };
    (a, b)
}

fn sample_pair_common_factor(rng: &mut u64, want_true: bool, lo: u32, span: u32) -> (u32, u32) {
    loop {
        let x = lo + (next_u32(rng) % span);
        let y = lo + (next_u32(rng) % span);
        if (gcd(x, y) > 1) == want_true {
            return (x, y);
        }
    }
}

/// T5a: Invent `RepeatSub(a, b) == 0` on Task 0 -> promote to OpLibrary -> measure search speedup
/// on unseen Task 1 (common factor) WITH library vs cold-start WITHOUT library.
fn run_t5a_and_collect_libs() -> (bool, Vec<(u64, OpLibrary)>, f64) {
    println!(
        "\n-- T5a: Primitive Invention (Task 0) & Cross-Task Transfer (Task 1 Common Factor) --"
    );
    let mut passed = 0usize;
    let mut libs = Vec::new();
    let mut sum_speedup = 0.0f64;
    for seed in S2_SEEDS {
        let mut rng = seed ^ 0x5a00_0001;
        let mut lib = OpLibrary::new();
        let mut abs0 = Abstractor::new(2);
        for t in 0..100u32 {
            let (a, b) = sample_pair_multiple(&mut rng, t % 2 == 0, 11, 10);
            let _ = abs0.observe(&[a, b], a.is_multiple_of(b), &mut lib, true);
        }
        // Task 0 frozen extrapolation on 200 unseen larger pairs
        let mut t0_ok = 0usize;
        for t in 0..200u32 {
            let (a, b) = sample_pair_multiple(&mut rng, t % 2 == 0, 24, 16);
            let (p, _) = abs0.predict(&[a, b], &lib);
            if (p >= 0.5) == a.is_multiple_of(b) {
                t0_ok += 1;
            }
        }
        let t0_acc = t0_ok as f32 / 200.0;

        // Task 1: Common factor (x, y) -> gcd(x, y) > 1. Identical stream for transfer vs cold start.
        let train_t1: Vec<(u32, u32)> = (0..100u32)
            .map(|t| sample_pair_common_factor(&mut rng, t % 2 == 0, 2, 58))
            .collect();
        let eval_t1: Vec<(u32, u32)> = (0..200u32)
            .map(|t| sample_pair_common_factor(&mut rng, t % 2 == 0, 20, 130))
            .collect();
        let mut lib_tr = lib.clone();
        let mut abs_tr = Abstractor::new(2);
        let mut lib_cold = OpLibrary::new();
        let mut abs_cold = Abstractor::new(2);
        for &(x, y) in &train_t1 {
            let tgt = gcd(x, y) > 1;
            let _ = abs_tr.observe(&[x, y], tgt, &mut lib_tr, true);
            let _ = abs_cold.observe(&[x, y], tgt, &mut lib_cold, true);
        }
        let tr_acc = eval_t1
            .iter()
            .filter(|&&(x, y)| (abs_tr.predict(&[x, y], &lib_tr).0 >= 0.5) == (gcd(x, y) > 1))
            .count() as f32
            / eval_t1.len() as f32;
        let cold_acc = eval_t1
            .iter()
            .filter(|&&(x, y)| (abs_cold.predict(&[x, y], &lib_cold).0 >= 0.5) == (gcd(x, y) > 1))
            .count() as f32
            / eval_t1.len() as f32;
        let speedup = abs_cold.search_evals as f64 / abs_tr.search_evals.max(1) as f64;
        sum_speedup += speedup;
        let ok = lib.len() >= 1 && t0_acc >= 0.99 && tr_acc >= 0.98 && speedup >= 2.0;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: lib_ops={} t0_extrap={t0_acc:.3} t1(tr={tr_acc:.3}, cold={cold_acc:.3}) \
             search_evals(tr={}, cold={}, speedup={speedup:.2}x) => {}",
            lib.len(),
            abs_tr.search_evals,
            abs_cold.search_evals,
            pf(ok)
        );
        libs.push((seed, lib));
    }
    let ok = passed == 12;
    println!(
        "T5a RESULT: {passed}/12 (need 12/12), mean_transfer_speedup={:.2}x => {}",
        sum_speedup / 12.0,
        pf(ok)
    );
    (ok, libs, sum_speedup / 12.0)
}

/// T4b (autonomous zero-error compression + active falsification of 49, 121, and square decoy)
/// and T5b (wide extrapolation 50..=500 + runtime VM compute selection).
fn run_t4b_and_t5b(libs: &[(u64, OpLibrary)]) -> (bool, bool, f64) {
    println!(
        "\n-- T4b & T5b: Idle Compression, Active Falsification (49/121/Decoy) & 50..=500 Extrapolation --"
    );
    let (mut pass_t4b, mut pass_t5b, mut ntv_wasted) = (0usize, 0usize, 0usize);
    let (mut sum_evals, mut sum_vm_speedup) = (0.0f64, 0.0f64);
    for (seed, base_lib) in libs {
        let mut lib = base_lib.clone();
        let mut rng = *seed ^ 0x4b5b_0001;
        let mut abs = Abstractor::new(1);
        // Online stream strictly within 2..=48 (never observes any integer >= 49!)
        for _ in 0..260 {
            let n = 2 + (next_u32(&mut rng) % 47);
            let _ = abs.observe(&[n], is_prime(n), &mut lib, true);
        }
        sum_evals += abs.search_evals as f64;
        let concrete_errs_48 = (2..=48u32)
            .filter(|&n| (abs.predict(&[n], &lib).0 >= 0.5) != is_prime(n))
            .count();
        let h_a_expr = abs.active_clone();
        let added = abs.compress_idle(&lib);
        let no_bypass = abs
            .best_hypothesis()
            .is_none_or(|h| !h.is_compressed && h.prosp_obs >= 12);

        // Query 1: {Noisy-TV, 47, 49, 53, 55, 59, 61}
        let mut pool1: Vec<(u32, Option<Vec<u32>>)> = vec![
            (0, None),
            (47, Some(vec![47])),
            (49, Some(vec![49])),
            (53, Some(vec![53])),
            (55, Some(vec![55])),
            (59, Some(vec![59])),
            (61, Some(vec![61])),
        ];
        shuffle(&mut rng, &mut pool1);
        let c1: Vec<Option<Vec<u32>>> = pool1.iter().map(|(_, c)| c.clone()).collect();
        let (q1_i, q1_var) = abs.select_query(&c1, &lib).unwrap();
        let q1_n = pool1[q1_i].0;
        if q1_n == 0 {
            ntv_wasted += 1;
        }
        abs.observe_query(&[q1_n], is_prime(q1_n), &lib);
        let ha_falsified = h_a_expr.as_ref().is_some_and(|e| abs.is_falsified(e));

        // Adversarial square-exclusion decoy test (clone after Query 1!)
        let mut abs_decoy = abs.clone();
        if let Some(ha) = h_a_expr.clone() {
            let (x, v) = (NumExpr::Arg(0), NumExpr::Arg(1));
            let vv = NumExpr::bin(BinOp::Mul, v.clone(), v);
            let is_sq = BoolExpr::quant(
                false,
                2,
                BoolExpr::Cmp(CmpOp::Le, vv.clone(), x.clone()),
                BoolExpr::Cmp(CmpOp::Eq, vv, x),
            );
            let h_sq = BoolExpr::And(vec![ha, BoolExpr::not(is_sq)]);
            abs_decoy.inject_competitor(h_sq.clone());
            // Query 2 on decoy branch: {Noisy-TV, 67, 77, 121, 143, 169}
            // Note: H_sq passes 121 and 169; ONLY 77 or 143 distinguishes H_sq!
            let mut p_dec: Vec<(u32, Option<Vec<u32>>)> = vec![
                (0, None),
                (67, Some(vec![67])),
                (77, Some(vec![77])),
                (121, Some(vec![121])),
                (143, Some(vec![143])),
                (169, Some(vec![169])),
            ];
            shuffle(&mut rng, &mut p_dec);
            let cd: Vec<Option<Vec<u32>>> = p_dec.iter().map(|(_, c)| c.clone()).collect();
            // First falsify <= 7 with 121 so ONLY {H_lin, H_quad, H_sq} compete!
            abs_decoy.observe_query(&[121], false, &lib);
            let (qd_i, _) = abs_decoy.select_query(&cd, &lib).unwrap();
            let qd_n = p_dec[qd_i].0;
            abs_decoy.observe_query(&[qd_n], is_prime(qd_n), &lib);
            let decoy_ok = (qd_n == 77 || qd_n == 143) && abs_decoy.is_falsified(&h_sq);
            // Query 2 on main branch: {Noisy-TV, 67, 71, 77, 121, 143} -> falsifies fixed <= 7
            let mut pool2: Vec<(u32, Option<Vec<u32>>)> = vec![
                (0, None),
                (67, Some(vec![67])),
                (71, Some(vec![71])),
                (77, Some(vec![77])),
                (121, Some(vec![121])),
                (143, Some(vec![143])),
            ];
            shuffle(&mut rng, &mut pool2);
            let c2: Vec<Option<Vec<u32>>> = pool2.iter().map(|(_, c)| c.clone()).collect();
            let (q2_i, _) = abs.select_query(&c2, &lib).unwrap();
            let q2_n = pool2[q2_i].0;
            if q2_n == 0 {
                ntv_wasted += 1;
            }
            abs.observe_query(&[q2_n], is_prime(q2_n), &lib);

            let ok_4b = concrete_errs_48 == 0
                && added >= 2
                && no_bypass
                && q1_n == 49
                && q1_var > 0.10
                && ha_falsified
                && (q2_n == 121 || q2_n == 143)
                && decoy_ok;
            if ok_4b {
                pass_t4b += 1;
            }

            // Prospective validation & unlabeled compute profiling STRICTLY on training domain 2..=48
            // (zero test inputs or labels from 50..=500 ever touch the learner!).
            for _ in 0..60 {
                let n = 2 + (next_u32(&mut rng) % 47);
                abs.observe_query(&[n], is_prime(n), &lib);
            }
            let unlabeled_48: Vec<Vec<u32>> = (2..=48u32).map(|n| vec![n]).collect();
            abs.profile_compute(&unlabeled_48, &lib);

            // T5b: Strictly frozen read-only evaluation on 50..=500 (excluding queried q2_n!).
            let frozen_bytes = save_bytes(&abs).unwrap();
            let (Some(best), Some(lin_hyp)) = (abs.best_hypothesis(), abs.slowest_survivor())
            else {
                println!(
                    "  seed {seed}: missing surviving best/lin hypothesis => T4b={} T5b=FAIL",
                    pf(ok_4b)
                );
                continue;
            };
            let key_ok = [121u32, 143, 169, 221, 247]
                .iter()
                .filter(|&&n| n != q2_n)
                .all(|&n| best.expr.eval(&[n], &lib).0 == Some(is_prime(n)));
            let (mut all_ok, mut all_n, mut pr_ok, mut pr_n, mut sp_ok, mut sp_n) =
                (0, 0, 0, 0, 0, 0);
            let (mut best_steps_sum, mut lin_steps_sum) = (0u64, 0u64);
            for n in 50..=500u32 {
                if n == q2_n {
                    continue;
                }
                let (b, bs) = best.expr.eval(&[n], &lib);
                let (_, ls) = lin_hyp.expr.eval(&[n], &lib);
                best_steps_sum += bs;
                lin_steps_sum += ls;
                let y = is_prime(n);
                all_n += 1;
                if b == Some(y) {
                    all_ok += 1;
                }
                if y {
                    pr_n += 1;
                    pr_ok += usize::from(b == Some(true));
                } else if is_nonsquare_semiprime(n) {
                    sp_n += 1;
                    sp_ok += usize::from(b == Some(false));
                }
            }
            assert_eq!(
                frozen_bytes,
                save_bytes(&abs).unwrap(),
                "T5b evaluation mutated frozen Abstractor!"
            );
            let acc_all = all_ok as f32 / all_n as f32;
            let acc_pr = pr_ok as f32 / pr_n as f32;
            let acc_sp = sp_ok as f32 / sp_n as f32;
            let vm_speedup = lin_steps_sum as f64 / best_steps_sum.max(1) as f64;
            sum_vm_speedup += vm_speedup;
            let ok_5b =
                key_ok && acc_all >= 0.99 && acc_pr >= 0.99 && acc_sp >= 0.99 && vm_speedup >= 5.0;
            if ok_5b {
                pass_t5b += 1;
            }
            println!(
                "  seed {seed}: errs48={concrete_errs_48} comp=+{added} q1={q1_n} q2={q2_n} decoy={qd_n}({}) \
                 | unseen50..500(all={acc_all:.3}, pr={acc_pr:.3}, semi={acc_sp:.3}) vm_steps(best={}, lin={}, {vm_speedup:.2}x) => T4b={} T5b={}",
                pf(decoy_ok),
                best_steps_sum / all_n as u64,
                lin_steps_sum / all_n as u64,
                pf(ok_4b),
                pf(ok_5b)
            );
        }
    }
    let ok_4b = pass_t4b == 12 && ntv_wasted == 0;
    let ok_5b = pass_t5b == 12;
    println!(
        "T4b RESULT: {pass_t4b}/12 (need 12/12), noisy_tv_wasted={ntv_wasted} => {}",
        pf(ok_4b)
    );
    println!(
        "T5b RESULT: {pass_t5b}/12 (need 12/12), mean_vm_speedup={:.2}x => {}",
        sum_vm_speedup / 12.0,
        pf(ok_5b)
    );
    (ok_4b, ok_5b, sum_evals / 12.0)
}

/// T5c: Incompressible random sequence negative control (0 promoted ops, 0 validated rules).
fn run_t5c_noise_control(libs: &[(u64, OpLibrary)]) -> bool {
    println!("\n-- T5c: Incompressible Random Sequence Negative Control (2..=140) --");
    let mut passed = 0usize;
    for (seed, base_lib) in libs {
        let mut lib = base_lib.clone();
        let mut rng = *seed ^ 0x5c5c_0001;
        let mut abs = Abstractor::new(1);
        for n in 2..=140u32 {
            let y = (next_u32(&mut rng) & 1) == 0;
            let _ = abs.observe(&[n], y, &mut lib, true);
        }
        let added = abs.compress_idle(&lib);
        let (pc, has_act, has_best) = (
            abs.promoted_count(),
            abs.active_clone().is_some(),
            abs.best_hypothesis().is_some(),
        );
        let ok = pc == 0 && !has_act && !has_best && added == 0;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: promoted={pc} active={has_act} best={has_best} comp_added={added} => {}",
            pf(ok)
        );
    }
    let ok = passed == 12;
    println!("T5c RESULT: {passed}/12 (need 12/12) => {}", pf(ok));
    ok
}

/// T5d: Polluted-library negative-transfer control (3 irrelevant binary ops in OpLibrary must NOT
/// blind elementary arithmetic fallback, idle compression, or strictly frozen 50..=500 transfer).
fn run_t5d_polluted_library_control() -> bool {
    println!("\n-- T5d: Polluted-Library Negative-Transfer Control (3 Irrelevant Ops) --");
    let mut passed = 0usize;
    let mut sum_evals = 0.0f64;
    let unlabeled_48: Vec<Vec<u32>> = (2..=48u32).map(|n| vec![n]).collect();
    for seed in S2_SEEDS {
        let mut lib = OpLibrary::new();
        let (a, b) = (NumExpr::Arg(0), NumExpr::Arg(1));
        lib.promote(2, BoolExpr::Cmp(CmpOp::Eq, a.clone(), b.clone()));
        lib.promote(2, BoolExpr::Cmp(CmpOp::Lt, a.clone(), b.clone()));
        lib.promote(
            2,
            BoolExpr::Cmp(CmpOp::Eq, NumExpr::bin(BinOp::Add, a, b), NumExpr::Const(0)),
        );
        let mut rng = seed ^ 0x5d5d_0001;
        let mut abs = Abstractor::new(1);
        for _ in 0..260 {
            let n = 2 + (next_u32(&mut rng) % 47);
            let _ = abs.observe(&[n], is_prime(n), &mut lib, true);
        }
        sum_evals += abs.search_evals as f64;
        let added = abs.compress_idle(&lib);
        abs.observe_query(&[49], false, &lib);
        abs.observe_query(&[121], false, &lib);
        for _ in 0..60 {
            let n = 2 + (next_u32(&mut rng) % 47);
            abs.observe_query(&[n], is_prime(n), &lib);
        }
        abs.profile_compute(&unlabeled_48, &lib);
        let (acc, vm_sp) = match (abs.best_hypothesis(), abs.slowest_survivor()) {
            (Some(best), Some(lin)) => {
                let (mut ok_n, mut bs_sum, mut ls_sum) = (0usize, 0u64, 0u64);
                for n in 50..=500u32 {
                    if n == 121 {
                        continue;
                    }
                    let (p, bs) = best.expr.eval(&[n], &lib);
                    let (_, ls) = lin.expr.eval(&[n], &lib);
                    bs_sum += bs;
                    ls_sum += ls;
                    ok_n += usize::from(p == Some(is_prime(n)));
                }
                (ok_n as f32 / 450.0, ls_sum as f64 / bs_sum.max(1) as f64)
            }
            _ => (0.0, 0.0),
        };
        let ok = added >= 2 && acc >= 0.99 && vm_sp >= 5.0;
        if ok {
            passed += 1;
        }
        println!(
            "  seed {seed}: comp=+{added} extrap_50_500={acc:.3} vm_speedup={vm_sp:.2}x search_evals={} => {}",
            abs.search_evals,
            pf(ok)
        );
    }
    let ok = passed == 12;
    println!(
        "T5d RESULT: {passed}/12 (need 12/12), mean_search_evals={:.0} => {}",
        sum_evals / 12.0,
        pf(ok)
    );
    ok
}

/// D4 (Non-Gating Boundary Probe): Strict cold-start primality WITHOUT prior OpLibrary transfer.
fn run_d4_cold_start_probe(t4b_mean_evals: f64) {
    println!(
        "\n-- D4 (Probe): Strict Cold-Start Primality WITHOUT OpLibrary Transfer (20400..=20411) --"
    );
    let (mut solved, mut sum_acc, mut sum_evals) = (0usize, 0.0f32, 0.0f64);
    let unlabeled_48: Vec<Vec<u32>> = (2..=48u32).map(|n| vec![n]).collect();
    for seed in D4_SEEDS {
        let mut lib = OpLibrary::new(); // EMPTY library!
        let mut rng = seed ^ 0xd400_0001;
        let mut abs = Abstractor::new(1);
        for _ in 0..260 {
            let n = 2 + (next_u32(&mut rng) % 47);
            let _ = abs.observe(&[n], is_prime(n), &mut lib, true);
        }
        let added = abs.compress_idle(&lib);
        abs.observe_query(&[49], false, &lib);
        abs.observe_query(&[121], false, &lib);
        for _ in 0..60 {
            let n = 2 + (next_u32(&mut rng) % 47);
            abs.observe_query(&[n], is_prime(n), &lib);
        }
        abs.profile_compute(&unlabeled_48, &lib);
        let acc = (50..=200u32)
            .filter(|&n| n != 121)
            .filter(|&n| (abs.predict(&[n], &lib).0 >= 0.5) == is_prime(n))
            .count() as f32
            / 150.0;
        if acc >= 0.99 {
            solved += 1;
        }
        sum_acc += acc;
        sum_evals += abs.search_evals as f64;
        println!(
            "  seed {seed}: comp=+{added} extrap_50_200={acc:.3} search_evals={}",
            abs.search_evals
        );
    }
    let mean_cold = sum_evals / 12.0;
    println!(
        "D4 SUMMARY: cold_solved(>=0.99)={solved}/12, mean_extrap={:.3}, \
         mean_search_evals(cold={mean_cold:.0} vs T4b_with_library={t4b_mean_evals:.0}, ratio={:.2}x)",
        sum_acc / 12.0,
        mean_cold / t4b_mean_evals.max(1.0)
    );
}
