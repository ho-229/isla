//! Stage 9.1 confirmatory benchmark suite on 24 strictly unseen seeds (`29600..=29623`).
//!
//! Pre-registered in `docs/SPEC-STAGE9.1.md` and frozen before execution in Commit 1 (`b58619e`).
//! Reports raw pass/fail counts verbatim with zero edits to `crates/isla-core/`.

use isla_core::expr::next_u32;
use isla_core::{HypId, RelationAgent, RelationConfig, StateInput, StateMode};

const S91_SEEDS: std::ops::RangeInclusive<u64> = 29600..=29623;
const N_SEEDS: usize = 24;

fn pf(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

fn run_seq_ep(
    ag: &mut RelationAgent,
    cont_dim: usize,
    sig_dim: usize,
    n_trigs: usize,
    rng: &mut u64,
    train: bool,
    target_fn: impl Fn(&[f64]) -> f64,
) -> f64 {
    if train {
        ag.reset_episode();
    } else {
        ag.reset_runtime();
    }
    let mut vals = Vec::with_capacity(n_trigs);
    let disc_dim = if cont_dim == 5 { 1 } else { 2 };
    for _ in 0..n_trigs {
        let mut obs = vec![0.0; cont_dim];
        for v in &mut obs {
            *v = unif_f64(rng, -4.0, 4.0);
        }
        vals.push(obs[sig_dim]);
        let mut d = vec![0u8; disc_dim];
        d[0] = 1;
        if disc_dim > 1 {
            d[1] = (next_u32(rng) & 1) as u8;
        }
        if train {
            let _ = ag.observe(&obs, &d, None, None, None, true);
        } else {
            let _ = ag.step_frozen(&obs, &d, None, None);
        }
        let gap = 1 + (next_u32(rng) as usize % 2);
        for _ in 0..gap {
            let mut no = vec![0.0; cont_dim];
            for v in &mut no {
                *v = unif_f64(rng, -4.0, 4.0);
            }
            let mut nd = vec![0u8; disc_dim];
            if disc_dim > 1 {
                nd[1] = (next_u32(rng) & 1) as u8;
            }
            if train {
                let _ = ag.observe(&no, &nd, None, None, None, true);
            } else {
                let _ = ag.step_frozen(&no, &nd, None, None);
            }
        }
    }
    let y = target_fn(&vals);
    let mut qx = vec![0.0; cont_dim];
    for v in &mut qx {
        *v = unif_f64(rng, -4.0, 4.0);
    }
    let mut qd = vec![0u8; disc_dim];
    if disc_dim > 1 {
        qd[1] = (next_u32(rng) & 1) as u8;
    }
    if train {
        let _ = ag.observe(&qx, &qd, None, None, Some(&[y]), true);
        0.0
    } else {
        let pred = ag.step_frozen(&qx, &qd, None, None).values[0];
        (pred - y).powi(2)
    }
}

fn eval_seq(
    ag: &RelationAgent,
    cont_dim: usize,
    sig_dim: usize,
    lo: usize,
    hi: usize,
    n_eval: usize,
    rng: &mut u64,
    target_fn: impl Fn(&[f64]) -> f64,
) -> f64 {
    let mut sq = 0.0;
    for _ in 0..n_eval {
        let mut p = ag.clone();
        let n = lo + (next_u32(rng) as usize % (hi - lo + 1));
        sq += run_seq_ep(&mut p, cont_dim, sig_dim, n, rng, false, &target_fn);
    }
    sq / (n_eval as f64)
}

fn train_four_slots_5d(seed: u64, rng: &mut u64) -> RelationAgent {
    let mut ag = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(5, 1, 0, 1, seed)
    });
    for _ in 0..1000 {
        ag.reset_episode();
        let c: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let _ = ag.observe(&c, &[1], None, None, None, true);
        let n1: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let _ = ag.observe(&n1, &[0], None, None, None, true);
        let qx: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let y = c[0] + c[1] + c[2] + c[3];
        let _ = ag.observe(&qx, &[0], None, None, Some(&[y]), true);
    }
    ag
}

pub fn run_stage9_1() -> bool {
    println!(
        "\n=== ISLA v2 Stage 9.1 Confirmatory Suite (24 strictly unseen seeds 29600..=29623) ==="
    );
    let s1 = run_s911_dep_protection_and_exact_swap();
    let s2 = run_s912_varlen_diff_and_binary_order();
    let s3 = run_s913_compound_think_and_dormant_constructive();
    let s4 = run_s914_fair_budget_curve();
    let all = s1 && s2 && s3 && s4;
    println!(
        "\nSTAGE 9.1 SUMMARY: S91-1={} S91-2={} S91-3={} S91-4={} => {}",
        pf(s1),
        pf(s2),
        pf(s3),
        pf(s4),
        if all { "ALL PASS" } else { "FAIL" }
    );
    all
}

fn run_s911_dep_protection_and_exact_swap() -> bool {
    println!("\n-- S91-1: 96-Branch Hard Dependency Closure & 1000-Ep Exact Swap Monotonicity --");
    let diff = |v: &[f64]| v[v.len() - 2] - v[v.len() - 1];
    let (mut dep_valid, mut first_prev_ok, mut total_branches) = (0usize, 0usize, 0usize);
    let (mut p_075, mut p_100, mut p_125, mut p_200) = (0usize, 0, 0, 0);
    let (mut sw_075, mut sw_100, mut sw_125, mut sw_200) = (0usize, 0, 0, 0);
    let (mut m_075, mut m_100, mut m_125, mut m_200) = (0.0, 0.0, 0.0, 0.0);
    let var_c = 1.0 / 3.0;

    for seed in S91_SEEDS {
        let mut rng = seed ^ 0x9110;
        let base = train_four_slots_5d(seed, &mut rng);
        let full_base = base.latched_slots() == 4;

        // S91-1a: 4 channels x 24 seeds = 96 branches at full 4-slot capacity.
        for ch in 0..4usize {
            total_branches += 1;
            let mut ag = base.clone();
            let mut br_rng = seed ^ ((ch as u64 + 1) * 0x1357);
            let mut broken = !ag.active_state_deps_valid();
            let mut checked_first = false;
            let mut first_mse = f64::INFINITY;
            for _ in 0..500 {
                let n = 2 + (next_u32(&mut br_rng) as usize % 4);
                let had_prev = ag
                    .active_state_specs()
                    .iter()
                    .any(|(_, s)| matches!(s.input, StateInput::PrevState(_)));
                run_seq_ep(&mut ag, 5, ch, n, &mut br_rng, true, diff);
                if !ag.active_state_deps_valid() {
                    broken = true;
                }
                let has_prev = ag
                    .active_state_specs()
                    .iter()
                    .any(|(_, s)| matches!(s.input, StateInput::PrevState(_)));
                if !checked_first && !had_prev && has_prev {
                    checked_first = true;
                    first_mse = eval_seq(&ag, 5, ch, 6, 9, 80, &mut br_rng, diff);
                }
            }
            let end_mse = eval_seq(&ag, 5, ch, 6, 9, 80, &mut br_rng, diff);
            if !broken {
                dep_valid += 1;
            }
            let br_ok = full_base && !broken && checked_first && first_mse < 0.01 && end_mse < 0.01;
            if br_ok {
                first_prev_ok += 1;
            } else {
                println!(
                    "  MISS S91-1a seed {seed} ch={ch}: base={} broken={broken} first_prev={checked_first} first_mse={first_mse:.3e} end_mse={end_mse:.3e}",
                    base.latched_slots()
                );
            }
        }

        // S91-1b: 5-signal exact swap monotonicity with 1000-episode frozen evaluation.
        let run_k = |k: f64| -> (f64, bool) {
            let mut ag = base.clone();
            let pre_ids = ag.active_latch_ids();
            let mut r = seed ^ k.to_bits();
            for _ in 0..900 {
                ag.reset_episode();
                let c: Vec<f64> = (0..5).map(|_| unif_f64(&mut r, -1.0, 1.0)).collect();
                let _ = ag.observe(&c, &[1], None, None, None, true);
                let n1: Vec<f64> = (0..5).map(|_| unif_f64(&mut r, -1.0, 1.0)).collect();
                let _ = ag.observe(&n1, &[0], None, None, None, true);
                let qx: Vec<f64> = (0..5).map(|_| unif_f64(&mut r, -1.0, 1.0)).collect();
                let y = c[0] + c[1] + c[2] + c[3] + k * c[4];
                let _ = ag.observe(&qx, &[0], None, None, Some(&[y]), true);
            }
            let mut sq = 0.0;
            for _ in 0..1000 {
                let mut p = ag.clone();
                p.reset_runtime();
                let c: Vec<f64> = (0..5).map(|_| unif_f64(&mut r, -1.0, 1.0)).collect();
                let _ = p.step_frozen(&c, &[1], None, None);
                let n1: Vec<f64> = (0..5).map(|_| unif_f64(&mut r, -1.0, 1.0)).collect();
                let _ = p.step_frozen(&n1, &[0], None, None);
                let qx: Vec<f64> = (0..5).map(|_| unif_f64(&mut r, -1.0, 1.0)).collect();
                let pred = p.step_frozen(&qx, &[0], None, None).values[0];
                let y = c[0] + c[1] + c[2] + c[3] + k * c[4];
                sq += (pred - y).powi(2);
            }
            (sq / 1000.0, ag.active_latch_ids() != pre_ids)
        };
        let (mse075, s075) = run_k(0.75);
        let (mse100, s100) = run_k(1.00);
        let (mse125, s125) = run_k(1.25);
        let (mse200, s200) = run_k(2.00);
        m_075 += mse075;
        m_100 += mse100;
        m_125 += mse125;
        m_200 += mse200;
        sw_075 += usize::from(s075);
        sw_100 += usize::from(s100);
        sw_125 += usize::from(s125);
        sw_200 += usize::from(s200);
        let ok075 = full_base && !s075 && mse075 < 0.75 * var_c;
        let ok100 = full_base && !s100;
        let ok125 = full_base && s125 && mse125 < 1.15 * var_c;
        let ok200 = full_base && s200 && mse200 < 1.15 * var_c;
        p_075 += usize::from(ok075);
        p_100 += usize::from(ok100);
        p_125 += usize::from(ok125);
        p_200 += usize::from(ok200);
        if !(ok075 && ok100 && ok125 && ok200) {
            println!(
                "  MISS S91-1b seed {seed}: k075={ok075}({mse075:.3},sw={s075}) k100={ok100}({mse100:.3},sw={s100}) k125={ok125}({mse125:.3},sw={s125}) k200={ok200}({mse200:.3},sw={s200})"
            );
        }
    }

    let nf = N_SEEDS as f64;
    let ok = dep_valid == total_branches
        && first_prev_ok >= 92
        && p_075 >= 23
        && p_100 >= 22
        && p_125 >= 21
        && p_200 >= 23;
    println!(
        "S91-1 RESULT: S91-1a(dep_valid={dep_valid}/{total_branches}, first_prev+end={first_prev_ok}/{total_branches} [>=92]) | S91-1b(1000-ep: k075={p_075}/24[sw={sw_075},mse={:.3}] k100={p_100}/24[sw={sw_100},mse={:.3}] k125={p_125}/24[sw={sw_125},mse={:.3}] k200={p_200}/24[sw={sw_200},mse={:.3}]) => {}",
        m_075 / nf,
        m_100 / nf,
        m_125 / nf,
        m_200 / nf,
        pf(ok)
    );
    ok
}

fn run_s912_varlen_diff_and_binary_order() -> bool {
    println!(
        "\n-- S91-2: True PrevState Necessity (Var-Len Continuation & Strict Binary Order) --"
    );
    let diff = |v: &[f64]| v[v.len() - 2] - v[v.len() - 1];
    let (mut p_cont, mut p_cont_noprev) = (0usize, 0usize);
    let (mut p_bin, mut p_bin_noprev) = (0usize, 0usize);
    let (mut acc_sum, mut flip_sum, mut prev_cnt) = (0.0, 0.0, 0usize);

    for seed in S91_SEEDS {
        // S91-2a: Phase 1 N=2 ([Asg, Acc]) -> Phase 2 N=2..5 unlocking PrevState vs keeping disabled.
        let mut rng = seed ^ 0x9120;
        let mut ag = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_prev_state: false,
            ..RelationConfig::continuous(2, 2, 0, 1, seed)
        });
        for _ in 0..700 {
            run_seq_ep(&mut ag, 2, 0, 2, &mut rng, true, diff);
        }
        let m0_n2 = eval_seq(&ag, 2, 0, 2, 2, 80, &mut rng, diff);
        let m0_ex = eval_seq(&ag, 2, 0, 6, 9, 80, &mut rng, diff);
        let mut ag_noprev = ag.clone();
        ag.set_state_features(true, true, true);
        let mut rng_np = rng;
        for _ in 0..400 {
            let n = 2 + (next_u32(&mut rng) as usize % 4);
            run_seq_ep(&mut ag, 2, 0, n, &mut rng, true, diff);
        }
        for _ in 0..400 {
            let n = 2 + (next_u32(&mut rng_np) as usize % 4);
            run_seq_ep(&mut ag_noprev, 2, 0, n, &mut rng_np, true, diff);
        }
        let m_full = eval_seq(&ag, 2, 0, 6, 9, 80, &mut rng, diff);
        let m_np = eval_seq(&ag_noprev, 2, 0, 6, 9, 80, &mut rng_np, diff);
        let cont_ok = m0_n2 < 0.01 && m0_ex > 1.0 && m_full < 0.01 && ag.active_state_deps_valid();
        p_cont += usize::from(cont_ok);
        p_cont_noprev += usize::from(m_np < 0.01);

        // S91-2b: Strict variable-length binary order control a* = 1[x_{N-1} > x_N].
        let mut bin_ok_seed = false;
        let mut bin_acc_seed = 0.0;
        let mut bin_flip_seed = 0.0;
        for allow_prev in [true, false] {
            let mut r = seed ^ 0x912b;
            let mut bag = RelationAgent::new(RelationConfig {
                enable_modes: false,
                enable_prev_state: allow_prev,
                ..RelationConfig::binary(2, 2, 2, seed ^ 0x2b)
            });
            for _ in 0..2200 {
                bag.reset_episode();
                let n = 2 + (next_u32(&mut r) as usize % 4);
                let mut vals = Vec::with_capacity(n);
                for _ in 0..n {
                    let x = unif_f64(&mut r, -5.0, 5.0);
                    vals.push(x);
                    let _ = bag.observe(
                        &[x, unif_f64(&mut r, -5.0, 5.0)],
                        &[1, (next_u32(&mut r) & 1) as u8],
                        None,
                        None,
                        None,
                        true,
                    );
                    let _ = bag.observe(
                        &[unif_f64(&mut r, -5.0, 5.0), unif_f64(&mut r, -5.0, 5.0)],
                        &[0, (next_u32(&mut r) & 1) as u8],
                        None,
                        None,
                        None,
                        true,
                    );
                }
                let qx = [unif_f64(&mut r, -5.0, 5.0), unif_f64(&mut r, -5.0, 5.0)];
                let qd = [0u8, (next_u32(&mut r) & 1) as u8];
                let act = if (next_u32(&mut r) % 100) < 20 {
                    (next_u32(&mut r) & 1) as u16
                } else {
                    bag.query_action(&qx, &qd, None)
                        .unwrap_or((next_u32(&mut r) & 1) as u16)
                };
                let rew = f64::from(act == u16::from(vals[n - 2] > vals[n - 1]));
                let _ = bag.observe(&qx, &qd, None, Some(act), Some(&[rew]), true);
            }
            let (mut ok_n, mut flip_n) = (0usize, 0usize);
            for _ in 0..160 {
                let n = 6 + (next_u32(&mut r) as usize % 4);
                let prefix: Vec<(f64, f64, u8, f64, f64, u8)> = (0..(n - 2))
                    .map(|_| {
                        (
                            unif_f64(&mut r, -5.0, 5.0),
                            unif_f64(&mut r, -5.0, 5.0),
                            (next_u32(&mut r) & 1) as u8,
                            unif_f64(&mut r, -5.0, 5.0),
                            unif_f64(&mut r, -5.0, 5.0),
                            (next_u32(&mut r) & 1) as u8,
                        )
                    })
                    .collect();
                let a_v = unif_f64(&mut r, -5.0, 5.0);
                let b_v = unif_f64(&mut r, -5.0, 5.0);
                let d_a = (unif_f64(&mut r, -5.0, 5.0), (next_u32(&mut r) & 1) as u8);
                let gap = (
                    unif_f64(&mut r, -5.0, 5.0),
                    unif_f64(&mut r, -5.0, 5.0),
                    (next_u32(&mut r) & 1) as u8,
                );
                let d_b = (unif_f64(&mut r, -5.0, 5.0), (next_u32(&mut r) & 1) as u8);
                let q = (
                    unif_f64(&mut r, -5.0, 5.0),
                    unif_f64(&mut r, -5.0, 5.0),
                    (next_u32(&mut r) & 1) as u8,
                );
                let run_cf = |x_prev: f64, x_last: f64| {
                    let mut p = bag.clone();
                    p.reset_runtime();
                    for &(px, pn, pd, gx, gn, gd) in &prefix {
                        let _ = p.step_frozen(&[px, pn], &[1, pd], None, None);
                        let _ = p.step_frozen(&[gx, gn], &[0, gd], None, None);
                    }
                    let _ = p.step_frozen(&[x_prev, d_a.0], &[1, d_a.1], None, None);
                    let _ = p.step_frozen(&[gap.0, gap.1], &[0, gap.2], None, None);
                    let _ = p.step_frozen(&[x_last, d_b.0], &[1, d_b.1], None, None);
                    p.select_action_frozen(&[q.0, q.1], &[0, q.2], None)
                };
                let fa = run_cf(a_v, b_v);
                let fb = run_cf(b_v, a_v);
                ok_n += usize::from(fa == Some(u16::from(a_v > b_v)));
                flip_n += usize::from(fa.is_some() && fb.is_some() && fa != fb);
            }
            let acc = ok_n as f64 / 160.0;
            let flip = flip_n as f64 / 160.0;
            let uses_prev = bag
                .active_state_specs()
                .iter()
                .any(|(_, s)| matches!(s.input, StateInput::PrevState(_)));
            let ok = acc >= 0.92 && flip >= 0.88 && (!allow_prev || uses_prev);
            if allow_prev {
                bin_ok_seed = ok;
                bin_acc_seed = acc;
                bin_flip_seed = flip;
                acc_sum += acc;
                flip_sum += flip;
                prev_cnt += usize::from(uses_prev);
                p_bin += usize::from(ok);
            } else {
                p_bin_noprev += usize::from(ok);
            }
        }
        if !cont_ok || !bin_ok_seed {
            println!(
                "  MISS S91-2 seed {seed}: cont={cont_ok}(m0={m0_n2:.2e}/{m0_ex:.2},m={m_full:.2e}) bin={bin_ok_seed}(acc={bin_acc_seed:.3},flip={bin_flip_seed:.3})"
            );
        }
    }

    let nf = N_SEEDS as f64;
    let ok = p_cont >= 22 && p_cont_noprev <= 1 && p_bin >= 21 && p_bin_noprev <= 1;
    println!(
        "S91-2 RESULT: S91-2a(cont={p_cont}/24 [>=22], no_prev={p_cont_noprev}/24 [<=1]) | S91-2b(bin_order={p_bin}/24 [>=21, acc={:.3}, flip={:.3}, prev={prev_cnt}/24], no_prev={p_bin_noprev}/24 [<=1]) => {}",
        acc_sum / nf,
        flip_sum / nf,
        pf(ok)
    );
    ok
}

fn run_s913_compound_think_and_dormant_constructive() -> bool {
    println!(
        "\n-- S91-3: Cooperative Compound Think, Constructive Dormant Reachability & Boundaries --"
    );
    let ddiff1 = |v: &[f64]| v[v.len() - 2] - v[v.len() - 3];
    let ddiff2 = |v: &[f64]| v[v.len() - 3] - v[v.len() - 4];
    let last = |v: &[f64]| v[v.len() - 1];

    let (mut p3a_full, mut p3a_nocomp) = (0usize, 0usize);
    let (mut p4b_full, mut p4b_nocomp, mut p4b_cold_wall) = (0usize, 0usize, 0usize);
    let (mut p3c_full, mut p3c_nodorm, mut p3c_exec) = (0usize, 0usize, 0usize);
    let (mut wn_ep_ok, mut wn_st_ok) = (0usize, 0usize);

    for seed in S91_SEEDS {
        // S91-3a: Cold strict zero-marginal P3a (y = x_{N-1} - x_{N-2})
        for (comp, cnt) in [(true, &mut p3a_full), (false, &mut p3a_nocomp)] {
            let mut rng = seed ^ 0x9130;
            let mut ag = RelationAgent::new(RelationConfig {
                enable_modes: false,
                enable_compound_think: comp,
                ..RelationConfig::continuous(2, 2, 0, 1, seed)
            });
            for _ in 0..1600 {
                let n = 3 + (next_u32(&mut rng) as usize % 4);
                run_seq_ep(&mut ag, 2, 0, n, &mut rng, true, ddiff1);
            }
            let mse = eval_seq(&ag, 2, 0, 7, 10, 80, &mut rng, ddiff1);
            let ok = mse < 0.01 && ag.active_state_deps_valid();
            if comp && !ok {
                println!(
                    "  MISS S91-3a seed {seed}: mse={mse:.3e} slots={} comp_promos={}",
                    ag.latched_slots(),
                    ag.stats().compound_promotions
                );
            }
            *cnt += usize::from(ok);
        }

        // S91-3b: Active Assign(x) + depth-2 gap P4b (y = x_{N-2} - x_{N-3}) + cold depth-3 wall
        for (comp, cnt) in [(true, &mut p4b_full), (false, &mut p4b_nocomp)] {
            let mut rng = seed ^ 0x9131;
            let mut ag = RelationAgent::new(RelationConfig {
                enable_modes: false,
                enable_compound_think: comp,
                ..RelationConfig::continuous(2, 2, 0, 1, seed ^ 1)
            });
            for _ in 0..400 {
                let n = 4 + (next_u32(&mut rng) as usize % 4);
                run_seq_ep(&mut ag, 2, 0, n, &mut rng, true, last);
            }
            for _ in 0..1600 {
                let n = 4 + (next_u32(&mut rng) as usize % 4);
                run_seq_ep(&mut ag, 2, 0, n, &mut rng, true, ddiff2);
            }
            let mse = eval_seq(&ag, 2, 0, 8, 11, 80, &mut rng, ddiff2);
            let ok = mse < 0.01 && ag.active_state_deps_valid();
            if comp && !ok {
                println!(
                    "  MISS S91-3b seed {seed}: mse={mse:.3e} slots={}",
                    ag.latched_slots()
                );
            }
            *cnt += usize::from(ok);
        }
        {
            let mut rng = seed ^ 0x9132;
            let mut ag = RelationAgent::new(RelationConfig {
                enable_modes: false,
                ..RelationConfig::continuous(2, 2, 0, 1, seed ^ 2)
            });
            for _ in 0..1600 {
                let n = 4 + (next_u32(&mut rng) as usize % 4);
                run_seq_ep(&mut ag, 2, 0, n, &mut rng, true, ddiff2);
            }
            if eval_seq(&ag, 2, 0, 8, 11, 80, &mut rng, ddiff2) < 0.01 {
                p4b_cold_wall += 1;
            }
        }

        // S91-3c: Constructive dormant reachability P3c
        {
            let mut rng = seed ^ 0x9133;
            let mut ag = RelationAgent::new(RelationConfig {
                enable_modes: false,
                ..RelationConfig::continuous(5, 1, 0, 1, seed ^ 3)
            });
            for _ in 0..400 {
                ag.reset_episode();
                let c: Vec<f64> = (0..5).map(|_| unif_f64(&mut rng, -4.0, 4.0)).collect();
                let _ = ag.observe(&c, &[1], None, None, None, true);
                let n1: Vec<f64> = (0..5).map(|_| unif_f64(&mut rng, -4.0, 4.0)).collect();
                let _ = ag.observe(&n1, &[0], None, None, None, true);
                let qx: Vec<f64> = (0..5).map(|_| unif_f64(&mut rng, -4.0, 4.0)).collect();
                let _ = ag.observe(&qx, &[0], None, None, Some(&[c[0]]), true);
            }
            let orig_c0_id: Option<HypId> = ag
                .active_state_specs()
                .into_iter()
                .find(|(_, s)| s.mode == StateMode::Assign && s.input == StateInput::Raw(0))
                .map(|(id, _)| id);
            for _ in 0..1000 {
                ag.reset_episode();
                let c: Vec<f64> = (0..5).map(|_| unif_f64(&mut rng, -4.0, 4.0)).collect();
                let _ = ag.observe(&c, &[1], None, None, None, true);
                let n1: Vec<f64> = (0..5).map(|_| unif_f64(&mut rng, -4.0, 4.0)).collect();
                let _ = ag.observe(&n1, &[0], None, None, None, true);
                let qx: Vec<f64> = (0..5).map(|_| unif_f64(&mut rng, -4.0, 4.0)).collect();
                let y = c[1] + c[2] + c[3] + c[4];
                let _ = ag.observe(&qx, &[0], None, None, Some(&[y]), true);
            }
            let is_dormant = orig_c0_id.is_some()
                && ag.dormant_latches() >= 1
                && !ag
                    .active_state_specs()
                    .iter()
                    .any(|(_, s)| s.input == StateInput::Raw(0));

            let mut ag_on = ag.clone();
            let mut r_on = rng;
            for _ in 0..1600 {
                let n = 3 + (next_u32(&mut r_on) as usize % 4);
                run_seq_ep(&mut ag_on, 5, 0, n, &mut r_on, true, ddiff1);
            }
            let m_on = eval_seq(&ag_on, 5, 0, 7, 10, 80, &mut r_on, ddiff1);
            let kept_id = orig_c0_id.is_some_and(|oid| ag_on.active_latch_ids().contains(&oid));
            let on_ok = is_dormant
                && m_on < 0.01
                && kept_id
                && ag_on.stats().dormant_constructive_reactivations >= 1
                && ag_on.active_state_deps_valid();
            if !on_ok {
                println!(
                    "  MISS S91-3c seed {seed}: dorm={is_dormant} mse={m_on:.3e} kept_id={kept_id} react={}",
                    ag_on.stats().dormant_constructive_reactivations
                );
            }
            p3c_full += usize::from(on_ok);

            let mut ag_off = ag.clone();
            ag_off.set_state_features(true, true, false);
            let mut r_off = rng;
            for _ in 0..1600 {
                let n = 3 + (next_u32(&mut r_off) as usize % 4);
                run_seq_ep(&mut ag_off, 5, 0, n, &mut r_off, true, ddiff1);
            }
            let m_off = eval_seq(&ag_off, 5, 0, 7, 10, 80, &mut r_off, ddiff1);
            p3c_nodorm += usize::from(is_dormant && m_off < 0.01);

            let mut ag_exec = ag.clone();
            ag_exec.set_state_features(true, true, false);
            let mut r_ex = rng;
            for _ in 0..600 {
                let n = 3 + (next_u32(&mut r_ex) as usize % 4);
                run_seq_ep(&mut ag_exec, 5, 0, n, &mut r_ex, true, last);
            }
            let m_ex = eval_seq(&ag_exec, 5, 0, 7, 10, 80, &mut r_ex, last);
            let exec_id = orig_c0_id.is_some_and(|oid| ag_exec.active_latch_ids().contains(&oid));
            p3c_exec += usize::from(is_dormant && m_ex < 0.01 && exec_id);
        }

        // S91-3d: White-noise immunity under compound Think
        {
            let mut rng = seed ^ 0x9139;
            let mut wn_ep = RelationAgent::new(RelationConfig::continuous(2, 2, 0, 1, seed ^ 9));
            for _ in 0..600 {
                wn_ep.reset_episode();
                for _ in 0..3 {
                    let x = [unif_f64(&mut rng, -4.0, 4.0), unif_f64(&mut rng, -4.0, 4.0)];
                    let d = [
                        (next_u32(&mut rng) & 1) as u8,
                        (next_u32(&mut rng) & 1) as u8,
                    ];
                    let _ = wn_ep.observe(&x, &d, None, None, None, true);
                }
                let x = [unif_f64(&mut rng, -4.0, 4.0), unif_f64(&mut rng, -4.0, 4.0)];
                let d = [
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                ];
                let y = unif_f64(&mut rng, -4.0, 4.0);
                let _ = wn_ep.observe(&x, &d, None, None, Some(&[y]), true);
            }
            wn_ep_ok += usize::from(wn_ep.latched_slots() == 0 && wn_ep.n_modes() == 1);

            let mut wn_st = RelationAgent::new(RelationConfig::binary(2, 2, 2, seed ^ 10));
            let (mut pa, mut pr) = (None, 0.0);
            for _ in 0..1000 {
                let x = [unif_f64(&mut rng, -4.0, 4.0), unif_f64(&mut rng, -4.0, 4.0)];
                let d = [
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                ];
                let a = wn_st.step_control(&x, &d, pa, pr, 25, true);
                pr = f64::from(next_u32(&mut rng) & 1);
                pa = Some(a);
            }
            wn_st_ok += usize::from(wn_st.latched_slots() == 0 && wn_st.n_modes() == 1);
        }
    }

    let ok = p3a_full >= 21
        && p3a_nocomp <= 1
        && p4b_full >= 21
        && p4b_nocomp <= 1
        && p4b_cold_wall <= 1
        && p3c_full >= 20
        && p3c_nodorm <= 1
        && p3c_exec >= 21
        && wn_ep_ok >= 23
        && wn_st_ok >= 23;
    println!(
        "S91-3 RESULT: P3a={p3a_full}/24(>=21, nocomp={p3a_nocomp}/24<=1) | P4b={p4b_full}/24(>=21, nocomp={p4b_nocomp}/24<=1, cold_wall={p4b_cold_wall}/24<=1) | P3c={p3c_full}/24(>=20, nodorm={p3c_nodorm}/24<=1, exec={p3c_exec}/24>=21) | WN=(ep={wn_ep_ok}/24, st={wn_st_ok}/24) => {}",
        pf(ok)
    );
    ok
}

fn run_s914_fair_budget_curve() -> bool {
    println!("\n-- S91-4: Fair Equal-Horizon Compute Efficiency Curve (UCB+SE vs RR at H=768) --");
    let checkpoints = [220usize, 260, 320, 600];
    let mut ad_hits = [0usize; 4];
    let mut rr_hits = [0usize; 4];
    let (mut ad_evals_solve, mut rr_evals_solve) = (0u64, 0u64);

    for seed in S91_SEEDS {
        let target_dim = (seed as usize) % 6;
        let cue_bit = ((seed / 6) as usize) % 2;
        for (adaptive, hits, ev_acc) in [
            (true, &mut ad_hits, &mut ad_evals_solve),
            (false, &mut rr_hits, &mut rr_evals_solve),
        ] {
            let mut r = seed ^ 0x9140;
            let mut ag = RelationAgent::new(RelationConfig {
                enable_modes: false,
                enable_recurrent_states: false,
                adaptive_verification_budget: adaptive,
                state_eval_budget: 4,
                fixed_verification_horizon: 768,
                ..RelationConfig::continuous(6, 2, 0, 1, seed ^ 0x40)
            });
            let mut solve_evals: Option<u64> = None;
            for ep in 1..=600 {
                ag.reset_episode();
                let cue: Vec<f64> = (0..6).map(|_| unif_f64(&mut r, -4.0, 4.0)).collect();
                let mut dc = [(next_u32(&mut r) & 1) as u8; 2];
                dc[cue_bit] = 1;
                let _ = ag.observe(&cue, &dc, None, None, None, true);
                let n1: Vec<f64> = (0..6).map(|_| unif_f64(&mut r, -4.0, 4.0)).collect();
                let mut dn = [(next_u32(&mut r) & 1) as u8; 2];
                dn[cue_bit] = 0;
                let _ = ag.observe(&n1, &dn, None, None, None, true);
                let qx: Vec<f64> = (0..6).map(|_| unif_f64(&mut r, -4.0, 4.0)).collect();
                let mut dq = [(next_u32(&mut r) & 1) as u8; 2];
                dq[cue_bit] = 0;
                let _ = ag.observe(&qx, &dq, None, None, Some(&[cue[target_dim]]), true);
                if solve_evals.is_none() && ag.latched_slots() >= 1 {
                    solve_evals = Some(ag.telemetry().shadow_evals_latch);
                }
                if let Some(ci) = checkpoints.iter().position(|&c| c == ep) {
                    let mut er = seed ^ 0x914f ^ (ep as u64);
                    let mut sq = 0.0;
                    for _ in 0..80 {
                        let mut p = ag.clone();
                        p.reset_runtime();
                        let c: Vec<f64> = (0..6).map(|_| unif_f64(&mut er, -4.0, 4.0)).collect();
                        let mut d = [(next_u32(&mut er) & 1) as u8; 2];
                        d[cue_bit] = 1;
                        let _ = p.step_frozen(&c, &d, None, None);
                        let q: Vec<f64> = (0..6).map(|_| unif_f64(&mut er, -4.0, 4.0)).collect();
                        let mut dq2 = [(next_u32(&mut er) & 1) as u8; 2];
                        dq2[cue_bit] = 0;
                        let pred = p.step_frozen(&q, &dq2, None, None).values[0];
                        sq += (pred - c[target_dim]).powi(2);
                    }
                    if sq / 80.0 < 0.01 {
                        hits[ci] += 1;
                    }
                }
            }
            *ev_acc += solve_evals.unwrap_or(ag.telemetry().shadow_evals_latch);
        }
    }

    let nf = N_SEEDS as f64;
    let ratio = (ad_evals_solve as f64) / (rr_evals_solve.max(1) as f64);
    let ok = ad_hits[0] >= 21 && ad_hits[3] >= 22 && rr_hits[3] >= 22 && ratio <= 0.70;
    println!(
        "S91-4 RESULT: checkpoints={checkpoints:?} UCB+SE={ad_hits:?}/24 (mean_evals_to_solve={:.0}) vs RR(H=768)={rr_hits:?}/24 (mean_evals_to_solve={:.0}) | ratio={ratio:.3}x (<=0.70x) => {}",
        ad_evals_solve as f64 / nf,
        rr_evals_solve as f64 / nf,
        pf(ok)
    );
    ok
}
