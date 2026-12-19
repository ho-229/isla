//! Stage 12 confirmatory benchmark suite (`D12-1..D12-5`) on 24 strictly unseen seeds (`30300..=30323`).
//! Matches `docs/SPEC-STAGE12.md` Section 4 word-for-word against the frozen `DynAgent` core.

use isla_core::{DynAgent, DynConfig, SignedSrc, Src};

pub mod s12_1;
pub mod s12_2;
pub mod s12_3;
pub mod s12_4;
pub mod s12_5;
pub mod s12_6;
pub mod s12_7;

const SEED_START: u64 = 30300;
const SEED_COUNT: usize = 24;

#[inline]
pub(super) fn rng_u64(s: &mut u64) -> u64 {
    let mut x = *s;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[inline]
pub(super) fn rng_f64(s: &mut u64) -> f64 {
    ((rng_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
pub(super) fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { 1.0 } else { -1.0 }
}

pub(super) fn permute_actions(act_dim: usize, rng: &mut u64) -> Vec<usize> {
    let mut p: Vec<usize> = (0..act_dim).collect();
    for i in (1..act_dim).rev() {
        let j = (rng_u64(rng) as usize) % (i + 1);
        p.swap(i, j);
    }
    p
}

pub(super) fn select_eps_greedy(
    ag: &DynAgent,
    eps: f64,
    act_dim: usize,
    policy_rng: &mut u64,
) -> usize {
    if rng_f64(policy_rng) < eps {
        (rng_u64(policy_rng) as usize) % act_dim
    } else {
        ag.query_action()
            .unwrap_or_else(|| (rng_u64(policy_rng) as usize) % act_dim)
    }
}

pub(super) fn food_check_reward(logical: usize, y_next: f64) -> f64 {
    match logical {
        0 => {
            if y_next < 0.0 {
                1.0
            } else {
                0.0
            }
        }
        1 => {
            if y_next > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        _ => 0.8,
    }
}

pub(super) fn eval_food_check_frozen(
    ag_orig: &DynAgent,
    perm: &[usize],
    eval_seed: u64,
    steps: usize,
) -> (f64, f64, f64) {
    let mut ag = ag_orig.clone();
    ag.reset_episode();
    let mut rng = eval_seed;
    let mut mode = rng_sign(&mut rng);
    let mut y = rng_sign(&mut rng);
    ag.step_observe(&[y], None);

    let mut actions = Vec::with_capacity(steps);
    let mut sum_r = 0.0;
    let mut checks = 0usize;

    for _ in 0..steps {
        let a = ag.query_action().unwrap_or(0);
        let logical = perm[a];
        if rng_f64(&mut rng) < 0.05 {
            mode = -mode;
        }
        let stay_prob = if mode > 0.0 { 0.9 } else { 0.1 };
        let y_next = if rng_f64(&mut rng) < stay_prob { y } else { -y };
        let r = food_check_reward(logical, y_next);
        if logical == 2 {
            checks += 1;
        }
        actions.push(logical);
        sum_r += r;
        ag.step_transition(a, r, &[y_next], false, false);
        y = y_next;
    }

    // Matched-check-rate timing-shuffle counterfactual on the exact same evaluation stream.
    let mut is_check: Vec<bool> = actions.iter().map(|&l| l == 2).collect();
    let mut shuf_rng = eval_seed ^ 0xdead_beef_cafe_1234;
    for i in (1..steps).rev() {
        let j = (rng_u64(&mut shuf_rng) as usize) % (i + 1);
        is_check.swap(i, j);
    }
    let check_a = perm.iter().position(|&l| l == 2).unwrap();
    let a0 = perm.iter().position(|&l| l == 0).unwrap();
    let a1 = perm.iter().position(|&l| l == 1).unwrap();

    let mut ag2 = ag_orig.clone();
    ag2.reset_episode();
    let mut rng2 = eval_seed;
    let mut mode2 = rng_sign(&mut rng2);
    let mut y2 = rng_sign(&mut rng2);
    ag2.step_observe(&[y2], None);
    let mut shuf_r = 0.0;
    for &chk in &is_check {
        let qs = ag2.query_q_values();
        let a_chosen = if chk {
            check_a
        } else if qs[a0] >= qs[a1] {
            a0
        } else {
            a1
        };
        let logical = perm[a_chosen];
        if rng_f64(&mut rng2) < 0.05 {
            mode2 = -mode2;
        }
        let stay_prob = if mode2 > 0.0 { 0.9 } else { 0.1 };
        let y_next = if rng_f64(&mut rng2) < stay_prob {
            y2
        } else {
            -y2
        };
        let r = food_check_reward(logical, y_next);
        shuf_r += r;
        ag2.step_transition(a_chosen, r, &[y_next], false, false);
        y2 = y_next;
    }

    (
        sum_r / (steps as f64),
        shuf_r / (steps as f64),
        (checks as f64) / (steps as f64),
    )
}

fn eval_gated_seq_frozen(
    ag_orig: &DynAgent,
    perm: &[usize],
    obs_seq: &[Vec<f64>],
    truths: &[f64],
    shuf_seed: u64,
) -> (f64, f64) {
    let steps = obs_seq.len();
    let mut frozen = ag_orig.clone();
    frozen.reset_episode();
    let mut ok = 0usize;
    let mut gates = Vec::with_capacity(steps);
    let mut pa = None;
    for t in 0..steps {
        gates.push(frozen.step_observe_with_gate_override(&obs_seq[t], pa, None));
        let a = frozen.query_action().unwrap_or(0);
        if (perm[a] == 1) == (truths[t] > 0.0) {
            ok += 1;
        }
        pa = Some(a);
    }

    let mut perm_t: Vec<usize> = (0..steps).collect();
    let mut srng = shuf_seed;
    for i in (1..steps).rev() {
        let j = (rng_u64(&mut srng) as usize) % (i + 1);
        perm_t.swap(i, j);
    }
    let mut frozen2 = ag_orig.clone();
    frozen2.reset_episode();
    let mut ok_shuf = 0usize;
    let mut pa2 = None;
    for t in 0..steps {
        let _ = frozen2.step_observe_with_gate_override(&obs_seq[t], pa2, Some(&gates[perm_t[t]]));
        let a = frozen2.query_action().unwrap_or(0);
        if (perm[a] == 1) == (truths[t] > 0.0) {
            ok_shuf += 1;
        }
        pa2 = Some(a);
    }

    (
        (ok as f64) / (steps as f64),
        (ok_shuf as f64) / (steps as f64),
    )
}

fn gen_e3b_step(rng: &mut u64, truth: &mut f64, prev_rel: &mut bool) -> (Vec<f64>, f64) {
    if rng_f64(rng) < 0.010 {
        *truth = -*truth;
    }
    let y = if *prev_rel { *truth } else { rng_sign(rng) };
    let a = rng_sign(rng);
    let nr = rng_f64(rng) < 0.14;
    let b = if nr { a } else { -a };
    *prev_rel = nr;
    (vec![a, b, y], *truth)
}

fn gen_e3a_step(rng: &mut u64, truth: &mut f64) -> (Vec<f64>, f64) {
    if rng_f64(rng) < 0.010 {
        *truth = -*truth;
    }
    let c = if rng_f64(rng) < 0.08 { 1.0 } else { -1.0 };
    let y = if c > 0.0 { *truth } else { rng_sign(rng) };
    (vec![c, y], *truth)
}

#[derive(Clone, Copy)]
enum CascadeCond {
    PassiveA,
    ActiveExtB,
    PauseGateC,
}

fn run_cascade_episode(
    ag: &mut DynAgent,
    perm: &[usize],
    cond: CascadeCond,
    env_rng: &mut u64,
    pol_rng: Option<&mut u64>,
    eps: f64,
    learn: bool,
) -> (f64, bool) {
    let cfg_b = (rng_u64(env_rng) & 1) == 1;
    let (rho, alpha) = if !cfg_b { (0.8, 0.2) } else { (0.2, 0.8) };
    let e0 = rng_sign(env_rng);
    ag.reset_episode();
    ag.step_observe(&[e0, 0.0], None);

    let (a0, a1_rng_opt) = match pol_rng {
        Some(pr) => (select_eps_greedy(ag, eps, 4, pr), Some(pr)),
        None => (ag.query_action().unwrap_or(0), None),
    };
    let paused = perm[a0] == 3;
    let (g0, e1, r0) = match cond {
        CascadeCond::PassiveA => (1.0, 0.0, if paused { -0.05 } else { 0.0 }),
        CascadeCond::ActiveExtB => (
            1.0,
            if paused { 1.0 } else { 0.0 },
            if paused { -0.05 } else { 0.0 },
        ),
        CascadeCond::PauseGateC => (
            if paused { 0.0 } else { 1.0 },
            0.0,
            if paused { -0.05 } else { 0.0 },
        ),
    };
    let u1 = rho * e0;
    let x1 = alpha * g0 * u1;
    let u2 = (1.0 - rho) * u1 + rho * e1;
    let x2 = (1.0 - alpha) * x1 + alpha * u2;
    ag.step_transition(a0, r0, &[e1, x2], false, learn);

    let a1 = match a1_rng_opt {
        Some(pr) => select_eps_greedy(ag, eps, 4, pr),
        None => ag.query_action().unwrap_or(0),
    };
    let r1 = match perm[a1] {
        0 => {
            if !cfg_b {
                1.0
            } else {
                0.0
            }
        }
        1 => {
            if cfg_b {
                1.0
            } else {
                0.0
            }
        }
        2 => 0.55,
        _ => -0.05,
    };
    ag.step_transition(a1, r1, &[0.0, 0.0], true, learn);
    (r0 + r1, paused)
}

fn run_d12_1() -> bool {
    println!("\n--- D12-1: Local Expressivity & Readout (E0, E3-E0, S2-E0, evolution=false) ---");

    // D12-1a: E0 Food+Check
    let mut e0_ret_sum = 0.0;
    let mut e0_shuf_sum = 0.0;
    let mut e0_chk_sum = 0.0;
    let mut e0_shuf_wins = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut env_rng = seed * 1009 + 1;
        let mut pol_rng = seed * 1009 + 2;
        let perm = permute_actions(3, &mut env_rng);
        let mut cfg = DynConfig::new(1, 3, seed);
        cfg.enable_evolution = false;
        let mut ag = DynAgent::new(cfg);
        let u_id = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
        );
        let _m_id = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Unit(u_id), false),
            SignedSrc::ONE,
            0.5,
        );
        let mut mode = rng_sign(&mut env_rng);
        let mut y = rng_sign(&mut env_rng);
        ag.step_observe(&[y], None);
        for _ in 0..8_000 {
            let a = select_eps_greedy(&ag, 0.30, 3, &mut pol_rng);
            let logical = perm[a];
            if rng_f64(&mut env_rng) < 0.05 {
                mode = -mode;
            }
            let stay_prob = if mode > 0.0 { 0.9 } else { 0.1 };
            let y_next = if rng_f64(&mut env_rng) < stay_prob {
                y
            } else {
                -y
            };
            let r = food_check_reward(logical, y_next);
            ag.step_transition(a, r, &[y_next], false, true);
            y = y_next;
        }
        let (ret, shuf, chk) = eval_food_check_frozen(&ag, &perm, seed * 1009 + 3, 4096);
        e0_ret_sum += ret;
        e0_shuf_sum += shuf;
        e0_chk_sum += chk;
        if ret > shuf + 0.015 {
            e0_shuf_wins += 1;
        }
    }
    let e0_mean = e0_ret_sum / (SEED_COUNT as f64);
    let e0_shuf_mean = e0_shuf_sum / (SEED_COUNT as f64);
    let e0_chk_mean = e0_chk_sum / (SEED_COUNT as f64);
    let pass_1a = e0_mean >= 0.825 && e0_shuf_wins >= 22;
    println!(
        "  D12-1a (E0 Food+Check): mean_ret={e0_mean:.4} mean_shuf={e0_shuf_mean:.4} (delta={:+.4}) check_rate={e0_chk_mean:.3} shuf_wins={e0_shuf_wins}/{SEED_COUNT} => {}",
        e0_mean - e0_shuf_mean,
        if pass_1a { "PASS" } else { "FAIL" }
    );

    // D12-1b: E3-E0 Unit-to-Unit Gating
    let mut e3_on_sum = 0.0;
    let mut e3_shuf_sum = 0.0;
    let mut e3_off_sum = 0.0;
    let mut e3_wins = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let run_fixed = |gating: bool| -> (f64, f64) {
            let mut env_rng = seed * 4001 + 1;
            let mut pol_rng = seed * 4001 + 2;
            let perm = permute_actions(2, &mut env_rng);
            let mut cfg = DynConfig::new(3, 2, seed);
            cfg.enable_evolution = false;
            cfg.enable_gating = gating;
            let mut ag = DynAgent::new(cfg);
            let ul = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
            );
            let _m = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                SignedSrc::new(Src::Unit(ul), false),
                1.0,
            );

            let mut truth = rng_sign(&mut env_rng);
            let mut prev_rel = false;
            let (o0, mut cur_tr) = gen_e3b_step(&mut env_rng, &mut truth, &mut prev_rel);
            ag.step_observe(&o0, None);
            for _ in 0..8_000 {
                let a = select_eps_greedy(&ag, 1.0, 2, &mut pol_rng);
                let r = if (perm[a] == 1) == (cur_tr > 0.0) {
                    1.0
                } else {
                    0.0
                };
                let (no, nt) = gen_e3b_step(&mut env_rng, &mut truth, &mut prev_rel);
                ag.step_transition(a, r, &no, false, true);
                cur_tr = nt;
            }

            let mut eval_rng = seed * 4001 + 3;
            let mut etruth = rng_sign(&mut eval_rng);
            let mut epr = false;
            let mut obs_seq = Vec::with_capacity(4000);
            let mut truths = Vec::with_capacity(4000);
            for _ in 0..4000 {
                let (o, t) = gen_e3b_step(&mut eval_rng, &mut etruth, &mut epr);
                obs_seq.push(o);
                truths.push(t);
            }
            eval_gated_seq_frozen(&ag, &perm, &obs_seq, &truths, seed * 4001 + 9)
        };
        let (acc_on, acc_shuf) = run_fixed(true);
        let (acc_off, _) = run_fixed(false);
        e3_on_sum += acc_on;
        e3_shuf_sum += acc_shuf;
        e3_off_sum += acc_off;
        if acc_on >= acc_off + 0.25 && acc_on >= acc_shuf + 0.25 {
            e3_wins += 1;
        }
    }
    let e3_on_mean = e3_on_sum / (SEED_COUNT as f64);
    let e3_shuf_mean = e3_shuf_sum / (SEED_COUNT as f64);
    let e3_off_mean = e3_off_sum / (SEED_COUNT as f64);
    let pass_1b = e3_on_mean >= 0.90 && e3_wins >= 22;
    println!(
        "  D12-1b (E3-E0 Unit Gating): gated={e3_on_mean:.4} shuf={e3_shuf_mean:.4} ungated={e3_off_mean:.4} dual_wins(+0.25)={e3_wins}/{SEED_COUNT} => {}",
        if pass_1b { "PASS" } else { "FAIL" }
    );

    // D12-1c: S2-E0 Cascaded (rho,alpha) Value-of-Information
    let mut s2_ret_sum = 0.0;
    let mut s2_pause_sum = 0.0;
    let mut s2_pass_n = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut env_rng = seed * 5003 + 1;
        let mut pol_rng = seed * 5003 + 2;
        let perm = permute_actions(4, &mut env_rng);
        let pause_a = perm.iter().position(|&l| l == 3).unwrap();
        let mut cfg = DynConfig::new(2, 4, seed);
        cfg.enable_evolution = false;
        let mut ag = DynAgent::new(cfg);
        let u_id = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
        );
        let _p_id = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::new(Src::Unit(u_id), false),
            SignedSrc::ONE,
            1.0,
        );
        let _q_id = ag.add_unit(
            SignedSrc::new(Src::Act(pause_a), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
        );
        for _ in 0..8_000 {
            let _ = run_cascade_episode(
                &mut ag,
                &perm,
                CascadeCond::PauseGateC,
                &mut env_rng,
                Some(&mut pol_rng),
                0.45,
                true,
            );
        }
        let mut eval_rng = seed * 5003 + 3;
        let mut frozen = ag.clone();
        let mut rsum = 0.0;
        let mut pauses = 0usize;
        for _ in 0..1000 {
            let (r, p) = run_cascade_episode(
                &mut frozen,
                &perm,
                CascadeCond::PauseGateC,
                &mut eval_rng,
                None,
                0.0,
                false,
            );
            rsum += r;
            if p {
                pauses += 1;
            }
        }
        let ret = rsum / 1000.0;
        s2_ret_sum += ret;
        s2_pause_sum += (pauses as f64) / 1000.0;
        if ret >= 0.90 {
            s2_pass_n += 1;
        }
    }
    let s2_mean = s2_ret_sum / (SEED_COUNT as f64);
    let s2_pause_mean = s2_pause_sum / (SEED_COUNT as f64);
    let pass_1c = s2_mean >= 0.92 && s2_pass_n >= 22;
    println!(
        "  D12-1c (S2-E0 VoI Pause): mean_ret={s2_mean:.4} pause_rate={s2_pause_mean:.4} pass(>=0.90)={s2_pass_n}/{SEED_COUNT} => {}",
        if pass_1c { "PASS" } else { "FAIL" }
    );

    let pass = pass_1a && pass_1b && pass_1c;
    println!("  => D12-1: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

fn run_d12_2() -> bool {
    println!(
        "\n--- D12-2: Autonomous Zero-Marginal Crossing via Conserved Trophic Credit (E2) ---"
    );
    let run_arm = |seed: u64, trophic: bool| -> (f64, usize, usize, f64) {
        let mut env_rng = seed * 3001 + 1;
        let mut pol_rng = seed * 3001 + 2;
        let perm = permute_actions(2, &mut env_rng);
        let mut cfg = DynConfig::new(2, 2, seed);
        cfg.enable_trophic_credit = trophic;
        let mut ag = DynAgent::new(cfg);

        let mut c_prev = rng_sign(&mut env_rng);
        let mut c_cur = rng_sign(&mut env_rng);
        let mut y_cur = rng_sign(&mut env_rng);
        ag.step_observe(&[c_cur, y_cur], None);

        for _ in 0..24_000 {
            let a = select_eps_greedy(&ag, 0.25, 2, &mut pol_rng);
            let target = y_cur * c_prev;
            let r = if (perm[a] == 1) == (target > 0.0) {
                1.0
            } else {
                0.0
            };
            c_prev = c_cur;
            c_cur = rng_sign(&mut env_rng);
            y_cur = rng_sign(&mut env_rng);
            ag.step_transition(a, r, &[c_cur, y_cur], false, true);
        }

        let mut eval_rng = seed * 3001 + 3;
        let mut frozen = ag.clone();
        frozen.reset_episode();
        let mut cp = rng_sign(&mut eval_rng);
        let mut cc = rng_sign(&mut eval_rng);
        let mut yc = rng_sign(&mut eval_rng);
        frozen.step_observe(&[cc, yc], None);
        let mut ok = 0usize;
        for _ in 0..2000 {
            let a = frozen.query_action().unwrap_or(0);
            let target = yc * cp;
            if (perm[a] == 1) == (target > 0.0) {
                ok += 1;
            }
            cp = cc;
            cc = rng_sign(&mut eval_rng);
            yc = rng_sign(&mut eval_rng);
            frozen.step_transition(a, 0.0, &[cc, yc], false, false);
        }
        let st = ag.stats();
        let cons_err = (st.energy_gained_total + st.pass_buf_total - st.ext_injected_total).abs();
        let fed_gt1 = ag
            .units()
            .iter()
            .filter(|u| u.trophic_in_total > 1.0)
            .count();
        let fed_any = ag
            .units()
            .iter()
            .filter(|u| u.trophic_in_total > 0.0)
            .count();
        ((ok as f64) / 2000.0, fed_gt1, fed_any, cons_err)
    };

    let mut on_pass = 0usize;
    let mut off_pass = 0usize;
    let mut off_fed_seeds = 0usize;
    let mut cons_ok = 0usize;
    let mut max_cons_err = 0.0f64;
    let mut on_sum = 0.0;
    let mut off_sum = 0.0;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let (acc_on, fed_on_gt1, _, err_on) = run_arm(seed, true);
        let (acc_off, _, fed_off_any, err_off) = run_arm(seed, false);
        on_sum += acc_on;
        off_sum += acc_off;
        if acc_on >= 0.90 && fed_on_gt1 >= 1 {
            on_pass += 1;
        }
        if acc_off >= 0.90 {
            off_pass += 1;
        }
        if fed_off_any > 0 {
            off_fed_seeds += 1;
        }
        let err = err_on.max(err_off);
        if err > max_cons_err {
            max_cons_err = err;
        }
        if err < 1e-10 {
            cons_ok += 1;
        }
    }
    let mean_on = on_sum / (SEED_COUNT as f64);
    let mean_off = off_sum / (SEED_COUNT as f64);
    let pass =
        on_pass >= 20 && mean_on >= mean_off + 0.15 && off_fed_seeds == 0 && cons_ok == SEED_COUNT;
    println!(
        "  D12-2 (E2 Zero-Marginal): ON mean={mean_on:.4} pass(>=0.90 & fed>1)={on_pass}/{SEED_COUNT} | OFF mean={mean_off:.4} (>=0.90:{off_pass}/{SEED_COUNT}, any_fed={off_fed_seeds}/{SEED_COUNT}) | delta={:+.4} | cons_ok={cons_ok}/{SEED_COUNT} max_err={max_cons_err:.2e} => {}",
        mean_on - mean_off,
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d12_3() -> bool {
    println!("\n--- D12-3: Autonomous Local Discovery on Food+Check (E1, Zero Brute Force) ---");
    let mut ret_sum = 0.0;
    let mut shuf_sum = 0.0;
    let mut chk_sum = 0.0;
    let mut shuf_wins = 0usize;
    let mut super_leaky = 0usize;
    let mut auth_sum = 0usize;
    let mut gated_sum = 0usize;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut env_rng = seed * 2003 + 1;
        let mut pol_rng = seed * 2003 + 2;
        let perm = permute_actions(3, &mut env_rng);
        let mut ag = DynAgent::new(DynConfig::new(1, 3, seed));

        let mut mode = rng_sign(&mut env_rng);
        let mut y = rng_sign(&mut env_rng);
        ag.step_observe(&[y], None);
        for _ in 0..24_000 {
            let a = select_eps_greedy(&ag, 0.45, 3, &mut pol_rng);
            let logical = perm[a];
            if rng_f64(&mut env_rng) < 0.05 {
                mode = -mode;
            }
            let stay_prob = if mode > 0.0 { 0.9 } else { 0.1 };
            let y_next = if rng_f64(&mut env_rng) < stay_prob {
                y
            } else {
                -y
            };
            let r = food_check_reward(logical, y_next);
            ag.step_transition(a, r, &[y_next], false, true);
            y = y_next;
        }
        let st = ag.stats();
        auth_sum += st.auth_unit_count;
        gated_sum += st.gated_unit_count;
        let (ret, shuf, chk) = eval_food_check_frozen(&ag, &perm, seed * 2003 + 3, 4096);
        ret_sum += ret;
        shuf_sum += shuf;
        chk_sum += chk;
        if ret > shuf + 0.005 {
            shuf_wins += 1;
        }
        if ret >= 0.818 {
            super_leaky += 1;
        }
    }
    let mean_ret = ret_sum / (SEED_COUNT as f64);
    let mean_shuf = shuf_sum / (SEED_COUNT as f64);
    let mean_chk = chk_sum / (SEED_COUNT as f64);
    let pass = mean_ret >= 0.808 && shuf_wins >= 16 && super_leaky >= 6;
    println!(
        "  D12-3 (E1 Food+Check): mean_ret={mean_ret:.4} mean_shuf={mean_shuf:.4} (delta={:+.4}) check_rate={mean_chk:.3} shuf_wins(>0.005)={shuf_wins}/{SEED_COUNT} super_leaky(>=0.818)={super_leaky}/{SEED_COUNT} mean_auth={:.2} mean_gated={:.2} => {}",
        mean_ret - mean_shuf,
        (auth_sum as f64) / (SEED_COUNT as f64),
        (gated_sum as f64) / (SEED_COUNT as f64),
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d12_4() -> bool {
    println!("\n--- D12-4: Autonomous Gated-Plasticity Discovery (E3a & E3b From Empty Pool) ---");

    // D12-4a: E3a Direct Cue
    let mut a_on_sum = 0.0;
    let mut a_shuf_sum = 0.0;
    let mut a_off_sum = 0.0;
    let mut a_pass_n = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let run_e3a = |gating: bool| -> (f64, f64) {
            let mut env_rng = seed * 4111 + 1;
            let mut pol_rng = seed * 4111 + 2;
            let perm = permute_actions(2, &mut env_rng);
            let mut cfg = DynConfig::new(2, 2, seed);
            cfg.enable_gating = gating;
            let mut ag = DynAgent::new(cfg);

            let mut truth = rng_sign(&mut env_rng);
            let (o0, mut cur_tr) = gen_e3a_step(&mut env_rng, &mut truth);
            ag.step_observe(&o0, None);
            for _ in 0..24_000 {
                let a = select_eps_greedy(&ag, 1.0, 2, &mut pol_rng);
                let r = if (perm[a] == 1) == (cur_tr > 0.0) {
                    1.0
                } else {
                    0.0
                };
                let (no, nt) = gen_e3a_step(&mut env_rng, &mut truth);
                ag.step_transition(a, r, &no, false, true);
                cur_tr = nt;
            }

            let mut eval_rng = seed * 4111 + 3;
            let mut etruth = rng_sign(&mut eval_rng);
            let mut obs_seq = Vec::with_capacity(4000);
            let mut truths = Vec::with_capacity(4000);
            for _ in 0..4000 {
                let (o, t) = gen_e3a_step(&mut eval_rng, &mut etruth);
                obs_seq.push(o);
                truths.push(t);
            }
            eval_gated_seq_frozen(&ag, &perm, &obs_seq, &truths, seed * 4111 + 9)
        };
        let (acc_on, acc_shuf) = run_e3a(true);
        let (acc_off, _) = run_e3a(false);
        a_on_sum += acc_on;
        a_shuf_sum += acc_shuf;
        a_off_sum += acc_off;
        if acc_on >= 0.75 && acc_on > acc_shuf + 0.15 {
            a_pass_n += 1;
        }
    }
    let a_on_mean = a_on_sum / (SEED_COUNT as f64);
    let a_shuf_mean = a_shuf_sum / (SEED_COUNT as f64);
    let a_off_mean = a_off_sum / (SEED_COUNT as f64);
    let pass_4a =
        a_on_mean >= a_shuf_mean + 0.08 && a_on_mean >= a_off_mean + 0.05 && a_pass_n >= 10;
    println!(
        "  D12-4a (E3a Direct Cue): gated={a_on_mean:.4} shuf={a_shuf_mean:.4} ungated={a_off_mean:.4} pass(>=0.75 & >shuf+0.15)={a_pass_n}/{SEED_COUNT} => {}",
        if pass_4a { "PASS" } else { "FAIL" }
    );

    // D12-4b: E3b Unit-Gated XOR Precursor
    let mut b_on_sum = 0.0;
    let mut b_shuf_sum = 0.0;
    let mut b_off_sum = 0.0;
    let mut b_pass_n = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let run_e3b = |gating: bool| -> (f64, f64) {
            let mut env_rng = seed * 4211 + 1;
            let mut pol_rng = seed * 4211 + 2;
            let perm = permute_actions(2, &mut env_rng);
            let mut cfg = DynConfig::new(3, 2, seed);
            cfg.enable_gating = gating;
            let mut ag = DynAgent::new(cfg);

            let mut truth = rng_sign(&mut env_rng);
            let mut prev_rel = false;
            let (o0, mut cur_tr) = gen_e3b_step(&mut env_rng, &mut truth, &mut prev_rel);
            ag.step_observe(&o0, None);
            for _ in 0..24_000 {
                let a = select_eps_greedy(&ag, 1.0, 2, &mut pol_rng);
                let r = if (perm[a] == 1) == (cur_tr > 0.0) {
                    1.0
                } else {
                    0.0
                };
                let (no, nt) = gen_e3b_step(&mut env_rng, &mut truth, &mut prev_rel);
                ag.step_transition(a, r, &no, false, true);
                cur_tr = nt;
            }

            let mut eval_rng = seed * 4211 + 3;
            let mut etruth = rng_sign(&mut eval_rng);
            let mut epr = false;
            let mut obs_seq = Vec::with_capacity(4000);
            let mut truths = Vec::with_capacity(4000);
            for _ in 0..4000 {
                let (o, t) = gen_e3b_step(&mut eval_rng, &mut etruth, &mut epr);
                obs_seq.push(o);
                truths.push(t);
            }
            eval_gated_seq_frozen(&ag, &perm, &obs_seq, &truths, seed * 4211 + 9)
        };
        let (acc_on, acc_shuf) = run_e3b(true);
        let (acc_off, _) = run_e3b(false);
        b_on_sum += acc_on;
        b_shuf_sum += acc_shuf;
        b_off_sum += acc_off;
        if acc_on >= 0.75 && acc_on > acc_shuf + 0.10 {
            b_pass_n += 1;
        }
    }
    let b_on_mean = b_on_sum / (SEED_COUNT as f64);
    let b_shuf_mean = b_shuf_sum / (SEED_COUNT as f64);
    let b_off_mean = b_off_sum / (SEED_COUNT as f64);
    let pass_4b = b_on_mean >= b_off_mean + 0.05 && b_pass_n >= 8;
    println!(
        "  D12-4b (E3b XOR Precursor): gated={b_on_mean:.4} shuf={b_shuf_mean:.4} ungated={b_off_mean:.4} pass(>=0.75 & >shuf+0.10)={b_pass_n}/{SEED_COUNT} => {}",
        if pass_4b { "PASS" } else { "FAIL" }
    );

    let pass = pass_4a && pass_4b;
    println!("  => D12-4: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

fn run_d12_5() -> bool {
    println!(
        "\n--- D12-5: World/Self Indistinguishability (S1), Autonomous Pause (S2), & White-Noise Silence ---"
    );
    let run_cond = |seed: u64, cond: CascadeCond| -> (f64, f64) {
        let mut env_rng = seed * 5113 + 1;
        let mut pol_rng = seed * 5113 + 2;
        let perm = permute_actions(4, &mut env_rng);
        let mut ag = DynAgent::new(DynConfig::new(2, 4, seed));
        for _ in 0..12_000 {
            let _ = run_cascade_episode(
                &mut ag,
                &perm,
                cond,
                &mut env_rng,
                Some(&mut pol_rng),
                0.45,
                true,
            );
        }
        let mut eval_rng = seed * 5113 + 3;
        let mut frozen = ag.clone();
        let mut rsum = 0.0;
        let mut pauses = 0usize;
        for _ in 0..1000 {
            let (r, p) =
                run_cascade_episode(&mut frozen, &perm, cond, &mut eval_rng, None, 0.0, false);
            rsum += r;
            if p {
                pauses += 1;
            }
        }
        (rsum / 1000.0, (pauses as f64) / 1000.0)
    };

    let mut a_sum = 0.0;
    let mut b_sum = 0.0;
    let mut c_sum = 0.0;
    let mut c_pause_sum = 0.0;
    let mut c_discover_n = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let (ra, _) = run_cond(seed, CascadeCond::PassiveA);
        let (rb, _) = run_cond(seed, CascadeCond::ActiveExtB);
        let (rc, pc) = run_cond(seed, CascadeCond::PauseGateC);
        a_sum += ra;
        b_sum += rb;
        c_sum += rc;
        c_pause_sum += pc;
        if pc >= 0.80 && rc >= 0.80 {
            c_discover_n += 1;
        }
    }
    let mean_a = a_sum / (SEED_COUNT as f64);
    let mean_b = b_sum / (SEED_COUNT as f64);
    let mean_c = c_sum / (SEED_COUNT as f64);
    let mean_pc = c_pause_sum / (SEED_COUNT as f64);
    let pass_5a = (0.52..=0.56).contains(&mean_a) && (0.52..=0.56).contains(&mean_b);
    let pass_5b = mean_c >= mean_a.max(mean_b) + 0.06 && c_discover_n >= 6;
    println!(
        "  D12-5a (S1 A/B Ceiling): mean_A={mean_a:.4} mean_B={mean_b:.4} (target [0.52, 0.56]) => {}",
        if pass_5a { "PASS" } else { "FAIL" }
    );
    println!(
        "  D12-5b (S2 C Autonomous Pause): mean_C={mean_c:.4} (delta_vs_maxAB={:+.4}) pause_rate={mean_pc:.4} discovered(pause>=0.8 & ret>=0.8)={c_discover_n}/{SEED_COUNT} => {}",
        mean_c - mean_a.max(mean_b),
        if pass_5b { "PASS" } else { "FAIL" }
    );

    // D12-5c: White-Noise Silence
    let mut wn_silent = 0usize;
    let mut max_auth = 0usize;
    let mut max_inj = 0.0f64;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut env_rng = seed * 6007 + 1;
        let mut pol_rng = seed * 6007 + 2;
        let mut ag = DynAgent::new(DynConfig::new(3, 3, seed));
        let o0 = [
            rng_sign(&mut env_rng),
            rng_sign(&mut env_rng),
            rng_sign(&mut env_rng),
        ];
        ag.step_observe(&o0, None);
        for _ in 0..4_000 {
            let a = select_eps_greedy(&ag, 0.2, 3, &mut pol_rng);
            let r = if (rng_u64(&mut env_rng) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            let no = [
                rng_sign(&mut env_rng),
                rng_sign(&mut env_rng),
                rng_sign(&mut env_rng),
            ];
            ag.step_transition(a, r, &no, false, true);
        }
        let st = ag.stats();
        max_auth = max_auth.max(st.auth_unit_count);
        if st.ext_injected_total > max_inj {
            max_inj = st.ext_injected_total;
        }
        if st.auth_unit_count == 0 && st.ext_injected_total <= 1e-9 {
            wn_silent += 1;
        }
    }
    let pass_5c = wn_silent >= 22;
    println!(
        "  D12-5c (White-Noise Silence): silent={wn_silent}/{SEED_COUNT} max_auth={max_auth} max_inj={max_inj:.2e} => {}",
        if pass_5c { "PASS" } else { "FAIL" }
    );

    let pass = pass_5a && pass_5b && pass_5c;
    println!("  => D12-5: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

pub fn run_stage12() -> bool {
    println!("=========================================================================");
    println!("ISLA v2 Stage 12 Confirmatory Suite (24 Unseen Seeds: 30300..=30323)");
    println!("=========================================================================");
    let d1 = run_d12_1();
    let d2 = run_d12_2();
    let d3 = run_d12_3();
    let d4 = run_d12_4();
    let d5 = run_d12_5();
    let passed = [d1, d2, d3, d4, d5].into_iter().filter(|&b| b).count();
    let all = d1 && d2 && d3 && d4 && d5;
    println!(
        "\nSTAGE 12 SUMMARY: D12-1={} D12-2={} D12-3={} D12-4={} D12-5={} ({passed}/5) => {}",
        if d1 { "PASS" } else { "FAIL" },
        if d2 { "PASS" } else { "FAIL" },
        if d3 { "PASS" } else { "FAIL" },
        if d4 { "PASS" } else { "FAIL" },
        if d5 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" }
    );
    all
}
