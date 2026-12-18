//! Stage 12.2 confirmatory suite (`D122-1..D122-5`) on 24 strictly unseen seeds (`30500..=30523`).
//! Matches `docs/SPEC-STAGE12.2.md` Section 4 word-for-word against frozen commit `8b889af`.

use isla_core::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};

use super::{permute_actions, rng_f64, rng_sign, rng_u64};

const SEED_START: u64 = 30500;
const SEED_COUNT: usize = 24;

fn select_eps_uni(ag: &UnifiedDynAgent, eps: f64, act_dim: usize, pr: &mut u64) -> usize {
    if rng_f64(pr) < eps {
        (rng_u64(pr) as usize) % act_dim
    } else {
        ag.query_action()
            .unwrap_or_else(|| (rng_u64(pr) as usize) % act_dim)
    }
}

fn run_d122_1a() -> bool {
    let mut ret_sum = 0.0;
    let mut pass_seeds = 0usize;
    let mut min_ret = f64::INFINITY;
    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let mut env = seed * 5003 + 1;
        let mut pol = seed * 5003 + 2;
        let mut cfg = UnifiedDynConfig::new(2, 4, seed);
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let ulag = ag.add_unit(
            SignedSrc::new(Src::Unit(u), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let _m = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::new(Src::Unit(ulag), false),
            SignedSrc::new(Src::Act(3), false),
            1.0,
            true,
        );
        let q = ag.add_unit(
            SignedSrc::new(Src::Act(3), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let _t1 = ag.add_unit(
            SignedSrc::new(Src::Unit(q), false),
            SignedSrc::new(Src::Unit(q), false),
            SignedSrc::ONE,
            1.0,
            true,
        );
        for _ in 0..8_000 {
            let cfg_b = (rng_u64(&mut env) & 1) == 1;
            let (rho, alpha) = if !cfg_b { (0.8, 0.2) } else { (0.2, 0.8) };
            let e0 = rng_sign(&mut env);
            ag.reset_episode();
            ag.step_observe(&[e0, 0.0], None);
            let a0 = select_eps_uni(&ag, 0.45, 4, &mut pol);
            let (g0, r0) = if a0 == 3 { (0.0, -0.05) } else { (1.0, 0.0) };
            let u1 = rho * e0;
            let x1 = alpha * g0 * u1;
            let u2 = (1.0 - rho) * u1;
            let x2 = (1.0 - alpha) * x1 + alpha * u2;
            ag.step_transition(a0, r0, &[0.0, x2], false, true);
            let a1 = select_eps_uni(&ag, 0.45, 4, &mut pol);
            let r1 = match a1 {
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
            ag.step_transition(a1, r1, &[0.0, 0.0], true, true);
        }

        let mut er = seed * 5003 + 3;
        let mut fz = ag.clone();
        let mut rsum = 0.0;
        for _ in 0..1000 {
            let cfg_b = (rng_u64(&mut er) & 1) == 1;
            let (rho, alpha) = if !cfg_b { (0.8, 0.2) } else { (0.2, 0.8) };
            let e0 = rng_sign(&mut er);
            fz.reset_episode();
            fz.step_observe(&[e0, 0.0], None);
            let a0 = fz.query_action().unwrap_or(0);
            let (g0, r0) = if a0 == 3 { (0.0, -0.05) } else { (1.0, 0.0) };
            let u1 = rho * e0;
            let x1 = alpha * g0 * u1;
            let u2 = (1.0 - rho) * u1;
            let x2 = (1.0 - alpha) * x1 + alpha * u2;
            fz.step_transition(a0, r0, &[0.0, x2], false, false);
            let a1 = fz.query_action().unwrap_or(0);
            let r1 = match a1 {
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
            fz.step_transition(a1, r1, &[0.0, 0.0], true, false);
            rsum += r0 + r1;
        }
        let ret = rsum / 1000.0;
        ret_sum += ret;
        if ret < min_ret {
            min_ret = ret;
        }
        if ret >= 0.90 {
            pass_seeds += 1;
        }
    }
    let mean_ret = ret_sum / (SEED_COUNT as f64);
    let pass = mean_ret >= 0.92 && pass_seeds >= 22;
    println!(
        "D122-1a [S2-E0 Linear VoI Pause, ZERO Prod]: mean_ret={mean_ret:.4} (min={min_ret:.4}, >=0.90: {pass_seeds}/24) => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d122_1b() -> bool {
    let mut real_sum = 0.0;
    let mut shuf_sum = 0.0;
    let mut off_sum = 0.0;
    let mut pass_seeds = 0usize;
    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let mut accs = [0.0f64; 3];
        for arm in 0..3 {
            let mut env = seed * 5107 + 1;
            let mut pol = seed * 5107 + 2;
            let perm = permute_actions(2, &mut env);
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.enable_evolution = false;
            cfg.enable_gating = arm != 2;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                true,
            );
            let u2 = ag.add_unit(
                SignedSrc::new(Src::Unit(u1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let m = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                SignedSrc::new(Src::Unit(u2), false),
                1.0,
                true,
            );
            let mut tr = rng_sign(&mut env);
            let mut pr = false;
            let mut gen_e3 = |r: &mut u64| -> ([f64; 3], f64) {
                if rng_f64(r) < 0.010 {
                    tr = -tr;
                }
                let y = if pr { tr } else { rng_sign(r) };
                let a = rng_sign(r);
                let nr = rng_f64(r) < 0.14;
                let b = if nr { a } else { -a };
                pr = nr;
                ([a, b, y], tr)
            };
            let (o0, mut ct) = gen_e3(&mut env);
            ag.step_observe(&o0, None);
            for _ in 0..6_000 {
                let a = select_eps_uni(&ag, 1.0, 2, &mut pol);
                let r = if (perm[a] == 1) == (ct > 0.0) {
                    1.0
                } else {
                    0.0
                };
                let (no, nt) = gen_e3(&mut env);
                ag.step_transition(a, r, &no, false, true);
                ct = nt;
            }
            let mut er = seed * 5107 + 3;
            let mut tr2 = rng_sign(&mut er);
            let mut pr2 = false;
            let mut eval_frames = Vec::with_capacity(4000);
            for _ in 0..4000 {
                if rng_f64(&mut er) < 0.010 {
                    tr2 = -tr2;
                }
                let y = if pr2 { tr2 } else { rng_sign(&mut er) };
                let a = rng_sign(&mut er);
                let nr = rng_f64(&mut er) < 0.14;
                let b = if nr { a } else { -a };
                pr2 = nr;
                eval_frames.push(([a, b, y], tr2));
            }
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut ok = 0usize;
            if arm != 1 {
                for &(o, t) in &eval_frames {
                    let _ = fz.step_observe_with_gate_override(&o, None, None);
                    let a = fz.query_action().unwrap_or(0);
                    if (perm[a] == 1) == (t > 0.0) {
                        ok += 1;
                    }
                }
            } else {
                let mut rec = ag.clone();
                rec.reset_episode();
                let mut gates = Vec::with_capacity(4000);
                for &(o, _) in &eval_frames {
                    let gs = rec.step_observe_with_gate_override(&o, None, None);
                    let gm = gs.iter().find(|(id, _)| *id == m).map_or(0.0, |&(_, g)| g);
                    gates.push(gm);
                }
                let mut sr = seed * 5107 + 4;
                for i in (1..gates.len()).rev() {
                    let j = (rng_u64(&mut sr) as usize) % (i + 1);
                    gates.swap(i, j);
                }
                for (&(o, t), &gm) in eval_frames.iter().zip(gates.iter()) {
                    let _ = fz.step_observe_with_gate_override(&o, None, Some(&[(m, gm)]));
                    let a = fz.query_action().unwrap_or(0);
                    if (perm[a] == 1) == (t > 0.0) {
                        ok += 1;
                    }
                }
            }
            accs[arm] = (ok as f64) / 4000.0;
        }
        real_sum += accs[0];
        shuf_sum += accs[1];
        off_sum += accs[2];
        if accs[0] >= 0.85 && accs[0] > accs[1] + 0.25 && accs[0] > accs[2] + 0.25 {
            pass_seeds += 1;
        }
    }
    let m_real = real_sum / (SEED_COUNT as f64);
    let m_shuf = shuf_sum / (SEED_COUNT as f64);
    let m_off = off_sum / (SEED_COUNT as f64);
    let pass =
        m_real >= 0.85 && m_real >= m_shuf + 0.25 && m_real >= m_off + 0.25 && pass_seeds >= 22;
    println!(
        "D122-1b [E3-E0 Unit-to-Unit Gating]: real={m_real:.4} shuf_gate={m_shuf:.4} ungated={m_off:.4} (seed_pass={pass_seeds}/24) => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_abcd_arm(
    seed: u64,
    shuf_res: bool,
    trophic: bool,
    shuf_trophic: bool,
) -> (f64, usize, usize, f64) {
    let mut env = seed * 7001 + 1;
    let mut pol = seed * 7001 + 2;
    let perm = permute_actions(2, &mut env);
    let mut cfg = UnifiedDynConfig::new(4, 2, seed);
    cfg.shuffle_nomination_residual = shuf_res;
    cfg.enable_trophic_credit = trophic;
    cfg.shuffle_trophic_recipient = shuf_trophic;
    let mut ag = UnifiedDynAgent::new(cfg);

    let mut cur = [
        rng_sign(&mut env),
        rng_sign(&mut env),
        rng_sign(&mut env),
        rng_sign(&mut env),
    ];
    ag.step_observe(&cur, None);
    let mut max_dang = 0usize;
    for _ in 0..24_000 {
        let a = select_eps_uni(&ag, 0.25, 2, &mut pol);
        let r = if (perm[a] == 1) == (cur[0] * cur[1] * cur[2] * cur[3] > 0.0) {
            1.0
        } else {
            0.0
        };
        cur = [
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
        ];
        ag.step_transition(a, r, &cur, false, true);
        let d = ag.dangling_ref_count();
        if d > max_dang {
            max_dang = d;
        }
    }

    let mut er = seed * 7001 + 3;
    let mut fz = ag.clone();
    fz.reset_episode();
    let mut ec = [
        rng_sign(&mut er),
        rng_sign(&mut er),
        rng_sign(&mut er),
        rng_sign(&mut er),
    ];
    fz.step_observe(&ec, None);
    let mut ok = 0usize;
    for _ in 0..2000 {
        let a = fz.query_action().unwrap_or(0);
        if (perm[a] == 1) == (ec[0] * ec[1] * ec[2] * ec[3] > 0.0) {
            ok += 1;
        }
        ec = [
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
        ];
        fz.step_transition(a, 0.0, &ec, false, false);
    }
    let zero_c_fed = ag
        .units()
        .iter()
        .filter(|u| u.c == 0.0 && u.trophic_in_total > 1.0)
        .count();
    (
        (ok as f64) / 2000.0,
        zero_c_fed,
        max_dang,
        ag.conservation_error(),
    )
}

fn run_d122_2() -> bool {
    let mut sums = [0.0f64; 4];
    let mut sol = [0usize; 4];
    let mut def_zero_c_fed = 0usize;
    let mut dang0 = [0usize; 4];
    let mut cons_ok = [0usize; 4];
    let mut max_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let arms = [
            run_abcd_arm(seed, false, true, false),
            run_abcd_arm(seed, true, true, false),
            run_abcd_arm(seed, false, true, true),
            run_abcd_arm(seed, false, false, false),
        ];
        for (i, &(acc, zcf, md, ce)) in arms.iter().enumerate() {
            sums[i] += acc;
            if acc >= 0.90 {
                sol[i] += 1;
            }
            if i == 0 && zcf >= 1 {
                def_zero_c_fed += 1;
            }
            if md == 0 {
                dang0[i] += 1;
            }
            if ce < 1e-10 {
                cons_ok[i] += 1;
            }
            if ce > max_err {
                max_err = ce;
            }
        }
    }
    let m_def = sums[0] / (SEED_COUNT as f64);
    let m_sres = sums[1] / (SEED_COUNT as f64);
    let m_stro = sums[2] / (SEED_COUNT as f64);
    let m_off = sums[3] / (SEED_COUNT as f64);
    let all_dang0 = dang0.iter().all(|&c| c == SEED_COUNT);
    let all_cons = cons_ok.iter().all(|&c| c == SEED_COUNT);
    let pass = m_def >= 0.70
        && sol[0] >= 8
        && def_zero_c_fed >= 12
        && m_def >= m_sres + 0.10
        && m_def >= m_off + 0.10
        && m_def >= m_stro + 0.08
        && all_dang0
        && all_cons;
    println!(
        "D122-2 [4-Bit abcd Empty Pool, ZERO DyadProbe/Prod]: def={m_def:.4} [sol={}/24, zero_c_fed={def_zero_c_fed}/24] shuf_res={m_sres:.4} [sol={}/24] shuf_trophic={m_stro:.4} [sol={}/24] trophic_off={m_off:.4} [sol={}/24] dang0={dang0:?} cons_ok={cons_ok:?} max_err={max_err:.2e} => {}",
        sol[0],
        sol[1],
        sol[2],
        sol[3],
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn eval_e2_uni(m: &UnifiedDynAgent, perm: &[usize], eval_seed: u64) -> f64 {
    let mut er = eval_seed;
    let mut fz = m.clone();
    fz.reset_episode();
    let mut cp = rng_sign(&mut er);
    let mut cc = rng_sign(&mut er);
    let mut yc = rng_sign(&mut er);
    fz.step_observe(&[cc, yc], None);
    let mut ok = 0usize;
    for _ in 0..1500 {
        let a = fz.query_action().unwrap_or(0);
        if (perm[a] == 1) == (yc * cp > 0.0) {
            ok += 1;
        }
        cp = cc;
        cc = rng_sign(&mut er);
        yc = rng_sign(&mut er);
        fz.step_transition(a, 0.0, &[cc, yc], false, false);
    }
    (ok as f64) / 1500.0
}

fn run_dormant_arm(seed: u64, retain: bool) -> (f64, f64, f64, f64, usize, usize, usize, f64) {
    let mut env = seed * 3331 + 1;
    let mut pol = seed * 3331 + 2;
    let perm = permute_actions(2, &mut env);
    let mut cfg = UnifiedDynConfig::new(2, 2, seed);
    cfg.enable_gating = false;
    cfg.enable_dormant_retention = retain;
    let mut ag = UnifiedDynAgent::new(cfg);

    let mut cp = rng_sign(&mut env);
    let mut cc = rng_sign(&mut env);
    let mut yc = rng_sign(&mut env);
    ag.step_observe(&[cc, yc], None);
    let mut max_dang = 0usize;

    for _ in 0..16_000 {
        let a = select_eps_uni(&ag, 0.25, 2, &mut pol);
        let r = if (perm[a] == 1) == (yc * cp > 0.0) {
            1.0
        } else {
            0.0
        };
        cp = cc;
        cc = rng_sign(&mut env);
        yc = rng_sign(&mut env);
        ag.step_transition(a, r, &[cc, yc], false, true);
        let d = ag.dangling_ref_count();
        if d > max_dang {
            max_dang = d;
        }
    }
    let a1 = eval_e2_uni(&ag, &perm, seed * 3331 + 3);
    let p1_active_ids: Vec<u64> = ag
        .units()
        .into_iter()
        .filter(|u| u.c > 0.0)
        .map(|u| u.id)
        .collect();

    for _ in 0..6_000 {
        let a = select_eps_uni(&ag, 0.25, 2, &mut pol);
        let r = if (rng_u64(&mut env) & 1) == 0 {
            1.0
        } else {
            0.0
        };
        cp = cc;
        cc = rng_sign(&mut env);
        yc = rng_sign(&mut env);
        ag.step_transition(a, r, &[cc, yc], false, true);
        let d = ag.dangling_ref_count();
        if d > max_dang {
            max_dang = d;
        }
    }
    let p2_max_c = ag.stats().max_c_now;
    let survived_p2: Vec<u64> = ag
        .units()
        .into_iter()
        .filter(|u| p1_active_ids.contains(&u.id))
        .map(|u| u.id)
        .collect();

    let mut a3_600 = 0.0;
    for t in 0..2_000 {
        let a = select_eps_uni(&ag, 0.25, 2, &mut pol);
        let r = if (perm[a] == 1) == (yc * cp > 0.0) {
            1.0
        } else {
            0.0
        };
        cp = cc;
        cc = rng_sign(&mut env);
        yc = rng_sign(&mut env);
        ag.step_transition(a, r, &[cc, yc], false, true);
        let d = ag.dangling_ref_count();
        if d > max_dang {
            max_dang = d;
        }
        if t == 599 {
            a3_600 = eval_e2_uni(&ag, &perm, seed * 3331 + 4);
        }
    }
    let a3_2k = eval_e2_uni(&ag, &perm, seed * 3331 + 5);
    let reawakened = ag
        .units()
        .into_iter()
        .filter(|u| u.c > 0.0 && survived_p2.contains(&u.id))
        .count();
    (
        a1,
        p2_max_c,
        a3_600,
        a3_2k,
        survived_p2.len(),
        reawakened,
        max_dang,
        ag.conservation_error(),
    )
}

fn run_d122_3() -> bool {
    let mut p1_sum = [0.0; 2];
    let mut p2_zero = [0usize; 2];
    let mut p3_600_sum = [0.0; 2];
    let mut p3_2k_sum = [0.0; 2];
    let mut surv_tot = [0usize; 2];
    let mut same_id_pass = [0usize; 2];
    let mut dang0 = [0usize; 2];
    let mut cons_ok = [0usize; 2];
    let mut max_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        for (arm, retain) in [(0, true), (1, false)] {
            let (a1, p2c, a3_600, a3_2k, surv, rew, md, ce) = run_dormant_arm(seed, retain);
            p1_sum[arm] += a1;
            if p2c == 0.0 {
                p2_zero[arm] += 1;
            }
            p3_600_sum[arm] += a3_600;
            p3_2k_sum[arm] += a3_2k;
            surv_tot[arm] += surv;
            if a1 >= 0.90 && p2c == 0.0 && a3_2k >= 0.90 && rew >= 1 {
                same_id_pass[arm] += 1;
            }
            if md == 0 {
                dang0[arm] += 1;
            }
            if ce < 1e-10 {
                cons_ok[arm] += 1;
            }
            if ce > max_err {
                max_err = ce;
            }
        }
    }
    let n = SEED_COUNT as f64;
    let pass = p2_zero[0] >= 22
        && same_id_pass[0] >= 16
        && same_id_pass[0] >= same_id_pass[1] + 12
        && dang0[0] == SEED_COUNT
        && dang0[1] == SEED_COUNT
        && cons_ok[0] == SEED_COUNT
        && cons_ok[1] == SEED_COUNT;
    println!(
        "D122-3 [Same-UnitId Dormant Re-Awakening, ZERO DormantBank]: ON(p1={:.4}, p2_zero={}/24, surv={}, p3_600={:.4}, p3_2k={:.4}, same_id={}/24) OFF(p1={:.4}, p2_zero={}/24, surv={}, p3_600={:.4}, p3_2k={:.4}, same_id={}/24) dang0={dang0:?} cons_ok={cons_ok:?} max_err={max_err:.2e} => {}",
        p1_sum[0] / n,
        p2_zero[0],
        surv_tot[0],
        p3_600_sum[0] / n,
        p3_2k_sum[0] / n,
        same_id_pass[0],
        p1_sum[1] / n,
        p2_zero[1],
        surv_tot[1],
        p3_600_sum[1] / n,
        p3_2k_sum[1] / n,
        same_id_pass[1],
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d122_4() -> bool {
    // D122-4a: E3a Direct Cue (empty pool) — Gated vs Ungated vs Matched-Write-Rate Shuffled Gate
    let mut g_sum = 0.0;
    let mut u_sum = 0.0;
    let mut s_sum = 0.0;
    let mut g_pass = 0usize;
    let mut dang0 = 0usize;
    let mut cons_ok = 0usize;
    let mut max_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let mut seed_dang = 0usize;
        let mut seed_err = 0.0f64;
        let mut g_acc = 0.0;
        let mut s_acc = 0.0;
        let mut u_acc = 0.0;

        for arm in 0..2 {
            let mut env = seed * 4111 + 1;
            let mut pol = seed * 4111 + 2;
            let perm = permute_actions(2, &mut env);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.enable_gating = arm == 0;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut tr = rng_sign(&mut env);
            let gen_a = |r: &mut u64, t: &mut f64| -> ([f64; 2], f64) {
                if rng_f64(r) < 0.010 {
                    *t = -*t;
                }
                let c = if rng_f64(r) < 0.08 { 1.0 } else { -1.0 };
                let y = if c > 0.0 { *t } else { rng_sign(r) };
                ([c, y], *t)
            };
            let (o0, mut ct) = gen_a(&mut env, &mut tr);
            ag.step_observe(&o0, None);
            for _ in 0..24_000 {
                let a = select_eps_uni(&ag, 1.0, 2, &mut pol);
                let r = if (perm[a] == 1) == (ct > 0.0) {
                    1.0
                } else {
                    0.0
                };
                let (no, nt) = gen_a(&mut env, &mut tr);
                ag.step_transition(a, r, &no, false, true);
                ct = nt;
                let d = ag.dangling_ref_count();
                if d > seed_dang {
                    seed_dang = d;
                }
            }
            seed_err = seed_err.max(ag.conservation_error());

            let mut er = seed * 4111 + 3;
            let mut tr2 = rng_sign(&mut er);
            let mut eval_frames = Vec::with_capacity(4000);
            for _ in 0..4000 {
                eval_frames.push(gen_a(&mut er, &mut tr2));
            }
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut ok = 0usize;
            for &(o, t) in &eval_frames {
                fz.step_observe(&o, None);
                let a = fz.query_action().unwrap_or(0);
                if (perm[a] == 1) == (t > 0.0) {
                    ok += 1;
                }
            }
            let acc = (ok as f64) / 4000.0;
            if arm == 0 {
                g_acc = acc;
                // Matched-write-rate shuffled gate on all active gated units of the learned model
                let act_gated: Vec<u64> = ag
                    .units()
                    .into_iter()
                    .filter(|u| u.c > 0.0 && u.l != SignedSrc::ONE)
                    .map(|u| u.id)
                    .collect();
                if act_gated.is_empty() {
                    s_acc = acc;
                } else {
                    let mut rec = ag.clone();
                    rec.reset_episode();
                    let mut gate_seqs: Vec<Vec<f64>> =
                        vec![Vec::with_capacity(4000); act_gated.len()];
                    for &(o, _) in &eval_frames {
                        let gs = rec.step_observe_with_gate_override(&o, None, None);
                        for (gi, &uid) in act_gated.iter().enumerate() {
                            let gv = gs
                                .iter()
                                .find(|(id, _)| *id == uid)
                                .map_or(1.0, |&(_, g)| g);
                            gate_seqs[gi].push(gv);
                        }
                    }
                    let mut sr = seed * 4111 + 4;
                    for seq in &mut gate_seqs {
                        for i in (1..seq.len()).rev() {
                            let j = (rng_u64(&mut sr) as usize) % (i + 1);
                            seq.swap(i, j);
                        }
                    }
                    let mut fzs = ag.clone();
                    fzs.reset_episode();
                    let mut ok_s = 0usize;
                    let mut ov = Vec::with_capacity(act_gated.len());
                    for (t_idx, &(o, t)) in eval_frames.iter().enumerate() {
                        ov.clear();
                        for (gi, &uid) in act_gated.iter().enumerate() {
                            ov.push((uid, gate_seqs[gi][t_idx]));
                        }
                        let _ = fzs.step_observe_with_gate_override(&o, None, Some(&ov));
                        let a = fzs.query_action().unwrap_or(0);
                        if (perm[a] == 1) == (t > 0.0) {
                            ok_s += 1;
                        }
                    }
                    s_acc = (ok_s as f64) / 4000.0;
                }
            } else {
                u_acc = acc;
            }
        }
        g_sum += g_acc;
        s_sum += s_acc;
        u_sum += u_acc;
        if g_acc >= 0.75 {
            g_pass += 1;
        }
        if seed_dang == 0 {
            dang0 += 1;
        }
        if seed_err < 1e-10 {
            cons_ok += 1;
        }
        if seed_err > max_err {
            max_err = seed_err;
        }
    }

    // D122-4b: E3b XOR Precursor Empty Pool (diagnostic non-gating)
    let mut b_on_sum = 0.0;
    let mut b_off_sum = 0.0;
    let mut b_pass = 0usize;
    let mut b_dang0 = 0usize;
    let mut b_cons_ok = 0usize;
    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let mut s_dang = 0usize;
        let mut s_err = 0.0f64;
        for arm in 0..2 {
            let mut env = seed * 4211 + 1;
            let mut pol = seed * 4211 + 2;
            let perm = permute_actions(2, &mut env);
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.enable_gating = arm == 0;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut tr = rng_sign(&mut env);
            let mut pr = false;
            let gen_b = |r: &mut u64, t: &mut f64, p: &mut bool| -> ([f64; 3], f64) {
                if rng_f64(r) < 0.010 {
                    *t = -*t;
                }
                let y = if *p { *t } else { rng_sign(r) };
                let a = rng_sign(r);
                let nr = rng_f64(r) < 0.14;
                let b = if nr { a } else { -a };
                *p = nr;
                ([a, b, y], *t)
            };
            let (o0, mut ct) = gen_b(&mut env, &mut tr, &mut pr);
            ag.step_observe(&o0, None);
            for _ in 0..24_000 {
                let a = select_eps_uni(&ag, 1.0, 2, &mut pol);
                let r = if (perm[a] == 1) == (ct > 0.0) {
                    1.0
                } else {
                    0.0
                };
                let (no, nt) = gen_b(&mut env, &mut tr, &mut pr);
                ag.step_transition(a, r, &no, false, true);
                ct = nt;
                let d = ag.dangling_ref_count();
                if d > s_dang {
                    s_dang = d;
                }
            }
            s_err = s_err.max(ag.conservation_error());
            let mut er = seed * 4211 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut tr2 = rng_sign(&mut er);
            let mut epr = false;
            let mut ok = 0usize;
            for _ in 0..4000 {
                let (o, t) = gen_b(&mut er, &mut tr2, &mut epr);
                fz.step_observe(&o, None);
                let a = fz.query_action().unwrap_or(0);
                if (perm[a] == 1) == (t > 0.0) {
                    ok += 1;
                }
            }
            let acc = (ok as f64) / 4000.0;
            if arm == 0 {
                b_on_sum += acc;
                if acc >= 0.75 {
                    b_pass += 1;
                }
            } else {
                b_off_sum += acc;
            }
        }
        if s_dang == 0 {
            b_dang0 += 1;
        }
        if s_err < 1e-10 {
            b_cons_ok += 1;
        }
    }

    let n = SEED_COUNT as f64;
    let m_g = g_sum / n;
    let m_s = s_sum / n;
    let m_u = u_sum / n;
    let pass = m_g >= 0.78
        && g_pass >= 18
        && m_g >= m_u + 0.20
        && m_g >= m_s + 0.20
        && dang0 == SEED_COUNT
        && cons_ok == SEED_COUNT;
    println!(
        "D122-4a [E3a Direct Cue Empty Pool]: gated={m_g:.4} (>=0.75: {g_pass}/24) shuf_gate={m_s:.4} ungated={m_u:.4} dang0={dang0}/24 cons_ok={cons_ok}/24 max_err={max_err:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    println!(
        "D122-4b [E3b XOR Precursor Empty Pool Diagnostic]: gated={:.4} (>=0.75: {b_pass}/24) ungated={:.4} dang0={b_dang0}/24 cons_ok={b_cons_ok}/24 => DIAG",
        b_on_sum / n,
        b_off_sum / n
    );
    pass
}

fn run_d122_5() -> bool {
    // D122-5a: Full-trajectory white-noise silence (6,000 steps)
    let mut silent = 0usize;
    let mut dang0 = 0usize;
    let mut cons_ok = 0usize;
    let mut max_c_peak = 0.0f64;
    let mut tot_active_steps = 0u64;
    let mut max_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let mut env = seed * 6007 + 1;
        let mut pol = seed * 6007 + 2;
        let mut wn = UnifiedDynAgent::new(UnifiedDynConfig::new(3, 3, seed));
        wn.step_observe(
            &[rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)],
            None,
        );
        let mut md = 0usize;
        for _ in 0..6_000 {
            let a = select_eps_uni(&wn, 0.2, 3, &mut pol);
            let r = if (rng_u64(&mut env) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            wn.step_transition(
                a,
                r,
                &[rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)],
                false,
                true,
            );
            let d = wn.dangling_ref_count();
            if d > md {
                md = d;
            }
        }
        let st = wn.stats();
        let ce = wn.conservation_error();
        if st.max_c_seen > max_c_peak {
            max_c_peak = st.max_c_seen;
        }
        tot_active_steps += st.active_steps_total;
        if md == 0 {
            dang0 += 1;
        }
        if ce < 1e-10 {
            cons_ok += 1;
        }
        if ce > max_err {
            max_err = ce;
        }
        if st.max_c_seen == 0.0 && st.active_steps_total == 0 && st.ext_injected_total <= 1e-9 {
            silent += 1;
        }
    }

    // D122-5b: Linear Food+Check & World I diagnostics (non-gating)
    let mut fc_def = 0.0;
    let mut fc_a1 = 0.0;
    let mut wi_retain = 0usize;
    let mut wi_pairs = 0usize;
    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        for arm in 0..2 {
            let mut env = seed * 4327 + 1;
            let mut pol = seed * 4327 + 2;
            let perm = permute_actions(3, &mut env);
            let mut cfg = UnifiedDynConfig::new(1, 3, seed);
            cfg.fixed_alpha_one = arm == 1;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut tr = rng_sign(&mut env);
            let mut y = if rng_f64(&mut env) < 0.75 { tr } else { -tr };
            ag.step_observe(&[y], None);
            for _ in 0..16_000 {
                let a = select_eps_uni(&ag, 0.25, 3, &mut pol);
                let r = match perm[a] {
                    0 => {
                        if tr < 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    1 => {
                        if tr > 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => -0.10,
                };
                if rng_f64(&mut env) < 0.03 {
                    tr = -tr;
                }
                y = if perm[a] == 2 {
                    tr
                } else if rng_f64(&mut env) < 0.75 {
                    tr
                } else {
                    -tr
                };
                ag.step_transition(a, r, &[y], false, true);
            }
            let mut er = seed * 4327 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut tr2 = rng_sign(&mut er);
            let mut y2 = if rng_f64(&mut er) < 0.75 { tr2 } else { -tr2 };
            fz.step_observe(&[y2], None);
            let mut rsum = 0.0;
            for _ in 0..3000 {
                let a = fz.query_action().unwrap_or(0);
                let r = match perm[a] {
                    0 => {
                        if tr2 < 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    1 => {
                        if tr2 > 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => -0.10,
                };
                rsum += r;
                if rng_f64(&mut er) < 0.03 {
                    tr2 = -tr2;
                }
                y2 = if perm[a] == 2 {
                    tr2
                } else if rng_f64(&mut er) < 0.75 {
                    tr2
                } else {
                    -tr2
                };
                fz.step_transition(a, 0.0, &[y2], false, false);
            }
            if arm == 0 {
                fc_def += rsum / 3000.0;
            } else {
                fc_a1 += rsum / 3000.0;
            }
        }

        let mut env = seed * 9001 + 1;
        let mut pol = seed * 9001 + 2;
        let mut cfg = UnifiedDynConfig::new(3, 2, seed);
        cfg.observe_outcome = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut hidden = (rng_u64(&mut env) & 1) as usize;
        let mut last_a = 0usize;
        let obs0 = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
        ag.step_observe(&obs0, None);
        for t in 0..4096 {
            let a = if rng_f64(&mut pol) < 0.05 {
                (rng_u64(&mut pol) % 2) as usize
            } else {
                ag.query_action().unwrap_or(0)
            };
            let raw = if hidden == 0 { 0.8 } else { 0.0 };
            let bonus = if a == last_a { 0.2 } else { 0.0 };
            let r = raw + bonus;
            let nobs = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
            if t >= 3584 && (t - 3584) % 64 == 0 {
                let mut f0 = ag.clone();
                let mut f1 = ag.clone();
                let r0 = raw + if last_a == 0 { 0.2 } else { 0.0 };
                let r1 = raw + if last_a == 1 { 0.2 } else { 0.0 };
                f0.step_transition(0, r0, &nobs, false, true);
                f1.step_transition(1, r1, &nobs, false, true);
                let g0 = f0.query_action().unwrap_or(0);
                let g1 = f1.query_action().unwrap_or(0);
                wi_pairs += 1;
                if g0 == 0 && g1 == 1 {
                    wi_retain += 1;
                }
            }
            ag.step_transition(a, r, &nobs, false, true);
            last_a = a;
            if rng_f64(&mut env) < 0.01 {
                hidden ^= 1;
            }
        }
    }

    let n = SEED_COUNT as f64;
    let pass = silent >= 22 && dang0 == SEED_COUNT && cons_ok == SEED_COUNT;
    println!(
        "D122-5a [Full-Trajectory WN Silence, 6k steps]: silent={silent}/24 (max_c_peak={max_c_peak:.3}, active_steps_tot={tot_active_steps}) dang0={dang0}/24 cons_ok={cons_ok}/24 max_err={max_err:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    println!(
        "D122-5b [Linear Frontier Diagnostics]: Food+Check(default={:.4}, fixed_alpha_one={:.4}) WorldI(retain={wi_retain}/{wi_pairs}, {:.1}%) => DIAG",
        fc_def / n,
        fc_a1 / n,
        100.0 * (wi_retain as f64) / (wi_pairs.max(1) as f64)
    );
    pass
}

pub fn run_stage12_2() -> bool {
    println!("=== ISLA v2 Stage 12.2 Confirmatory Suite (24 Unseen Seeds: 30500..=30523) ===");
    let d1a = run_d122_1a();
    let d1b = run_d122_1b();
    let d1 = d1a && d1b;
    let d2 = run_d122_2();
    let d3 = run_d122_3();
    let d4 = run_d122_4();
    let d5 = run_d122_5();
    let passed = [d1, d2, d3, d4, d5].into_iter().filter(|&b| b).count();
    let all = d1 && d2 && d3 && d4 && d5;
    println!(
        "STAGE 12.2 SUMMARY: {passed}/5 passed (D122-1={} D122-2={} D122-3={} D122-4={} D122-5={}) => {}",
        if d1 { "PASS" } else { "FAIL" },
        if d2 { "PASS" } else { "FAIL" },
        if d3 { "PASS" } else { "FAIL" },
        if d4 { "PASS" } else { "FAIL" },
        if d5 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" }
    );
    all
}
