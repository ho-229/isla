//! Stage 12.3 confirmatory suite (`D123-1..D123-5`) on 24 strictly unseen seeds (`30600..=30623`).
//! Matches `docs/SPEC-STAGE12.3.md` Section 4 word-for-word against frozen commit `cae43a0`.

use isla_core::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};

use super::{permute_actions, rng_f64, rng_sign, rng_u64};

const SEED_START: u64 = 30600;
const SEED_COUNT: usize = 24;

fn select_eps_uni(ag: &UnifiedDynAgent, eps: f64, act_dim: usize, pr: &mut u64) -> usize {
    if rng_f64(pr) < eps {
        (rng_u64(pr) as usize) % act_dim
    } else {
        ag.query_action()
            .unwrap_or_else(|| (rng_u64(pr) as usize) % act_dim)
    }
}

struct E3b5Result {
    fz_acc: f64,
    shuf_gate_acc: f64,
    cum_ret: f64,
    ops: u64,
    cap_ok: bool,
    dang0: bool,
    cons_err: f64,
}

fn run_5ch_e3b_arm(
    seed: u64,
    polarity_pos: bool,
    eps: f64,
    enable_s2: bool,
    shuffle_s2: bool,
    nom_cands: usize,
    eval_shuf_gate: bool,
) -> E3b5Result {
    let mut env = seed * 6101 + 1;
    let mut pol = seed * 6101 + 2;
    let ch_perm = permute_actions(5, &mut env);
    let act_perm = permute_actions(2, &mut env);

    let mut cfg = UnifiedDynConfig::new(5, 2, seed);
    cfg.enable_second_order_nomination = enable_s2;
    cfg.shuffle_second_order_time = shuffle_s2;
    cfg.nomination_candidates = nom_cands;
    let mut ag = UnifiedDynAgent::new(cfg);

    let mut tr = rng_sign(&mut env);
    let mut pr = false;
    let gen_5ch = |r: &mut u64, t: &mut f64, p: &mut bool| -> ([f64; 5], f64) {
        if rng_f64(r) < 0.010 {
            *t = -*t;
        }
        let y = if *p { *t } else { rng_sign(r) };
        let a = rng_sign(r);
        let nr = rng_f64(r) < 0.14;
        let b = if nr == polarity_pos { a } else { -a };
        let d1 = rng_sign(r);
        let dr = rng_f64(r) < 0.14;
        let d2 = if dr == polarity_pos { d1 } else { -d1 };
        *p = nr;
        let raw = [a, b, d1, d2, y];
        let mut obs = [0.0; 5];
        for i in 0..5 {
            obs[ch_perm[i]] = raw[i];
        }
        (obs, *t)
    };

    let (o0, mut ct) = gen_5ch(&mut env, &mut tr, &mut pr);
    ag.step_observe(&o0, None);
    let mut cap_ok = ag.active_set_consistent();
    let mut dang0 = ag.dangling_ref_count() == 0;
    let mut r_sum = 0.0;
    for _ in 0..24_000 {
        let a = select_eps_uni(&ag, eps, 2, &mut pol);
        let r = if (act_perm[a] == 1) == (ct > 0.0) {
            1.0
        } else {
            0.0
        };
        r_sum += r;
        let (no, nt) = gen_5ch(&mut env, &mut tr, &mut pr);
        ag.step_transition(a, r, &no, false, true);
        ct = nt;
        if !ag.active_set_consistent() {
            cap_ok = false;
        }
        if ag.dangling_ref_count() != 0 {
            dang0 = false;
        }
    }

    let mut er = seed * 6101 + 3;
    let mut tr2 = rng_sign(&mut er);
    let mut pr2 = false;
    let mut eval_frames = Vec::with_capacity(4000);
    for _ in 0..4000 {
        eval_frames.push(gen_5ch(&mut er, &mut tr2, &mut pr2));
    }

    let mut fz = ag.clone();
    fz.reset_episode();
    let mut ok = 0usize;
    for &(o, t) in &eval_frames {
        fz.step_observe(&o, None);
        let a = fz.query_action().unwrap_or(0);
        if (act_perm[a] == 1) == (t > 0.0) {
            ok += 1;
        }
    }
    let fz_acc = (ok as f64) / 4000.0;

    let shuf_gate_acc = if !eval_shuf_gate {
        0.0
    } else {
        let act_gated: Vec<u64> = ag
            .units()
            .into_iter()
            .filter(|u| u.c > 0.0 && u.l != SignedSrc::ONE)
            .map(|u| u.id)
            .collect();
        if act_gated.is_empty() {
            fz_acc
        } else {
            let mut rec = ag.clone();
            rec.reset_episode();
            let mut gate_seqs: Vec<Vec<f64>> = vec![Vec::with_capacity(4000); act_gated.len()];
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
            let mut sr = seed * 6101 + 4;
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
                if (act_perm[a] == 1) == (t > 0.0) {
                    ok_s += 1;
                }
            }
            (ok_s as f64) / 4000.0
        }
    };

    E3b5Result {
        fz_acc,
        shuf_gate_acc,
        cum_ret: r_sum / 24_000.0,
        ops: ag.stats().nomination_ops_total,
        cap_ok,
        dang0,
        cons_err: ag.conservation_error(),
    }
}

fn run_d123_1() -> bool {
    let mut acc_sum = [0.0; 4];
    let mut sol = [0usize; 4];
    let mut ops_sum = [0u64; 4];
    let mut cap_ok = [0usize; 4];
    let mut dang0 = [0usize; 4];
    let mut cons_ok = [0usize; 4];
    let mut max_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let arms = [
            run_5ch_e3b_arm(seed, true, 1.0, true, false, 16, false),
            run_5ch_e3b_arm(seed, true, 1.0, true, true, 16, false),
            run_5ch_e3b_arm(seed, true, 1.0, false, false, 16, false),
            run_5ch_e3b_arm(seed, true, 1.0, false, false, 96, false),
        ];
        for (i, r) in arms.iter().enumerate() {
            acc_sum[i] += r.fz_acc;
            if r.fz_acc >= 0.75 {
                sol[i] += 1;
            }
            ops_sum[i] += r.ops;
            if r.cap_ok {
                cap_ok[i] += 1;
            }
            if r.dang0 {
                dang0[i] += 1;
            }
            if r.cons_err < 1e-10 {
                cons_ok[i] += 1;
            }
            if r.cons_err > max_err {
                max_err = r.cons_err;
            }
        }
    }

    let n = SEED_COUNT as f64;
    let m0 = acc_sum[0] / n;
    let m1 = acc_sum[1] / n;
    let m2 = acc_sum[2] / n;
    let m3 = acc_sum[3] / n;
    let ops_ratio = (ops_sum[1] as f64) / (ops_sum[0].max(1) as f64);
    let inv_ok = cap_ok.iter().all(|&c| c == SEED_COUNT)
        && dang0.iter().all(|&c| c == SEED_COUNT)
        && cons_ok.iter().all(|&c| c == SEED_COUNT);
    let pass = m0 >= 0.72
        && sol[0] >= 14
        && m0 >= m1 + 0.15
        && m0 >= m2 + 0.18
        && m0 >= m3 + 0.18
        && (0.85..=1.15).contains(&ops_ratio)
        && inv_ok;
    println!(
        "D123-1 [5ch Shuffled E3b (+pol, NO template)]: def={m0:.4} [sol={}/24, ops={:.1}M] shuf_t={m1:.4} [sol={}/24, ops={:.1}M, ratio={ops_ratio:.3}x] s1_def={m2:.4} [sol={}/24, ops={:.1}M] s1_hi={m3:.4} [sol={}/24, ops={:.1}M] cap={cap_ok:?} dang0={dang0:?} cons={cons_ok:?} max_err={max_err:.2e} => {}",
        sol[0],
        (ops_sum[0] as f64) / (n * 1e6),
        sol[1],
        (ops_sum[1] as f64) / (n * 1e6),
        sol[2],
        (ops_sum[2] as f64) / (n * 1e6),
        sol[3],
        (ops_sum[3] as f64) / (n * 1e6),
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d123_2() -> bool {
    let mut def_sum = 0.0;
    let mut shuf_t_sum = 0.0;
    let mut shuf_g_sum = 0.0;
    let mut sol_def = 0usize;
    let mut cap_ok = 0usize;
    let mut dang0 = 0usize;
    let mut cons_ok = 0usize;
    let mut max_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let r0 = run_5ch_e3b_arm(seed, false, 1.0, true, false, 16, true);
        let r1 = run_5ch_e3b_arm(seed, false, 1.0, true, true, 16, false);
        def_sum += r0.fz_acc;
        shuf_g_sum += r0.shuf_gate_acc;
        shuf_t_sum += r1.fz_acc;
        if r0.fz_acc >= 0.75 {
            sol_def += 1;
        }
        if r0.cap_ok && r1.cap_ok {
            cap_ok += 1;
        }
        if r0.dang0 && r1.dang0 {
            dang0 += 1;
        }
        let ce = r0.cons_err.max(r1.cons_err);
        if ce < 1e-10 {
            cons_ok += 1;
        }
        if ce > max_err {
            max_err = ce;
        }
    }

    let n = SEED_COUNT as f64;
    let m_def = def_sum / n;
    let m_st = shuf_t_sum / n;
    let m_sg = shuf_g_sum / n;
    let pass = m_def >= 0.72
        && sol_def >= 14
        && m_def >= m_st + 0.15
        && m_def >= m_sg + 0.15
        && cap_ok == SEED_COUNT
        && dang0 == SEED_COUNT
        && cons_ok == SEED_COUNT;
    println!(
        "D123-2 [Reversed-Pol 5ch E3b (-pol, NO template)]: def={m_def:.4} [sol={sol_def}/24] shuf_t={m_st:.4} shuf_gate={m_sg:.4} cap={cap_ok}/24 dang0={dang0}/24 cons={cons_ok}/24 max_err={max_err:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d123_3() -> bool {
    let mut cum_sum = [0.0; 3];
    let mut fz_sum = [0.0; 3];
    let mut beat_shuf = 0usize;
    let mut cap_ok = [0usize; 3];
    let mut dang0 = [0usize; 3];
    let mut cons_ok = [0usize; 3];
    let mut max_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let arms = [
            run_5ch_e3b_arm(seed, true, 0.15, true, false, 16, false),
            run_5ch_e3b_arm(seed, true, 0.15, true, true, 16, false),
            run_5ch_e3b_arm(seed, true, 0.15, false, false, 16, false),
        ];
        if arms[0].cum_ret > arms[1].cum_ret {
            beat_shuf += 1;
        }
        for (i, r) in arms.iter().enumerate() {
            cum_sum[i] += r.cum_ret;
            fz_sum[i] += r.fz_acc;
            if r.cap_ok {
                cap_ok[i] += 1;
            }
            if r.dang0 {
                dang0[i] += 1;
            }
            if r.cons_err < 1e-10 {
                cons_ok[i] += 1;
            }
            if r.cons_err > max_err {
                max_err = r.cons_err;
            }
        }
    }

    let n = SEED_COUNT as f64;
    let c0 = cum_sum[0] / n;
    let c1 = cum_sum[1] / n;
    let c2 = cum_sum[2] / n;
    let f0 = fz_sum[0] / n;
    let inv_ok = cap_ok.iter().all(|&c| c == SEED_COUNT)
        && dang0.iter().all(|&c| c == SEED_COUNT)
        && cons_ok.iter().all(|&c| c == SEED_COUNT);
    let pass =
        c0 >= 0.68 && c0 >= c1 + 0.08 && c0 >= c2 + 0.08 && beat_shuf >= 16 && f0 >= 0.72 && inv_ok;
    println!(
        "D123-3 [P3 Closed-Loop 5ch E3b Cumulative Return (eps=0.15, 0..24k)]: def={c0:.4} (fz={f0:.4}) shuf_t={c1:.4} (fz={:.4}) s1_only={c2:.4} (fz={:.4}) beat_shuf={beat_shuf}/24 cap={cap_ok:?} dang0={dang0:?} cons={cons_ok:?} max_err={max_err:.2e} => {}",
        fz_sum[1] / n,
        fz_sum[2] / n,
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

fn run_d123_4() -> bool {
    // D123-4a: 4-bit abcd empty pool (Default vs Shuf-Res vs Trophic-OFF)
    let mut ab_sum = [0.0; 3];
    let mut ab_sol = [0usize; 3];
    let mut ab_zcf = 0usize;
    let mut ab_cap = [0usize; 3];
    let mut ab_dang = [0usize; 3];
    let mut ab_cons = [0usize; 3];
    let mut ab_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        for (arm, (shuf_res, trophic)) in [(false, true), (true, true), (false, false)]
            .into_iter()
            .enumerate()
        {
            let mut env = seed * 7001 + 1;
            let mut pol = seed * 7001 + 2;
            let perm = permute_actions(2, &mut env);
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.shuffle_nomination_residual = shuf_res;
            cfg.enable_trophic_credit = trophic;
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut cur = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_observe(&cur, None);
            let mut cok = ag.active_set_consistent();
            let mut d0 = ag.dangling_ref_count() == 0;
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
                if !ag.active_set_consistent() {
                    cok = false;
                }
                if ag.dangling_ref_count() != 0 {
                    d0 = false;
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
            let acc = (ok as f64) / 2000.0;
            ab_sum[arm] += acc;
            if acc >= 0.90 {
                ab_sol[arm] += 1;
            }
            if arm == 0
                && ag
                    .units()
                    .iter()
                    .any(|u| u.c == 0.0 && u.trophic_in_total > 1.0)
            {
                ab_zcf += 1;
            }
            if cok {
                ab_cap[arm] += 1;
            }
            if d0 {
                ab_dang[arm] += 1;
            }
            let ce = ag.conservation_error();
            if ce < 1e-10 {
                ab_cons[arm] += 1;
            }
            if ce > ab_err {
                ab_err = ce;
            }
        }
    }

    // D123-4b: Same-UnitId Dormant Re-Awakening (ON vs OFF)
    let mut p2_zero = [0usize; 2];
    let mut p3_600 = [0.0; 2];
    let mut p3_2k = [0.0; 2];
    let mut same_id = [0usize; 2];
    let mut dm_cap = [0usize; 2];
    let mut dm_dang = [0usize; 2];
    let mut dm_cons = [0usize; 2];
    let mut dm_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        for (arm, retain) in [(0, true), (1, false)] {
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
            let mut cok = ag.active_set_consistent();
            let mut d0 = ag.dangling_ref_count() == 0;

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
                if !ag.active_set_consistent() {
                    cok = false;
                }
                if ag.dangling_ref_count() != 0 {
                    d0 = false;
                }
            }
            let a1 = eval_e2_uni(&ag, &perm, seed * 3331 + 3);
            let p1_ids: Vec<u64> = ag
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
                if !ag.active_set_consistent() {
                    cok = false;
                }
                if ag.dangling_ref_count() != 0 {
                    d0 = false;
                }
            }
            let p2c = ag.stats().max_c_now;
            let surv: Vec<u64> = ag
                .units()
                .into_iter()
                .filter(|u| p1_ids.contains(&u.id))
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
                if !ag.active_set_consistent() {
                    cok = false;
                }
                if ag.dangling_ref_count() != 0 {
                    d0 = false;
                }
                if t == 599 {
                    a3_600 = eval_e2_uni(&ag, &perm, seed * 3331 + 4);
                }
            }
            let a3_2k = eval_e2_uni(&ag, &perm, seed * 3331 + 5);
            let rew = ag
                .units()
                .into_iter()
                .filter(|u| u.c > 0.0 && surv.contains(&u.id))
                .count();
            if p2c == 0.0 {
                p2_zero[arm] += 1;
            }
            p3_600[arm] += a3_600;
            p3_2k[arm] += a3_2k;
            if a1 >= 0.90 && p2c == 0.0 && a3_2k >= 0.90 && rew >= 1 {
                same_id[arm] += 1;
            }
            if cok {
                dm_cap[arm] += 1;
            }
            if d0 {
                dm_dang[arm] += 1;
            }
            let ce = ag.conservation_error();
            if ce < 1e-10 {
                dm_cons[arm] += 1;
            }
            if ce > dm_err {
                dm_err = ce;
            }
        }
    }

    let n = SEED_COUNT as f64;
    let m_ab = ab_sum[0] / n;
    let m_sr = ab_sum[1] / n;
    let m_off = ab_sum[2] / n;
    let pass_4a = m_ab >= 0.85
        && ab_sol[0] >= 16
        && ab_zcf >= 18
        && m_ab >= m_sr + 0.20
        && m_ab >= m_off + 0.10
        && ab_cap.iter().all(|&c| c == SEED_COUNT)
        && ab_dang.iter().all(|&c| c == SEED_COUNT)
        && ab_cons.iter().all(|&c| c == SEED_COUNT);
    let pass_4b = p2_zero[0] >= 22
        && same_id[0] >= 15
        && same_id[0] >= same_id[1] + 10
        && dm_cap.iter().all(|&c| c == SEED_COUNT)
        && dm_dang.iter().all(|&c| c == SEED_COUNT)
        && dm_cons.iter().all(|&c| c == SEED_COUNT);
    println!(
        "D123-4a [4-Bit abcd Neg-Transfer]: def={m_ab:.4} [sol={}/24, zcf={ab_zcf}/24] shuf_res={m_sr:.4} [sol={}/24] off={m_off:.4} [sol={}/24] cap={ab_cap:?} dang0={ab_dang:?} cons={ab_cons:?} max_err={ab_err:.2e} => {}",
        ab_sol[0],
        ab_sol[1],
        ab_sol[2],
        if pass_4a { "PASS" } else { "FAIL" }
    );
    println!(
        "D123-4b [Same-UnitId Dormant Neg-Transfer]: ON(p2_zero={}/24, p3_600={:.4}, p3_2k={:.4}, same_id={}/24) OFF(p2_zero={}/24, p3_600={:.4}, p3_2k={:.4}, same_id={}/24) cap={dm_cap:?} dang0={dm_dang:?} cons={dm_cons:?} max_err={dm_err:.2e} => {}",
        p2_zero[0],
        p3_600[0] / n,
        p3_2k[0] / n,
        same_id[0],
        p2_zero[1],
        p3_600[1] / n,
        p3_2k[1] / n,
        same_id[1],
        if pass_4b { "PASS" } else { "FAIL" }
    );
    pass_4a && pass_4b
}

fn run_d123_5() -> bool {
    // D123-5a: 5-channel full-trajectory white-noise silence (6,000 steps)
    let mut wn_silent = 0usize;
    let mut wn_cap = 0usize;
    let mut wn_dang = 0usize;
    let mut wn_cons = 0usize;
    let mut wn_peak = 0.0f64;
    let mut wn_act_steps = 0u64;
    let mut wn_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let mut env = seed * 6007 + 1;
        let mut pol = seed * 6007 + 2;
        let mut wn = UnifiedDynAgent::new(UnifiedDynConfig::new(5, 3, seed));
        let rand5 = |r: &mut u64| {
            [
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
            ]
        };
        let o0 = rand5(&mut env);
        wn.step_observe(&o0, None);
        let mut cok = wn.active_set_consistent();
        let mut d0 = wn.dangling_ref_count() == 0;
        for _ in 0..6_000 {
            let a = select_eps_uni(&wn, 0.2, 3, &mut pol);
            let r = if (rng_u64(&mut env) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            let no = rand5(&mut env);
            wn.step_transition(a, r, &no, false, true);
            if !wn.active_set_consistent() {
                cok = false;
            }
            if wn.dangling_ref_count() != 0 {
                d0 = false;
            }
        }
        let st = wn.stats();
        let ce = wn.conservation_error();
        if st.max_c_seen > wn_peak {
            wn_peak = st.max_c_seen;
        }
        wn_act_steps += st.active_steps_total;
        if cok {
            wn_cap += 1;
        }
        if d0 {
            wn_dang += 1;
        }
        if ce < 1e-10 {
            wn_cons += 1;
        }
        if ce > wn_err {
            wn_err = ce;
        }
        if st.max_c_seen == 0.0 && st.active_steps_total == 0 && st.ext_injected_total <= 1e-9 {
            wn_silent += 1;
        }
    }

    // D123-5b: P0 Active-Set Cap Stress across 24 seeds (cap=2, 3 additive signals)
    let mut p0_cap = 0usize;
    let mut p0_hit = 0usize;
    let mut p0_dang = 0usize;
    let mut p0_cons = 0usize;
    let mut p0_err = 0.0f64;

    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        let mut cfg = UnifiedDynConfig::new(3, 2, seed);
        cfg.max_active_units = 2;
        cfg.max_units = 24;
        let mut ag = UnifiedDynAgent::new(cfg);
        for ch in 0..3 {
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(ch), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
        }
        let mut env = seed * 8111 + 1;
        let mut pol = seed * 8111 + 2;
        let mut obs = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
        ag.step_observe(&obs, None);
        let mut cok = ag.active_set_consistent();
        let mut d0 = ag.dangling_ref_count() == 0;
        let mut hit = false;
        for _ in 0..4_000 {
            let a = select_eps_uni(&ag, 0.25, 2, &mut pol);
            let sum = (obs[0] + obs[1] + obs[2]) / 6.0;
            let r = 0.5 + if a == 1 { sum } else { -sum };
            obs = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_transition(a, r, &obs, false, true);
            if !ag.active_set_consistent() || ag.stats().active_unit_count > 2 {
                cok = false;
            }
            if ag.dangling_ref_count() != 0 {
                d0 = false;
            }
            if ag.stats().active_unit_count == 2 {
                hit = true;
            }
        }
        let ce = ag.conservation_error();
        if cok {
            p0_cap += 1;
        }
        if hit {
            p0_hit += 1;
        }
        if d0 {
            p0_dang += 1;
        }
        if ce < 1e-10 {
            p0_cons += 1;
        }
        if ce > p0_err {
            p0_err = ce;
        }
    }

    // D123-5c: Strictly RNG-aligned Food+Check attribution (diagnostic non-gating)
    let mut fc_def = 0.0;
    let mut fc_nc = 0.0;
    let mut fc_a1 = 0.0;
    let mut fc_chk = 0usize;
    for s in 0..SEED_COUNT {
        let seed = SEED_START + (s as u64);
        for arm in 0..2 {
            let mut env = seed * 4327 + 1;
            let mut pol = seed * 4327 + 2;
            let act_perm = permute_actions(3, &mut env);
            let mut cfg = UnifiedDynConfig::new(1, 3, seed);
            cfg.fixed_alpha_one = arm == 1;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut tr = rng_sign(&mut env);
            let mut y = if rng_f64(&mut env) < 0.75 { tr } else { -tr };
            ag.step_observe(&[y], None);
            for _ in 0..16_000 {
                let a = select_eps_uni(&ag, 0.25, 3, &mut pol);
                let logical = act_perm[a];
                let r = match logical {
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
                let noisy_y = if rng_f64(&mut env) < 0.75 { tr } else { -tr };
                y = if logical == 2 { tr } else { noisy_y };
                ag.step_transition(a, r, &[y], false, true);
            }
            let eval_fn = |forbid_check: bool| -> (f64, usize) {
                let mut er = seed * 4327 + 3;
                let mut fz = ag.clone();
                fz.reset_episode();
                let mut tr2 = rng_sign(&mut er);
                let mut y2 = if rng_f64(&mut er) < 0.75 { tr2 } else { -tr2 };
                fz.step_observe(&[y2], None);
                let mut rsum = 0.0;
                let mut chk = 0usize;
                for _ in 0..3000 {
                    let a = if forbid_check {
                        let qs = fz.query_q_values();
                        let mut best_a = 0;
                        let mut best_q = f64::NEG_INFINITY;
                        for (ai, &q) in qs.iter().enumerate() {
                            if act_perm[ai] != 2 && q > best_q {
                                best_q = q;
                                best_a = ai;
                            }
                        }
                        best_a
                    } else {
                        fz.query_action().unwrap_or(0)
                    };
                    let logical = act_perm[a];
                    if logical == 2 {
                        chk += 1;
                    }
                    let r = match logical {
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
                    let noisy_y = if rng_f64(&mut er) < 0.75 { tr2 } else { -tr2 };
                    y2 = if logical == 2 { tr2 } else { noisy_y };
                    fz.step_transition(a, 0.0, &[y2], false, false);
                }
                (rsum / 3000.0, chk)
            };
            if arm == 0 {
                let (r0, c0) = eval_fn(false);
                let (r_nc, _) = eval_fn(true);
                fc_def += r0;
                fc_nc += r_nc;
                fc_chk += c0;
            } else {
                let (r1, _) = eval_fn(false);
                fc_a1 += r1;
            }
        }
    }

    let n = SEED_COUNT as f64;
    let pass_5a =
        wn_silent >= 22 && wn_cap == SEED_COUNT && wn_dang == SEED_COUNT && wn_cons == SEED_COUNT;
    let pass_5b = p0_cap == SEED_COUNT
        && p0_hit == SEED_COUNT
        && p0_dang == SEED_COUNT
        && p0_cons == SEED_COUNT;
    println!(
        "D123-5a [5ch Full-Traj WN Silence, 6k steps]: silent={wn_silent}/24 (max_c_peak={wn_peak:.3}, act_steps={wn_act_steps}) cap={wn_cap}/24 dang0={wn_dang}/24 cons={wn_cons}/24 max_err={wn_err:.2e} => {}",
        if pass_5a { "PASS" } else { "FAIL" }
    );
    println!(
        "D123-5b [P0 Active-Set Cap Stress (cap=2)]: cap_ok={p0_cap}/24 hit_cap={p0_hit}/24 dang0={p0_dang}/24 cons={p0_cons}/24 max_err={p0_err:.2e} => {}",
        if pass_5b { "PASS" } else { "FAIL" }
    );
    println!(
        "D123-5c [Aligned-RNG Food+Check Attribution Diagnostic]: default={:.4} (chk_rate={:.4}) no_check={:.4} fixed_alpha_one={:.4} => DIAG",
        fc_def / n,
        (fc_chk as f64) / (n * 3000.0),
        fc_nc / n,
        fc_a1 / n
    );
    pass_5a && pass_5b
}

pub fn run_stage12_3() -> bool {
    println!("=== ISLA v2 Stage 12.3 Confirmatory Suite (24 Unseen Seeds: 30600..=30623) ===");
    let d1 = run_d123_1();
    let d2 = run_d123_2();
    let d3 = run_d123_3();
    let d4 = run_d123_4();
    let d5 = run_d123_5();
    let passed = [d1, d2, d3, d4, d5].into_iter().filter(|&b| b).count();
    let all = d1 && d2 && d3 && d4 && d5;
    println!(
        "STAGE 12.3 SUMMARY: {passed}/5 passed (D123-1={} D123-2={} D123-3={} D123-4={} D123-5={}) => {}",
        if d1 { "PASS" } else { "FAIL" },
        if d2 { "PASS" } else { "FAIL" },
        if d3 { "PASS" } else { "FAIL" },
        if d4 { "PASS" } else { "FAIL" },
        if d5 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" }
    );
    all
}
