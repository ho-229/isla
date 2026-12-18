//! Stage 12.5 confirmatory suite (`D125-1..D125-5`) on 24 strictly unseen seeds (`30800..=30823`).
//! Matches `docs/SPEC-STAGE12.5.md` Section 4 word-for-word against frozen commit `7ea68f1`.

use isla_core::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};

use super::{permute_actions, rng_f64, rng_sign, rng_u64};

const SEED_START: u64 = 30800;
const SEED_COUNT: usize = 24;

fn sample_from_probs(probs: &[f64], pr: &mut u64) -> usize {
    let u = rng_f64(pr);
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

fn perm_obs4(raw: [f64; 4], ch_perm: &[usize]) -> [f64; 4] {
    let mut obs = [0.0; 4];
    for i in 0..4 {
        obs[ch_perm[i]] = raw[i];
    }
    obs
}

fn find_inactive_b_ids(
    ag: &UnifiedDynAgent,
    ch_perm: &[usize],
    eval_seed: u64,
    steps: usize,
) -> Vec<u64> {
    let mut er = eval_seed;
    let mut fz = ag.clone();
    fz.reset_episode();
    let uids: Vec<u64> = fz
        .units()
        .into_iter()
        .filter(|u| u.c == 0.0)
        .map(|u| u.id)
        .collect();
    if uids.is_empty() {
        return Vec::new();
    }
    let mut sb = vec![0.0; uids.len()];
    let mut su = vec![0.0; uids.len()];
    let mut raw = [
        rng_sign(&mut er),
        rng_sign(&mut er),
        rng_sign(&mut er),
        rng_sign(&mut er),
    ];
    fz.step_observe(&perm_obs4(raw, ch_perm), None);
    for _ in 0..steps {
        let bv = raw[0] * raw[1];
        for (i, &id) in uids.iter().enumerate() {
            let v = fz.unit_state(id).unwrap_or(0.0);
            sb[i] += v * bv;
            su[i] += v * v;
        }
        raw = [
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
        ];
        fz.step_transition(0, 0.0, &perm_obs4(raw, ch_perm), false, false);
    }
    let nf = steps as f64;
    uids.into_iter()
        .enumerate()
        .filter(|&(i, _)| {
            let d = (su[i] * nf).sqrt();
            d > 1e-6 && (sb[i] / d).abs() >= 0.90
        })
        .map(|(_, id)| id)
        .collect()
}

fn eval_4ch_target(
    ag: &UnifiedDynAgent,
    ch_perm: &[usize],
    act_perm: &[usize],
    eval_seed: u64,
    steps: usize,
    mode: u8, // 0 => D, 1 => B, 2 => B*D
) -> f64 {
    let mut er = eval_seed;
    let mut fz = ag.clone();
    fz.reset_episode();
    let mut raw = [
        rng_sign(&mut er),
        rng_sign(&mut er),
        rng_sign(&mut er),
        rng_sign(&mut er),
    ];
    fz.step_observe(&perm_obs4(raw, ch_perm), None);
    let mut ok = 0usize;
    for _ in 0..steps {
        let a = fz.query_action().unwrap_or(0);
        let tgt = match mode {
            0 => raw[2] * raw[3],
            1 => raw[0] * raw[1],
            _ => raw[0] * raw[1] * raw[2] * raw[3],
        };
        if (act_perm[a] == 1) == (tgt > 0.0) {
            ok += 1;
        }
        raw = [
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
            rng_sign(&mut er),
        ];
        fz.step_transition(a, 0.0, &perm_obs4(raw, ch_perm), false, false);
    }
    (ok as f64) / (steps as f64)
}

fn run_d125_1() -> bool {
    // D125-1a: Non-vacuous Harvest/Famine + 60/40 trap + 3-action (0.97, 0.015, 0.015) filter.
    let mut hf_true_on = 0u64;
    let mut hf_true_off = 0u64;
    let mut hf_blk_ok = 0usize;
    let mut hf_corrupt_pos = 0usize;
    let mut trap_bad = 0usize;
    let mut trap_acc = 0.0;
    let mut act3_zero = 0usize;
    let mut inv_1a = 0usize;
    let mut max_cons_1a = 0.0f64;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut s_inv = true;

        // 1. Non-vacuous Harvest/Famine
        let mut s_blk_ok = true;
        for (arm, corrupt, bg_on) in [(0, false, true), (1, false, false), (2, true, false)] {
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            cfg.enable_predictive_baseline = bg_on;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u_inc = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_cand = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut env = seed * 1009 + 1;
            let mut pol = seed * 1009 + 2;
            let mut x = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_observe(&x, None);
            for _ in 0..1_500 {
                let probs = [0.5, 0.5];
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.25 * a_sign * x[1];
                x = [rng_sign(&mut env), rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            }
            let sw0 = ag.stats().swaps_total;
            let mut harvest = (rng_u64(&mut env) & 1) == 0;
            let mut z = rng_sign(&mut env);
            let mut w = rng_sign(&mut env);
            ag.step_observe(&[if harvest { 1.0 } else { -1.0 }, z, w], None);
            for _ in 0..5_000 {
                let cand_a = usize::from(w > 0.0);
                let p_cand = if harvest { 0.9 } else { 0.1 };
                let true_probs = if cand_a == 0 {
                    [p_cand, 1.0 - p_cand]
                } else {
                    [1.0 - p_cand, p_cand]
                };
                let a = sample_from_probs(&true_probs, &mut pol);
                let reported = if corrupt { [0.5, 0.5] } else { true_probs };
                let r = if harvest { 0.80 } else { 0.20 } + 0.15 * z;
                harvest = (rng_u64(&mut env) & 1) == 0;
                z = rng_sign(&mut env);
                w = rng_sign(&mut env);
                ag.step_transition_with_policy(
                    a,
                    Some(&reported),
                    r,
                    &[if harvest { 1.0 } else { -1.0 }, z, w],
                    false,
                    true,
                );
                if !ag.active_set_consistent() {
                    s_inv = false;
                }
            }
            let ce = ag.conservation_error();
            max_cons_1a = max_cons_1a.max(ce);
            if ce >= 1e-12 {
                s_inv = false;
            }
            let sw = ag.stats().swaps_total - sw0;
            let u_info = ag.units().into_iter().find(|u| u.id == u_cand).unwrap();
            if arm == 0 {
                hf_true_on += sw;
                if u_info.swap_cand_blocks.min(u_info.swap_inc_blocks) < 8 {
                    s_blk_ok = false;
                }
            } else if arm == 1 {
                hf_true_off += sw;
                if u_info.swap_cand_blocks.min(u_info.swap_inc_blocks) < 8 {
                    s_blk_ok = false;
                }
            } else if u_info.swap_gain_mean >= 0.05 || sw > 0 {
                hf_corrupt_pos += 1;
            }
        }
        if s_blk_ok {
            hf_blk_ok += 1;
        }

        // 2. 60%/40% Replacement Trap
        {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let uj = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let ui = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut env = seed * 2011 + 1;
            let mut pol = seed * 2011 + 2;
            let gen_ctx = |r: &mut u64| -> ([f64; 2], f64) {
                let sg = rng_sign(r);
                if rng_f64(r) < 0.60 {
                    ([1.0 * sg, -0.5 * sg], sg)
                } else {
                    ([-0.5 * sg, 1.0 * sg], sg)
                }
            };
            let (o0, mut cur_s) = gen_ctx(&mut env);
            ag.step_observe(&o0, None);
            for _ in 0..12_000 {
                let (probs, _) = ag.query_action_policy(1.0);
                let a = sample_from_probs(&probs, &mut pol);
                let r = if (a == 1) == (cur_s > 0.0) { 1.0 } else { 0.0 };
                let (no, ns) = gen_ctx(&mut env);
                ag.step_transition_with_policy(a, Some(&probs), r, &no, false, true);
                cur_s = ns;
                if !ag.active_set_consistent() {
                    s_inv = false;
                }
            }
            let j_act = ag.units().into_iter().any(|u| u.id == uj && u.c > 0.0);
            let i_act = ag.units().into_iter().any(|u| u.id == ui && u.c > 0.0);
            if i_act && !j_act {
                trap_bad += 1;
            }
            let ce = ag.conservation_error();
            max_cons_1a = max_cons_1a.max(ce);
            if ce >= 1e-12 {
                s_inv = false;
            }
            let mut er = seed * 2011 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut ok = 0usize;
            for _ in 0..2000 {
                let (o, sg) = gen_ctx(&mut er);
                fz.step_observe(&o, None);
                if (fz.query_action().unwrap_or(0) == 1) == (sg > 0.0) {
                    ok += 1;
                }
            }
            trap_acc += (ok as f64) / 2000.0;
        }

        // 3. 3-action (0.97, 0.015, 0.015) full-policy positivity
        {
            let mut cfg = UnifiedDynConfig::new(2, 3, seed);
            cfg.enable_evolution = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let mut env = seed * 131 + 1;
            let mut pol = seed * 131 + 2;
            let probs = [0.97, 0.015, 0.015];
            ag.step_observe(&[1.0, -1.0], None);
            for _ in 0..4_000 {
                let a = sample_from_probs(&probs, &mut pol);
                let x = [rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_transition_with_policy(a, Some(&probs), 0.5, &x, false, true);
            }
            let st = ag.stats();
            if st.ext_act_surplus_ema == 0.0 && st.swaps_total == 0 {
                act3_zero += 1;
            }
            let ce = ag.conservation_error();
            max_cons_1a = max_cons_1a.max(ce);
            if ce >= 1e-12 {
                s_inv = false;
            }
        }

        if s_inv {
            inv_1a += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    let trap_m = trap_acc / nf;
    let pass_1a = hf_true_on == 0
        && hf_true_off == 0
        && hf_blk_ok == SEED_COUNT
        && hf_corrupt_pos >= 20
        && trap_bad == 0
        && trap_m >= 0.58
        && act3_zero == SEED_COUNT
        && inv_1a == SEED_COUNT;

    // D125-1b: Tight active-cone mastery_silence + 9-channel obs_cursor symmetry.
    let mut cone_ok = 0usize;
    let mut ret9 = [0.0; 3];
    let y_pos = [2usize, 4usize, 8usize];
    let mut inv_1b = 0usize;
    let mut max_cons_1b = 0.0f64;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut s_inv = true;

        // 1. Tight active-cone mastery_silence
        {
            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.enable_evolution = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_anc = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_act = ag.add_unit(
                SignedSrc::new(Src::Unit(u_anc), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let u_dorm = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::new(Src::Obs(3), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut env = seed * 997 + 1;
            let mut pol = seed * 997 + 2;
            let mut x = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_observe(&x, None);
            for _ in 0..2_000 {
                let probs = [0.5, 0.5];
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.20 * a_sign * (x[0] * x[1]) + 0.25 * (x[2] * x[3]);
                x = [
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                ];
                ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            }
            let mut e_act_mid = 0.0;
            let mut e_anc_mid = 0.0;
            for step in 0..6_000 {
                let (probs, _) = ag.query_action_policy(0.0);
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.20 * a_sign * (x[0] * x[1]);
                x = [
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                ];
                ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
                if step == 1_000 {
                    let us = ag.units();
                    e_act_mid = us.iter().find(|u| u.id == u_act).unwrap().energy;
                    e_anc_mid = us.iter().find(|u| u.id == u_anc).unwrap().energy;
                }
            }
            let us = ag.units();
            let e_act = us.iter().find(|u| u.id == u_act).unwrap().energy;
            let e_anc = us.iter().find(|u| u.id == u_anc).unwrap().energy;
            let e_dorm = us.iter().find(|u| u.id == u_dorm).unwrap().energy;
            if (e_act - e_act_mid).abs() < 1e-6 && (e_anc - e_anc_mid).abs() < 1e-6 && e_dorm < 0.05
            {
                cone_ok += 1;
            }
            let ce = ag.conservation_error();
            max_cons_1b = max_cons_1b.max(ce);
            if ce >= 1e-12 {
                s_inv = false;
            }
        }

        // 2. 9-channel E3b symmetry (y@ch2, y@ch4 [former blind spot], y@ch8)
        for (arm, &yi) in y_pos.iter().enumerate() {
            let mut env = seed * 7109 + 1;
            let mut pol = seed * 7109 + 2;
            let mut ag = UnifiedDynAgent::new(UnifiedDynConfig::new(9, 2, seed));
            let mut tr = rng_sign(&mut env);
            let mut pr = false;
            let gen9 = |r: &mut u64, t: &mut f64, p: &mut bool| -> ([f64; 9], f64) {
                if rng_f64(r) < 0.010 {
                    *t = -*t;
                }
                let y = if *p { *t } else { rng_sign(r) };
                let a = rng_sign(r);
                let nr = rng_f64(r) < 0.14;
                let b = if nr { a } else { -a };
                let mut obs = [0.0; 9];
                obs[0] = a;
                obs[1] = b;
                for item in obs.iter_mut().skip(2) {
                    *item = rng_sign(r);
                }
                obs[yi] = y;
                *p = nr;
                (obs, *t)
            };
            let (o0, mut ct) = gen9(&mut env, &mut tr, &mut pr);
            ag.step_observe(&o0, None);
            let mut rsum = 0.0;
            for _ in 0..24_000 {
                let (probs, _) = ag.query_action_policy(0.15);
                let a = sample_from_probs(&probs, &mut pol);
                let r = if (a == 1) == (ct > 0.0) { 1.0 } else { 0.0 };
                rsum += r;
                let (no, nt) = gen9(&mut env, &mut tr, &mut pr);
                ag.step_transition_with_policy(a, Some(&probs), r, &no, false, true);
                ct = nt;
                if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                    s_inv = false;
                }
            }
            let ce = ag.conservation_error();
            max_cons_1b = max_cons_1b.max(ce);
            if ce >= 1e-12 {
                s_inv = false;
            }
            ret9[arm] += rsum / 24_000.0;
        }
        if s_inv {
            inv_1b += 1;
        }
    }
    for r in &mut ret9 {
        *r /= nf;
    }
    let gap9 = (ret9[0] - ret9[1])
        .abs()
        .max((ret9[1] - ret9[2]).abs())
        .max((ret9[0] - ret9[2]).abs());
    let pass_1b = cone_ok == SEED_COUNT
        && ret9[0] >= 0.68
        && ret9[1] >= 0.68
        && ret9[2] >= 0.68
        && gap9 <= 0.06
        && inv_1b == SEED_COUNT;

    println!(
        "  D125-1a (HF/60-40/3-act): HF_true=({hf_true_on},{hf_true_off}) blk_ok={hf_blk_ok}/24 corrupt_pos={hf_corrupt_pos}/24 | 60/40_bad={trap_bad}/24 acc={trap_m:.4} | 3act_zero={act3_zero}/24 | inv={inv_1a}/24 max_cons={max_cons_1a:.2e} => {}",
        if pass_1a { "PASS" } else { "FAIL" }
    );
    println!(
        "  D125-1b (active-cone & 9ch obs_cursor): cone_ok={cone_ok}/24 | 9ch E3b ch2={:.4} ch4={:.4} ch8={:.4} (gap={gap9:.4}) | inv={inv_1b}/24 max_cons={max_cons_1b:.2e} => {}",
        ret9[0],
        ret9[1],
        ret9[2],
        if pass_1b { "PASS" } else { "FAIL" }
    );
    pass_1a && pass_1b
}

fn run_d125_2() -> bool {
    // 689318 closed-loop eps=5% stability & cap=1 conflict across 3 paired arms.
    let mut reached = [0usize; 3];
    let mut dropped = [0usize; 3];
    let mut final_ok = [0usize; 3];
    let mut mean_acc = [0.0; 3];
    let mut bg_gt0 = 0usize;
    let mut inv_ok = 0usize;
    let mut max_cons = 0.0f64;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut s_inv = true;
        for (arm, act_val, bg_on) in [(0, true, true), (1, true, false), (2, false, false)] {
            let mut env = seed * 3109 + 1;
            let mut pol = seed * 3109 + 2;
            let ch_perm = permute_actions(4, &mut env);
            let act_perm = permute_actions(2, &mut env);

            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.max_active_units = 1;
            cfg.enable_action_value = act_val;
            cfg.enable_predictive_baseline = bg_on;
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut raw = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_observe(&perm_obs4(raw, &ch_perm), None);
            let mut ever_95 = false;
            let mut ever_drop = false;
            for t in 0..24_000 {
                let (probs, _) = ag.query_action_policy(0.05);
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if act_perm[a] == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.30 * (raw[0] * raw[1]) + 0.15 * a_sign * (raw[2] * raw[3]);
                raw = [
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                ];
                ag.step_transition_with_policy(
                    a,
                    Some(&probs),
                    r,
                    &perm_obs4(raw, &ch_perm),
                    false,
                    true,
                );
                if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                    s_inv = false;
                }
                if (t + 1) % 500 == 0 {
                    let a_chk = eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 3109 + 99, 500, 0);
                    if a_chk >= 0.95 {
                        ever_95 = true;
                    } else if ever_95 {
                        ever_drop = true;
                    }
                }
            }
            let ce = ag.conservation_error();
            max_cons = max_cons.max(ce);
            if ce >= 1e-12 {
                s_inv = false;
            }
            let fa = eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 3109 + 3, 2000, 0);
            if ever_95 {
                reached[arm] += 1;
            }
            if ever_drop {
                dropped[arm] += 1;
            }
            if fa >= 0.95 {
                final_ok[arm] += 1;
            }
            if arm == 0 && ag.stats().bg_unit_count > 0 {
                bg_gt0 += 1;
            }
            mean_acc[arm] += fa;
        }
        if s_inv {
            inv_ok += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    for m in &mut mean_acc {
        *m /= nf;
    }
    let pass = reached[0] >= 22
        && dropped[0] <= 1
        && final_ok[0] >= 22
        && mean_acc[0] >= 0.95
        && bg_gt0 >= 22
        && mean_acc[0] >= mean_acc[2] + 0.40
        && dropped[1] <= 1
        && mean_acc[1] >= 0.95
        && inv_ok == SEED_COUNT;
    println!(
        "  D125-2 (689318 eps=5% closed-loop): Full(reach={}/24, drop={}/24, fin={}/24, acc={:.4}, bg>0={bg_gt0}/24) | bgOFF(drop={}/24, acc={:.4}) | actOFF(acc={:.4}) | inv={inv_ok}/24 max_cons={max_cons:.2e} => {}",
        reached[0],
        dropped[0],
        final_ok[0],
        mean_acc[0],
        dropped[1],
        mean_acc[1],
        mean_acc[2],
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d125_3() -> bool {
    // E1: Delayed composition 3k B*D + Codex's frozen causal intervention.
    let mut on_acc = 0.0;
    let mut off_acc = 0.0;
    let mut on_sol = 0usize;
    let mut off_sol = 0usize;
    let mut on_reuse = 0usize;
    let mut off_reuse = 0usize;
    let mut norm_acc = 0.0;
    let mut mask_b_acc = 0.0;
    let mut mask_unrel_acc = 0.0;
    let mut inv_ok = 0usize;
    let mut max_cons = 0.0f64;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut s_inv = true;
        for (arm, pred_surv) in [(0, true), (1, false)] {
            let mut env = seed * 5109 + 1;
            let mut pol = seed * 5109 + 2;
            let ch_perm = permute_actions(4, &mut env);
            let act_perm = permute_actions(2, &mut env);

            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.max_active_units = 1;
            cfg.enable_predictive_survival = pred_surv;
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut raw = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_observe(&perm_obs4(raw, &ch_perm), None);
            for _ in 0..20_000 {
                let (probs, _) = ag.query_action_policy(1.0);
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if act_perm[a] == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.15 * (raw[0] * raw[1]) + 0.30 * a_sign * (raw[2] * raw[3]);
                raw = [
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                ];
                ag.step_transition_with_policy(
                    a,
                    Some(&probs),
                    r,
                    &perm_obs4(raw, &ch_perm),
                    false,
                    true,
                );
                if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                    s_inv = false;
                }
            }
            let p1_b_ids = find_inactive_b_ids(&ag, &ch_perm, seed * 5109 + 4, 800);
            for _ in 0..3_000 {
                let (probs, _) = ag.query_action_policy(1.0);
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if act_perm[a] == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.15 * a_sign * (raw[0] * raw[1] * raw[2] * raw[3]);
                raw = [
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                ];
                ag.step_transition_with_policy(
                    a,
                    Some(&probs),
                    r,
                    &perm_obs4(raw, &ch_perm),
                    false,
                    true,
                );
                if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                    s_inv = false;
                }
            }
            let ce = ag.conservation_error();
            max_cons = max_cons.max(ce);
            if ce >= 1e-12 {
                s_inv = false;
            }
            let acc = eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 5109 + 3, 2000, 2);
            let units = ag.units();
            let cited_b: Vec<u64> = units
                .iter()
                .filter(|u| u.c > 0.0)
                .flat_map(|u| [u.j.src, u.k.src, u.l.src])
                .filter_map(|s| match s {
                    Src::Unit(pid) if p1_b_ids.contains(&pid) => Some(pid),
                    _ => None,
                })
                .collect();
            let reused = acc >= 0.90 && !cited_b.is_empty();

            if arm == 0 {
                on_acc += acc;
                if acc >= 0.90 {
                    on_sol += 1;
                }
                if reused {
                    on_reuse += 1;
                }
                // Frozen causal intervention: collect full ancestor cone of active units to exclude from unrelated!
                let mut act_anc: Vec<u64> =
                    units.iter().filter(|u| u.c > 0.0).map(|u| u.id).collect();
                loop {
                    let mut added = false;
                    let cur = act_anc.len();
                    for idx in 0..cur {
                        let uid = act_anc[idx];
                        if let Some(u) = units.iter().find(|x| x.id == uid) {
                            for s in [u.j.src, u.k.src, u.l.src] {
                                if let Src::Unit(pid) = s
                                    && !act_anc.contains(&pid)
                                {
                                    act_anc.push(pid);
                                    added = true;
                                }
                            }
                        }
                    }
                    if !added {
                        break;
                    }
                }
                let unrelated: Vec<u64> = units
                    .iter()
                    .filter(|u| u.c == 0.0 && !act_anc.contains(&u.id) && !p1_b_ids.contains(&u.id))
                    .take(cited_b.len().max(1))
                    .map(|u| u.id)
                    .collect();
                let eval_masked = |mask_ids: &[u64]| -> f64 {
                    let mut er = seed * 5109 + 3;
                    let mut fz = ag.clone();
                    fz.reset_episode();
                    let ov: Vec<(u64, f64)> = mask_ids.iter().map(|&id| (id, 0.0)).collect();
                    let mut ok = 0usize;
                    for _ in 0..2000 {
                        let r4 = [
                            rng_sign(&mut er),
                            rng_sign(&mut er),
                            rng_sign(&mut er),
                            rng_sign(&mut er),
                        ];
                        let obs = perm_obs4(r4, &ch_perm);
                        let _ = fz.step_observe_with_gate_override(
                            &obs,
                            None,
                            if ov.is_empty() { None } else { Some(&ov) },
                        );
                        let a = fz.query_action().unwrap_or(0);
                        if (act_perm[a] == 1) == (r4[0] * r4[1] * r4[2] * r4[3] > 0.0) {
                            ok += 1;
                        }
                    }
                    (ok as f64) / 2000.0
                };
                norm_acc += eval_masked(&[]);
                mask_b_acc += eval_masked(&cited_b);
                mask_unrel_acc += eval_masked(&unrelated);
            } else {
                off_acc += acc;
                if acc >= 0.90 {
                    off_sol += 1;
                }
                if reused {
                    off_reuse += 1;
                }
            }
        }
        if s_inv {
            inv_ok += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    let m_on = on_acc / nf;
    let m_off = off_acc / nf;
    let m_norm = norm_acc / nf;
    let m_mask_b = mask_b_acc / nf;
    let m_mask_u = mask_unrel_acc / nf;
    let pass = m_on >= 0.88
        && on_sol >= 18
        && on_reuse >= 16
        && m_on >= m_off + 0.06
        && on_reuse >= off_reuse + 6
        && m_norm - m_mask_b >= 0.35
        && m_mask_b <= 0.56
        && (m_norm - m_mask_u).abs() <= 0.02
        && inv_ok == SEED_COUNT;
    println!(
        "  D125-3 (E1 delayed 3k B*D + freeze intervention): ON={m_on:.4} (sol={on_sol}/24, reused_P1_B={on_reuse}/24) vs OFF={m_off:.4} (sol={off_sol}/24, reused={off_reuse}/24) | mask_old_B={m_mask_b:.4} mask_unrel={m_mask_u:.4} (norm={m_norm:.4}) | inv={inv_ok}/24 max_cons={max_cons:.2e} => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d125_4() -> bool {
    // E2: Three Worlds (Stable A, Silent Flip B, Unmodeled Drop C) — Passive vs Active Probe.
    let mut ret = [[0.0; 3]; 2];
    let mut fz_acc = [[0.0; 3]; 2];
    let mut min_ok = [[0usize; 3]; 2];
    let mut probe_rate = [[0.0; 3]; 2];
    let mut swaps = [[0u64; 3]; 2];
    let mut rec_steps_b = [0.0; 2];
    let mut rec_cnt_b = [0usize; 2];
    let mut inv_ok = 0usize;
    let mut max_cons = 0.0f64;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut s_inv = true;
        for (arm, active_probe) in [(0, false), (1, true)] {
            let mut env0 = seed * 8101 + 1;
            let mut pol0 = seed * 8101 + 2;
            let ch_perm = permute_actions(4, &mut env0);
            let act_perm = permute_actions(2, &mut env0);

            let mut cfg = UnifiedDynConfig::new(4, 2, seed);
            cfg.max_active_units = 1;
            cfg.enable_active_probe = active_probe;
            let mut base = UnifiedDynAgent::new(cfg);

            let mut raw = [
                rng_sign(&mut env0),
                rng_sign(&mut env0),
                rng_sign(&mut env0),
                rng_sign(&mut env0),
            ];
            base.step_observe(&perm_obs4(raw, &ch_perm), None);
            for _ in 0..16_000 {
                let (probs, _) = base.query_action_policy(0.15);
                let a = sample_from_probs(&probs, &mut pol0);
                let a_sign = if act_perm[a] == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.30 * (raw[0] * raw[1]) + 0.15 * a_sign * (raw[2] * raw[3]);
                raw = [
                    rng_sign(&mut env0),
                    rng_sign(&mut env0),
                    rng_sign(&mut env0),
                    rng_sign(&mut env0),
                ];
                base.step_transition_with_policy(
                    a,
                    Some(&probs),
                    r,
                    &perm_obs4(raw, &ch_perm),
                    false,
                    true,
                );
            }

            for world in 0..3usize {
                let mut ag = base.clone();
                let mut env = seed * 8101 + 10 + (world as u64);
                let mut pol = seed * 8101 + 20 + (world as u64);
                let mut wx = [
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                    rng_sign(&mut env),
                ];
                ag.step_observe(&perm_obs4(wx, &ch_perm), None);
                let sw0 = ag.stats().swaps_total;
                let mut rsum = 0.0;
                let mut pcnt = 0usize;
                let mut min_mid = 1.0f64;
                let mut first_rec_b: Option<usize> = None;
                let mode = if world == 1 { 2 } else { 0 };

                for t in 0..8_000 {
                    let (probs, probed) = ag.query_action_policy(0.05);
                    if probed {
                        pcnt += 1;
                    }
                    let a = sample_from_probs(&probs, &mut pol);
                    let b_val = wx[0] * wx[1];
                    let d_val = wx[2] * wx[3];
                    let chose_d = (act_perm[a] == 1) == (d_val > 0.0);
                    let r = match world {
                        0 => {
                            if b_val > 0.0 {
                                if chose_d { 0.95 } else { 0.65 }
                            } else if chose_d {
                                0.35
                            } else {
                                0.05
                            }
                        }
                        1 => {
                            if b_val > 0.0 {
                                if chose_d { 0.95 } else { 0.65 }
                            } else if chose_d {
                                0.35
                            } else {
                                0.65
                            }
                        }
                        _ => {
                            let r0 = if b_val > 0.0 {
                                if chose_d { 0.95 } else { 0.65 }
                            } else if chose_d {
                                0.35
                            } else {
                                0.05
                            };
                            r0 - 0.30
                        }
                    };
                    rsum += r;
                    wx = [
                        rng_sign(&mut env),
                        rng_sign(&mut env),
                        rng_sign(&mut env),
                        rng_sign(&mut env),
                    ];
                    ag.step_transition_with_policy(
                        a,
                        Some(&probs),
                        r,
                        &perm_obs4(wx, &ch_perm),
                        false,
                        true,
                    );
                    if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                        s_inv = false;
                    }
                    if (t + 1) % 400 == 0 {
                        let ma =
                            eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 8101 + 77, 400, mode);
                        min_mid = min_mid.min(ma);
                        if world == 1 && first_rec_b.is_none() && ma >= 0.95 {
                            first_rec_b = Some(t + 1);
                        }
                    }
                }
                let ce = ag.conservation_error();
                max_cons = max_cons.max(ce);
                if ce >= 1e-12 {
                    s_inv = false;
                }
                if min_mid >= 0.95 {
                    min_ok[arm][world] += 1;
                }
                if world == 1 {
                    if let Some(rs) = first_rec_b {
                        rec_steps_b[arm] += rs as f64;
                        rec_cnt_b[arm] += 1;
                    } else {
                        rec_steps_b[arm] += 8000.0;
                    }
                }
                ret[arm][world] += rsum / 8_000.0;
                probe_rate[arm][world] += (pcnt as f64) / 8_000.0;
                swaps[arm][world] += ag.stats().swaps_total - sw0;
                fz_acc[arm][world] +=
                    eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 8101 + 99, 2000, mode);
            }
        }
        if s_inv {
            inv_ok += 1;
        }
    }

    let nf = SEED_COUNT as f64;
    for arm in 0..2 {
        for w in 0..3 {
            ret[arm][w] /= nf;
            fz_acc[arm][w] /= nf;
            probe_rate[arm][w] /= nf;
        }
        rec_steps_b[arm] /= nf;
    }

    let pass_a = min_ok[0][0] >= 22
        && min_ok[1][0] >= 22
        && fz_acc[0][0] >= 0.98
        && fz_acc[1][0] >= 0.98
        && swaps[0][0] <= 2
        && swaps[1][0] <= 2
        && (ret[0][0] - ret[1][0]) <= 0.010;
    let pass_c = min_ok[0][2] >= 22
        && min_ok[1][2] >= 22
        && fz_acc[0][2] >= 0.98
        && fz_acc[1][2] >= 0.98
        && swaps[0][2] <= 2
        && swaps[1][2] <= 2;
    let pass_b =
        ret[1][1] >= ret[0][1] + 0.010 && fz_acc[1][1] >= 0.88 && rec_steps_b[1] < rec_steps_b[0];
    let pass = pass_a && pass_b && pass_c && inv_ok == SEED_COUNT;
    println!(
        "  D125-4 (E2 Passive): WorldA(ret={:.4}, min95={}/24, acc={:.4}, sw={}) | WorldB(ret={:.4}, acc={:.4}, rec={}/24@{:.0}, sw={}) | WorldC(ret={:.4}, min95={}/24, acc={:.4}, sw={})",
        ret[0][0],
        min_ok[0][0],
        fz_acc[0][0],
        swaps[0][0],
        ret[0][1],
        fz_acc[0][1],
        rec_cnt_b[0],
        rec_steps_b[0],
        swaps[0][1],
        ret[0][2],
        min_ok[0][2],
        fz_acc[0][2],
        swaps[0][2],
    );
    println!(
        "  D125-4 (E2 Active ): WorldA(ret={:.4}, min95={}/24, acc={:.4}, pr={:.3}, sw={}) | WorldB(ret={:.4}, acc={:.4}, rec={}/24@{:.0}, pr={:.3}, sw={}) | WorldC(ret={:.4}, min95={}/24, acc={:.4}, pr={:.3}, sw={}) | inv={inv_ok}/24 max_cons={max_cons:.2e} => {}",
        ret[1][0],
        min_ok[1][0],
        fz_acc[1][0],
        probe_rate[1][0],
        swaps[1][0],
        ret[1][1],
        fz_acc[1][1],
        rec_cnt_b[1],
        rec_steps_b[1],
        probe_rate[1][1],
        swaps[1][1],
        ret[1][2],
        min_ok[1][2],
        fz_acc[1][2],
        probe_rate[1][2],
        swaps[1][2],
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d125_5() -> bool {
    // D125-5a: 5-channel 3-action full-policy + active_probe=true white-noise silence (6,000 steps).
    let mut silent = 0usize;
    let mut probe_sum = 0.0;
    let mut inv_ok = 0usize;
    let mut max_cons = 0.0f64;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut env = seed * 6007 + 1;
        let mut pol = seed * 6007 + 2;
        let mut cfg = UnifiedDynConfig::new(5, 3, seed);
        cfg.enable_active_probe = true;
        let mut wn = UnifiedDynAgent::new(cfg);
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
        let mut s_inv = wn.active_set_consistent() && wn.dangling_ref_count() == 0;
        let mut pcnt = 0usize;
        for _ in 0..6_000 {
            let (probs, probed) = wn.query_action_policy(0.20);
            if probed {
                pcnt += 1;
            }
            let a = sample_from_probs(&probs, &mut pol);
            let r = if (rng_u64(&mut env) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            let no = rand5(&mut env);
            wn.step_transition_with_policy(a, Some(&probs), r, &no, false, true);
            if !wn.active_set_consistent() || wn.dangling_ref_count() != 0 {
                s_inv = false;
            }
        }
        let ce = wn.conservation_error();
        max_cons = max_cons.max(ce);
        if ce >= 1e-12 {
            s_inv = false;
        }
        if s_inv {
            inv_ok += 1;
        }
        probe_sum += (pcnt as f64) / 6_000.0;
        let st = wn.stats();
        if st.max_c_seen == 0.0
            && st.active_steps_total == 0
            && st.swaps_total == 0
            && st.ext_injected_total <= 1e-9
        {
            silent += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    let m_probe = probe_sum / nf;
    let pass_5a = silent >= 22 && m_probe <= 0.005 && inv_ok == SEED_COUNT;
    println!(
        "  D125-5a (5ch 3-act policy-IPW + active-probe WN silence): silent={silent}/24 probe_rate={m_probe:.5} | inv={inv_ok}/24 max_cons={max_cons:.2e} => {}",
        if pass_5a { "PASS" } else { "FAIL" }
    );

    // D125-5b (DIAG, non-gating): Honest E3 second-order baseline across 24 seeds.
    let names = ["W0-Static", "W1-Flip400", "W2-Noisy20%", "W3-Period40"];
    for (w, name) in names.iter().enumerate() {
        let mut blip_ret = 0.0;
        let mut blip_acc = 0.0;
        let mut flip_ret = 0.0;
        let mut flip_acc = 0.0;
        for i in 0..SEED_COUNT {
            let seed = SEED_START + (i as u64);
            let mut env = seed * 9101 + 1;
            let mut pol = seed * 9101 + 2;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.enable_evolution = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _ud = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                true,
            );
            let mut x = [rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_observe(&x, None);
            for t in 0..8_000 {
                let (probs, _) = ag.query_action_policy(0.10);
                let a = sample_from_probs(&probs, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let law = match w {
                    0 => 1.0,
                    1 => {
                        if ((t / 400) % 2) == 1 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    2 => {
                        if rng_f64(&mut env) < 0.20 {
                            -1.0
                        } else {
                            1.0
                        }
                    }
                    _ => {
                        if ((t / 40) % 2) == 1 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                };
                let r = 0.5 + 0.25 * law * a_sign * (x[0] * x[1]);
                x = [rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            }
            let mut ag_b = ag.clone();
            let mut be = seed * 9101 + 50;
            let mut bp = seed * 9101 + 51;
            let mut bx = [rng_sign(&mut be), rng_sign(&mut be)];
            ag_b.step_observe(&bx, None);
            let mut rsum = 0.0;
            for t in 0..200 {
                let (probs, _) = ag_b.query_action_policy(0.05);
                let a = sample_from_probs(&probs, &mut bp);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let law = if t < 40 { -1.0 } else { 1.0 };
                let r = 0.5 + 0.25 * law * a_sign * (bx[0] * bx[1]);
                rsum += r;
                bx = [rng_sign(&mut be), rng_sign(&mut be)];
                ag_b.step_transition_with_policy(a, Some(&probs), r, &bx, false, true);
            }
            blip_ret += rsum / 200.0;
            let mut er = seed * 9101 + 52;
            let mut fz = ag_b.clone();
            fz.reset_episode();
            let mut ok = 0usize;
            for _ in 0..400 {
                let ex = [rng_sign(&mut er), rng_sign(&mut er)];
                fz.step_observe(&ex, None);
                if (fz.query_action().unwrap_or(0) == 1) == (ex[0] * ex[1] > 0.0) {
                    ok += 1;
                }
            }
            blip_acc += (ok as f64) / 400.0;

            let mut ag_f = ag.clone();
            let mut fe = seed * 9101 + 60;
            let mut fp = seed * 9101 + 61;
            let mut fx = [rng_sign(&mut fe), rng_sign(&mut fe)];
            ag_f.step_observe(&fx, None);
            let mut frsum = 0.0;
            for _ in 0..400 {
                let (probs, _) = ag_f.query_action_policy(0.05);
                let a = sample_from_probs(&probs, &mut fp);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 - 0.25 * a_sign * (fx[0] * fx[1]);
                frsum += r;
                fx = [rng_sign(&mut fe), rng_sign(&mut fe)];
                ag_f.step_transition_with_policy(a, Some(&probs), r, &fx, false, true);
            }
            flip_ret += frsum / 400.0;
            let mut er2 = seed * 9101 + 62;
            let mut fz2 = ag_f.clone();
            fz2.reset_episode();
            let mut ok2 = 0usize;
            for _ in 0..400 {
                let ex = [rng_sign(&mut er2), rng_sign(&mut er2)];
                fz2.step_observe(&ex, None);
                if (fz2.query_action().unwrap_or(0) == 1) == (ex[0] * ex[1] < 0.0) {
                    ok2 += 1;
                }
            }
            flip_acc += (ok2 as f64) / 400.0;
        }
        println!(
            "  D125-5b [E3 DIAG {name}]: 40-blip(ret={:.4}, acc+1={:.4}) | 400-flip(ret={:.4}, acc-1={:.4})",
            blip_ret / nf,
            blip_acc / nf,
            flip_ret / nf,
            flip_acc / nf,
        );
    }

    pass_5a
}

pub fn run_stage12_5() -> bool {
    println!(
        "=== Stage 12.5 Bilateral Coverage, Predictive Baseline & Active Probing Suite (24 unseen seeds {}..={}) ===",
        SEED_START,
        SEED_START + (SEED_COUNT as u64) - 1
    );
    let d1 = run_d125_1();
    let d2 = run_d125_2();
    let d3 = run_d125_3();
    let d4 = run_d125_4();
    let d5 = run_d125_5();
    let passed = [d1, d2, d3, d4, d5].into_iter().filter(|&b| b).count();
    let all = passed == 5;
    println!(
        "STAGE 12.5 SUMMARY: D125-1={} D125-2={} D125-3={} D125-4={} D125-5={} => {} ({passed}/5)",
        if d1 { "PASS" } else { "FAIL" },
        if d2 { "PASS" } else { "FAIL" },
        if d3 { "PASS" } else { "FAIL" },
        if d4 { "PASS" } else { "FAIL" },
        if d5 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" }
    );
    all
}
