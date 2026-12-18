//! Stage 12.4 confirmatory suite (`D124-1..D124-5`) on 24 strictly unseen seeds (`30700..=30723`).
//! Matches `docs/SPEC-STAGE12.4.md` Section 4 word-for-word against frozen commit `b6446c2`.

use isla_core::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};

use super::{permute_actions, rng_f64, rng_sign, rng_u64};

const SEED_START: u64 = 30700;
const SEED_COUNT: usize = 24;

/// Eps-greedy action selection returning `(chosen_action, true_execution_probability)`.
fn select_eps_prob(ag: &UnifiedDynAgent, eps: f64, act_dim: usize, pr: &mut u64) -> (usize, f64) {
    let greedy = ag.query_action();
    let base_p = eps / (act_dim as f64);
    let a = if rng_f64(pr) < eps {
        (rng_u64(pr) as usize) % act_dim
    } else {
        greedy.unwrap_or_else(|| (rng_u64(pr) as usize) % act_dim)
    };
    let prob = match greedy {
        Some(g) => {
            if a == g {
                (1.0 - eps) + base_p
            } else {
                base_p
            }
        }
        None => 1.0 / (act_dim as f64),
    };
    (a, prob)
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
    mode: u8, // 0 => D (x2*x3), 1 => B (x0*x1), 2 => B*D (x0*x1*x2*x3)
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

fn run_d124_1() -> bool {
    // D124-1a: Conflict under cap=1 (b=0.30 background B vs d=0.15 action D, 24k train / 4k eval).
    let run_conflict = |seed: u64, enable_act_val: bool| -> (f64, bool, u64, bool, bool, bool) {
        let mut env = seed * 3109 + 1;
        let mut pol = seed * 3109 + 2;
        let ch_perm = permute_actions(4, &mut env);
        let act_perm = permute_actions(2, &mut env);

        let mut cfg = UnifiedDynConfig::new(4, 2, seed);
        cfg.max_active_units = 1;
        cfg.enable_action_value = enable_act_val;
        let mut ag = UnifiedDynAgent::new(cfg);

        let mut raw = [
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
            rng_sign(&mut env),
        ];
        ag.step_observe(&perm_obs4(raw, &ch_perm), None);
        let mut cap_ok = ag.active_set_consistent();
        let mut dang0 = ag.dangling_ref_count() == 0;
        for _ in 0..24_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let a_sign = if act_perm[a] == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.30 * (raw[0] * raw[1]) + 0.15 * a_sign * (raw[2] * raw[3]);
            raw = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &perm_obs4(raw, &ch_perm), false, true);
            if !ag.active_set_consistent() {
                cap_ok = false;
            }
            if ag.dangling_ref_count() != 0 {
                dang0 = false;
            }
        }
        let cons_ok = ag.conservation_error() < 1e-10;
        let acc = eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 3109 + 3, 4000, 0);
        let b_kept = !find_inactive_b_ids(&ag, &ch_perm, seed * 3109 + 4, 1000).is_empty();
        (acc, b_kept, ag.stats().swaps_total, cap_ok, dang0, cons_ok)
    };

    let mut on_acc = 0.0;
    let mut off_acc = 0.0;
    let mut on_sol = 0usize;
    let mut b_kept = 0usize;
    let mut swaps_sum = 0u64;
    let mut inv_ok = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let (a_on, bk, sw, c1, d1, k1) = run_conflict(seed, true);
        let (a_off, _, _, c2, d2, k2) = run_conflict(seed, false);
        on_acc += a_on;
        off_acc += a_off;
        if a_on >= 0.95 {
            on_sol += 1;
        }
        if bk {
            b_kept += 1;
        }
        swaps_sum += sw;
        if c1 && d1 && k1 && c2 && d2 && k2 {
            inv_ok += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    let on_m = on_acc / nf;
    let off_m = off_acc / nf;

    // D124-1b: Harvest/Famine IPW Control & 60%/40% Deployable Replacement Trap across 24 seeds.
    let mut hf_swaps = 0u64;
    let mut hf_max_abs = 0.0f64;
    let mut hf_inv_ok = 0usize;
    let mut trap_bad_swaps = 0usize;
    let mut trap_acc_sum = 0.0;
    let mut trap_inv_ok = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        // Harvest/Famine
        {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _u_inc = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let u_cand = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut env = seed * 1009 + 1;
            let mut pol = seed * 1009 + 2;
            let mut harvest = (rng_u64(&mut env) & 1) == 0;
            let mut z = rng_sign(&mut env);
            ag.step_observe(&[if harvest { 1.0 } else { -1.0 }, z], None);
            let mut cap_ok = ag.active_set_consistent();
            for _ in 0..10_000 {
                let p0 = if harvest { 0.9 } else { 0.1 };
                let (a, mu) = if rng_f64(&mut pol) < p0 {
                    (0usize, p0)
                } else {
                    (1usize, 1.0 - p0)
                };
                let r = if harvest { 1.0 } else { 0.0 };
                harvest = (rng_u64(&mut env) & 1) == 0;
                z = rng_sign(&mut env);
                ag.step_transition_with_prob(
                    a,
                    Some(mu),
                    r,
                    &[if harvest { 1.0 } else { -1.0 }, z],
                    false,
                    true,
                );
                if !ag.active_set_consistent() {
                    cap_ok = false;
                }
            }
            if let Some(u) = ag.units().into_iter().find(|u| u.id == u_cand) {
                hf_max_abs = hf_max_abs.max(u.act_gain_mean.abs());
            }
            hf_swaps += ag.stats().swaps_total;
            if cap_ok && ag.conservation_error() < 1e-10 {
                hf_inv_ok += 1;
            }
        }
        // 60%/40% Replacement Trap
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
            let mut cap_ok = ag.active_set_consistent();
            for _ in 0..12_000 {
                let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
                let r = if (a == 1) == (cur_s > 0.0) { 1.0 } else { 0.0 };
                let (no, ns) = gen_ctx(&mut env);
                ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
                cur_s = ns;
                if !ag.active_set_consistent() {
                    cap_ok = false;
                }
            }
            let j_act = ag.units().into_iter().any(|u| u.id == uj && u.c > 0.0);
            let i_act = ag.units().into_iter().any(|u| u.id == ui && u.c > 0.0);
            if i_act && !j_act {
                trap_bad_swaps += 1;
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
            trap_acc_sum += (ok as f64) / 2000.0;
            if cap_ok && ag.conservation_error() < 1e-10 {
                trap_inv_ok += 1;
            }
        }
    }
    let trap_m = trap_acc_sum / nf;

    let pass_1a = on_m >= 0.90
        && on_sol >= 20
        && b_kept >= 18
        && on_m >= off_m + 0.35
        && inv_ok == SEED_COUNT;
    let pass_1b = hf_swaps == 0
        && hf_max_abs < 0.05
        && hf_inv_ok == SEED_COUNT
        && trap_bad_swaps == 0
        && trap_m >= 0.58
        && trap_inv_ok == SEED_COUNT;
    let pass = pass_1a && pass_1b;
    println!(
        "  D124-1a (cap=1 conflict b=0.30,d=0.15): act_val_ON={on_m:.4} (sol={on_sol}/24, B_c0={b_kept}/24, swaps={swaps_sum}) vs OFF={off_m:.4} | inv={inv_ok}/24 => {}",
        if pass_1a { "PASS" } else { "FAIL" }
    );
    println!(
        "  D124-1b (counterexamples): HF_swaps={hf_swaps} max|act_gain|={hf_max_abs:.4} (inv={hf_inv_ok}/24) | 60/40_bad_swaps={trap_bad_swaps}/24 acc={trap_m:.4} (inv={trap_inv_ok}/24) => {}",
        if pass_1b { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d124_2() -> bool {
    let run_rev = |seed: u64, pred_surv: bool| -> (f64, f64, f64, bool, bool, bool, bool, f64) {
        let mut env = seed * 4109 + 1;
        let mut pol = seed * 4109 + 2;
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
        let mut cap_ok = ag.active_set_consistent();
        let mut dang0 = ag.dangling_ref_count() == 0;
        // Phase 1: 0.15 B + 0.30 a D (20k steps)
        for _ in 0..20_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let a_sign = if act_perm[a] == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * (raw[0] * raw[1]) + 0.30 * a_sign * (raw[2] * raw[3]);
            raw = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &perm_obs4(raw, &ch_perm), false, true);
            if !ag.active_set_consistent() {
                cap_ok = false;
            }
            if ag.dangling_ref_count() != 0 {
                dang0 = false;
            }
        }
        let p1_b_ids = find_inactive_b_ids(&ag, &ch_perm, seed * 4109 + 3, 800);
        let b_alive_p1 = !p1_b_ids.is_empty();
        let a1 = eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 4109 + 4, 2000, 0);

        // Phase 2: 0.30 D + 0.15 a B (4k steps, with diagnostic p2_1200 snapshot)
        let mut a2_1200 = 0.0;
        for step in 0..4_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let a_sign = if act_perm[a] == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.30 * (raw[2] * raw[3]) + 0.15 * a_sign * (raw[0] * raw[1]);
            raw = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &perm_obs4(raw, &ch_perm), false, true);
            if !ag.active_set_consistent() {
                cap_ok = false;
            }
            if ag.dangling_ref_count() != 0 {
                dang0 = false;
            }
            if step + 1 == 1_200 {
                a2_1200 = eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 4109 + 6, 1000, 1);
            }
        }
        let a2 = eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 4109 + 5, 2000, 1);
        let same_b = a2 >= 0.95
            && ag
                .units()
                .into_iter()
                .any(|u| u.c > 0.0 && p1_b_ids.contains(&u.id));
        (
            a1,
            a2_1200,
            a2,
            b_alive_p1,
            same_b,
            cap_ok,
            dang0,
            ag.conservation_error(),
        )
    };

    let mut on_p1 = 0.0;
    let mut on_p2_12 = 0.0;
    let mut on_p2 = 0.0;
    let mut on_bp1 = 0usize;
    let mut on_same = 0usize;
    let mut off_p2_12 = 0.0;
    let mut off_p2 = 0.0;
    let mut off_bp1 = 0usize;
    let mut off_same = 0usize;
    let mut cap_ok_n = 0usize;
    let mut dang0_n = 0usize;
    let mut cons_ok_n = 0usize;
    let mut inv_ok = 0usize;
    let mut max_cons = 0.0f64;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let (p1, p12, p2, bp1, sb, c1, d1, e1) = run_rev(seed, true);
        let (_, op12, op2, obp1, osb, c2, d2, e2) = run_rev(seed, false);
        on_p1 += p1;
        on_p2_12 += p12;
        on_p2 += p2;
        if bp1 {
            on_bp1 += 1;
        }
        if sb {
            on_same += 1;
        }
        off_p2_12 += op12;
        off_p2 += op2;
        if obp1 {
            off_bp1 += 1;
        }
        if osb {
            off_same += 1;
        }
        max_cons = max_cons.max(e1).max(e2);
        if c1 && c2 {
            cap_ok_n += 1;
        }
        if d1 && d2 {
            dang0_n += 1;
        }
        if e1 < 1e-10 && e2 < 1e-10 {
            cons_ok_n += 1;
        }
        if c1 && d1 && e1 < 1e-10 && c2 && d2 && e2 < 1e-10 {
            inv_ok += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    let m_p1 = on_p1 / nf;
    let m_p2 = on_p2 / nf;
    let pass = m_p1 >= 0.95
        && m_p2 >= 0.90
        && on_bp1 >= 20
        && on_same >= 14
        && on_same >= off_same + 6
        && inv_ok == SEED_COUNT;
    println!(
        "  D124-2 (cap=1 value reversal): ON(p1={m_p1:.4}, B_p1={on_bp1}/24, p2_1200={:.4}, p2={m_p2:.4}, same_B={on_same}/24) vs OFF(B_p1={off_bp1}/24, p2_1200={:.4}, p2={:.4}, same_B={off_same}/24) | inv={inv_ok}/24 (cap={cap_ok_n}, dang0={dang0_n}, cons={cons_ok_n}, max_cons={max_cons:.2e}) => {}",
        on_p2_12 / nf,
        off_p2_12 / nf,
        off_p2 / nf,
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d124_3() -> bool {
    let run_delay = |seed: u64, pred_surv: bool| -> (f64, bool, bool, bool, f64) {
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
        let mut cap_ok = ag.active_set_consistent();
        let mut dang0 = ag.dangling_ref_count() == 0;
        for _ in 0..20_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let a_sign = if act_perm[a] == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * (raw[0] * raw[1]) + 0.30 * a_sign * (raw[2] * raw[3]);
            raw = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &perm_obs4(raw, &ch_perm), false, true);
            if !ag.active_set_consistent() {
                cap_ok = false;
            }
            if ag.dangling_ref_count() != 0 {
                dang0 = false;
            }
        }
        let p1_b_ids = find_inactive_b_ids(&ag, &ch_perm, seed * 5109 + 4, 800);
        for _ in 0..3_000 {
            let (a, mu) = select_eps_prob(&ag, 1.0, 2, &mut pol);
            let a_sign = if act_perm[a] == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.15 * a_sign * (raw[0] * raw[1] * raw[2] * raw[3]);
            raw = [
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
                rng_sign(&mut env),
            ];
            ag.step_transition_with_prob(a, Some(mu), r, &perm_obs4(raw, &ch_perm), false, true);
            if !ag.active_set_consistent() {
                cap_ok = false;
            }
            if ag.dangling_ref_count() != 0 {
                dang0 = false;
            }
        }
        let acc = eval_4ch_target(&ag, &ch_perm, &act_perm, seed * 5109 + 3, 2000, 2);
        let reused = acc >= 0.90
            && ag.units().into_iter().any(|u| {
                u.c > 0.0
                    && [u.j.src, u.k.src, u.l.src].iter().any(|s| match s {
                        Src::Unit(pid) => p1_b_ids.contains(pid),
                        _ => false,
                    })
            });
        (acc, reused, cap_ok, dang0, ag.conservation_error())
    };

    let mut on_acc = 0.0;
    let mut off_acc = 0.0;
    let mut on_sol = 0usize;
    let mut off_sol = 0usize;
    let mut on_reuse = 0usize;
    let mut off_reuse = 0usize;
    let mut cap_ok_n = 0usize;
    let mut dang0_n = 0usize;
    let mut cons_ok_n = 0usize;
    let mut inv_ok = 0usize;
    let mut max_cons = 0.0f64;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let (a1, r1, c1, d1, e1) = run_delay(seed, true);
        let (a2, r2, c2, d2, e2) = run_delay(seed, false);
        on_acc += a1;
        off_acc += a2;
        if a1 >= 0.90 {
            on_sol += 1;
        }
        if a2 >= 0.90 {
            off_sol += 1;
        }
        if r1 {
            on_reuse += 1;
        }
        if r2 {
            off_reuse += 1;
        }
        max_cons = max_cons.max(e1).max(e2);
        if c1 && c2 {
            cap_ok_n += 1;
        }
        if d1 && d2 {
            dang0_n += 1;
        }
        if e1 < 1e-10 && e2 < 1e-10 {
            cons_ok_n += 1;
        }
        if c1 && d1 && e1 < 1e-10 && c2 && d2 && e2 < 1e-10 {
            inv_ok += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    let m_on = on_acc / nf;
    let m_off = off_acc / nf;
    let pass = m_on >= 0.88
        && on_sol >= 18
        && on_reuse >= 14
        && m_on >= m_off + 0.06
        && on_reuse >= off_reuse + 6
        && inv_ok == SEED_COUNT;
    println!(
        "  D124-3 (cap=1 delayed value 3k B*D): pred_surv_ON={m_on:.4} (sol={on_sol}/24, reused_P1_B={on_reuse}/24) vs OFF={m_off:.4} (sol={off_sol}/24, reused_P1_B={off_reuse}/24) | inv={inv_ok}/24 (cap={cap_ok_n}, dang0={dang0_n}, cons={cons_ok_n}, max_cons={max_cons:.2e}) => {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d124_4() -> bool {
    // D124-4a: Mastery maintenance across eps = 15%, 5%, 0%.
    let mut pass_4a = true;
    for &eps in &[0.15, 0.05, 0.0] {
        let mut starved_on = 0usize;
        let mut starved_off = 0usize;
        let mut e_on = 0.0;
        let mut e_off = 0.0;
        let mut acc_on = 0.0;
        let mut cons_ok = 0usize;
        for i in 0..SEED_COUNT {
            let seed = SEED_START + (i as u64);
            let mut both_cons = true;
            for (arm, act_val) in [(0, true), (1, false)] {
                let mut cfg = UnifiedDynConfig::new(2, 2, seed);
                cfg.enable_evolution = false;
                cfg.enable_action_value = act_val;
                let mut ag = UnifiedDynAgent::new(cfg);
                let ud = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::new(Src::Obs(1), false),
                    SignedSrc::ONE,
                    1.0,
                    true,
                );
                let mut env = seed * 6109 + 1;
                let mut pol = seed * 6109 + 2;
                let mut x = [rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_observe(&x, None);
                for t in 0..20_000 {
                    let cur_eps = if t < 2_000 { 0.50 } else { eps };
                    let (a, mu) = select_eps_prob(&ag, cur_eps, 2, &mut pol);
                    let a_sign = if a == 1 { 1.0 } else { -1.0 };
                    let r = 0.5 + 0.15 * a_sign * (x[0] * x[1]);
                    x = [rng_sign(&mut env), rng_sign(&mut env)];
                    ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
                }
                let eng = ag
                    .units()
                    .into_iter()
                    .find(|u| u.id == ud)
                    .map_or(0.0, |u| u.energy);
                let mut er = seed * 6109 + 3;
                let mut fz = ag.clone();
                fz.reset_episode();
                let mut ex = [rng_sign(&mut er), rng_sign(&mut er)];
                fz.step_observe(&ex, None);
                let mut ok = 0usize;
                for _ in 0..1000 {
                    let a = fz.query_action().unwrap_or(0);
                    if (a == 1) == (ex[0] * ex[1] > 0.0) {
                        ok += 1;
                    }
                    ex = [rng_sign(&mut er), rng_sign(&mut er)];
                    fz.step_transition(a, 0.0, &ex, false, false);
                }
                let acc = (ok as f64) / 1000.0;
                if ag.conservation_error() >= 1e-10 {
                    both_cons = false;
                }
                if arm == 0 {
                    if eng <= 0.01 || acc < 0.98 {
                        starved_on += 1;
                    }
                    e_on += eng;
                    acc_on += acc;
                } else {
                    if eng <= 0.01 {
                        starved_off += 1;
                    }
                    e_off += eng;
                }
            }
            if both_cons {
                cons_ok += 1;
            }
        }
        let nf = SEED_COUNT as f64;
        let eps_ok = starved_on == 0 && cons_ok == SEED_COUNT && (eps > 0.0 || starved_off >= 20);
        if !eps_ok {
            pass_4a = false;
        }
        println!(
            "  D124-4a (mastery eps={:.0}%): ON(starved={starved_on}/24, E={:.2}, acc={:.4}) vs OFF(starved={starved_off}/24, E={:.2}) | cons={cons_ok}/24 => {}",
            eps * 100.0,
            e_on / nf,
            acc_on / nf,
            e_off / nf,
            if eps_ok { "PASS" } else { "FAIL" }
        );
    }

    // D124-4b: Error refutation (eps=0% flip & eps=5% flip) + Constant paradise decay (eps=5%).
    let mut flip_rev_e0 = 0usize;
    let mut flip_rec_e0 = 0usize;
    let mut flip_rec_e5 = 0usize;
    let mut para_dec = 0usize;
    let mut cons_ok = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut all_cons = true;

        // 1. Non-fixed D flip at eps=0%
        {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.enable_evolution = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let ud = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut env = seed * 6203 + 1;
            let mut pol = seed * 6203 + 2;
            let mut x = [rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_observe(&x, None);
            let mut ever_rev = false;
            for t in 0..8_000 {
                let cur_eps = if t < 2_500 { 0.50 } else { 0.0 };
                let (a, mu) = select_eps_prob(&ag, cur_eps, 2, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let sign_law = if t < 4_500 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.15 * sign_law * a_sign * (x[0] * x[1]);
                x = [rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
                if t >= 4_500 && ag.units().into_iter().any(|u| u.id == ud && u.c == 0.0) {
                    ever_rev = true;
                }
            }
            if ever_rev {
                flip_rev_e0 += 1;
            }
            let mut er = seed * 6203 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut ex = [rng_sign(&mut er), rng_sign(&mut er)];
            fz.step_observe(&ex, None);
            let mut ok = 0usize;
            for _ in 0..1000 {
                let a = fz.query_action().unwrap_or(0);
                if (a == 1) == (ex[0] * ex[1] < 0.0) {
                    ok += 1;
                }
                ex = [rng_sign(&mut er), rng_sign(&mut er)];
                fz.step_transition(a, 0.0, &ex, false, false);
            }
            if ok >= 950 {
                flip_rec_e0 += 1;
            }
            if ag.conservation_error() >= 1e-10 {
                all_cons = false;
            }
        }

        // 2. Fixed D flip at eps=5%
        {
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
            let mut env = seed * 6203 + 1;
            let mut pol = seed * 6203 + 2;
            let mut x = [rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_observe(&x, None);
            for t in 0..8_000 {
                let cur_eps = if t < 2_500 { 0.50 } else { 0.05 };
                let (a, mu) = select_eps_prob(&ag, cur_eps, 2, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let sign_law = if t < 4_500 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.15 * sign_law * a_sign * (x[0] * x[1]);
                x = [rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
            }
            let mut er = seed * 6203 + 3;
            let mut fz = ag.clone();
            fz.reset_episode();
            let mut ex = [rng_sign(&mut er), rng_sign(&mut er)];
            fz.step_observe(&ex, None);
            let mut ok = 0usize;
            for _ in 0..1000 {
                let a = fz.query_action().unwrap_or(0);
                if (a == 1) == (ex[0] * ex[1] < 0.0) {
                    ok += 1;
                }
                ex = [rng_sign(&mut er), rng_sign(&mut er)];
                fz.step_transition(a, 0.0, &ex, false, false);
            }
            if ok >= 950 {
                flip_rec_e5 += 1;
            }
            if ag.conservation_error() >= 1e-10 {
                all_cons = false;
            }
        }

        // 3. Constant paradise at eps=5%
        {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.enable_evolution = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let ud = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                true,
            );
            let mut env = seed * 6301 + 1;
            let mut pol = seed * 6301 + 2;
            let mut x = [rng_sign(&mut env), rng_sign(&mut env)];
            ag.step_observe(&x, None);
            for t in 0..12_000 {
                let cur_eps = if t < 2_000 { 0.50 } else { 0.05 };
                let (a, mu) = select_eps_prob(&ag, cur_eps, 2, &mut pol);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = if t < 2_000 {
                    0.5 + 0.15 * a_sign * (x[0] * x[1])
                } else {
                    0.65
                };
                x = [rng_sign(&mut env), rng_sign(&mut env)];
                ag.step_transition_with_prob(a, Some(mu), r, &x, false, true);
            }
            let eng = ag
                .units()
                .into_iter()
                .find(|u| u.id == ud)
                .map_or(1.0, |u| u.energy);
            if eng <= 0.05 {
                para_dec += 1;
            }
            if ag.conservation_error() >= 1e-10 {
                all_cons = false;
            }
        }

        if all_cons {
            cons_ok += 1;
        }
    }

    let pass_4b = flip_rev_e0 >= 20 && flip_rec_e5 >= 22 && para_dec >= 22 && cons_ok == SEED_COUNT;
    println!(
        "  D124-4b (refutation & superstition): eps=0% flip(revoked={flip_rev_e0}/24, self_rec={flip_rec_e0}/24) | eps=5% flip_rec={flip_rec_e5}/24 | eps=5% paradise_dec={para_dec}/24 | cons={cons_ok}/24 => {}",
        if pass_4b { "PASS" } else { "FAIL" }
    );
    pass_4a && pass_4b
}

fn run_d124_5() -> bool {
    // D124-5a: 7-channel E3b input symmetry (y@ch5 vs y@ch6, live eps=0.15, 24k steps).
    let mut ch5_sum = 0.0;
    let mut ch6_sum = 0.0;
    let mut sym_inv_ok = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut both_inv = true;
        for (arm, y_idx) in [(0, 5usize), (1, 6usize)] {
            let mut env = seed * 7109 + 1;
            let mut pol = seed * 7109 + 2;
            let mut ag = UnifiedDynAgent::new(UnifiedDynConfig::new(7, 2, seed));
            let mut tr = rng_sign(&mut env);
            let mut pr = false;
            let gen7 = |r: &mut u64, t: &mut f64, p: &mut bool| -> ([f64; 7], f64) {
                if rng_f64(r) < 0.010 {
                    *t = -*t;
                }
                let y = if *p { *t } else { rng_sign(r) };
                let a = rng_sign(r);
                let nr = rng_f64(r) < 0.14;
                let b = if nr { a } else { -a };
                let mut obs = [
                    a,
                    b,
                    rng_sign(r),
                    rng_sign(r),
                    rng_sign(r),
                    rng_sign(r),
                    rng_sign(r),
                ];
                obs[y_idx] = y;
                *p = nr;
                (obs, *t)
            };
            let (o0, mut ct) = gen7(&mut env, &mut tr, &mut pr);
            ag.step_observe(&o0, None);
            let mut r_sum = 0.0;
            for _ in 0..24_000 {
                let (a, mu) = select_eps_prob(&ag, 0.15, 2, &mut pol);
                let r = if (a == 1) == (ct > 0.0) { 1.0 } else { 0.0 };
                r_sum += r;
                let (no, nt) = gen7(&mut env, &mut tr, &mut pr);
                ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);
                ct = nt;
                if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                    both_inv = false;
                }
            }
            if ag.conservation_error() >= 1e-10 {
                both_inv = false;
            }
            if arm == 0 {
                ch5_sum += r_sum / 24_000.0;
            } else {
                ch6_sum += r_sum / 24_000.0;
            }
        }
        if both_inv {
            sym_inv_ok += 1;
        }
    }
    let nf = SEED_COUNT as f64;
    let m5 = ch5_sum / nf;
    let m6 = ch6_sum / nf;
    let gap = (m5 - m6).abs();
    let pass_5a = m5 >= 0.68 && m6 >= 0.68 && gap <= 0.05 && sym_inv_ok == SEED_COUNT;

    // D124-5b: Full-trajectory 5-channel IPW white-noise silence (6,000 steps, act_dim=3, eps=0.20).
    let mut silent = 0usize;
    let mut wn_inv_ok = 0usize;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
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
        let mut inv = wn.active_set_consistent() && wn.dangling_ref_count() == 0;
        for _ in 0..6_000 {
            let (a, mu) = select_eps_prob(&wn, 0.20, 3, &mut pol);
            let r = if (rng_u64(&mut env) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            let no = rand5(&mut env);
            wn.step_transition_with_prob(a, Some(mu), r, &no, false, true);
            if !wn.active_set_consistent() || wn.dangling_ref_count() != 0 {
                inv = false;
            }
        }
        if wn.conservation_error() >= 1e-10 {
            inv = false;
        }
        if inv {
            wn_inv_ok += 1;
        }
        let st = wn.stats();
        if st.max_c_seen == 0.0
            && st.active_steps_total == 0
            && st.swaps_total == 0
            && st.ext_injected_total <= 1e-9
        {
            silent += 1;
        }
    }
    let pass_5b = silent >= 22 && wn_inv_ok == SEED_COUNT;
    println!(
        "  D124-5a (7ch obs_cursor E3b): y@ch5={m5:.4} vs y@ch6={m6:.4} (gap={gap:.4}) | inv={sym_inv_ok}/24 => {}",
        if pass_5a { "PASS" } else { "FAIL" }
    );
    println!(
        "  D124-5b (5ch IPW full-traj WN silence): silent={silent}/24 | inv={wn_inv_ok}/24 => {}",
        if pass_5b { "PASS" } else { "FAIL" }
    );
    pass_5a && pass_5b
}

pub fn run_stage12_4() -> bool {
    println!(
        "=== Stage 12.4 Unified Selection Pressure & Mastery Maintenance Suite (24 unseen seeds {}..={}) ===",
        SEED_START,
        SEED_START + (SEED_COUNT as u64) - 1
    );
    let d1 = run_d124_1();
    let d2 = run_d124_2();
    let d3 = run_d124_3();
    let d4 = run_d124_4();
    let d5 = run_d124_5();
    let passed = [d1, d2, d3, d4, d5].into_iter().filter(|&b| b).count();
    let all = passed == 5;
    println!(
        "STAGE 12.4 SUMMARY: D124-1={} D124-2={} D124-3={} D124-4={} D124-5={} => {} ({passed}/5)",
        if d1 { "PASS" } else { "FAIL" },
        if d2 { "PASS" } else { "FAIL" },
        if d3 { "PASS" } else { "FAIL" },
        if d4 { "PASS" } else { "FAIL" },
        if d5 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" }
    );
    all
}
