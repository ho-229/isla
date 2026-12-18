//! Stage 12.1 confirmatory suite (`D121-1..D121-4`) on 24 strictly unseen seeds (`30400..=30423`).
//! Matches `docs/SPEC-STAGE12.1.md` Section 4 word-for-word against frozen commit `87ab504`.

use isla_core::{DynAgent, DynConfig};

use super::{
    eval_food_check_frozen, food_check_reward, permute_actions, rng_f64, rng_sign, rng_u64,
    select_eps_greedy,
};

const SEED_START: u64 = 30400;
const SEED_COUNT: usize = 24;

fn cons_err_3term(ag: &DynAgent) -> f64 {
    let st = ag.stats();
    (st.energy_gained_total + st.pass_buf_total + st.evicted_pass_buf_total - st.ext_injected_total)
        .abs()
}

fn run_e2_arm(
    seed: u64,
    gating: bool,
    trophic: bool,
    shuffle: bool,
) -> (f64, usize, usize, usize, f64) {
    let mut env_rng = seed * 3001 + 1;
    let mut pol_rng = seed * 3001 + 2;
    let perm = permute_actions(2, &mut env_rng);
    let mut cfg = DynConfig::new(2, 2, seed);
    cfg.enable_gating = gating;
    cfg.enable_trophic_credit = trophic;
    cfg.shuffle_trophic_recipient = shuffle;
    let mut ag = DynAgent::new(cfg);

    let mut c_prev = rng_sign(&mut env_rng);
    let mut c_cur = rng_sign(&mut env_rng);
    let mut y_cur = rng_sign(&mut env_rng);
    ag.step_observe(&[c_cur, y_cur], None);

    let mut max_dang = 0usize;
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
        let d = ag.dangling_ref_count();
        if d > max_dang {
            max_dang = d;
        }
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
    (
        (ok as f64) / 2000.0,
        fed_gt1,
        fed_any,
        max_dang,
        cons_err_3term(&ag),
    )
}

fn run_d121_1_sub(label: &str, gating: bool, margin: f64) -> bool {
    let mut norm_pass = 0usize;
    let mut off_fed_seeds = 0usize;
    let mut clean_dang = 0usize;
    let mut clean_cons = 0usize;
    let mut max_err = 0.0f64;
    let mut norm_sum = 0.0;
    let mut shuf_sum = 0.0;
    let mut off_sum = 0.0;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let (a_norm, fed_norm, _, d_norm, e_norm) = run_e2_arm(seed, gating, true, false);
        let (a_shuf, _, _, d_shuf, e_shuf) = run_e2_arm(seed, gating, true, true);
        let (a_off, _, fed_off_any, d_off, e_off) = run_e2_arm(seed, gating, false, false);
        norm_sum += a_norm;
        shuf_sum += a_shuf;
        off_sum += a_off;
        if a_norm >= 0.90 && fed_norm >= 1 {
            norm_pass += 1;
        }
        if fed_off_any > 0 {
            off_fed_seeds += 1;
        }
        if d_norm == 0 && d_shuf == 0 && d_off == 0 {
            clean_dang += 1;
        }
        let err = e_norm.max(e_shuf).max(e_off);
        if err > max_err {
            max_err = err;
        }
        if err < 1e-10 {
            clean_cons += 1;
        }
    }
    let m_norm = norm_sum / (SEED_COUNT as f64);
    let m_shuf = shuf_sum / (SEED_COUNT as f64);
    let m_off = off_sum / (SEED_COUNT as f64);
    let pass = norm_pass >= 20
        && m_norm >= m_shuf + margin
        && m_norm >= m_off + margin
        && off_fed_seeds == 0
        && clean_dang == SEED_COUNT
        && clean_cons == SEED_COUNT;
    println!(
        "  {label}: norm={m_norm:.4} (pass={norm_pass}/{SEED_COUNT}) | shuf={m_shuf:.4} (delta={:+.4}) | off={m_off:.4} (delta={:+.4}, off_fed={off_fed_seeds}/{SEED_COUNT}) | dang0={clean_dang}/{SEED_COUNT} cons_ok={clean_cons}/{SEED_COUNT} max_err={max_err:.2e} => {}",
        m_norm - m_shuf,
        m_norm - m_off,
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d121_1() -> bool {
    println!("\n--- D121-1: 3-Way Trophic Control (Normal vs Shuffled-Recipient vs OFF) ---");
    let p1a = run_d121_1_sub("D121-1a (gating=false, strict 50% ceiling)", false, 0.20);
    let p1b = run_d121_1_sub("D121-1b (gating=true, default config)", true, 0.15);
    let pass = p1a && p1b;
    println!("  => D121-1: {}", if pass { "PASS" } else { "FAIL" });
    pass
}

fn run_d121_2() -> bool {
    println!("\n--- D121-2: Selective Fallback Food+Check Regression & Integrity ---");
    let mut ret_sum = 0.0;
    let mut shuf_sum = 0.0;
    let mut shuf_wins = 0usize;
    let mut clean_dang = 0usize;
    let mut clean_cons = 0usize;
    let mut max_err = 0.0f64;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut env_rng = seed * 2003 + 1;
        let mut pol_rng = seed * 2003 + 2;
        let perm = permute_actions(3, &mut env_rng);
        let mut ag = DynAgent::new(DynConfig::new(1, 3, seed));

        let mut mode = rng_sign(&mut env_rng);
        let mut y = rng_sign(&mut env_rng);
        ag.step_observe(&[y], None);
        let mut max_dang = 0usize;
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
            max_dang = max_dang.max(ag.dangling_ref_count());
            y = y_next;
        }
        let err = cons_err_3term(&ag);
        max_err = max_err.max(err);
        if max_dang == 0 {
            clean_dang += 1;
        }
        if err < 1e-10 {
            clean_cons += 1;
        }
        let (ret, shuf, _) = eval_food_check_frozen(&ag, &perm, seed * 2003 + 3, 4096);
        ret_sum += ret;
        shuf_sum += shuf;
        if ret > shuf + 0.005 {
            shuf_wins += 1;
        }
    }
    let m_ret = ret_sum / (SEED_COUNT as f64);
    let m_shuf = shuf_sum / (SEED_COUNT as f64);
    let pass =
        m_ret >= 0.808 && shuf_wins >= 16 && clean_dang == SEED_COUNT && clean_cons == SEED_COUNT;
    println!(
        "  D121-2 (Selective Fallback): mean_ret={m_ret:.4} mean_shuf={m_shuf:.4} (delta={:+.4}) shuf_wins={shuf_wins}/{SEED_COUNT} dang0={clean_dang}/{SEED_COUNT} cons_ok={clean_cons}/{SEED_COUNT} max_err={max_err:.2e} => {}",
        m_ret - m_shuf,
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d121_3() -> bool {
    println!("\n--- D121-3: Reversible Cooperation (Form -> Dissolve under Noise -> Recover) ---");
    let mut pass_n = 0usize;
    let mut p1_sum = 0.0;
    let mut p2_zero = 0usize;
    let mut p3_sum = 0.0;
    let mut clean_dang = 0usize;
    let mut clean_cons = 0usize;
    let mut max_err = 0.0f64;

    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut env_rng = seed * 3331 + 1;
        let mut pol_rng = seed * 3331 + 2;
        let perm = permute_actions(2, &mut env_rng);
        let mut cfg = DynConfig::new(2, 2, seed);
        cfg.enable_gating = false;
        let mut ag = DynAgent::new(cfg);

        let eval_e2 = |model: &DynAgent, eseed: u64| -> f64 {
            let mut er = eseed;
            let mut fz = model.clone();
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
        };

        let mut c_prev = rng_sign(&mut env_rng);
        let mut c_cur = rng_sign(&mut env_rng);
        let mut y_cur = rng_sign(&mut env_rng);
        ag.step_observe(&[c_cur, y_cur], None);
        let mut max_dang = 0usize;

        for _ in 0..18_000 {
            let a = select_eps_greedy(&ag, 0.25, 2, &mut pol_rng);
            let r = if (perm[a] == 1) == (y_cur * c_prev > 0.0) {
                1.0
            } else {
                0.0
            };
            c_prev = c_cur;
            c_cur = rng_sign(&mut env_rng);
            y_cur = rng_sign(&mut env_rng);
            ag.step_transition(a, r, &[c_cur, y_cur], false, true);
            max_dang = max_dang.max(ag.dangling_ref_count());
        }
        let acc_p1 = eval_e2(&ag, seed * 3331 + 3);

        for _ in 0..6_000 {
            let a = select_eps_greedy(&ag, 0.25, 2, &mut pol_rng);
            let r = if (rng_u64(&mut env_rng) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            c_prev = c_cur;
            c_cur = rng_sign(&mut env_rng);
            y_cur = rng_sign(&mut env_rng);
            ag.step_transition(a, r, &[c_cur, y_cur], false, true);
            max_dang = max_dang.max(ag.dangling_ref_count());
        }
        let auth_p2 = ag.stats().auth_unit_count;

        for _ in 0..18_000 {
            let a = select_eps_greedy(&ag, 0.25, 2, &mut pol_rng);
            let r = if (perm[a] == 1) == (y_cur * c_prev > 0.0) {
                1.0
            } else {
                0.0
            };
            c_prev = c_cur;
            c_cur = rng_sign(&mut env_rng);
            y_cur = rng_sign(&mut env_rng);
            ag.step_transition(a, r, &[c_cur, y_cur], false, true);
            max_dang = max_dang.max(ag.dangling_ref_count());
        }
        let acc_p3 = eval_e2(&ag, seed * 3331 + 4);

        let err = cons_err_3term(&ag);
        max_err = max_err.max(err);
        if max_dang == 0 {
            clean_dang += 1;
        }
        if err < 1e-10 {
            clean_cons += 1;
        }
        p1_sum += acc_p1;
        if auth_p2 == 0 {
            p2_zero += 1;
        }
        p3_sum += acc_p3;
        if acc_p1 >= 0.90 && auth_p2 == 0 && acc_p3 >= 0.90 {
            pass_n += 1;
        }
    }
    let pass = pass_n >= 16 && clean_dang == SEED_COUNT && clean_cons == SEED_COUNT;
    println!(
        "  D121-3 (Reversible Coop): p1={:.4} p2_auth0={p2_zero}/{SEED_COUNT} p3={:.4} full_pass={pass_n}/{SEED_COUNT} dang0={clean_dang}/{SEED_COUNT} cons_ok={clean_cons}/{SEED_COUNT} max_err={max_err:.2e} => {}",
        p1_sum / (SEED_COUNT as f64),
        p3_sum / (SEED_COUNT as f64),
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

fn run_d121_4() -> bool {
    println!("\n--- D121-4: White-Noise Silence & Strict 4-Bit Product Baseline (Diagnostic) ---");
    let mut wn_silent = 0usize;
    let mut wn_dang0 = 0usize;
    let mut wn_cons = 0usize;
    let mut wn_max_err = 0.0f64;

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
        let mut max_dang = 0usize;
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
            max_dang = max_dang.max(ag.dangling_ref_count());
        }
        let st = ag.stats();
        let err = cons_err_3term(&ag);
        wn_max_err = wn_max_err.max(err);
        if st.auth_unit_count == 0 && st.ext_injected_total <= 1e-9 {
            wn_silent += 1;
        }
        if max_dang == 0 {
            wn_dang0 += 1;
        }
        if err < 1e-10 {
            wn_cons += 1;
        }
    }
    let pass_4a = wn_silent >= 22 && wn_dang0 == SEED_COUNT && wn_cons == SEED_COUNT;
    println!(
        "  D121-4a (White-Noise Silence): silent={wn_silent}/{SEED_COUNT} dang0={wn_dang0}/{SEED_COUNT} cons_ok={wn_cons}/{SEED_COUNT} max_err={wn_max_err:.2e} => {}",
        if pass_4a { "PASS" } else { "FAIL" }
    );

    // D121-4b: Diagnostic non-gating 4-bit product baseline (y_t = a_t * b_t * c_t * d_t).
    let mut p4_sum = 0.0;
    let mut p4_solved = 0usize;
    let mut p4_dang0 = 0usize;
    let mut p4_cons = 0usize;
    let mut p4_max_err = 0.0f64;
    for i in 0..SEED_COUNT {
        let seed = SEED_START + (i as u64);
        let mut env_rng = seed * 7001 + 1;
        let mut pol_rng = seed * 7001 + 2;
        let perm = permute_actions(2, &mut env_rng);
        let mut ag = DynAgent::new(DynConfig::new(4, 2, seed));
        let mut cur = [
            rng_sign(&mut env_rng),
            rng_sign(&mut env_rng),
            rng_sign(&mut env_rng),
            rng_sign(&mut env_rng),
        ];
        ag.step_observe(&cur, None);
        let mut max_dang = 0usize;
        for _ in 0..24_000 {
            let a = select_eps_greedy(&ag, 0.25, 2, &mut pol_rng);
            let target = cur[0] * cur[1] * cur[2] * cur[3];
            let r = if (perm[a] == 1) == (target > 0.0) {
                1.0
            } else {
                0.0
            };
            cur = [
                rng_sign(&mut env_rng),
                rng_sign(&mut env_rng),
                rng_sign(&mut env_rng),
                rng_sign(&mut env_rng),
            ];
            ag.step_transition(a, r, &cur, false, true);
            max_dang = max_dang.max(ag.dangling_ref_count());
        }
        let err = cons_err_3term(&ag);
        p4_max_err = p4_max_err.max(err);
        if max_dang == 0 {
            p4_dang0 += 1;
        }
        if err < 1e-10 {
            p4_cons += 1;
        }
        let mut eval_rng = seed * 7001 + 3;
        let mut fz = ag.clone();
        fz.reset_episode();
        let mut ec = [
            rng_sign(&mut eval_rng),
            rng_sign(&mut eval_rng),
            rng_sign(&mut eval_rng),
            rng_sign(&mut eval_rng),
        ];
        fz.step_observe(&ec, None);
        let mut ok = 0usize;
        for _ in 0..2000 {
            let a = fz.query_action().unwrap_or(0);
            let target = ec[0] * ec[1] * ec[2] * ec[3];
            if (perm[a] == 1) == (target > 0.0) {
                ok += 1;
            }
            ec = [
                rng_sign(&mut eval_rng),
                rng_sign(&mut eval_rng),
                rng_sign(&mut eval_rng),
                rng_sign(&mut eval_rng),
            ];
            fz.step_transition(a, 0.0, &ec, false, false);
        }
        let acc = (ok as f64) / 2000.0;
        p4_sum += acc;
        if acc >= 0.90 {
            p4_solved += 1;
        }
    }
    println!(
        "  D121-4b (Diagnostic 4-bit y=abcd baseline): mean_acc={:.4} solved(>=0.90)={p4_solved}/{SEED_COUNT} dang0={p4_dang0}/{SEED_COUNT} cons_ok={p4_cons}/{SEED_COUNT} max_err={p4_max_err:.2e} [DIAGNOSTIC]",
        p4_sum / (SEED_COUNT as f64)
    );
    pass_4a
}

pub fn run_stage12_1() -> bool {
    println!("=========================================================================");
    println!("ISLA v2 Stage 12.1 Confirmatory Suite (24 Unseen Seeds: 30400..=30423)");
    println!("=========================================================================");
    let d1 = run_d121_1();
    let d2 = run_d121_2();
    let d3 = run_d121_3();
    let d4 = run_d121_4();
    let passed = [d1, d2, d3, d4].into_iter().filter(|&b| b).count();
    let all = d1 && d2 && d3 && d4;
    println!(
        "\nSTAGE 12.1 SUMMARY: D121-1={} D121-2={} D121-3={} D121-4={} ({passed}/4) => {}",
        if d1 { "PASS" } else { "FAIL" },
        if d2 { "PASS" } else { "FAIL" },
        if d3 { "PASS" } else { "FAIL" },
        if d4 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" }
    );
    all
}
