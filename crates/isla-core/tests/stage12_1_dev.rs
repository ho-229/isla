//! Stage 12.1 development-only integrity & baseline contract tests (`8350..=8379`).
//! Confirmatory unseen seeds (`30400..=30423`) are never touched here.

use isla_core::{DynAgent, DynConfig, SignedSrc, Src};

#[inline]
fn rng_u64(s: &mut u64) -> u64 {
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
fn rng_f64(s: &mut u64) -> f64 {
    ((rng_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { 1.0 } else { -1.0 }
}

fn permute_actions(act_dim: usize, rng: &mut u64) -> Vec<usize> {
    let mut p: Vec<usize> = (0..act_dim).collect();
    for i in (1..act_dim).rev() {
        let j = (rng_u64(rng) as usize) % (i + 1);
        p.swap(i, j);
    }
    p
}

fn select_eps_greedy(ag: &DynAgent, eps: f64, act_dim: usize, policy_rng: &mut u64) -> usize {
    if rng_f64(policy_rng) < eps {
        (rng_u64(policy_rng) as usize) % act_dim
    } else {
        ag.query_action()
            .unwrap_or_else(|| (rng_u64(policy_rng) as usize) % act_dim)
    }
}

fn conservation_err(ag: &DynAgent) -> f64 {
    let st = ag.stats();
    (st.energy_gained_total + st.pass_buf_total + st.evicted_pass_buf_total - st.ext_injected_total)
        .abs()
}

#[test]
fn dev121_0_dead_cycle_gc_and_zero_dangling() {
    let mut cfg = DynConfig::new(2, 2, 8350);
    cfg.max_units = 2;
    cfg.grace_steps = 40;
    cfg.mutate_interval = 10;
    let mut ag = DynAgent::new(cfg);
    let u1 = ag.add_unit(
        SignedSrc::new(Src::Unit(2), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        0.5,
    );
    let u2 = ag.add_unit(
        SignedSrc::new(Src::Unit(u1), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        0.5,
    );
    assert_eq!((u1, u2), (1, 2));
    assert_eq!(ag.dangling_ref_count(), 0);
    let mut rng = 8351u64;
    ag.step_observe(&[1.0, -1.0], None);
    for _ in 0..800 {
        let a = (rng_u64(&mut rng) as usize) % 2;
        let r = if (rng_u64(&mut rng) & 1) == 0 {
            1.0
        } else {
            0.0
        };
        ag.step_transition(a, r, &[rng_sign(&mut rng), rng_sign(&mut rng)], false, true);
        assert_eq!(ag.dangling_ref_count(), 0);
    }
    assert!(ag.stats().evictions_total >= 2);
    assert!(conservation_err(&ag) < 1e-11);
}

#[test]
fn dev121_1_three_way_trophic_strict_50_ceiling() {
    let run_arm = |seed: u64, trophic: bool, shuffle: bool| -> (f64, usize, f64) {
        let mut env_rng = seed * 3001 + 1;
        let mut pol_rng = seed * 3001 + 2;
        let perm = permute_actions(2, &mut env_rng);
        let mut cfg = DynConfig::new(2, 2, seed);
        cfg.enable_gating = false; // strict 50.0% 1-unit ceiling
        cfg.enable_trophic_credit = trophic;
        cfg.shuffle_trophic_recipient = shuffle;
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
            assert_eq!(ag.dangling_ref_count(), 0);
        }
        let err = conservation_err(&ag);
        assert!(err < 1e-10, "conservation err={err:e}");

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
        let fed = ag
            .units()
            .iter()
            .filter(|u| u.trophic_in_total > 1.0)
            .count();
        (ok as f64 / 2000.0, fed, err)
    };

    let mut norm_sum = 0.0;
    let mut shuf_sum = 0.0;
    let mut off_sum = 0.0;
    for seed in 8352..8358u64 {
        let (a_norm, fed_norm, _) = run_arm(seed, true, false);
        let (a_shuf, _, _) = run_arm(seed, true, true);
        let (a_off, fed_off, _) = run_arm(seed, false, false);
        assert!(fed_norm >= 1);
        assert_eq!(fed_off, 0);
        norm_sum += a_norm;
        shuf_sum += a_shuf;
        off_sum += a_off;
    }
    let m_norm = norm_sum / 6.0;
    let m_shuf = shuf_sum / 6.0;
    let m_off = off_sum / 6.0;
    assert!(
        m_norm >= 0.90 && m_norm >= m_shuf + 0.15 && m_norm >= m_off + 0.15,
        "3-way trophic failed: norm={m_norm:.3} shuf={m_shuf:.3} off={m_off:.3}"
    );
}

#[test]
fn dev121_2_reversible_dissolution_and_recovery() {
    let mut pass_n = 0usize;
    for seed in 8360..8366u64 {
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
            ok as f64 / 1500.0
        };

        let mut c_prev = rng_sign(&mut env_rng);
        let mut c_cur = rng_sign(&mut env_rng);
        let mut y_cur = rng_sign(&mut env_rng);
        ag.step_observe(&[c_cur, y_cur], None);

        // Phase 1: learn y_t * c_{t-1}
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
            assert_eq!(ag.dangling_ref_count(), 0);
        }
        let acc_p1 = eval_e2(&ag, seed * 3331 + 3);

        // Phase 2: unpredictable white-noise regime -> cooperative chain dissolves cleanly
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
            assert_eq!(ag.dangling_ref_count(), 0);
        }
        let auth_p2 = ag.stats().auth_unit_count;

        // Phase 3: law returns -> re-establish cooperative chain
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
            assert_eq!(ag.dangling_ref_count(), 0);
        }
        let acc_p3 = eval_e2(&ag, seed * 3331 + 4);
        assert!(conservation_err(&ag) < 1e-10);
        if acc_p1 >= 0.90 && auth_p2 == 0 && acc_p3 >= 0.90 {
            pass_n += 1;
        }
    }
    assert!(
        pass_n >= 4,
        "reversible dissolution/recovery pass={pass_n}/6"
    );
}
