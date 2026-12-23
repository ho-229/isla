//! Stage 13.1 Development Empirical Suite (dev seeds `9100..=9189` ONLY — strictly disjoint from
//! unseen confirmatory seeds `31300..=31323`).
//!
//! Covers:
//! - `dev131_1`: Stage 13.0 P0-A eviction compensation, P0-B periodic-terminal sensory discovery,
//!   P1 `RolloutStep::pred_obs == None`, and full-scale (`0.01x..100x`) + 5%-sparse WN silence.
//! - `dev131_2`: 9-encoding continuous inertial 16-step rollout (all errors converted back to
//!   physical units, zero linear-copy boost) + non-gating mid-life `1x -> 4x` scale-jump diagnostic.
//! - `dev131_3`: Finite-capacity `cap = 1` competition: (a) reliability upgrade (`R^2 36% -> 81%`),
//!   (a') amplitude ruler-swap invariance (`0.4` vs `1.0`), (b) persistent behavioral protection
//!   under exploration drop (`eps = 0.01`) + clean revocation under white-noise phase, and (c) P0
//!   unbiased `pred_swap_stat` sampling counterexample (`80%` vs `20%` disjoint coverage).
//! - `dev131_4`: Position-only (`obs = [p_t]`, hidden velocity) zero-reward world model -> frozen
//!   `RolloutView` counterfactual braking pair (+ causal memory ablation) AND real 256-step
//!   closed-loop MPC goal-switching (`+0.45 -> -0.45`).

use isla_core::dynamics::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig};
use isla_core::save_bytes;
use isla_lab::par_map_seeds;

const N_SEEDS: usize = 16;

#[inline]
fn rng_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn rng_f64(state: &mut u64) -> f64 {
    ((rng_u64(state) >> 11) as f64) / ((1u64 << 53) as f64)
}

#[inline]
fn rng_sign(state: &mut u64) -> f64 {
    if (rng_u64(state) & 1) == 0 { 1.0 } else { -1.0 }
}

fn sample_p(probs: &[f64], rng: &mut u64) -> usize {
    let mut u = rng_f64(rng);
    for (i, &p) in probs.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): 1a asserts pre-13.9 global-mean intercept drift on unexecuted action, replaced by fixed-origin contract_preserving_origin"]
fn dev131_1_bugs_and_full_scale_wn_silence() {
    // 1a: P0-A evict_cone exact intercept compensation when a root starves and cone-evicts an active child.
    for (label, trophic_share, flip_prob) in [
        ("Trophic-OFF Strong", 0.0, 0.0),
        ("Default Weak SNR  ", 0.45, 0.42),
    ] {
        let mut evicted_cases = 0usize;
        let mut max_comp_err = 0.0f64;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9100 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 3;
            cfg.max_active_units = 2;
            cfg.grace_steps = 400;
            cfg.mutate_interval = 4;
            cfg.enable_gating = false;
            cfg.trophic_share = trophic_share;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_root = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_child = ag.add_unit(
                SignedSrc::new(Src::Unit(u_root), false),
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                0.5,
                false,
            );
            let mut er = seed * 1009 + 1;
            let mut o = [rng_sign(&mut er), rng_sign(&mut er)];
            ag.step_observe(&o, None);
            let mut child_ever_active = false;
            let mut evict_err = None;
            for _ in 0..4_000usize {
                let a = (rng_u64(&mut er) & 1) as usize;
                let prod = o[0] * o[1];
                let fp = if trophic_share > 0.0 && !child_ever_active {
                    0.10
                } else {
                    flip_prob
                };
                let good = (a == 1) == (prod > 0.0);
                let noisy = rng_f64(&mut er) < fp;
                let r = f64::from(good ^ noisy);
                let prev_ids: Vec<u64> = ag
                    .units()
                    .into_iter()
                    .filter(|u| u.c > 0.0)
                    .map(|u| u.id)
                    .collect();
                if prev_ids.contains(&u_child) {
                    child_ever_active = true;
                }
                let child_info_before = ag.units().into_iter().find(|u| u.id == u_child);
                let q_at_mean = if prev_ids == [u_child]
                    && let Some(ci) = child_info_before.as_ref()
                {
                    let bm = (1.0 / ((ci.age + 1) as f64)).max(0.005);
                    let x_mean_after = ci.x_mean + bm * (ci.state - ci.x_mean);
                    let mut probe = ag.clone();
                    probe.set_unit_state(u_child, x_mean_after);
                    Some((probe.query_reward(0), probe.query_reward(1)))
                } else {
                    None
                };
                let no = [rng_sign(&mut er), rng_sign(&mut er)];
                ag.step_transition(a, r, &no, false, true);
                o = no;
                let child_gone = !ag.units().iter().any(|u| u.id == u_child);
                if child_gone && let Some((q0_ref, q1_ref)) = q_at_mean {
                    let other_a = 1 - a;
                    let ref_q = if other_a == 0 { q0_ref } else { q1_ref };
                    let now_q = ag.query_reward(other_a);
                    let err = (now_q - ref_q).abs();
                    evict_err = Some(err);
                    break;
                }
            }
            evict_err
        });
        for err_opt in rows {
            if let Some(err) = err_opt {
                max_comp_err = max_comp_err.max(err);
                evicted_cases += 1;
            }
        }
        eprintln!(
            "  dev131_1a [P0-A Evict {label}]: evicted={evicted_cases}/{N_SEEDS} | max_comp_err={max_comp_err:.3e}"
        );
        assert!(max_comp_err < 1e-10, "P0-A compensation err={max_comp_err}");
    }

    // 1b: P0-B periodic terminal frames (`every 16 steps`) never drop sensory learning with `predict_obs=true`.
    let mut rmse_sum = 0.0;
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9100 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 4;
        cfg.predict_obs = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 1091 + 1;
        let mut p = 0.0f64;
        let mut v = 0.0f64;
        ag.step_observe(&[p, v], None);
        for t in 0..4_096usize {
            let a = (rng_u64(&mut er) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            v = 0.8 * v + 0.2 * u;
            p = 0.7 * p + 0.3 * v;
            let term = t % 16 == 15;
            ag.step_transition(a, 0.0, &[p, v], term, true);
            if term {
                p = 0.0;
                v = 0.0;
                ag.step_observe(&[p, v], None);
            }
        }
        // Check 1-step sensory accuracy after periodic-terminal training
        let mut sq = 0.0;
        for _ in 0..64 {
            let a = (rng_u64(&mut er) & 1) as usize;
            let po = ag.query_next_obs(a).unwrap();
            let u = if a == 1 { 1.0 } else { -1.0 };
            v = 0.8 * v + 0.2 * u;
            p = 0.7 * p + 0.3 * v;
            sq += (po[0] - p).powi(2) + (po[1] - v).powi(2);
            ag.step_transition(a, 0.0, &[p, v], false, false);
        }
        sq
    });
    for sq in rows {
        rmse_sum += (sq / 128.0).sqrt() / (N_SEEDS as f64);
    }
    eprintln!("  dev131_1b [P0-B Periodic-Term Sens]: rmse_1step={rmse_sum:.6}");
    assert!(rmse_sum < 0.03, "periodic terminal sensory rmse={rmse_sum}");

    // 1c: P1 explicit RolloutStep::pred_obs == None when predict_obs=false or act OOB.
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, 9100);
        cfg.predict_obs = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        ag.step_observe(&[0.3, -0.4], None);
        let snap = save_bytes(&ag).unwrap();
        let mut rv = ag.start_rollout();
        assert!(rv.step(0).pred_obs.is_none());
        assert!(rv.step_with_obs(1, &[0.5, 0.5]).pred_obs.is_none());
        assert_eq!(snap, save_bytes(&ag).unwrap());
    }

    // 1d: Full-scale continuous WN silence (`0.01x..100x`) + discrete fair & 5%-sparse WN silence.
    for (label, obs_dim, act_dim, pred_obs, scale, sparse) in [
        ("Cont WN 0.01x   ", 4, 2, true, 0.01, false),
        ("Cont WN 0.1x    ", 4, 2, true, 0.1, false),
        ("Cont WN 1x      ", 4, 2, true, 1.0, false),
        ("Cont WN 4x      ", 4, 2, true, 4.0, false),
        ("Cont WN 100x    ", 4, 2, true, 100.0, false),
        ("Disc 5ch-2a Fair", 5, 2, false, 1.0, false),
        ("Disc 5ch-3a 5%Sp", 5, 3, false, 1.0, true),
    ] {
        let mut silent = 0usize;
        let mut max_c = 0.0f64;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9100 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(obs_dim, act_dim, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 4;
            cfg.predict_obs = pred_obs;
            cfg.enable_adaptive_rls = sparse;
            cfg.enable_adaptive_alpha = sparse;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 1301 + 1;
            let mut pr = seed * 1301 + 2;
            let mk = |r: &mut u64| -> Vec<f64> {
                (0..obs_dim)
                    .map(|_| {
                        if pred_obs {
                            scale * (2.0 * rng_f64(r) - 1.0)
                        } else {
                            rng_sign(r)
                        }
                    })
                    .collect()
            };
            let o0 = mk(&mut er);
            ag.step_observe(&o0, None);
            for _ in 0..4_000 {
                let (ps, _) = ag.query_action_policy(0.20);
                let a = sample_p(&ps, &mut pr);
                let r = if pred_obs {
                    0.0
                } else if sparse {
                    if rng_f64(&mut er) < 0.05 { 1.0 } else { 0.0 }
                } else {
                    (rng_u64(&mut er) & 1) as f64
                };
                let no = mk(&mut er);
                ag.step_transition_with_policy(a, Some(&ps), r, &no, false, true);
            }
            let st = ag.stats();
            (
                st.max_c_seen,
                st.max_c_seen == 0.0 && st.active_steps_total == 0,
            )
        });
        for (mc, is_silent) in rows {
            max_c = max_c.max(mc);
            if is_silent {
                silent += 1;
            }
        }
        eprintln!("  dev131_1d [{label}]: silent={silent}/{N_SEEDS} | max_c={max_c:.3}");
    }
}

#[test]
fn dev131_2_cross_encoding_inertial_rollout() {
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    #[derive(Clone, Copy)]
    enum Enc {
        Scale(f64),
        Shift01,
        Shift45,
        Refl45,
        Rot45,
        Dist4,
    }
    let encode = |enc: Enc, p: f64, v: f64, er: &mut u64| -> Vec<f64> {
        match enc {
            Enc::Scale(sc) => vec![sc * p, sc * v],
            Enc::Shift01 => vec![0.5 + 0.5 * p, 0.5 + 0.5 * v],
            Enc::Shift45 => vec![4.5 + 0.5 * p, 4.5 + 0.5 * v],
            Enc::Refl45 => vec![inv_s2 * (p + v), inv_s2 * (p - v)],
            Enc::Rot45 => vec![inv_s2 * (p - v), inv_s2 * (p + v)],
            Enc::Dist4 => vec![
                p,
                v,
                2.0 * rng_f64(er) - 1.0,
                2.0 * rng_f64(er) - 1.0,
                2.0 * rng_f64(er) - 1.0,
                2.0 * rng_f64(er) - 1.0,
            ],
        }
    };
    let decode_phys = |enc: Enc, o: &[f64]| -> (f64, f64) {
        match enc {
            Enc::Scale(sc) => (o[0] / sc, o[1] / sc),
            Enc::Shift01 => (2.0 * (o[0] - 0.5), 2.0 * (o[1] - 0.5)),
            Enc::Shift45 => (2.0 * (o[0] - 4.5), 2.0 * (o[1] - 4.5)),
            Enc::Refl45 => (inv_s2 * (o[0] + o[1]), inv_s2 * (o[0] - o[1])),
            Enc::Rot45 => (inv_s2 * (o[0] + o[1]), inv_s2 * (o[1] - o[0])),
            Enc::Dist4 => (o[0], o[1]),
        }
    };

    for (label, enc, obs_dim) in [
        ("1x [-1,1]       ", Enc::Scale(1.0), 2usize),
        ("0.5x [-0.5,0.5] ", Enc::Scale(0.5), 2),
        ("0.1x [-0.1,0.1] ", Enc::Scale(0.1), 2),
        ("4x [-4,4]       ", Enc::Scale(4.0), 2),
        ("[0, 1] shifted  ", Enc::Shift01, 2),
        ("[+4,+5] shifted ", Enc::Shift45, 2),
        ("45-deg refl(-1) ", Enc::Refl45, 2),
        ("45-deg rot (+1) ", Enc::Rot45, 2),
        ("1x + 4 distract ", Enc::Dist4, 6),
    ] {
        let mut r1_sum = 0.0;
        let mut r16_vals = Vec::with_capacity(N_SEEDS);
        let mut sust_sum = 0.0;
        let mut isolated = 0usize;
        let mut sc0_last = 1.0f64;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9116 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(obs_dim, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = true;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 2011 + 1;
            let mut dr = seed * 2011 + 99;
            let mut p = 0.0f64;
            let mut v = 0.0f64;
            ag.step_observe(&encode(enc, p, v, &mut dr), None);
            for _ in 0..8_192 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let u = if a == 1 { 1.0 } else { -1.0 };
                v = 0.8 * v + 0.2 * u;
                p = 0.7 * p + 0.3 * v;
                ag.step_transition(a, 0.0, &encode(enc, p, v, &mut dr), false, true);
            }
            let sc0 = ag.obs_scales()[0];
            let mut eval_ag = ag.clone();
            let snap_mb = eval_ag.model_bytes().unwrap();
            let mut ok_iso = true;
            let mut sq1 = 0.0;
            let mut sq16 = 0.0;
            for _ in 0..64 {
                let snap_full = save_bytes(&eval_ag).unwrap();
                let mut plan = [0usize; 16];
                for a in &mut plan {
                    *a = (rng_u64(&mut er) & 1) as usize;
                }
                let steps = eval_ag.rollout_plan(&plan);
                if snap_full != save_bytes(&eval_ag).unwrap() {
                    ok_iso = false;
                }
                let mut tp = p;
                let mut tv = v;
                for (k, (&a, st)) in plan.iter().zip(steps.iter()).enumerate() {
                    let po = st.pred_obs.as_ref().unwrap();
                    let (pp, pv) = decode_phys(enc, po);
                    let u = if a == 1 { 1.0 } else { -1.0 };
                    tv = 0.8 * tv + 0.2 * u;
                    tp = 0.7 * tp + 0.3 * tv;
                    let e2 = (pp - tp).powi(2) + (pv - tv).powi(2);
                    if k == 0 {
                        sq1 += e2;
                    }
                    sq16 += e2;
                }
                let a0 = plan[0];
                let u0 = if a0 == 1 { 1.0 } else { -1.0 };
                v = 0.8 * v + 0.2 * u0;
                p = 0.7 * p + 0.3 * v;
                eval_ag.step_transition(a0, 0.0, &encode(enc, p, v, &mut dr), false, false);
            }
            // Sustained constant-force step-16 test (u = +1 x16 and u = -1 x16)
            let mut sq_s = 0.0;
            for act_const in [0usize, 1usize] {
                let plan = [act_const; 16];
                let steps = eval_ag.rollout_plan(&plan);
                let mut tp = p;
                let mut tv = v;
                let u = if act_const == 1 { 1.0 } else { -1.0 };
                for _ in 0..16 {
                    tv = 0.8 * tv + 0.2 * u;
                    tp = 0.7 * tp + 0.3 * tv;
                }
                let po16 = steps[15].pred_obs.as_ref().unwrap();
                let (pp, pv) = decode_phys(enc, po16);
                sq_s += (pp - tp).powi(2) + (pv - tv).powi(2);
            }
            if snap_mb != eval_ag.model_bytes().unwrap() {
                ok_iso = false;
            }
            (
                sc0,
                ok_iso,
                (sq1 / (2.0 * 64.0)).sqrt(),
                (sq16 / (2.0 * 64.0 * 16.0)).sqrt(),
                (sq_s / 4.0).sqrt(),
            )
        });
        for (sc0, ok_iso, r1, seed_r16, sust) in rows {
            sc0_last = sc0;
            if ok_iso {
                isolated += 1;
            }
            r1_sum += r1 / (N_SEEDS as f64);
            r16_vals.push(seed_r16);
            sust_sum += sust / (N_SEEDS as f64);
        }
        r16_vals.sort_by(|a, b| a.total_cmp(b));
        let r16_mean = r16_vals.iter().sum::<f64>() / (N_SEEDS as f64);
        let r16_med = 0.5 * (r16_vals[N_SEEDS / 2 - 1] + r16_vals[N_SEEDS / 2]);
        let r16_max = r16_vals[N_SEEDS - 1];
        let gt_01 = r16_vals.iter().filter(|&&v| v > 0.1).count();
        eprintln!(
            "  dev131_2a [{label}]: 1s={r1_sum:.5} | 16s mean={r16_mean:.5} med={r16_med:.5} max={r16_max:.5} (>0.1:{gt_01}/{N_SEEDS}) | sust={sust_sum:.5} | sc0={sc0_last:.0} | iso={isolated}/{N_SEEDS}"
        );
        assert_eq!(isolated, N_SEEDS);
    }

    // 2b: Non-gating mid-life sudden scale jump diagnostic (`1x -> 4x` at step 4,096).
    let mut pre_r16 = 0.0;
    let mut jump_imm = 0.0;
    let mut post_1k = 0.0;
    let mut post_4k = 0.0;
    let mut final_sc = 0.0;
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9116 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 2089 + 1;
        let mut p = 0.0f64;
        let mut v = 0.0f64;
        ag.step_observe(&[p, v], None);
        let eval_16 = |ag: &UnifiedDynAgent, p0: f64, v0: f64, sc: f64, er: &mut u64| -> f64 {
            let mut sq = 0.0;
            for _ in 0..16 {
                let mut plan = [0usize; 16];
                for a in &mut plan {
                    *a = (rng_u64(er) & 1) as usize;
                }
                let steps = ag.rollout_plan(&plan);
                let mut tp = p0;
                let mut tv = v0;
                for (&a, st) in plan.iter().zip(steps.iter()) {
                    let po = st.pred_obs.as_ref().unwrap();
                    let u = if a == 1 { 1.0 } else { -1.0 };
                    tv = 0.8 * tv + 0.2 * u;
                    tp = 0.7 * tp + 0.3 * tv;
                    sq += (po[0] / sc - tp).powi(2) + (po[1] / sc - tv).powi(2);
                }
            }
            (sq / (2.0 * 16.0 * 16.0)).sqrt()
        };
        let mut sq_imm = 0.0;
        let mut r_pre = 0.0;
        let mut r_1k = 0.0;
        let mut r_4k = 0.0;
        for t in 0..8_192usize {
            let sc = if t < 4_096 { 1.0 } else { 4.0 };
            let a = (rng_u64(&mut er) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            v = 0.8 * v + 0.2 * u;
            p = 0.7 * p + 0.3 * v;
            if (4_096..4_128).contains(&t) {
                let po = ag.query_next_obs(a).unwrap();
                sq_imm += (po[0] / sc - p).powi(2) + (po[1] / sc - v).powi(2);
            }
            ag.step_transition(a, 0.0, &[sc * p, sc * v], false, true);
            if t == 4_095 {
                let mut ee = er ^ 0x111;
                r_pre = eval_16(&ag, p, v, 1.0, &mut ee);
            } else if t == 5_119 {
                let mut ee = er ^ 0x222;
                r_1k = eval_16(&ag, p, v, 4.0, &mut ee);
            } else if t == 8_191 {
                let mut ee = er ^ 0x333;
                r_4k = eval_16(&ag, p, v, 4.0, &mut ee);
            }
        }
        (r_pre, r_1k, r_4k, sq_imm, ag.obs_scales()[0])
    });
    for (r_pre, r_1k, r_4k, sq_imm, sc_end) in rows {
        pre_r16 += r_pre / (N_SEEDS as f64);
        post_1k += r_1k / (N_SEEDS as f64);
        post_4k += r_4k / (N_SEEDS as f64);
        jump_imm += (sq_imm / 64.0).sqrt() / (N_SEEDS as f64);
        final_sc += sc_end / (N_SEEDS as f64);
    }
    eprintln!(
        "  dev131_2b [Diag Jump 1x->4x ]: pre16={pre_r16:.5} | imm32_1s={jump_imm:.5} | +1k_16s={post_1k:.5} | +4k_16s={post_4k:.5} | avg_sc={final_sc:.2}"
    );
}

#[test]
fn dev131_3_finite_capacity_competition() {
    // 3a: Reliability upgrade at cap=1 (same amplitude & marginal, zero reward, WITH uniform policy probs!)
    // s0: 80/20 copy (R^2 = 36%) throughout; s1: noise 0..4000 (R^2 = 0%), then 95/5 copy (R^2 = 81%) 4000..12000.
    let mut p1_s0 = 0usize;
    let mut p2_s1 = 0usize;
    let mut p2_s0_alive = 0usize;
    let mut swaps_sum = 0.0;
    let mut p1_mse0 = 0.0;
    let mut p2_mse1 = 0.0;
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9132 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 1;
        cfg.predict_obs = true;
        cfg.enable_action_value = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 3011 + 1;
        let mut o = [rng_sign(&mut er), rng_sign(&mut er)];
        ag.step_observe(&o, None);
        let ps = [0.5, 0.5];
        let mut p1_errs = Vec::with_capacity(500);
        let mut p2_errs = Vec::with_capacity(500);
        let mut uses_s0 = false;
        for t in 0..12_000usize {
            let a = (rng_u64(&mut er) & 1) as usize;
            let no0 = if rng_f64(&mut er) < 0.80 { o[0] } else { -o[0] };
            let no1 = if t < 4_000 {
                rng_sign(&mut er)
            } else if rng_f64(&mut er) < 0.95 {
                o[1]
            } else {
                -o[1]
            };
            let no = [no0, no1];
            if (3_500..4_000).contains(&t) {
                let po = ag.query_next_obs(a).unwrap();
                p1_errs.push((po[0] - no[0]).powi(2));
            }
            if (11_500..12_000).contains(&t) {
                let po = ag.query_next_obs(a).unwrap();
                p2_errs.push((po[1] - no[1]).powi(2));
            }
            ag.step_transition_with_policy(a, Some(&ps), 0.0, &no, false, true);
            o = no;
            if t == 3_999 {
                uses_s0 = ag
                    .units()
                    .iter()
                    .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(0) || u.k.src == Src::Obs(0)));
            }
        }
        let units = ag.units();
        let active_s1 = units
            .iter()
            .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)));
        let alive_s0 = units
            .iter()
            .any(|u| u.j.src == Src::Obs(0) || u.k.src == Src::Obs(0));
        (
            uses_s0,
            active_s1,
            alive_s0,
            ag.stats().swaps_total,
            p1_errs,
            p2_errs,
        )
    });
    for (uses_s0, active_s1, alive_s0, swaps, p1_errs, p2_errs) in rows {
        for e2 in p1_errs {
            p1_mse0 += e2 / (500.0 * (N_SEEDS as f64));
        }
        for e2 in p2_errs {
            p2_mse1 += e2 / (500.0 * (N_SEEDS as f64));
        }
        if uses_s0 {
            p1_s0 += 1;
        }
        if active_s1 {
            p2_s1 += 1;
        }
        if alive_s0 {
            p2_s0_alive += 1;
        }
        swaps_sum += (swaps as f64) / (N_SEEDS as f64);
    }
    eprintln!(
        "  dev131_3a  [Reliability 36%->81%]: p1_s0={p1_s0}/{N_SEEDS} | p2_s1={p2_s1}/{N_SEEDS} | s0_alive={p2_s0_alive}/{N_SEEDS} | swaps={swaps_sum:.2} | p1_mse0={p1_mse0:.3} | p2_mse1={p2_mse1:.3}"
    );

    // 3a': Amplitude ruler-swap control (0.4 vs 1.0, both deterministic R^2 = 100%, zero reward, cap=1).
    let mut win_s0_a = 0usize;
    let mut win_s1_a = 0usize;
    let mut win_s0_b = 0usize;
    let mut win_s1_b = 0usize;
    let mut same_choice = 0usize;
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9132 + (s as u64);
        let run_arm = |amp0: f64, amp1: f64| -> Option<usize> {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 1;
            cfg.predict_obs = true;
            cfg.enable_action_value = true;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 3089 + 1;
            let mut s0 = rng_sign(&mut er);
            let mut s1 = rng_sign(&mut er);
            ag.step_observe(&[amp0 * s0, amp1 * s1], None);
            let ps = [0.5, 0.5];
            for _ in 0..6_000 {
                let a = (rng_u64(&mut er) & 1) as usize;
                let ns0 = -s0;
                let ns1 = if a == 1 { s1 } else { -s1 };
                s0 = ns0;
                s1 = ns1;
                ag.step_transition_with_policy(
                    a,
                    Some(&ps),
                    0.0,
                    &[amp0 * s0, amp1 * s1],
                    false,
                    true,
                );
            }
            let act_u = ag.units().into_iter().find(|u| u.c > 0.0)?;
            if act_u.j.src == Src::Obs(0) || act_u.k.src == Src::Obs(0) {
                Some(0)
            } else if act_u.j.src == Src::Obs(1) || act_u.k.src == Src::Obs(1) {
                Some(1)
            } else {
                None
            }
        };
        let ca = run_arm(0.4, 1.0);
        let cb = run_arm(1.0, 0.4);
        (ca, cb)
    });
    for (ca, cb) in rows {
        if ca == Some(0) {
            win_s0_a += 1;
        } else if ca == Some(1) {
            win_s1_a += 1;
        }
        if cb == Some(0) {
            win_s0_b += 1;
        } else if cb == Some(1) {
            win_s1_b += 1;
        }
        if ca == cb {
            same_choice += 1;
        }
    }
    eprintln!(
        "  dev131_3a' [Ruler Swap 0.4 vs 1 ]: ArmA(0.4,1.0)=(s0:{win_s0_a},s1:{win_s1_a}) | ArmB(1.0,0.4)=(s0:{win_s0_b},s1:{win_s1_b}) | invariant={same_choice}/{N_SEEDS}"
    );

    // 3b: Persistent behavioral protection (cap=1, D action-relevant 75/25 [pred R^2=25% -> 0.0625]
    //     vs B deterministic background [pred R^2=100% -> 0.125, DOUBLE D's predictive gain!])
    // Phase 1 (0..5000, eps=0.20): D earns act_proven and blocks stronger-pred B.
    // Phase 2 (5000..9000, eps=0.01): IPW positivity stops (< 0.04) -> D MUST stay protected & active, B stays at c=0!
    // Phase 3 (9000..15000, eps=0.20, reward=50/50 WN): D revokes act_proven cleanly, B takes over cap=1!
    let mut p1_d = 0usize;
    let mut p2_same_id_all_steps = 0usize;
    let mut p2_b_alive = 0usize;
    let mut p2_acc = 0.0;
    let mut p3_still_prot = 0usize;
    let mut p3_b = 0usize;
    let rows =
        par_map_seeds(N_SEEDS, |s| {
            let seed = 9132 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 1;
            cfg.predict_obs = true;
            cfg.enable_action_value = true;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed * 3167 + 1;
            let mut pr = seed * 3167 + 2;
            let mut d_sig = rng_sign(&mut er);
            let mut b_sig = rng_sign(&mut er);
            ag.step_observe(&[d_sig, b_sig], None);
            let mut hits_p2 = 0.0;
            let mut cnt_p2 = 0.0;
            let mut p1_prot_id: Option<u64> = None;
            let mut p2_held_continuous = true;
            let mut p2_same = false;
            let mut p2_b = false;
            for t in 0..15_000usize {
                let eps = if (5_000..9_000).contains(&t) {
                    0.01
                } else {
                    0.20
                };
                let (ps, _) = ag.query_action_policy(eps);
                let a = sample_p(&ps, &mut pr);
                let want = usize::from(d_sig > 0.0);
                if (5_000..9_000).contains(&t) {
                    if a == want {
                        hits_p2 += 1.0;
                    }
                    cnt_p2 += 1.0;
                }
                let r = if t < 9_000 {
                    let good = a == want;
                    let noisy = rng_f64(&mut er) < 0.25;
                    f64::from(good ^ noisy)
                } else {
                    (rng_u64(&mut er) & 1) as f64
                };
                // d_sig is i.i.d. (unpredictable as obs[0]), b_sig is deterministic flip (R^2 = 100% as obs[1]!)
                d_sig = rng_sign(&mut er);
                b_sig = -b_sig;
                ag.step_transition_with_policy(a, Some(&ps), r, &[d_sig, b_sig], false, true);
                if t == 4_999 {
                    p1_prot_id = ag
                        .units()
                        .into_iter()
                        .find(|u| {
                            u.c > 0.0
                                && u.act_proven
                                && (u.j.src == Src::Obs(0) || u.k.src == Src::Obs(0))
                        })
                        .map(|u| u.id);
                } else if (5_000..9_000).contains(&t)
                    && let Some(pid) = p1_prot_id
                {
                    let still_ok = ag
                        .units()
                        .iter()
                        .any(|u| u.id == pid && u.c > 0.0 && u.act_proven);
                    if !still_ok {
                        p2_held_continuous = false;
                    }
                    if t == 8_999 {
                        if p2_held_continuous {
                            p2_same = true;
                        }
                        if ag.units().iter().any(|u| {
                            u.c == 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1))
                        }) {
                            p2_b = true;
                        }
                    }
                } else if t == 8_999
                    && ag
                        .units()
                        .iter()
                        .any(|u| u.c == 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)))
                {
                    p2_b = true;
                }
            }
            let end_u = ag.units();
            let end_prot = end_u.iter().any(|u| u.c > 0.0 && u.act_proven);
            let end_b = end_u
                .iter()
                .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)));
            (
                p1_prot_id.is_some(),
                p2_same,
                p2_b,
                end_prot,
                end_b,
                hits_p2 / cnt_p2,
            )
        });
    for (p1_ok, p2_same, p2_b, end_prot, end_b, acc2) in rows {
        if p1_ok {
            p1_d += 1;
        }
        if p2_same {
            p2_same_id_all_steps += 1;
        }
        if p2_b {
            p2_b_alive += 1;
        }
        if end_prot {
            p3_still_prot += 1;
        }
        if end_b {
            p3_b += 1;
        }
        p2_acc += acc2 / (N_SEEDS as f64);
    }
    eprintln!(
        "  dev131_3b  [Persist Act vs Bg   ]: p1_prot={p1_d}/{N_SEEDS} | p2_same_id_4k={p2_same_id_all_steps}/{p1_d} | p2_acc={p2_acc:.4} | p2_B_c0={p2_b_alive}/{N_SEEDS} | p3_prot={p3_still_prot}/{N_SEEDS} | p3_B={p3_b}/{N_SEEDS}"
    );
    assert_eq!(p2_same_id_all_steps, p1_d);
    assert_eq!(p3_still_prot, 0);

    // 3c: P0 Unbiased swap sampling counterexample (80% vs 20% disjoint coverage, zero evolution/action value).
    // Incumbent solves 80% of steps (`u_strong` = Obs(0), masked to 0 on 20%), challenger solves remaining 20%
    // (`u_weak` = Obs(1), masked to 0 on 80%). Weak challenger MUST NEVER replace 80% incumbent (0/16),
    // while 80% challenger MUST replace 20% incumbent (16/16, exactly 1 swap)!
    for (label, inc_is_strong) in [
        ("80% Inc vs 20% Cand", true),
        ("20% Inc vs 80% Cand", false),
    ] {
        let mut swapped_to_cand = 0usize;
        let mut swaps_tot = 0.0;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = 9132 + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 1, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 1;
            cfg.predict_obs = false;
            cfg.enable_evolution = false;
            cfg.enable_action_value = false;
            cfg.enable_gating = false;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_strong = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_weak = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let (inc_id, cand_id) = if inc_is_strong {
                (u_strong, u_weak)
            } else {
                (u_weak, u_strong)
            };
            let mut er = seed * 3313 + 1;
            let gen_step = |er: &mut u64, only_inc: bool| -> ([f64; 2], f64) {
                let sgn = rng_sign(er);
                let in_80 = if only_inc {
                    inc_is_strong
                } else {
                    rng_f64(er) < 0.80
                };
                let o = if in_80 { [sgn, 0.0] } else { [0.0, sgn] };
                let r = 0.5 + 0.5 * sgn;
                (o, r)
            };
            let (mut obs, mut cur_r) = gen_step(&mut er, true);
            ag.step_observe(&obs, None);
            // Warm up ONLY the incumbent signal first so `inc_id` takes the cap=1 slot cleanly
            for t in 0..5_000usize {
                let (no, nr) = gen_step(&mut er, t < 800);
                ag.step_transition(0, cur_r, &no, false, true);
                obs = no;
                cur_r = nr;
            }
            let _ = obs;
            let active_id = ag.units().into_iter().find(|u| u.c > 0.0).map(|u| u.id);
            (
                active_id == Some(cand_id),
                active_id == Some(inc_id) || active_id == Some(cand_id),
                ag.stats().swaps_total,
            )
        });
        for (is_cand, valid_id, swaps) in rows {
            if is_cand {
                swapped_to_cand += 1;
            }
            assert!(valid_id);
            swaps_tot += (swaps as f64) / (N_SEEDS as f64);
        }
        eprintln!(
            "  dev131_3c  [{label}]: swapped_to_cand={swapped_to_cand}/{N_SEEDS} | avg_swaps={swaps_tot:.2}"
        );
        if inc_is_strong {
            assert_eq!(
                swapped_to_cand, 0,
                "80% incumbent wrongly displaced by 20% cand"
            );
            assert!(swaps_tot < 0.01, "spurious thrashing swaps={swaps_tot}");
        } else {
            assert_eq!(
                swapped_to_cand, N_SEEDS,
                "20% incumbent failed to upgrade to 80% cand"
            );
        }
    }
}

#[test]
fn dev131_4_position_only_zero_reward_mpc() {
    // Genuinely underdamped position-only inertial world (`obs = [p_t]`, velocity `v_t` HIDDEN, ZERO reward):
    //   v_{t+1} = 0.92 * v_t + 0.08 * u_t
    //   p_{t+1} = 0.98 * p_t + 0.30 * v_{t+1}
    // Memoryless `sign(g - p)` overshoots strongly; accurate multi-step MPC must infer hidden velocity
    // from past positions/actions and brake early!
    const H: usize = 6;
    let phys_step = |p: f64, v: f64, a: usize| -> (f64, f64) {
        let u = if a == 1 { 1.0 } else { -1.0 };
        let nv = 0.92 * v + 0.08 * u;
        let np = 0.98 * p + 0.30 * nv;
        (np, nv)
    };
    let mpc_rollout = |ag: &UnifiedDynAgent, goal: f64, horizon: usize| -> usize {
        let n_plans = 1usize << horizon;
        let mut best_a0 = 0usize;
        let mut best_cost = f64::INFINITY;
        for mask in 0..n_plans {
            let mut rv = ag.start_rollout();
            let mut cost = 0.0;
            for k in 0..horizon {
                let a = (mask >> k) & 1;
                let st = rv.step(a);
                let pred_p = st.pred_obs.as_ref().map_or(0.0, |v| v[0]);
                cost += (pred_p - goal).powi(2);
            }
            if cost < best_cost {
                best_cost = cost;
                best_a0 = mask & 1;
            }
        }
        best_a0
    };
    let mpc_oracle = |p: f64, v: f64, goal: f64, horizon: usize| -> usize {
        let n_plans = 1usize << horizon;
        let mut best_a0 = 0usize;
        let mut best_cost = f64::INFINITY;
        for mask in 0..n_plans {
            let mut tp = p;
            let mut tv = v;
            let mut cost = 0.0;
            for k in 0..horizon {
                let a = (mask >> k) & 1;
                (tp, tv) = phys_step(tp, tv, a);
                cost += (tp - goal).powi(2);
            }
            if cost < best_cost {
                best_cost = cost;
                best_a0 = mask & 1;
            }
        }
        best_a0
    };

    // Build exact 8-step physical trajectories ending at EXACT `p_t = 0.0, u_{t-1} = +1` with opposite `v_t = +0.40` vs `-0.40`.
    // Pair A (action-generated momentum): accelerated right vs accelerated left, BOTH ending with u_{t-1}=+1, p_t=0.0!
    // Pair B (exogenous momentum): IDENTICAL 8-step action sequence `[1,0,1,0,1,0,1,1]`, differing ONLY in hidden momentum!
    let build_brake_prefix = |target_vt: f64, actions: [usize; 8]| -> Vec<(f64, usize)> {
        let mut p_cur = 0.0f64;
        let mut v_cur = target_vt;
        for &a in actions.iter().rev() {
            let u = if a == 1 { 1.0 } else { -1.0 };
            let p_prev = (p_cur - 0.30 * v_cur) / 0.98;
            let v_prev = (v_cur - 0.08 * u) / 0.92;
            p_cur = p_prev;
            v_cur = v_prev;
        }
        let mut fp = p_cur;
        let mut fv = v_cur;
        let mut out = Vec::with_capacity(9);
        out.push((fp, 0));
        for &a in &actions {
            (fp, fv) = phys_step(fp, fv, a);
            out.push((fp, a));
        }
        assert!((fp - 0.0).abs() < 1e-10, "fp={fp}");
        assert!((fv - target_vt).abs() < 1e-10, "fv={fv}");
        out
    };
    let pref_a_pos = build_brake_prefix(0.40, [1, 1, 1, 1, 1, 1, 1, 1]);
    let pref_a_neg = build_brake_prefix(-0.40, [0, 0, 0, 0, 0, 0, 0, 1]);
    let pref_b_pos = build_brake_prefix(0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let pref_b_neg = build_brake_prefix(-0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    assert_eq!(mpc_oracle(0.0, 0.40, 0.0, H), 0); // moving right -> MUST brake left (0)
    assert_eq!(mpc_oracle(0.0, -0.40, 0.0, H), 1); // moving left -> MUST brake right (1)

    let mut brake_a_hits = 0usize;
    let mut brake_a_both = 0usize;
    let mut brake_b_hits = 0usize;
    let mut brake_b_both = 0usize;
    let mut ablate_hits = 0usize;
    let mut mae_rand = 0.0;
    let mut mae_sign = 0.0;
    let mut mae_h1 = 0.0;
    let mut mae_mpc = 0.0;
    let mut mae_oracle = 0.0;
    let mut settle_sign = 0.0;
    let mut settle_mpc = 0.0;
    let mut settle_oracle = 0.0;
    let mut frozen_exact = 0usize;

    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = 9148 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 4019 + 1;
        let mut p = 0.0f64;
        let mut v = 0.0f64;
        ag.step_observe(&[p], None);
        // Zero-reward random exploration (8,192 steps, empty pool, position-only!)
        // Periodic episode resets every 128 steps with random initial (p, v) ensure exogenous
        // velocity is causally identifiable from past positions (not solely from past actions).
        for t in 0..8_192usize {
            let a = (rng_u64(&mut er) & 1) as usize;
            (p, v) = phys_step(p, v, a);
            let term = t % 128 == 127;
            ag.step_transition(a, 0.0, &[p], term, true);
            if term {
                p = 0.8 * (2.0 * rng_f64(&mut er) - 1.0);
                v = 0.6 * (2.0 * rng_f64(&mut er) - 1.0);
                ag.step_observe(&[p], None);
            }
        }
        let snap_mb = ag.model_bytes().unwrap();

        let eval_pref = |pref: &[(f64, usize)], ablate: bool| -> usize {
            let mut ev = ag.clone();
            ev.reset_episode();
            if ablate {
                ev.step_observe(&[0.0], Some(1));
            } else {
                ev.step_observe(&[pref[0].0], None);
                for &(np, a) in pref.iter().skip(1) {
                    ev.step_transition(a, 0.0, &[np], false, false);
                }
            }
            mpc_rollout(&ev, 0.0, H)
        };
        let aa_pos = eval_pref(&pref_a_pos, false);
        let aa_neg = eval_pref(&pref_a_neg, false);
        let ab_pos = eval_pref(&pref_b_pos, false);
        let ab_neg = eval_pref(&pref_b_neg, false);
        let abl_pos = eval_pref(&pref_b_pos, true);
        let abl_neg = eval_pref(&pref_b_neg, true);

        // 4b: Real 256-step frozen closed-loop goal switching (+0.45 -> -0.45)
        let run_closed_loop = |mode: usize| -> (f64, f64, bool) {
            let mut ev = ag.clone();
            ev.reset_episode();
            let mut tp = 0.0f64;
            let mut tv = 0.0f64;
            let mut rr = seed * 4099 + 7;
            ev.step_observe(&[tp], None);
            let mut err_all = 0.0;
            let mut err_settle = 0.0;
            let mut n_settle = 0.0;
            for t in 0..256usize {
                let goal = if t < 128 { 0.45 } else { -0.45 };
                let a = match mode {
                    0 => (rng_u64(&mut rr) & 1) as usize,
                    1 => usize::from(goal > tp),
                    2 => mpc_rollout(&ev, goal, 1),
                    3 => mpc_rollout(&ev, goal, H),
                    _ => mpc_oracle(tp, tv, goal, H),
                };
                (tp, tv) = phys_step(tp, tv, a);
                ev.step_transition(a, 0.0, &[tp], false, false);
                let ae = (tp - goal).abs();
                err_all += ae;
                if (64..128).contains(&t) || (192..256).contains(&t) {
                    err_settle += ae;
                    n_settle += 1.0;
                }
            }
            let mb_ok = ev.model_bytes().unwrap() == snap_mb;
            (err_all / 256.0, err_settle / n_settle, mb_ok)
        };
        let (e_r, _, _) = run_closed_loop(0);
        let (e_s, s_s, _) = run_closed_loop(1);
        let (e_1, _, _) = run_closed_loop(2);
        let (e_m, s_m, ok_mb) = run_closed_loop(3);
        let (e_o, s_o, _) = run_closed_loop(4);
        (
            [aa_pos, aa_neg, ab_pos, ab_neg, abl_pos, abl_neg],
            ok_mb,
            [e_r, e_s, s_s, e_1, e_m, s_m, e_o, s_o],
        )
    });
    for (
        [aa_pos, aa_neg, ab_pos, ab_neg, abl_pos, abl_neg],
        ok_mb,
        [e_r, e_s, s_s, e_1, e_m, s_m, e_o, s_o],
    ) in rows
    {
        if aa_pos == 0 {
            brake_a_hits += 1;
        }
        if aa_neg == 1 {
            brake_a_hits += 1;
        }
        if aa_pos == 0 && aa_neg == 1 {
            brake_a_both += 1;
        }
        if ab_pos == 0 {
            brake_b_hits += 1;
        }
        if ab_neg == 1 {
            brake_b_hits += 1;
        }
        if ab_pos == 0 && ab_neg == 1 {
            brake_b_both += 1;
        }
        if abl_pos == 0 {
            ablate_hits += 1;
        }
        if abl_neg == 1 {
            ablate_hits += 1;
        }
        if ok_mb {
            frozen_exact += 1;
        }
        mae_rand += e_r / (N_SEEDS as f64);
        mae_sign += e_s / (N_SEEDS as f64);
        mae_h1 += e_1 / (N_SEEDS as f64);
        mae_mpc += e_m / (N_SEEDS as f64);
        mae_oracle += e_o / (N_SEEDS as f64);
        settle_sign += s_s / (N_SEEDS as f64);
        settle_mpc += s_m / (N_SEEDS as f64);
        settle_oracle += s_o / (N_SEEDS as f64);
    }
    eprintln!(
        "  dev131_4a [Brake Pair-A (act-gen) ]: hits={brake_a_hits}/{} | both_ok={brake_a_both}/{N_SEEDS}",
        2 * N_SEEDS
    );
    eprintln!(
        "  dev131_4a [Brake Pair-B (same-act)]: hits={brake_b_hits}/{} | both_ok={brake_b_both}/{N_SEEDS} | mem_ablated={ablate_hits}/{}",
        2 * N_SEEDS,
        2 * N_SEEDS
    );
    eprintln!(
        "  dev131_4b [256-Step Closed-Loop   ]: MAE rand={mae_rand:.4} | sign={mae_sign:.4} | H1={mae_h1:.4} | MPC(H={H})={mae_mpc:.4} | oracle={mae_oracle:.4}"
    );
    eprintln!(
        "  dev131_4b [Settling MAE           ]: sign={settle_sign:.4} | MPC(H={H})={settle_mpc:.4} | oracle={settle_oracle:.4} | frozen_exact={frozen_exact}/{N_SEEDS}"
    );
    assert_eq!(frozen_exact, N_SEEDS);
}
