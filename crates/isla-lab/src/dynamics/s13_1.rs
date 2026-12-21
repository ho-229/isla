//! Stage 13.1 Confirmatory Suite: Dimensionless Scale-Invariant Credit, Unbiased
//! Prediction-Swap Sampling, Persistent Behavioral Protection, & Zero-Reward Position-Only MPC
//! (`R131-1`..`R131-4`, 24 strictly unseen seeds `31300..=31323`).
//!
//! Strictly implements `docs/SPEC-STAGE13.1.md`.

use super::{par_map_seeds, rng_f64, rng_sign, rng_u64};
use isla_core::{SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig, save_bytes};

const N_SEEDS: usize = 24;
const BASE_SEED: u64 = 31_300;

fn sample_p(ps: &[f64], rng: &mut u64) -> usize {
    let mut u = rng_f64(rng);
    for (i, &p) in ps.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i;
        }
    }
    ps.len().saturating_sub(1)
}

fn run_r131_1_eviction_and_terminal(max_cons: &mut f64) -> bool {
    let mut ok = true;

    // 1a: P0-A evict_cone exact intercept compensation
    for (label, trophic_share, flip_prob, min_evicted) in [
        ("Trophic-OFF Strong", 0.0, 0.0, 12usize),
        ("Default Weak SNR  ", 0.45, 0.42, 6usize),
    ] {
        let mut evicted_cases = 0usize;
        let mut max_comp_err = 0.0f64;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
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
            let mut comp_err = None;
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
                    comp_err = Some((now_q - ref_q).abs());
                    break;
                }
            }
            (comp_err, ag.conservation_error())
        });
        for (comp_err, cons) in rows {
            if let Some(err) = comp_err {
                max_comp_err = max_comp_err.max(err);
                evicted_cases += 1;
            }
            *max_cons = max_cons.max(cons);
        }
        println!(
            "  1a [P0-A Evict {label}]: evicted={evicted_cases}/{N_SEEDS} | max_comp_err={max_comp_err:.3e}"
        );
        ok &= evicted_cases >= min_evicted && max_comp_err < 1e-10;
    }

    // 1b: P0-B periodic terminal sensory discovery
    let mut rmse_sum = 0.0;
    let rows_1b = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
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
        ((sq / 128.0).sqrt(), ag.conservation_error())
    });
    for (r, cons) in rows_1b {
        rmse_sum += r / (N_SEEDS as f64);
        *max_cons = max_cons.max(cons);
    }
    println!("  1b [P0-B Periodic-Term Sens]: rmse_1step={rmse_sum:.6}");
    ok &= rmse_sum <= 0.020;

    // 1c: P1 explicit RolloutStep::pred_obs == None
    let mut p1_ok_cnt = 0usize;
    let rows_1c = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut cfg_off = UnifiedDynConfig::new(2, 2, seed);
        cfg_off.predict_obs = false;
        let mut ag_off = UnifiedDynAgent::new(cfg_off);
        ag_off.step_observe(&[0.3, -0.4], None);
        let snap_off = save_bytes(&ag_off).unwrap();
        let mut rv_off = ag_off.start_rollout();
        let off_none = rv_off.step(0).pred_obs.is_none()
            && rv_off.step_with_obs(1, &[0.5, 0.5]).pred_obs.is_none();
        let iso_off = snap_off == save_bytes(&ag_off).unwrap();

        let mut cfg_on = UnifiedDynConfig::new(2, 2, seed);
        cfg_on.predict_obs = true;
        let mut ag_on = UnifiedDynAgent::new(cfg_on);
        ag_on.step_observe(&[0.3, -0.4], None);
        let snap_on = save_bytes(&ag_on).unwrap();
        let oob_none = ag_on.start_rollout().step(99).pred_obs.is_none();
        let iso_on = snap_on == save_bytes(&ag_on).unwrap();

        off_none && iso_off && oob_none && iso_on
    });
    for ok_s in rows_1c {
        if ok_s {
            p1_ok_cnt += 1;
        }
    }
    println!("  1c [P1 Explicit pred_obs=None]: ok={p1_ok_cnt}/{N_SEEDS}");
    ok &= p1_ok_cnt == N_SEEDS;

    ok
}

fn run_r131_1() -> bool {
    println!("\n--- R131-1: Bug Fixes (P0-A/P0-B/P1) & Full-Scale White-Noise Silence ---");
    let mut max_cons = 0.0f64;
    let mut ok = run_r131_1_eviction_and_terminal(&mut max_cons);

    // 1d: 7-condition full-scale + sparse WN silence (168 runs)
    for (label, obs_dim, act_dim, pred_obs, scale, sparse) in [
        ("Cont WN 0.01x   ", 4usize, 2usize, true, 0.01, false),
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
            let seed = BASE_SEED + (s as u64);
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
                ag.conservation_error(),
            )
        });
        for (mc, is_sil, cons) in rows {
            max_c = max_c.max(mc);
            if is_sil {
                silent += 1;
            }
            max_cons = max_cons.max(cons);
        }
        println!("  1d [{label}]: silent={silent}/{N_SEEDS} | max_c={max_c:.3}");
        ok &= silent >= 22;
    }

    ok &= max_cons < 1e-12;
    println!(
        "  => R131-1: {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn run_r131_2() -> bool {
    println!(
        "\n--- R131-2: Cross-Encoding Continuous Inertial Discovery & Self-Fed Rollout (9 Encodings) ---"
    );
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

    let mut ok = true;
    let mut max_cons = 0.0f64;
    let mut total_gt_01 = 0usize;
    let mut worst_16s = 0.0f64;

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
            let seed = BASE_SEED + (s as u64);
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
            let cons = ag.conservation_error();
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
                cons,
                ok_iso,
                (sq1 / (2.0 * 64.0)).sqrt(),
                (sq16 / (2.0 * 64.0 * 16.0)).sqrt(),
                (sq_s / 4.0).sqrt(),
            )
        });
        for (sc0, cons, ok_iso, r1, seed_r16, sust) in rows {
            sc0_last = sc0;
            max_cons = max_cons.max(cons);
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
        total_gt_01 += gt_01;
        worst_16s = worst_16s.max(r16_max);
        println!(
            "  2a [{label}]: 1s={r1_sum:.5} | 16s mean={r16_mean:.5} med={r16_med:.5} max={r16_max:.5} (>0.1:{gt_01}/{N_SEEDS}) | sust={sust_sum:.5} | sc0={sc0_last:.0} | iso={isolated}/{N_SEEDS}"
        );
        ok &= r1_sum <= 0.025 && r16_med <= 0.030 && isolated == N_SEEDS;
    }
    println!(
        "  2a [ALL 216 RUNS BOUNDARY]: >0.1={total_gt_01}/{} | worst_16s={worst_16s:.5}",
        9 * N_SEEDS
    );

    // 2b: Non-gating mid-life sudden scale jump diagnostic (`1x -> 4x` at step 4,096)
    let mut pre_r16 = 0.0;
    let mut jump_imm = 0.0;
    let mut post_1k = 0.0;
    let mut post_4k = 0.0;
    let mut final_sc = 0.0;
    let rows_2b = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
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
        let (mut s_pre, mut s_p1k, mut s_p4k) = (0.0, 0.0, 0.0);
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
                s_pre = eval_16(&ag, p, v, 1.0, &mut ee);
            } else if t == 5_119 {
                let mut ee = er ^ 0x222;
                s_p1k = eval_16(&ag, p, v, 4.0, &mut ee);
            } else if t == 8_191 {
                let mut ee = er ^ 0x333;
                s_p4k = eval_16(&ag, p, v, 4.0, &mut ee);
            }
        }
        (
            s_pre,
            s_p1k,
            s_p4k,
            (sq_imm / 64.0).sqrt(),
            ag.obs_scales()[0],
            ag.conservation_error(),
        )
    });
    for (s_pre, s_p1k, s_p4k, s_imm, sc0, cons) in rows_2b {
        pre_r16 += s_pre / (N_SEEDS as f64);
        post_1k += s_p1k / (N_SEEDS as f64);
        post_4k += s_p4k / (N_SEEDS as f64);
        jump_imm += s_imm / (N_SEEDS as f64);
        final_sc += sc0 / (N_SEEDS as f64);
        max_cons = max_cons.max(cons);
    }
    println!(
        "  2b [Diag Jump 1x->4x ]: pre16={pre_r16:.5} | imm32_1s={jump_imm:.5} | +1k_16s={post_1k:.5} | +4k_16s={post_4k:.5} | avg_sc={final_sc:.2}"
    );

    ok &= max_cons < 1e-12;
    println!(
        "  => R131-2: {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn run_r131_3_reliability_and_ruler(max_cons: &mut f64) -> bool {
    let mut ok = true;

    // 3a: Reliability upgrade at cap=1 (`R^2 36% -> 81%`, same amplitude/marginal, zero reward)
    let mut p1_s0 = 0usize;
    let mut p2_s1 = 0usize;
    let mut p2_s0_alive = 0usize;
    let mut swaps_sum = 0.0;
    let mut p1_mse0 = 0.0;
    let mut p2_mse1 = 0.0;
    let rows_3a = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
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
        let mut s_p1_s0 = false;
        let mut s_p1 = Vec::with_capacity(500);
        let mut s_p2 = Vec::with_capacity(500);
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
                s_p1.push((po[0] - no[0]).powi(2));
            }
            if (11_500..12_000).contains(&t) {
                let po = ag.query_next_obs(a).unwrap();
                s_p2.push((po[1] - no[1]).powi(2));
            }
            ag.step_transition_with_policy(a, Some(&ps), 0.0, &no, false, true);
            o = no;
            if t == 3_999
                && ag
                    .units()
                    .iter()
                    .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(0) || u.k.src == Src::Obs(0)))
            {
                s_p1_s0 = true;
            }
        }
        let units = ag.units();
        let s_p2_s1 = units
            .iter()
            .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)));
        let s_p2_s0_alive = units
            .iter()
            .any(|u| u.j.src == Src::Obs(0) || u.k.src == Src::Obs(0));
        (
            s_p1_s0,
            s_p2_s1,
            s_p2_s0_alive,
            ag.stats().swaps_total,
            s_p1,
            s_p2,
            ag.conservation_error(),
        )
    });
    for (s_p1_s0, s_p2_s1, s_p2_s0_alive, swaps, s_p1, s_p2, cons) in rows_3a {
        for e in s_p1 {
            p1_mse0 += e / (500.0 * (N_SEEDS as f64));
        }
        for e in s_p2 {
            p2_mse1 += e / (500.0 * (N_SEEDS as f64));
        }
        if s_p1_s0 {
            p1_s0 += 1;
        }
        if s_p2_s1 {
            p2_s1 += 1;
        }
        if s_p2_s0_alive {
            p2_s0_alive += 1;
        }
        swaps_sum += (swaps as f64) / (N_SEEDS as f64);
        *max_cons = max_cons.max(cons);
    }
    println!(
        "  3a  [Reliability 36%->81%]: p1_s0={p1_s0}/{N_SEEDS} | p2_s1={p2_s1}/{N_SEEDS} | s0_alive={p2_s0_alive}/{N_SEEDS} | swaps={swaps_sum:.2} | p1_mse0={p1_mse0:.3} | p2_mse1={p2_mse1:.3}"
    );
    ok &= p1_s0 >= 20 && p2_s1 >= 20 && p1_mse0 <= 0.72 && p2_mse1 <= 0.30;

    // 3a': Amplitude ruler-swap control (0.4 vs 1.0, both deterministic R^2 = 100%)
    let mut win_s0_a = 0usize;
    let mut win_s1_a = 0usize;
    let mut win_s0_b = 0usize;
    let mut win_s1_b = 0usize;
    let mut same_choice = 0usize;
    let rows_3ap = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let run_arm = |amp0: f64, amp1: f64| -> (Option<usize>, f64) {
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
                s0 = -s0;
                s1 = if a == 1 { s1 } else { -s1 };
                ag.step_transition_with_policy(
                    a,
                    Some(&ps),
                    0.0,
                    &[amp0 * s0, amp1 * s1],
                    false,
                    true,
                );
            }
            let cons = ag.conservation_error();
            let choice = ag
                .units()
                .into_iter()
                .find(|u| u.c > 0.0)
                .and_then(|act_u| {
                    if act_u.j.src == Src::Obs(0) || act_u.k.src == Src::Obs(0) {
                        Some(0)
                    } else if act_u.j.src == Src::Obs(1) || act_u.k.src == Src::Obs(1) {
                        Some(1)
                    } else {
                        None
                    }
                });
            (choice, cons)
        };
        let (ca, cons_a) = run_arm(0.4, 1.0);
        let (cb, cons_b) = run_arm(1.0, 0.4);
        (ca, cb, cons_a.max(cons_b))
    });
    for (ca, cb, cons) in rows_3ap {
        *max_cons = max_cons.max(cons);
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
    let ruler_diff = win_s0_a.abs_diff(win_s0_b);
    println!(
        "  3a' [Ruler Swap 0.4 vs 1 ]: ArmA(0.4,1.0)=(s0:{win_s0_a},s1:{win_s1_a}) | ArmB(1.0,0.4)=(s0:{win_s0_b},s1:{win_s1_b}) | diff={ruler_diff} | invariant={same_choice}/{N_SEEDS}"
    );
    ok &= ruler_diff <= 4 && same_choice >= 16;

    ok
}

fn run_r131_3() -> bool {
    println!(
        "\n--- R131-3: Finite-Capacity Competition, Persistent Protection, & Unbiased Swap ---"
    );
    let mut max_cons = 0.0f64;
    let mut ok = run_r131_3_reliability_and_ruler(&mut max_cons);

    // 3b: Persistent behavioral protection under exploration drop (`eps = 0.01`) & clean revocation
    let mut p1_d = 0usize;
    let mut p2_same_id_all_steps = 0usize;
    let mut p2_b_alive = 0usize;
    let mut p2_acc = 0.0;
    let mut p2_acc_prot_sum = 0.0;
    let mut p3_still_prot = 0usize;
    let mut p3_b = 0usize;
    let rows_3b =
        par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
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
            let mut s_p2_same = false;
            let mut s_p2_b_alive = false;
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
                            s_p2_same = true;
                        }
                        if ag.units().iter().any(|u| {
                            u.c == 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1))
                        }) {
                            s_p2_b_alive = true;
                        }
                    }
                } else if t == 8_999
                    && ag
                        .units()
                        .iter()
                        .any(|u| u.c == 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)))
                {
                    s_p2_b_alive = true;
                }
            }
            let end_u = ag.units();
            let s_p3_prot = end_u.iter().any(|u| u.c > 0.0 && u.act_proven);
            let s_p3_b = end_u
                .iter()
                .any(|u| u.c > 0.0 && (u.j.src == Src::Obs(1) || u.k.src == Src::Obs(1)));
            (
                p1_prot_id.is_some(),
                s_p2_same,
                s_p2_b_alive,
                s_p3_prot,
                s_p3_b,
                hits_p2 / cnt_p2,
                ag.conservation_error(),
            )
        });
    for (has_p1, s_same, s_b_alive, s_p3_prot, s_p3_b, acc_seed, cons) in rows_3b {
        if has_p1 {
            p1_d += 1;
            p2_acc_prot_sum += acc_seed;
        }
        if s_same {
            p2_same_id_all_steps += 1;
        }
        if s_b_alive {
            p2_b_alive += 1;
        }
        if s_p3_prot {
            p3_still_prot += 1;
        }
        if s_p3_b {
            p3_b += 1;
        }
        p2_acc += acc_seed / (N_SEEDS as f64);
        max_cons = max_cons.max(cons);
    }
    let p2_acc_prot = if p1_d > 0 {
        p2_acc_prot_sum / (p1_d as f64)
    } else {
        0.0
    };
    println!(
        "  3b  [Persist Act vs Bg   ]: p1_prot={p1_d}/{N_SEEDS} | p2_same_id_4k={p2_same_id_all_steps}/{p1_d} | p2_acc={p2_acc:.4} (prot={p2_acc_prot:.4}) | p2_B_c0={p2_b_alive}/{N_SEEDS} | p3_prot={p3_still_prot}/{N_SEEDS} | p3_B={p3_b}/{N_SEEDS}"
    );
    ok &= p1_d >= 18
        && p2_same_id_all_steps == p1_d
        && p2_acc_prot >= 0.95
        && p2_acc >= 0.90
        && p3_still_prot == 0
        && p3_b >= 20;

    // 3c: P0 Unbiased `pred_swap_stat` sampling (80% vs 20% disjoint coverage)
    for (label, inc_is_strong) in [
        ("80% Inc vs 20% Cand", true),
        ("20% Inc vs 80% Cand", false),
    ] {
        let mut swapped_to_cand = 0usize;
        let mut swaps_tot = 0.0;
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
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
            let (obs0, mut cur_r) = gen_step(&mut er, true);
            ag.step_observe(&obs0, None);
            for t in 0..5_000usize {
                let (no, nr) = gen_step(&mut er, t < 800);
                ag.step_transition(0, cur_r, &no, false, true);
                cur_r = nr;
            }
            let active_id = ag.units().into_iter().find(|u| u.c > 0.0).map(|u| u.id);
            (
                active_id == Some(cand_id),
                active_id == Some(inc_id) || active_id == Some(cand_id),
                ag.stats().swaps_total,
                ag.conservation_error(),
            )
        });
        for (is_cand, valid_id, swaps, cons) in rows {
            if is_cand {
                swapped_to_cand += 1;
            }
            if !valid_id {
                ok = false;
            }
            swaps_tot += (swaps as f64) / (N_SEEDS as f64);
            max_cons = max_cons.max(cons);
        }
        println!(
            "  3c  [{label}]: swapped_to_cand={swapped_to_cand}/{N_SEEDS} | avg_swaps={swaps_tot:.2}"
        );
        if inc_is_strong {
            ok &= swapped_to_cand == 0 && swaps_tot == 0.0;
        } else {
            ok &= swapped_to_cand == N_SEEDS && swaps_tot <= 1.25;
        }
    }

    ok &= max_cons < 1e-12;
    println!(
        "  => R131-3: {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn run_r131_4() -> bool {
    println!(
        "\n--- R131-4: Zero-Reward Position-Only Embodied Discovery & Frozen Closed-Loop MPC ---"
    );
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
        out
    };
    let pref_a_pos = build_brake_prefix(0.40, [1, 1, 1, 1, 1, 1, 1, 1]);
    let pref_a_neg = build_brake_prefix(-0.40, [0, 0, 0, 0, 0, 0, 0, 1]);
    let pref_b_pos = build_brake_prefix(0.40, [1, 0, 1, 0, 1, 0, 1, 1]);
    let pref_b_neg = build_brake_prefix(-0.40, [1, 0, 1, 0, 1, 0, 1, 1]);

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
    let mut max_cons = 0.0f64;

    let rows_4 = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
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
        let cons = ag.conservation_error();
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
        let ba_h = usize::from(aa_pos == 0) + usize::from(aa_neg == 1);
        let ba_b = usize::from(aa_pos == 0 && aa_neg == 1);

        let ab_pos = eval_pref(&pref_b_pos, false);
        let ab_neg = eval_pref(&pref_b_neg, false);
        let bb_h = usize::from(ab_pos == 0) + usize::from(ab_neg == 1);
        let bb_b = usize::from(ab_pos == 0 && ab_neg == 1);

        let abl_pos = eval_pref(&pref_b_pos, true);
        let abl_neg = eval_pref(&pref_b_neg, true);
        let abl_h = usize::from(abl_pos == 0) + usize::from(abl_neg == 1);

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
            (ba_h, ba_b, bb_h, bb_b, abl_h, ok_mb),
            [e_r, e_s, e_1, e_m, e_o, s_s, s_m, s_o],
            cons,
        )
    });
    for ((ba_h, ba_b, bb_h, bb_b, abl_h, ok_mb), m, cons) in rows_4 {
        max_cons = max_cons.max(cons);
        brake_a_hits += ba_h;
        brake_a_both += ba_b;
        brake_b_hits += bb_h;
        brake_b_both += bb_b;
        ablate_hits += abl_h;
        if ok_mb {
            frozen_exact += 1;
        }
        mae_rand += m[0] / (N_SEEDS as f64);
        mae_sign += m[1] / (N_SEEDS as f64);
        mae_h1 += m[2] / (N_SEEDS as f64);
        mae_mpc += m[3] / (N_SEEDS as f64);
        mae_oracle += m[4] / (N_SEEDS as f64);
        settle_sign += m[5] / (N_SEEDS as f64);
        settle_mpc += m[6] / (N_SEEDS as f64);
        settle_oracle += m[7] / (N_SEEDS as f64);
    }

    println!(
        "  4a [Brake Pair-A (act-gen) ]: hits={brake_a_hits}/{} | both_ok={brake_a_both}/{N_SEEDS}",
        2 * N_SEEDS
    );
    println!(
        "  4a [Brake Pair-B (same-act)]: hits={brake_b_hits}/{} | both_ok={brake_b_both}/{N_SEEDS} | mem_ablated={ablate_hits}/{}",
        2 * N_SEEDS,
        2 * N_SEEDS
    );
    println!(
        "  4b [256-Step Closed-Loop   ]: MAE rand={mae_rand:.4} | sign={mae_sign:.4} | H1={mae_h1:.4} | MPC(H={H})={mae_mpc:.4} | oracle={mae_oracle:.4}"
    );
    println!(
        "  4b [Settling MAE           ]: sign={settle_sign:.4} | MPC(H={H})={settle_mpc:.4} | oracle={settle_oracle:.4} | frozen_exact={frozen_exact}/{N_SEEDS}"
    );

    let ok = brake_a_hits >= 44
        && brake_a_both >= 20
        && brake_b_hits >= 40
        && brake_b_both >= 17
        && (brake_b_hits as isize - ablate_hits as isize) >= 14
        && mae_mpc <= 0.048
        && settle_mpc <= 0.018
        && (mae_sign - mae_mpc) >= 0.020
        && frozen_exact == N_SEEDS
        && max_cons < 1e-12;
    println!(
        "  => R131-4: {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub fn run_stage13_1() -> bool {
    println!(
        "=== ISLA v2 Stage 13.1 Confirmatory Suite ({N_SEEDS} unseen seeds {BASE_SEED}..={}) ===",
        BASE_SEED + (N_SEEDS as u64) - 1
    );
    let r1 = run_r131_1();
    let r2 = run_r131_2();
    let r3 = run_r131_3();
    let r4 = run_r131_4();
    let passed = usize::from(r1) + usize::from(r2) + usize::from(r3) + usize::from(r4);
    let all_ok = r1 && r2 && r3 && r4;
    println!(
        "\n=== Stage 13.1 Summary: {passed}/4 gates passed -> {} ===",
        if all_ok { "PASS" } else { "FAIL" }
    );
    all_ok
}
