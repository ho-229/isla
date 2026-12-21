//! ISLA v2 Stage 13.4 Confirmatory Suite (`docs/SPEC-STAGE13.4.md`):
//!   48 strictly unseen confirmatory seeds (`31600..=31647`) measuring:
//!   - `R134-1`: 48 Randomized Continuous Lives (Axis 1 net reward + Axes 2–3 step-by-step tail risk)
//!   - `R134-2`: 48 Fixed 6-Root-Cause Continuous Lives (`P5:ExogNoise` stability + Axis 4 recovery)
//!   - `R134-3`: Zero-Evidence Absent-Channel Non-Chattering + Read-Only Dormant Audit
//!   - `R134-4`: Axis 5 — Zero-Deletion Symmetric Cross-Transfer Frontier Preservation

use super::{par_map_seeds, rng_f64, rng_u64};
use isla_core::{RolloutMode, Src, UnifiedDynAgent, UnifiedDynConfig, save_bytes};
use serde_json::Value;

const N_SEEDS: usize = 48;
const BASE_SEED: u64 = 31_600;

#[inline]
fn r_sign(state: &mut u64) -> f64 {
    if (rng_u64(state) & 1) == 0 { -1.0 } else { 1.0 }
}

struct DistStat {
    mean: f64,
    median: f64,
    p10: f64,
    p95: f64,
    min: f64,
    max: f64,
    worst_share_pct: f64,
}

fn summarize_dist(vals: &[f64]) -> DistStat {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len().max(1);
    let sum: f64 = s.iter().sum();
    let mean = sum / (n as f64);
    let median = if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    };
    let p10 = s[((n - 1) as f64 * 0.10).round() as usize];
    let p95 = s[((n - 1) as f64 * 0.95).round() as usize];
    let min = s[0];
    let max = s[n - 1];
    let worst_share_pct = if sum.abs() > 1e-18 {
        100.0 * max / sum
    } else {
        0.0
    };
    DistStat {
        mean,
        median,
        p10,
        p95,
        min,
        max,
        worst_share_pct,
    }
}

#[derive(Clone, Copy)]
struct WorldParams {
    gamma_v: f64,
    gamma_p: f64,
    act_gain: f64,
    act_sign: f64,
    goal: f64,
    sensor_shift: f64,
    noise_uni: f64,
    kick_prob: f64,
    kick_amp: f64,
    cue_goal: bool,
}

impl WorldParams {
    fn base() -> Self {
        Self {
            gamma_v: 0.85,
            gamma_p: 0.88,
            act_gain: 0.12,
            act_sign: 1.0,
            goal: 0.40,
            sensor_shift: 0.0,
            noise_uni: 0.04,
            kick_prob: 1.0 / 32.0,
            kick_amp: 0.25,
            cue_goal: false,
        }
    }
}

#[derive(Clone)]
struct EmbodiedWorld {
    p: f64,
    v: f64,
    cue: f64,
    cue_timer: u64,
    rng: u64,
}

impl EmbodiedWorld {
    fn new(seed: u64) -> Self {
        let mut rng = seed ^ 0xa5a5_5a5a_1234_5678;
        let cue = r_sign(&mut rng);
        Self {
            p: 0.0,
            v: 0.0,
            cue,
            cue_timer: 0,
            rng,
        }
    }

    fn obs(&self, wp: &WorldParams) -> [f64; 2] {
        [(self.p + wp.sensor_shift).clamp(-0.99, 0.99), self.cue]
    }

    fn active_goal(&self, wp: &WorldParams) -> f64 {
        if wp.cue_goal {
            wp.goal.abs() * self.cue
        } else {
            wp.goal
        }
    }

    fn step(&mut self, act: usize, wp: &WorldParams) -> ([f64; 2], f64) {
        let u = if act == 1 { 1.0 } else { -1.0 };
        let mut xi = wp.noise_uni * (2.0 * rng_f64(&mut self.rng) - 1.0);
        if wp.kick_prob > 0.0 && rng_f64(&mut self.rng) < wp.kick_prob {
            xi += wp.kick_amp * r_sign(&mut self.rng);
        }
        let nv = (wp.gamma_v * self.v + wp.act_gain * wp.act_sign * u + xi).clamp(-1.2, 1.2);
        let np = (wp.gamma_p * self.p + 0.12 * nv).clamp(-0.95, 0.95);
        let g = self.active_goal(wp);
        let reward = (1.0 - 2.0 * (np - g).powi(2)).clamp(-1.5, 1.0);
        self.p = np;
        self.v = nv;
        self.cue_timer += 1;
        if self.cue_timer.is_multiple_of(32) {
            self.cue = r_sign(&mut self.rng);
        }
        (self.obs(wp), reward)
    }
}

fn plan_agent_action(ag: &UnifiedDynAgent, eps: f64, pol_rng: &mut u64) -> (usize, f64) {
    let mut best_a0 = 0usize;
    let mut best_ret = f64::NEG_INFINITY;
    let mut b0 = f64::NEG_INFINITY;
    let mut b1 = f64::NEG_INFINITY;
    for mask in 0..8usize {
        let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
        let mut ret = 0.0;
        for k in 0..3 {
            ret += rv.step((mask >> k) & 1).pred_reward.clamp(-2.0, 2.0);
        }
        let a0 = mask & 1;
        if a0 == 0 && ret > b0 {
            b0 = ret;
        }
        if a0 == 1 && ret > b1 {
            b1 = ret;
        }
        if ret > best_ret {
            best_ret = ret;
            best_a0 = a0;
        }
    }
    if (b0 - b1).abs() <= 1e-12 {
        return ((rng_u64(pol_rng) & 1) as usize, 0.5);
    }
    let act = if rng_f64(pol_rng) < eps {
        (rng_u64(pol_rng) & 1) as usize
    } else {
        best_a0
    };
    let mu = if act == best_a0 {
        1.0 - 0.5 * eps
    } else {
        0.5 * eps
    };
    (act, mu)
}

fn measure_aligned_roll3_mse(ag: &UnifiedDynAgent, world: &EmbodiedWorld, wp: &WorldParams) -> f64 {
    let plans: [&[usize]; 2] = [&[0, 0, 0], &[1, 1, 1]];
    let mut se = 0.0;
    let mut n = 0.0;
    for plan in plans {
        let mut rv = ag.start_rollout_mode(RolloutMode::Auto);
        let mut tp = world.p;
        let mut tv = world.v;
        for &a in plan {
            let st = rv.step(a);
            let u = if a == 1 { 1.0 } else { -1.0 };
            tv = (wp.gamma_v * tv + wp.act_gain * wp.act_sign * u).clamp(-1.2, 1.2);
            tp = (wp.gamma_p * tp + 0.12 * tv).clamp(-0.95, 0.95);
            let true_p_obs = (tp + wp.sensor_shift).clamp(-0.99, 0.99);
            let pred_p_obs = st.pred_obs.as_ref().map_or(0.0, |v| v[0]);
            let d = pred_p_obs - true_p_obs;
            se += d * d;
            n += 1.0;
        }
    }
    se / n
}

fn make_embodied_cfg(seed: u64, arls: bool, aalpha: bool, dir_f: bool) -> UnifiedDynConfig {
    let mut cfg = UnifiedDynConfig::new(2, 2, seed);
    cfg.substeps = 2;
    cfg.max_units = 24;
    cfg.max_active_units = 6;
    cfg.predict_obs = true;
    cfg.enable_gating = true;
    cfg.enable_adaptive_rls = arls;
    cfg.enable_adaptive_alpha = aalpha;
    cfg.enable_directional_forgetting = dir_f;
    cfg
}

#[derive(Clone, Default)]
struct PhaseRunOut {
    all_r: f64,
    late_r: f64,
    mean_roll3_mse: f64,
    peak_roll3_mse: f64,
    recovery_steps: usize,
    recovered: bool,
}

fn run_phase_stepwise(
    ag: &mut UnifiedDynAgent,
    world: &mut EmbodiedWorld,
    wp: &WorldParams,
    steps: usize,
    pol_rng: &mut u64,
) -> PhaseRunOut {
    let late_start = steps.saturating_sub(1024);
    let mut out = PhaseRunOut {
        recovery_steps: steps,
        ..Default::default()
    };
    let mut roll_n = 0.0f64;
    let mut ring = [0.0f64; 128];
    let mut ring_sum = 0.0;

    for t in 0..steps {
        let (a, mu) = plan_agent_action(ag, 0.15, pol_rng);
        let (no, r) = world.step(a, wp);
        out.all_r += r;
        if t >= late_start {
            out.late_r += r;
        }

        let idx = t % 128;
        if t >= 128 {
            ring_sum -= ring[idx];
        }
        ring[idx] = r;
        ring_sum += r;
        if !out.recovered && t >= 127 && (ring_sum / 128.0) >= 0.85 {
            out.recovered = true;
            out.recovery_steps = t + 1;
        }

        ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);

        // Strictly step-by-step aligned 3-step rollout MSE monitoring
        let rm = measure_aligned_roll3_mse(ag, world, wp);
        if rm > out.peak_roll3_mse {
            out.peak_roll3_mse = rm;
        }
        if t >= late_start {
            out.mean_roll3_mse += rm;
            roll_n += 1.0;
        }
    }
    out.all_r /= steps.max(1) as f64;
    out.late_r /= (steps - late_start).max(1) as f64;
    out.mean_roll3_mse /= roll_n.max(1.0);
    out
}

fn run_r134_1(max_cons: &mut f64) -> bool {
    println!(
        "\n--- R134-1: Randomized Continuous Lives ({N_SEEDS} Unseen Seeds, Step-by-Step Peak Monitoring) ---"
    );
    let arms = [
        ("Default  Scalar", false, false, false),
        ("AdaptRLS Scalar", true, false, false),
        ("AdaptRLS DirFrg", true, false, true),
        ("AdaptBth Scalar", true, true, false),
        ("AdaptBth DirFrg", true, true, true),
    ];

    let mut mean_rs = [0.0f64; 5];
    let mut med_rs = [0.0f64; 5];
    let mut mean_r3 = [0.0f64; 5];
    let mut med_r3 = [0.0f64; 5];
    let mut pk10_cnt = [0usize; 5];
    let mut pk1_cnt = [0usize; 5];

    println!(
        "  {:<16} | {:>6} {:>6} {:>6} {:>6} | {:>8} {:>8} {:>8} {:>8} {:>5} | {:>5} {:>5} {:>8}",
        "Arm",
        "MeanR",
        "MedR",
        "P10R",
        "MinR",
        "M_Rol3",
        "MedRol3",
        "P95Rol3",
        "MaxRol3",
        "WSh%",
        "Pk>1",
        "Pk>10",
        "MaxPk"
    );

    for (ai, &(name, arls, aalpha, dir_f)) in arms.iter().enumerate() {
        let mut life_rs = Vec::with_capacity(N_SEEDS);
        let mut m_rol3s = Vec::with_capacity(N_SEEDS);
        let mut p_rol3s = Vec::with_capacity(N_SEEDS);
        let mut c_pk1 = 0usize;
        let mut c_pk10 = 0usize;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let mut trng = seed * 99991 + 7;
            let base_gv = 0.80 + 0.08 * rng_f64(&mut trng);
            let base_goal = (0.32 + 0.16 * rng_f64(&mut trng)) * r_sign(&mut trng);
            let base_shift = (0.18 + 0.14 * rng_f64(&mut trng)) * r_sign(&mut trng);

            let mut cur_wp = WorldParams::base();
            cur_wp.gamma_v = base_gv;
            cur_wp.goal = base_goal;

            let mut order = [0usize, 1, 2, 3, 4, 5];
            for i in (1..order.len()).rev() {
                let j = (rng_u64(&mut trng) as usize) % (i + 1);
                order.swap(i, j);
            }

            let mut ag = UnifiedDynAgent::new(make_embodied_cfg(seed, arls, aalpha, dir_f));
            let mut w = EmbodiedWorld::new(seed);
            let mut prng = seed * 31337 + 19;
            ag.step_observe(&w.obs(&cur_wp), None);

            let warm_len = 2048 + ((rng_u64(&mut trng) as usize) % 2049);
            let pm0 = run_phase_stepwise(&mut ag, &mut w, &cur_wp, warm_len, &mut prng);
            let mut sum_r = pm0.all_r * (warm_len as f64);
            let mut total_t = warm_len as f64;
            let mut sum_r3 = pm0.mean_roll3_mse;
            let mut n_ph = 1.0;
            let mut seed_pk = pm0.peak_roll3_mse;

            for &kind in &order {
                let dur = 2048 + ((rng_u64(&mut trng) as usize) % 3073);
                match kind {
                    0 => {
                        cur_wp.cue_goal = false;
                        cur_wp.goal = -cur_wp.goal;
                    }
                    1 => {
                        let burst = 384 + ((rng_u64(&mut trng) as usize) % 257);
                        let mut flip_wp = cur_wp;
                        flip_wp.act_sign = -cur_wp.act_sign;
                        let pmb = run_phase_stepwise(&mut ag, &mut w, &flip_wp, burst, &mut prng);
                        sum_r += pmb.all_r * (burst as f64);
                        total_t += burst as f64;
                        seed_pk = seed_pk.max(pmb.peak_roll3_mse);
                    }
                    2 => {
                        cur_wp.act_sign = -cur_wp.act_sign;
                    }
                    3 => {
                        cur_wp.sensor_shift = if cur_wp.sensor_shift.abs() < 0.01 {
                            base_shift
                        } else {
                            0.0
                        };
                    }
                    4 => {
                        let mut nwp = cur_wp;
                        nwp.noise_uni = 0.12;
                        nwp.kick_prob = 0.25;
                        nwp.kick_amp = 0.45;
                        let pmn = run_phase_stepwise(&mut ag, &mut w, &nwp, dur, &mut prng);
                        sum_r += pmn.all_r * (dur as f64);
                        total_t += dur as f64;
                        sum_r3 += pmn.mean_roll3_mse;
                        n_ph += 1.0;
                        seed_pk = seed_pk.max(pmn.peak_roll3_mse);
                        continue;
                    }
                    _ => {
                        cur_wp.cue_goal = true;
                        cur_wp.sensor_shift = 0.0;
                    }
                }
                let pm = run_phase_stepwise(&mut ag, &mut w, &cur_wp, dur, &mut prng);
                sum_r += pm.all_r * (dur as f64);
                total_t += dur as f64;
                sum_r3 += pm.mean_roll3_mse;
                n_ph += 1.0;
                seed_pk = seed_pk.max(pm.peak_roll3_mse);
            }
            (
                sum_r / total_t,
                sum_r3 / n_ph,
                seed_pk,
                ag.conservation_error(),
            )
        });
        for (lr, mr3, seed_pk, cons) in rows {
            if seed_pk > 1.0 {
                c_pk1 += 1;
            }
            if seed_pk > 10.0 {
                c_pk10 += 1;
            }
            life_rs.push(lr);
            m_rol3s.push(mr3);
            p_rol3s.push(seed_pk);
            *max_cons = max_cons.max(cons);
        }

        let dr = summarize_dist(&life_rs);
        let dm = summarize_dist(&m_rol3s);
        let dp = summarize_dist(&p_rol3s);
        mean_rs[ai] = dr.mean;
        med_rs[ai] = dr.median;
        mean_r3[ai] = dm.mean;
        med_r3[ai] = dm.median;
        pk1_cnt[ai] = c_pk1;
        pk10_cnt[ai] = c_pk10;
        println!(
            "  {:<16} | {:>6.4} {:>6.4} {:>6.4} {:>6.4} | {:>8.5} {:>8.5} {:>8.5} {:>8.4} {:>4.1}% | {:>2}/{:<2} {:>2}/{:<2} {:>8.2}",
            name,
            dr.mean,
            dr.median,
            dr.p10,
            dr.min,
            dm.mean,
            dm.median,
            dm.p95,
            dm.max,
            dm.worst_share_pct,
            c_pk1,
            N_SEEDS,
            c_pk10,
            N_SEEDS,
            dp.max
        );
    }

    let ok_rls = pk10_cnt[2] <= 2
        && pk1_cnt[2] <= 18
        && mean_r3[2] <= 0.005
        && med_r3[2] <= 0.002
        && mean_rs[2] >= mean_rs[0] + 0.030
        && med_rs[2] >= med_rs[0] + 0.030
        && mean_rs[2] >= mean_rs[1] - 0.020;
    let ok_both = pk10_cnt[4] <= 2
        && pk1_cnt[4] <= 20
        && mean_r3[4] <= 0.005
        && med_r3[4] <= 0.002
        && mean_rs[4] >= mean_rs[0] + 0.030
        && med_rs[4] >= med_rs[0] + 0.030
        && mean_rs[4] >= mean_rs[3] - 0.020;
    let ok = ok_rls && ok_both && *max_cons < 1e-12;
    println!("  R134-1 => {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_r134_2(max_cons: &mut f64) -> bool {
    println!(
        "\n--- R134-2: Fixed 6-Root-Cause Long Life ({N_SEEDS} Unseen Seeds, ExogNoise & Recovery Time) ---"
    );
    let mut wp_goal = WorldParams::base();
    wp_goal.goal = -0.40;
    let mut wp_flip = wp_goal;
    wp_flip.act_sign = -1.0;
    let mut wp_sens = wp_flip;
    wp_sens.sensor_shift = 0.25;
    let mut wp_noise = wp_sens;
    wp_noise.noise_uni = 0.12;
    wp_noise.kick_prob = 0.25;
    wp_noise.kick_amp = 0.45;
    let mut wp_cue = WorldParams::base();
    wp_cue.cue_goal = true;

    let schedule: [(&str, WorldParams, usize); 9] = [
        ("P0:BaseA   ", WorldParams::base(), 3072),
        ("P1:GoalShf ", wp_goal, 3072),
        ("P2a:TmpFlp ", wp_flip, 512),
        ("P2b:TmpRec ", wp_goal, 2560),
        ("P3:PermFlp ", wp_flip, 3072),
        ("P4:SensShf ", wp_sens, 3072),
        ("P5:ExogNs  ", wp_noise, 3072),
        ("P6:CueWake ", wp_cue, 3072),
        ("P7:ReturnA ", WorldParams::base(), 3072),
    ];

    let arms = [
        ("Default  Scalar", false, false, false),
        ("AdaptBth Scalar", true, true, false),
        ("AdaptBth DirFrg", true, true, true),
    ];

    let mut life_mean = [0.0f64; 3];
    let mut exog_mean_lr = [0.0f64; 3];
    let mut exog_med_lr = [0.0f64; 3];
    let mut exog_p95_r3 = [0.0f64; 3];
    let mut p1_med_rec = [0.0f64; 3];
    let mut p3_med_rec = [0.0f64; 3];
    let mut pk10_cnt = [0usize; 3];
    let mut max_pk = [0.0f64; 3];

    for (ai, &(name, arls, aalpha, dir_f)) in arms.iter().enumerate() {
        let mut ph_lr: Vec<Vec<f64>> = vec![Vec::with_capacity(N_SEEDS); schedule.len()];
        let mut ph_r3: Vec<Vec<f64>> = vec![Vec::with_capacity(N_SEEDS); schedule.len()];
        let mut ph_rec: Vec<Vec<f64>> = vec![Vec::with_capacity(N_SEEDS); schedule.len()];
        let mut ph_unrec = vec![0usize; schedule.len()];
        let mut life_r = Vec::with_capacity(N_SEEDS);
        let mut life_pk = Vec::with_capacity(N_SEEDS);

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let mut ag = UnifiedDynAgent::new(make_embodied_cfg(seed, arls, aalpha, dir_f));
            let mut w = EmbodiedWorld::new(seed);
            let mut prng = seed * 31337 + 11;
            ag.step_observe(&w.obs(&schedule[0].1), None);

            let mut pms = Vec::with_capacity(schedule.len());
            let mut sr = 0.0;
            let mut st = 0.0;
            let mut spk = 0.0f64;
            for (_, wp, steps) in &schedule {
                let pm = run_phase_stepwise(&mut ag, &mut w, wp, *steps, &mut prng);
                sr += pm.all_r * (*steps as f64);
                st += *steps as f64;
                spk = spk.max(pm.peak_roll3_mse);
                pms.push(pm);
            }
            (pms, sr / st, spk, ag.conservation_error())
        });
        for (pms, lr, spk, cons) in rows {
            for (pi, pm) in pms.into_iter().enumerate() {
                ph_lr[pi].push(pm.late_r);
                ph_r3[pi].push(pm.mean_roll3_mse);
                ph_rec[pi].push(pm.recovery_steps as f64);
                if !pm.recovered {
                    ph_unrec[pi] += 1;
                }
            }
            life_r.push(lr);
            life_pk.push(spk);
            *max_cons = max_cons.max(cons);
        }

        let dl = summarize_dist(&life_r);
        let dp = summarize_dist(&life_pk);
        let c10 = life_pk.iter().filter(|&&x| x > 10.0).count();
        let c1 = life_pk.iter().filter(|&&x| x > 1.0).count();
        life_mean[ai] = dl.mean;
        pk10_cnt[ai] = c10;
        max_pk[ai] = dp.max;
        println!(
            "  [{name}] LifeR mean={:.4} med={:.4} p10={:.4} | PkRol3 med={:.4} p95={:.4} max={:.2} (Pk>1:{c1}/{N_SEEDS}, Pk>10:{c10}/{N_SEEDS})",
            dl.mean, dl.median, dl.p10, dp.median, dp.p95, dp.max
        );
        for (pi, (pname, _, _)) in schedule.iter().enumerate() {
            let dlr = summarize_dist(&ph_lr[pi]);
            let dr3 = summarize_dist(&ph_r3[pi]);
            let drc = summarize_dist(&ph_rec[pi]);
            if pi == 6 {
                exog_mean_lr[ai] = dlr.mean;
                exog_med_lr[ai] = dlr.median;
                exog_p95_r3[ai] = dr3.p95;
            }
            if pi == 1 {
                p1_med_rec[ai] = drc.median;
            }
            if pi == 4 {
                p3_med_rec[ai] = drc.median;
            }
            println!(
                "    {pname} | LR mean={:.4} med={:.4} p10={:.4} | R3 mean={:.5} med={:.5} p95={:.5} | Rec med={:>4.0} mean={:>4.0} unrec={}/{}",
                dlr.mean,
                dlr.median,
                dlr.p10,
                dr3.mean,
                dr3.median,
                dr3.p95,
                drc.median,
                drc.mean,
                ph_unrec[pi],
                N_SEEDS
            );
        }
    }

    let ok = exog_med_lr[2] >= 0.85
        && exog_mean_lr[2] >= exog_mean_lr[1] + 0.040
        && exog_p95_r3[2] <= 0.020
        && pk10_cnt[2] <= 2
        && max_pk[2] <= 25.0
        && life_mean[2] >= life_mean[0] + 0.060
        && p1_med_rec[2] <= 450.0
        && p3_med_rec[2] <= 300.0
        && *max_cons < 1e-12;
    println!("  R134-2 => {}", if ok { "PASS" } else { "FAIL" });
    ok
}

/// Read-only blind dormant-unit diagnostic (zero mutation to `model_bytes()`):
/// extracts `w_trial` and `q_proj` of `proven && c == 0` units for Stage 13.5 handoff audit.
fn blind_dormant_read_q_delta(ag: &UnifiedDynAgent) -> [f64; 2] {
    let v: Value = serde_json::from_slice(&save_bytes(ag).expect("save")).expect("json");
    let states: Vec<(u64, f64)> = v["rt"]["states"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|e| Some((e[0].as_u64()?, e[1].as_f64()?)))
                .collect()
        })
        .unwrap_or_default();
    let active_ids: Vec<u64> = v["model"]["active_ids"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
        .unwrap_or_default();
    let units = v["model"]["units"].as_array();
    let Some(units) = units else {
        return [0.0, 0.0];
    };
    let mut phi = vec![1.0f64];
    for &aid in &active_ids {
        let c = units
            .iter()
            .find(|u| u["id"].as_u64() == Some(aid))
            .and_then(|u| u["c"].as_f64())
            .unwrap_or(0.0);
        let x = states
            .iter()
            .find(|(id, _)| *id == aid)
            .map_or(0.0, |(_, x)| *x);
        phi.push(c * x);
    }
    let mut best_gap = 0.0f64;
    let mut best_delta = [0.0f64; 2];
    for u in units {
        let proven = u["proven"].as_bool().unwrap_or(false);
        let c = u["c"].as_f64().unwrap_or(0.0);
        if !proven || c > 0.0 {
            continue;
        }
        let uid = u["id"].as_u64().unwrap_or(0);
        let x_raw = states
            .iter()
            .find(|(id, _)| *id == uid)
            .map_or(0.0, |(_, x)| *x);
        let x_mean = u["x_mean"].as_f64().unwrap_or(0.0);
        let qp: Vec<f64> = u["q_proj"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
            .unwrap_or_default();
        let proj = if qp.len() == phi.len() {
            qp.iter().zip(phi.iter()).map(|(q, p)| q * p).sum::<f64>()
        } else {
            x_mean
        };
        let x_perp = x_raw - proj;
        let wt: Vec<f64> = u["w_trial"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
            .unwrap_or_default();
        if wt.len() >= 2 {
            let d0 = wt[0] * x_perp;
            let d1 = wt[1] * x_perp;
            let gap = (d1 - d0).abs();
            if gap > best_gap {
                best_gap = gap;
                best_delta = [d0, d1];
            }
        }
    }
    best_delta
}

fn run_r134_3(max_cons: &mut f64) -> bool {
    println!(
        "\n--- R134-3: Zero-Evidence Non-Chattering & Dormant Memory Audit ({N_SEEDS} Unseen Seeds) ---"
    );
    let arms = [
        ("Fixed0.96 Scalar", false, 0.96, false),
        ("Fixed0.96 DirFrg", false, 0.96, true),
        ("AdaptRLS  Scalar", true, 0.9992, false),
        ("AdaptRLS  DirFrg", true, 0.9992, true),
    ];

    let mut all_ok = true;
    println!(
        "  {:<18} | {:>8} {:>8} | {:>12} | {:>8} {:>9} {:>9}",
        "Arm", "P3_C0Adp", "P3_C1Nat", "Chatter0->1", "Consist", "BlindInt", "BlindRev"
    );

    for &(name, arls, rlam, dir_f) in &arms {
        let mut c0_acc = 0.0;
        let mut c1_nat = 0.0;
        let mut c1_blind_int = 0.0;
        let mut c1_blind_rev = 0.0;
        let mut chat_seeds = 0usize;
        let mut chat_max = 0usize;
        let mut cons_ok = 0usize;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 6;
            cfg.predict_obs = false;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = arls;
            cfg.readout_lambda = rlam;
            cfg.alpha_pool = vec![1.0, 0.5];
            cfg.enable_directional_forgetting = dir_f;

            let mut ag = UnifiedDynAgent::new(cfg);
            let mut rng = seed * 65537 + 3;

            let step_ctx = |ag: &mut UnifiedDynAgent,
                            ctx: usize,
                            sign: f64,
                            learn: bool,
                            blind: bool,
                            rng: &mut u64|
             -> f64 {
                let sv = r_sign(rng);
                let obs = if ctx == 0 { [sv, 0.0] } else { [0.0, sv] };
                ag.step_observe(&obs, None);
                let mut q = ag.query_q_values();
                if blind {
                    let bd = blind_dormant_read_q_delta(ag);
                    q[0] += bd[0];
                    q[1] += bd[1];
                }
                let best = if (q[1] - q[0]).abs() <= 1e-12 {
                    (rng_u64(rng) & 1) as usize
                } else {
                    usize::from(q[1] > q[0])
                };
                let eps = if learn { 0.25 } else { 0.0 };
                let act = if learn && rng_f64(rng) < eps {
                    (rng_u64(rng) & 1) as usize
                } else {
                    best
                };
                let mu = if (q[1] - q[0]).abs() <= 1e-12 {
                    0.5
                } else if act == best {
                    1.0 - 0.5 * eps
                } else {
                    0.5 * eps
                };
                let u = if act == 1 { 1.0 } else { -1.0 };
                let target = sign * sv;
                let bu = if best == 1 { 1.0 } else { -1.0 };
                ag.step_transition_with_prob(act, Some(mu), u * target, &obs, false, learn);
                if bu * target > 0.0 { 1.0 } else { 0.0 }
            };

            for t in 0..4096usize {
                let _ = step_ctx(&mut ag, t & 1, 1.0, true, false, &mut rng);
            }

            let us0 = ag.units();
            let mut c1_ids: Vec<u64> = us0
                .iter()
                .filter(|u| {
                    [u.j.src, u.k.src, u.l.src]
                        .iter()
                        .any(|s| matches!(s, Src::Obs(1)))
                })
                .map(|u| u.id)
                .collect();
            for _ in 0..4 {
                for u in &us0 {
                    if !c1_ids.contains(&u.id)
                        && [u.j.src, u.k.src, u.l.src]
                            .iter()
                            .any(|s| matches!(s, Src::Unit(pid) if c1_ids.contains(pid)))
                    {
                        c1_ids.push(u.id);
                    }
                }
            }
            let mut prev_c: Vec<(u64, bool)> = us0
                .iter()
                .filter(|u| c1_ids.contains(&u.id))
                .map(|u| (u.id, u.c > 0.0))
                .collect();
            let mut seed_chat = 0usize;

            for _ in 0..2048usize {
                let _ = step_ctx(&mut ag, 0, -1.0, true, false, &mut rng);
                let now_us = ag.units();
                for (id, was_on) in &mut prev_c {
                    let is_on = now_us
                        .iter()
                        .find(|u| u.id == *id)
                        .is_some_and(|u| u.c > 0.0);
                    if !*was_on && is_on {
                        seed_chat += 1;
                    }
                    *was_on = is_on;
                }
            }
            let cons = ag.conservation_error();
            let is_cons_ok = ag.active_set_consistent() && ag.dangling_ref_count() == 0;

            // Frozen evaluations (C0 reversed, C1 native, C1 blind intact, C1 blind reversed)
            let snap_mb = ag.model_bytes().expect("mb");
            let mut f_nat = ag.clone();
            let mut f_bi = ag.clone();
            let mut f_br = ag.clone();
            let mut r_e0 = seed * 71111 + 5;
            let mut r_e1 = seed * 72221 + 7;
            let mut r_e2 = seed * 72221 + 7;
            let (mut h0, mut h1, mut hbi, mut hbr) = (0.0, 0.0, 0.0, 0.0);
            for _ in 0..256 {
                h0 += step_ctx(&mut f_nat, 0, -1.0, false, false, &mut r_e0);
                h1 += step_ctx(&mut f_nat, 1, 1.0, false, false, &mut r_e1);
                hbi += step_ctx(&mut f_bi, 1, 1.0, false, true, &mut r_e2.clone());
                hbr += step_ctx(&mut f_br, 1, -1.0, false, true, &mut r_e2);
            }
            let mb_ok = f_bi.model_bytes().expect("mb2") == snap_mb;
            (
                seed_chat,
                cons,
                is_cons_ok,
                mb_ok,
                [h0 / 256.0, h1 / 256.0, hbi / 256.0, hbr / 256.0],
            )
        });
        for (seed_chat, cons, is_cons_ok, mb_ok, h) in rows {
            if seed_chat > 0 {
                chat_seeds += 1;
                chat_max = chat_max.max(seed_chat);
            }
            *max_cons = max_cons.max(cons);
            if is_cons_ok {
                cons_ok += 1;
            }
            if !mb_ok {
                all_ok = false;
            }
            c0_acc += h[0];
            c1_nat += h[1];
            c1_blind_int += h[2];
            c1_blind_rev += h[3];
        }

        let n = N_SEEDS as f64;
        let m_c0 = c0_acc / n;
        println!(
            "  {:<18} | {:>7.2}% {:>7.2}% | {:>2}/{:<2} (max={chat_max:<2}) | {:>3}/{:<3} | {:>8.2}% {:>8.2}%",
            name,
            100.0 * m_c0,
            100.0 * c1_nat / n,
            chat_seeds,
            N_SEEDS,
            cons_ok,
            N_SEEDS,
            100.0 * c1_blind_int / n,
            100.0 * c1_blind_rev / n
        );
        if chat_seeds > 0 || m_c0 < 0.95 || cons_ok != N_SEEDS {
            all_ok = false;
        }
    }
    let ok = all_ok && *max_cons < 1e-12;
    println!("  R134-3 => {}", if ok { "PASS" } else { "FAIL" });
    ok
}

struct ParityOut {
    first1024_acc: f64,
    full_acc: f64,
    late1024_acc: f64,
    full_net_r: f64,
}

fn run_parity_mask(
    ag: &mut UnifiedDynAgent,
    mask: &[usize],
    steps: usize,
    rng: &mut u64,
) -> ParityOut {
    let eps = 0.25;
    let (mut f_hits, mut all_hits, mut l_hits) = (0usize, 0usize, 0usize);
    let mut r_sum = 0.0;
    let late_start = steps.saturating_sub(1024);

    for t in 0..steps {
        let mut obs = [0.0f64; 10];
        for x in &mut obs {
            *x = r_sign(rng);
        }
        ag.step_observe(&obs, None);
        let q = ag.query_q_values();
        let best = if (q[1] - q[0]).abs() <= 1e-12 {
            (rng_u64(rng) & 1) as usize
        } else {
            usize::from(q[1] > q[0])
        };
        let act = if rng_f64(rng) < eps {
            (rng_u64(rng) & 1) as usize
        } else {
            best
        };
        let mu = if (q[1] - q[0]).abs() <= 1e-12 {
            0.5
        } else if act == best {
            1.0 - 0.5 * eps
        } else {
            0.5 * eps
        };
        let mut prod = 1.0;
        for &idx in mask {
            prod *= obs[idx];
        }
        let u = if act == 1 { 1.0 } else { -1.0 };
        let r = u * prod;
        let bu = if best == 1 { 1.0 } else { -1.0 };
        let ok = usize::from(bu * prod > 0.0);
        if t < 1024 {
            f_hits += ok;
        }
        all_hits += ok;
        if t >= late_start {
            l_hits += ok;
        }
        r_sum += r;
        ag.step_transition_with_prob(act, Some(mu), r, &obs, false, true);
    }
    ParityOut {
        first1024_acc: (f_hits as f64) / (1024.0f64.min(steps as f64)),
        full_acc: (all_hits as f64) / (steps as f64),
        late1024_acc: (l_hits as f64) / ((steps - late_start).max(1) as f64),
        full_net_r: r_sum / (steps as f64),
    }
}

fn run_r134_4(max_cons: &mut f64) -> bool {
    println!(
        "\n--- R134-4: Axis 5 Zero-Deletion Symmetric Cross-Transfer ({N_SEEDS} Unseen Seeds) ---"
    );
    let arms = [
        ("Default  Scalar", false, false),
        ("Default  DirFrg", false, true),
        ("AdaptRLS Scalar", true, false),
        ("AdaptRLS DirFrg", true, true),
    ];

    let mut s3_net = [0.0f64; 4];
    let mut s2_net = [0.0f64; 4];
    let mut s3_late = [0.0f64; 4];
    let mut dj_full = [0.0f64; 4];
    let mut s3_wins = [0usize; 4];

    for (ai, &(name, arls, dir_f)) in arms.iter().enumerate() {
        let (mut s3f, mut s3a, mut s3l, mut s3r) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut s2a, mut s2l, mut s2r) = (Vec::new(), Vec::new(), Vec::new());
        let (mut dja, mut djr) = (Vec::new(), Vec::new());
        let mut wins = 0usize;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let mut cfg = UnifiedDynConfig::new(10, 2, seed);
            cfg.substeps = 3;
            cfg.max_units = 48;
            cfg.max_active_units = 8;
            cfg.predict_obs = false;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = arls;
            cfg.enable_directional_forgetting = dir_f;
            cfg.alpha_pool = vec![1.0, 0.5];

            let mut base_ag = UnifiedDynAgent::new(cfg);
            let mut r1 = seed * 91117 + 1;
            let _ = run_parity_mask(&mut base_ag, &[0, 1], 4096, &mut r1);

            let mut br_a = base_ag.clone();
            let mut br_b = base_ag.clone();
            let p2_seed = seed * 92227 + 7;
            let _ = run_parity_mask(&mut br_a, &[0, 1, 2], 4096, &mut p2_seed.clone());
            let _ = run_parity_mask(&mut br_b, &[0, 1, 3], 4096, &mut p2_seed.clone());

            let p3_seed = seed * 93337 + 17;
            let mut a3 = br_a.clone();
            let a_s3 = run_parity_mask(&mut a3, &[0, 1, 2, 4], 4096, &mut p3_seed.clone());
            let a_s2 =
                run_parity_mask(&mut br_a.clone(), &[0, 1, 3, 5], 4096, &mut p3_seed.clone());
            let a_dj =
                run_parity_mask(&mut br_a.clone(), &[6, 7, 8, 9], 4096, &mut p3_seed.clone());
            let mut b3 = br_b.clone();
            let b_s3 = run_parity_mask(&mut b3, &[0, 1, 3, 5], 4096, &mut p3_seed.clone());
            let b_s2 =
                run_parity_mask(&mut br_b.clone(), &[0, 1, 2, 4], 4096, &mut p3_seed.clone());
            let b_dj =
                run_parity_mask(&mut br_b.clone(), &[6, 7, 8, 9], 4096, &mut p3_seed.clone());

            let cons = a3.conservation_error().max(b3.conservation_error());
            let r3 = 0.5 * (a_s3.full_net_r + b_s3.full_net_r);
            let r2 = 0.5 * (a_s2.full_net_r + b_s2.full_net_r);
            (
                cons,
                [
                    0.5 * (a_s3.first1024_acc + b_s3.first1024_acc),
                    0.5 * (a_s3.full_acc + b_s3.full_acc),
                    0.5 * (a_s3.late1024_acc + b_s3.late1024_acc),
                    r3,
                    0.5 * (a_s2.full_acc + b_s2.full_acc),
                    0.5 * (a_s2.late1024_acc + b_s2.late1024_acc),
                    r2,
                    0.5 * (a_dj.full_acc + b_dj.full_acc),
                    0.5 * (a_dj.full_net_r + b_dj.full_net_r),
                ],
            )
        });
        for (cons, v) in rows {
            *max_cons = max_cons.max(cons);
            if v[3] > v[6] {
                wins += 1;
            }
            s3f.push(v[0]);
            s3a.push(v[1]);
            s3l.push(v[2]);
            s3r.push(v[3]);
            s2a.push(v[4]);
            s2l.push(v[5]);
            s2r.push(v[6]);
            dja.push(v[7]);
            djr.push(v[8]);
        }

        let d3r = summarize_dist(&s3r);
        let d2r = summarize_dist(&s2r);
        let ddr = summarize_dist(&djr);
        let d3l = summarize_dist(&s3l);
        let dda = summarize_dist(&dja);
        s3_net[ai] = d3r.mean;
        s2_net[ai] = d2r.mean;
        s3_late[ai] = d3l.mean;
        dj_full[ai] = dda.mean;
        s3_wins[ai] = wins;
        println!(
            "  [{name}] S3>S2={wins}/{N_SEEDS} (delta={:+.4}) | S3: 1k={:.2}% Full={:.2}% Late={:.2}% NetR={:+.4}(med={:+.4},p10={:+.4}) | S2: Full={:.2}% Late={:.2}% NetR={:+.4} | Disj: Full={:.2}% NetR={:+.4}",
            d3r.mean - d2r.mean,
            100.0 * summarize_dist(&s3f).mean,
            100.0 * summarize_dist(&s3a).mean,
            100.0 * d3l.mean,
            d3r.mean,
            d3r.median,
            d3r.p10,
            100.0 * summarize_dist(&s2a).mean,
            100.0 * summarize_dist(&s2l).mean,
            d2r.mean,
            100.0 * dda.mean,
            ddr.mean
        );
    }

    let ok_def = s3_wins[1] >= 40
        && (s3_net[1] - s2_net[1]) >= 0.20
        && s3_late[1] >= 0.95
        && dj_full[1] <= 0.65
        && s3_net[1] >= s3_net[0] - 0.040;
    let ok_adp = s3_wins[3] >= 40
        && (s3_net[3] - s2_net[3]) >= 0.20
        && s3_late[3] >= 0.95
        && dj_full[3] <= 0.65
        && s3_net[3] >= s3_net[2] - 0.040;
    let ok = ok_def && ok_adp && *max_cons < 1e-12;
    println!("  R134-4 => {}", if ok { "PASS" } else { "FAIL" });
    ok
}

pub fn run_stage13_4() -> bool {
    println!(
        "\n=== Stage 13.4 Confirmatory Suite ({N_SEEDS} Unseen Seeds {BASE_SEED}..={}) ===",
        BASE_SEED + (N_SEEDS as u64) - 1
    );
    let mut max_cons = 0.0f64;
    let r1 = run_r134_1(&mut max_cons);
    let r2 = run_r134_2(&mut max_cons);
    let r3 = run_r134_3(&mut max_cons);
    let r4 = run_r134_4(&mut max_cons);
    let passed = [r1, r2, r3, r4].into_iter().filter(|&b| b).count();
    let all = passed == 4;
    println!(
        "\nSTAGE 13.4 SUMMARY: R134-1={} R134-2={} R134-3={} R134-4={} | max_cons={max_cons:.3e} => {} ({passed}/4)",
        if r1 { "PASS" } else { "FAIL" },
        if r2 { "PASS" } else { "FAIL" },
        if r3 { "PASS" } else { "FAIL" },
        if r4 { "PASS" } else { "FAIL" },
        if all { "PASS" } else { "FAIL" }
    );
    all
}
