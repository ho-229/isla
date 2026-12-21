//! Stage 13.4 Principle 2 Probe: Prior-Capped Kulhavy Directional Forgetting (`LinRls`)
//! evaluated on Codex's 5-Axis Distributional Lifetime Dashboard (48 dev seeds):
//!   1. Lifetime cumulative net reward (mean / median / p10 / min + paired wins)
//!   2. Severe failure probability (tail rollout blowup & control collapse rates)
//!   3. Failure severity (per-seed mean & peak aligned 3-step MSE: mean / median / p95 / max / worst-share)
//!   4. Recovery time after regime shifts (steps until trailing-128 reward >= 0.85)
//!   5. Frontier preservation (zero-deletion symmetric 3-way vs 2-way vs disjoint cross-transfer)
//!
//! Strictly disjoint dev seeds (`793050..=793097`, `794000..=794247`); default core behavior
//! (`probes.directional_forgetting = false`) remains bit-identical to frozen Stage 13.2 (`1792bd4`).

use isla_core::{RolloutMode, Src, UnifiedDynAgent, UnifiedDynConfig};
use isla_lab::par_map_seeds;

#[inline]
fn rng_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn rng_f64(state: &mut u64) -> f64 {
    ((rng_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn rng_sign(state: &mut u64) -> f64 {
    if (rng_u64(state) & 1) == 0 { -1.0 } else { 1.0 }
}

// ============================================================================
// Distributional Summary Helpers (Mean / Median / P10 / P95 / Max / WorstShare)
// ============================================================================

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
    assert!(!vals.is_empty());
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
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

// ============================================================================
// Aligned Continuous Embodied Inertial World (Exact 1-Step Aligned Roll3M)
// ============================================================================

#[derive(Clone, Copy, Debug)]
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

#[derive(Clone, Debug)]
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
        let cue = rng_sign(&mut rng);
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
            xi += wp.kick_amp * rng_sign(&mut self.rng);
        }
        let nv = (wp.gamma_v * self.v + wp.act_gain * wp.act_sign * u + xi).clamp(-1.2, 1.2);
        let np = (wp.gamma_p * self.p + 0.12 * nv).clamp(-0.95, 0.95);
        let g = self.active_goal(wp);
        let reward = (1.0 - 2.0 * (np - g).powi(2)).clamp(-1.5, 1.0);
        self.p = np;
        self.v = nv;
        self.cue_timer += 1;
        if self.cue_timer.is_multiple_of(32) {
            self.cue = rng_sign(&mut self.rng);
        }
        (self.obs(wp), reward)
    }

    fn oracle_action(&self, wp: &WorldParams, horizon: usize) -> usize {
        let n_plans = 1usize << horizon;
        let g = self.active_goal(wp);
        let mut best_a0 = 0usize;
        let mut best_ret = f64::NEG_INFINITY;
        for mask in 0..n_plans {
            let mut tp = self.p;
            let mut tv = self.v;
            let mut ret = 0.0;
            for k in 0..horizon {
                let a = (mask >> k) & 1;
                let u = if a == 1 { 1.0 } else { -1.0 };
                tv = (wp.gamma_v * tv + wp.act_gain * wp.act_sign * u).clamp(-1.2, 1.2);
                tp = (wp.gamma_p * tp + 0.12 * tv).clamp(-0.95, 0.95);
                ret += (1.0 - 2.0 * (tp - g).powi(2)).clamp(-1.5, 1.0);
            }
            if ret > best_ret {
                best_ret = ret;
                best_a0 = mask & 1;
            }
        }
        best_a0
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
            let a = (mask >> k) & 1;
            ret += rv.step(a).pred_reward.clamp(-2.0, 2.0);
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

/// Strictly time-aligned 3-step deterministic rollout MSE (called AFTER BOTH `world.step` AND
/// `ag.step_transition_with_prob`, so world and agent are at exact same timestamp `t+1`).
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

fn make_cfg(seed: u64, adapt_rls: bool, adapt_alpha: bool, dir_f: bool) -> UnifiedDynConfig {
    let mut cfg = UnifiedDynConfig::new(2, 2, seed);
    cfg.substeps = 2;
    cfg.max_units = 24;
    cfg.max_active_units = 6;
    cfg.predict_obs = true;
    cfg.enable_gating = true;
    cfg.enable_adaptive_rls = adapt_rls;
    cfg.enable_adaptive_alpha = adapt_alpha;
    cfg.enable_directional_forgetting = dir_f;
    cfg
}

#[derive(Clone, Default)]
struct PhaseRunOut {
    all_r: f64,
    late_r: f64,
    oracle_r: f64,
    rand_r: f64,
    late_obs_mse: f64,
    late_r_mse: f64,
    mean_roll3_mse: f64,
    peak_roll3_mse: f64,
    /// Steps until trailing-128 mean reward reaches `>= 0.85` (`steps` if never recovered).
    recovery_steps: usize,
    recovered: bool,
}

fn run_phase_aligned(
    ag: &mut UnifiedDynAgent,
    world: &mut EmbodiedWorld,
    oracle_world: &mut EmbodiedWorld,
    rand_world: &mut EmbodiedWorld,
    wp: &WorldParams,
    steps: usize,
    pol_rng: &mut u64,
    rand_rng: &mut u64,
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
        let pred_obs0 = ag.query_next_obs(a).map_or(0.0, |v| v[0]);
        let pred_r = ag.query_reward(a);

        let (no, r) = world.step(a, wp);
        let oa = oracle_world.oracle_action(wp, 3);
        let (_, or_r) = oracle_world.step(oa, wp);
        let ra = (rng_u64(rand_rng) & 1) as usize;
        let (_, rr_r) = rand_world.step(ra, wp);

        out.all_r += r;
        out.oracle_r += or_r;
        out.rand_r += rr_r;
        if t >= late_start {
            out.late_r += r;
            out.late_obs_mse += (pred_obs0 - no[0]).powi(2);
            out.late_r_mse += (pred_r - r).powi(2);
        }

        // Trailing-128 recovery tracker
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

        // Advance agent FIRST so `world` and `ag` are strictly synchronized at t+1!
        ag.step_transition_with_prob(a, Some(mu), r, &no, false, true);

        // Step-by-step peak rollout MSE monitoring (zero subsampling blind spots)
        let rm = measure_aligned_roll3_mse(ag, world, wp);
        if rm > out.peak_roll3_mse {
            out.peak_roll3_mse = rm;
        }
        if t >= late_start {
            out.mean_roll3_mse += rm;
            roll_n += 1.0;
        }
    }
    let late_len = (steps - late_start).max(1) as f64;
    out.all_r /= steps.max(1) as f64;
    out.oracle_r /= steps.max(1) as f64;
    out.rand_r /= steps.max(1) as f64;
    out.late_r /= late_len;
    out.late_obs_mse /= late_len;
    out.late_r_mse /= late_len;
    out.mean_roll3_mse /= roll_n.max(1.0);
    out
}

// ============================================================================
// Test 1: Randomized Continuous Lives (48 seeds, Axes 1, 2, 3 + Exact 793057)
// ============================================================================

#[test]
fn s134_p0_randomized_lives_48seeds_5axis() {
    const N_SEEDS: usize = 48;
    const BASE_SEED: u64 = 793_050; // includes exact 793057 (index 7) + 32 fresh seeds!

    let arms = [
        ("Default  Scalar", false, false, false),
        ("Default  DirFrg", false, false, true),
        ("AdaptRLS Scalar", true, false, false),
        ("AdaptRLS DirFrg", true, false, true),
        ("AdaptBth Scalar", true, true, false),
        ("AdaptBth DirFrg", true, true, true),
    ];

    println!(
        "\n================================================================================================"
    );
    println!(
        "S134-P0: Randomized Continuous Lives — 48 Dev Seeds ({BASE_SEED}..={}), Strictly Aligned Roll3M",
        BASE_SEED + (N_SEEDS as u64) - 1
    );
    println!(
        "         Axes 1 (Net Reward), 2 (Severe Failure Prob), 3 (Tail Severity & Worst-Seed Share)"
    );
    println!(
        "================================================================================================"
    );
    println!(
        "{:<16} | {:>6} {:>6} {:>6} {:>6} | {:>8} {:>8} {:>8} {:>8} {:>5} | {:>6} {:>6} {:>7} | {:>9}",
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
        "MaxPk",
        "793057_Pk"
    );

    let mut arm_rewards: Vec<Vec<f64>> = Vec::new();

    for (name, arls, aalpha, dir_f) in arms {
        let mut life_rs = Vec::with_capacity(N_SEEDS);
        let mut mean_rol3s = Vec::with_capacity(N_SEEDS);
        let mut peak_rol3s = Vec::with_capacity(N_SEEDS);
        let mut fail_pk1 = 0usize;
        let mut fail_pk10 = 0usize;
        let mut bad_phases = 0usize;
        let mut tot_phases = 0usize;
        let mut s793057_pk = 0.0;
        let mut s793057_r = 0.0;
        let mut max_cons = 0.0f64;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let mut trng = seed * 99991 + 7;
            let base_gv = 0.80 + 0.08 * rng_f64(&mut trng);
            let base_goal = (0.32 + 0.16 * rng_f64(&mut trng)) * rng_sign(&mut trng);
            let base_shift = (0.18 + 0.14 * rng_f64(&mut trng)) * rng_sign(&mut trng);

            let mut base_wp = WorldParams::base();
            base_wp.gamma_v = base_gv;
            base_wp.goal = base_goal;

            let mut order = [0usize, 1, 2, 3, 4, 5];
            for i in (1..order.len()).rev() {
                let j = (rng_u64(&mut trng) as usize) % (i + 1);
                order.swap(i, j);
            }

            let mut ag = UnifiedDynAgent::new(make_cfg(seed, arls, aalpha, dir_f));
            let mut w = EmbodiedWorld::new(seed);
            let mut ow = EmbodiedWorld::new(seed);
            let mut rw = EmbodiedWorld::new(seed);
            let mut prng = seed * 31337 + 19;
            let mut rrng = seed * 19937 + 41;
            ag.step_observe(&w.obs(&base_wp), None);

            let warm_len = 2048 + ((rng_u64(&mut trng) as usize) % 2049);
            let mut cur_wp = base_wp;
            let mut total_steps = 0.0;
            let mut sum_r = 0.0;
            let mut sum_rol3 = 0.0;
            let mut n_ph = 0.0;
            let mut seed_pk = 0.0f64;
            let mut seed_bad = 0usize;
            let mut seed_tot = 0usize;

            let pm0 = run_phase_aligned(
                &mut ag, &mut w, &mut ow, &mut rw, &cur_wp, warm_len, &mut prng, &mut rrng,
            );
            sum_r += pm0.all_r * (warm_len as f64);
            sum_rol3 += pm0.mean_roll3_mse;
            seed_pk = seed_pk.max(pm0.peak_roll3_mse);
            total_steps += warm_len as f64;
            n_ph += 1.0;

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
                        let pmb = run_phase_aligned(
                            &mut ag, &mut w, &mut ow, &mut rw, &flip_wp, burst, &mut prng,
                            &mut rrng,
                        );
                        sum_r += pmb.all_r * (burst as f64);
                        seed_pk = seed_pk.max(pmb.peak_roll3_mse);
                        total_steps += burst as f64;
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
                        let pmn = run_phase_aligned(
                            &mut ag, &mut w, &mut ow, &mut rw, &nwp, dur, &mut prng, &mut rrng,
                        );
                        sum_r += pmn.all_r * (dur as f64);
                        sum_rol3 += pmn.mean_roll3_mse;
                        seed_pk = seed_pk.max(pmn.peak_roll3_mse);
                        if pmn.late_r < pmn.rand_r {
                            seed_bad += 1;
                        }
                        seed_tot += 1;
                        total_steps += dur as f64;
                        n_ph += 1.0;
                        continue;
                    }
                    _ => {
                        cur_wp.cue_goal = true;
                        cur_wp.sensor_shift = 0.0;
                    }
                }
                let pm = run_phase_aligned(
                    &mut ag, &mut w, &mut ow, &mut rw, &cur_wp, dur, &mut prng, &mut rrng,
                );
                sum_r += pm.all_r * (dur as f64);
                sum_rol3 += pm.mean_roll3_mse;
                seed_pk = seed_pk.max(pm.peak_roll3_mse);
                if pm.late_r < pm.rand_r {
                    seed_bad += 1;
                }
                seed_tot += 1;
                total_steps += dur as f64;
                n_ph += 1.0;
            }
            (
                seed,
                sum_r / total_steps,
                sum_rol3 / n_ph,
                seed_pk,
                seed_bad,
                seed_tot,
                ag.conservation_error(),
            )
        });
        for (seed, lr, mr3, seed_pk, seed_bad, seed_tot, cons) in rows {
            bad_phases += seed_bad;
            tot_phases += seed_tot;
            if seed == 793_057 {
                s793057_pk = seed_pk;
                s793057_r = lr;
            }
            if seed_pk > 1.0 {
                fail_pk1 += 1;
            }
            if seed_pk > 10.0 {
                fail_pk10 += 1;
            }
            life_rs.push(lr);
            mean_rol3s.push(mr3);
            peak_rol3s.push(seed_pk);
            max_cons = max_cons.max(cons);
        }

        let dr = summarize_dist(&life_rs);
        let dm = summarize_dist(&mean_rol3s);
        let dp = summarize_dist(&peak_rol3s);
        println!(
            "{:<16} | {:>6.4} {:>6.4} {:>6.4} {:>6.4} | {:>8.5} {:>8.5} {:>8.5} {:>8.4} {:>4.1}% | {:>2}/{:<2}  {:>2}/{:<2}  {:>7.2} | {:>9.3} (r={:.3}) [badPh={bad_phases}/{tot_phases} cons={max_cons:.1e}]",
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
            fail_pk1,
            N_SEEDS,
            fail_pk10,
            N_SEEDS,
            dp.max,
            s793057_pk,
            s793057_r
        );
        arm_rewards.push(life_rs);
    }

    println!("\nPaired Net-Reward Head-to-Head (DirForg > Scalar out of {N_SEEDS} seeds):");
    for (pair_idx, label) in ["Default", "AdaptRLS", "AdaptBoth"].iter().enumerate() {
        let sc = &arm_rewards[pair_idx * 2];
        let df = &arm_rewards[pair_idx * 2 + 1];
        let wins = sc.iter().zip(df.iter()).filter(|(a, b)| b > a).count();
        let diffs: Vec<f64> = sc.iter().zip(df.iter()).map(|(a, b)| b - a).collect();
        let dd = summarize_dist(&diffs);
        println!(
            "  {label:<10}: wins={wins:>2}/{N_SEEDS} | mean_delta={:+.4} median_delta={:+.4} p10={:+.4} p95={:+.4}",
            dd.mean, dd.median, dd.p10, dd.p95
        );
    }
}

// ============================================================================
// Test 2: Fixed 6-Root-Cause Continuous Life (48 seeds, Axis 4 Recovery Time)
// ============================================================================

#[test]
fn s134_p1_fixed_life_48seeds_recovery_and_exog() {
    const N_SEEDS: usize = 48;
    const BASE_SEED: u64 = 794_000;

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
        ("Default  DirFrg", false, false, true),
        ("AdaptBth Scalar", true, true, false),
        ("AdaptBth DirFrg", true, true, true),
    ];

    println!(
        "\n================================================================================================"
    );
    println!(
        "S134-P1: Fixed 6-Root-Cause Life — 48 Dev Seeds ({BASE_SEED}..={}), Recovery Time (Axis 4)",
        BASE_SEED + (N_SEEDS as u64) - 1
    );
    println!(
        "================================================================================================"
    );

    for (name, arls, aalpha, dir_f) in arms {
        let mut ph_late_r: Vec<Vec<f64>> = vec![Vec::with_capacity(N_SEEDS); schedule.len()];
        let mut ph_rol3: Vec<Vec<f64>> = vec![Vec::with_capacity(N_SEEDS); schedule.len()];
        let mut ph_rec: Vec<Vec<f64>> = vec![Vec::with_capacity(N_SEEDS); schedule.len()];
        let mut ph_unrec: Vec<usize> = vec![0; schedule.len()];
        let mut life_r_all = Vec::with_capacity(N_SEEDS);
        let mut life_pk_rol3 = Vec::with_capacity(N_SEEDS);

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let mut ag = UnifiedDynAgent::new(make_cfg(seed, arls, aalpha, dir_f));
            let mut w = EmbodiedWorld::new(seed);
            let mut ow = EmbodiedWorld::new(seed);
            let mut rw = EmbodiedWorld::new(seed);
            let mut prng = seed * 31337 + 11;
            let mut rrng = seed * 19937 + 29;
            ag.step_observe(&w.obs(&schedule[0].1), None);

            let mut ph_rows = Vec::with_capacity(schedule.len());
            let mut s_r = 0.0;
            let mut s_t = 0.0;
            let mut s_pk = 0.0f64;
            for (_, wp, steps) in &schedule {
                let pm = run_phase_aligned(
                    &mut ag, &mut w, &mut ow, &mut rw, wp, *steps, &mut prng, &mut rrng,
                );
                ph_rows.push((
                    pm.late_r,
                    pm.mean_roll3_mse,
                    pm.recovery_steps as f64,
                    pm.recovered,
                ));
                s_r += pm.all_r * (*steps as f64);
                s_t += *steps as f64;
                s_pk = s_pk.max(pm.peak_roll3_mse);
            }
            (ph_rows, s_r / s_t, s_pk)
        });
        for (ph_rows, life_r, s_pk) in rows {
            for (pi, (lr, mr3, rec, recovered)) in ph_rows.into_iter().enumerate() {
                ph_late_r[pi].push(lr);
                ph_rol3[pi].push(mr3);
                ph_rec[pi].push(rec);
                if !recovered {
                    ph_unrec[pi] += 1;
                }
            }
            life_r_all.push(life_r);
            life_pk_rol3.push(s_pk);
        }

        let lr_d = summarize_dist(&life_r_all);
        let pk_d = summarize_dist(&life_pk_rol3);
        let pk1 = life_pk_rol3.iter().filter(|&&x| x > 1.0).count();
        println!(
            "\n--- {name} | LifeR mean={:.4} med={:.4} p10={:.4} | PeakRol3 med={:.4} p95={:.4} max={:.2} (Pk>1: {pk1}/{N_SEEDS}) ---",
            lr_d.mean, lr_d.median, lr_d.p10, pk_d.median, pk_d.p95, pk_d.max
        );
        println!(
            "  {:<12} | {:>6} {:>6} {:>6} | {:>8} {:>8} {:>8} | {:>7} {:>7} {:>6}",
            "Phase",
            "MeanLR",
            "MedLR",
            "P10LR",
            "MeanR3",
            "MedR3",
            "P95R3",
            "MedRec",
            "MeanRec",
            "Unrec"
        );
        for (pi, (pname, _, _)) in schedule.iter().enumerate() {
            let dlr = summarize_dist(&ph_late_r[pi]);
            let dr3 = summarize_dist(&ph_rol3[pi]);
            let drc = summarize_dist(&ph_rec[pi]);
            println!(
                "  {:<12} | {:>6.4} {:>6.4} {:>6.4} | {:>8.5} {:>8.5} {:>8.5} | {:>7.0} {:>7.0} {:>2}/{:<2}",
                pname,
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
}

// ============================================================================
// Test 3: Axis 5 — Zero-Deletion Symmetric Cross-Transfer Benchmark (48 seeds)
//   Phase 1: x0*x1
//   Branch A: x0*x1*x2 -> fork to Shared3(x0*x1*x2*x4), Shared2(x0*x1*x3*x5), Disjoint(x6*x7*x8*x9)
//   Branch B: x0*x1*x3 -> fork to Shared3(x0*x1*x3*x5), Shared2(x0*x1*x2*x4), Disjoint(x6*x7*x8*x9)
// ============================================================================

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
    let mut f_hits = 0usize;
    let mut all_hits = 0usize;
    let mut l_hits = 0usize;
    let mut r_sum = 0.0;
    let late_start = steps.saturating_sub(1024);

    for t in 0..steps {
        let mut obs = [0.0f64; 10];
        for x in &mut obs {
            *x = rng_sign(rng);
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

#[test]
fn s134_p2_axis5_zero_deletion_cross_transfer_48seeds() {
    const N_SEEDS: usize = 48;
    const BASE_SEED: u64 = 794_100;

    let arms = [
        ("Default  Scalar", false, false),
        ("Default  DirFrg", false, true),
        ("AdaptRLS Scalar", true, false),
        ("AdaptRLS DirFrg", true, true),
    ];

    println!(
        "\n================================================================================================"
    );
    println!(
        "S134-P2: Axis 5 — Zero-Deletion Symmetric Cross-Transfer (48 dev seeds, 10ch, 4,096 steps/stage)"
    );
    println!(
        "================================================================================================"
    );

    for (name, arls, dir_f) in arms {
        let mut s3_f = Vec::with_capacity(N_SEEDS);
        let mut s3_a = Vec::with_capacity(N_SEEDS);
        let mut s3_l = Vec::with_capacity(N_SEEDS);
        let mut s3_r = Vec::with_capacity(N_SEEDS);
        let mut s2_f = Vec::with_capacity(N_SEEDS);
        let mut s2_a = Vec::with_capacity(N_SEEDS);
        let mut s2_l = Vec::with_capacity(N_SEEDS);
        let mut s2_r = Vec::with_capacity(N_SEEDS);
        let mut dj_f = Vec::with_capacity(N_SEEDS);
        let mut dj_a = Vec::with_capacity(N_SEEDS);
        let mut dj_l = Vec::with_capacity(N_SEEDS);
        let mut dj_r = Vec::with_capacity(N_SEEDS);
        let mut s3_beats_s2 = 0usize;

        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + s as u64;
            let mut cfg = UnifiedDynConfig::new(10, 2, seed);
            cfg.substeps = 3;
            cfg.max_units = 48;
            cfg.max_active_units = 8;
            cfg.predict_obs = false;
            cfg.enable_gating = false;
            cfg.enable_adaptive_rls = arls;
            cfg.alpha_pool = vec![1.0, 0.5];
            cfg.enable_directional_forgetting = dir_f;

            // Phase 1: learn x0*x1
            let mut base_ag = UnifiedDynAgent::new(cfg);
            let mut r1 = seed * 91117 + 1;
            let _ = run_parity_mask(&mut base_ag, &[0, 1], 4096, &mut r1);

            // Symmetric Phase 2 branches: A learns x0*x1*x2, B learns x0*x1*x3
            let mut br_a = base_ag.clone();
            let mut br_b = base_ag.clone();
            let p2_seed = seed * 92227 + 7;
            let _ = run_parity_mask(&mut br_a, &[0, 1, 2], 4096, &mut p2_seed.clone());
            let _ = run_parity_mask(&mut br_b, &[0, 1, 3], 4096, &mut p2_seed.clone());

            let p3_seed = seed * 93337 + 17;
            // Branch A forks
            let a_s3 =
                run_parity_mask(&mut br_a.clone(), &[0, 1, 2, 4], 4096, &mut p3_seed.clone());
            let a_s2 =
                run_parity_mask(&mut br_a.clone(), &[0, 1, 3, 5], 4096, &mut p3_seed.clone());
            let a_dj =
                run_parity_mask(&mut br_a.clone(), &[6, 7, 8, 9], 4096, &mut p3_seed.clone());
            // Branch B symmetric forks
            let b_s3 =
                run_parity_mask(&mut br_b.clone(), &[0, 1, 3, 5], 4096, &mut p3_seed.clone());
            let b_s2 =
                run_parity_mask(&mut br_b.clone(), &[0, 1, 2, 4], 4096, &mut p3_seed.clone());
            let b_dj =
                run_parity_mask(&mut br_b.clone(), &[6, 7, 8, 9], 4096, &mut p3_seed.clone());
            (a_s3, b_s3, a_s2, b_s2, a_dj, b_dj)
        });
        for (a_s3, b_s3, a_s2, b_s2, a_dj, b_dj) in rows {
            let r3 = 0.5 * (a_s3.full_net_r + b_s3.full_net_r);
            let r2 = 0.5 * (a_s2.full_net_r + b_s2.full_net_r);
            if r3 > r2 {
                s3_beats_s2 += 1;
            }
            s3_f.push(0.5 * (a_s3.first1024_acc + b_s3.first1024_acc));
            s3_a.push(0.5 * (a_s3.full_acc + b_s3.full_acc));
            s3_l.push(0.5 * (a_s3.late1024_acc + b_s3.late1024_acc));
            s3_r.push(r3);
            s2_f.push(0.5 * (a_s2.first1024_acc + b_s2.first1024_acc));
            s2_a.push(0.5 * (a_s2.full_acc + b_s2.full_acc));
            s2_l.push(0.5 * (a_s2.late1024_acc + b_s2.late1024_acc));
            s2_r.push(r2);
            dj_f.push(0.5 * (a_dj.first1024_acc + b_dj.first1024_acc));
            dj_a.push(0.5 * (a_dj.full_acc + b_dj.full_acc));
            dj_l.push(0.5 * (a_dj.late1024_acc + b_dj.late1024_acc));
            dj_r.push(0.5 * (a_dj.full_net_r + b_dj.full_net_r));
        }

        let m = |v: &[f64]| summarize_dist(v);
        let d3r = m(&s3_r);
        let d2r = m(&s2_r);
        let ddr = m(&dj_r);
        println!(
            "\n--- {name} (Shared3 > Shared2 net return: {s3_beats_s2}/{N_SEEDS}, delta={:+.4}) ---",
            d3r.mean - d2r.mean
        );
        println!(
            "  Shared-3 | First1k={:>5.2}% Full={:>5.2}% Late1k={:>5.2}% | NetR mean={:+.4} med={:+.4} p10={:+.4}",
            100.0 * m(&s3_f).mean,
            100.0 * m(&s3_a).mean,
            100.0 * m(&s3_l).mean,
            d3r.mean,
            d3r.median,
            d3r.p10
        );
        println!(
            "  Shared-2 | First1k={:>5.2}% Full={:>5.2}% Late1k={:>5.2}% | NetR mean={:+.4} med={:+.4} p10={:+.4}",
            100.0 * m(&s2_f).mean,
            100.0 * m(&s2_a).mean,
            100.0 * m(&s2_l).mean,
            d2r.mean,
            d2r.median,
            d2r.p10
        );
        println!(
            "  Disjoint | First1k={:>5.2}% Full={:>5.2}% Late1k={:>5.2}% | NetR mean={:+.4} med={:+.4} p10={:+.4}",
            100.0 * m(&dj_f).mean,
            100.0 * m(&dj_a).mean,
            100.0 * m(&dj_l).mean,
            ddr.mean,
            ddr.median,
            ddr.p10
        );
    }
}

// ============================================================================
// Test 4: Direct Subspace Memory Retention Under Rapid Single-Context Reversal
//   Phase 1: Both contexts C0=[s0, 0] and C1=[0, s1] active (learn r0=+u*s0, r1=+u*s1)
//   Phase 2: ONLY C0 active for 2,048 steps AND C0 reverses (r0=-u*s0), C1 unseen (s1=0)
//   Phase 3: Frozen probe on C0 (must adapt!) AND C1 (must preserve unexcited memory!)
// ============================================================================

#[test]
fn s134_p3_unexcited_context_preservation_48seeds() {
    const N_SEEDS: usize = 48;
    const BASE_SEED: u64 = 794_200;

    let arms = [
        ("Fixed0.96 Scalar", false, 0.96, false),
        ("Fixed0.96 DirFrg", false, 0.96, true),
        ("AdaptRLS  Scalar", true, 0.9992, false),
        ("AdaptRLS  DirFrg", true, 0.9992, true),
    ];

    println!(
        "\n================================================================================================"
    );
    println!(
        "S134-P3: Unexcited Context Memory Preservation During Opposite-Context Flip (48 dev seeds)"
    );
    println!(
        "================================================================================================"
    );
    println!(
        "{:<18} | {:>9} {:>9} | {:>9} {:>9} {:>9} | {:>8} | {:>12}",
        "Arm", "P1_C0Acc", "P1_C1Acc", "P3_C0Adp", "P3_C1Ret", "C1_Med", "C1_P10", "Chatter0->1"
    );

    for (name, arls, rlam, dir_f) in arms {
        let mut p1_c0 = 0.0;
        let mut p1_c1 = 0.0;
        let mut p3_c0 = Vec::with_capacity(N_SEEDS);
        let mut p3_c1 = Vec::with_capacity(N_SEEDS);
        let mut chat_seeds = 0usize;
        let mut chat_max = 0usize;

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
                            rng: &mut u64|
             -> f64 {
                let sv = rng_sign(rng);
                let obs = if ctx == 0 { [sv, 0.0] } else { [0.0, sv] };
                ag.step_observe(&obs, None);
                let q = ag.query_q_values();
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
                let r = u * target;
                let bu = if best == 1 { 1.0 } else { -1.0 };
                ag.step_transition_with_prob(act, Some(mu), r, &obs, false, learn);
                if bu * target > 0.0 { 1.0 } else { 0.0 }
            };

            // Phase 1: 4,096 steps balanced C0 & C1
            for t in 0..4096usize {
                let ctx = t & 1;
                let _ = step_ctx(&mut ag, ctx, 1.0, true, &mut rng);
            }
            let mut f_ag1 = ag.clone();
            let mut c0_1 = 0.0;
            let mut c1_1 = 0.0;
            for _ in 0..256 {
                c0_1 += step_ctx(&mut f_ag1, 0, 1.0, false, &mut rng);
                c1_1 += step_ctx(&mut f_ag1, 1, 1.0, false, &mut rng);
            }

            // Phase 2: 2,048 steps ONLY C0 with FLIPPED sign (-1.0), C1 completely absent!
            // Monitor every Obs(1) unit for zero-evidence `c: 0 -> 1` chattering!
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
                let _ = step_ctx(&mut ag, 0, -1.0, true, &mut rng);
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

            // Phase 3: Frozen probe on C0 (flipped = -1.0) and C1 (original = +1.0)
            let mut f_ag3 = ag.clone();
            let mut c0_3 = 0.0;
            let mut c1_3 = 0.0;
            for _ in 0..256 {
                c0_3 += step_ctx(&mut f_ag3, 0, -1.0, false, &mut rng);
                c1_3 += step_ctx(&mut f_ag3, 1, 1.0, false, &mut rng);
            }
            (
                c0_1 / 256.0,
                c1_1 / 256.0,
                c0_3 / 256.0,
                c1_3 / 256.0,
                seed_chat,
            )
        });
        for (v_p1_c0, v_p1_c1, v_p3_c0, v_p3_c1, seed_chat) in rows {
            p1_c0 += v_p1_c0;
            p1_c1 += v_p1_c1;
            if seed_chat > 0 {
                chat_seeds += 1;
                chat_max = chat_max.max(seed_chat);
            }
            p3_c0.push(v_p3_c0);
            p3_c1.push(v_p3_c1);
        }

        let n = N_SEEDS as f64;
        let d0 = summarize_dist(&p3_c0);
        let d1 = summarize_dist(&p3_c1);
        println!(
            "{:<18} | {:>8.2}% {:>8.2}% | {:>8.2}% {:>8.2}% {:>8.2}% | {:>7.2}% | {:>2}/{:<2} (max={chat_max})",
            name,
            100.0 * p1_c0 / n,
            100.0 * p1_c1 / n,
            100.0 * d0.mean,
            100.0 * d1.mean,
            100.0 * d1.median,
            100.0 * d1.p10,
            chat_seeds,
            N_SEEDS
        );
    }
}
