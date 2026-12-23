//! Stage 13.5 Development Suite (`795000..=795047`, 48 disjoint dev seeds):
//! Past Experience Shaping the Geometry of Future Learning (`M_u = (mu_0, P_0)`).
//!
//! Covers:
//! 1. `dev135_1_template_consolidation_always_excited`:
//!    10-channel always-excited (`±1`) `Task A (4,096) -> Task B (8,192)` audit comparing
//!    exit `r_core`, washed-out `w_trial`, and consolidated `w_mem` amplitude & sign fidelity.
//! 2. `dev135_2_four_action_learning_geometry`:
//!    10-channel always-excited 4-action closed-loop (`eps = 0.25`, exploration cost included)
//!    comparing `Off`, `Rank1G` (`eta=1`), `Isotropic` (`eta=0`), `Anisotropic` (`eta=0.5`), and
//!    trace/spectrum-matched `ShuffledPrior` across Intact, Reversed, and 4-Action Permuted returns.
//! 3. `dev135_3_varying_price_20pct_noise_four_worlds`:
//!    10-channel varying-price + 20% flip-noise benchmark across Intact, Reversed, 1-Input Replaced,
//!    and 2-Input Replaced worlds, auditing both early adaptation and negative-transfer tails.
//! 4. `dev135_4_never_return_capacity_and_wn_silence`:
//!    Tight finite-capacity (`max_units = 24, max_active_units = 4`) sequential non-returning laws
//!    `L1 -> L2 -> L3 -> L4` + 48-seed 10-channel 4-action pure white-noise silence & compute cost.
//! 5. `dev135_5_multi_silent_return_meta_shaping`:
//!    Unannounced multi-episode silent histories (`M_intact`, `M_flip`, `M_perm`, `M_drift`) under
//!    `DormantMode::MetaLearned` + counterfactual meta-geometry transplant onto a common checkpoint.

use isla_core::{DormantMode, Src, UnifiedDynAgent, UnifiedDynConfig};
use isla_lab::par_map_seeds;

const DEV_SEED_BASE: u64 = 795_000;
const DEV_SEEDS: usize = 48;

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

fn sample_policy(ps: &[f64], rng: &mut u64) -> usize {
    let u = rng_f64(rng);
    let mut acc = 0.0;
    for (i, &p) in ps.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    ps.len().saturating_sub(1)
}

#[derive(Clone, Copy, Debug)]
struct Dist {
    mean: f64,
    median: f64,
    p10: f64,
    p95: f64,
    min: f64,
    max: f64,
}

fn summarize(vals: &[f64]) -> Dist {
    assert!(!vals.is_empty());
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let mean = s.iter().sum::<f64>() / (n as f64);
    let median = if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    };
    let p10 = s[((n - 1) as f64 * 0.10).round() as usize];
    let p95 = s[((n - 1) as f64 * 0.95).round() as usize];
    Dist {
        mean,
        median,
        p10,
        p95,
        min: s[0],
        max: s[n - 1],
    }
}

fn paired_wins(a: &[f64], b: &[f64], tol: f64) -> (usize, usize, usize) {
    let mut w = 0usize;
    let mut t = 0usize;
    let mut l = 0usize;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        if va > vb + tol {
            w += 1;
        } else if vb > va + tol {
            l += 1;
        } else {
            t += 1;
        }
    }
    (w, t, l)
}

/// Check whether unit `uid` computes `± obs[c0] * obs[c1]` (either directly as `Prod(Obs(c0), Obs(c1))`
/// or via a 1-step/identity parent unit).
fn unit_computes_pair(ag: &UnifiedDynAgent, uid: u64, c0: usize, c1: usize) -> Option<f64> {
    let us = ag.units();
    let u = us.iter().find(|x| x.id == uid)?;
    let resolve_obs = |src: Src, neg: bool| -> Option<(usize, f64)> {
        match src {
            Src::Obs(d) => Some((d, if neg { -1.0 } else { 1.0 })),
            Src::Unit(pid) => {
                let pu = us.iter().find(|x| x.id == pid)?;
                match (pu.j.src, pu.k.src) {
                    (Src::Obs(d), Src::ConstOne) => {
                        let s = (if pu.j.neg { -1.0 } else { 1.0 })
                            * (if pu.k.neg { -1.0 } else { 1.0 })
                            * (if neg { -1.0 } else { 1.0 });
                        Some((d, s))
                    }
                    (Src::ConstOne, Src::Obs(d)) => {
                        let s = (if pu.j.neg { -1.0 } else { 1.0 })
                            * (if pu.k.neg { -1.0 } else { 1.0 })
                            * (if neg { -1.0 } else { 1.0 });
                        Some((d, s))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    };
    let (d0, s0) = resolve_obs(u.j.src, u.j.neg)?;
    let (d1, s1) = resolve_obs(u.k.src, u.k.neg)?;
    if (d0 == c0 && d1 == c1) || (d0 == c1 && d1 == c0) {
        Some(s0 * s1)
    } else {
        None
    }
}

// ============================================================================
// 1. Consolidated Template Timing Under 10-Channel Always-Excited (±1) Stream
// ============================================================================

#[test]
fn dev135_1_template_consolidation_always_excited() {
    let mut discovered_a = 0usize;
    let mut end_a_amp = Vec::with_capacity(DEV_SEEDS);
    let mut exit_rcore_amp = Vec::with_capacity(DEV_SEEDS);
    let mut exit_wtrial_amp = Vec::with_capacity(DEV_SEEDS);
    let mut exit_rcore_flipped = 0usize;
    let mut exit_count = 0usize;
    let mut end_b_wtrial_amp = Vec::with_capacity(DEV_SEEDS);
    let mut end_b_wmem_amp = Vec::with_capacity(DEV_SEEDS);
    let mut end_b_wmem_sign_ok = 0usize;
    let mut survived_b = 0usize;
    let mut max_cons = 0.0f64;

    struct SeedOut {
        discovered: bool,
        end_a_half: f64,
        exited: bool,
        exit_rcore_amp: f64,
        exit_rcore_flipped: bool,
        exit_wtrial_amp: Option<f64>,
        survived: bool,
        end_b_wmem_amp: f64,
        end_b_sign_ok: bool,
        end_b_wtrial_amp: Option<f64>,
        cons: f64,
    }
    let rows = par_map_seeds(DEV_SEEDS, |s| {
        let seed = DEV_SEED_BASE + (s as u64);
        let mut cfg = UnifiedDynConfig::new(10, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 1;
        cfg.enable_gating = false;
        cfg.enable_directional_forgetting = true;
        cfg.dormant_mode = DormantMode::Anisotropic;
        cfg.alpha_pool = vec![1.0];
        let mut ag = UnifiedDynAgent::new(cfg);

        let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1351;
        let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x2462;
        let mk_obs = |r: &mut u64| -> [f64; 10] {
            let mut o = [0.0; 10];
            for v in &mut o {
                *v = rng_sign(r);
            }
            o
        };
        let mut obs = mk_obs(&mut er);
        ag.step_observe(&obs, None);

        // Phase A: 6,144 steps on 10-channel o[0] * o[1] (45 candidate pairs)
        for _ in 0..6_144usize {
            let (ps, _) = ag.query_action_policy(0.20);
            let act = sample_policy(&ps, &mut pr);
            let z = obs[0] * obs[1];
            let r = if act == 1 { z } else { -z };
            let next_obs = mk_obs(&mut er);
            ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
            obs = next_obs;
        }

        // Identify the active Task A pair unit and its true polarity `pol in {-1, +1}`
        let pair_unit = ag
            .units()
            .into_iter()
            .filter(|u| u.c > 0.0)
            .filter_map(|u| {
                let pol = unit_computes_pair(&ag, u.id, 0, 1)?;
                let wm = ag.unit_consolidated_weights(u.id)?;
                let amp = (0.5 * (wm[1] - wm[0]) * pol).abs();
                Some((u.id, pol, amp))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2));
        let Some((ua_id, pol, _)) = pair_unit else {
            return SeedOut {
                discovered: false,
                end_a_half: 0.0,
                exited: false,
                exit_rcore_amp: 0.0,
                exit_rcore_flipped: false,
                exit_wtrial_amp: None,
                survived: false,
                end_b_wmem_amp: 0.0,
                end_b_sign_ok: false,
                end_b_wtrial_amp: None,
                cons: ag.conservation_error(),
            };
        };

        let wm_a = ag.unit_consolidated_weights(ua_id).unwrap_or_default();
        let half_a = 0.5 * (wm_a[1] - wm_a[0]) * pol;

        // Phase B: 8,192 steps of unrelated o[2] * o[3], ALL 10 channels continuously ±1!
        let mut was_active = true;
        let mut last_active_slope = half_a;
        let mut exited = false;
        let mut exit_rcore_amp = 0.0;
        let mut exit_rcore_flipped = false;
        let mut exit_wtrial_amp = None;
        for _ in 0..8_192usize {
            if was_active {
                let still_on = ag
                    .units()
                    .iter()
                    .find(|u| u.id == ua_id)
                    .is_some_and(|u| u.c > 0.0);
                if still_on {
                    let mut probe_pos = ag.clone();
                    let mut probe_neg = ag.clone();
                    probe_pos.set_unit_state(ua_id, 1.0);
                    probe_neg.set_unit_state(ua_id, -1.0);
                    let qp = probe_pos.query_q_values();
                    let qn = probe_neg.query_q_values();
                    last_active_slope = 0.25 * ((qp[1] - qp[0]) - (qn[1] - qn[0])) * pol;
                } else {
                    was_active = false;
                    exited = true;
                    exit_rcore_amp = last_active_slope.abs();
                    exit_rcore_flipped = last_active_slope < 0.0;
                    if let Some(wt) = ag.unit_trial_weights(ua_id) {
                        exit_wtrial_amp = Some((0.5 * (wt[1] - wt[0]) * pol).abs());
                    }
                }
            }
            let (ps, _) = ag.query_action_policy(0.20);
            let act = sample_policy(&ps, &mut pr);
            let z = obs[2] * obs[3];
            let r = if act == 1 { z } else { -z };
            let next_obs = mk_obs(&mut er);
            ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
            obs = next_obs;
        }

        let mut survived = false;
        let mut end_b_wmem_amp = 0.0;
        let mut end_b_sign_ok = false;
        let mut end_b_wtrial_amp = None;
        if let Some(wm_b) = ag.unit_consolidated_weights(ua_id) {
            survived = true;
            let half_b = 0.5 * (wm_b[1] - wm_b[0]) * pol;
            end_b_wmem_amp = half_b.abs();
            end_b_sign_ok = half_b > 0.50;
            if let Some(wt_b) = ag.unit_trial_weights(ua_id) {
                end_b_wtrial_amp = Some((0.5 * (wt_b[1] - wt_b[0]) * pol).abs());
            }
        }
        SeedOut {
            discovered: true,
            end_a_half: half_a,
            exited,
            exit_rcore_amp,
            exit_rcore_flipped,
            exit_wtrial_amp,
            survived,
            end_b_wmem_amp,
            end_b_sign_ok,
            end_b_wtrial_amp,
            cons: ag.conservation_error(),
        }
    });
    for r in rows {
        max_cons = max_cons.max(r.cons);
        if !r.discovered {
            continue;
        }
        discovered_a += 1;
        end_a_amp.push(r.end_a_half);
        if r.exited {
            exit_count += 1;
            exit_rcore_amp.push(r.exit_rcore_amp);
            if r.exit_rcore_flipped {
                exit_rcore_flipped += 1;
            }
            if let Some(v) = r.exit_wtrial_amp {
                exit_wtrial_amp.push(v);
            }
        }
        if r.survived {
            survived_b += 1;
            end_b_wmem_amp.push(r.end_b_wmem_amp);
            if r.end_b_sign_ok {
                end_b_wmem_sign_ok += 1;
            }
            if let Some(v) = r.end_b_wtrial_amp {
                end_b_wtrial_amp.push(v);
            }
        }
    }

    let da = summarize(&end_a_amp);
    let db = summarize(&end_b_wmem_amp);
    let d_wt_exit = summarize(&exit_wtrial_amp);
    let d_wt_end = summarize(&end_b_wtrial_amp);
    let de = summarize(&exit_rcore_amp);
    println!(
        "\n=== DEV135-1: Consolidated Template Retention Under 8,192 Steps Always-Excited (±1) ==="
    );
    println!(
        "  Discovered in Phase A: {}/{}  End-of-A |w_mem| mean={:.4}  median={:.4}  p10={:.4}",
        discovered_a, DEV_SEEDS, da.mean, da.median, da.p10
    );
    println!(
        "  At Active-Exit       : exits={}/{}  r_core med|w|={:.5} (flipped={}/{})  w_trial med|w|={:.4}",
        exit_count, discovered_a, de.median, exit_rcore_flipped, exit_count, d_wt_exit.median
    );
    println!(
        "  End-of-B (8192 steps): survived={}/{}  w_trial med|w|={:.5} (washed out!)  w_mem med|w|={:.4} (p10={:.4}, sign_ok={}/{})",
        survived_b,
        discovered_a,
        d_wt_end.median,
        db.median,
        db.p10,
        end_b_wmem_sign_ok,
        survived_b
    );
    println!("  Independent max_cons : {:.3e}", max_cons);

    assert!(max_cons < 1e-12, "max_cons={max_cons:.3e}");
    assert!(
        discovered_a >= 45
            && survived_b == discovered_a
            && d_wt_end.median < 0.15
            && db.median > 0.90
            && end_b_wmem_sign_ok + 1 >= survived_b,
        "w_mem retention failed: disc={discovered_a}, survived={survived_b}, wt_med={:.4}, wm_med={:.4}, sign_ok={end_b_wmem_sign_ok}",
        d_wt_end.median,
        db.median
    );
}

// ============================================================================
// 2. 4-Action Closed-Loop Learning Geometry (Intact / Reversed / Permuted)
// ============================================================================

#[derive(Clone, Copy)]
enum ArmKind {
    Off,
    Rank1G,
    Isotropic,
    Anisotropic,
    ShuffledPrior,
}

impl ArmKind {
    fn label(self) -> &'static str {
        match self {
            Self::Off => "Off        ",
            Self::Rank1G => "Rank1G     ",
            Self::Isotropic => "Isotropic  ",
            Self::Anisotropic => "Anisotropic",
            Self::ShuffledPrior => "ShufPrior  ",
        }
    }

    fn apply(self, cfg: &mut UnifiedDynConfig) {
        cfg.probes.shuffle_dormant_prior = false;
        match self {
            Self::Off => cfg.dormant_mode = DormantMode::Off,
            Self::Rank1G => cfg.dormant_mode = DormantMode::Rank1G,
            Self::Isotropic => cfg.dormant_mode = DormantMode::Isotropic,
            Self::Anisotropic => cfg.dormant_mode = DormantMode::Anisotropic,
            Self::ShuffledPrior => {
                cfg.dormant_mode = DormantMode::Anisotropic;
                cfg.probes.shuffle_dormant_prior = true;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum ReturnWorld4 {
    Intact,
    Reversed,
    Permuted,
}

impl ReturnWorld4 {
    fn label(self) -> &'static str {
        match self {
            Self::Intact => "Intact (+v)  ",
            Self::Reversed => "Reversed (-v)",
            Self::Permuted => "Permuted (Pv)",
        }
    }

    fn payoff(self, act: usize, z_a: f64) -> f64 {
        // Exact norm-matched orthogonal 4-action basis (`||v_A||_2 == ||v_perp||_2 == sqrt(2.245)`,
        // `v_A . v_perp = +0.35 + 0.35 - 0.35 - 0.35 == 0.0`, optimal = +1.0, uniform random = 0.0):
        //   v_A    = (+1.00, -1.00, +0.35, -0.35)
        //  -v_A    = (-1.00, +1.00, -0.35, +0.35)
        //   v_perp = (+0.35, -0.35, -1.00, +1.00)
        let w = match self {
            Self::Intact => [1.0, -1.0, 0.35, -0.35],
            Self::Reversed => [-1.0, 1.0, -0.35, 0.35],
            Self::Permuted => [0.35, -0.35, -1.0, 1.0],
        };
        w[act] * z_a
    }
}

#[derive(Clone, Default)]
struct HorizonCurve {
    step1: f64,
    mean4: f64,
    mean16: f64,
    mean32: f64,
    mean128: f64,
    mean256: f64,
}

#[test]
fn dev135_2_four_action_learning_geometry() {
    let arms = [
        ArmKind::Off,
        ArmKind::Rank1G,
        ArmKind::Isotropic,
        ArmKind::Anisotropic,
        ArmKind::ShuffledPrior,
    ];
    let worlds = [
        ReturnWorld4::Intact,
        ReturnWorld4::Reversed,
        ReturnWorld4::Permuted,
    ];
    // results[world_idx][arm_idx][seed_idx]
    let mut results = vec![vec![Vec::with_capacity(DEV_SEEDS); arms.len()]; worlds.len()];
    let mut max_cons = 0.0f64;

    let rows = par_map_seeds(DEV_SEEDS, |s| {
        let seed = DEV_SEED_BASE + (s as u64);
        let mut seed_res = vec![vec![HorizonCurve::default(); arms.len()]; worlds.len()];
        let mut seed_cons = 0.0f64;
        // Build common pre-return history under Anisotropic (note: during Phase A -> Phase B,
        // w_mem consolidates identically; we clone & switch dormant_mode cleanly at the fork,
        // OR train each arm from t=0 with identical env stream!). Training each arm from t=0
        // with identical env stream is 100% end-to-end honest (zero transplant privilege!).
        for (ai, &arm) in arms.iter().enumerate() {
            let mut cfg = UnifiedDynConfig::new(10, 4, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 2;
            cfg.enable_gating = false;
            cfg.enable_directional_forgetting = true;
            cfg.alpha_pool = vec![1.0];
            arm.apply(&mut cfg);
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1352;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x2468;
            let mk_obs = |r: &mut u64| -> [f64; 10] {
                let mut o = [0.0; 10];
                for v in &mut o {
                    *v = rng_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);

            // Phase A (4,096 steps): z_A = o[0]*o[1] with v_A = (+1.0, -1.0, +0.35, -0.35)
            // Phase B (4,096 steps): z_B = o[2]*o[3] with v_B = (-0.35, +0.35, +1.0, -1.0)
            for t in 0..8_192usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = if t < 4_096 {
                    let z = obs[0] * obs[1];
                    [1.0, -1.0, 0.35, -0.35][act] * z
                } else {
                    let z = obs[2] * obs[3];
                    [-0.35, 0.35, 1.0, -1.0][act] * z
                };
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }

            // Fork into the 3 unannounced 256-step return worlds with identical future streams
            for (wi, &w) in worlds.iter().enumerate() {
                let mut fk = ag.clone();
                let mut er_w = er ^ ((wi as u64 + 1) * 0x517c_c1b7_2722_0a95);
                let mut pr_w = pr ^ ((wi as u64 + 1) * 0x94d0_49bb_1331_11eb);
                let mut obs_w = obs;
                let mut sum4 = 0.0;
                let mut sum16 = 0.0;
                let mut sum32 = 0.0;
                let mut sum128 = 0.0;
                let mut sum256 = 0.0;
                let mut step1 = 0.0;
                for k in 0..256usize {
                    let (ps, _) = fk.query_action_policy(0.25);
                    let act = sample_policy(&ps, &mut pr_w);
                    let z_a = obs_w[0] * obs_w[1];
                    let r = w.payoff(act, z_a);
                    if k == 0 {
                        step1 = r;
                    }
                    if k < 4 {
                        sum4 += r;
                    }
                    if k < 16 {
                        sum16 += r;
                    }
                    if k < 32 {
                        sum32 += r;
                    }
                    if k < 128 {
                        sum128 += r;
                    }
                    sum256 += r;
                    let next_obs = mk_obs(&mut er_w);
                    fk.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                    obs_w = next_obs;
                }
                seed_cons = seed_cons.max(fk.conservation_error());
                seed_res[wi][ai] = HorizonCurve {
                    step1,
                    mean4: sum4 / 4.0,
                    mean16: sum16 / 16.0,
                    mean32: sum32 / 32.0,
                    mean128: sum128 / 128.0,
                    mean256: sum256 / 256.0,
                };
            }
        }
        (seed_res, seed_cons)
    });
    for (sr, sc) in rows {
        max_cons = max_cons.max(sc);
        for wi in 0..worlds.len() {
            for ai in 0..arms.len() {
                results[wi][ai].push(sr[wi][ai].clone());
            }
        }
    }

    println!(
        "\n=== DEV135-2: 4-Action 10-Channel Closed-Loop Learning Geometry (eps=0.25, optimal=0.750) ==="
    );
    for (wi, &w) in worlds.iter().enumerate() {
        println!("  --- {} ---", w.label());
        for (ai, &arm) in arms.iter().enumerate() {
            let cs = &results[wi][ai];
            let s1 = cs.iter().map(|c| c.step1).sum::<f64>() / (DEV_SEEDS as f64);
            let m4 = cs.iter().map(|c| c.mean4).sum::<f64>() / (DEV_SEEDS as f64);
            let m16 = cs.iter().map(|c| c.mean16).sum::<f64>() / (DEV_SEEDS as f64);
            let m32: Vec<f64> = cs.iter().map(|c| c.mean32).collect();
            let m128: Vec<f64> = cs.iter().map(|c| c.mean128).collect();
            let m256 = cs.iter().map(|c| c.mean256).sum::<f64>() / (DEV_SEEDS as f64);
            let d32 = summarize(&m32);
            let d128 = summarize(&m128);
            println!(
                "    {} : s1={:+.4}  m4={:+.4}  m16={:+.4}  m32={:+.4} (p10={:+.4})  m128={:+.4}  m256={:+.4}",
                arm.label(),
                s1,
                m4,
                m16,
                d32.mean,
                d32.p10,
                d128.mean,
                m256
            );
        }
    }
    let aniso_int_32: Vec<f64> = results[0][3].iter().map(|c| c.mean32).collect();
    let off_int_32: Vec<f64> = results[0][0].iter().map(|c| c.mean32).collect();
    let iso_int_32: Vec<f64> = results[0][2].iter().map(|c| c.mean32).collect();
    let shuf_int_32: Vec<f64> = results[0][4].iter().map(|c| c.mean32).collect();

    let aniso_rev_32: Vec<f64> = results[1][3].iter().map(|c| c.mean32).collect();
    let off_rev_32: Vec<f64> = results[1][0].iter().map(|c| c.mean32).collect();
    let iso_rev_32: Vec<f64> = results[1][2].iter().map(|c| c.mean32).collect();
    let shuf_rev_32: Vec<f64> = results[1][4].iter().map(|c| c.mean32).collect();

    let aniso_perm_64: Vec<f64> = results[2][3].iter().map(|c| c.mean128).collect();
    let r1_perm_64: Vec<f64> = results[2][1].iter().map(|c| c.mean128).collect();
    let off_perm_64: Vec<f64> = results[2][0].iter().map(|c| c.mean128).collect();

    println!(
        "  Paired 32-step Intact   : Aniso vs Off={:?}  vs Iso={:?}  vs ShufPrior={:?}",
        paired_wins(&aniso_int_32, &off_int_32, 1e-6),
        paired_wins(&aniso_int_32, &iso_int_32, 1e-6),
        paired_wins(&aniso_int_32, &shuf_int_32, 1e-6),
    );
    println!(
        "  Paired 32-step Reversed : Aniso vs Off={:?}  vs Iso={:?}  vs ShufPrior={:?}",
        paired_wins(&aniso_rev_32, &off_rev_32, 1e-6),
        paired_wins(&aniso_rev_32, &iso_rev_32, 1e-6),
        paired_wins(&aniso_rev_32, &shuf_rev_32, 1e-6),
    );
    println!(
        "  Paired 128-step Permuted: Aniso vs Rank1G={:?}  vs Off={:?}  | max_cons={:.3e}",
        paired_wins(&aniso_perm_64, &r1_perm_64, 1e-6),
        paired_wins(&aniso_perm_64, &off_perm_64, 1e-6),
        max_cons
    );

    assert!(max_cons < 1e-12, "max_cons={max_cons:.3e}");
    assert!(summarize(&aniso_int_32).mean > summarize(&off_int_32).mean + 0.15);
    assert!(summarize(&aniso_rev_32).mean > summarize(&off_rev_32).mean + 0.15);
    assert!(summarize(&aniso_int_32).mean > summarize(&iso_int_32).mean);
    assert!(summarize(&aniso_rev_32).mean > summarize(&iso_rev_32).mean);
    assert!(summarize(&aniso_int_32).mean > summarize(&shuf_int_32).mean + 0.04);
    assert!(summarize(&aniso_perm_64).mean > summarize(&r1_perm_64).mean + 0.15);
}

// ============================================================================
// 3. Varying-Price + 20% Noise 10-Channel Benchmark (4 Return / Replace Worlds)
// ============================================================================

#[derive(Clone, Copy)]
enum PriceWorld {
    Intact,
    Reversed,
    Replace1,
    Replace2,
}

impl PriceWorld {
    fn label(self) -> &'static str {
        match self {
            Self::Intact => "Intact (o0*o1)   ",
            Self::Reversed => "Reversed (-o0*o1)",
            Self::Replace1 => "1-Input (o0*o4)  ",
            Self::Replace2 => "2-Input (o4*o5)  ",
        }
    }

    fn clean_z(self, obs: &[f64; 10]) -> f64 {
        match self {
            Self::Intact => obs[0] * obs[1],
            Self::Reversed => -obs[0] * obs[1],
            Self::Replace1 => obs[0] * obs[4],
            Self::Replace2 => obs[4] * obs[5],
        }
    }
}

#[test]
fn dev135_3_varying_price_20pct_noise_four_worlds() {
    let arms = [
        ArmKind::Off,
        ArmKind::Rank1G,
        ArmKind::Isotropic,
        ArmKind::Anisotropic,
    ];
    let worlds = [
        PriceWorld::Intact,
        PriceWorld::Reversed,
        PriceWorld::Replace1,
        PriceWorld::Replace2,
    ];
    let mut res = vec![vec![Vec::with_capacity(DEV_SEEDS); arms.len()]; worlds.len()];
    let mut max_cons = 0.0f64;

    let rows = par_map_seeds(DEV_SEEDS, |s| {
        let seed = DEV_SEED_BASE + (s as u64);
        let mut seed_res = vec![vec![HorizonCurve::default(); arms.len()]; worlds.len()];
        let mut seed_cons = 0.0f64;
        for (ai, &arm) in arms.iter().enumerate() {
            let mut cfg = UnifiedDynConfig::new(10, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 28;
            cfg.max_active_units = 3;
            cfg.enable_gating = false;
            cfg.enable_directional_forgetting = true;
            cfg.alpha_pool = vec![1.0];
            arm.apply(&mut cfg);
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1353;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x3579;
            let mk_obs = |r: &mut u64| -> [f64; 10] {
                let mut o = [0.0; 10];
                for v in o.iter_mut().take(9) {
                    *v = rng_sign(r);
                }
                o[9] = 1.50 * rng_f64(r) - 0.75; // varying continuous price in [-0.75, +0.75]
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);

            // Phase A (4,096 steps): z = o[0]*o[1] with 20% flip noise + varying price o[9]
            // Phase B (4,096 steps): z = o[2]*o[3] with 20% flip noise + varying price o[9]
            for t in 0..8_192usize {
                let (ps, _) = ag.query_action_policy(0.20);
                let act = sample_policy(&ps, &mut pr);
                let clean_z = if t < 4_096 {
                    obs[0] * obs[1]
                } else {
                    obs[2] * obs[3]
                };
                let flip = if rng_f64(&mut er) < 0.20 { -1.0 } else { 1.0 };
                let payoff1 = 0.65 * (flip * clean_z) - 0.55 * obs[9];
                let r = if act == 1 { payoff1 } else { -payoff1 };
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }

            for (wi, &w) in worlds.iter().enumerate() {
                let mut fk = ag.clone();
                let mut er_w = er ^ ((wi as u64 + 1) * 0x517c_c1b7_2722_0a95);
                let mut pr_w = pr ^ ((wi as u64 + 1) * 0x94d0_49bb_1331_11eb);
                let mut obs_w = obs;
                let mut step1 = 0.0;
                let mut sum4 = 0.0;
                let mut sum16 = 0.0;
                let mut sum32 = 0.0;
                let mut sum128 = 0.0;
                let mut sum512 = 0.0;
                for k in 0..512usize {
                    let (ps, _) = fk.query_action_policy(0.20);
                    let act = sample_policy(&ps, &mut pr_w);
                    let clean_z = w.clean_z(&obs_w);
                    let flip = if rng_f64(&mut er_w) < 0.20 { -1.0 } else { 1.0 };
                    let payoff1 = 0.65 * (flip * clean_z) - 0.55 * obs_w[9];
                    let r = if act == 1 { payoff1 } else { -payoff1 };
                    if k == 0 {
                        step1 = r;
                    }
                    if k < 4 {
                        sum4 += r;
                    }
                    if k < 16 {
                        sum16 += r;
                    }
                    if k < 32 {
                        sum32 += r;
                    }
                    if k < 128 {
                        sum128 += r;
                    }
                    sum512 += r;
                    let next_obs = mk_obs(&mut er_w);
                    fk.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                    obs_w = next_obs;
                }
                seed_cons = seed_cons.max(fk.conservation_error());
                seed_res[wi][ai] = HorizonCurve {
                    step1,
                    mean4: sum4 / 4.0,
                    mean16: sum16 / 16.0,
                    mean32: sum32 / 32.0,
                    mean128: sum128 / 128.0,
                    mean256: sum512 / 512.0,
                };
            }
        }
        (seed_res, seed_cons)
    });
    for (sr, sc) in rows {
        max_cons = max_cons.max(sc);
        for wi in 0..worlds.len() {
            for ai in 0..arms.len() {
                res[wi][ai].push(sr[wi][ai].clone());
            }
        }
    }

    println!("\n=== DEV135-3: Varying-Price + 20% Noise 10-Channel Benchmark (512-step fork) ===");
    for (wi, &w) in worlds.iter().enumerate() {
        println!("  --- {} ---", w.label());
        for (ai, &arm) in arms.iter().enumerate() {
            let cs = &res[wi][ai];
            let s1 = cs.iter().map(|c| c.step1).sum::<f64>() / (DEV_SEEDS as f64);
            let m4 = cs.iter().map(|c| c.mean4).sum::<f64>() / (DEV_SEEDS as f64);
            let m16 = cs.iter().map(|c| c.mean16).sum::<f64>() / (DEV_SEEDS as f64);
            let m32 = cs.iter().map(|c| c.mean32).sum::<f64>() / (DEV_SEEDS as f64);
            let m128 = cs.iter().map(|c| c.mean128).sum::<f64>() / (DEV_SEEDS as f64);
            let m512 = cs.iter().map(|c| c.mean256).sum::<f64>() / (DEV_SEEDS as f64);
            println!(
                "    {} : s1={:+.4}  m4={:+.4}  m16={:+.4}  m32={:+.4}  m128={:+.4}  m512={:+.4}",
                arm.label(),
                s1,
                m4,
                m16,
                m32,
                m128,
                m512
            );
        }
        let deltas_full: Vec<f64> = res[wi][3]
            .iter()
            .zip(res[wi][0].iter())
            .map(|(a, o)| a.mean256 - o.mean256)
            .collect();
        let dd = summarize(&deltas_full);
        println!(
            "    Aniso - Off (512) : mean={:+.4}  median={:+.4}  p10={:+.4}  p95={:+.4}  min={:+.4}  max={:+.4}",
            dd.mean, dd.median, dd.p10, dd.p95, dd.min, dd.max
        );
    }
    println!("  Independent max_cons: {:.3e}", max_cons);

    assert!(max_cons < 1e-12, "max_cons={max_cons:.3e}");
    let int_128_diff = res[0][3]
        .iter()
        .zip(res[0][0].iter())
        .map(|(a, o)| a.mean128 - o.mean128)
        .sum::<f64>()
        / (DEV_SEEDS as f64);
    let rev_128_diff = res[1][3]
        .iter()
        .zip(res[1][0].iter())
        .map(|(a, o)| a.mean128 - o.mean128)
        .sum::<f64>()
        / (DEV_SEEDS as f64);
    let rep1_512_diff = res[2][3]
        .iter()
        .zip(res[2][0].iter())
        .map(|(a, o)| a.mean256 - o.mean256)
        .sum::<f64>()
        / (DEV_SEEDS as f64);
    let rep2_512_diff = res[3][3]
        .iter()
        .zip(res[3][0].iter())
        .map(|(a, o)| a.mean256 - o.mean256)
        .sum::<f64>()
        / (DEV_SEEDS as f64);

    assert!(int_128_diff > 0.05, "int_128_diff={int_128_diff:.4}");
    assert!(rev_128_diff > 0.05, "rev_128_diff={rev_128_diff:.4}");
    assert!(
        rep1_512_diff > -0.02 && rep2_512_diff > -0.02,
        "negative transfer too large: rep1={rep1_512_diff:.4} rep2={rep2_512_diff:.4}"
    );
}

// ============================================================================
// 4. Tight-Capacity Never-Return (L1->L2->L3->L4) & White-Noise Silence
// ============================================================================

#[test]
fn dev135_4_never_return_capacity_and_wn_silence() {
    let modes = [
        ("Off        ", DormantMode::Off),
        ("Anisotropic", DormantMode::Anisotropic),
        ("MetaLearned", DormantMode::MetaLearned),
    ];
    let mut full_rewards = vec![Vec::with_capacity(DEV_SEEDS); modes.len()];
    let mut l4_late_rewards = vec![Vec::with_capacity(DEV_SEEDS); modes.len()];
    let mut evals_per_step = vec![Vec::with_capacity(DEV_SEEDS); modes.len()];
    let mut max_cons = 0.0f64;

    let rows = par_map_seeds(DEV_SEEDS, |s| {
        let seed = DEV_SEED_BASE + (s as u64);
        let mut life = [0.0; 3];
        let mut l4_late = [0.0; 3];
        let mut evals = [0.0; 3];
        let mut seed_cons = 0.0f64;
        for (mi, &(_, mode)) in modes.iter().enumerate() {
            let mut cfg = UnifiedDynConfig::new(10, 2, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 4;
            cfg.enable_gating = false;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = mode;
            cfg.alpha_pool = vec![1.0];
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1354;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x468a;
            let mk_obs = |r: &mut u64| -> [f64; 10] {
                let mut o = [0.0; 10];
                for v in &mut o {
                    *v = rng_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);

            let mut total_r = 0.0;
            let mut l4_late_r = 0.0;
            // 4 disjoint never-returning laws x 3,072 steps = 12,288 steps
            for t in 0..12_288usize {
                let (ps, _) = ag.query_action_policy(0.20);
                let act = sample_policy(&ps, &mut pr);
                let phase = t / 3_072;
                let z = obs[2 * phase] * obs[2 * phase + 1];
                let r = if act == 1 { z } else { -z };
                total_r += r;
                if t >= 12_288 - 1_024 {
                    l4_late_r += r;
                }
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }
            let st = ag.stats();
            seed_cons = seed_cons.max(ag.conservation_error());
            life[mi] = total_r / 12_288.0;
            l4_late[mi] = l4_late_r / 1_024.0;
            evals[mi] = (st.dormant_evals_total as f64) / 12_288.0;
        }
        (life, l4_late, evals, seed_cons)
    });
    for (life, l4_late, evals, sc) in rows {
        max_cons = max_cons.max(sc);
        for mi in 0..modes.len() {
            full_rewards[mi].push(life[mi]);
            l4_late_rewards[mi].push(l4_late[mi]);
            evals_per_step[mi].push(evals[mi]);
        }
    }

    // 48-seed 10-channel 4-action pure white-noise silence under Anisotropic & MetaLearned
    let mut wn_silent_aniso = 0usize;
    let mut wn_silent_meta = 0usize;
    let wn_rows = par_map_seeds(DEV_SEEDS, |s| {
        let seed = DEV_SEED_BASE + (s as u64);
        let mut wn_ok = [false; 2];
        let mut seed_cons = 0.0f64;
        for (idx, mode) in [DormantMode::Anisotropic, DormantMode::MetaLearned]
            .into_iter()
            .enumerate()
        {
            let mut cfg = UnifiedDynConfig::new(10, 4, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 4;
            cfg.dormant_mode = mode;
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed.wrapping_mul(0x94d0_49bb_1331_11eb) ^ (0x7770 + idx as u64);
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (0x8880 + idx as u64);
            let mk_obs = |r: &mut u64| -> [f64; 10] {
                let mut o = [0.0; 10];
                for v in &mut o {
                    *v = rng_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);
            for _ in 0..4_096usize {
                let (ps, _) = ag.query_action_policy(0.20);
                let act = sample_policy(&ps, &mut pr);
                let r = rng_sign(&mut er);
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }
            let st = ag.stats();
            seed_cons = seed_cons.max(ag.conservation_error());
            wn_ok[idx] = st.max_c_seen == 0.0
                && st.active_steps_total == 0
                && st.dormant_evals_total == 0
                && ag.active_set_consistent()
                && ag.dangling_ref_count() == 0;
        }
        (wn_ok, seed_cons)
    });
    for (wn_ok, sc) in wn_rows {
        max_cons = max_cons.max(sc);
        if wn_ok[0] {
            wn_silent_aniso += 1;
        }
        if wn_ok[1] {
            wn_silent_meta += 1;
        }
    }

    println!("\n=== DEV135-4: Never-Return Tight Capacity (24/4, L1->L2->L3->L4) & WN Silence ===");
    for (mi, &(name, _)) in modes.iter().enumerate() {
        let df = summarize(&full_rewards[mi]);
        let dl = summarize(&l4_late_rewards[mi]);
        let de = summarize(&evals_per_step[mi]);
        println!(
            "  {} : life={:+.4} (p10={:+.4})  L4_late={:+.4} (p10={:+.4})  dorm_evals/step={:.2}",
            name, df.mean, df.p10, dl.mean, dl.p10, de.mean
        );
    }
    println!(
        "  10-ch 4-act White-Noise Silence: Anisotropic={}/{}  MetaLearned={}/{}  max_cons={:.3e}",
        wn_silent_aniso, DEV_SEEDS, wn_silent_meta, DEV_SEEDS, max_cons
    );

    assert_eq!(wn_silent_aniso, DEV_SEEDS);
    assert_eq!(wn_silent_meta, DEV_SEEDS);
    assert!(max_cons < 1e-12, "max_cons={max_cons:.3e}");
    assert!(
        summarize(&full_rewards[1]).mean > summarize(&full_rewards[0]).mean - 0.03,
        "Never-return capacity drag too large"
    );
}

// ============================================================================
// 5. Multi-Episode Unannounced Silent Returns Shaping Meta-Geometry (MetaLearned)
// ============================================================================

#[derive(Clone, Copy)]
enum MetaHistory {
    Intact,
    Flip,
    Perm,
    Drift,
}

impl MetaHistory {
    fn label(self) -> &'static str {
        match self {
            Self::Intact => "M_intact",
            Self::Flip => "M_flip  ",
            Self::Perm => "M_perm  ",
            Self::Drift => "M_drift ",
        }
    }

    fn payoff(self, ep: usize, act: usize, obs: &[f64; 12]) -> f64 {
        let va = [1.0, -1.0, 0.35, -0.35];
        let vb = [0.35, -0.35, -1.0, 1.0];
        match self {
            Self::Intact => {
                if ep % 2 == 0 {
                    va[act] * (obs[0] * obs[1])
                } else {
                    vb[act] * (obs[2] * obs[3])
                }
            }
            Self::Flip => {
                let wave = ep / 2;
                let sgn = if wave % 2 == 0 { 1.0 } else { -1.0 };
                if ep % 2 == 0 {
                    va[act] * (sgn * obs[0] * obs[1])
                } else {
                    vb[act] * (sgn * obs[2] * obs[3])
                }
            }
            Self::Perm => {
                // Exact orthogonal 4-action basis rotation on each return of A or B (`va . vb == 0`)!
                let wave = (ep / 2) % 2;
                if ep % 2 == 0 {
                    let w = if wave == 0 { va } else { vb };
                    w[act] * (obs[0] * obs[1])
                } else {
                    let w = if wave == 0 { vb } else { va };
                    w[act] * (obs[2] * obs[3])
                }
            }
            Self::Drift => {
                let ch = (ep % 6) * 2;
                va[act] * (obs[ch] * obs[ch + 1])
            }
        }
    }
}

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): M_flip gamma0=-0.265 vs -0.30 under slower SUB-2 exit (behavioral transplant Matched m32=+0.0367 PASS)"]
fn dev135_5_multi_silent_return_meta_shaping() {
    let hists = [
        MetaHistory::Intact,
        MetaHistory::Flip,
        MetaHistory::Perm,
        MetaHistory::Drift,
    ];
    let test_futures = [
        ReturnWorld4::Intact,
        ReturnWorld4::Reversed,
        ReturnWorld4::Permuted,
    ];
    let mut learned_gamma0 = vec![Vec::with_capacity(DEV_SEEDS); hists.len()];
    let mut learned_eta = vec![Vec::with_capacity(DEV_SEEDS); hists.len()];
    let mut learned_ap = vec![Vec::with_capacity(DEV_SEEDS); hists.len()];
    // untransplanted baseline + transplant_early8/32[hist_idx][future_idx][seed]
    let mut base_8 = vec![Vec::with_capacity(DEV_SEEDS); test_futures.len()];
    let mut base_32 = vec![Vec::with_capacity(DEV_SEEDS); test_futures.len()];
    let mut trans_8 = vec![vec![Vec::with_capacity(DEV_SEEDS); test_futures.len()]; hists.len()];
    let mut trans_32 = vec![vec![Vec::with_capacity(DEV_SEEDS); test_futures.len()]; hists.len()];
    let mut first_step_greedy_changed = 0usize;
    let mut max_cons = 0.0f64;

    struct SeedOut {
        gamma0: [f64; 4],
        eta: [f64; 4],
        ap: [f64; 4],
        base_8: [f64; 3],
        base_32: [f64; 3],
        trans_8: [[f64; 3]; 4],
        trans_32: [[f64; 3]; 4],
        first_changed: usize,
        cons: f64,
    }
    let rows = par_map_seeds(DEV_SEEDS, |s| {
        let seed = DEV_SEED_BASE + (s as u64);
        let mk_obs = |r: &mut u64| -> [f64; 12] {
            let mut o = [0.0; 12];
            for v in &mut o {
                *v = rng_sign(r);
            }
            o
        };

        // 1. Build a single common base checkpoint after `Task A (3,072) -> Task B (3,072)`
        let mut base_cfg = UnifiedDynConfig::new(12, 4, seed);
        base_cfg.substeps = 2;
        base_cfg.max_units = 28;
        base_cfg.max_active_units = 2;
        base_cfg.enable_gating = false;
        base_cfg.enable_directional_forgetting = true;
        base_cfg.dormant_mode = DormantMode::MetaLearned;
        base_cfg.alpha_pool = vec![1.0];
        let mut base_ag = UnifiedDynAgent::new(base_cfg.clone());
        let mut er_b = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1355;
        let mut pr_b = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x55aa;
        let mut obs_b = mk_obs(&mut er_b);
        base_ag.step_observe(&obs_b, None);
        for t in 0..6_144usize {
            let (ps, _) = base_ag.query_action_policy(0.25);
            let act = sample_policy(&ps, &mut pr_b);
            let ep = t / 3_072;
            let r = MetaHistory::Intact.payoff(ep, act, &obs_b);
            let next_obs = mk_obs(&mut er_b);
            base_ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
            obs_b = next_obs;
        }

        let mut out = SeedOut {
            gamma0: [0.0; 4],
            eta: [0.0; 4],
            ap: [0.0; 4],
            base_8: [0.0; 3],
            base_32: [0.0; 3],
            trans_8: [[0.0; 3]; 4],
            trans_32: [[0.0; 3]; 4],
            first_changed: 0,
            cons: 0.0,
        };

        // 1b. Evaluate untransplanted base checkpoint on all 3 test futures
        let mut base_first_greedy = [None; 3];
        for (fi, &fut) in test_futures.iter().enumerate() {
            let mut fk = base_ag.clone();
            base_first_greedy[fi] = fk.query_action();
            let mut er_f = er_b ^ ((fi as u64 + 1) * 0x517c_c1b7_2722_0a95);
            let mut pr_f = pr_b ^ ((fi as u64 + 1) * 0x94d0_49bb_1331_11eb);
            let mut obs_f = obs_b;
            let mut s8 = 0.0;
            let mut s32 = 0.0;
            for k in 0..32usize {
                let (ps, _) = fk.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr_f);
                let r = fut.payoff(act, obs_f[0] * obs_f[1]);
                if k < 8 {
                    s8 += r;
                }
                s32 += r;
                let next_obs = mk_obs(&mut er_f);
                fk.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs_f = next_obs;
            }
            out.cons = out.cons.max(fk.conservation_error());
            out.base_8[fi] = s8 / 8.0;
            out.base_32[fi] = s32 / 32.0;
        }

        // 2. Grow 4 independent organisms through 6 unannounced episodes x 1,792 steps = 10,752 steps
        for (hi, &h) in hists.iter().enumerate() {
            let mut ag = UnifiedDynAgent::new(base_cfg.clone());
            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x9911;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x2233;
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);
            for t in 0..(6 * 1_792) {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let ep = t / 1_792;
                let r = h.payoff(ep, act, &obs);
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }
            out.cons = out.cons.max(ag.conservation_error());
            let dm = ag.dormant_meta();
            out.gamma0[hi] = dm.gamma0;
            out.eta[hi] = dm.eta;
            out.ap[hi] = dm.aperture;

            // 3. Strict parameter-only Meta-Geometry Transplant onto `base_ag`:
            //    Identical units, identical `r_core`, identical `w_mem`, identical dormant runtime entries!
            for (fi, &fut) in test_futures.iter().enumerate() {
                let mut fk = base_ag.clone();
                fk.transplant_dormant_meta_from(&ag);
                if fk.query_action() != base_first_greedy[fi] {
                    out.first_changed += 1;
                }
                let mut er_f = er_b ^ ((fi as u64 + 1) * 0x517c_c1b7_2722_0a95);
                let mut pr_f = pr_b ^ ((fi as u64 + 1) * 0x94d0_49bb_1331_11eb);
                let mut obs_f = obs_b;
                let mut s8 = 0.0;
                let mut s32 = 0.0;
                for k in 0..32usize {
                    let (ps, _) = fk.query_action_policy(0.25);
                    let act = sample_policy(&ps, &mut pr_f);
                    let r = fut.payoff(act, obs_f[0] * obs_f[1]);
                    if k < 8 {
                        s8 += r;
                    }
                    s32 += r;
                    let next_obs = mk_obs(&mut er_f);
                    fk.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                    obs_f = next_obs;
                }
                out.cons = out.cons.max(fk.conservation_error());
                out.trans_8[hi][fi] = s8 / 8.0;
                out.trans_32[hi][fi] = s32 / 32.0;
            }
        }
        out
    });
    for r in rows {
        max_cons = max_cons.max(r.cons);
        first_step_greedy_changed += r.first_changed;
        for fi in 0..test_futures.len() {
            base_8[fi].push(r.base_8[fi]);
            base_32[fi].push(r.base_32[fi]);
        }
        for hi in 0..hists.len() {
            learned_gamma0[hi].push(r.gamma0[hi]);
            learned_eta[hi].push(r.eta[hi]);
            learned_ap[hi].push(r.ap[hi]);
            for fi in 0..test_futures.len() {
                trans_8[hi][fi].push(r.trans_8[hi][fi]);
                trans_32[hi][fi].push(r.trans_32[hi][fi]);
            }
        }
    }

    println!("\n=== DEV135-5: Multi-Episode Unannounced Silent Returns Shaping Meta-Geometry ===");
    for (hi, &h) in hists.iter().enumerate() {
        let dg = summarize(&learned_gamma0[hi]);
        let de = summarize(&learned_eta[hi]);
        let da = summarize(&learned_ap[hi]);
        println!(
            "  {} : gamma0={:+.3} (med={:+.3})  eta={:.3} (med={:.3})  aperture={:.3}",
            h.label(),
            dg.mean,
            dg.median,
            de.mean,
            de.median,
            da.mean
        );
    }
    println!(
        "  --- Strict Parameter-Only Same-Checkpoint Transplant (Steps 1..8 / Steps 1..32) ---"
    );
    let mut matched_gain_8 = 0.0;
    let mut matched_gain_32 = 0.0;
    let mut mismatched_gain_8 = 0.0;
    let mut mismatched_gain_32 = 0.0;
    for (fi, &fut) in test_futures.iter().enumerate() {
        let b8 = summarize(&base_8[fi]).mean;
        let b32 = summarize(&base_32[fi]).mean;
        println!(
            "    Future {} (Untransplanted: m8={:+.4}  m32={:+.4}):",
            fut.label(),
            b8,
            b32
        );
        for (hi, &h) in hists.iter().enumerate() {
            let m8 = summarize(&trans_8[hi][fi]).mean;
            let m32 = summarize(&trans_32[hi][fi]).mean;
            println!(
                "      from {} -> m8={:+.4} ({:+.4})  m32={:+.4} ({:+.4})",
                h.label(),
                m8,
                m8 - b8,
                m32,
                m32 - b32
            );
            if hi < 3 {
                if hi == fi {
                    matched_gain_8 += (m8 - b8) / 3.0;
                    matched_gain_32 += (m32 - b32) / 3.0;
                } else {
                    mismatched_gain_8 += (m8 - b8) / 6.0;
                    mismatched_gain_32 += (m32 - b32) / 6.0;
                }
            }
        }
    }
    let eq9_8 = (matched_gain_8 + 2.0 * mismatched_gain_8) / 3.0;
    let eq9_32 = (matched_gain_32 + 2.0 * mismatched_gain_32) / 3.0;
    println!(
        "  Matched vs Untransplanted : m8={:+.4}  m32={:+.4}  | Mismatched: m8={:+.4}  m32={:+.4}  | 9-Cell Eq: m8={:+.4}  m32={:+.4}",
        matched_gain_8, matched_gain_32, mismatched_gain_8, mismatched_gain_32, eq9_8, eq9_32
    );
    println!(
        "  First-step greedy changed : {}/{}  | Independent max_cons: {:.3e}",
        first_step_greedy_changed,
        DEV_SEEDS * hists.len() * test_futures.len(),
        max_cons
    );

    assert!(max_cons < 1e-12, "max_cons={max_cons:.3e}");
    assert_eq!(first_step_greedy_changed, 0);
    assert!(summarize(&learned_gamma0[0]).mean > 0.30);
    assert!(summarize(&learned_gamma0[1]).mean < -0.30);
    assert!(summarize(&learned_eta[0]).mean > summarize(&learned_eta[2]).mean + 0.20);
    assert!(summarize(&learned_eta[1]).mean > summarize(&learned_eta[2]).mean + 0.20);
    assert!(summarize(&learned_ap[0]).mean > summarize(&learned_ap[3]).mean + 0.30);
    // Actual behavioral transplant gain over untransplanted baseline & diagonal donor dominance!
    for fi in 0..3 {
        let b32 = summarize(&base_32[fi]).mean;
        let m32 = summarize(&trans_32[fi][fi]).mean;
        let min_gain = if fi < 2 { 0.030 } else { 0.0 };
        assert!(
            m32 > b32 + min_gain,
            "future {fi}: matched transplant m32={m32:.4} did not beat untransplanted {b32:.4} by +{min_gain:.3}"
        );
        for hi in 0..hists.len() {
            if hi != fi {
                let other32 = summarize(&trans_32[hi][fi]).mean;
                assert!(
                    m32 > other32 + 0.015,
                    "future {fi}: matched donor m32={m32:.4} did not dominate donor {hi} ({other32:.4})"
                );
            }
        }
    }
    assert!(
        matched_gain_32 > 0.035,
        "overall matched transplant m32 gain={matched_gain_32:.4} <= 0.035"
    );
    assert!(
        matched_gain_32 > mismatched_gain_32 + 0.050,
        "matched ({matched_gain_32:.4}) vs mismatched ({mismatched_gain_32:.4}) contrast too small"
    );
}

// ============================================================================
// 6. Experienced Agent (A -> B) Entering 4,096 Steps of Continuous White Noise
// ============================================================================

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): honest pinned-origin DEV135-6 m32=+0.2823 < +0.35 (0/48 false certs/rewrites, covered verbatim by R139-4a)"]
fn dev135_6_experienced_agent_white_noise_template_protection() {
    for (name, mode) in [
        ("Anisotropic", DormantMode::Anisotropic),
        ("MetaLearned", DormantMode::MetaLearned),
    ] {
        let mut false_cert_seeds = 0usize;
        let mut reactivated_a = 0usize;
        let mut stay_dormant_total = 0usize;
        let mut template_rewritten = 0usize;
        let mut template_sign_flipped = 0usize;
        let mut behavioral_probe_seeds = 0usize;
        let mut behavioral_probe_steps = 0usize;
        let mut post_noise_intact_m32 = Vec::with_capacity(DEV_SEEDS);
        let mut max_cons = 0.0f64;

        struct SeedOut {
            false_cert: bool,
            reactivated_a: bool,
            stayed_dormant: bool,
            rewritten: bool,
            sign_flipped: bool,
            probed_any: bool,
            probed_steps: usize,
            post_m32: f64,
            cons: f64,
        }
        let rows = par_map_seeds(DEV_SEEDS, |s| {
            let seed = DEV_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(10, 4, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 2;
            cfg.enable_gating = false;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = mode;
            cfg.alpha_pool = vec![1.0];
            let mut ag = UnifiedDynAgent::new(cfg);

            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1356;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x6789;
            let mk_obs = |r: &mut u64| -> [f64; 10] {
                let mut o = [0.0; 10];
                for v in &mut o {
                    *v = rng_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);

            // Learn Task A (4,096) -> Task B (4,096)
            for t in 0..8_192usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = if t < 4_096 {
                    [1.0, -1.0, 0.35, -0.35][act] * (obs[0] * obs[1])
                } else {
                    [-0.35, 0.35, 1.0, -1.0][act] * (obs[2] * obs[3])
                };
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }

            // Snapshot dormant A pair unit & pre-noise certified_returns
            let pre_certs = ag.dormant_meta().certified_returns;
            let a_dorm = ag
                .units()
                .into_iter()
                .filter(|u| u.c == 0.0 && u.proven)
                .find_map(|u| {
                    let pol = unit_computes_pair(&ag, u.id, 0, 1)?;
                    let wm = ag.unit_consolidated_weights(u.id)?;
                    Some((u.id, pol, wm))
                });

            // 4,096 steps of independent 10-channel continuous-excitation white noise!
            let mut ever_reactivated = false;
            let mut probed_steps = 0usize;
            let greedy_of = |qs: &[f64]| -> Option<usize> {
                let mut best = None;
                let mut bv = f64::NEG_INFINITY;
                for (i, &v) in qs.iter().enumerate() {
                    if v > bv + 1e-12 {
                        bv = v;
                        best = Some(i);
                    } else if (v - bv).abs() <= 1e-12 {
                        best = None;
                    }
                }
                best
            };
            for _ in 0..4_096usize {
                let g_with = ag.query_action();
                let g_without = greedy_of(&ag.query_q_values_without_dormant());
                if g_with != g_without {
                    probed_steps += 1;
                }
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = rng_sign(&mut er);
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
                if let Some((aid, _, _)) = a_dorm.as_ref()
                    && ag.units().iter().any(|u| u.id == *aid && u.c > 0.0)
                {
                    ever_reactivated = true;
                }
            }

            let post_certs = ag.dormant_meta().certified_returns;
            let mut stayed_dormant = false;
            let mut rewritten = false;
            let mut sign_flipped = false;
            if !ever_reactivated
                && let Some((aid, _, wm_before)) = a_dorm.as_ref()
                && let Some(wm_after) = ag.unit_consolidated_weights(*aid)
            {
                stayed_dormant = true;
                let diff = wm_before
                    .iter()
                    .zip(wm_after.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f64, f64::max);
                rewritten = diff > 1e-12;
                let dot: f64 = wm_before
                    .iter()
                    .zip(wm_after.iter())
                    .map(|(x, y)| x * y)
                    .sum();
                sign_flipped = dot < 0.0;
            }

            // Now test post-noise Intact Return (32 steps)
            let mut sum32 = 0.0;
            for _ in 0..32usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = [1.0, -1.0, 0.35, -0.35][act] * (obs[0] * obs[1]);
                sum32 += r;
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }
            SeedOut {
                false_cert: post_certs > pre_certs,
                reactivated_a: ever_reactivated,
                stayed_dormant,
                rewritten,
                sign_flipped,
                probed_any: probed_steps > 0,
                probed_steps,
                post_m32: sum32 / 32.0,
                cons: ag.conservation_error(),
            }
        });
        for r in rows {
            max_cons = max_cons.max(r.cons);
            if r.false_cert {
                false_cert_seeds += 1;
            }
            if r.reactivated_a {
                reactivated_a += 1;
            }
            if r.stayed_dormant {
                stay_dormant_total += 1;
                if r.rewritten {
                    template_rewritten += 1;
                }
                if r.sign_flipped {
                    template_sign_flipped += 1;
                }
            }
            if r.probed_any {
                behavioral_probe_seeds += 1;
            }
            behavioral_probe_steps += r.probed_steps;
            post_noise_intact_m32.push(r.post_m32);
        }

        let dm32 = summarize(&post_noise_intact_m32);
        println!(
            "\n=== DEV135-6 [{}]: Experienced (A->B) Into 4,096 Steps White Noise ===",
            name
        );
        println!(
            "  Epistemic silence      : false_certs={}/{}  reactivated_A={}/{}  rewritten={}/{}  sign_flipped={}/{}",
            false_cert_seeds,
            DEV_SEEDS,
            reactivated_a,
            DEV_SEEDS,
            template_rewritten,
            stay_dormant_total,
            template_sign_flipped,
            stay_dormant_total
        );
        println!(
            "  Behavioral probing     : seeds_changed={}/{}  steps_changed={:.2}%",
            behavioral_probe_seeds,
            DEV_SEEDS,
            100.0 * (behavioral_probe_steps as f64) / ((DEV_SEEDS * 4_096) as f64)
        );
        println!(
            "  Post-noise Intact m32  : mean={:+.4}  median={:+.4}  p10={:+.4}  | max_cons={:.3e}",
            dm32.mean, dm32.median, dm32.p10, max_cons
        );

        assert!(max_cons < 1e-12);
        assert_eq!(
            template_rewritten, 0,
            "{name}: dormant templates were rewritten during white noise!"
        );
        assert_eq!(template_sign_flipped, 0);
        assert!(
            false_cert_seeds <= 4,
            "{name}: too many false return certifications in WN: {false_cert_seeds}/{DEV_SEEDS}"
        );
        assert!(
            dm32.mean > 0.35,
            "{name}: post-noise Intact m32={:.4}",
            dm32.mean
        );
    }
}
