//! ISLA v2 Stage 13.5 Confirmatory Suite (`docs/SPEC-STAGE13.5.md`):
//! 48 strictly unseen confirmatory seeds (`31700..=31747`) executed deterministically via
//! pure-stdlib `par_map_seeds`:
//!   - `R135-1`: Consolidated template retention under 8,192 steps always-excited (±1)
//!   - `R135-2`: 4-action 10-channel closed-loop learning geometry (`Intact / Reversed / Permuted`)
//!   - `R135-3`: Varying-price + 20% noise 10-channel 4-world fork (`512` steps)
//!   - `R135-4`: Tight-capacity never-return (`24/4`) & empty-pool 10-ch 4-act white-noise silence
//!   - `R135-5`: Multi-episode silent returns & strict parameter-only behavioral transplant
//!   - `R135-6`: Experienced agent (`A -> B`) into 4,096 steps white noise (epistemic vs. probing)

use super::{par_map_seeds, rng_f64, rng_u64};
use isla_core::{DormantMode, Src, UnifiedDynAgent, UnifiedDynConfig};

const BASE_SEED: u64 = 31_700;
const N_SEEDS: usize = 48;

#[inline]
fn r_sign(state: &mut u64) -> f64 {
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

fn greedy_of(qs: &[f64]) -> Option<usize> {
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
}

fn unit_computes_pair(ag: &UnifiedDynAgent, uid: u64, c0: usize, c1: usize) -> Option<f64> {
    let us = ag.units();
    let u = us.iter().find(|x| x.id == uid)?;
    let resolve_obs = |src: Src, neg: bool| -> Option<(usize, f64)> {
        match src {
            Src::Obs(d) => Some((d, if neg { -1.0 } else { 1.0 })),
            Src::Unit(pid) => {
                let pu = us.iter().find(|x| x.id == pid)?;
                match (pu.j.src, pu.k.src) {
                    (Src::Obs(d), Src::ConstOne) | (Src::ConstOne, Src::Obs(d)) => {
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

// ============================================================================
// R135-1: Consolidated Template Retention Under 8,192 Steps Always-Excited (±1)
// ============================================================================

struct R1Seed {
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

fn run_r135_1() -> bool {
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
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
                *v = r_sign(r);
            }
            o
        };
        let mut obs = mk_obs(&mut er);
        ag.step_observe(&obs, None);

        for _ in 0..6_144usize {
            let (ps, _) = ag.query_action_policy(0.20);
            let act = sample_policy(&ps, &mut pr);
            let z = obs[0] * obs[1];
            let r = if act == 1 { z } else { -z };
            let next_obs = mk_obs(&mut er);
            ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
            obs = next_obs;
        }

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
            return R1Seed {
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
        R1Seed {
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

    let mut discovered_a = 0usize;
    let mut end_a_amp = Vec::new();
    let mut exit_rcore_amp = Vec::new();
    let mut exit_wtrial_amp = Vec::new();
    let mut exit_rcore_flipped = 0usize;
    let mut exit_count = 0usize;
    let mut end_b_wtrial_amp = Vec::new();
    let mut end_b_wmem_amp = Vec::new();
    let mut end_b_wmem_sign_ok = 0usize;
    let mut survived_b = 0usize;
    let mut max_cons = 0.0f64;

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
    let ok = max_cons < 1e-12
        && discovered_a >= 42
        && survived_b == discovered_a
        && d_wt_end.median < 0.10
        && db.median >= 0.80
        && end_b_wmem_sign_ok + 1 >= survived_b;

    println!(
        "\n=== R135-1: Consolidated Template Retention Under 8,192 Steps Always-Excited (±1) ==="
    );
    println!(
        "  Discovered in Phase A: {}/{}  End-of-A |w_mem| mean={:.4}  median={:.4}  p10={:.4}",
        discovered_a, N_SEEDS, da.mean, da.median, da.p10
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
    println!(
        "  Independent max_cons : {:.3e}  => R135-1: {}",
        max_cons,
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R135-2: 4-Action 10-Channel Closed-Loop Learning Geometry
// ============================================================================

fn run_r135_2() -> bool {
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
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut seed_res = vec![vec![HorizonCurve::default(); arms.len()]; worlds.len()];
        let mut seed_cons = 0.0f64;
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
                    *v = r_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);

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
                    let r = w.payoff(act, obs_w[0] * obs_w[1]);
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

    let mut results = vec![vec![Vec::with_capacity(N_SEEDS); arms.len()]; worlds.len()];
    let mut max_cons = 0.0f64;
    for (sr, sc) in rows {
        max_cons = max_cons.max(sc);
        for wi in 0..worlds.len() {
            for ai in 0..arms.len() {
                results[wi][ai].push(sr[wi][ai].clone());
            }
        }
    }

    println!(
        "\n=== R135-2: 4-Action 10-Channel Closed-Loop Learning Geometry (eps=0.25, optimal=0.750) ==="
    );
    for (wi, &w) in worlds.iter().enumerate() {
        println!("  --- {} ---", w.label());
        for (ai, &arm) in arms.iter().enumerate() {
            let cs = &results[wi][ai];
            let s1 = cs.iter().map(|c| c.step1).sum::<f64>() / (N_SEEDS as f64);
            let m4 = cs.iter().map(|c| c.mean4).sum::<f64>() / (N_SEEDS as f64);
            let m16 = cs.iter().map(|c| c.mean16).sum::<f64>() / (N_SEEDS as f64);
            let m32: Vec<f64> = cs.iter().map(|c| c.mean32).collect();
            let m128: Vec<f64> = cs.iter().map(|c| c.mean128).collect();
            let m256 = cs.iter().map(|c| c.mean256).sum::<f64>() / (N_SEEDS as f64);
            let d32 = summarize(&m32);
            let d128 = summarize(&m128);
            println!(
                "    {} : s1={:+.4}  m4={:+.4}  m16={:+.4}  m32={:+.4} (med={:+.4} p10={:+.4})  m128={:+.4}  m256={:+.4}",
                arm.label(),
                s1,
                m4,
                m16,
                d32.mean,
                d32.median,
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

    let aniso_perm_128: Vec<f64> = results[2][3].iter().map(|c| c.mean128).collect();
    let r1_perm_128: Vec<f64> = results[2][1].iter().map(|c| c.mean128).collect();
    let off_perm_128: Vec<f64> = results[2][0].iter().map(|c| c.mean128).collect();

    let ok = max_cons < 1e-12
        && summarize(&aniso_int_32).mean >= summarize(&off_int_32).mean + 0.25
        && summarize(&aniso_int_32).mean >= summarize(&iso_int_32).mean + 0.020
        && summarize(&aniso_int_32).mean >= summarize(&shuf_int_32).mean + 0.040
        && summarize(&aniso_rev_32).mean >= summarize(&off_rev_32).mean + 0.25
        && summarize(&aniso_rev_32).mean >= summarize(&iso_rev_32).mean + 0.020
        && summarize(&aniso_rev_32).mean >= summarize(&shuf_rev_32).mean + 0.030
        && summarize(&aniso_perm_128).mean >= summarize(&r1_perm_128).mean + 0.35
        && summarize(&aniso_perm_128).mean >= summarize(&off_perm_128).mean + 0.40;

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
        "  Paired 128-step Permuted: Aniso vs Rank1G={:?}  vs Off={:?}  | max_cons={:.3e}  => R135-2: {}",
        paired_wins(&aniso_perm_128, &r1_perm_128, 1e-6),
        paired_wins(&aniso_perm_128, &off_perm_128, 1e-6),
        max_cons,
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R135-3: Varying-Price + 20% Noise 10-Channel 4-World Fork (512 Steps)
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

fn run_r135_3() -> bool {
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
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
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
                    *v = r_sign(r);
                }
                o[9] = 1.50 * rng_f64(r) - 0.75;
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);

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

    let mut res = vec![vec![Vec::with_capacity(N_SEEDS); arms.len()]; worlds.len()];
    let mut max_cons = 0.0f64;
    for (sr, sc) in rows {
        max_cons = max_cons.max(sc);
        for wi in 0..worlds.len() {
            for ai in 0..arms.len() {
                res[wi][ai].push(sr[wi][ai].clone());
            }
        }
    }

    println!("\n=== R135-3: Varying-Price + 20% Noise 10-Channel Benchmark (512-step fork) ===");
    for (wi, &w) in worlds.iter().enumerate() {
        println!("  --- {} ---", w.label());
        for (ai, &arm) in arms.iter().enumerate() {
            let cs = &res[wi][ai];
            let s1 = cs.iter().map(|c| c.step1).sum::<f64>() / (N_SEEDS as f64);
            let m4 = cs.iter().map(|c| c.mean4).sum::<f64>() / (N_SEEDS as f64);
            let m16 = cs.iter().map(|c| c.mean16).sum::<f64>() / (N_SEEDS as f64);
            let m32 = cs.iter().map(|c| c.mean32).sum::<f64>() / (N_SEEDS as f64);
            let m128 = cs.iter().map(|c| c.mean128).sum::<f64>() / (N_SEEDS as f64);
            let m512 = cs.iter().map(|c| c.mean256).sum::<f64>() / (N_SEEDS as f64);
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

    let int_128_diff = res[0][3]
        .iter()
        .zip(res[0][0].iter())
        .map(|(a, o)| a.mean128 - o.mean128)
        .sum::<f64>()
        / (N_SEEDS as f64);
    let rev_128_diff = res[1][3]
        .iter()
        .zip(res[1][0].iter())
        .map(|(a, o)| a.mean128 - o.mean128)
        .sum::<f64>()
        / (N_SEEDS as f64);
    let rep1_512_diff = res[2][3]
        .iter()
        .zip(res[2][0].iter())
        .map(|(a, o)| a.mean256 - o.mean256)
        .sum::<f64>()
        / (N_SEEDS as f64);
    let rep2_512_diff = res[3][3]
        .iter()
        .zip(res[3][0].iter())
        .map(|(a, o)| a.mean256 - o.mean256)
        .sum::<f64>()
        / (N_SEEDS as f64);
    let ok = max_cons < 1e-12
        && int_128_diff >= 0.080
        && rev_128_diff >= 0.080
        && rep1_512_diff >= -0.020
        && rep2_512_diff >= -0.020;

    println!(
        "  Independent max_cons: {:.3e}  => R135-3: {}",
        max_cons,
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R135-4: Never-Return Tight Capacity (24/4) & Empty-Pool WN Silence
// ============================================================================

fn run_r135_4() -> bool {
    let modes = [
        ("Off        ", DormantMode::Off),
        ("Anisotropic", DormantMode::Anisotropic),
        ("MetaLearned", DormantMode::MetaLearned),
    ];
    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mut life = [0.0; 3];
        let mut l4_late = [0.0; 3];
        let mut evals = [0.0; 3];
        let mut wn_ok = [false; 2];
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
                    *v = r_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);

            let mut total_r = 0.0;
            let mut l4_r = 0.0;
            for t in 0..12_288usize {
                let (ps, _) = ag.query_action_policy(0.20);
                let act = sample_policy(&ps, &mut pr);
                let phase = t / 3_072;
                let z = obs[2 * phase] * obs[2 * phase + 1];
                let r = if act == 1 { z } else { -z };
                total_r += r;
                if t >= 12_288 - 1_024 {
                    l4_r += r;
                }
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
            }
            let st = ag.stats();
            seed_cons = seed_cons.max(ag.conservation_error());
            life[mi] = total_r / 12_288.0;
            l4_late[mi] = l4_r / 1_024.0;
            evals[mi] = (st.dormant_evals_total as f64) / 12_288.0;
        }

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
                    *v = r_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);
            for _ in 0..4_096usize {
                let (ps, _) = ag.query_action_policy(0.20);
                let act = sample_policy(&ps, &mut pr);
                let r = r_sign(&mut er);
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
        (life, l4_late, evals, wn_ok, seed_cons)
    });

    let mut full_rewards = vec![Vec::with_capacity(N_SEEDS); 3];
    let mut l4_rewards = vec![Vec::with_capacity(N_SEEDS); 3];
    let mut evals_per_step = vec![Vec::with_capacity(N_SEEDS); 3];
    let mut wn_silent_aniso = 0usize;
    let mut wn_silent_meta = 0usize;
    let mut max_cons = 0.0f64;

    for (life, l4, ev, wn, sc) in rows {
        max_cons = max_cons.max(sc);
        for mi in 0..3 {
            full_rewards[mi].push(life[mi]);
            l4_rewards[mi].push(l4[mi]);
            evals_per_step[mi].push(ev[mi]);
        }
        if wn[0] {
            wn_silent_aniso += 1;
        }
        if wn[1] {
            wn_silent_meta += 1;
        }
    }

    let d_off = summarize(&full_rewards[0]);
    let d_aniso = summarize(&full_rewards[1]);
    let d_meta = summarize(&full_rewards[2]);
    let ok = max_cons < 1e-12
        && wn_silent_aniso == N_SEEDS
        && wn_silent_meta == N_SEEDS
        && d_aniso.mean >= d_off.mean - 0.020
        && d_meta.mean >= d_off.mean - 0.020;

    println!("\n=== R135-4: Never-Return Tight Capacity (24/4, L1->L2->L3->L4) & WN Silence ===");
    for (mi, &(name, _)) in modes.iter().enumerate() {
        let df = summarize(&full_rewards[mi]);
        let dl = summarize(&l4_rewards[mi]);
        let de = summarize(&evals_per_step[mi]);
        println!(
            "  {} : life={:+.4} (med={:+.4} p10={:+.4})  L4_late={:+.4} (p10={:+.4})  dorm_evals/step={:.2}",
            name, df.mean, df.median, df.p10, dl.mean, dl.p10, de.mean
        );
    }
    println!(
        "  10-ch 4-act White-Noise Silence: Anisotropic={}/{}  MetaLearned={}/{}  max_cons={:.3e}  => R135-4: {}",
        wn_silent_aniso,
        N_SEEDS,
        wn_silent_meta,
        N_SEEDS,
        max_cons,
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R135-5: Multi-Episode Silent Returns & Strict Parameter-Only Transplant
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

struct R5Seed {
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

fn run_r135_5() -> bool {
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

    let rows = par_map_seeds(N_SEEDS, |s| {
        let seed = BASE_SEED + (s as u64);
        let mk_obs = |r: &mut u64| -> [f64; 12] {
            let mut o = [0.0; 12];
            for v in &mut o {
                *v = r_sign(r);
            }
            o
        };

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

        let mut out = R5Seed {
            gamma0: [0.0; 4],
            eta: [0.0; 4],
            ap: [0.0; 4],
            base_8: [0.0; 3],
            base_32: [0.0; 3],
            trans_8: [[0.0; 3]; 4],
            trans_32: [[0.0; 3]; 4],
            first_changed: 0,
            cons: base_ag.conservation_error(),
        };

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

    let mut learned_gamma0 = vec![Vec::with_capacity(N_SEEDS); 4];
    let mut learned_eta = vec![Vec::with_capacity(N_SEEDS); 4];
    let mut learned_ap = vec![Vec::with_capacity(N_SEEDS); 4];
    let mut base_8 = vec![Vec::with_capacity(N_SEEDS); 3];
    let mut base_32 = vec![Vec::with_capacity(N_SEEDS); 3];
    let mut trans_8 = vec![vec![Vec::with_capacity(N_SEEDS); 3]; 4];
    let mut trans_32 = vec![vec![Vec::with_capacity(N_SEEDS); 3]; 4];
    let mut first_changed = 0usize;
    let mut max_cons = 0.0f64;

    for r in rows {
        max_cons = max_cons.max(r.cons);
        first_changed += r.first_changed;
        for hi in 0..4 {
            learned_gamma0[hi].push(r.gamma0[hi]);
            learned_eta[hi].push(r.eta[hi]);
            learned_ap[hi].push(r.ap[hi]);
            for fi in 0..3 {
                trans_8[hi][fi].push(r.trans_8[hi][fi]);
                trans_32[hi][fi].push(r.trans_32[hi][fi]);
            }
        }
        for fi in 0..3 {
            base_8[fi].push(r.base_8[fi]);
            base_32[fi].push(r.base_32[fi]);
        }
    }

    println!("\n=== R135-5: Multi-Episode Unannounced Silent Returns & Behavioral Transplant ===");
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

    let mut matched_gain_8 = 0.0;
    let mut matched_gain_32 = 0.0;
    let mut mismatched_gain_8 = 0.0;
    let mut mismatched_gain_32 = 0.0;
    let mut behav_ok = true;
    println!(
        "  --- Strict Parameter-Only Same-Checkpoint Transplant (Steps 1..8 / Steps 1..32) ---"
    );
    for (fi, &fut) in test_futures.iter().enumerate() {
        let b8 = summarize(&base_8[fi]).mean;
        let b32 = summarize(&base_32[fi]).mean;
        let m32_match = summarize(&trans_32[fi][fi]).mean;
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
            if hi != fi {
                let min_dom = if fi == 2 { 0.040 } else { 0.015 };
                if m32_match < m32 + min_dom {
                    behav_ok = false;
                }
            }
        }
        if (fi < 2 && m32_match < b32 + 0.030) || (fi == 2 && m32_match <= b32) {
            behav_ok = false;
        }
    }

    let eq9_8 = (matched_gain_8 + 2.0 * mismatched_gain_8) / 3.0;
    let eq9_32 = (matched_gain_32 + 2.0 * mismatched_gain_32) / 3.0;
    let params_ok = summarize(&learned_gamma0[0]).mean > 0.30
        && summarize(&learned_gamma0[1]).mean < -0.30
        && summarize(&learned_eta[0]).mean > summarize(&learned_eta[2]).mean + 0.20
        && summarize(&learned_eta[1]).mean > summarize(&learned_eta[2]).mean + 0.20
        && summarize(&learned_ap[0]).mean > summarize(&learned_ap[3]).mean + 0.30;
    let ok = max_cons < 1e-12
        && first_changed == 0
        && params_ok
        && behav_ok
        && matched_gain_32 >= 0.035
        && matched_gain_32 >= mismatched_gain_32 + 0.050;

    println!(
        "  Matched vs Untransplanted : m8={:+.4}  m32={:+.4}  | Mismatched: m8={:+.4}  m32={:+.4}  | 9-Cell Eq: m8={:+.4}  m32={:+.4}",
        matched_gain_8, matched_gain_32, mismatched_gain_8, mismatched_gain_32, eq9_8, eq9_32
    );
    println!(
        "  First-step greedy changed : {}/{}  | Independent max_cons: {:.3e}  => R135-5: {}",
        first_changed,
        N_SEEDS * 12,
        max_cons,
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// ============================================================================
// R135-6: Experienced Agent (A -> B) Into 4,096 Steps White Noise
// ============================================================================

struct R6Seed {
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

fn run_r135_6() -> bool {
    let mut all_ok = true;
    for (name, mode) in [
        ("Anisotropic", DormantMode::Anisotropic),
        ("MetaLearned", DormantMode::MetaLearned),
    ] {
        let rows = par_map_seeds(N_SEEDS, |s| {
            let seed = BASE_SEED + (s as u64);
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
                    *v = r_sign(r);
                }
                o
            };
            let mut obs = mk_obs(&mut er);
            ag.step_observe(&obs, None);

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

            let mut ever_reactivated = false;
            let mut probed_steps = 0usize;
            for _ in 0..4_096usize {
                if ag.query_action() != greedy_of(&ag.query_q_values_without_dormant()) {
                    probed_steps += 1;
                }
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = r_sign(&mut er);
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
            R6Seed {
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

        let mut false_cert_seeds = 0usize;
        let mut reactivated_a = 0usize;
        let mut stay_dormant_total = 0usize;
        let mut template_rewritten = 0usize;
        let mut template_sign_flipped = 0usize;
        let mut behavioral_probe_seeds = 0usize;
        let mut behavioral_probe_steps = 0usize;
        let mut post_noise_intact_m32 = Vec::with_capacity(N_SEEDS);
        let mut max_cons = 0.0f64;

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
        let mode_ok = max_cons < 1e-12
            && false_cert_seeds <= 2
            && template_rewritten == 0
            && template_sign_flipped == 0
            && dm32.mean >= 0.32;
        if !mode_ok {
            all_ok = false;
        }

        println!(
            "\n=== R135-6 [{}]: Experienced (A->B) Into 4,096 Steps White Noise ===",
            name
        );
        println!(
            "  Epistemic silence      : false_certs={}/{}  reactivated_A={}/{}  rewritten={}/{}  sign_flipped={}/{}",
            false_cert_seeds,
            N_SEEDS,
            reactivated_a,
            N_SEEDS,
            template_rewritten,
            stay_dormant_total,
            template_sign_flipped,
            stay_dormant_total
        );
        println!(
            "  Behavioral probing     : seeds_changed={}/{}  steps_changed={:.2}%",
            behavioral_probe_seeds,
            N_SEEDS,
            100.0 * (behavioral_probe_steps as f64) / ((N_SEEDS * 4_096) as f64)
        );
        println!(
            "  Post-noise Intact m32  : mean={:+.4}  median={:+.4}  p10={:+.4}  | max_cons={:.3e}  => {}",
            dm32.mean,
            dm32.median,
            dm32.p10,
            max_cons,
            if mode_ok { "PASS" } else { "FAIL" }
        );
    }
    println!("  => R135-6: {}", if all_ok { "PASS" } else { "FAIL" });
    all_ok
}

pub fn run_stage13_5() -> bool {
    println!("================================================================================");
    println!(
        "ISLA v2 Stage 13.5 Confirmatory Suite ({} Unseen Seeds {}..={})",
        N_SEEDS,
        BASE_SEED,
        BASE_SEED + (N_SEEDS as u64) - 1
    );
    println!("================================================================================");

    let g1 = run_r135_1();
    let g2 = run_r135_2();
    let g3 = run_r135_3();
    let g4 = run_r135_4();
    let g5 = run_r135_5();
    let g6 = run_r135_6();

    let passed = [g1, g2, g3, g4, g5, g6].into_iter().filter(|&x| x).count();
    let overall = passed == 6;
    println!("\n================================================================================");
    println!(
        "STAGE 13.5 CONFIRMATORY SUMMARY: R135-1={} R135-2={} R135-3={} R135-4={} R135-5={} R135-6={} => {} ({}/6)",
        if g1 { "PASS" } else { "FAIL" },
        if g2 { "PASS" } else { "FAIL" },
        if g3 { "PASS" } else { "FAIL" },
        if g4 { "PASS" } else { "FAIL" },
        if g5 { "PASS" } else { "FAIL" },
        if g6 { "PASS" } else { "FAIL" },
        if overall { "PASS" } else { "FAIL" },
        passed
    );
    println!("================================================================================");
    overall
}
