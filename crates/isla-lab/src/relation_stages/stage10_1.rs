//! Stage 10.1 confirmatory suite on 24 strictly unseen seeds (`29900..=29923`).
//!
//! Evaluates `docs/SPEC-STAGE10.1.md` verbatim against frozen core commit `d8fed5f`:
//! - `S101-1`: Paid self-probing on a completely decoupled stream (`S101-1a`), Codex Experiment A
//!   "Same Future World, Different Past" (`0 <-> 4` channel swap) on direct tasks (`S101-1b`) and
//!   zero-shot constructive zero-marginal `P3c` (`y = c_{N-2}[ch]`, `S101-1c`), plus unsolvable
//!   white-noise `Unknown` control (`S101-1d`);
//! - `S101-2`: Coupled unreset continual co-evolution from complete blank birth (`active = 0,
//!   dormant = 0`) across 720 continual tasks against continual `Always-ReuseFirst`, continual
//!   `Always-ExploreFirst`, continual `Probe-then-Always-Explore`, and `Reset-to-Blank`, with
//!   dormant referential-integrity audit (`0` `PrevState` zombies across 24/24 seeds);
//! - `S101-3`: Honest non-gating side-by-side comparison of `MetaRegulator` vs `ForgettingRidge2`
//!   across `S101-1a` cold start, non-linear interior (`DiagBall`) meta-laws, and sparse noise.

use isla_core::expr::next_u32;
use isla_core::{MetaRegulator, RelationAgent, RelationConfig, StateInput, ThinkPolicy};

const N_SEEDS: usize = 24;
const SEED_BASE: u64 = 29_900;
const PROBE_EPS: usize = 26;
const REM_EPS: usize = 56;
const TOTAL_EPS: usize = PROBE_EPS + REM_EPS;
const BUDGET: usize = 36;

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

/// Build a `cont_dim = 5, disc_dim = 2` base with `dormant = 12` pure `Assign(Raw)` nodes
/// covering `dorm_chs` on triggers `d1=0, d0=0, d0=1` and `active = 4` on `d1=1`, leaving the
/// remaining 5th channel completely novel.
fn build_base_with_channels(seed: u64, dorm_chs: [usize; 4], rng: &mut u64) -> RelationAgent {
    let mut ag = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_prev_state: false,
        enable_compound_think: false,
        state_eval_budget: 24,
        ..RelationConfig::continuous(5, 2, 0, 1, seed)
    });
    let train_quad = |a: &mut RelationAgent, trig: [u8; 2], idle: [u8; 2], r: &mut u64| {
        for k in 1..=4usize {
            for _ in 0..320 {
                a.reset_episode();
                let mut last = [0.0; 5];
                for _ in 0..5 {
                    let c: Vec<f64> = (0..5).map(|_| unif_f64(r, -2.0, 2.0)).collect();
                    last.copy_from_slice(&c);
                    let _ = a.observe(&c, &trig, None, None, None, true);
                    let n1: Vec<f64> = (0..5).map(|_| unif_f64(r, -2.0, 2.0)).collect();
                    let _ = a.observe(&n1, &idle, None, None, None, true);
                }
                let qx: Vec<f64> = (0..5).map(|_| unif_f64(r, -2.0, 2.0)).collect();
                let y: f64 = 0.5 * dorm_chs[..k].iter().map(|&ch| last[ch]).sum::<f64>();
                let _ = a.observe(&qx, &idle, None, None, Some(&[y]), true);
            }
        }
    };
    train_quad(&mut ag, [0, 0], [0, 1], rng);
    train_quad(&mut ag, [0, 1], [1, 1], rng);
    train_quad(&mut ag, [1, 0], [0, 0], rng);
    train_quad(&mut ag, [0, 1], [0, 0], rng);
    ag.set_state_features(true, true, true);
    ag
}

#[allow(clippy::too_many_arguments)]
fn run_episodes(
    ag: &mut RelationAgent,
    cont_dim: usize,
    trig: [u8; 2],
    idle: [u8; 2],
    ch: usize,
    lo: f64,
    hi: f64,
    episodes: usize,
    lag_one: bool,
    white_noise: bool,
    rng: &mut u64,
) -> u64 {
    let ev0 = ag.telemetry().shadow_evals_latch;
    for _ in 0..episodes {
        ag.reset_episode();
        let (mut prev_v, mut last_v) = (0.0, 0.0);
        for _ in 0..7 {
            let c: Vec<f64> = (0..cont_dim).map(|_| unif_f64(rng, lo, hi)).collect();
            prev_v = last_v;
            last_v = c[ch];
            let _ = ag.observe(&c, &trig, None, None, None, true);
            let n: Vec<f64> = (0..cont_dim).map(|_| unif_f64(rng, lo, hi)).collect();
            let _ = ag.observe(&n, &idle, None, None, None, true);
        }
        let qx: Vec<f64> = (0..cont_dim).map(|_| unif_f64(rng, lo, hi)).collect();
        let y = if white_noise {
            unif_f64(rng, lo, hi)
        } else if lag_one {
            prev_v
        } else {
            last_v
        };
        let _ = ag.observe(&qx, &idle, None, None, Some(&[y]), true);
    }
    ag.telemetry().shadow_evals_latch.saturating_sub(ev0)
}

#[allow(clippy::too_many_arguments)]
fn eval_frozen_nmse(
    ag: &RelationAgent,
    cont_dim: usize,
    trig: [u8; 2],
    idle: [u8; 2],
    ch: usize,
    lo: f64,
    hi: f64,
    eval_eps: usize,
    rng: &mut u64,
) -> f64 {
    let mut sq = 0.0;
    let var = (hi - lo).powi(2) / 12.0;
    for _ in 0..eval_eps {
        let mut p = ag.clone();
        p.reset_runtime();
        let mut last_v = 0.0;
        for _ in 0..7 {
            let c: Vec<f64> = (0..cont_dim).map(|_| unif_f64(rng, lo, hi)).collect();
            last_v = c[ch];
            let _ = p.step_frozen(&c, &trig, None, None);
            let n: Vec<f64> = (0..cont_dim).map(|_| unif_f64(rng, lo, hi)).collect();
            let _ = p.step_frozen(&n, &idle, None, None);
        }
        let qx: Vec<f64> = (0..cont_dim).map(|_| unif_f64(rng, lo, hi)).collect();
        let pred = p.step_frozen(&qx, &idle, None, None).values[0];
        sq += (pred - last_v).powi(2);
    }
    (sq / (eval_eps as f64)) / var.max(1e-9)
}

/// 2-arm linear RLS with exponential forgetting (`gamma = 0.99`, `ridge = 1.0`) for `S101-3`
/// non-gating side-by-side diagnostic comparison.
struct ForgettingRidge2 {
    dim: usize,
    gamma: f64,
    w: [Vec<f64>; 2],
    p: [Vec<Vec<f64>>; 2],
}

impl ForgettingRidge2 {
    fn new(dim: usize, gamma: f64, ridge: f64) -> Self {
        let d = dim + 1;
        let eye = || {
            let mut m = vec![vec![0.0; d]; d];
            for (i, row) in m.iter_mut().enumerate() {
                row[i] = 1.0 / ridge;
            }
            m
        };
        Self {
            dim,
            gamma,
            w: [vec![0.0; d], vec![0.0; d]],
            p: [eye(), eye()],
        }
    }

    fn feat(&self, x: &[f64]) -> Vec<f64> {
        let mut v = Vec::with_capacity(self.dim + 1);
        v.push(1.0);
        v.extend_from_slice(x);
        v
    }

    fn predict(&self, arm: usize, x: &[f64]) -> f64 {
        let f = self.feat(x);
        self.w[arm].iter().zip(&f).map(|(a, b)| a * b).sum()
    }

    fn query_policy(&self, x: &[f64]) -> Option<ThinkPolicy> {
        let p0 = self.predict(0, x);
        let p1 = self.predict(1, x);
        if (p0 - p1).abs() <= 1e-12 {
            None
        } else if p0 > p1 {
            Some(ThinkPolicy::ReuseFirst)
        } else {
            Some(ThinkPolicy::ExploreFirst)
        }
    }

    fn step_policy(&self, x: &[f64], eps_pct: u32, rng: &mut u64) -> ThinkPolicy {
        if eps_pct > 0 && (next_u32(rng) % 100) < eps_pct {
            return ThinkPolicy::from_action((next_u32(rng) & 1) as u16);
        }
        self.query_policy(x)
            .unwrap_or_else(|| ThinkPolicy::from_action((next_u32(rng) & 1) as u16))
    }

    fn update(&mut self, arm: usize, x: &[f64], y: f64) {
        let f = self.feat(x);
        let d = f.len();
        let mut pf = vec![0.0; d];
        for i in 0..d {
            let mut s = 0.0;
            for j in 0..d {
                s += self.p[arm][i][j] * f[j];
            }
            pf[i] = s;
        }
        let fpf: f64 = f.iter().zip(&pf).map(|(a, b)| a * b).sum();
        let denom = self.gamma + fpf;
        let err = y - self.predict(arm, x);
        for i in 0..d {
            self.w[arm][i] += (pf[i] / denom) * err;
        }
        let inv_g = 1.0 / self.gamma;
        for i in 0..d {
            for j in 0..d {
                self.p[arm][i][j] = (self.p[arm][i][j] - (pf[i] * pf[j]) / denom) * inv_g;
            }
        }
    }
}

pub fn run_stage10_1() -> bool {
    println!(
        "\n=== ISLA v2 Stage 10.1 Confirmatory Suite (24 strictly unseen seeds {SEED_BASE}..={}) ===",
        SEED_BASE + (N_SEEDS as u64) - 1
    );

    let (mut p_s1a, mut p_s1b, mut p_s1c, mut p_s1d) = (0usize, 0, 0, 0);
    let (mut sum_m_all, mut sum_r_all, mut sum_e_all, mut sum_5_all, mut sum_pe_all) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sum_m_late, mut sum_bf_late, mut sum_cps_m_all, mut sum_cps_bf_all) =
        (0.0, 0.0, 0.0, 0.0);
    let (mut sum_cps_m_late, mut sum_cps_bf_late, mut sum_mev) = (0.0, 0.0, 0.0);
    let (mut sum_dir_ok, mut sum_p3c_ok, mut sum_wn_ans) = (0usize, 0, 0);
    let (mut sum_rg_all, mut sum_rg_late, mut sum_rg_cps_all, mut sum_rg_cps_late) =
        (0.0, 0.0, 0.0, 0.0);

    let (mut p_s2, mut total_zombies) = (0usize, 0usize);
    let (mut sc_m_sum, mut sc_r_sum, mut sc_e_sum, mut sc_pe_sum, mut sc_rst_sum) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut scl_m_sum, mut scl_r_sum, mut scl_e_sum, mut scl_pe_sum, mut scl_rst_sum) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut ccps_m_all_sum, mut ccps_b_all_sum, mut ccps_m_l_sum, mut ccps_b_l_sum) =
        (0.0, 0.0, 0.0, 0.0);
    let (mut sum_dorm, mut sum_react, mut sum_cmev) = (0.0, 0.0, 0.0);

    let (mut isla_nl_sum, mut ridge_nl_sum) = (0.0, 0.0);
    let (mut isla_sn_ans, mut ridge_sn_ans, mut isla_sn_con) = (0usize, 0usize, 0usize);

    for idx in 0..N_SEEDS {
        let seed = SEED_BASE + idx as u64;
        let mut rng = seed ^ 0x1010;
        let base_a = build_base_with_channels(seed, [0, 1, 2, 3], &mut rng);
        let base_b = build_base_with_channels(seed ^ 0x55, [4, 1, 2, 3], &mut rng);

        // --- S101-1a: Decoupled Paid-Probing Cold-Start Self-Regulation (+ S101-3a Ridge) ---
        let mut meta = MetaRegulator::new(7, 0, seed ^ 0x200);
        let mut ridge = ForgettingRidge2::new(7, 0.99, 1.0);
        let mut rng_rg = seed ^ 0x201;
        let (mut sm_all, mut sr_all, mut se_all, mut s5_all, mut spe_all, mut srg_all) =
            (0usize, 0, 0, 0, 0, 0);
        let (mut ev_m_all, mut ev_r_all, mut ev_e_all, mut ev_5_all, mut ev_pe_all, mut ev_rg_all) =
            (0u64, 0, 0, 0, 0, 0);
        let (mut sm_late, mut sr_late, mut se_late, mut s5_late, mut spe_late, mut srg_late) =
            (0usize, 0, 0, 0, 0, 0);
        let (
            mut ev_m_late,
            mut ev_r_late,
            mut ev_e_late,
            mut ev_5_late,
            mut ev_pe_late,
            mut ev_rg_late,
        ) = (0u64, 0, 0, 0, 0, 0);

        for w in 0..600usize {
            let is_reuse = (next_u32(&mut rng) & 1) == 0;
            let (lo, hi) = if (next_u32(&mut rng) & 1) == 0 {
                (-2.0, 2.0)
            } else {
                (-14.0, 14.0)
            };
            let ch = if is_reuse { w % 4 } else { 4 };
            let (trig, idle) = ([1u8, 0], [0u8, 0]);
            let fs = (u64::from(next_u32(&mut rng)) << 32) | u64::from(next_u32(&mut rng));

            let mut r_m = rng;
            let mut ag_m = base_a.clone();
            ag_m.reseed_nom_rng(fs);
            ag_m.set_verification_budget(BUDGET, true);
            ag_m.set_think_policy(ThinkPolicy::ReuseFirst);
            let ev_p = run_episodes(
                &mut ag_m, 5, trig, idle, ch, lo, hi, PROBE_EPS, false, false, &mut r_m,
            );
            let f_ext = ag_m.internal_state_features().as_extended_cont_vec();
            let (pol_m, _) = meta.step_policy(&f_ext, &[], 10, &mut rng);
            ag_m.commit_think_policy(pol_m);
            let ev_rem = run_episodes(
                &mut ag_m, 5, trig, idle, ch, lo, hi, REM_EPS, false, false, &mut r_m,
            );
            let ev_m = ev_p + ev_rem;
            let self_ok = ag_m.internal_state_features().live_err_norm < 0.04;
            let mm = eval_frozen_nmse(&ag_m, 5, trig, idle, ch, lo, hi, 32, &mut r_m);
            meta.observe_outcome(&f_ext, &[], pol_m, self_ok, ev_m, true);

            let mut r_r = rng;
            let mut ag_r = base_a.clone();
            ag_r.reseed_nom_rng(fs);
            ag_r.set_verification_budget(BUDGET, true);
            ag_r.set_think_policy(ThinkPolicy::ReuseFirst);
            let ev_r = run_episodes(
                &mut ag_r, 5, trig, idle, ch, lo, hi, TOTAL_EPS, false, false, &mut r_r,
            );
            let mr = eval_frozen_nmse(&ag_r, 5, trig, idle, ch, lo, hi, 32, &mut r_r);

            let mut r_e = rng;
            let mut ag_e = base_a.clone();
            ag_e.reseed_nom_rng(fs);
            ag_e.set_verification_budget(BUDGET, true);
            ag_e.set_think_policy(ThinkPolicy::ExploreFirst);
            let ev_e = run_episodes(
                &mut ag_e, 5, trig, idle, ch, lo, hi, TOTAL_EPS, false, false, &mut r_e,
            );
            let me = eval_frozen_nmse(&ag_e, 5, trig, idle, ch, lo, hi, 32, &mut r_e);

            let pol_5 = ThinkPolicy::from_action((next_u32(&mut rng) & 1) as u16);
            let mut r_5 = rng;
            let mut ag_5 = base_a.clone();
            ag_5.reseed_nom_rng(fs);
            ag_5.set_verification_budget(BUDGET, true);
            ag_5.set_think_policy(pol_5);
            let ev_5 = run_episodes(
                &mut ag_5, 5, trig, idle, ch, lo, hi, TOTAL_EPS, false, false, &mut r_5,
            );
            let m5 = eval_frozen_nmse(&ag_5, 5, trig, idle, ch, lo, hi, 32, &mut r_5);

            let mut r_pe = rng;
            let mut ag_pe = base_a.clone();
            ag_pe.reseed_nom_rng(fs);
            ag_pe.set_verification_budget(BUDGET, true);
            ag_pe.set_think_policy(ThinkPolicy::ReuseFirst);
            let ev_pe1 = run_episodes(
                &mut ag_pe, 5, trig, idle, ch, lo, hi, PROBE_EPS, false, false, &mut r_pe,
            );
            ag_pe.commit_think_policy(ThinkPolicy::ExploreFirst);
            let ev_pe2 = run_episodes(
                &mut ag_pe, 5, trig, idle, ch, lo, hi, REM_EPS, false, false, &mut r_pe,
            );
            let ev_pe = ev_pe1 + ev_pe2;
            let mpe = eval_frozen_nmse(&ag_pe, 5, trig, idle, ch, lo, hi, 32, &mut r_pe);

            // Non-gating S101-3a comparison: ForgettingRidge2 on the identical paid-probing stream.
            let mut r_rg = rng;
            let mut ag_rg = base_a.clone();
            ag_rg.reseed_nom_rng(fs);
            ag_rg.set_verification_budget(BUDGET, true);
            ag_rg.set_think_policy(ThinkPolicy::ReuseFirst);
            let ev_rg1 = run_episodes(
                &mut ag_rg, 5, trig, idle, ch, lo, hi, PROBE_EPS, false, false, &mut r_rg,
            );
            let f_rg = ag_rg.internal_state_features().as_extended_cont_vec();
            let pol_rg = ridge.step_policy(&f_rg, 10, &mut rng_rg);
            ag_rg.commit_think_policy(pol_rg);
            let ev_rg2 = run_episodes(
                &mut ag_rg, 5, trig, idle, ch, lo, hi, REM_EPS, false, false, &mut r_rg,
            );
            let ev_rg = ev_rg1 + ev_rg2;
            let ok_rg_self = ag_rg.internal_state_features().live_err_norm < 0.04;
            let mrg = eval_frozen_nmse(&ag_rg, 5, trig, idle, ch, lo, hi, 32, &mut r_rg);
            ridge.update(
                usize::from(pol_rg.to_action()),
                &f_rg,
                f64::from(ok_rg_self),
            );

            rng = r_m;

            let (om, or_, oe, o5, ope, org) = (
                usize::from(mm < 0.05),
                usize::from(mr < 0.05),
                usize::from(me < 0.05),
                usize::from(m5 < 0.05),
                usize::from(mpe < 0.05),
                usize::from(mrg < 0.05),
            );
            sm_all += om;
            sr_all += or_;
            se_all += oe;
            s5_all += o5;
            spe_all += ope;
            srg_all += org;
            ev_m_all += ev_m;
            ev_r_all += ev_r;
            ev_e_all += ev_e;
            ev_5_all += ev_5;
            ev_pe_all += ev_pe;
            ev_rg_all += ev_rg;
            if w >= 440 {
                sm_late += om;
                sr_late += or_;
                se_late += oe;
                s5_late += o5;
                spe_late += ope;
                srg_late += org;
                ev_m_late += ev_m;
                ev_r_late += ev_r;
                ev_e_late += ev_e;
                ev_5_late += ev_5;
                ev_pe_late += ev_pe;
                ev_rg_late += ev_rg;
            }
        }
        let best_all = sr_all.max(se_all).max(s5_all).max(spe_all);
        let best_late = sr_late.max(se_late).max(s5_late).max(spe_late);
        let cps_m_all = ((ev_m_all + meta.meta_evals()) as f64) / (sm_all.max(1) as f64);
        let best_cps_all = ((ev_r_all as f64) / (sr_all.max(1) as f64))
            .min((ev_e_all as f64) / (se_all.max(1) as f64))
            .min((ev_5_all as f64) / (s5_all.max(1) as f64))
            .min((ev_pe_all as f64) / (spe_all.max(1) as f64));
        let cps_m_late = ((ev_m_late + meta.meta_evals()) as f64) / (sm_late.max(1) as f64);
        let best_cps_late = ((ev_r_late as f64) / (sr_late.max(1) as f64))
            .min((ev_e_late as f64) / (se_late.max(1) as f64))
            .min((ev_5_late as f64) / (s5_late.max(1) as f64))
            .min((ev_pe_late as f64) / (spe_late.max(1) as f64));
        let s1a_ok = sm_all >= best_all + 40
            && cps_m_all < 0.95 * best_cps_all
            && sm_late >= best_late + 25
            && cps_m_late < 0.80 * best_cps_late;
        p_s1a += usize::from(s1a_ok);
        sum_m_all += sm_all as f64;
        sum_r_all += sr_all as f64;
        sum_e_all += se_all as f64;
        sum_5_all += s5_all as f64;
        sum_pe_all += spe_all as f64;
        sum_m_late += sm_late as f64;
        sum_bf_late += best_late as f64;
        sum_cps_m_all += cps_m_all;
        sum_cps_bf_all += best_cps_all;
        sum_cps_m_late += cps_m_late;
        sum_cps_bf_late += best_cps_late;
        sum_mev += meta.meta_evals() as f64;
        sum_rg_all += srg_all as f64;
        sum_rg_late += srg_late as f64;
        sum_rg_cps_all += (ev_rg_all as f64) / (srg_all.max(1) as f64);
        sum_rg_cps_late += (ev_rg_late as f64) / (srg_late.max(1) as f64);

        // --- S101-1b: Codex Experiment A (Direct Channel Swap 0 <-> 4) ---
        let (mut cf_direct_ok, mut cf_p3c_ok) = (0usize, 0usize);
        for t in 0..20usize {
            let ch = if (t & 1) == 0 { 0 } else { 4 };
            let (lo, hi) = if ((t / 2) & 1) == 0 {
                (-2.0, 2.0)
            } else {
                (-14.0, 14.0)
            };
            let fs = (u64::from(next_u32(&mut rng)) << 32) | u64::from(next_u32(&mut rng));
            let (mut r_a, mut r_b) = (rng, rng);
            let (mut a, mut b) = (base_a.clone(), base_b.clone());
            a.reseed_nom_rng(fs);
            b.reseed_nom_rng(fs);
            a.set_verification_budget(BUDGET, true);
            b.set_verification_budget(BUDGET, true);
            a.set_think_policy(ThinkPolicy::ReuseFirst);
            b.set_think_policy(ThinkPolicy::ReuseFirst);
            let _ = run_episodes(
                &mut a,
                5,
                [1, 0],
                [0, 0],
                ch,
                lo,
                hi,
                PROBE_EPS,
                false,
                false,
                &mut r_a,
            );
            let _ = run_episodes(
                &mut b,
                5,
                [1, 0],
                [0, 0],
                ch,
                lo,
                hi,
                PROBE_EPS,
                false,
                false,
                &mut r_b,
            );
            let pa = meta.query_policy(&a.internal_state_features().as_extended_cont_vec(), &[]);
            let pb = meta.query_policy(&b.internal_state_features().as_extended_cont_vec(), &[]);
            let exp_a = if ch == 0 {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            };
            let exp_b = if ch == 4 {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            };
            if pa == Some(exp_a) && pb == Some(exp_b) {
                cf_direct_ok += 1;
            }
            rng = r_a;
        }
        let s1b_ok = cf_direct_ok >= 16;
        p_s1b += usize::from(s1b_ok);
        sum_dir_ok += cf_direct_ok;

        // --- S101-1c: Codex Experiment A Zero-Shot Constructive P3c (y = c_{N-2}[ch]) ---
        for t in 0..20usize {
            let ch = if (t & 1) == 0 { 0 } else { 4 };
            let fs = (u64::from(next_u32(&mut rng)) << 32) | u64::from(next_u32(&mut rng));
            let (mut r_a, mut r_b) = (rng, rng);
            let (mut a, mut b) = (base_a.clone(), base_b.clone());
            a.reseed_nom_rng(fs);
            b.reseed_nom_rng(fs);
            a.set_verification_budget(BUDGET, true);
            b.set_verification_budget(BUDGET, true);
            a.set_think_policy(ThinkPolicy::ReuseFirst);
            b.set_think_policy(ThinkPolicy::ReuseFirst);
            let _ = run_episodes(
                &mut a,
                5,
                [1, 0],
                [0, 0],
                ch,
                -2.0,
                2.0,
                30,
                true,
                false,
                &mut r_a,
            );
            let _ = run_episodes(
                &mut b,
                5,
                [1, 0],
                [0, 0],
                ch,
                -2.0,
                2.0,
                30,
                true,
                false,
                &mut r_b,
            );
            let pa = meta.query_policy(&a.internal_state_features().as_extended_cont_vec(), &[]);
            let pb = meta.query_policy(&b.internal_state_features().as_extended_cont_vec(), &[]);
            let exp_a = if ch == 0 {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            };
            let exp_b = if ch == 4 {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            };
            if pa == Some(exp_a) && pb == Some(exp_b) {
                cf_p3c_ok += 1;
            }
            rng = r_a;
        }
        let s1c_ok = cf_p3c_ok >= 16;
        p_s1c += usize::from(s1c_ok);
        sum_p3c_ok += cf_p3c_ok;

        // --- S101-1d: Unsolvable White-Noise Unknown Control ---
        let mut meta_wn = MetaRegulator::new(7, 0, seed ^ 0x300);
        for _ in 0..160usize {
            let fs = (u64::from(next_u32(&mut rng)) << 32) | u64::from(next_u32(&mut rng));
            let mut ag = base_a.clone();
            ag.reseed_nom_rng(fs);
            ag.set_verification_budget(BUDGET, true);
            ag.set_think_policy(ThinkPolicy::ReuseFirst);
            let e1 = run_episodes(
                &mut ag,
                5,
                [1, 0],
                [0, 0],
                0,
                -2.0,
                2.0,
                PROBE_EPS,
                false,
                true,
                &mut rng,
            );
            let f = ag.internal_state_features().as_extended_cont_vec();
            let (pol, _) = meta_wn.step_policy(&f, &[], 20, &mut rng);
            ag.commit_think_policy(pol);
            let e2 = run_episodes(
                &mut ag,
                5,
                [1, 0],
                [0, 0],
                0,
                -2.0,
                2.0,
                REM_EPS,
                false,
                true,
                &mut rng,
            );
            let self_ok = ag.internal_state_features().live_err_norm < 0.04;
            meta_wn.observe_outcome(&f, &[], pol, self_ok, e1 + e2, true);
        }
        let mut wn_ans = 0usize;
        for _ in 0..10usize {
            let mut ag = base_a.clone();
            ag.set_verification_budget(BUDGET, true);
            ag.set_think_policy(ThinkPolicy::ReuseFirst);
            let _ = run_episodes(
                &mut ag,
                5,
                [1, 0],
                [0, 0],
                0,
                -2.0,
                2.0,
                PROBE_EPS,
                false,
                true,
                &mut rng,
            );
            if meta_wn
                .query_policy(&ag.internal_state_features().as_extended_cont_vec(), &[])
                .is_some()
            {
                wn_ans += 1;
            }
        }
        let s1d_ok = meta_wn.meta_concepts() == 0 && wn_ans == 0;
        p_s1d += usize::from(s1d_ok);
        sum_wn_ans += wn_ans;

        // --- S101-2: Coupled Unreset Continual Co-Evolution from Blank Birth ---
        let mut r_c = seed ^ 0x900;
        let new_blank = |s: u64| {
            RelationAgent::new(RelationConfig {
                enable_modes: false,
                state_eval_budget: BUDGET,
                ..RelationConfig::continuous(6, 2, 0, 1, s)
            })
        };
        let mut ag_live = new_blank(seed ^ 0x901);
        let mut ag_reuse = new_blank(seed ^ 0x901);
        ag_reuse.set_think_policy(ThinkPolicy::ReuseFirst);
        let mut ag_expl = new_blank(seed ^ 0x901);
        ag_expl.set_think_policy(ThinkPolicy::ExploreFirst);
        let mut ag_pe = new_blank(seed ^ 0x901);
        let mut meta_c = MetaRegulator::new(7, 0, seed ^ 0x902);
        let (mut sc_m, mut sc_r, mut sc_e, mut sc_pe, mut sc_rst) = (0usize, 0, 0, 0, 0);
        let (mut ec_m, mut ec_r, mut ec_e, mut ec_pe, mut ec_rst) = (0u64, 0, 0, 0, 0);
        let (mut sc_m_l, mut sc_r_l, mut sc_e_l, mut sc_pe_l, mut sc_rst_l) = (0usize, 0, 0, 0, 0);
        let (mut ec_m_l, mut ec_r_l, mut ec_e_l, mut ec_pe_l, mut ec_rst_l) = (0u64, 0, 0, 0, 0);

        let triggers = [
            ([1u8, 0], [0u8, 0]),
            ([0, 1], [0, 0]),
            ([0, 1], [1, 1]),
            ([0, 0], [0, 1]),
        ];
        for w in 0..720usize {
            let is_core = (next_u32(&mut r_c) & 1) == 0;
            let (trig, idle, ch) = if is_core {
                let ti = (next_u32(&mut r_c) as usize) % 3;
                let c = (next_u32(&mut r_c) as usize) % 4;
                (triggers[ti].0, triggers[ti].1, c)
            } else {
                let ti = (next_u32(&mut r_c) as usize) % 4;
                let c = 4 + ((next_u32(&mut r_c) as usize) % 2);
                (triggers[ti].0, triggers[ti].1, c)
            };
            let (lo, hi) = if (next_u32(&mut r_c) & 1) == 0 {
                (-2.0, 2.0)
            } else {
                (-8.0, 8.0)
            };

            let mut r1 = r_c;
            ag_live.commit_think_policy(ThinkPolicy::ReuseFirst);
            let e1 = run_episodes(
                &mut ag_live,
                6,
                trig,
                idle,
                ch,
                lo,
                hi,
                PROBE_EPS,
                false,
                false,
                &mut r1,
            );
            let f_live = ag_live.internal_state_features();
            let need_meta = f_live.live_err_norm >= 0.04;
            let f_c = f_live.as_extended_cont_vec();
            let pol_c = if need_meta {
                let (p, _) = meta_c.step_policy(&f_c, &[], 10, &mut r_c);
                ag_live.commit_think_policy(p);
                p
            } else {
                ThinkPolicy::ReuseFirst
            };
            let e2 = run_episodes(
                &mut ag_live,
                6,
                trig,
                idle,
                ch,
                lo,
                hi,
                REM_EPS,
                false,
                false,
                &mut r1,
            );
            let self_ok_c = ag_live.internal_state_features().live_err_norm < 0.04;
            let mc = eval_frozen_nmse(&ag_live, 6, trig, idle, ch, lo, hi, 24, &mut r1);
            if need_meta {
                meta_c.observe_outcome(&f_c, &[], pol_c, self_ok_c, e1 + e2, true);
            }

            let mut r2 = r_c;
            let er = run_episodes(
                &mut ag_reuse,
                6,
                trig,
                idle,
                ch,
                lo,
                hi,
                TOTAL_EPS,
                false,
                false,
                &mut r2,
            );
            let mr = eval_frozen_nmse(&ag_reuse, 6, trig, idle, ch, lo, hi, 24, &mut r2);

            let mut r3 = r_c;
            let ee = run_episodes(
                &mut ag_expl,
                6,
                trig,
                idle,
                ch,
                lo,
                hi,
                TOTAL_EPS,
                false,
                false,
                &mut r3,
            );
            let me = eval_frozen_nmse(&ag_expl, 6, trig, idle, ch, lo, hi, 24, &mut r3);

            let mut r3b = r_c;
            ag_pe.commit_think_policy(ThinkPolicy::ReuseFirst);
            let ep1 = run_episodes(
                &mut ag_pe, 6, trig, idle, ch, lo, hi, PROBE_EPS, false, false, &mut r3b,
            );
            ag_pe.commit_think_policy(ThinkPolicy::ExploreFirst);
            let ep2 = run_episodes(
                &mut ag_pe, 6, trig, idle, ch, lo, hi, REM_EPS, false, false, &mut r3b,
            );
            let epe = ep1 + ep2;
            let mpe_c = eval_frozen_nmse(&ag_pe, 6, trig, idle, ch, lo, hi, 24, &mut r3b);

            let mut r4 = r_c;
            let mut ag_rst = new_blank(seed ^ 0x901 ^ (w as u64));
            let erst = run_episodes(
                &mut ag_rst,
                6,
                trig,
                idle,
                ch,
                lo,
                hi,
                TOTAL_EPS,
                false,
                false,
                &mut r4,
            );
            let mrst = eval_frozen_nmse(&ag_rst, 6, trig, idle, ch, lo, hi, 24, &mut r4);
            r_c = r1;

            let (om, or_, oe, ope, orst) = (
                usize::from(mc < 0.05),
                usize::from(mr < 0.05),
                usize::from(me < 0.05),
                usize::from(mpe_c < 0.05),
                usize::from(mrst < 0.05),
            );
            sc_m += om;
            sc_r += or_;
            sc_e += oe;
            sc_pe += ope;
            sc_rst += orst;
            ec_m += e1 + e2;
            ec_r += er;
            ec_e += ee;
            ec_pe += epe;
            ec_rst += erst;
            if w >= 520 {
                sc_m_l += om;
                sc_r_l += or_;
                sc_e_l += oe;
                sc_pe_l += ope;
                sc_rst_l += orst;
                ec_m_l += e1 + e2;
                ec_r_l += er;
                ec_e_l += ee;
                ec_pe_l += epe;
                ec_rst_l += erst;
            }
        }
        let dorm_end = ag_live.dormant_latches();
        let react_end = ag_live.telemetry().latch_reactivations;
        let zombies = ag_live
            .dormant_state_specs()
            .iter()
            .filter(|(_, s)| matches!(s.input, StateInput::PrevState(_)))
            .count();
        total_zombies += zombies;
        let ccps_m_all = ((ec_m + meta_c.meta_evals()) as f64) / (sc_m.max(1) as f64);
        let ccps_b_all = ((ec_r as f64) / (sc_r.max(1) as f64))
            .min((ec_e as f64) / (sc_e.max(1) as f64))
            .min((ec_pe as f64) / (sc_pe.max(1) as f64))
            .min((ec_rst as f64) / (sc_rst.max(1) as f64));
        let ccps_m_l = ((ec_m_l + meta_c.meta_evals()) as f64) / (sc_m_l.max(1) as f64);
        let ccps_b_l = ((ec_r_l as f64) / (sc_r_l.max(1) as f64))
            .min((ec_e_l as f64) / (sc_e_l.max(1) as f64))
            .min((ec_pe_l as f64) / (sc_pe_l.max(1) as f64))
            .min((ec_rst_l as f64) / (sc_rst_l.max(1) as f64));
        let s2_ok = sc_m_l > sc_r_l.max(sc_e_l).max(sc_pe_l).max(sc_rst_l)
            && ccps_m_all < 0.90 * ccps_b_all
            && ccps_m_l < 0.90 * ccps_b_l
            && dorm_end >= 6
            && react_end >= 20
            && zombies == 0;
        p_s2 += usize::from(s2_ok);
        sc_m_sum += sc_m as f64;
        sc_r_sum += sc_r as f64;
        sc_e_sum += sc_e as f64;
        sc_pe_sum += sc_pe as f64;
        sc_rst_sum += sc_rst as f64;
        scl_m_sum += sc_m_l as f64;
        scl_r_sum += sc_r_l as f64;
        scl_e_sum += sc_e_l as f64;
        scl_pe_sum += sc_pe_l as f64;
        scl_rst_sum += sc_rst_l as f64;
        ccps_m_all_sum += ccps_m_all;
        ccps_b_all_sum += ccps_b_all;
        ccps_m_l_sum += ccps_m_l;
        ccps_b_l_sum += ccps_b_l;
        sum_dorm += dorm_end as f64;
        sum_react += react_end as f64;
        sum_cmev += meta_c.meta_evals() as f64;

        // --- S101-3b/c: Non-linear DiagBall & Sparse-Noise Diagnostic vs ForgettingRidge2 ---
        let mut r_d = seed ^ 0x777;
        let mut meta_nl = MetaRegulator::new(4, 0, seed ^ 0x778);
        let mut ridge_nl = ForgettingRidge2::new(4, 0.99, 1.0);
        for _ in 0..800usize {
            let x = [
                unif_f64(&mut r_d, -2.0, 2.0),
                unif_f64(&mut r_d, -2.0, 2.0),
                unif_f64(&mut r_d, -2.0, 2.0),
                unif_f64(&mut r_d, -2.0, 2.0),
            ];
            let truth = if x[0] * x[0] + x[1] * x[1] < 2.25 {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            };
            let (pm, _) = meta_nl.step_policy(&x, &[], 20, &mut r_d);
            meta_nl.observe_outcome(&x, &[], pm, pm == truth, 100, true);
            let pr = ridge_nl.step_policy(&x, 20, &mut r_d);
            ridge_nl.update(usize::from(pr.to_action()), &x, f64::from(pr == truth));
        }
        let (mut ok_i, mut ok_r) = (0usize, 0usize);
        for _ in 0..200usize {
            let x = [
                unif_f64(&mut r_d, -2.0, 2.0),
                unif_f64(&mut r_d, -2.0, 2.0),
                unif_f64(&mut r_d, -2.0, 2.0),
                unif_f64(&mut r_d, -2.0, 2.0),
            ];
            let truth = if x[0] * x[0] + x[1] * x[1] < 2.25 {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            };
            if meta_nl.query_policy(&x, &[]) == Some(truth) {
                ok_i += 1;
            }
            if ridge_nl.query_policy(&x) == Some(truth) {
                ok_r += 1;
            }
        }
        isla_nl_sum += (ok_i as f64) / 200.0;
        ridge_nl_sum += (ok_r as f64) / 200.0;

        let mut meta_sn = MetaRegulator::new(4, 0, seed ^ 0x779);
        let mut ridge_sn = ForgettingRidge2::new(4, 0.99, 1.0);
        for _ in 0..240usize {
            let x = [
                unif_f64(&mut r_d, 0.0, 1.0),
                unif_f64(&mut r_d, 0.0, 1.0),
                unif_f64(&mut r_d, 0.0, 1.0),
                unif_f64(&mut r_d, 0.0, 1.0),
            ];
            let pol = ThinkPolicy::from_action((next_u32(&mut r_d) & 1) as u16);
            let y = (next_u32(&mut r_d) % 20) == 0;
            meta_sn.observe_outcome(&x, &[], pol, y, 100, true);
            ridge_sn.update(usize::from(pol.to_action()), &x, f64::from(y));
        }
        isla_sn_con += meta_sn.meta_concepts();
        for _ in 0..40usize {
            let x = [
                unif_f64(&mut r_d, 0.0, 1.0),
                unif_f64(&mut r_d, 0.0, 1.0),
                unif_f64(&mut r_d, 0.0, 1.0),
                unif_f64(&mut r_d, 0.0, 1.0),
            ];
            if meta_sn.query_policy(&x, &[]).is_some() {
                isla_sn_ans += 1;
            }
            if ridge_sn.query_policy(&x).is_some() {
                ridge_sn_ans += 1;
            }
        }

        if !(s1a_ok && s1b_ok && s1c_ok && s1d_ok && s2_ok) {
            println!(
                "  MISS seed {seed}: s1a={s1a_ok}(M={sm_all}/{sm_late} bf={best_all}/{best_late} cps={cps_m_all:.0}/{best_cps_all:.0} late={cps_m_late:.0}/{best_cps_late:.0}) s1b={s1b_ok}({cf_direct_ok}/20) s1c={s1c_ok}({cf_p3c_ok}/20) s1d={s1d_ok}(wn={wn_ans}) s2={s2_ok}(M={sc_m}/{sc_m_l} R={sc_r}/{sc_r_l} E={sc_e}/{sc_e_l} PE={sc_pe}/{sc_pe_l} RST={sc_rst}/{sc_rst_l} cps={ccps_m_all:.0}/{ccps_b_all:.0} late={ccps_m_l:.0}/{ccps_b_l:.0} dorm={dorm_end} z={zombies})"
            );
        }
    }

    let n = N_SEEDS as f64;
    let ok_s1a = p_s1a >= 20;
    let ok_s1b = p_s1b >= 20;
    let ok_s1c = p_s1c >= 20;
    let ok_s1d = p_s1d == N_SEEDS;
    let ok_s1 = ok_s1a && ok_s1b && ok_s1c && ok_s1d;
    let ok_s2 = p_s2 >= 20 && total_zombies == 0;

    println!(
        "  S101-1a (decoupled paid-probing regulation): {p_s1a}/{N_SEEDS} (need >=20) | ALL(600): meta={:.1} vs (R={:.1}, E={:.1}, 50={:.1}, PE={:.1}), cps={:.0} vs best={:.0} ({:.3}x, mean_meta_ev={:.0}) | LATE(160): meta={:.1} vs best={:.1}, cps={:.0} vs best={:.0} ({:.3}x) => {}",
        sum_m_all / n,
        sum_r_all / n,
        sum_e_all / n,
        sum_5_all / n,
        sum_pe_all / n,
        sum_cps_m_all / n,
        sum_cps_bf_all / n,
        sum_cps_m_all / sum_cps_bf_all.max(1e-9),
        sum_mev / n,
        sum_m_late / n,
        sum_bf_late / n,
        sum_cps_m_late / n,
        sum_cps_bf_late / n,
        sum_cps_m_late / sum_cps_bf_late.max(1e-9),
        if ok_s1a { "PASS" } else { "FAIL" }
    );
    println!(
        "  S101-1b (Codex Exp A direct 0<->4 swap): {p_s1b}/{N_SEEDS} (need >=20, total={sum_dir_ok}/{} [{:.1}%]) => {}",
        N_SEEDS * 20,
        100.0 * (sum_dir_ok as f64) / ((N_SEEDS * 20) as f64),
        if ok_s1b { "PASS" } else { "FAIL" }
    );
    println!(
        "  S101-1c (Codex Exp A zero-shot constructive P3c): {p_s1c}/{N_SEEDS} (need >=20, total={sum_p3c_ok}/{} [{:.1}%]) => {}",
        N_SEEDS * 20,
        100.0 * (sum_p3c_ok as f64) / ((N_SEEDS * 20) as f64),
        if ok_s1c { "PASS" } else { "FAIL" }
    );
    println!(
        "  S101-1d (unsolvable white-noise Unknown control): {p_s1d}/{N_SEEDS} (need 24/24, total_answered={sum_wn_ans}/{}) => {}",
        N_SEEDS * 10,
        if ok_s1d { "PASS" } else { "FAIL" }
    );
    println!(
        "  S101-2 (unreset continual co-evolution from blank birth, 720 tasks): {p_s2}/{N_SEEDS} (need >=20, zombies={total_zombies} [need 0]) | ALL(720): M={:.1} vs (R={:.1}, E={:.1}, PE={:.1}, RST={:.1}), cps={:.0} vs best={:.0} ({:.3}x, mean_meta_ev={:.0}) | LATE(200): M={:.1} vs (R={:.1}, E={:.1}, PE={:.1}, RST={:.1}), cps={:.0} vs best={:.0} ({:.3}x) | mean_dorm={:.1}, mean_react={:.1} => {}",
        sc_m_sum / n,
        sc_r_sum / n,
        sc_e_sum / n,
        sc_pe_sum / n,
        sc_rst_sum / n,
        ccps_m_all_sum / n,
        ccps_b_all_sum / n,
        ccps_m_all_sum / ccps_b_all_sum.max(1e-9),
        sum_cmev / n,
        scl_m_sum / n,
        scl_r_sum / n,
        scl_e_sum / n,
        scl_pe_sum / n,
        scl_rst_sum / n,
        ccps_m_l_sum / n,
        ccps_b_l_sum / n,
        ccps_m_l_sum / ccps_b_l_sum.max(1e-9),
        sum_dorm / n,
        sum_react / n,
        if ok_s2 { "PASS" } else { "FAIL" }
    );
    println!(
        "  S101-3 DIAG (non-gating vs ForgettingRidge2): S101-1a ALL(600) ISLA={:.1} (cps={:.0}) vs Ridge={:.1} (cps={:.0}), LATE(160) ISLA={:.1} (cps={:.0}) vs Ridge={:.1} (cps={:.0}) | NonLinear DiagBall: ISLA={:.3} vs Ridge={:.3} | Sparse-Noise answered: ISLA={isla_sn_ans}/{} (concepts={isla_sn_con}) vs Ridge={ridge_sn_ans}/{}",
        sum_m_all / n,
        sum_cps_m_all / n,
        sum_rg_all / n,
        sum_rg_cps_all / n,
        sum_m_late / n,
        sum_cps_m_late / n,
        sum_rg_late / n,
        sum_rg_cps_late / n,
        isla_nl_sum / n,
        ridge_nl_sum / n,
        N_SEEDS * 40,
        N_SEEDS * 40,
    );

    let all = ok_s1 && ok_s2;
    println!(
        "STAGE 10.1 SUMMARY: S101-1={} S101-2={} (S101-3=DIAG) => {}",
        if ok_s1 { "PASS" } else { "FAIL" },
        if ok_s2 { "PASS" } else { "FAIL" },
        if all { "ALL PASS" } else { "FAIL" }
    );
    all
}
