//! Stage 10 confirmatory suite on 24 strictly unseen seeds (`29700..=29723`).
//!
//! Evaluates `docs/SPEC-STAGE10.md` verbatim against frozen core commit `de571de`:
//! - `S10-1`: Second-order self-prediction (`S10-1a` pure-internal `dormant_trigger_rate` via
//!   paired counterfactual forks; `S10-1b` pure-internal `obs_shift_norm` via zero-fork
//!   single-trajectory online self-error; `S10-1c` unpredictable 50/50 & all-fail meta-noise);
//! - `S10-2`: Cold-start single-trajectory online self-regulation beating `Always-ReuseFirst`,
//!   `Always-ExploreFirst`, and `Fixed-50/50` net of 100% of `meta_evals` from tick 0;
//! - `S10-3`: Autonomous self-revision (`meta_revocations >= 1`) under mid-stream meta-law
//!   inversion strictly from single-trajectory online self-error.

use isla_core::expr::next_u32;
use isla_core::{MetaRegulator, RelationAgent, RelationConfig, ThinkPolicy};

const N_SEEDS: usize = 24;
const SEED_BASE: u64 = 29_700;

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

/// Build a realistic first-order `RelationAgent` (`cont_dim = 5, disc_dim = 2`) purely via
/// legal online training on in-distribution inputs `U[-2, 2]`, populating `dormant = 12`
/// pure `Assign(Raw)` nodes (`d1=0`, `d0=0`, and freshest `d0=1`) and `active = 4` (`d1=1`),
/// leaving `c4` completely novel. Re-enables full Stage 9.1 features on return.
fn build_populated_dormant_base(seed: u64, rng: &mut u64) -> RelationAgent {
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
                let y: f64 = 0.5 * last[..k].iter().sum::<f64>();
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

/// Build a 2-discrete-bit base where all `8` dormant nodes (`4` Accumulate + `4` Assign on
/// `c0..c3`) strictly have `disc_idx = 0, polarity = 1`, while `active` holds `4` Assign nodes
/// on `d1 = 1`. Re-enables full Stage 9.1 features on return.
fn build_trigger_isolated_base(seed: u64, rng: &mut u64) -> RelationAgent {
    let mut ag = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_prev_state: false,
        enable_compound_think: false,
        state_eval_budget: 24,
        ..RelationConfig::continuous(5, 2, 0, 1, seed)
    });
    let train2 = |a: &mut RelationAgent, trig: [u8; 2], accum: bool, r: &mut u64| {
        let idle = [0u8; 2];
        for k in 1..=4usize {
            for _ in 0..380 {
                a.reset_episode();
                let mut acc = [0.0; 5];
                let mut last = [0.0; 5];
                let n_t = if accum { 3 } else { 7 };
                for _ in 0..n_t {
                    let c: Vec<f64> = (0..5).map(|_| unif_f64(r, -2.0, 2.0)).collect();
                    for j in 0..5 {
                        acc[j] += c[j];
                        last[j] = c[j];
                    }
                    let _ = a.observe(&c, &trig, None, None, None, true);
                    let n1: Vec<f64> = (0..5).map(|_| unif_f64(r, -6.0, 6.0)).collect();
                    let _ = a.observe(&n1, &idle, None, None, None, true);
                }
                let qx: Vec<f64> = (0..5).map(|_| unif_f64(r, -2.0, 2.0)).collect();
                let src = if accum { &acc } else { &last };
                let y: f64 = 0.5 * src[..k].iter().sum::<f64>();
                let _ = a.observe(&qx, &idle, None, None, Some(&[y]), true);
            }
        }
    };
    train2(&mut ag, [1, 0], true, rng);
    train2(&mut ag, [1, 0], false, rng);
    train2(&mut ag, [0, 1], false, rng);
    ag.set_state_features(true, true, true);
    ag
}

/// Passive unlabeled monitoring (`step_frozen`, zero labels, zero model mutation) on `ag`.
fn warmup_self_monitors(
    ag: &mut RelationAgent,
    trig_bit: usize,
    lo: f64,
    hi: f64,
    rng: &mut u64,
) -> [f64; 5] {
    ag.reset_runtime();
    let mut trig = [0u8; 2];
    trig[trig_bit] = 1;
    let idle = [0u8; 2];
    for _ in 0..16 {
        let c1: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
        let _ = ag.step_frozen(&c1, &trig, None, None);
        let c2: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
        let _ = ag.step_frozen(&c2, &idle, None, None);
    }
    ag.internal_state_features().as_cont_vec()
}

fn monitor_frozen_features(
    base: &RelationAgent,
    trig_bit: usize,
    lo: f64,
    hi: f64,
    rng: &mut u64,
) -> [f64; 5] {
    let mut probe = base.clone();
    warmup_self_monitors(&mut probe, trig_bit, lo, hi, rng)
}

/// Run one delayed-memory adaptation window directly on an already-warmed `ag` instance
/// under `policy` (7 triggers/episode so `Accumulate` has `R^2 = 1/7 < REL_GAIN`).
/// Returns `(self_observed_solved, normalized_frozen_mse, fo_evals)`.
#[allow(clippy::too_many_arguments)]
fn run_live_window(
    ag: &mut RelationAgent,
    policy: ThinkPolicy,
    target_dim: usize,
    trig_bit: usize,
    lo: f64,
    hi: f64,
    episodes: usize,
    budget: usize,
    rng: &mut u64,
) -> (bool, f64, u64) {
    let fork_seed = (u64::from(next_u32(rng)) << 32) | u64::from(next_u32(rng));
    ag.reseed_nom_rng(fork_seed);
    ag.set_verification_budget(budget, true);
    ag.set_think_policy(policy);
    let evals_before = ag.telemetry().shadow_evals_latch;
    let mut trig = [0u8; 2];
    trig[trig_bit] = 1;
    let idle = [0u8; 2];

    for _ in 0..episodes {
        ag.reset_episode();
        let mut last_y = 0.0;
        for _ in 0..7 {
            let c: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
            last_y = c[target_dim];
            let _ = ag.observe(&c, &trig, None, None, None, true);
            let n: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
            let _ = ag.observe(&n, &idle, None, None, None, true);
        }
        let qx: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
        let _ = ag.observe(&qx, &idle, None, None, Some(&[last_y]), true);
    }
    let fo_evals = ag
        .telemetry()
        .shadow_evals_latch
        .saturating_sub(evals_before);
    let self_solved = ag.internal_state_features().live_err_norm < 0.04;

    let mut sq = 0.0;
    let target_var = (hi - lo).powi(2) / 12.0;
    for _ in 0..32 {
        let mut p = ag.clone();
        p.reset_runtime();
        let mut last_y = 0.0;
        for _ in 0..7 {
            let c: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
            last_y = c[target_dim];
            let _ = p.step_frozen(&c, &trig, None, None);
            let n: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
            let _ = p.step_frozen(&n, &idle, None, None);
        }
        let qx: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
        let pred = p.step_frozen(&qx, &idle, None, None).values[0];
        sq += (pred - last_y).powi(2);
    }
    (self_solved, (sq / 32.0) / target_var.max(1e-9), fo_evals)
}

fn run_s10_1a(seeds: &[u64]) -> bool {
    let (mut pass_n, mut sum_acc, mut sum_fork_ev, mut sum_meta_ev) = (0usize, 0.0, 0u64, 0u64);
    for &seed in seeds {
        let mut rng = seed ^ 0x101a;
        let base_d0 = build_trigger_isolated_base(seed ^ 1, &mut rng);
        let mut meta = MetaRegulator::new(5, 0, seed ^ 0x11a);
        for w in 0..340usize {
            let is_reuse = (next_u32(&mut rng) & 1) == 0;
            let trig_bit = usize::from(!is_reuse);
            let ch = if is_reuse { w % 4 } else { 4 };
            let mut r_w = rng;
            let mut ag_r = base_d0.clone();
            let m_x = warmup_self_monitors(&mut ag_r, trig_bit, -2.0, 2.0, &mut r_w);
            let mut ag_e = ag_r.clone();
            let mut r_f1 = r_w;
            let mut r_f2 = r_w;
            let (_, lr, evr) = run_live_window(
                &mut ag_r,
                ThinkPolicy::ReuseFirst,
                ch,
                trig_bit,
                -2.0,
                2.0,
                64,
                22,
                &mut r_f1,
            );
            let (_, le, eve) = run_live_window(
                &mut ag_e,
                ThinkPolicy::ExploreFirst,
                ch,
                trig_bit,
                -2.0,
                2.0,
                64,
                22,
                &mut r_f2,
            );
            rng = r_f1;
            let _ = meta.observe_paired_fork(&m_x, &[], lr, le, evr + eve, 0.20, true);
        }
        let mut ok_pred = 0usize;
        for w in 0..20usize {
            let is_reuse = (w & 1) == 0;
            let trig_bit = usize::from(!is_reuse);
            let m_x = monitor_frozen_features(&base_d0, trig_bit, -2.0, 2.0, &mut rng);
            let exp = if is_reuse {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            };
            if meta.query_policy(&m_x, &[]) == Some(exp) {
                ok_pred += 1;
            }
        }
        let ok = ok_pred >= 18 && meta.meta_concepts() >= 1;
        pass_n += usize::from(ok);
        sum_acc += (ok_pred as f64) / 20.0;
        sum_fork_ev += meta.fork_evals();
        sum_meta_ev += meta.meta_evals();
    }
    let ok = pass_n >= 20;
    println!(
        "  S10-1a (dormant_trigger_rate, paired forks): {pass_n}/{N_SEEDS} (need >=20, mean_acc={:.3}, mean_fork_ev={}, mean_meta_ev={}) => {}",
        sum_acc / (N_SEEDS as f64),
        sum_fork_ev / (N_SEEDS as u64),
        sum_meta_ev / (N_SEEDS as u64),
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

struct OnlineSeedResult {
    s10_1b_ok: bool,
    pred_acc: f64,
    pred_flip: f64,
    s10_2_ok: bool,
    s_meta_all: usize,
    s_reuse_all: usize,
    s_expl_all: usize,
    s_rand_all: usize,
    s_meta_late: usize,
    s_best_late: usize,
    cps_meta_all: f64,
    best_cps_all: f64,
    cps_meta_late: f64,
    best_cps_late: f64,
    meta_evals_p1: u64,
    s10_3_ok: bool,
    rev_delta: u64,
    rev_acc: f64,
    old_acc: f64,
}

fn eval_online_seed(seed: u64) -> OnlineSeedResult {
    let mut rng = seed ^ 0x10a0;
    let base = build_populated_dormant_base(seed, &mut rng);
    let mut meta = MetaRegulator::new(5, 0, seed ^ 0x20a);
    let (mut s_m_all, mut s_r_all, mut s_e_all, mut s_5_all) = (0usize, 0, 0, 0);
    let (mut ev_m_all, mut ev_r_all, mut ev_e_all, mut ev_5_all) = (0u64, 0, 0, 0);
    let (mut s_m_late, mut s_r_late, mut s_e_late, mut s_5_late) = (0usize, 0, 0, 0);
    let (mut ev_m_late, mut ev_r_late, mut ev_e_late, mut ev_5_late) = (0u64, 0, 0, 0);

    for w in 0..560usize {
        let is_in_dist = (next_u32(&mut rng) & 1) == 0;
        let (lo, hi) = if is_in_dist {
            (-2.0, 2.0)
        } else {
            (-14.0, 14.0)
        };
        let ch = if is_in_dist { w % 4 } else { 4 };
        // Live first-order agent passively monitors 16 unlabeled trigger/idle pairs before choosing ThinkPolicy.
        let mut ag_m = base.clone();
        let m_x = warmup_self_monitors(&mut ag_m, 0, lo, hi, &mut rng);
        let mut ag_r = ag_m.clone();
        let mut ag_e = ag_m.clone();
        let mut ag_5 = ag_m.clone();

        let (pol_m, _) = meta.step_policy(&m_x, &[], 10, &mut rng);
        let pol_rand = ThinkPolicy::from_action((next_u32(&mut rng) & 1) as u16);

        let mut r_m = rng;
        let mut r_r = rng;
        let mut r_e = rng;
        let mut r_5 = rng;
        let (sm_self, mm, evm) = run_live_window(&mut ag_m, pol_m, ch, 0, lo, hi, 60, 32, &mut r_m);
        let (_, mr, evr) = run_live_window(
            &mut ag_r,
            ThinkPolicy::ReuseFirst,
            ch,
            0,
            lo,
            hi,
            60,
            32,
            &mut r_r,
        );
        let (_, me, eve) = run_live_window(
            &mut ag_e,
            ThinkPolicy::ExploreFirst,
            ch,
            0,
            lo,
            hi,
            60,
            32,
            &mut r_e,
        );
        let (_, m5, ev5) = run_live_window(&mut ag_5, pol_rand, ch, 0, lo, hi, 60, 32, &mut r_5);
        rng = r_m;

        meta.observe_outcome(&m_x, &[], pol_m, sm_self, evm, true);

        let (ok_m, ok_r, ok_e, ok_5) = (
            usize::from(mm < 0.05),
            usize::from(mr < 0.05),
            usize::from(me < 0.05),
            usize::from(m5 < 0.05),
        );
        s_m_all += ok_m;
        s_r_all += ok_r;
        s_e_all += ok_e;
        s_5_all += ok_5;
        ev_m_all += evm;
        ev_r_all += evr;
        ev_e_all += eve;
        ev_5_all += ev5;
        if w >= 400 {
            s_m_late += ok_m;
            s_r_late += ok_r;
            s_e_late += ok_e;
            s_5_late += ok_5;
            ev_m_late += evm;
            ev_r_late += evr;
            ev_e_late += eve;
            ev_5_late += ev5;
        }
    }

    // S10-1b: Frozen self-prediction on 30 paired (in-dist, shift) internal states
    let (mut pred_ok, mut pred_flip) = (0usize, 0usize);
    for _ in 0..30 {
        let f_a = monitor_frozen_features(&base, 0, -2.0, 2.0, &mut rng);
        let f_b = monitor_frozen_features(&base, 0, -14.0, 14.0, &mut rng);
        let pa = meta.query_policy(&f_a, &[]);
        let pb = meta.query_policy(&f_b, &[]);
        pred_ok += usize::from(pa == Some(ThinkPolicy::ReuseFirst));
        pred_ok += usize::from(pb == Some(ThinkPolicy::ExploreFirst));
        pred_flip += usize::from(pa.is_some() && pb.is_some() && pa != pb);
    }
    let meta_evals_p1 = meta.meta_evals();
    let s10_1b_ok = pred_ok >= 54 && pred_flip >= 27 && meta.meta_concepts() >= 1;

    let best_fixed_all = s_r_all.max(s_e_all).max(s_5_all);
    let best_fixed_late = s_r_late.max(s_e_late).max(s_5_late);
    let cps_meta_all = ((ev_m_all + meta_evals_p1) as f64) / (s_m_all.max(1) as f64);
    let best_cps_all = ((ev_r_all as f64) / (s_r_all.max(1) as f64))
        .min((ev_e_all as f64) / (s_e_all.max(1) as f64))
        .min((ev_5_all as f64) / (s_5_all.max(1) as f64));
    let cps_meta_late = ((ev_m_late + meta_evals_p1) as f64) / (s_m_late.max(1) as f64);
    let best_cps_late = ((ev_r_late as f64) / (s_r_late.max(1) as f64))
        .min((ev_e_late as f64) / (s_e_late.max(1) as f64))
        .min((ev_5_late as f64) / (s_5_late.max(1) as f64));
    let s10_2_ok = s_m_all >= best_fixed_all + 25
        && cps_meta_all < 0.90 * best_cps_all
        && s_m_late >= best_fixed_late + 20
        && cps_meta_late < 0.80 * best_cps_late;

    // S10-3: Mid-stream meta-law inversion (320 single-trajectory online windows, zero reset)
    let frozen_old = meta.clone();
    let rev_before = meta.meta_revocations();
    for w in 0..320usize {
        let is_in_dist = (next_u32(&mut rng) & 1) == 0;
        let (lo, hi) = if is_in_dist {
            (-2.0, 2.0)
        } else {
            (-14.0, 14.0)
        };
        let is_reuse = !is_in_dist;
        let ch = if is_reuse { w % 4 } else { 4 };
        let mut ag = base.clone();
        let m_x = warmup_self_monitors(&mut ag, 0, lo, hi, &mut rng);
        let (pol, _) = meta.step_policy(&m_x, &[], 15, &mut rng);
        let (solved, _, fo_ev) = run_live_window(&mut ag, pol, ch, 0, lo, hi, 60, 32, &mut rng);
        meta.observe_outcome(&m_x, &[], pol, solved, fo_ev, true);
    }
    let rev_delta = meta.meta_revocations().saturating_sub(rev_before);
    let (mut rev_ok_n, mut old_ok_n) = (0usize, 0usize);
    for _ in 0..30 {
        let f_in = monitor_frozen_features(&base, 0, -2.0, 2.0, &mut rng);
        let f_sh = monitor_frozen_features(&base, 0, -14.0, 14.0, &mut rng);
        rev_ok_n += usize::from(meta.query_policy(&f_in, &[]) == Some(ThinkPolicy::ExploreFirst));
        rev_ok_n += usize::from(meta.query_policy(&f_sh, &[]) == Some(ThinkPolicy::ReuseFirst));
        old_ok_n +=
            usize::from(frozen_old.query_policy(&f_in, &[]) == Some(ThinkPolicy::ExploreFirst));
        old_ok_n +=
            usize::from(frozen_old.query_policy(&f_sh, &[]) == Some(ThinkPolicy::ReuseFirst));
    }
    let s10_3_ok = rev_delta >= 1 && rev_ok_n >= 52 && old_ok_n <= 8;

    OnlineSeedResult {
        s10_1b_ok,
        pred_acc: (pred_ok as f64) / 60.0,
        pred_flip: (pred_flip as f64) / 30.0,
        s10_2_ok,
        s_meta_all: s_m_all,
        s_reuse_all: s_r_all,
        s_expl_all: s_e_all,
        s_rand_all: s_5_all,
        s_meta_late: s_m_late,
        s_best_late: best_fixed_late,
        cps_meta_all,
        best_cps_all,
        cps_meta_late,
        best_cps_late,
        meta_evals_p1,
        s10_3_ok,
        rev_delta,
        rev_acc: (rev_ok_n as f64) / 60.0,
        old_acc: (old_ok_n as f64) / 60.0,
    }
}

fn run_s10_1c_noise(seeds: &[u64]) -> bool {
    let (mut pass_50, mut pass_fail, mut sum_known_50) = (0usize, 0usize, 0usize);
    for &seed in seeds {
        let mut rng = seed ^ 0x30a;
        let base = build_populated_dormant_base(seed ^ 0x31, &mut rng);

        // 50/50 unpredictable meta-noise (360 windows > 2 * MIN_PROPOSE_BUF)
        let mut meta_wn = MetaRegulator::new(5, 0, seed ^ 0x30b);
        for w in 0..360usize {
            let is_in_dist = (next_u32(&mut rng) & 1) == 0;
            let (lo, hi) = if is_in_dist {
                (-2.0, 2.0)
            } else {
                (-14.0, 14.0)
            };
            let is_reuse = (next_u32(&mut rng) & 1) == 0;
            let ch = if is_reuse { w % 4 } else { 4 };
            let mut ag = base.clone();
            let m_x = warmup_self_monitors(&mut ag, 0, lo, hi, &mut rng);
            let (pol, _) = meta_wn.step_policy(&m_x, &[], 20, &mut rng);
            let (solved, _, fo_ev) = run_live_window(&mut ag, pol, ch, 0, lo, hi, 60, 32, &mut rng);
            meta_wn.observe_outcome(&m_x, &[], pol, solved, fo_ev, true);
        }
        let (mut flips, mut known) = (0usize, 0usize);
        for _ in 0..20 {
            let fa = monitor_frozen_features(&base, 0, -2.0, 2.0, &mut rng);
            let fb = monitor_frozen_features(&base, 0, -14.0, 14.0, &mut rng);
            let pa = meta_wn.query_policy(&fa, &[]);
            let pb = meta_wn.query_policy(&fb, &[]);
            known += usize::from(pa.is_some()) + usize::from(pb.is_some());
            flips += usize::from(pa != pb);
        }
        pass_50 +=
            usize::from(meta_wn.meta_concepts() == 0 && meta_wn.meta_modes() == 1 && flips == 0);
        sum_known_50 += known;

        // All-fail zero-signal control (160 windows at budget = 4 -> 0% solve under both policies)
        let mut meta_fail = MetaRegulator::new(5, 0, seed ^ 0x30c);
        for w in 0..160usize {
            let is_in_dist = (next_u32(&mut rng) & 1) == 0;
            let (lo, hi) = if is_in_dist {
                (-2.0, 2.0)
            } else {
                (-14.0, 14.0)
            };
            let ch = if is_in_dist { w % 4 } else { 4 };
            let mut ag = base.clone();
            let m_x = warmup_self_monitors(&mut ag, 0, lo, hi, &mut rng);
            let (pol, _) = meta_fail.step_policy(&m_x, &[], 20, &mut rng);
            let (solved, _, fo_ev) = run_live_window(&mut ag, pol, ch, 0, lo, hi, 60, 4, &mut rng);
            meta_fail.observe_outcome(&m_x, &[], pol, solved, fo_ev, true);
        }
        let mut fail_known = 0usize;
        for i in 0..20usize {
            let (lo, hi) = if (i & 1) == 0 {
                (-2.0, 2.0)
            } else {
                (-14.0, 14.0)
            };
            let m_x = monitor_frozen_features(&base, 0, lo, hi, &mut rng);
            if meta_fail.query_policy(&m_x, &[]).is_some() {
                fail_known += 1;
            }
        }
        pass_fail += usize::from(meta_fail.meta_concepts() == 0 && fail_known == 0);
    }
    let ok = pass_50 >= 22 && pass_fail == N_SEEDS;
    println!(
        "  S10-1c (meta-noise controls): coin50_no_ctx={pass_50}/{N_SEEDS} (need >=22, base_const_known={:.1}%) | all_fail_unknown={pass_fail}/{N_SEEDS} (need {N_SEEDS}/{N_SEEDS}) => {}",
        100.0 * (sum_known_50 as f64) / ((N_SEEDS * 40) as f64),
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub fn run_stage10() -> bool {
    println!("=== ISLA v2 Stage 10 Confirmatory Suite (24 unseen seeds 29700..=29723) ===");
    let seeds: Vec<u64> = (SEED_BASE..SEED_BASE + N_SEEDS as u64).collect();

    let ok_1a = run_s10_1a(&seeds);
    let results: Vec<OnlineSeedResult> = seeds.iter().map(|&s| eval_online_seed(s)).collect();

    let n = N_SEEDS as f64;
    let p_1b = results.iter().filter(|r| r.s10_1b_ok).count();
    let p_2 = results.iter().filter(|r| r.s10_2_ok).count();
    let p_3 = results.iter().filter(|r| r.s10_3_ok).count();
    let ok_1b = p_1b >= 22;
    let ok_2 = p_2 >= 21;
    let ok_3 = p_3 >= 21;

    println!(
        "  S10-1b (obs_shift_norm, single-trajectory zero-fork): {p_1b}/{N_SEEDS} (need >=22, mean_acc={:.3}, mean_flip={:.3}) => {}",
        results.iter().map(|r| r.pred_acc).sum::<f64>() / n,
        results.iter().map(|r| r.pred_flip).sum::<f64>() / n,
        if ok_1b { "PASS" } else { "FAIL" }
    );
    let ok_1c = run_s10_1c_noise(&seeds);
    let ok_1 = ok_1a && ok_1b && ok_1c;

    let mean_m_all = results.iter().map(|r| r.s_meta_all as f64).sum::<f64>() / n;
    let mean_r_all = results.iter().map(|r| r.s_reuse_all as f64).sum::<f64>() / n;
    let mean_e_all = results.iter().map(|r| r.s_expl_all as f64).sum::<f64>() / n;
    let mean_5_all = results.iter().map(|r| r.s_rand_all as f64).sum::<f64>() / n;
    let mean_m_late = results.iter().map(|r| r.s_meta_late as f64).sum::<f64>() / n;
    let mean_b_late = results.iter().map(|r| r.s_best_late as f64).sum::<f64>() / n;
    let mean_cps_m_all = results.iter().map(|r| r.cps_meta_all).sum::<f64>() / n;
    let mean_cps_b_all = results.iter().map(|r| r.best_cps_all).sum::<f64>() / n;
    let mean_cps_m_late = results.iter().map(|r| r.cps_meta_late).sum::<f64>() / n;
    let mean_cps_b_late = results.iter().map(|r| r.best_cps_late).sum::<f64>() / n;
    let mean_mev = results.iter().map(|r| r.meta_evals_p1 as f64).sum::<f64>() / n;

    println!(
        "  S10-2 RESULT: {p_2}/{N_SEEDS} (need >=21) | ALL(560): meta={mean_m_all:.1} vs (R={mean_r_all:.1}, E={mean_e_all:.1}, 50={mean_5_all:.1}), cps={mean_cps_m_all:.0} vs best={mean_cps_b_all:.0} ({:.3}x, mean_meta_ev={mean_mev:.0}) | LATE(160): meta={mean_m_late:.1} vs best={mean_b_late:.1}, cps={mean_cps_m_late:.0} vs best={mean_cps_b_late:.0} ({:.3}x) => {}",
        mean_cps_m_all / mean_cps_b_all,
        mean_cps_m_late / mean_cps_b_late,
        if ok_2 { "PASS" } else { "FAIL" }
    );
    let mean_rev = results.iter().map(|r| r.rev_delta as f64).sum::<f64>() / n;
    let mean_rev_acc = results.iter().map(|r| r.rev_acc).sum::<f64>() / n;
    let mean_old_acc = results.iter().map(|r| r.old_acc).sum::<f64>() / n;
    println!(
        "  S10-3 RESULT: {p_3}/{N_SEEDS} (need >=21) | mean_rev_delta={mean_rev:.2}, revised_acc={mean_rev_acc:.3} vs frozen_old_acc={mean_old_acc:.3} => {}",
        if ok_3 { "PASS" } else { "FAIL" }
    );
    let all = ok_1 && ok_2 && ok_3;
    println!(
        "STAGE 10 SUMMARY: S10-1={} S10-2={} S10-3={} => {}",
        if ok_1 { "PASS" } else { "FAIL" },
        if ok_2 { "PASS" } else { "FAIL" },
        if ok_3 { "PASS" } else { "FAIL" },
        if all { "ALL PASS" } else { "FAIL" }
    );
    all
}
