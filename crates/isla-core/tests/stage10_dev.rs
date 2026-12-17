//! Stage 10 development tests (strictly on disjoint dev seeds `8900..=8999`).
//! Confirmatory unseen seeds (`29700..=29723`) are never touched here.

use isla_core::expr::next_u32;
use isla_core::{MetaRegulator, RelationAgent, RelationConfig, ThinkPolicy};

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

/// Build a realistic first-order `RelationAgent` (`cont_dim = 5, disc_dim = 2`) purely via
/// legal online training on in-distribution inputs `U[-2, 2]`, populating `dormant = 12`
/// pure `Assign(Raw)` state nodes (`c0..c3` on `d1=0`, `d0=0`, and most-recently `d0=1`) and
/// `active = 4` (`c0..c3` on `d1=1`) while leaving `c4` completely novel.
/// Full Stage 9.1 recurrent + compound + constructive features are enabled on return.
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
    train_quad(&mut ag, [0, 0], [0, 1], rng); // d1=0
    train_quad(&mut ag, [0, 1], [1, 1], rng); // d0=0
    train_quad(&mut ag, [1, 0], [0, 0], rng); // d0=1 (freshest dormant!)
    train_quad(&mut ag, [0, 1], [0, 0], rng); // d1=1 (active; never fires on [1,0] or [0,0]!)
    // Re-enable full Stage 9.1 recurrent + compound + dormant-constructive machinery for deployment.
    ag.set_state_features(true, true, true);
    ag
}

/// Build a 2-discrete-bit first-order base (`cont_dim = 5, disc_dim = 2`) where ALL `8` dormant
/// nodes (`4` Accumulate + `4` Assign on `c0..c3`) strictly have `disc_idx = 0, polarity = 1`,
/// while `active` holds `4` Assign nodes on `d1 = 1` (with `enable_prev_state = false` during
/// base construction so `d1 = 1` is never evicted into dormant and background idle clutter
/// prevents any `polarity = 0` accumulator from promoting).
/// Thus `trig = [1, 0]` always gives `dormant_trigger_rate ~ 0.45` while `trig = [0, 1]`
/// strictly gives `dormant_trigger_rate = 0.00` on 100% of seeds.
fn build_trigger_isolated_dormant_base(seed: u64, rng: &mut u64) -> RelationAgent {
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
    train2(&mut ag, [1, 0], true, rng); // d0=1 Accumulate (4 nodes)
    train2(&mut ag, [1, 0], false, rng); // d0=1 Assign (4 nodes -> 4 Accumulate in dormant)
    train2(&mut ag, [0, 1], false, rng); // d1=1 Assign (active -> 8 dormant ALL on d0=1!)
    ag.set_state_features(true, true, true);
    ag
}

/// Measure strictly internal cognitive features via unlabeled passive monitoring (`step_frozen`)
/// on 16 trigger/idle cycles of the incoming stream (zero labels, zero model mutation).
fn monitor_internal_features(
    base: &RelationAgent,
    disc_dim: usize,
    trig_bit: usize,
    lo: f64,
    hi: f64,
    rng: &mut u64,
) -> [f64; 5] {
    let mut probe = base.clone();
    probe.reset_runtime();
    let mut trig = vec![0u8; disc_dim];
    trig[trig_bit] = 1;
    let idle = vec![0u8; disc_dim];
    for _ in 0..16 {
        let c1: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
        let _ = probe.step_frozen(&c1, &trig, None, None);
        let c2: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
        let _ = probe.step_frozen(&c2, &idle, None, None);
    }
    probe.internal_state_features().as_cont_vec()
}

/// Run one real first-order delayed-memory adaptation window (`episodes` episodes, 7 triggers
/// per episode so `Accumulate` has `R^2 = 1/7 < REL_GAIN`, target = last trigger's `target_dim`)
/// under `ThinkPolicy`. Returns `(self_observed_solved, normalized_frozen_mse, fo_evals)`.
#[allow(clippy::too_many_arguments)]
fn run_adaptation_window(
    base: &RelationAgent,
    disc_dim: usize,
    policy: ThinkPolicy,
    target_dim: usize,
    trig_bit: usize,
    lo: f64,
    hi: f64,
    episodes: usize,
    budget: usize,
    rng: &mut u64,
) -> (bool, f64, u64) {
    let mut ag = base.clone();
    let fork_seed = (u64::from(next_u32(rng)) << 32) | u64::from(next_u32(rng));
    ag.reseed_nom_rng(fork_seed);
    ag.set_verification_budget(budget, true);
    ag.set_think_policy(policy);
    let evals_before = ag.telemetry().shadow_evals_latch;
    let mut trig = vec![0u8; disc_dim];
    trig[trig_bit] = 1;
    let idle = vec![0u8; disc_dim];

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
    // Strictly internal self-observed outcome (no oracle): normalized live prequential error.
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

#[test]
fn stage10_s100_policy_tradeoff_physics_sanity_dev() {
    let mut rng = 8900u64;
    let base = build_populated_dormant_base(8900, &mut rng);
    let f_in = monitor_internal_features(&base, 2, 0, -2.0, 2.0, &mut rng);
    let f_sh = monitor_internal_features(&base, 2, 0, -14.0, 14.0, &mut rng);
    println!(
        "[S10-0 physics] base active={} dormant={} f_in={f_in:.3?} f_sh={f_sh:.3?}",
        base.latched_slots(),
        base.dormant_latches(),
    );
    for (label, lo, hi) in [("in-dist[-2,2]", -2.0, 2.0), ("shift[-14,14]", -14.0, 14.0)] {
        for (budget, win) in [(24usize, 56usize), (28, 56), (32, 60)] {
            let (mut r_reuse, mut r_expl, mut e_reuse, mut e_expl) = (0usize, 0, 0, 0);
            for i in 0..24usize {
                let dorm_ch = i % 4;
                let novel_ch = 4;
                let mut r1 = 8901u64 ^ (i as u64 * 17);
                let mut r2 = r1;
                let (sr1, mr1, _) = run_adaptation_window(
                    &base,
                    2,
                    ThinkPolicy::ReuseFirst,
                    dorm_ch,
                    0,
                    lo,
                    hi,
                    win,
                    budget,
                    &mut r1,
                );
                let (sr2, mr2, _) = run_adaptation_window(
                    &base,
                    2,
                    ThinkPolicy::ExploreFirst,
                    dorm_ch,
                    0,
                    lo,
                    hi,
                    win,
                    budget,
                    &mut r2,
                );
                r_reuse += usize::from(sr1 && mr1 < 0.05);
                r_expl += usize::from(sr2 && mr2 < 0.05);

                let mut e1 = 8902u64 ^ (i as u64 * 31);
                let mut e2 = e1;
                let (se1, me1, _) = run_adaptation_window(
                    &base,
                    2,
                    ThinkPolicy::ReuseFirst,
                    novel_ch,
                    0,
                    lo,
                    hi,
                    win,
                    budget,
                    &mut e1,
                );
                let (se2, me2, _) = run_adaptation_window(
                    &base,
                    2,
                    ThinkPolicy::ExploreFirst,
                    novel_ch,
                    0,
                    lo,
                    hi,
                    win,
                    budget,
                    &mut e2,
                );
                e_reuse += usize::from(se1 && me1 < 0.05);
                e_expl += usize::from(se2 && me2 < 0.05);
            }
            println!(
                "[S10-0 {label} b={budget} w={win}] ReuseTask: R={r_reuse}/24 vs E={r_expl}/24 | NovelTask: R={e_reuse}/24 vs E={e_expl}/24"
            );
        }
    }
    let mut r_iso = 8905u64;
    let base_d0 = build_trigger_isolated_dormant_base(8905, &mut r_iso);
    let fr = monitor_internal_features(&base_d0, 2, 0, -2.0, 2.0, &mut r_iso);
    let fn_ = monitor_internal_features(&base_d0, 2, 1, -2.0, 2.0, &mut r_iso);
    println!(
        "[S10-0 base_d0] dormant={} f_r={:.3} f_n={:.3} specs={:?}",
        base_d0.dormant_latches(),
        fr[3],
        fn_[3],
        base_d0.dormant_state_specs()
    );
    assert_eq!(base.dormant_latches(), 12);
    assert!(f_sh[4] - f_in[4] > 0.45);
}

#[test]
fn stage10_s101_s102_s103_pure_internal_dev() {
    let (mut p_pred_int, mut p_pred_shift, mut p_noise) = (0usize, 0usize, 0usize);
    let (mut p_reg_online, mut p_rev_ok) = (0usize, 0usize);
    let win = 60usize;
    let budget = 32usize;

    for seed in 8910..=8915u64 {
        let mut rng = seed ^ 0x10a0;
        let base = build_populated_dormant_base(seed, &mut rng);

        // 1. S10-1a: Purely internal `dormant_trigger_rate` (`disc_dim = 2`, all dormant strictly `d0=1`).
        {
            let mut r_int = seed ^ 0x101b;
            let base_d0 = build_trigger_isolated_dormant_base(seed ^ 1, &mut r_int);
            let mut meta_int = MetaRegulator::new(5, 0, seed ^ 0x11b);
            let (mut wr, mut we) = (0usize, 0usize);
            for w in 0..340usize {
                let is_reuse = (next_u32(&mut r_int) & 1) == 0;
                let trig_bit = usize::from(!is_reuse);
                let ch = if is_reuse { w % 4 } else { 4 };
                let m_x = monitor_internal_features(&base_d0, 2, trig_bit, -2.0, 2.0, &mut r_int);
                let mut r_f1 = r_int;
                let mut r_f2 = r_int;
                let (_, lr, evr) = run_adaptation_window(
                    &base_d0,
                    2,
                    ThinkPolicy::ReuseFirst,
                    ch,
                    trig_bit,
                    -2.0,
                    2.0,
                    64,
                    22,
                    &mut r_f1,
                );
                let (_, le, eve) = run_adaptation_window(
                    &base_d0,
                    2,
                    ThinkPolicy::ExploreFirst,
                    ch,
                    trig_bit,
                    -2.0,
                    2.0,
                    64,
                    22,
                    &mut r_f2,
                );
                r_int = r_f1;
                if let Some(win_pol) =
                    meta_int.observe_paired_fork(&m_x, &[], lr, le, evr + eve, 0.20, true)
                {
                    if win_pol == ThinkPolicy::ReuseFirst {
                        wr += 1;
                    } else {
                        we += 1;
                    }
                }
            }
            let mut ok_pred = 0usize;
            for w in 0..20usize {
                let is_reuse = (w & 1) == 0;
                let trig_bit = usize::from(!is_reuse);
                let m_x = monitor_internal_features(&base_d0, 2, trig_bit, -2.0, 2.0, &mut r_int);
                let exp = if is_reuse {
                    ThinkPolicy::ReuseFirst
                } else {
                    ThinkPolicy::ExploreFirst
                };
                if meta_int.query_policy(&m_x, &[]) == Some(exp) {
                    ok_pred += 1;
                }
            }
            p_pred_int += usize::from(ok_pred >= 18);
            println!(
                "  [S10-1a {seed}] dormant={} f_r={:.3?} f_n={:.3?} wr={wr} we={we} m_ev={} pred_int={ok_pred}/20 concepts={}",
                base_d0.dormant_latches(),
                monitor_internal_features(&base_d0, 2, 0, -2.0, 2.0, &mut r_int),
                monitor_internal_features(&base_d0, 2, 1, -2.0, 2.0, &mut r_int),
                meta_int.meta_evals(),
                meta_int.meta_concepts(),
            );
        }

        // 2. S10-1b + S10-2 (COLD-START FULL ONLINE SINGLE-TRAJECTORY!) + S10-3 (INVERSION):
        //    Strictly ZERO external regime cues: MetaRegulator receives ONLY `InternalStateFeatures::as_cont_vec()`!
        let mut meta = MetaRegulator::new(5, 0, seed ^ 0x20a);
        let (mut s_meta_all, mut s_reuse_all, mut s_expl_all, mut s_rand_all) = (0usize, 0, 0, 0);
        let (mut ev_meta_fo_all, mut ev_reuse_all, mut ev_expl_all, mut ev_rand_all) =
            (0u64, 0u64, 0u64, 0u64);
        let (mut s_meta_late, mut s_reuse_late, mut s_expl_late, mut s_rand_late) =
            (0usize, 0, 0, 0);
        let (mut ev_meta_fo_late, mut ev_reuse_late, mut ev_expl_late, mut ev_rand_late) =
            (0u64, 0u64, 0u64, 0u64);

        for w in 0..560usize {
            let is_in_dist = (next_u32(&mut rng) & 1) == 0;
            let (lo, hi) = if is_in_dist {
                (-2.0, 2.0)
            } else {
                (-14.0, 14.0)
            };
            let is_reuse = is_in_dist;
            let ch = if is_reuse { w % 4 } else { 4 };
            let m_x = monitor_internal_features(&base, 2, 0, lo, hi, &mut rng);

            let (pol_m, _) = meta.step_policy(&m_x, &[], 10, &mut rng);
            let pol_rand = ThinkPolicy::from_action((next_u32(&mut rng) & 1) as u16);

            let mut r_m = rng;
            let mut r_r = rng;
            let mut r_e = rng;
            let mut r_5 = rng;
            let (sm_self, mm, evm) =
                run_adaptation_window(&base, 2, pol_m, ch, 0, lo, hi, win, budget, &mut r_m);
            let (_, mr, evr) = run_adaptation_window(
                &base,
                2,
                ThinkPolicy::ReuseFirst,
                ch,
                0,
                lo,
                hi,
                win,
                budget,
                &mut r_r,
            );
            let (_, me, eve) = run_adaptation_window(
                &base,
                2,
                ThinkPolicy::ExploreFirst,
                ch,
                0,
                lo,
                hi,
                win,
                budget,
                &mut r_e,
            );
            let (_, m5, ev5) =
                run_adaptation_window(&base, 2, pol_rand, ch, 0, lo, hi, win, budget, &mut r_5);
            rng = r_m;

            meta.observe_outcome(&m_x, &[], pol_m, sm_self, evm, true);

            let ok_m = usize::from(mm < 0.05);
            let ok_r = usize::from(mr < 0.05);
            let ok_e = usize::from(me < 0.05);
            let ok_5 = usize::from(m5 < 0.05);
            s_meta_all += ok_m;
            s_reuse_all += ok_r;
            s_expl_all += ok_e;
            s_rand_all += ok_5;
            ev_meta_fo_all += evm;
            ev_reuse_all += evr;
            ev_expl_all += eve;
            ev_rand_all += ev5;
            if w >= 400 {
                s_meta_late += ok_m;
                s_reuse_late += ok_r;
                s_expl_late += ok_e;
                s_rand_late += ok_5;
                ev_meta_fo_late += evm;
                ev_reuse_late += evr;
                ev_expl_late += eve;
                ev_rand_late += ev5;
            }
        }

        // S10-1b: Frozen self-prediction purely from InternalStateFeatures
        let (mut pred_ok, mut pred_flip) = (0usize, 0usize);
        for _ in 0..30 {
            let f_a = monitor_internal_features(&base, 2, 0, -2.0, 2.0, &mut rng);
            let f_b = monitor_internal_features(&base, 2, 0, -14.0, 14.0, &mut rng);
            let pa = meta.query_policy(&f_a, &[]);
            let pb = meta.query_policy(&f_b, &[]);
            pred_ok += usize::from(pa == Some(ThinkPolicy::ReuseFirst));
            pred_ok += usize::from(pb == Some(ThinkPolicy::ExploreFirst));
            pred_flip += usize::from(pa.is_some() && pb.is_some() && pa != pb);
        }
        p_pred_shift += usize::from(pred_ok >= 54 && pred_flip >= 27);

        let tot_meta_all = ev_meta_fo_all + meta.meta_evals();
        let best_fixed_all = s_reuse_all.max(s_expl_all).max(s_rand_all);
        let cps_meta_all = (tot_meta_all as f64) / (s_meta_all.max(1) as f64);
        let best_cps_all = ((ev_reuse_all as f64) / (s_reuse_all.max(1) as f64))
            .min((ev_expl_all as f64) / (s_expl_all.max(1) as f64))
            .min((ev_rand_all as f64) / (s_rand_all.max(1) as f64));
        let best_fixed_late = s_reuse_late.max(s_expl_late).max(s_rand_late);
        let cps_meta_late =
            ((ev_meta_fo_late + meta.meta_evals()) as f64) / (s_meta_late.max(1) as f64);
        let best_cps_late = ((ev_reuse_late as f64) / (s_reuse_late.max(1) as f64))
            .min((ev_expl_late as f64) / (s_expl_late.max(1) as f64))
            .min((ev_rand_late as f64) / (s_rand_late.max(1) as f64));
        let reg_ok = s_meta_all >= best_fixed_all + 25
            && cps_meta_all < 0.90 * best_cps_all
            && s_meta_late >= best_fixed_late + 20
            && cps_meta_late < 0.80 * best_cps_late;
        p_reg_online += usize::from(reg_ok);

        // S10-3: Autonomous Self-Revision when meta-law INVERTED mid-stream!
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
            let m_x = monitor_internal_features(&base, 2, 0, lo, hi, &mut rng);
            let (pol, _) = meta.step_policy(&m_x, &[], 15, &mut rng);
            let (solved, _, fo_ev) =
                run_adaptation_window(&base, 2, pol, ch, 0, lo, hi, win, budget, &mut rng);
            meta.observe_outcome(&m_x, &[], pol, solved, fo_ev, true);
        }
        let rev_delta = meta.meta_revocations().saturating_sub(rev_before);
        let (mut rev_ok_n, mut old_ok_n) = (0usize, 0usize);
        for _ in 0..30 {
            let f_in = monitor_internal_features(&base, 2, 0, -2.0, 2.0, &mut rng);
            let f_sh = monitor_internal_features(&base, 2, 0, -14.0, 14.0, &mut rng);
            rev_ok_n +=
                usize::from(meta.query_policy(&f_in, &[]) == Some(ThinkPolicy::ExploreFirst));
            rev_ok_n += usize::from(meta.query_policy(&f_sh, &[]) == Some(ThinkPolicy::ReuseFirst));
            old_ok_n +=
                usize::from(frozen_old.query_policy(&f_in, &[]) == Some(ThinkPolicy::ExploreFirst));
            old_ok_n +=
                usize::from(frozen_old.query_policy(&f_sh, &[]) == Some(ThinkPolicy::ReuseFirst));
        }
        p_rev_ok += usize::from(rev_delta >= 1 && rev_ok_n >= 52 && old_ok_n <= 8);

        // S10-1c: Unpredictable meta-noise negative control (360 windows > 2*MIN_PROPOSE_BUF)
        let mut meta_wn = MetaRegulator::new(5, 0, seed ^ 0x30a);
        for w in 0..360usize {
            let is_in_dist = (next_u32(&mut rng) & 1) == 0;
            let (lo, hi) = if is_in_dist {
                (-2.0, 2.0)
            } else {
                (-14.0, 14.0)
            };
            let is_reuse = (next_u32(&mut rng) & 1) == 0;
            let ch = if is_reuse { w % 4 } else { 4 };
            let m_x = monitor_internal_features(&base, 2, 0, lo, hi, &mut rng);
            let (pol, _) = meta_wn.step_policy(&m_x, &[], 20, &mut rng);
            let (solved, _, fo_ev) =
                run_adaptation_window(&base, 2, pol, ch, 0, lo, hi, win, budget, &mut rng);
            meta_wn.observe_outcome(&m_x, &[], pol, solved, fo_ev, true);
        }
        let (mut wn_known, mut wn_flips) = (0usize, 0usize);
        for _ in 0..20usize {
            let f_a = monitor_internal_features(&base, 2, 0, -2.0, 2.0, &mut rng);
            let f_b = monitor_internal_features(&base, 2, 0, -14.0, 14.0, &mut rng);
            let pa = meta_wn.query_policy(&f_a, &[]);
            let pb = meta_wn.query_policy(&f_b, &[]);
            wn_known += usize::from(pa.is_some()) + usize::from(pb.is_some());
            wn_flips += usize::from(pa != pb);
        }
        p_noise +=
            usize::from(meta_wn.meta_concepts() == 0 && meta_wn.meta_modes() == 1 && wn_flips == 0);

        println!(
            "  [S10 dev {seed}] pred_sh={pred_ok}/60(flip={pred_flip}/30,c={}) | ALL: M={s_meta_all}/560(cps={cps_meta_all:.0},m_ev={}) vs (R:{s_reuse_all},E:{s_expl_all},50:{s_rand_all},best={best_cps_all:.0}) | LATE: M={s_meta_late}/160 vs (R:{s_reuse_late},E:{s_expl_late},50:{s_rand_late}) | rev: d={rev_delta} new={rev_ok_n}/60 vs old={old_ok_n}/60 | wn_c={} wn_flip={wn_flips}/20 wn_k={wn_known}/40",
            meta.meta_concepts(),
            meta.meta_evals(),
            meta_wn.meta_concepts(),
        );
    }
    println!(
        "[S10 dev SUMMARY] pred_int={p_pred_int}/6 pred_shift={p_pred_shift}/6 reg_online={p_reg_online}/6 rev={p_rev_ok}/6 noise={p_noise}/6"
    );
    assert!(
        p_pred_int >= 5 && p_pred_shift >= 5 && p_reg_online >= 5 && p_rev_ok >= 5 && p_noise == 6
    );
}
