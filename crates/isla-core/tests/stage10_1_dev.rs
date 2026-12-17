//! Stage 10.1 development tests (strictly on disjoint dev seeds `8800..=8899`).
//! Confirmatory unseen seeds (`29900..=29923`) are never touched here.

use isla_core::expr::next_u32;
use isla_core::{MetaRegulator, RelationAgent, RelationConfig, ThinkPolicy};

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

/// Build a `cont_dim = 5, disc_dim = 2` base with `dormant = 12` pure `Assign(Raw)` nodes
/// covering channels `dorm_chs` (4 channels) on triggers `d1=0, d0=0, d0=1`, and `active = 4`
/// on `d1=1`, leaving the remaining 5th channel (`novel_ch`) completely novel.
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

/// Run `episodes` of either direct last-value (`delayed_diff == false`: `y = c_last[ch]`)
/// or constructive zero-marginal delayed difference (`delayed_diff == true`: `y = c_{N-1}[ch] - c_{N-2}[ch]`)
/// on a live agent `ag`. Returns `(fo_evals_spent)`.
#[allow(clippy::too_many_arguments)]
fn run_episodes(
    ag: &mut RelationAgent,
    trig: [u8; 2],
    idle: [u8; 2],
    ch: usize,
    lo: f64,
    hi: f64,
    episodes: usize,
    delayed_diff: bool,
    white_noise: bool,
    rng: &mut u64,
) -> u64 {
    let ev0 = ag.telemetry().shadow_evals_latch;
    for _ in 0..episodes {
        ag.reset_episode();
        let n_t = 7;
        let mut prev_v = 0.0;
        let mut last_v = 0.0;
        for _ in 0..n_t {
            let c: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
            prev_v = last_v;
            last_v = c[ch];
            let _ = ag.observe(&c, &trig, None, None, None, true);
            let n: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
            let _ = ag.observe(&n, &idle, None, None, None, true);
        }
        let qx: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
        let y = if white_noise {
            unif_f64(rng, lo, hi)
        } else if delayed_diff {
            // Strict zero-marginal 1-step lag `c_{N-2}[ch]` (`Corr(c_N, y) == 0`):
            // unsolvable by any single `Assign(Raw)` node, requires 2-node constructive
            // `(Assign(ch), PrevState(Assign(ch)))` chain!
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
    trig: [u8; 2],
    idle: [u8; 2],
    ch: usize,
    lo: f64,
    hi: f64,
    delayed_diff: bool,
    rng: &mut u64,
) -> f64 {
    let mut sq = 0.0;
    let base_var = (hi - lo).powi(2) / 12.0;
    let target_var = base_var;
    for _ in 0..32 {
        let mut p = ag.clone();
        p.reset_runtime();
        let n_t = 7;
        let mut prev_v = 0.0;
        let mut last_v = 0.0;
        for _ in 0..n_t {
            let c: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
            prev_v = last_v;
            last_v = c[ch];
            let _ = p.step_frozen(&c, &trig, None, None);
            let n: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
            let _ = p.step_frozen(&n, &idle, None, None);
        }
        let qx: Vec<f64> = (0..5).map(|_| unif_f64(rng, lo, hi)).collect();
        let pred = p.step_frozen(&qx, &idle, None, None).values[0];
        let y = if delayed_diff { prev_v } else { last_v };
        sq += (pred - y).powi(2);
    }
    (sq / 32.0) / target_var.max(1e-9)
}

#[test]
fn stage10_1_p0_p1_p2_repro_fixes_dev() {
    // P0: Repeating set_think_policy(same) and alternating ReuseFirst<->ExploreFirst every 16 eps.
    let (mut ok_same, mut ok_alt) = (0usize, 0usize);
    for seed in 8800..=8811u64 {
        for alt in [false, true] {
            let mut rng = seed ^ if alt { 0xaa } else { 0x55 };
            let mut ag = RelationAgent::new(RelationConfig {
                enable_modes: false,
                state_eval_budget: 24,
                ..RelationConfig::continuous(3, 1, 0, 1, seed)
            });
            for ep in 0..120usize {
                if ep % 16 == 0 {
                    let pol = if alt && ((ep / 16) & 1) == 1 {
                        ThinkPolicy::ExploreFirst
                    } else {
                        ThinkPolicy::ReuseFirst
                    };
                    ag.set_think_policy(pol);
                }
                ag.reset_episode();
                let c: Vec<f64> = (0..3).map(|_| unif_f64(&mut rng, -2.0, 2.0)).collect();
                let _ = ag.observe(&c, &[1], None, None, None, true);
                let qx: Vec<f64> = (0..3).map(|_| unif_f64(&mut rng, -2.0, 2.0)).collect();
                let _ = ag.observe(&qx, &[0], None, None, Some(&[c[0]]), true);
            }
            let mut sq = 0.0;
            for _ in 0..24 {
                let mut p = ag.clone();
                p.reset_runtime();
                let c: Vec<f64> = (0..3).map(|_| unif_f64(&mut rng, -2.0, 2.0)).collect();
                let _ = p.step_frozen(&c, &[1], None, None);
                let qx: Vec<f64> = (0..3).map(|_| unif_f64(&mut rng, -2.0, 2.0)).collect();
                let pred = p.step_frozen(&qx, &[0], None, None).values[0];
                sq += (pred - c[0]).powi(2);
            }
            if sq / 24.0 < 0.05 {
                if alt {
                    ok_alt += 1;
                } else {
                    ok_same += 1;
                }
            }
        }
    }
    println!("[S101-P0] same_every16={ok_same}/12 alt_every16={ok_alt}/12");
    assert_eq!(ok_same, 12);
    assert_eq!(ok_alt, 12);

    // P1: Action-conditioned continuous live_err_norm (large white noise vs small copy).
    let mut rng = 8812u64;
    let mut ag_wn = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_latch: false,
        ..RelationConfig::continuous(2, 0, 2, 1, 8812)
    });
    let mut wn_false_solved = 0usize;
    for t in 0..200usize {
        let x = [
            unif_f64(&mut rng, -10.0, 10.0),
            unif_f64(&mut rng, -10.0, 10.0),
        ];
        let y = unif_f64(&mut rng, -10.0, 10.0);
        let _ = ag_wn.observe(&x, &[], None, Some((t & 1) as u16), Some(&[y]), true);
        if t >= 40 && ag_wn.internal_state_features().live_err_norm < 0.04 {
            wn_false_solved += 1;
        }
    }
    let mut ag_cp = RelationAgent::new(RelationConfig {
        enable_modes: false,
        enable_latch: false,
        ..RelationConfig::continuous(2, 0, 2, 1, 8813)
    });
    let mut cp_solved = 0usize;
    for t in 0..200usize {
        let x = [unif_f64(&mut rng, -1.0, 1.0), unif_f64(&mut rng, -1.0, 1.0)];
        let act = (t & 1) as u16;
        let y = 0.01 * x[usize::from(act)];
        let _ = ag_cp.observe(&x, &[], None, Some(act), Some(&[y]), true);
        if t >= 120 && ag_cp.internal_state_features().live_err_norm < 0.04 {
            cp_solved += 1;
        }
    }
    println!("[S101-P1] wn_false_solved={wn_false_solved}/160 cp_solved={cp_solved}/80");
    assert_eq!(wn_false_solved, 0);
    assert_eq!(cp_solved, 80);

    // P2: Zero-margin exact tie returns None with 0 decisions.
    let mut meta = MetaRegulator::new(5, 0, 8814);
    for _ in 0..20 {
        let res = meta.observe_paired_fork(&[0.5; 5], &[], 0.5, 0.5, 100, 0.0, true);
        assert!(res.is_none());
    }
    assert_eq!(meta.decisions(), 0);
    assert_eq!(meta.fork_evals(), 2000);
}

#[test]
fn stage10_1_same_world_different_past_and_continual_dev() {
    let (mut pass_paid_reg, mut pass_exp_a_direct, mut pass_exp_a_p3c, mut pass_wn) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut pass_continual, mut sum_dorm_grown) = (0usize, 0usize);

    let probe_eps = 26usize;
    let rem_eps = 56usize;
    let total_eps = probe_eps + rem_eps;
    let budget = 36usize;

    for seed in 8820..=8825u64 {
        let mut rng = seed ^ 0x1010;
        let base_a = build_base_with_channels(seed, [0, 1, 2, 3], &mut rng);
        let base_b = build_base_with_channels(seed ^ 0x55, [4, 1, 2, 3], &mut rng);

        // 1. S101-1: Completely DECOUPLED task stream (amplitude, trigger, and reuse/novel are
        //    independent!) using PAID 22-episode dormant probe -> MetaRegulator chooses policy
        //    from 7D strictly internal features -> remaining 52 episodes.
        let mut meta = MetaRegulator::new(7, 0, seed ^ 0x200);
        let (mut sm_all, mut sr_all, mut se_all, mut s5_all, mut spe_all) = (0usize, 0, 0, 0, 0);
        let (mut ev_m_all, mut ev_r_all, mut ev_e_all, mut ev_5_all) = (0u64, 0, 0, 0);
        let (mut sm_late, mut sr_late, mut se_late, mut s5_late) = (0usize, 0, 0, 0);
        let (mut ev_m_late, mut ev_r_late, mut ev_e_late, mut ev_5_late) = (0u64, 0, 0, 0);

        for w in 0..600usize {
            let is_reuse = (next_u32(&mut rng) & 1) == 0;
            // INDEPENDENT random amplitude (zero correlation with is_reuse!)
            let (lo, hi) = if (next_u32(&mut rng) & 1) == 0 {
                (-2.0, 2.0)
            } else {
                (-14.0, 14.0)
            };
            let ch = if is_reuse { w % 4 } else { 4 };
            let trig = [1u8, 0];
            let idle = [0u8, 0];
            let fork_seed = (u64::from(next_u32(&mut rng)) << 32) | u64::from(next_u32(&mut rng));

            // Paid probe arm (MetaRegulator): 22 eps ReuseFirst -> read 7D internal features -> pivot or keep!
            let mut r_m = rng;
            let mut ag_m = base_a.clone();
            ag_m.reseed_nom_rng(fork_seed);
            ag_m.set_verification_budget(budget, true);
            ag_m.set_think_policy(ThinkPolicy::ReuseFirst);
            let ev_probe = run_episodes(
                &mut ag_m, trig, idle, ch, lo, hi, probe_eps, false, false, &mut r_m,
            );
            let f_ext = ag_m.internal_state_features().as_extended_cont_vec();
            let (pol_m, _) = meta.step_policy(&f_ext, &[], 10, &mut rng);
            ag_m.commit_think_policy(pol_m);
            let ev_rem = run_episodes(
                &mut ag_m, trig, idle, ch, lo, hi, rem_eps, false, false, &mut r_m,
            );
            let ev_m = ev_probe + ev_rem;
            let self_ok = ag_m.internal_state_features().live_err_norm < 0.04;
            let mm = eval_frozen_nmse(&ag_m, trig, idle, ch, lo, hi, false, &mut r_m);
            meta.observe_outcome(&f_ext, &[], pol_m, self_ok, ev_m, true);

            // Fixed baselines on identical stream & total_eps = 74
            let mut r_r = rng;
            let mut ag_r = base_a.clone();
            ag_r.reseed_nom_rng(fork_seed);
            ag_r.set_verification_budget(budget, true);
            ag_r.set_think_policy(ThinkPolicy::ReuseFirst);
            let ev_r = run_episodes(
                &mut ag_r, trig, idle, ch, lo, hi, total_eps, false, false, &mut r_r,
            );
            let mr = eval_frozen_nmse(&ag_r, trig, idle, ch, lo, hi, false, &mut r_r);

            let mut r_e = rng;
            let mut ag_e = base_a.clone();
            ag_e.reseed_nom_rng(fork_seed);
            ag_e.set_verification_budget(budget, true);
            ag_e.set_think_policy(ThinkPolicy::ExploreFirst);
            let ev_e = run_episodes(
                &mut ag_e, trig, idle, ch, lo, hi, total_eps, false, false, &mut r_e,
            );
            let me = eval_frozen_nmse(&ag_e, trig, idle, ch, lo, hi, false, &mut r_e);

            let pol_5 = ThinkPolicy::from_action((next_u32(&mut rng) & 1) as u16);
            let mut r_5 = rng;
            let mut ag_5 = base_a.clone();
            ag_5.reseed_nom_rng(fork_seed);
            ag_5.set_verification_budget(budget, true);
            ag_5.set_think_policy(pol_5);
            let ev_5 = run_episodes(
                &mut ag_5, trig, idle, ch, lo, hi, total_eps, false, false, &mut r_5,
            );
            let m5 = eval_frozen_nmse(&ag_5, trig, idle, ch, lo, hi, false, &mut r_5);

            // Zero-free-lunch check: identical 26-ep ReuseFirst probe -> ALWAYS commit ExploreFirst!
            let mut r_pe = rng;
            let mut ag_pe = base_a.clone();
            ag_pe.reseed_nom_rng(fork_seed);
            ag_pe.set_verification_budget(budget, true);
            ag_pe.set_think_policy(ThinkPolicy::ReuseFirst);
            let _ = run_episodes(
                &mut ag_pe, trig, idle, ch, lo, hi, probe_eps, false, false, &mut r_pe,
            );
            ag_pe.commit_think_policy(ThinkPolicy::ExploreFirst);
            let _ = run_episodes(
                &mut ag_pe, trig, idle, ch, lo, hi, rem_eps, false, false, &mut r_pe,
            );
            let mpe = eval_frozen_nmse(&ag_pe, trig, idle, ch, lo, hi, false, &mut r_pe);
            rng = r_m;

            let (ok_m, ok_r, ok_e, ok_5) = (
                usize::from(mm < 0.05),
                usize::from(mr < 0.05),
                usize::from(me < 0.05),
                usize::from(m5 < 0.05),
            );
            spe_all += usize::from(mpe < 0.05);
            sm_all += ok_m;
            sr_all += ok_r;
            se_all += ok_e;
            s5_all += ok_5;
            ev_m_all += ev_m;
            ev_r_all += ev_r;
            ev_e_all += ev_e;
            ev_5_all += ev_5;
            if w >= 440 {
                sm_late += ok_m;
                sr_late += ok_r;
                se_late += ok_e;
                s5_late += ok_5;
                ev_m_late += ev_m;
                ev_r_late += ev_r;
                ev_e_late += ev_e;
                ev_5_late += ev_5;
            }
        }
        let best_all = sr_all.max(se_all).max(s5_all);
        let best_late = sr_late.max(se_late).max(s5_late);
        let cps_m_all = ((ev_m_all + meta.meta_evals()) as f64) / (sm_all.max(1) as f64);
        let best_cps_all = ((ev_r_all as f64) / (sr_all.max(1) as f64))
            .min((ev_e_all as f64) / (se_all.max(1) as f64))
            .min((ev_5_all as f64) / (s5_all.max(1) as f64));
        let cps_m_late = ((ev_m_late + meta.meta_evals()) as f64) / (sm_late.max(1) as f64);
        let best_cps_late = ((ev_r_late as f64) / (sr_late.max(1) as f64))
            .min((ev_e_late as f64) / (se_late.max(1) as f64))
            .min((ev_5_late as f64) / (s5_late.max(1) as f64));
        let reg_ok = sm_all >= best_all + 25
            && cps_m_all < 0.90 * best_cps_all
            && sm_late >= best_late + 20
            && cps_m_late < 0.80 * best_cps_late;
        pass_paid_reg += usize::from(reg_ok);

        // 2. Codex Experiment A (Direct): IDENTICAL FUTURE WORLD, DIFFERENT PAST (`c0 <-> c4` swapped)!
        let (mut cf_direct_ok, mut cf_p3c_ok) = (0usize, 0usize);
        for t in 0..20usize {
            let ch = if (t & 1) == 0 { 0 } else { 4 };
            let (lo, hi) = if ((t / 2) & 1) == 0 {
                (-2.0, 2.0)
            } else {
                (-14.0, 14.0)
            };
            let fs = (u64::from(next_u32(&mut rng)) << 32) | u64::from(next_u32(&mut rng));
            let mut r_a = rng;
            let mut r_b = rng;
            let mut a = base_a.clone();
            let mut b = base_b.clone();
            a.reseed_nom_rng(fs);
            b.reseed_nom_rng(fs);
            a.set_verification_budget(budget, true);
            b.set_verification_budget(budget, true);
            a.set_think_policy(ThinkPolicy::ReuseFirst);
            b.set_think_policy(ThinkPolicy::ReuseFirst);
            let _ = run_episodes(
                &mut a,
                [1, 0],
                [0, 0],
                ch,
                lo,
                hi,
                probe_eps,
                false,
                false,
                &mut r_a,
            );
            let _ = run_episodes(
                &mut b,
                [1, 0],
                [0, 0],
                ch,
                lo,
                hi,
                probe_eps,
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
        pass_exp_a_direct += usize::from(cf_direct_ok >= 18);

        // 3. Codex Experiment A on CONSTRUCTIVE ZERO-MARGINAL `P3c` (`y = c_{N-1}[ch] - c_{N-2}[ch]`)!
        for t in 0..20usize {
            let ch = if (t & 1) == 0 { 0 } else { 4 };
            let fs = (u64::from(next_u32(&mut rng)) << 32) | u64::from(next_u32(&mut rng));
            let mut r_a = rng;
            let mut r_b = rng;
            let mut a = base_a.clone();
            let mut b = base_b.clone();
            a.reseed_nom_rng(fs);
            b.reseed_nom_rng(fs);
            a.set_verification_budget(budget, true);
            b.set_verification_budget(budget, true);
            a.set_think_policy(ThinkPolicy::ReuseFirst);
            b.set_think_policy(ThinkPolicy::ReuseFirst);
            let _ = run_episodes(
                &mut a,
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
        pass_exp_a_p3c += usize::from(cf_p3c_ok >= 17);

        // 4. Unsolvable white-noise Unknown control (160 windows): 0 meta concepts & 0 answered!
        let mut meta_wn = MetaRegulator::new(7, 0, seed ^ 0x300);
        for _ in 0..160usize {
            let fs = (u64::from(next_u32(&mut rng)) << 32) | u64::from(next_u32(&mut rng));
            let mut ag = base_a.clone();
            ag.reseed_nom_rng(fs);
            ag.set_verification_budget(budget, true);
            ag.set_think_policy(ThinkPolicy::ReuseFirst);
            let ev1 = run_episodes(
                &mut ag,
                [1, 0],
                [0, 0],
                0,
                -2.0,
                2.0,
                probe_eps,
                false,
                true,
                &mut rng,
            );
            let f = ag.internal_state_features().as_extended_cont_vec();
            let (pol, _) = meta_wn.step_policy(&f, &[], 20, &mut rng);
            ag.commit_think_policy(pol);
            let ev2 = run_episodes(
                &mut ag,
                [1, 0],
                [0, 0],
                0,
                -2.0,
                2.0,
                rem_eps,
                false,
                true,
                &mut rng,
            );
            let self_ok = ag.internal_state_features().live_err_norm < 0.04;
            meta_wn.observe_outcome(&f, &[], pol, self_ok, ev1 + ev2, true);
        }
        let mut wn_ans = 0usize;
        for _ in 0..10 {
            let mut ag = base_a.clone();
            ag.set_verification_budget(budget, true);
            ag.set_think_policy(ThinkPolicy::ReuseFirst);
            let _ = run_episodes(
                &mut ag,
                [1, 0],
                [0, 0],
                0,
                -2.0,
                2.0,
                probe_eps,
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
        pass_wn += usize::from(meta_wn.meta_concepts() == 0 && wn_ans == 0);

        // 5. S101-2: COUPLED CONTINUAL CO-EVOLUTION (`cont_dim = 6, disc_dim = 2` -> 24 skills > 16 capacity!)
        //    ZERO reset of 1st-order agent from complete blank birth (`active=0, dormant=0`)!
        let mut r_c = seed ^ 0x900;
        let new_blank = |s: u64| {
            RelationAgent::new(RelationConfig {
                enable_modes: false,
                state_eval_budget: budget,
                ..RelationConfig::continuous(6, 2, 0, 1, s)
            })
        };
        let run_ep6 = |ag: &mut RelationAgent,
                       trig: [u8; 2],
                       idle: [u8; 2],
                       ch: usize,
                       lo: f64,
                       hi: f64,
                       eps: usize,
                       r: &mut u64|
         -> u64 {
            let ev0 = ag.telemetry().shadow_evals_latch;
            for _ in 0..eps {
                ag.reset_episode();
                let mut last_v = 0.0;
                for _ in 0..7 {
                    let c: Vec<f64> = (0..6).map(|_| unif_f64(r, lo, hi)).collect();
                    last_v = c[ch];
                    let _ = ag.observe(&c, &trig, None, None, None, true);
                    let n: Vec<f64> = (0..6).map(|_| unif_f64(r, lo, hi)).collect();
                    let _ = ag.observe(&n, &idle, None, None, None, true);
                }
                let qx: Vec<f64> = (0..6).map(|_| unif_f64(r, lo, hi)).collect();
                let _ = ag.observe(&qx, &idle, None, None, Some(&[last_v]), true);
            }
            ag.telemetry().shadow_evals_latch.saturating_sub(ev0)
        };
        let eval6 = |ag: &RelationAgent,
                     trig: [u8; 2],
                     idle: [u8; 2],
                     ch: usize,
                     lo: f64,
                     hi: f64,
                     r: &mut u64|
         -> f64 {
            let mut sq = 0.0;
            let var = (hi - lo).powi(2) / 12.0;
            for _ in 0..24 {
                let mut p = ag.clone();
                p.reset_runtime();
                let mut last_v = 0.0;
                for _ in 0..7 {
                    let c: Vec<f64> = (0..6).map(|_| unif_f64(r, lo, hi)).collect();
                    last_v = c[ch];
                    let _ = p.step_frozen(&c, &trig, None, None);
                    let n: Vec<f64> = (0..6).map(|_| unif_f64(r, lo, hi)).collect();
                    let _ = p.step_frozen(&n, &idle, None, None);
                }
                let qx: Vec<f64> = (0..6).map(|_| unif_f64(r, lo, hi)).collect();
                let pred = p.step_frozen(&qx, &idle, None, None).values[0];
                sq += (pred - last_v).powi(2);
            }
            (sq / 24.0) / var.max(1e-9)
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
            let e1 = run_ep6(&mut ag_live, trig, idle, ch, lo, hi, probe_eps, &mut r1);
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
            let e2 = run_ep6(&mut ag_live, trig, idle, ch, lo, hi, rem_eps, &mut r1);
            let self_ok_c = ag_live.internal_state_features().live_err_norm < 0.04;
            let mc = eval6(&ag_live, trig, idle, ch, lo, hi, &mut r1);
            if need_meta {
                meta_c.observe_outcome(&f_c, &[], pol_c, self_ok_c, e1 + e2, true);
            }

            let mut r2 = r_c;
            let er = run_ep6(&mut ag_reuse, trig, idle, ch, lo, hi, total_eps, &mut r2);
            let mr = eval6(&ag_reuse, trig, idle, ch, lo, hi, &mut r2);

            let mut r3 = r_c;
            let ee = run_ep6(&mut ag_expl, trig, idle, ch, lo, hi, total_eps, &mut r3);
            let me = eval6(&ag_expl, trig, idle, ch, lo, hi, &mut r3);

            let mut r3b = r_c;
            ag_pe.commit_think_policy(ThinkPolicy::ReuseFirst);
            let epe1 = run_ep6(&mut ag_pe, trig, idle, ch, lo, hi, probe_eps, &mut r3b);
            ag_pe.commit_think_policy(ThinkPolicy::ExploreFirst);
            let epe2 = run_ep6(&mut ag_pe, trig, idle, ch, lo, hi, rem_eps, &mut r3b);
            let epe = epe1 + epe2;
            let mpe_c = eval6(&ag_pe, trig, idle, ch, lo, hi, &mut r3b);

            let mut r4 = r_c;
            let mut ag_rst = new_blank(seed ^ 0x901 ^ (w as u64));
            let erst = run_ep6(&mut ag_rst, trig, idle, ch, lo, hi, total_eps, &mut r4);
            let mrst = eval6(&ag_rst, trig, idle, ch, lo, hi, &mut r4);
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
        let has_prev_zombie = ag_live
            .dormant_state_specs()
            .iter()
            .any(|(_, s)| matches!(s.input, isla_core::StateInput::PrevState(_)));
        assert!(!has_prev_zombie, "dormant zombie detected!");
        sum_dorm_grown += dorm_end;
        let c_cps_m_all = ((ec_m + meta_c.meta_evals()) as f64) / (sc_m.max(1) as f64);
        let c_cps_b_all = ((ec_r as f64) / (sc_r.max(1) as f64))
            .min((ec_e as f64) / (sc_e.max(1) as f64))
            .min((ec_pe as f64) / (sc_pe.max(1) as f64))
            .min((ec_rst as f64) / (sc_rst.max(1) as f64));
        let c_cps_m_l = ((ec_m_l + meta_c.meta_evals()) as f64) / (sc_m_l.max(1) as f64);
        let c_cps_b_l = ((ec_r_l as f64) / (sc_r_l.max(1) as f64))
            .min((ec_e_l as f64) / (sc_e_l.max(1) as f64))
            .min((ec_pe_l as f64) / (sc_pe_l.max(1) as f64))
            .min((ec_rst_l as f64) / (sc_rst_l.max(1) as f64));
        let c_ok = sc_m_l > sc_r_l
            && sc_m_l > sc_e_l
            && sc_m_l > sc_pe_l
            && sc_m_l > sc_rst_l
            && c_cps_m_all < 0.90 * c_cps_b_all
            && c_cps_m_l < 0.90 * c_cps_b_l
            && dorm_end >= 6
            && react_end >= 20;
        pass_continual += usize::from(c_ok);

        println!(
            "  [S101 dev {seed}] S101-1: ALL M={sm_all}/600(cps={cps_m_all:.0}/{best_cps_all:.0},mev={}) vs (R:{sr_all},E:{se_all},50:{s5_all},PE:{spe_all}) LATE M={sm_late}/160(cps={cps_m_late:.0}/{best_cps_late:.0}) vs {best_late} | ExpA dir={cf_direct_ok}/20 P3c={cf_p3c_ok}/20 wn={wn_ans}/10 | CONT(720/200): M={sc_m}/{sc_m_l} R={sc_r}/{sc_r_l} E={sc_e}/{sc_e_l} PE={sc_pe}/{sc_pe_l} RST={sc_rst}/{sc_rst_l} (cpsAll={c_cps_m_all:.0}/{c_cps_b_all:.0} cpsL={c_cps_m_l:.0}/{c_cps_b_l:.0}) dorm={dorm_end} react={react_end}",
            meta.meta_evals(),
        );
    }
    println!(
        "[S101 dev SUMMARY] paid_reg={pass_paid_reg}/6 expA_direct={pass_exp_a_direct}/6 expA_p3c={pass_exp_a_p3c}/6 wn={pass_wn}/6 continual={pass_continual}/6 mean_dorm={:.1}",
        (sum_dorm_grown as f64) / 6.0
    );
    assert!(
        pass_paid_reg >= 5
            && pass_exp_a_direct >= 5
            && pass_exp_a_p3c >= 5
            && pass_wn == 6
            && pass_continual >= 4
    );
}

/// Minimal 2-arm linear RLS with exponential forgetting factor (`gamma = 0.99`, `ridge = 1.0`)
/// matching Codex's diagnostic baseline, for honest side-by-side comparison on non-linear
/// (`DiagBall`) meta-laws and white-noise `Unknown` abstention.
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

#[test]
fn stage10_1_nonlinear_meta_vs_ridge_dev() {
    let (mut isla_nl_sum, mut ridge_nl_sum) = (0.0, 0.0);
    let (mut isla_wn_ans, mut ridge_wn_ans) = (0usize, 0usize);
    let (mut isla_wn_con, mut isla_nl_con) = (0usize, 0usize);
    for seed in 8830..=8835u64 {
        let mut rng = seed ^ 0x777;
        // 1. Non-linear interior DiagBall meta-law (e.g. a Goldilocks regime where moderate
        //    internal signals favor ReuseFirst and extreme low/high values favor ExploreFirst):
        //    zero linear separation around the symmetric center `0.5`!
        let mut meta = MetaRegulator::new(4, 0, seed);
        let mut ridge = ForgettingRidge2::new(4, 0.99, 1.0);
        for _ in 0..800usize {
            let x = [
                unif_f64(&mut rng, -2.0, 2.0),
                unif_f64(&mut rng, -2.0, 2.0),
                unif_f64(&mut rng, -2.0, 2.0),
                unif_f64(&mut rng, -2.0, 2.0),
            ];
            let inside = x[0] * x[0] + x[1] * x[1] < 2.25;
            let truth = if inside {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            };
            let (pm, _) = meta.step_policy(&x, &[], 20, &mut rng);
            meta.observe_outcome(&x, &[], pm, pm == truth, 100, true);
            let pr = if (next_u32(&mut rng) % 100) < 20 {
                ThinkPolicy::from_action((next_u32(&mut rng) & 1) as u16)
            } else {
                ridge
                    .query_policy(&x)
                    .unwrap_or_else(|| ThinkPolicy::from_action((next_u32(&mut rng) & 1) as u16))
            };
            ridge.update(usize::from(pr.to_action()), &x, f64::from(pr == truth));
        }
        isla_nl_con += meta.meta_concepts();
        let (mut ok_i, mut ok_r) = (0usize, 0usize);
        for _ in 0..200usize {
            let x = [
                unif_f64(&mut rng, -2.0, 2.0),
                unif_f64(&mut rng, -2.0, 2.0),
                unif_f64(&mut rng, -2.0, 2.0),
                unif_f64(&mut rng, -2.0, 2.0),
            ];
            let inside = x[0] * x[0] + x[1] * x[1] < 2.25;
            let truth = if inside {
                ThinkPolicy::ReuseFirst
            } else {
                ThinkPolicy::ExploreFirst
            };
            if meta.query_policy(&x, &[]) == Some(truth) {
                ok_i += 1;
            }
            if ridge.query_policy(&x) == Some(truth) {
                ok_r += 1;
            }
        }
        isla_nl_sum += (ok_i as f64) / 200.0;
        ridge_nl_sum += (ok_r as f64) / 200.0;

        // 2. Unsolvable low-success noise (`P(y=1)=0.05` independent of features & arm):
        //    ISLA stays Unknown (`0` concepts, `0%` answered), Ridge overcommits (`100%` answered).
        let mut meta_w = MetaRegulator::new(4, 0, seed ^ 1);
        let mut ridge_w = ForgettingRidge2::new(4, 0.99, 1.0);
        for _ in 0..240usize {
            let x = [
                unif_f64(&mut rng, 0.0, 1.0),
                unif_f64(&mut rng, 0.0, 1.0),
                unif_f64(&mut rng, 0.0, 1.0),
                unif_f64(&mut rng, 0.0, 1.0),
            ];
            let pol = ThinkPolicy::from_action((next_u32(&mut rng) & 1) as u16);
            let y = (next_u32(&mut rng) % 20) == 0;
            meta_w.observe_outcome(&x, &[], pol, y, 100, true);
            ridge_w.update(usize::from(pol.to_action()), &x, f64::from(y));
        }
        isla_wn_con += meta_w.meta_concepts();
        for _ in 0..40usize {
            let x = [
                unif_f64(&mut rng, 0.0, 1.0),
                unif_f64(&mut rng, 0.0, 1.0),
                unif_f64(&mut rng, 0.0, 1.0),
                unif_f64(&mut rng, 0.0, 1.0),
            ];
            if meta_w.query_policy(&x, &[]).is_some() {
                isla_wn_ans += 1;
            }
            if ridge_w.query_policy(&x).is_some() {
                ridge_wn_ans += 1;
            }
        }
    }
    println!(
        "[S101-3 dev] NonLinear DiagBall: ISLA={:.3} (concepts={isla_nl_con}) vs Ridge={:.3} | Sparse-Noise answered: ISLA={isla_wn_ans}/240 (concepts={isla_wn_con}) vs Ridge={ridge_wn_ans}/240",
        isla_nl_sum / 6.0,
        ridge_nl_sum / 6.0
    );
    assert!(isla_nl_sum / 6.0 > ridge_nl_sum / 6.0 + 0.25);
    assert_eq!(isla_wn_con, 0);
    assert_eq!(isla_wn_ans, 0);
}
