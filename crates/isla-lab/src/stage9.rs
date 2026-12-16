//! Stage 9 confirmatory benchmark suite on 24 strictly unseen seeds (`29500..=29523`).
//!
//! Pre-registered in `docs/SPEC-STAGE9.md` and frozen before execution in Commit 1 (`b56503f`).
//! Reports raw pass/fail counts verbatim with zero edits to `crates/isla-core/`.

use isla_core::expr::next_u32;
use isla_core::{Perm, RelationAgent, RelationConfig, StateInput, StateMode};

const S9_SEEDS: std::ops::RangeInclusive<u64> = 29500..=29523;
const N_SEEDS: usize = 24;

fn pf(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

fn unif_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let u = f64::from(next_u32(rng)) / f64::from(u32::MAX);
    lo + u * (hi - lo)
}

fn train_four_slots(seed: u64, rng: &mut u64) -> RelationAgent {
    let mut ag = RelationAgent::new(RelationConfig {
        enable_modes: false,
        ..RelationConfig::continuous(5, 1, 0, 1, seed)
    });
    for _ in 0..1000 {
        ag.reset_episode();
        let c: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let _ = ag.observe(&c, &[1], None, None, None, true);
        let n1: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let _ = ag.observe(&n1, &[0], None, None, None, true);
        let qx: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let y = c[0] + c[1] + c[2] + c[3];
        let _ = ag.observe(&qx, &[0], None, None, Some(&[y]), true);
    }
    ag
}

fn run_five_sig_branch(
    base: &RelationAgent,
    k: f64,
    eps: usize,
    eval_budget: usize,
    adaptive: bool,
    rng: &mut u64,
) -> (RelationAgent, f64, bool) {
    let mut ag = base.clone();
    ag.set_verification_budget(eval_budget, adaptive);
    let pre_ids = ag.active_latch_ids();
    for _ in 0..eps {
        ag.reset_episode();
        let c: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let _ = ag.observe(&c, &[1], None, None, None, true);
        let n1: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let _ = ag.observe(&n1, &[0], None, None, None, true);
        let qx: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let y = c[0] + c[1] + c[2] + c[3] + k * c[4];
        let _ = ag.observe(&qx, &[0], None, None, Some(&[y]), true);
    }
    let mut sq = 0.0;
    for _ in 0..200 {
        let mut p = ag.clone();
        p.reset_runtime();
        let c: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let _ = p.step_frozen(&c, &[1], None, None);
        let n1: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let _ = p.step_frozen(&n1, &[0], None, None);
        let qx: Vec<f64> = (0..5).map(|_| unif_f64(rng, -1.0, 1.0)).collect();
        let pred = p.step_frozen(&qx, &[0], None, None).values[0];
        let y = c[0] + c[1] + c[2] + c[3] + k * c[4];
        sq += (pred - y).powi(2);
    }
    let swapped = ag.active_latch_ids() != pre_ids;
    (ag, sq / 200.0, swapped)
}

pub fn run_stage9() -> bool {
    println!(
        "\n=== ISLA v2 Stage 9 Confirmatory Suite (24 strictly unseen seeds 29500..=29523) ==="
    );
    let s1 = run_s91_isolation_and_exact_swap();
    let s2 = run_s92_adaptive_vs_fixed_budget();
    let s3 = run_s93_compositional_recurrent_worlds();
    let s4 = run_s94_compositional_control_and_noise();
    let all = s1 && s2 && s3 && s4;
    println!(
        "\nSTAGE 9 SUMMARY: S9-1={} S9-2={} S9-3={} S9-4={} => {}",
        pf(s1),
        pf(s2),
        pf(s3),
        pf(s4),
        if all { "ALL PASS" } else { "FAIL" }
    );
    all
}

fn run_s91_isolation_and_exact_swap() -> bool {
    println!("\n-- S9-1: Binary Per-Action Isolation & Exact Capacity-Replacement Monotonicity --");
    let (mut p_bin, mut p_075, mut p_100, mut p_125, mut p_200) = (0, 0, 0, 0, 0);
    let (mut sum_m075, mut sum_m100, mut sum_m125, mut sum_m200) = (0.0, 0.0, 0.0, 0.0);
    let (mut sw_075, mut sw_100, mut sw_125, mut sw_200) = (0usize, 0, 0, 0);
    let var_c = 1.0 / 3.0;

    for seed in S9_SEEDS {
        let mut rng = seed ^ 0x9001;

        // S9-1a: Binary per-action bin_cont isolation.
        let mut ag_b = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_geo_predicates: false,
            enable_latch: false,
            ..RelationConfig::binary(1, 0, 2, seed)
        });
        for i in 0..512usize {
            let a = (i & 1) as u16;
            let x = unif_f64(&mut rng, -4.0, 4.0);
            let r = f64::from(x > 0.0);
            let _ = ag_b.observe(&[x], &[], None, Some(a), Some(&[r]), true);
        }
        let a1_before = ag_b.mode_action_affine_updates(0, Some(1));
        for _ in 0..256 {
            let x = unif_f64(&mut rng, -4.0, 4.0);
            let r = f64::from(x <= 0.0);
            let _ = ag_b.observe(&[x], &[], None, Some(0), Some(&[r]), true);
        }
        let a1_after = ag_b.mode_action_affine_updates(0, Some(1));
        let p1_pos = ag_b.query(&[3.0], &[], None, Some(1));
        let p1_neg = ag_b.query(&[-3.0], &[], None, Some(1));
        let p0_neg = ag_b.query(&[-3.0], &[], None, Some(0));
        let b_ok = a1_before == 256
            && a1_after == a1_before
            && ag_b.mode_bin_cont_perm(0, Some(1)) == Perm::Predict
            && p1_pos.perm == Perm::Predict
            && p1_pos.values[0] >= 0.75
            && p1_neg.values[0] <= 0.25
            && p0_neg.perm == Perm::Predict
            && p0_neg.values[0] >= 0.75;
        p_bin += usize::from(b_ok);

        // S9-1b: 5-signal capacity competition k in {0.75, 1.00, 1.25, 2.00}.
        let base = train_four_slots(seed ^ 0x1b, &mut rng);
        let full_base = base.latched_slots() == 4;
        let (_, m075, s075) = run_five_sig_branch(&base, 0.75, 900, 24, true, &mut rng);
        let (_, m100, s100) = run_five_sig_branch(&base, 1.00, 900, 24, true, &mut rng);
        let (_, m125, s125) = run_five_sig_branch(&base, 1.25, 900, 24, true, &mut rng);
        let (_, m200, s200) = run_five_sig_branch(&base, 2.00, 900, 24, true, &mut rng);

        sum_m075 += m075;
        sum_m100 += m100;
        sum_m125 += m125;
        sum_m200 += m200;
        sw_075 += usize::from(s075);
        sw_100 += usize::from(s100);
        sw_125 += usize::from(s125);
        sw_200 += usize::from(s200);

        let ok075 = full_base && !s075 && m075 < 0.75 * var_c;
        let ok100 = full_base && !s100;
        let ok125 = full_base && s125 && m125 < 1.15 * var_c;
        let ok200 = full_base && s200 && m200 < 1.15 * var_c;
        p_075 += usize::from(ok075);
        p_100 += usize::from(ok100);
        p_125 += usize::from(ok125);
        p_200 += usize::from(ok200);

        if !(b_ok && ok075 && ok100 && ok125 && ok200) {
            println!(
                "  MISS seed {seed}: base_slots={} bin={b_ok}({a1_before}->{a1_after}) k075={ok075}(mse={m075:.3},sw={s075}) k100={ok100}(mse={m100:.3},sw={s100}) k125={ok125}(mse={m125:.3},sw={s125}) k200={ok200}(mse={m200:.3},sw={s200})",
                base.latched_slots()
            );
        }
    }

    let ok = p_bin >= 23 && p_075 >= 23 && p_100 >= 22 && p_125 >= 20 && p_200 >= 23;
    let nf = N_SEEDS as f64;
    println!(
        "S9-1 RESULT: bin={p_bin}/24 (>=23) | k075={p_075}/24 (>=23, sw={sw_075}, mse={:.3}) | k100={p_100}/24 (>=22, sw={sw_100}, mse={:.3}) | k125={p_125}/24 (>=20, sw={sw_125}, mse={:.3}) | k200={p_200}/24 (>=23, sw={sw_200}, mse={:.3}) => {}",
        sum_m075 / nf,
        sum_m100 / nf,
        sum_m125 / nf,
        sum_m200 / nf,
        pf(ok)
    );
    ok
}

fn run_s92_adaptive_vs_fixed_budget() -> bool {
    println!("\n-- S9-2: Adaptive Verification Budget Allocation vs Fixed-Budget Ablation --");
    let (mut p_ad_118, mut p_fx_118, mut p_ad_075_bad) = (0usize, 0, 0);
    let (mut p_ad_tight, mut p_fx_tight) = (0usize, 0);
    let (mut ev_ad_sum, mut ev_fx_sum) = (0u64, 0u64);
    let (mut ext_sum, mut drop_sum) = (0u64, 0u64);
    let (mut mse_ad_tight, mut mse_fx_tight) = (0.0, 0.0);
    let var_c = 1.0 / 3.0;

    for seed in S9_SEEDS {
        let mut rng_a = seed ^ 0x9002;
        let base = train_four_slots(seed, &mut rng_a);
        let mut rng_a075 = rng_a;
        let mut rng_f = rng_a;
        let (aa118, ma118, sa118) = run_five_sig_branch(&base, 1.18, 900, 6, true, &mut rng_a);
        let (_, mf118, sf118) = run_five_sig_branch(&base, 1.18, 900, 6, false, &mut rng_f);
        let (_, _, sa075) = run_five_sig_branch(&base, 0.75, 900, 6, true, &mut rng_a075);

        let full_base = base.latched_slots() == 4;
        let ad118_ok = full_base && sa118 && ma118 < 1.15 * var_c;
        let fx118_ok = full_base && sf118 && mf118 < 1.15 * var_c;
        p_ad_118 += usize::from(ad118_ok);
        p_fx_118 += usize::from(fx118_ok);
        p_ad_075_bad += usize::from(sa075);
        ext_sum += aa118.stats().budget_extensions;
        drop_sum += aa118.stats().budget_early_drops;

        let run_tight = |adaptive: bool| -> (f64, u64) {
            let mut r = seed ^ 0x92b0;
            let target_dim = (seed as usize) % 6;
            let cue_bit = ((seed / 6) as usize) % 2;
            let mut ag = RelationAgent::new(RelationConfig {
                enable_modes: false,
                enable_recurrent_states: false,
                adaptive_verification_budget: adaptive,
                state_eval_budget: 4,
                ..RelationConfig::continuous(6, 2, 0, 1, seed ^ 0x2b)
            });
            for _ in 0..220 {
                ag.reset_episode();
                let cue: Vec<f64> = (0..6).map(|_| unif_f64(&mut r, -4.0, 4.0)).collect();
                let mut dc = [(next_u32(&mut r) & 1) as u8; 2];
                dc[cue_bit] = 1;
                let _ = ag.observe(&cue, &dc, None, None, None, true);
                let n1: Vec<f64> = (0..6).map(|_| unif_f64(&mut r, -4.0, 4.0)).collect();
                let mut dn = [(next_u32(&mut r) & 1) as u8; 2];
                dn[cue_bit] = 0;
                let _ = ag.observe(&n1, &dn, None, None, None, true);
                let qx: Vec<f64> = (0..6).map(|_| unif_f64(&mut r, -4.0, 4.0)).collect();
                let mut dq = [(next_u32(&mut r) & 1) as u8; 2];
                dq[cue_bit] = 0;
                let _ = ag.observe(&qx, &dq, None, None, Some(&[cue[target_dim]]), true);
            }
            let mut sq = 0.0;
            for _ in 0..80 {
                let mut p = ag.clone();
                p.reset_runtime();
                let cue: Vec<f64> = (0..6).map(|_| unif_f64(&mut r, -4.0, 4.0)).collect();
                let mut dc = [(next_u32(&mut r) & 1) as u8; 2];
                dc[cue_bit] = 1;
                let _ = p.step_frozen(&cue, &dc, None, None);
                let qx: Vec<f64> = (0..6).map(|_| unif_f64(&mut r, -4.0, 4.0)).collect();
                let mut dq = [(next_u32(&mut r) & 1) as u8; 2];
                dq[cue_bit] = 0;
                let pred = p.step_frozen(&qx, &dq, None, None).values[0];
                sq += (pred - cue[target_dim]).powi(2);
            }
            (sq / 80.0, ag.telemetry().shadow_evals_latch)
        };
        let (mt_ad, ev_ad) = run_tight(true);
        let (mt_fx, ev_fx) = run_tight(false);
        ev_ad_sum += ev_ad;
        ev_fx_sum += ev_fx;
        mse_ad_tight += mt_ad;
        mse_fx_tight += mt_fx;
        let tight_ad_ok = mt_ad < 0.01;
        let tight_fx_ok = mt_fx < 0.01;
        p_ad_tight += usize::from(tight_ad_ok);
        p_fx_tight += usize::from(tight_fx_ok);

        if !ad118_ok || sa075 || !tight_ad_ok {
            println!(
                "  MISS seed {seed}: k118(ad={ad118_ok}[mse={ma118:.3},ext={}] fx={fx118_ok}[mse={mf118:.3}]) k075_bad={sa075} tight(ad={mt_ad:.2e}[ev={ev_ad}] fx={mt_fx:.2e}[ev={ev_fx}])",
                aa118.stats().budget_extensions
            );
        }
    }

    let nf = N_SEEDS as f64;
    let eval_ratio = (ev_ad_sum as f64) / (ev_fx_sum.max(1) as f64);
    let s92a_ok = p_ad_118 >= 20 && p_ad_118 >= p_fx_118 + 6 && p_ad_075_bad <= 1;
    let s92b_ok = p_ad_tight >= 20 && p_ad_tight >= p_fx_tight + 10 && eval_ratio <= 1.05;
    let ok = s92a_ok && s92b_ok;
    println!(
        "S9-2 RESULT: S9-2a(k=1.18 ad={p_ad_118}/24 vs fx={p_fx_118}/24 [>=20, +>=6], k075_bad={p_ad_075_bad}/24 [<=1], mean_ext={:.1}, mean_drop={:.1}) | S9-2b(budget=4 ad={p_ad_tight}/24 [mse={:.2e}] vs fx={p_fx_tight}/24 [mse={:.2e}], evals={:.0}/{:.0} [{:.3}x <=1.05x]) => {}",
        ext_sum as f64 / nf,
        drop_sum as f64 / nf,
        mse_ad_tight / nf,
        mse_fx_tight / nf,
        ev_ad_sum as f64 / nf,
        ev_fx_sum as f64 / nf,
        eval_ratio,
        pf(ok)
    );
    ok
}

fn run_s93_compositional_recurrent_worlds() -> bool {
    println!("\n-- S9-3: Unified Compositional Recurrent State Nodes Across 5 Temporal Worlds --");
    #[derive(Clone, Copy)]
    enum World {
        A,
        B,
        C,
        D,
        E,
    }
    let run_world = |w: World, seed: u64, recurrent: bool| -> (f64, f64, usize) {
        let mut rng = seed ^ 0x9003;
        let mut ag = RelationAgent::new(RelationConfig {
            enable_modes: false,
            enable_recurrent_states: recurrent,
            ..RelationConfig::continuous(2, 2, 0, 1, seed)
        });
        let run_ep = |a: &mut RelationAgent, n_trigs: usize, r: &mut u64, train: bool| -> f64 {
            if train {
                a.reset_episode();
            } else {
                a.reset_runtime();
            }
            let mut vals = Vec::with_capacity(n_trigs);
            for _ in 0..n_trigs {
                let x = unif_f64(r, -4.0, 4.0);
                vals.push(x);
                let obs = [x, unif_f64(r, -4.0, 4.0)];
                let d = [1u8, (next_u32(r) & 1) as u8];
                if train {
                    let _ = a.observe(&obs, &d, None, None, None, true);
                } else {
                    let _ = a.step_frozen(&obs, &d, None, None);
                }
                let gap = 1 + (next_u32(r) as usize % 2);
                for _ in 0..gap {
                    let no = [unif_f64(r, -4.0, 4.0), unif_f64(r, -4.0, 4.0)];
                    let nd = [0u8, (next_u32(r) & 1) as u8];
                    if train {
                        let _ = a.observe(&no, &nd, None, None, None, true);
                    } else {
                        let _ = a.step_frozen(&no, &nd, None, None);
                    }
                }
            }
            let y = match w {
                World::A => *vals.last().unwrap(),
                World::B => vals.iter().sum(),
                World::C => vals[0] - vals[1],
                World::D => 0.37 * vals[0] - 1.42 * vals[1] + 0.6,
                World::E => n_trigs as f64,
            };
            let qx = [unif_f64(r, -4.0, 4.0), unif_f64(r, -4.0, 4.0)];
            let qd = [0u8, (next_u32(r) & 1) as u8];
            if train {
                let _ = a.observe(&qx, &qd, None, None, Some(&[y]), true);
                0.0
            } else {
                let pred = a.step_frozen(&qx, &qd, None, None).values[0];
                (pred - y).powi(2)
            }
        };
        for _ in 0..700 {
            let n_trigs = match w {
                World::A | World::C | World::D => 2,
                World::B => 2 + (next_u32(&mut rng) as usize % 2),
                World::E => 1 + (next_u32(&mut rng) as usize % 4),
            };
            run_ep(&mut ag, n_trigs, &mut rng, true);
        }
        let (mut sq_in, mut sq_ex) = (0.0, 0.0);
        for _ in 0..80 {
            let mut p = ag.clone();
            let n_in = match w {
                World::A | World::C | World::D => 2,
                World::B => 2 + (next_u32(&mut rng) as usize % 2),
                World::E => 1 + (next_u32(&mut rng) as usize % 4),
            };
            sq_in += run_ep(&mut p, n_in, &mut rng, false);

            let mut pe = ag.clone();
            let n_ex = match w {
                World::A | World::C | World::D => 2,
                World::B => 4 + (next_u32(&mut rng) as usize % 3),
                World::E => 6 + (next_u32(&mut rng) as usize % 5),
            };
            sq_ex += run_ep(&mut pe, n_ex, &mut rng, false);
        }
        (sq_in / 80.0, sq_ex / 80.0, ag.latched_slots())
    };

    let worlds = [World::A, World::B, World::C, World::D, World::E];
    let names = ["A(b)", "B(sum)", "C(a-b)", "D(arb)", "E(cnt)"];
    let mut full = [0usize; 5];
    let mut ablat = [0usize; 5];
    let mut mean_ex = [0.0f64; 5];

    for seed in S9_SEEDS {
        for (wi, &w) in worlds.iter().enumerate() {
            let (m_in, m_ex, slots) = run_world(w, seed ^ (wi as u64 * 17), true);
            let ok = m_in < 0.01 && m_ex < 0.01;
            full[wi] += usize::from(ok);
            mean_ex[wi] += m_ex;
            let (am_in, am_ex, _) = run_world(w, seed ^ (wi as u64 * 17), false);
            ablat[wi] += usize::from(am_in < 0.01 && am_ex < 0.01);
            if !ok {
                println!(
                    "  MISS seed {seed} World {}: in={m_in:.3e} ex={m_ex:.3e} slots={slots}",
                    names[wi]
                );
            }
        }
    }

    let nf = N_SEEDS as f64;
    let ok = full.iter().all(|&c| c >= 21) && ablat[1..].iter().all(|&c| c <= 1);
    println!(
        "S9-3 RESULT: full=[A={}/24({:.2e}), B={}/24({:.2e}), C={}/24({:.2e}), D={}/24({:.2e}), E={}/24({:.2e})] (need >=21 each) | assign_only=[A={}/24, B={}/24, C={}/24, D={}/24, E={}/24] (B..E <=1) => {}",
        full[0],
        mean_ex[0] / nf,
        full[1],
        mean_ex[1] / nf,
        full[2],
        mean_ex[2] / nf,
        full[3],
        mean_ex[3] / nf,
        full[4],
        mean_ex[4] / nf,
        ablat[0],
        ablat[1],
        ablat[2],
        ablat[3],
        ablat[4],
        pf(ok)
    );
    ok
}

fn run_s94_compositional_control_and_noise() -> bool {
    println!("\n-- S9-4: Compositional Order Control (a > b) & Episodic/Stream White Noise --");
    let (mut p_ctrl, mut p_wn_ep, mut p_wn_stream) = (0usize, 0, 0);
    let (mut sum_acc, mut sum_flip, mut n_prev_rep) = (0.0, 0.0, 0usize);

    for seed in S9_SEEDS {
        let mut rng = seed ^ 0x9004;

        // S9-4a: Compositional order control a* = 1[a > b].
        let mut ag = RelationAgent::new(RelationConfig {
            enable_modes: false,
            ..RelationConfig::binary(2, 2, 2, seed)
        });
        for _ in 0..1600 {
            ag.reset_episode();
            let a_v = unif_f64(&mut rng, -5.0, 5.0);
            let b_v = unif_f64(&mut rng, -5.0, 5.0);
            let _ = ag.observe(
                &[a_v, unif_f64(&mut rng, -5.0, 5.0)],
                &[1, (next_u32(&mut rng) & 1) as u8],
                None,
                None,
                None,
                true,
            );
            let _ = ag.observe(
                &[unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)],
                &[0, (next_u32(&mut rng) & 1) as u8],
                None,
                None,
                None,
                true,
            );
            let _ = ag.observe(
                &[b_v, unif_f64(&mut rng, -5.0, 5.0)],
                &[1, (next_u32(&mut rng) & 1) as u8],
                None,
                None,
                None,
                true,
            );
            let _ = ag.observe(
                &[unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)],
                &[0, (next_u32(&mut rng) & 1) as u8],
                None,
                None,
                None,
                true,
            );
            let qx = [unif_f64(&mut rng, -5.0, 5.0), unif_f64(&mut rng, -5.0, 5.0)];
            let qd = [0u8, (next_u32(&mut rng) & 1) as u8];
            let act = if (next_u32(&mut rng) % 100) < 20 {
                (next_u32(&mut rng) & 1) as u16
            } else {
                ag.query_action(&qx, &qd, None)
                    .unwrap_or((next_u32(&mut rng) & 1) as u16)
            };
            let r = f64::from(act == u16::from(a_v > b_v));
            let _ = ag.observe(&qx, &qd, None, Some(act), Some(&[r]), true);
        }
        let (mut ok_n, mut flip_n) = (0usize, 0usize);
        for _ in 0..160 {
            let mut a_v = unif_f64(&mut rng, -5.0, 5.0);
            let mut b_v = unif_f64(&mut rng, -5.0, 5.0);
            if (a_v - b_v).abs() < 0.4 {
                a_v = 2.5;
                b_v = -2.5;
            }
            let eval_pair = |x1: f64, x2: f64, r: &mut u64| {
                let mut p = ag.clone();
                p.reset_runtime();
                let _ = p.step_frozen(&[x1, unif_f64(r, -5.0, 5.0)], &[1, 0], None, None);
                let _ = p.step_frozen(&[unif_f64(r, -5.0, 5.0), 0.0], &[0, 1], None, None);
                let _ = p.step_frozen(&[x2, unif_f64(r, -5.0, 5.0)], &[1, 0], None, None);
                p.select_action_frozen(&[unif_f64(r, -5.0, 5.0), 0.0], &[0, 0], None)
            };
            let fa = eval_pair(a_v, b_v, &mut rng);
            let fb = eval_pair(b_v, a_v, &mut rng);
            ok_n += usize::from(fa == Some(u16::from(a_v > b_v)));
            flip_n += usize::from(fa.is_some() && fb.is_some() && fa != fb);
        }
        let acc = ok_n as f64 / 160.0;
        let flip = flip_n as f64 / 160.0;
        sum_acc += acc;
        sum_flip += flip;
        let has_prev = ag.active_state_specs().iter().any(|(_, sp)| {
            matches!(sp.input, StateInput::PrevState(_)) && sp.mode == StateMode::Assign
        });
        n_prev_rep += usize::from(has_prev);
        let c_ok = acc >= 0.90 && flip >= 0.88;
        p_ctrl += usize::from(c_ok);

        // S9-4b: Episodic continuous white noise + 1000-step non-episodic binary white noise.
        let mut wn_ep = RelationAgent::new(RelationConfig::continuous(2, 2, 0, 1, seed ^ 0x41));
        for _ in 0..600 {
            wn_ep.reset_episode();
            for _ in 0..3 {
                let x = [unif_f64(&mut rng, -4.0, 4.0), unif_f64(&mut rng, -4.0, 4.0)];
                let d = [
                    (next_u32(&mut rng) & 1) as u8,
                    (next_u32(&mut rng) & 1) as u8,
                ];
                let _ = wn_ep.observe(&x, &d, None, None, None, true);
            }
            let x = [unif_f64(&mut rng, -4.0, 4.0), unif_f64(&mut rng, -4.0, 4.0)];
            let d = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let y = unif_f64(&mut rng, -4.0, 4.0);
            let _ = wn_ep.observe(&x, &d, None, None, Some(&[y]), true);
        }
        let ep_ok = wn_ep.latched_slots() == 0 && wn_ep.n_modes() == 1;
        p_wn_ep += usize::from(ep_ok);

        let mut wn_st = RelationAgent::new(RelationConfig::binary(2, 2, 2, seed ^ 0x42));
        let (mut pa, mut pr) = (None, 0.0);
        for _ in 0..1000 {
            let x = [unif_f64(&mut rng, -4.0, 4.0), unif_f64(&mut rng, -4.0, 4.0)];
            let d = [
                (next_u32(&mut rng) & 1) as u8,
                (next_u32(&mut rng) & 1) as u8,
            ];
            let a = wn_st.step_control(&x, &d, pa, pr, 25, true);
            pr = f64::from(next_u32(&mut rng) & 1);
            pa = Some(a);
        }
        let st_ok = wn_st.latched_slots() == 0 && wn_st.n_modes() == 1;
        p_wn_stream += usize::from(st_ok);

        if !(c_ok && ep_ok && st_ok) {
            println!(
                "  MISS seed {seed}: ctrl={c_ok}(acc={acc:.3},flip={flip:.3},slots={},prev={has_prev}) wn_ep={ep_ok}(s={},m={}) wn_st={st_ok}(s={},m={})",
                ag.latched_slots(),
                wn_ep.latched_slots(),
                wn_ep.n_modes(),
                wn_st.latched_slots(),
                wn_st.n_modes()
            );
        }
    }

    let nf = N_SEEDS as f64;
    let ok = p_ctrl >= 20 && p_wn_ep >= 23 && p_wn_stream >= 23;
    println!(
        "S9-4 RESULT: S9-4a(a>b)={p_ctrl}/24 (>=20, acc={:.3}, flip={:.3}, prev_rep={n_prev_rep}/24) | S9-4b_ep={p_wn_ep}/24 (>=23) | S9-4b_stream={p_wn_stream}/24 (>=23) => {}",
        sum_acc / nf,
        sum_flip / nf,
        pf(ok)
    );
    ok
}
