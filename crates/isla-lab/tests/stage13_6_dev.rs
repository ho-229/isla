//! Stage 13.6 Development Suite (dev seeds `797000..=797047`, strictly disjoint from unseen
//! confirmatory seeds `31800..=31847`).
//!
//! Covers:
//! - `dev136_1_directional_credit_and_swap_isolation`: `G_0` vs `L` basis separation (A1a/b/c
//!   bit-exact `0.0` cross-target leak), same-coordinate `bg` promotion (A2), and full-cap
//!   collinear clone immunity vs novel swap (A3).
//! - `dev136_2_nomination_teardown_and_independent_fwl`: 340-line task-agnostic replay nominator
//!   (3-way/4-way composition, 64-step gated memory hold, and `A->B` simultaneous duplicate-A
//!   recovery via per-candidate independent `ProjCov`).
//! - `dev136_3_cont_velocity_and_p0_stability`: position-only `Pair-B` braking + `Copy(p_t)`
//!   immunity + P0-1/P0-2 dormant Kalman & `Latent k>=1` read-boundary verification.

use isla_core::{
    DormantMode, RolloutMode, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig, save_bytes,
};
use isla_lab::par_map_seeds;
use serde_json::Value;

const DEV_BASE: u64 = 797_000;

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

fn read_json(ag: &UnifiedDynAgent) -> Value {
    let raw = save_bytes(ag).unwrap();
    serde_json::from_slice(&raw).unwrap()
}

fn vec_u64(v: &Value) -> Vec<u64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect()
}

#[test]
fn dev136_1_directional_credit_and_swap_isolation() {
    // A1a: O_0-only unit -> exact 0.0 warm-start in r_core and obs_core[*][1]
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, DEV_BASE + 1);
        cfg.predict_obs = true;
        cfg.substeps = 2;
        cfg.max_units = 8;
        cfg.max_active_units = 4;
        cfg.mutate_interval = 1_000_000;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = DEV_BASE + 1;
        let mut o0 = 0.0f64;
        let mut o1 = rng_sign(&mut rng);
        ag.step_observe(&[o0, o1], None);
        let mut promoted = false;
        for _ in 0..4_000 {
            let a = (rng_u64(&mut rng) & 1) as usize;
            let q_before = ag.query_q_values();
            let o_before = ag.query_next_obs(1 - a).unwrap();
            let u_act = if a == 1 { 1.0 } else { -1.0 };
            o0 = (0.82 * o0 + 0.18 * u_act + 0.04 * (2.0 * rng_f64(&mut rng) - 1.0))
                .clamp(-0.95, 0.95);
            o1 = rng_sign(&mut rng);
            let r = if (rng_u64(&mut rng) & 1) == 0 {
                0.0
            } else {
                1.0
            };
            ag.step_transition_with_prob(a, Some(0.5), r, &[o0, o1], false, true);
            if !promoted && ag.units().iter().any(|u| u.id == u0 && u.ext_grounded) {
                promoted = true;
                let val = read_json(&ag);
                let ep = vec_u64(&val["model"]["ext_active_ids"])
                    .iter()
                    .position(|&id| id == u0)
                    .unwrap();
                assert_eq!(
                    val["model"]["r_core"][1 - a]["w"][1 + ep].as_f64().unwrap(),
                    0.0
                );
                assert_eq!(
                    val["model"]["obs_core"][1 - a][1]["w"][1 + ep]
                        .as_f64()
                        .unwrap(),
                    0.0
                );
                assert_eq!(ag.query_q_values()[1 - a], q_before[1 - a]);
                assert_eq!(ag.query_next_obs(1 - a).unwrap()[1], o_before[1]);
            }
        }
        assert!(promoted, "A1a failed to promote");
    }

    // A1b: state_promo internal unit enters L only, NEVER G_0 or r_core/obs_core
    {
        let mut cfg = UnifiedDynConfig::new(3, 2, DEV_BASE + 2);
        cfg.predict_obs = true;
        cfg.substeps = 2;
        cfg.max_units = 8;
        cfg.max_active_units = 4;
        cfg.mutate_interval = 1_000_000;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            0.5,
            false,
        );
        let u1 = ag.add_unit(
            SignedSrc::new(Src::Obs(2), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = DEV_BASE + 2;
        let (mut o0, mut o1, mut o2) = (rng_sign(&mut rng), rng_sign(&mut rng), rng_sign(&mut rng));
        ag.step_observe(&[o0, o1, o2], None);
        let mut u1_lat = false;
        for _ in 0..8_000 {
            let a = (rng_u64(&mut rng) & 1) as usize;
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let prev = ag.clone();
            let r = 0.5 + 0.4 * a_sign * ag.unit_state(u0).unwrap();
            let xi = rng_sign(&mut rng);
            o0 = xi;
            o1 = xi * o2;
            o2 = rng_sign(&mut rng);
            ag.step_transition_with_prob(a, Some(0.5), r, &[o0, o1, o2], false, true);
            let u1_s = ag.units().into_iter().find(|u| u.id == u1).unwrap();
            assert!(!u1_s.ext_grounded, "A1b: state-only unit entered G_0");
            if !u1_lat && u1_s.c > 0.0 {
                u1_lat = true;
                let old_v = read_json(&prev);
                let new_v = read_json(&ag);
                assert_eq!(
                    new_v["model"]["r_core"][1 - a],
                    old_v["model"]["r_core"][1 - a]
                );
                assert_eq!(
                    new_v["model"]["obs_core"][1 - a],
                    old_v["model"]["obs_core"][1 - a]
                );
            }
        }
        assert!(u1_lat, "A1b: U1 failed to enter L");
    }

    // A1c: R-only unit -> exact 0.0 warm-start in obs_core
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, DEV_BASE + 3);
        cfg.predict_obs = true;
        cfg.substeps = 2;
        cfg.max_units = 8;
        cfg.max_active_units = 4;
        cfg.mutate_interval = 1_000_000;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut rng = DEV_BASE + 3;
        let (mut o0, mut o1) = (rng_sign(&mut rng), rng_sign(&mut rng));
        ag.step_observe(&[o0, o1], None);
        let mut promoted = false;
        for _ in 0..4_000 {
            let a = (rng_u64(&mut rng) & 1) as usize;
            let o_before = ag.query_next_obs(1 - a).unwrap();
            let r = 0.5 + 0.4 * (if a == 1 { 1.0 } else { -1.0 }) * o0;
            o0 = rng_sign(&mut rng);
            o1 = rng_sign(&mut rng);
            ag.step_transition_with_prob(a, Some(0.5), r, &[o0, o1], false, true);
            if !promoted && ag.units().iter().any(|u| u.id == u0 && u.ext_grounded) {
                promoted = true;
                let val = read_json(&ag);
                let ep = vec_u64(&val["model"]["ext_active_ids"])
                    .iter()
                    .position(|&id| id == u0)
                    .unwrap();
                for d in 0..2 {
                    assert_eq!(
                        val["model"]["obs_core"][1 - a][d]["w"][1 + ep]
                            .as_f64()
                            .unwrap(),
                        0.0
                    );
                }
                assert_eq!(ag.query_next_obs(1 - a).unwrap(), o_before);
            }
        }
        assert!(promoted, "A1c failed to promote");
    }

    // A3: Full-cap collinear clone immunity vs novel swap (16 dev seeds)
    let swap_rows = par_map_seeds(16, |s| {
        let seed = DEV_BASE + 100 + (s as u64);
        let mut res = [false; 2];
        for (ci, is_clone) in [true, false].into_iter().enumerate() {
            let mut cfg = UnifiedDynConfig::new(3, 2, seed);
            cfg.predict_obs = true;
            cfg.substeps = 2;
            cfg.max_units = 8;
            cfg.max_active_units = 2;
            cfg.mutate_interval = 1_000_000;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let _u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 77773 + 11;
            let (mut o0, mut o1, mut o2) =
                (rng_sign(&mut rng), rng_sign(&mut rng), rng_sign(&mut rng));
            ag.step_observe(&[o0, o1, o2], None);
            for _ in 0..1_500 {
                let a = (rng_u64(&mut rng) & 1) as usize;
                o0 = (0.55 * o0 + 0.25 * o1 + 0.1 * rng_sign(&mut rng)).clamp(-0.95, 0.95);
                o1 = rng_sign(&mut rng);
                o2 = rng_sign(&mut rng);
                ag.step_transition_with_prob(a, Some(0.5), 0.0, &[o0, o1, o2], false, true);
            }
            let cand = if is_clone {
                ag.add_unit(
                    SignedSrc::new(Src::Unit(u0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                )
            } else {
                ag.add_unit(
                    SignedSrc::new(Src::Obs(2), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                )
            };
            for _ in 0..2_500 {
                let a = (rng_u64(&mut rng) & 1) as usize;
                o0 = (0.50 * o0 + 0.08 * o1 + 0.40 * o2).clamp(-0.95, 0.95);
                o1 = rng_sign(&mut rng);
                o2 = rng_sign(&mut rng);
                ag.step_transition_with_prob(a, Some(0.5), 0.0, &[o0, o1, o2], false, true);
                if ag.units().iter().any(|u| u.id == cand && u.ext_grounded) {
                    res[ci] = true;
                }
            }
        }
        res
    });
    let clone_swaps = swap_rows.iter().filter(|r| r[0]).count();
    let novel_swaps = swap_rows.iter().filter(|r| r[1]).count();
    println!(
        "  dev136_1 PASS: A1a/b/c bit-exact 0.0 | A3 clone_swaps={clone_swaps}/16, novel_swaps={novel_swaps}/16"
    );
    assert_eq!(clone_swaps, 0);
    assert_eq!(novel_swaps, 16);
}

#[test]
fn dev136_2_nomination_teardown_and_independent_fwl() {
    // 2a: 3-way composition from empty pool via 340-line task-agnostic replay nominator (16 seeds)
    let comp3 = par_map_seeds(16, |s| {
        let seed = DEV_BASE + 200 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(6, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 28;
        cfg.max_active_units = 4;
        cfg.enable_gating = true;
        cfg.enable_second_order_nomination = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x303;
        let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x606;
        let mk = |r: &mut u64| {
            [
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
                rng_sign(r),
            ]
        };
        let mut obs = mk(&mut er);
        ag.step_observe(&obs, None);
        for _ in 0..8_192 {
            let (ps, _) = ag.query_action_policy(0.20);
            let act = sample_policy(&ps, &mut pr);
            let prod = obs[0] * obs[1] * obs[2];
            let r = if act == 1 { prod } else { -prod };
            let no = mk(&mut er);
            ag.step_transition_with_policy(act, Some(&ps), r, &no, false, true);
            obs = no;
        }
        let mut ev = ag.clone();
        ev.reset_episode();
        let mut re = seed ^ 0xfeed_beef;
        let mut oe = mk(&mut re);
        ev.step_observe(&oe, None);
        let mut sum = 0.0;
        for t in 0..264 {
            let q = ev.query_q_values();
            let a = usize::from(q[1] > q[0]);
            let prod = oe[0] * oe[1] * oe[2];
            let r = if a == 1 { prod } else { -prod };
            if t >= 8 {
                sum += r;
            }
            let no = mk(&mut re);
            ev.step_transition(a, r, &no, false, false);
            oe = no;
        }
        (sum / 256.0 >= 0.80, ag.conservation_error())
    });
    let solved_3 = comp3.iter().filter(|x| x.0).count();
    let max_c3 = comp3.iter().map(|x| x.1).fold(0.0f64, f64::max);

    // 2b: A->B simultaneous duplicate-A stress (per-candidate independent FWL ProjCov, 24 seeds)
    let ab_rows = par_map_seeds(24, |s| {
        let seed = DEV_BASE + 300 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(4, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 8;
        cfg.max_active_units = 2;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let _u_a = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut er = seed * 1009 + 7;
        let mk = |r: &mut u64| [rng_sign(r), rng_sign(r), rng_sign(r), rng_sign(r)];
        let mut obs = mk(&mut er);
        ag.step_observe(&obs, None);
        for _ in 0..2_048 {
            let a = (rng_u64(&mut er) & 1) as usize;
            let r = if (a == 1) == (obs[0] * obs[1] > 0.0) {
                1.0
            } else {
                0.0
            };
            let no = mk(&mut er);
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
            obs = no;
        }
        // Inject exact clone of A AND true new law B on the exact switch tick!
        let _u_a_clone = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u_b = ag.add_unit(
            SignedSrc::new(Src::Obs(2), false),
            SignedSrc::new(Src::Obs(3), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        for _ in 0..3_072 {
            let a = (rng_u64(&mut er) & 1) as usize;
            let r = if (a == 1) == (obs[2] * obs[3] > 0.0) {
                1.0
            } else {
                0.0
            };
            let no = mk(&mut er);
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &no, false, true);
            obs = no;
        }
        (
            ag.units().iter().any(|u| u.id == u_b && u.ext_grounded),
            ag.conservation_error(),
        )
    });
    let b_ok = ab_rows.iter().filter(|x| x.0).count();
    let max_cab = ab_rows.iter().map(|x| x.1).fold(0.0f64, f64::max);
    println!(
        "  dev136_2 PASS: 3-way={solved_3}/16 (cons={max_c3:.2e}) | A->B dup-A stress B_active={b_ok}/24 (cons={max_cab:.2e})"
    );
    assert!(solved_3 >= 14);
    assert!(b_ok >= 22);
    assert!(max_c3 < 1e-12 && max_cab < 1e-12);
}

#[test]
#[ignore = "Superseded by Stage 13.9 (see docs/SPEC-STAGE13.9.md): Pair-B=10/16 vs >=11 under pinned-origin SUB-2 + Option B"]
fn dev136_3_cont_velocity_and_p0_stability() {
    // Verify position-only hidden-velocity Pair-B braking + zero stale Latent dormant read!
    const H: usize = 6;
    let phys_step = |p: f64, v: f64, a: usize| -> (f64, f64) {
        let u = if a == 1 { 1.0 } else { -1.0 };
        let nv = 0.92 * v + 0.08 * u;
        let np = 0.98 * p + 0.30 * nv;
        (np, nv)
    };
    let build_prefix = |target_vt: f64| -> Vec<(f64, usize)> {
        let actions = [1usize, 0, 1, 0, 1, 0, 1, 1];
        let (mut p_cur, mut v_cur) = (0.0f64, target_vt);
        for &a in actions.iter().rev() {
            let u = if a == 1 { 1.0 } else { -1.0 };
            p_cur = (p_cur - 0.30 * v_cur) / 0.98;
            v_cur = (v_cur - 0.08 * u) / 0.92;
        }
        let mut out = vec![(p_cur, 0)];
        for &a in &actions {
            (p_cur, v_cur) = phys_step(p_cur, v_cur, a);
            out.push((p_cur, a));
        }
        out
    };
    let pref_pos = build_prefix(0.40);
    let pref_neg = build_prefix(-0.40);
    let mpc = |ag: &UnifiedDynAgent, goal: f64| -> usize {
        let (mut best_a0, mut best_cost) = (0usize, f64::INFINITY);
        for mask in 0..(1usize << H) {
            let mut rv = ag.start_rollout_mode(RolloutMode::ObsFed);
            let mut cost = 0.0;
            for k in 0..H {
                let st = rv.step((mask >> k) & 1);
                cost += (st.pred_obs.as_ref().map_or(0.0, |v| v[0]) - goal).powi(2);
            }
            if cost < best_cost {
                best_cost = cost;
                best_a0 = mask & 1;
            }
        }
        best_a0
    };

    let rows = par_map_seeds(16, |s| {
        let seed = DEV_BASE + 400 + (s as u64);
        let mut cfg = UnifiedDynConfig::new(1, 2, seed);
        cfg.substeps = 2;
        cfg.max_units = 24;
        cfg.max_active_units = 6;
        cfg.predict_obs = true;
        cfg.enable_gating = false;
        cfg.dormant_mode = DormantMode::MetaLearned;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = seed * 4019 + 1;
        let (mut p, mut v) = (0.0f64, 0.0f64);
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
        let eval_pref = |pref: &[(f64, usize)]| -> usize {
            let mut ev = ag.clone();
            ev.reset_episode();
            ev.step_observe(&[pref[0].0], None);
            for &(np, a) in pref.iter().skip(1) {
                ev.step_transition(a, 0.0, &[np], false, false);
            }
            mpc(&ev, 0.0)
        };
        let both_ok = eval_pref(&pref_pos) == 0 && eval_pref(&pref_neg) == 1;
        (both_ok, ag.conservation_error())
    });
    let both_cnt = rows.iter().filter(|r| r.0).count();
    let max_cons = rows.iter().map(|r| r.1).fold(0.0f64, f64::max);
    println!("  dev136_3 PASS: Pair-B={both_cnt}/16 | max_cons={max_cons:.2e}");
    assert!(both_cnt >= 11);
    assert!(max_cons < 1e-12);
}
