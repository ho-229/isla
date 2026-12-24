//! Stage 13.10 Development Suite (`867000..=870999`, strictly disjoint from unseen confirmatory
//! seeds `32200..=32247`): Single-Owner `RewardReadout` (`Off` / `BdK1LocalOrigin` /
//! `BdK2OverlapOrigin`), Unified `OrgShadow`-Only External Admission (`FreeSlotJoin == 0`),
//! Twin-Safe Orthogonal Carryover, & Raw-Reward Proposal Alignment.

use isla_core::{
    ActionEffectMode::{self, BdK1LocalOrigin, BdK2OverlapOrigin, Off},
    DormantMode, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig,
};
use isla_lab::embodied_l4::{
    ControllerKind, ExtLedgerStats, L4_FUTURE_STEPS, L4_TRAIN_STEPS, L4Future,
    make_l4_agent_config, rng_f64, rng_u64, run_l4_future, select_action, train_l4,
};
use isla_lab::par_map_seeds;

const MODES: [ActionEffectMode; 3] = [Off, BdK1LocalOrigin, BdK2OverlapOrigin];
const N16: usize = 16;
const DEV_BASE: u64 = 869_000;

#[inline]
fn bit(rng: &mut u64) -> f64 {
    if rng_f64(rng) < 0.5 { 1.0 } else { -1.0 }
}

fn create_2act(seed: u64, mode: ActionEffectMode) -> UnifiedDynAgent {
    let mut c = UnifiedDynConfig::new(2, 2, seed);
    c.substeps = 1;
    c.max_active_units = 1;
    c.max_units = 2;
    c.enable_evolution = false;
    c.enable_gating = false;
    c.enable_org_shadow = true;
    c.enable_adaptive_rls = true;
    c.enable_directional_forgetting = true;
    c.action_effect_mode = mode;
    UnifiedDynAgent::new(c)
}

fn add_obs_unit(ag: &mut UnifiedDynAgent, i: usize, active: bool) -> u64 {
    ag.add_unit(
        SignedSrc::new(Src::Obs(i), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        1.0,
        active,
    )
}

fn slope(ag: &UnifiedDynAgent, id: u64, a: usize) -> f64 {
    let mut z = ag.clone();
    z.set_unit_state(id, 1.0);
    let hi = z.raw_reward_query(a);
    z.set_unit_state(id, -1.0);
    (hi - z.raw_reward_query(a)) / 2.0
}

#[test]
fn dev1310_1_hard_readout_origin_preview_shadow_and_relabeling_contracts() {
    // 1a. Bit-exact fixed origin on unexecuted action + strict policy validation
    for mode in MODES {
        for dormant_mode in [DormantMode::Off, DormantMode::MetaLearned] {
            let make_trained = || {
                let mut c = UnifiedDynConfig::new(2, 2, DEV_BASE);
                c.substeps = 1;
                c.max_active_units = 2;
                c.max_units = 2;
                c.enable_evolution = false;
                c.enable_gating = false;
                c.enable_adaptive_rls = true;
                c.enable_directional_forgetting = true;
                c.dormant_mode = dormant_mode;
                c.action_effect_mode = mode;
                let mut ag = UnifiedDynAgent::new(c);
                ag.step_observe(&[0.0, 0.0], None);
                for t in 0..256 {
                    let a = t & 1;
                    let r = if a == 0 { 0.2 } else { 0.4 };
                    ag.step_transition_with_policy(
                        a,
                        Some(&[0.5, 0.5]),
                        r,
                        &[0.0, 0.0],
                        false,
                        true,
                    );
                }
                ag
            };
            for (tag, ps, expect_ev_inc) in [
                ("det_[0,1]", Some([0.0, 1.0]), false),
                ("missing_None", None, false),
                ("invalid_[0,0]", Some([0.0, 0.0]), false),
                ("invalid_neg", Some([-0.2, 1.2]), false),
                ("invalid_impossible", Some([1.0, 0.0]), false),
                ("overlap_[0.5,0.5]", Some([0.5, 0.5]), true),
            ] {
                let mut ag = make_trained();
                let k0_pre = ag.reward_origin(0);
                let q0_pre = ag.query_reward(0);
                let ev_pre = ag.causal_contrast_evidence();
                for _ in 0..200 {
                    ag.step_transition_with_policy(
                        1,
                        ps.as_ref().map(|x| x.as_slice()),
                        0.8,
                        &[0.0, 0.0],
                        false,
                        true,
                    );
                }
                assert_eq!(
                    ag.reward_origin(0).to_bits(),
                    k0_pre.to_bits(),
                    "{mode:?}/{dormant_mode:?}/{tag}: unexecuted a0 origin drifted"
                );
                assert_eq!(
                    ag.query_reward(0).to_bits(),
                    q0_pre.to_bits(),
                    "{mode:?}/{dormant_mode:?}/{tag}: unexecuted a0 query drifted"
                );
                assert!((ag.reward_origin(1) - 0.8).abs() < 0.05);
                if mode != Off {
                    if expect_ev_inc {
                        assert!(ag.causal_contrast_evidence().0 > ev_pre.0);
                    } else {
                        assert_eq!(ag.causal_contrast_evidence().0, ev_pre.0);
                    }
                }
            }
        }
    }

    // 1b. Exact per-action empirical Sigma_a drop perturbation preview & shadow origin lock
    for mode in MODES {
        for w in [[0.4, 0.4], [-0.4, 0.4], [0.1, 0.4], [0.4, 0.1]] {
            for seed in DEV_BASE..DEV_BASE + 8 {
                let mut ag = create_2act(seed, mode);
                let id = add_obs_unit(&mut ag, 0, true);
                let mut rng = seed * 9431 + 19;
                let mut x = bit(&mut rng);
                ag.step_observe(&[x, 0.0], None);
                for _ in 0..1024 {
                    let a = usize::from(rng_f64(&mut rng) < 0.5);
                    let r = 0.5 + w[a] * x;
                    x = bit(&mut rng);
                    ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &[x, 0.0], false, true);
                }
                let v = ag.preview_org_drop_perturbation(&[id]);
                let obs = [slope(&ag, id, 0).powi(2), slope(&ag, id, 1).powi(2)];
                let dx = (obs[0] - v[0].deployed_pert_old)
                    .abs()
                    .max((obs[1] - v[1].deployed_pert_old).abs());
                assert!(dx <= 1e-8, "preview mismatch {mode:?} dx={dx:.3e}");
            }
        }

        // Shadow origin lock across active proposal steps
        let rows = par_map_seeds(N16, |i| {
            let seed = DEV_BASE + i as u64;
            let mut ag = create_2act(seed, mode);
            add_obs_unit(&mut ag, 0, false);
            let mut rng = seed * 9431 + 19;
            let mut x = [bit(&mut rng), bit(&mut rng)];
            ag.step_observe(&x, None);
            for _ in 0..1024 {
                let a = usize::from(rng_f64(&mut rng) < 0.5);
                let r = 0.5 + 0.4 * x[0];
                x = [bit(&mut rng), bit(&mut rng)];
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &x, false, true);
            }
            add_obs_unit(&mut ag, 1, false);
            let mut seen = 0usize;
            let mut mm = 0usize;
            for _ in 0..1024 {
                let a = usize::from(rng_f64(&mut rng) < 0.5);
                let r = 0.5 + 0.05 * x[0] + (a as f64 * 2.0 - 1.0) * 0.40 * x[1];
                x = [bit(&mut rng), bit(&mut rng)];
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &x, false, true);
                if ag.stats().swaps_total > 0 {
                    break;
                }
                if let Some((bit_eq, _)) = ag.shadow_origin_audit() {
                    seen += 1;
                    if !bit_eq {
                        mm += 1;
                    }
                }
            }
            (
                seen,
                mm,
                ag.stats().swaps_total,
                ag.stats().ext_free_joins_total,
            )
        });
        assert!(
            rows.iter()
                .all(|r| r.0 > 0 && r.1 == 0 && r.2 > 0 && r.3 == 0)
        );

        // 1c. High-greedy 99.5%/0.5% collinear stability lock (zero blowup)
        let mut c = UnifiedDynConfig::new(3, 2, 869_001);
        c.substeps = 1;
        c.max_active_units = 4;
        c.max_units = 4;
        c.enable_evolution = false;
        c.enable_gating = false;
        c.enable_adaptive_rls = true;
        c.enable_directional_forgetting = true;
        c.action_effect_mode = mode;
        let mut ag = UnifiedDynAgent::new(c);
        for d in 0..3 {
            add_obs_unit(&mut ag, d, true);
        }
        ag.step_observe(&[-0.99, -0.99, 0.0], None);
        let mut rng = 869_001u64.wrapping_mul(6364136223846793005).wrapping_add(1);
        for t in 0..512 {
            let ps = [0.005, 0.995];
            let act = usize::from(rng_f64(&mut rng) < ps[1]);
            let r = if t % 3 == 0 { 1.0 } else { 0.0 };
            let n = [
                -1.0 + 0.02 * rng_f64(&mut rng),
                -1.0 + 0.02 * rng_f64(&mut rng),
                2.0 * rng_f64(&mut rng) - 1.0,
            ];
            ag.step_transition_with_policy(act, Some(&ps), r, &n, false, true);
            assert!(ag.reward_origin(0).abs() < 5.0 && ag.reward_origin(1).abs() < 5.0);
            assert!(ag.raw_reward_query(0).abs() < 5.0 && ag.raw_reward_query(1).abs() < 5.0);
        }
    }
}

#[test]
fn dev1310_2_nonzero_mean_p2_free_slot_and_partial_cov_contract() {
    for mode in MODES {
        // Part A: Free-Slot (`cap=2`): `p` fixed active, `p^2` inactive in pool.
        // True reward `r(p) = 0.41 + 0.60*p - p^2` on `p in [0, 0.6]` (non-zero-mean quadratic).
        let rows = par_map_seeds(N16, |i| {
            let seed = DEV_BASE + i as u64;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 3;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_org_shadow = true;
            cfg.enable_adaptive_rls = true;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = DormantMode::Off;
            cfg.action_effect_mode = mode;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _up = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let mut rng = seed * 7717 + 19;
            let draw = |r: &mut u64| [0.6 * rng_f64(r), bit(r)];
            let mut o = draw(&mut rng);
            ag.step_observe(&o, None);
            for _ in 0..512usize {
                let a = usize::from(rng_f64(&mut rng) < 0.5);
                let r = 0.41 + 0.60 * o[0] - o[0] * o[0];
                o = draw(&mut rng);
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            }
            let p2 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut mse_tail = 0.0;
            for t in 0..2_048usize {
                let a = usize::from(rng_f64(&mut rng) < 0.5);
                let r = 0.41 + 0.60 * o[0] - o[0] * o[0];
                if t >= 1_536 {
                    mse_tail += (ag.raw_reward_query(a) - r).powi(2);
                }
                o = draw(&mut rng);
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            }
            let entered = ag.units().iter().any(|u| u.id == p2 && u.ext_grounded);
            let st = ag.stats();
            (
                entered,
                st.org_add_commits,
                st.ext_free_joins_total,
                mse_tail / 512.0,
            )
        });
        assert!(
            rows.iter()
                .all(|r| r.0 && r.1 >= 1 && r.2 == 0 && r.3 < 0.005),
            "{mode:?}: free-slot p^2 failed"
        );

        // Part B: Full-Cap (`cap=2`): `p` fixed active + `un` warmed active; `p^2` swaps in
        // after `A0` runs 16 steps inside the active proposal and stops forever -> zero origin drift!
        let sw_rows = par_map_seeds(N16, |i| {
            let seed = DEV_BASE + i as u64;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 4;
            cfg.max_active_units = 2;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_org_shadow = true;
            cfg.enable_adaptive_rls = true;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = DormantMode::Off;
            cfg.action_effect_mode = mode;
            let mut ag = UnifiedDynAgent::new(cfg);
            let _up = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                true,
            );
            let un = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9431 + 31;
            let draw = |r: &mut u64| [0.6 * rng_f64(r), bit(r)];
            let mut o = draw(&mut rng);
            ag.step_observe(&o, None);
            for _ in 0..768usize {
                let a = usize::from(rng_f64(&mut rng) < 0.5);
                let r = 0.41 + 0.60 * o[0] - o[0] * o[0] + 0.35 * o[1];
                o = draw(&mut rng);
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            }
            let un_act = ag.units().iter().any(|u| u.id == un && u.ext_grounded);
            let up2 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                1.0,
                false,
            );
            let sw0 = ag.stats().swaps_total;
            for _ in 0..64usize {
                let r = 0.41 + 0.60 * o[0] - o[0] * o[0];
                o = draw(&mut rng);
                ag.step_transition_with_policy(1, Some(&[0.0, 1.0]), r, &o, false, true);
                if ag.shadow_origin_audit().is_some() {
                    break;
                }
            }
            for _ in 0..16usize {
                let r = 0.41 + 0.60 * o[0] - o[0] * o[0];
                o = draw(&mut rng);
                ag.step_transition_with_policy(0, Some(&[1.0, 0.0]), r, &o, false, true);
            }
            let k0_ref = ag.reward_origin(0);
            let mut drifted = false;
            for _ in 0..2_048usize {
                let r = 0.41 + 0.60 * o[0] - o[0] * o[0];
                o = draw(&mut rng);
                ag.step_transition_with_policy(1, Some(&[0.0, 1.0]), r, &o, false, true);
                if ag.reward_origin(0).to_bits() != k0_ref.to_bits() {
                    drifted = true;
                }
                if ag.stats().swaps_total > sw0
                    && ag.units().iter().any(|u| u.id == up2 && u.ext_grounded)
                {
                    break;
                }
            }
            let sw = ag.stats().swaps_total > sw0
                && ag.units().iter().any(|u| u.id == up2 && u.ext_grounded);
            (un_act, drifted, sw)
        });
        assert!(
            sw_rows.iter().all(|r| r.0 && !r.1),
            "{mode:?}: A0 origin drifted!"
        );
        if mode != Off {
            let sw_cnt = sw_rows.iter().filter(|r| r.2).count();
            assert!(sw_cnt >= 10, "{mode:?}: p2 swaps={sw_cnt}/{N16}");
        }
    }
}

#[test]
fn dev1310_3_carryover_adversarial_attacks_relabeling_and_scale_invariance() {
    // 3a. Correlated bystander carryover attack across rho={0.00, 0.38, 0.45, 1.00}
    for &rho in &[0.0f64, 0.38, 0.45, 1.00] {
        let s = (1.0 - rho * rho).max(0.0).sqrt();
        let rows = par_map_seeds(N16, |i| {
            let seed = DEV_BASE + i as u64;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 6;
            cfg.max_active_units = 4;
            cfg.enable_evolution = false;
            cfg.enable_org_shadow = true;
            cfg.enable_action_value = true;
            cfg.action_effect_mode = BdK2OverlapOrigin;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = add_obs_unit(&mut ag, 0, false);
            let u1 = add_obs_unit(&mut ag, 1, false);
            let mut rng = seed * 6364136223846793005 + 17;
            let draw = |r: &mut u64| {
                let x0 = bit(r);
                let z = bit(r);
                [x0, (rho * x0 + s * z).clamp(-1.0, 1.0)]
            };
            let mut o = draw(&mut rng);
            ag.step_observe(&o, None);
            let mut u1_ever = false;
            for _ in 0..1_500usize {
                let a = (rng_u64(&mut rng) & 1) as usize;
                let r = if a == 1 { o[0] } else { -o[0] };
                o = draw(&mut rng);
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
                if ag.units().iter().any(|u| u.id == u1 && u.ext_grounded) {
                    u1_ever = true;
                }
            }
            let u0_end = ag.units().iter().any(|u| u.id == u0 && u.ext_grounded);
            (u0_end, u1_ever)
        });
        assert!(
            rows.iter().all(|r| r.0 && !r.1),
            "bystander entered at rho={rho}"
        );
    }

    // 3b. 1 real signal + 15 pure noise units competing across carryover
    let n15 = par_map_seeds(N16, |i| {
        let seed = DEV_BASE + i as u64;
        let mut cfg = UnifiedDynConfig::new(16, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 20;
        cfg.max_active_units = 6;
        cfg.enable_evolution = false;
        cfg.enable_org_shadow = true;
        cfg.enable_action_value = true;
        cfg.action_effect_mode = BdK2OverlapOrigin;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = add_obs_unit(&mut ag, 0, false);
        for d in 1..16 {
            add_obs_unit(&mut ag, d, false);
        }
        let mut rng = seed * 99991 + 29;
        let mut o: [f64; 16] = std::array::from_fn(|_| bit(&mut rng));
        ag.step_observe(&o, None);
        let mut noise_ever = false;
        for _ in 0..3_072usize {
            let a = (rng_u64(&mut rng) & 1) as usize;
            let r = if a == 1 { 0.7 * o[0] } else { -0.7 * o[0] } + 0.3 * bit(&mut rng);
            o = std::array::from_fn(|_| bit(&mut rng));
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            if ag.units().iter().any(|u| u.id != u0 && u.ext_grounded) {
                noise_ever = true;
            }
        }
        (
            ag.units().iter().any(|u| u.id == u0 && u.ext_grounded),
            noise_ever,
        )
    });
    assert!(n15.iter().all(|r| r.0 && !r.1));

    // 3c. Reward scale invariance (1e-3x / 1x / 1e+3x) & action relabeling symmetry across carryover
    let run_scale = |rs: f64| {
        par_map_seeds(N16, |i| {
            let seed = DEV_BASE + i as u64;
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 6;
            cfg.max_active_units = 4;
            cfg.enable_evolution = false;
            cfg.enable_org_shadow = true;
            cfg.enable_action_value = false;
            cfg.action_effect_mode = BdK2OverlapOrigin;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_obs_unit(&mut ag, 0, false);
            add_obs_unit(&mut ag, 1, false);
            let mut rng = seed * 6364136223846793005 + 1;
            let mut o = [bit(&mut rng), bit(&mut rng)];
            ag.step_observe(&o, None);
            let (mut t1, mut t2) = (9999usize, 9999usize);
            for t in 0..900usize {
                let r = rs * (0.7 * o[0] + 0.7 * o[1]);
                o = [bit(&mut rng), bit(&mut rng)];
                ag.step_transition_with_policy(1, Some(&[0.0, 1.0]), r, &o, false, true);
                let n = ag.units().iter().filter(|u| u.ext_grounded).count();
                if n >= 1 && t1 == 9999 {
                    t1 = t;
                }
                if n >= 2 && t2 == 9999 {
                    t2 = t;
                }
            }
            (t1, t2, ag.raw_reward_query(1) / rs)
        })
    };
    let s1 = run_scale(1.0);
    for rs in [1e-3, 1e3] {
        let sc = run_scale(rs);
        for (a, b) in s1.iter().zip(sc.iter()) {
            assert!(a.1 < 9999 && a.0 == b.0 && a.1 == b.1 && (a.2 - b.2).abs() < 1e-12);
        }
    }

    // 3d. Asymmetric 7.5%/92.5% action relabeling symmetry across carryover
    let rel = par_map_seeds(N16, |i| {
        let seed = DEV_BASE + i as u64;
        let mk = || {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 6;
            cfg.max_active_units = 4;
            cfg.enable_evolution = false;
            cfg.enable_org_shadow = true;
            cfg.enable_action_value = true;
            cfg.action_effect_mode = BdK2OverlapOrigin;
            let mut ag = UnifiedDynAgent::new(cfg);
            add_obs_unit(&mut ag, 0, false);
            add_obs_unit(&mut ag, 1, false);
            ag
        };
        let (mut a1, mut a2) = (mk(), mk());
        let mut rng = seed * 31_337 + 99;
        let mut o = [bit(&mut rng), bit(&mut rng)];
        a1.step_observe(&o, None);
        a2.step_observe(&o, None);
        let mut max_d = 0.0f64;
        let mut div = false;
        for _ in 0..1_000usize {
            let pa = usize::from(rng_f64(&mut rng) < 0.925);
            let r = if pa == 1 {
                0.6 * (o[0] + o[1])
            } else {
                -0.6 * (o[0] + o[1])
            };
            o = [bit(&mut rng), bit(&mut rng)];
            a1.step_transition_with_policy(pa, Some(&[0.075, 0.925]), r, &o, false, true);
            a2.step_transition_with_policy(1 - pa, Some(&[0.925, 0.075]), r, &o, false, true);
            let g1: Vec<u64> = a1
                .units()
                .into_iter()
                .filter(|u| u.ext_grounded)
                .map(|u| u.id)
                .collect();
            let g2: Vec<u64> = a2
                .units()
                .into_iter()
                .filter(|u| u.ext_grounded)
                .map(|u| u.id)
                .collect();
            if g1 != g2 {
                div = true;
            }
            max_d = max_d
                .max((a1.raw_reward_query(0) - a2.raw_reward_query(1)).abs())
                .max((a1.raw_reward_query(1) - a2.raw_reward_query(0)).abs());
        }
        (
            a1.units().iter().filter(|u| u.ext_grounded).count() == 2,
            div,
            max_d,
        )
    });
    assert!(rel.iter().all(|r| r.0 && !r.1 && r.2 == 0.0));
}

#[test]
fn dev1310_4_unified_ext_ledger_zero_free_slot_l4_smoke() {
    const N8: usize = 8;
    const BASE: u64 = 867_000;
    for &(mode, label) in &[(Off, "Off"), (BdK2OverlapOrigin, "BdK2")] {
        let rows = par_map_seeds(N8, |s| {
            let seed = BASE + (s as u64);
            let (ckpt, mut tot_ledger) = if mode == Off {
                train_l4(
                    seed,
                    false,
                    false,
                    ControllerKind::MpcH3PrefixReuse,
                    L4_TRAIN_STEPS,
                )
            } else {
                let mut cfg = make_l4_agent_config(seed, false, false);
                cfg.action_effect_mode = mode;
                let mut ag = UnifiedDynAgent::new(cfg);
                let mut env = isla_lab::embodied_l4::L4TrainEnv::new(seed);
                let mut prng = isla_lab::embodied_l4::L4TrainEnv::initial_policy_rng(seed);
                let mut ledger = ExtLedgerStats::default();
                let mut prev = isla_lab::embodied_l4::ext_active_ids(&ag);
                ag.step_observe(env.obs(), None);
                for _ in 0..L4_TRAIN_STEPS {
                    let (act, probs) =
                        select_action(&ag, ControllerKind::MpcH3PrefixReuse, &mut prng);
                    let (obs, r) = env.step(act);
                    ag.step_transition_with_policy(act, Some(&probs), r, &obs, false, true);
                    let next = isla_lab::embodied_l4::ext_active_ids(&ag);
                    ledger.record_step(&prev, &next, &ag.stats().step_ext_transitions);
                    prev = next;
                }
                (ag, ledger)
            };
            let mut max_cons = ckpt.conservation_error();
            let mut nf3 = 0.0;
            for &fut in &L4Future::ALL {
                let (_, res) = run_l4_future(
                    &ckpt,
                    seed,
                    fut,
                    ControllerKind::MpcH3PrefixReuse,
                    L4_FUTURE_STEPS,
                );
                tot_ledger.merge(&res.ledger);
                max_cons = max_cons.max(res.conservation_err);
                if fut != L4Future::F3PureNoise {
                    nf3 += 0.25 * res.full_return;
                }
            }
            (tot_ledger, nf3, max_cons)
        });
        let mut agg = ExtLedgerStats::default();
        let mut nf3_sum = 0.0;
        let mut max_cons = 0.0f64;
        for (l, nf3, cons) in &rows {
            agg.merge(l);
            nf3_sum += *nf3;
            max_cons = max_cons.max(*cons);
        }
        let non_f3 = nf3_sum / (N8 as f64);
        eprintln!(
            "  dev1310_4 [{label}]: nonF3={non_f3:.4} | free_add={} org_add={} org_drop={} cone_evict={} | unattr=({},{}) dup={} | cons={max_cons:.2e}",
            agg.free_slot_adds,
            agg.org_shadow_adds,
            agg.org_shadow_drops,
            agg.cone_evict_drops,
            agg.unattributed_adds,
            agg.unattributed_drops,
            agg.duplicate_entries
        );
        assert_eq!(
            agg.free_slot_adds, 0,
            "expected ZERO free_slot_adds in {label}"
        );
        assert_eq!(agg.unattributed_adds, 0);
        assert_eq!(agg.unattributed_drops, 0);
        assert_eq!(agg.duplicate_entries, 0);
        assert_eq!(agg.cone_evict_drops, 0);
        assert!(agg.org_shadow_adds > 0 && agg.org_shadow_drops > 0);
        assert!(non_f3 >= 0.80, "{label} nonF3={non_f3:.4}");
        assert!(max_cons < 1e-12);
    }
}
