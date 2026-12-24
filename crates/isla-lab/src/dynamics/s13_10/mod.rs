//! Stage 13.10 Confirmatory Suite (`32200..=32247`, 48 Strictly Unseen Seeds):
//! Single-Owner `RewardReadout` (`Off` / `BdK1LocalOrigin` / `BdK2OverlapOrigin`),
//! Unified `OrgShadow`-Only External Admission (`FreeSlotJoin == 0`), Twin-Safe Orthogonal
//! Carryover, & Raw-Reward Proposal Alignment (`docs/SPEC-STAGE13.10.md`).

use isla_core::{
    ActionEffectMode::{BdK1LocalOrigin, BdK2OverlapOrigin, Off},
    DormantMode, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig,
};

mod part_b;

use super::{par_map_seeds, rng_f64, rng_sign, rng_u64};

pub(super) const S1310_SEED_BASE: u64 = 32_200;
pub(super) const N48: usize = 48;
pub(super) const N24: usize = 24;

fn sample_policy(ps: &[f64], s: &mut u64) -> usize {
    let mut u = rng_f64(s);
    for (i, &p) in ps.iter().enumerate() {
        if u < p || i + 1 == ps.len() {
            return i;
        }
        u -= p;
    }
    0
}

pub(super) fn mean_ci95(diffs: &[f64]) -> (f64, f64) {
    let n = diffs.len() as f64;
    if diffs.len() < 2 {
        return (diffs.first().copied().unwrap_or(0.0), 0.0);
    }
    let m = diffs.iter().sum::<f64>() / n;
    let var = diffs.iter().map(|d| (d - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, 1.96 * (var / n).sqrt())
}

fn run_r1310_1() -> bool {
    println!(
        "\n--- R1310-1: Single-Owner RewardReadout (Off/BdK1/BdK2) Free-Slot p^2, Partial-Cov Lock, & Action-Relabeling Symmetry ({S1310_SEED_BASE}..={}) ---",
        S1310_SEED_BASE + (N48 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    // 1a & 1b. Non-zero-mean p^2 free-slot admission (zero FreeSlotJoin) & full-cap A0=16->stop partial-cov swap
    for mode in [Off, BdK1LocalOrigin, BdK2OverlapOrigin] {
        let free_rows = par_map_seeds(N48, |s| {
            let seed = S1310_SEED_BASE + (s as u64);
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
            let draw = |r: &mut u64| [0.6 * rng_f64(r), rng_sign(r)];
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
                usize::from(entered),
                st.org_add_commits,
                st.ext_free_joins_total,
                mse_tail / 512.0,
                ag.conservation_error(),
            )
        });
        let ent: usize = free_rows.iter().map(|r| r.0).sum();
        let org_add: u64 = free_rows.iter().map(|r| r.1).sum();
        let fj: u64 = free_rows.iter().map(|r| r.2).sum();
        let mse = free_rows.iter().map(|r| r.3).sum::<f64>() / (N48 as f64);
        max_cons = max_cons.max(free_rows.iter().map(|r| r.4).fold(0.0f64, f64::max));
        println!(
            "  1a [{mode:<17?}] free_p2 entered={ent:>2}/{N48} org_adds={org_add} fj={fj} tail_MSE={mse:.6}"
        );
        ok &= ent == N48 && org_add >= N48 as u64 && fj == 0 && mse < 0.005;

        let part_rows = par_map_seeds(N48, |s| {
            let seed = S1310_SEED_BASE + (s as u64);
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
            let draw = |r: &mut u64| [0.6 * rng_f64(r), rng_sign(r)];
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
            (
                usize::from(un_act),
                usize::from(drifted),
                usize::from(sw),
                ag.conservation_error(),
            )
        });
        let ua: usize = part_rows.iter().map(|r| r.0).sum();
        let dr: usize = part_rows.iter().map(|r| r.1).sum();
        let sw: usize = part_rows.iter().map(|r| r.2).sum();
        max_cons = max_cons.max(part_rows.iter().map(|r| r.3).fold(0.0f64, f64::max));
        println!(
            "  1b [{mode:<17?}] full_cap A0=16->stop | un_act={ua:>2}/{N48} swaps={sw:>2}/{N48} a0_drift={dr}/{N48}"
        );
        ok &= ua == N48 && dr == 0;
        if mode != Off {
            ok &= sw >= 32;
        }
    }

    // 1c. Asymmetric 7.5%/92.5% action relabeling symmetry (0 <-> 1) across admission + carryover
    let rel_rows = par_map_seeds(N48, |s| {
        let seed = S1310_SEED_BASE + (s as u64);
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
            ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            ag
        };
        let (mut a1, mut a2) = (mk(), mk());
        let mut rng = seed * 31_337 + 99;
        let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
        a1.step_observe(&o, None);
        a2.step_observe(&o, None);
        let mut div = false;
        let mut max_d = 0.0f64;
        for _ in 0..1_000usize {
            let pa = usize::from(rng_f64(&mut rng) < 0.925);
            let r = if pa == 1 {
                0.6 * (o[0] + o[1])
            } else {
                -0.6 * (o[0] + o[1])
            };
            o = [rng_sign(&mut rng), rng_sign(&mut rng)];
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
            usize::from(a1.units().iter().filter(|u| u.ext_grounded).count() == 2),
            usize::from(div),
            max_d,
            a1.stats().ext_free_joins_total + a2.stats().ext_free_joins_total,
            a1.conservation_error().max(a2.conservation_error()),
        )
    });
    let both: usize = rel_rows.iter().map(|r| r.0).sum();
    let divs: usize = rel_rows.iter().map(|r| r.1).sum();
    let max_dq = rel_rows.iter().map(|r| r.2).fold(0.0f64, f64::max);
    let fj: u64 = rel_rows.iter().map(|r| r.3).sum();
    max_cons = max_cons.max(rel_rows.iter().map(|r| r.4).fold(0.0f64, f64::max));
    println!(
        "  1c [BdK2 Relabel 7.5%/92.5%] both={both}/{N48} mem_div={divs}/{N48} max_|dQ|={max_dq:.3e} fj={fj} cons={max_cons:.2e}"
    );
    ok &= both == N48 && divs == 0 && max_dq == 0.0 && fj == 0 && max_cons < 1e-12;
    println!("  R1310-1 RESULT: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn run_r1310_2() -> bool {
    println!(
        "\n--- R1310-2: Orthogonal Carryover Adversarial Attacks & Scale Invariance ({S1310_SEED_BASE}..={}) ---",
        S1310_SEED_BASE + (N48 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    // 2a. Correlated bystander carryover attack across 6 rho levels (6 x 48 = 288 runs)
    let mut tot_u1_ever = 0usize;
    let mut tot_u1_end = 0usize;
    for &rho in &[0.0f64, 0.30, 0.38, 0.45, 0.70, 1.00] {
        let sv = (1.0 - rho * rho).max(0.0).sqrt();
        let rows = par_map_seeds(N48, |s| {
            let seed = S1310_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 6;
            cfg.max_active_units = 4;
            cfg.enable_evolution = false;
            cfg.enable_org_shadow = true;
            cfg.enable_action_value = true;
            cfg.action_effect_mode = BdK2OverlapOrigin;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u0 = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u1 = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 6364136223846793005 + 17;
            let draw = |r: &mut u64| {
                let x0 = rng_sign(r);
                let z = rng_sign(r);
                [x0, (rho * x0 + sv * z).clamp(-1.0, 1.0)]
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
            let us = ag.units();
            (
                usize::from(us.iter().any(|u| u.id == u0 && u.ext_grounded)),
                usize::from(u1_ever),
                usize::from(us.iter().any(|u| u.id == u1 && u.ext_grounded)),
                ag.conservation_error(),
            )
        });
        let u0e: usize = rows.iter().map(|r| r.0).sum();
        let u1v: usize = rows.iter().map(|r| r.1).sum();
        let u1e: usize = rows.iter().map(|r| r.2).sum();
        max_cons = max_cons.max(rows.iter().map(|r| r.3).fold(0.0f64, f64::max));
        tot_u1_ever += u1v;
        tot_u1_end += u1e;
        println!(
            "  2a [Bystander rho={rho:4.2} R^2={:5.3}] u0_end={u0e:>2}/{N48} u1_ever={u1v:>2}/{N48} u1_end={u1e:>2}/{N48}",
            rho * rho
        );
        ok &= u0e == N48 && u1v <= 1 && u1e == 0;
    }
    ok &= tot_u1_ever <= 2 && tot_u1_end == 0;

    // 2b. 1 real signal + 15 pure noise units competing across carryover (4,096 steps)
    let n15 = par_map_seeds(N48, |s| {
        let seed = S1310_SEED_BASE + (s as u64);
        let mut cfg = UnifiedDynConfig::new(16, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 20;
        cfg.max_active_units = 6;
        cfg.enable_evolution = false;
        cfg.enable_org_shadow = true;
        cfg.enable_action_value = true;
        cfg.action_effect_mode = BdK2OverlapOrigin;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        for d in 1..16 {
            ag.add_unit(
                SignedSrc::new(Src::Obs(d), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
        }
        let mut rng = seed * 99991 + 29;
        let mut o: [f64; 16] = std::array::from_fn(|_| rng_sign(&mut rng));
        ag.step_observe(&o, None);
        let mut n_ever = false;
        for _ in 0..4_096usize {
            let a = (rng_u64(&mut rng) & 1) as usize;
            let r = if a == 1 { 0.7 * o[0] } else { -0.7 * o[0] } + 0.3 * rng_sign(&mut rng);
            o = std::array::from_fn(|_| rng_sign(&mut rng));
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            if ag.units().iter().any(|u| u.id != u0 && u.ext_grounded) {
                n_ever = true;
            }
        }
        let us = ag.units();
        (
            usize::from(us.iter().any(|u| u.id == u0 && u.ext_grounded)),
            usize::from(n_ever),
            usize::from(us.iter().any(|u| u.id != u0 && u.ext_grounded)),
            ag.conservation_error(),
        )
    });
    let u0_ok: usize = n15.iter().map(|r| r.0).sum();
    let nev: usize = n15.iter().map(|r| r.1).sum();
    let nen: usize = n15.iter().map(|r| r.2).sum();
    max_cons = max_cons.max(n15.iter().map(|r| r.3).fold(0.0f64, f64::max));
    println!(
        "  2b [1 Signal + 15 Noise] u0_end={u0_ok}/{N48} noise_ever={nev}/{N48} noise_end={nen}/{N48}"
    );
    ok &= u0_ok == N48 && nev <= 1 && nen == 0;

    // 2c. Non-zero-mean pure white noise (r=0.75+-0.5, o=0.60+-0.40, 4,096 steps)
    let wn = par_map_seeds(N48, |s| {
        let seed = S1310_SEED_BASE + (s as u64);
        let mut cfg = isla_lab::embodied_l4::make_l4_agent_config(seed, false, false);
        cfg.obs_dim = 8;
        cfg.action_effect_mode = BdK2OverlapOrigin;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut rng = seed * 17_389 + 53;
        let draw = |r: &mut u64| -> [f64; 8] { std::array::from_fn(|_| 0.60 + 0.40 * rng_sign(r)) };
        ag.step_observe(&draw(&mut rng), None);
        let mut ever = false;
        for _ in 0..4_096usize {
            let a = (rng_u64(&mut rng) & 1) as usize;
            let r = 0.75 + 0.50 * rng_sign(&mut rng);
            let o = draw(&mut rng);
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
            if ag.units().iter().any(|u| u.ext_grounded) {
                ever = true;
            }
        }
        let end = ag.units().iter().filter(|u| u.ext_grounded).count();
        let st = ag.stats();
        (
            usize::from(!ever),
            usize::from(end == 0),
            st.ext_free_joins_total,
            st.org_add_commits + st.swaps_total,
            ag.conservation_error(),
        )
    });
    let sil: usize = wn.iter().map(|r| r.0).sum();
    let emp: usize = wn.iter().map(|r| r.1).sum();
    let fj: u64 = wn.iter().map(|r| r.2).sum();
    let cm: u64 = wn.iter().map(|r| r.3).sum();
    max_cons = max_cons.max(wn.iter().map(|r| r.4).fold(0.0f64, f64::max));
    println!(
        "  2c [Non-Zero-Mean WN] ever_silent={sil}/{N48} end_empty={emp}/{N48} fj={fj} adds+sw={cm}"
    );
    ok &= sil >= N48 - 1 && emp == N48 && fj == 0;

    // 2d. Reward scale invariance (1e-3x, 1x, 1e+3x) across carryover
    let run_scale = |rs: f64| {
        par_map_seeds(N48, |s| {
            let seed = S1310_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 6;
            cfg.max_active_units = 4;
            cfg.enable_evolution = false;
            cfg.enable_org_shadow = true;
            cfg.enable_action_value = false;
            cfg.action_effect_mode = BdK2OverlapOrigin;
            let mut ag = UnifiedDynAgent::new(cfg);
            ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 6364136223846793005 + 1;
            let mut o = [rng_sign(&mut rng), rng_sign(&mut rng)];
            ag.step_observe(&o, None);
            let (mut t1, mut t2) = (9999usize, 9999usize);
            for t in 0..900usize {
                let r = rs * (0.7 * o[0] + 0.7 * o[1]);
                o = [rng_sign(&mut rng), rng_sign(&mut rng)];
                ag.step_transition_with_policy(1, Some(&[0.0, 1.0]), r, &o, false, true);
                let n = ag.units().iter().filter(|u| u.ext_grounded).count();
                if n >= 1 && t1 == 9999 {
                    t1 = t;
                }
                if n >= 2 && t2 == 9999 {
                    t2 = t;
                }
            }
            (t1, t2, ag.raw_reward_query(1) / rs, ag.conservation_error())
        })
    };
    let base = run_scale(1.0);
    for (tag, rs) in [("r=1e-3x", 1e-3), ("r=1e+3x", 1e3)] {
        let cur = run_scale(rs);
        let both = cur.iter().filter(|r| r.1 < 9999).count();
        let exact = cur
            .iter()
            .zip(base.iter())
            .filter(|(a, b)| a.0 == b.0 && a.1 == b.1)
            .count();
        let max_dp = cur
            .iter()
            .zip(base.iter())
            .map(|(a, b)| (a.2 - b.2).abs())
            .fold(0.0f64, f64::max);
        max_cons = max_cons.max(cur.iter().map(|r| r.3).fold(0.0f64, f64::max));
        println!(
            "  2d [Scale {tag}] both={both}/{N48} exact_steps={exact}/{N48} max_|dpred|={max_dp:.3e}"
        );
        ok &= both == N48 && exact == N48 && max_dp < 1e-12;
    }

    ok &= max_cons < 1e-12;
    println!(
        "  R1310-2 RESULT: {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn run_r1310_3() -> bool {
    println!(
        "\n--- R1310-3: Cold/Mature White-Noise Silence & DEV135-6 Dormant Template Protection ({S1310_SEED_BASE}..={}) ---",
        S1310_SEED_BASE + (N48 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    // 3a. Cold 4,096-step WN under BdK2OverlapOrigin
    let cold = par_map_seeds(N48, |s| {
        let seed = S1310_SEED_BASE + (s as u64);
        let mut cfg = isla_lab::embodied_l4::make_l4_agent_config(seed, false, false);
        cfg.obs_dim = 8;
        cfg.action_effect_mode = BdK2OverlapOrigin;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut rng = seed * 12_347 + 9;
        let draw = |r: &mut u64| -> [f64; 8] { std::array::from_fn(|_| rng_sign(r)) };
        ag.step_observe(&draw(&mut rng), None);
        let mut ever = false;
        for _ in 0..4_096usize {
            let a = (rng_u64(&mut rng) & 1) as usize;
            let r = 0.5 + 0.5 * rng_sign(&mut rng);
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &draw(&mut rng), false, true);
            if ag.units().iter().any(|u| u.ext_grounded) {
                ever = true;
            }
        }
        let end = ag.units().iter().filter(|u| u.ext_grounded).count();
        let st = ag.stats();
        (
            usize::from(!ever),
            usize::from(end == 0),
            st.ext_free_joins_total,
            st.org_add_commits + st.swaps_total,
            ag.conservation_error(),
        )
    });
    let c_sil: usize = cold.iter().map(|r| r.0).sum();
    let c_emp: usize = cold.iter().map(|r| r.1).sum();
    let c_fj: u64 = cold.iter().map(|r| r.2).sum();
    let c_cm: u64 = cold.iter().map(|r| r.3).sum();
    max_cons = max_cons.max(cold.iter().map(|r| r.4).fold(0.0f64, f64::max));
    println!(
        "  3a [Cold WN 4k, BdK2] ever_silent={c_sil}/{N48} end_empty={c_emp}/{N48} fj={c_fj} adds+sw={c_cm}"
    );
    ok &= c_sil >= N48 - 1 && c_emp == N48 && c_fj == 0;

    // 3b. Mature 4,096 learn -> 4,096 WN under BdK2OverlapOrigin
    let mat = par_map_seeds(N48, |s| {
        let seed = S1310_SEED_BASE + (s as u64);
        let mut cfg = isla_lab::embodied_l4::make_l4_agent_config(seed, false, false);
        cfg.obs_dim = 8;
        cfg.action_effect_mode = BdK2OverlapOrigin;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut rng = seed * 23_459 + 19;
        let draw = |r: &mut u64| -> [f64; 8] { std::array::from_fn(|_| rng_sign(r)) };
        let mut o = draw(&mut rng);
        ag.step_observe(&o, None);
        for _ in 0..4_096usize {
            let a = (rng_u64(&mut rng) & 1) as usize;
            let u = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.5 * u * (o[0] * o[1]);
            o = draw(&mut rng);
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
        }
        let g_pre = ag.units().iter().filter(|u| u.ext_grounded).count();
        let st0 = ag.stats();
        for _ in 0..4_096usize {
            let a = (rng_u64(&mut rng) & 1) as usize;
            let r = 0.5 + 0.5 * rng_sign(&mut rng);
            o = draw(&mut rng);
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &o, false, true);
        }
        let g_post = ag.units().iter().filter(|u| u.ext_grounded).count();
        let st1 = ag.stats();
        (
            g_pre,
            g_post,
            st1.ext_free_joins_total,
            (st1.org_add_commits - st0.org_add_commits) + (st1.swaps_total - st0.swaps_total),
            st1.org_drop_commits - st0.org_drop_commits,
            ag.conservation_error(),
        )
    });
    let mg0 = mat.iter().map(|r| r.0 as f64).sum::<f64>() / (N48 as f64);
    let mg1 = mat.iter().map(|r| r.1 as f64).sum::<f64>() / (N48 as f64);
    let m_fj: u64 = mat.iter().map(|r| r.2).sum();
    let m_as: u64 = mat.iter().map(|r| r.3).sum();
    let m_dr: u64 = mat.iter().map(|r| r.4).sum();
    max_cons = max_cons.max(mat.iter().map(|r| r.5).fold(0.0f64, f64::max));
    println!(
        "  3b [Mature WN 4k->4k, BdK2] mean_G0={mg0:.2}->{mg1:.2} fj={m_fj} wn_adds+sw={m_as} wn_drops={m_dr}"
    );
    ok &= m_fj == 0 && m_as <= 2 && mg1 <= 0.5 * mg0;

    // 3c. DEV135-6 Dormant WN protection (Anisotropic & MetaLearned, 48 unseen seeds)
    for dmode in [DormantMode::Anisotropic, DormantMode::MetaLearned] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S1310_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(10, 4, seed);
            cfg.substeps = 2;
            cfg.max_units = 24;
            cfg.max_active_units = 2;
            cfg.enable_gating = false;
            cfg.enable_directional_forgetting = true;
            cfg.dormant_mode = dmode;
            cfg.alpha_pool = vec![1.0];
            let mut ag = UnifiedDynAgent::new(cfg);
            let mut er = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1356;
            let mut pr = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x6789;
            let mk_obs = |r: &mut u64| -> [f64; 10] { std::array::from_fn(|_| rng_sign(r)) };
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
                    let ok_a = (u.j.src == Src::Obs(0) && u.k.src == Src::Obs(1))
                        || (u.j.src == Src::Obs(1) && u.k.src == Src::Obs(0));
                    ok_a.then(|| (u.id, ag.unit_consolidated_weights(u.id).unwrap()))
                });
            let mut react = false;
            for _ in 0..4_096usize {
                let (ps, _) = ag.query_action_policy(0.25);
                let act = sample_policy(&ps, &mut pr);
                let r = rng_sign(&mut er);
                let next_obs = mk_obs(&mut er);
                ag.step_transition_with_policy(act, Some(&ps), r, &next_obs, false, true);
                obs = next_obs;
                if let Some((aid, _)) = a_dorm.as_ref()
                    && ag.units().iter().any(|u| u.id == *aid && u.c > 0.0)
                {
                    react = true;
                }
            }
            let fc = ag.dormant_meta().certified_returns > pre_certs;
            let rw = a_dorm.as_ref().is_some_and(|(aid, wm_pre)| {
                !react
                    && ag.unit_consolidated_weights(*aid).is_some_and(|wm_post| {
                        wm_pre
                            .iter()
                            .zip(wm_post.iter())
                            .any(|(x, y)| (x - y).abs() > 1e-12)
                    })
            });
            let clr = ag.stats().active_unit_count == 0;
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
            (
                usize::from(fc),
                usize::from(react),
                usize::from(rw),
                usize::from(clr),
                sum32 / 32.0,
                ag.conservation_error(),
            )
        });
        let fc_s: usize = rows.iter().map(|r| r.0).sum();
        let ra_s: usize = rows.iter().map(|r| r.1).sum();
        let rw_s: usize = rows.iter().map(|r| r.2).sum();
        let clr_s: usize = rows.iter().map(|r| r.3).sum();
        let m32 = rows.iter().map(|r| r.4).sum::<f64>() / (N48 as f64);
        max_cons = max_cons.max(rows.iter().map(|r| r.5).fold(0.0f64, f64::max));
        println!(
            "  3c [DEV135-6 {dmode:?}] fc={fc_s}/{N48} react={ra_s}/{N48} rw={rw_s}/{N48} clr={clr_s}/{N48} m32={m32:+.4}"
        );
        ok &= fc_s == 0 && ra_s <= 2 && rw_s == 0 && clr_s >= 44 && m32 >= 0.20;
    }

    ok &= max_cons < 1e-12;
    println!(
        "  R1310-3 RESULT: {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn run_r1310_4() -> bool {
    println!(
        "\n--- R1310-4: Stage 13.9 Core Deployment Consistency Carry-Forward ({S1310_SEED_BASE}..={}) ---",
        S1310_SEED_BASE + (N48 as u64) - 1
    );
    let mut ok = true;
    let mut max_cons = 0.0f64;

    // 4a. Non-zero gamma=0.8 opposite-mean-shift swaps on Off & BdK2OverlapOrigin
    for mode in [Off, BdK2OverlapOrigin] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S1310_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 1;
            cfg.gamma = 0.8;
            cfg.predict_obs = true;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = false;
            cfg.enable_org_shadow = true;
            cfg.action_effect_mode = mode;
            let mut ag = UnifiedDynAgent::new(cfg);
            ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9103 + 17;
            let mut x0 = rng_sign(&mut rng);
            let mut x1 = rng_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_024usize {
                let a = t & 1;
                let r = 0.5 + 0.5 * x0;
                x0 = rng_sign(&mut rng);
                x1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &[x0, x1], false, true);
            }
            let probe = |a_ref: &UnifiedDynAgent| -> (f64, f64, [f64; 2]) {
                let mut z = a_ref.clone();
                z.step_observe(&[0.0, 0.0], None);
                let o0 = z.query_next_obs(0).unwrap();
                (z.query_reward(0), z.query_q_values()[0], [o0[0], o0[1]])
            };
            let (r_pre, q_pre, o_pre) = probe(&ag);
            let sw_pre = ag.stats().swaps_total;
            ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            for _ in 0..2_048usize {
                let r = 0.5 + 0.95 * x1;
                let nx0 = (0.8 + 0.2 * rng_sign(&mut rng)).clamp(-1.0, 1.0);
                let nx1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(1, Some(&[0.0, 1.0]), r, &[nx0, nx1], false, true);
                x1 = nx1;
            }
            let (r_post, q_post, o_post) = probe(&ag);
            (
                usize::from(ag.stats().swaps_total > sw_pre),
                usize::from(r_pre.to_bits() != r_post.to_bits()),
                usize::from(q_pre.to_bits() != q_post.to_bits()),
                usize::from(
                    o_pre[0].to_bits() != o_post[0].to_bits()
                        || o_pre[1].to_bits() != o_post[1].to_bits(),
                ),
                ag.conservation_error(),
            )
        });
        let sw: usize = rows.iter().map(|r| r.0).sum();
        let rd: usize = rows.iter().map(|r| r.1).sum();
        let qd: usize = rows.iter().map(|r| r.2).sum();
        let od: usize = rows.iter().map(|r| r.3).sum();
        max_cons = max_cons.max(rows.iter().map(|r| r.4).fold(0.0f64, f64::max));
        println!(
            "  4a [gamma=0.8 PosShift {mode:?}] swaps={sw}/{N48} drift(R/Q/Obs)=({rd}/{qd}/{od})"
        );
        ok &= sw == N48 && rd == 0 && qd == 0 && od == 0;
    }

    // 4b. 3-action act_pass risk pricing (Weak 0.15 blocked, Strong 0.95 passes via by_act)
    for &(amp12, expect_swap) in &[(0.15f64, false), (0.95, true)] {
        let rows = par_map_seeds(N48, |s| {
            let seed = S1310_SEED_BASE + (s as u64);
            let mut cfg = UnifiedDynConfig::new(2, 3, seed);
            cfg.substeps = 1;
            cfg.max_units = 2;
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            cfg.enable_gating = false;
            cfg.enable_action_value = true;
            cfg.enable_org_shadow = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut rng = seed * 9719 + 11;
            let mut x0 = rng_sign(&mut rng);
            let mut x1 = rng_sign(&mut rng);
            ag.step_observe(&[x0, x1], None);
            for t in 0..1_536usize {
                let a = t % 3;
                let r = if a == 0 { 0.5 + 0.9 * x0 } else { 0.5 };
                x0 = rng_sign(&mut rng);
                x1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(a, Some(&[1.0 / 3.0; 3]), r, &[x0, x1], false, true);
            }
            let r0_pre = ag.reward_origin(0);
            let sw_pre = ag.stats().swaps_total;
            ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            for t in 0..2_048usize {
                let a = 1 + (t & 1);
                let u12 = if a == 2 { 1.0 } else { -1.0 };
                let r = 0.5 + amp12 * u12 * x1;
                x0 = rng_sign(&mut rng);
                x1 = rng_sign(&mut rng);
                ag.step_transition_with_policy(
                    a,
                    Some(&[0.0, 0.5, 0.5]),
                    r,
                    &[x0, x1],
                    false,
                    true,
                );
            }
            let by_act = ag
                .stats()
                .last_org_commit
                .is_some_and(|c| c.by_action_value);
            (
                usize::from(ag.stats().swaps_total > sw_pre),
                usize::from(by_act),
                usize::from(ag.reward_origin(0).to_bits() != r0_pre.to_bits()),
                ag.conservation_error(),
            )
        });
        let sw: usize = rows.iter().map(|r| r.0).sum();
        let ba: usize = rows.iter().map(|r| r.1).sum();
        let dr: usize = rows.iter().map(|r| r.2).sum();
        max_cons = max_cons.max(rows.iter().map(|r| r.3).fold(0.0f64, f64::max));
        println!(
            "  4b [3-Act act_pass amp={amp12:.2}] swaps={sw}/{N48} by_act={ba}/{N48} a0_drift={dr}/{N48}"
        );
        ok &= dr == 0;
        if expect_swap {
            ok &= sw >= 44 && ba >= 40;
        } else {
            ok &= sw == 0;
        }
    }

    // 4c. Terminal-obs protection & sparse 1/8 dead cleanup
    let term_rows = par_map_seeds(N48, |s| {
        let seed = S1310_SEED_BASE + (s as u64);
        let mut cfg = UnifiedDynConfig::new(2, 2, seed);
        cfg.substeps = 1;
        cfg.max_units = 2;
        cfg.max_active_units = 1;
        cfg.predict_obs = true;
        cfg.enable_evolution = false;
        cfg.enable_gating = false;
        cfg.enable_action_value = false;
        cfg.enable_org_shadow = true;
        cfg.enable_adaptive_rls = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u0 = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut rng = seed * 9901 + 5;
        let mut x0 = rng_sign(&mut rng);
        ag.step_observe(&[x0, 0.0], None);
        for t in 0..1_024usize {
            let a = t & 1;
            let nx0 = if a == 1 { -x0 } else { rng_sign(&mut rng) };
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), 0.5, &[nx0, 0.0], false, true);
            x0 = nx0;
        }
        // Only execute action 0 with terminal=true -> action 1 obs law must NEVER drop
        for _ in 0..2_048usize {
            let nx0 = rng_sign(&mut rng);
            ag.step_transition_with_policy(0, Some(&[1.0, 0.0]), 0.5, &[nx0, 0.0], true, true);
        }
        let term_drop = !ag.units().iter().any(|u| u.id == u0 && u.ext_grounded);

        // Sparse 1/8 dead obs law cleanup
        let mut cfg2 = UnifiedDynConfig::new(2, 2, seed + 1000);
        cfg2.substeps = 1;
        cfg2.max_units = 2;
        cfg2.max_active_units = 1;
        cfg2.predict_obs = true;
        cfg2.enable_evolution = false;
        cfg2.enable_gating = false;
        cfg2.enable_action_value = false;
        cfg2.enable_org_shadow = true;
        cfg2.enable_adaptive_rls = true;
        let mut ag2 = UnifiedDynAgent::new(cfg2);
        let u2 = ag2.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut rng2 = seed * 9907 + 7;
        let mut y0 = rng_sign(&mut rng2);
        ag2.step_observe(&[y0, 0.0], None);
        for _ in 0..1_024usize {
            let ny0 = -y0;
            ag2.step_transition_with_policy(0, Some(&[1.0, 0.0]), 0.5, &[ny0, 0.0], false, true);
            y0 = ny0;
        }
        for t in 0..16_384usize {
            let ny0 = rng_sign(&mut rng2);
            let term = (t & 7) != 0;
            ag2.step_transition_with_policy(0, Some(&[1.0, 0.0]), 0.5, &[ny0, 0.0], term, true);
        }
        let sparse_drop = !ag2.units().iter().any(|u| u.id == u2 && u.ext_grounded);
        (
            usize::from(term_drop),
            usize::from(sparse_drop),
            ag.conservation_error().max(ag2.conservation_error()),
        )
    });
    let td: usize = term_rows.iter().map(|r| r.0).sum();
    let sd: usize = term_rows.iter().map(|r| r.1).sum();
    max_cons = max_cons.max(term_rows.iter().map(|r| r.2).fold(0.0f64, f64::max));
    println!("  4c [Terminal/Sparse] term_obs_drops={td}/{N48} sparse_1/8_dead_drops={sd}/{N48}");
    ok &= td == 0 && sd >= 40 && max_cons < 1e-12;

    println!(
        "  R1310-4 RESULT: {} (max_cons={max_cons:.2e})",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub fn run_stage13_10() -> bool {
    println!(
        "=== ISLA v2 Stage 13.10 Confirmatory Suite (Strictly Unseen Seeds 32200..=32247) ==="
    );
    let r1 = run_r1310_1();
    let r2 = run_r1310_2();
    let r3 = run_r1310_3();
    let r4 = run_r1310_4();
    let r5 = part_b::run_r1310_5();
    let r6 = part_b::run_r1310_6();
    let all = r1 && r2 && r3 && r4 && r5 && r6;
    println!(
        "\nSTAGE 13.10 SUMMARY: R1310-1={} R1310-2={} R1310-3={} R1310-4={} R1310-5={} R1310-6={} => {}",
        if r1 { "PASS" } else { "FAIL" },
        if r2 { "PASS" } else { "FAIL" },
        if r3 { "PASS" } else { "FAIL" },
        if r4 { "PASS" } else { "FAIL" },
        if r5 { "PASS" } else { "FAIL" },
        if r6 { "PASS" } else { "FAIL" },
        if all { "PASS (6/6)" } else { "FAIL" }
    );
    all
}
