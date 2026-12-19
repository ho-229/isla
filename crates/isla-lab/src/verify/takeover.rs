//! Stage 12.7 Takeover Credit (`G_i^(k)`) hard architectural invariant verification
//! (Check #26, dev seeds `8890..=8899`).

use isla_core::expr::next_u32;
use isla_core::{
    SignedSrc, Src, TakeoverConfig, TakeoverController, UnifiedDynAgent, UnifiedDynConfig,
    VerifyMode, load_bytes, save_bytes,
};

pub(super) fn check_stage12_7_takeover_credit() -> bool {
    let sign = |r: &mut u64| if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 };
    let u01 = |r: &mut u64| (next_u32(r) as f64) / ((u32::MAX as f64) + 1.0);
    let sample_p = |ps: &[f64], r: &mut u64| -> usize {
        let u = u01(r);
        let mut acc = 0.0;
        for (i, &p) in ps.iter().enumerate() {
            acc += p;
            if u < acc {
                return i;
            }
        }
        ps.len().saturating_sub(1)
    };

    // 1. Revocable finite-resource structural retention (seed 8890): zero free c/energy, hard cap, revocable.
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, 8890);
        cfg.max_units = 6;
        cfg.grace_steps = 40;
        cfg.mutate_interval = 4;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u_par = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u_ch = ag.add_unit(
            SignedSrc::new(Src::Unit(u_par), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            0.125,
            false,
        );
        ag.set_retained_roots(&[u_ch]);
        let mut er = 8890u64 * 131 + 1;
        let mut pr = 8890u64 * 131 + 2;
        let mut x = [sign(&mut er), sign(&mut er)];
        ag.step_observe(&x, None);
        for _ in 0..2_000 {
            let a = sample_p(&[0.5, 0.5], &mut pr);
            let r = f64::from(next_u32(&mut er) & 1);
            x = [sign(&mut er), sign(&mut er)];
            ag.step_transition_with_policy(a, Some(&[0.5, 0.5]), r, &x, false, true);
            if ag.stats().unit_count > 6
                || ag.unit_state(u_par).is_none()
                || ag.unit_state(u_ch).is_none()
                || !ag.active_set_consistent()
                || ag.dangling_ref_count() != 0
            {
                println!("  [FAIL] Stage 12.7 retained cone invariant violated");
                return false;
            }
        }
        let us = ag.units();
        let up = us.iter().find(|u| u.id == u_par).unwrap();
        let uc = us.iter().find(|u| u.id == u_ch).unwrap();
        if up.c != 0.0
            || uc.c != 0.0
            || up.energy > 1e-9
            || uc.energy > 1e-9
            || ag.conservation_error() >= 1e-12
        {
            println!("  [FAIL] Stage 12.7 retention leaked free c/energy or broke conservation");
            return false;
        }
        let all_ids: Vec<u64> = us.iter().map(|u| u.id).collect();
        ag.set_retained_roots(&all_ids);
        let muts0 = ag.stats().mutations_total;
        for _ in 0..120 {
            x = [sign(&mut er), sign(&mut er)];
            ag.step_transition_with_policy(0, Some(&[0.5, 0.5]), 0.5, &x, false, true);
        }
        if ag.stats().mutations_total != muts0 {
            println!("  [FAIL] Stage 12.7 full-pool retention violated max_units ceiling");
            return false;
        }
        ag.set_retained_roots(&[]);
        for _ in 0..1_500 {
            x = [sign(&mut er), sign(&mut er)];
            ag.step_transition_with_policy(0, Some(&[0.5, 0.5]), 0.5, &x, false, true);
        }
        if ag.unit_state(u_ch).is_some() && ag.unit_state(u_par).is_some() {
            println!("  [FAIL] Stage 12.7 revoked starved units failed to become evictable");
            return false;
        }
    }

    // 2. Mid-verification triple contract, zero misattribution, & gap discontinuity (seed 8891).
    {
        let mut ucfg = UnifiedDynConfig::new(1, 2, 8891);
        ucfg.substeps = 2;
        ucfg.max_active_units = 1;
        ucfg.max_units = 12;
        ucfg.enable_gating = false;
        ucfg.enable_adaptive_rls = true;
        ucfg.enable_adaptive_alpha = true;
        ucfg.alpha_pool = vec![1.0, 0.25, 0.0625, 0.015625];
        let mut ctrl =
            TakeoverController::new(UnifiedDynAgent::new(ucfg), TakeoverConfig::default());
        let mut er = 8891u64 * 997 + 1;
        let mut pr = 8891u64 * 997 + 2;
        let mut buf = [0.0f64; 127];
        let mut pos = 0usize;
        for b in &mut buf {
            *b = sign(&mut er);
        }
        ctrl.step_observe(&[buf[0]], None);
        let mut checked_ckpt = false;
        for t in 0..6_000usize {
            let has_fb = ((t / 137) % 2) == 0;
            let (probs, role) = ctrl.query_policy(0.10);
            if !checked_ckpt && role.is_verification() {
                let snap = save_bytes(&ctrl).unwrap();
                let _ = ctrl.query_policy(0.10);
                let _ = ctrl.query_frozen_action();
                let _ = ctrl.stats();
                if snap != save_bytes(&ctrl).unwrap() {
                    println!("  [FAIL] Stage 12.7 read-only query mutated TakeoverController");
                    return false;
                }
                let mb = ctrl.model_bytes().unwrap();
                let mut fz = ctrl.clone();
                fz.step_frozen(0, &[buf[pos]]);
                if mb != fz.model_bytes().unwrap() {
                    println!("  [FAIL] Stage 12.7 step_frozen mutated model_bytes");
                    return false;
                }
                let mut copy: TakeoverController = load_bytes(&snap).unwrap();
                let mut er_c = er;
                let mut pr_c = pr;
                let mut buf_c = buf;
                let mut pos_c = pos;
                for k in 0..64 {
                    let fb_k = (((t + k) / 137) % 2) == 0;
                    let (p1, r1) = ctrl.query_policy(0.10);
                    let (p2, r2) = copy.query_policy(0.10);
                    if p1 != p2 || r1 != r2 {
                        println!("  [FAIL] Stage 12.7 mid-verify ckpt policy diverged");
                        return false;
                    }
                    let a1 = sample_p(&p1, &mut pr);
                    let a2 = sample_p(&p2, &mut pr_c);
                    let maj1: f64 = buf.iter().sum();
                    let maj2: f64 = buf_c.iter().sum();
                    let rew1 = if (a1 == 1) == (maj1 >= 0.0) { 1.0 } else { 0.0 };
                    let rew2 = if (a2 == 1) == (maj2 >= 0.0) { 1.0 } else { 0.0 };
                    pos = (pos + 1) % 127;
                    pos_c = (pos_c + 1) % 127;
                    buf[pos] = sign(&mut er);
                    buf_c[pos_c] = sign(&mut er_c);
                    ctrl.step_transition(
                        a1,
                        &p1,
                        r1,
                        if fb_k { Some(rew1) } else { None },
                        &[buf[pos]],
                        true,
                    );
                    copy.step_transition(
                        a2,
                        &p2,
                        r2,
                        if fb_k { Some(rew2) } else { None },
                        &[buf_c[pos_c]],
                        true,
                    );
                }
                if save_bytes(&ctrl).unwrap() != save_bytes(&copy).unwrap() {
                    println!("  [FAIL] Stage 12.7 mid-verify checkpoint continuation diverged");
                    return false;
                }
                checked_ckpt = true;
                continue;
            }
            let a = sample_p(&probs, &mut pr);
            let maj: f64 = buf.iter().sum();
            let rew = if (a == 1) == (maj >= 0.0) { 1.0 } else { 0.0 };
            pos = (pos + 1) % 127;
            buf[pos] = sign(&mut er);
            ctrl.step_transition(
                a,
                &probs,
                role,
                if has_fb { Some(rew) } else { None },
                &[buf[pos]],
                true,
            );
        }
        let st = ctrl.stats();
        if !checked_ckpt || st.misattributed_steps != 0 || ctrl.conservation_error() >= 1e-12 {
            println!(
                "  [FAIL] Stage 12.7 P0 triple/misattr check failed ckpt={checked_ckpt} mis={}",
                st.misattributed_steps
            );
            return false;
        }
    }

    // 3. Background-drift (0/0.4 -> const 0.5 / indep 90%) & 256-step periodic negative controls (seeds 8892..=8893).
    {
        for const_after in [true, false] {
            let seed = if const_after { 8892u64 } else { 8893u64 };
            let mut er = seed * 1013 + 1;
            let mut pr = er + 1;
            let mut ucfg = UnifiedDynConfig::new(1, 2, seed);
            ucfg.substeps = 1;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = true;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
            let mut x = [sign(&mut er)];
            ctrl.step_observe(&x, None);
            for t in 0..4_500usize {
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_p(&probs, &mut pr);
                let r = if t < 2_049 {
                    if (a == 1) == (x[0] > 0.0) { 0.4 } else { 0.0 }
                } else if const_after {
                    0.5
                } else if u01(&mut er) < 0.90 {
                    1.0
                } else {
                    0.0
                };
                x = [sign(&mut er)];
                ctrl.step_transition(a, &probs, role, Some(r), &x, t >= 2_048);
            }
            if ctrl.stats().inc_id.is_some() || ctrl.stats().misattributed_steps != 0 {
                println!(
                    "  [FAIL] Stage 12.7 background drift falsely retained incumbent (const={const_after})"
                );
                return false;
            }
        }
        const PAT: [f64; 16] = [
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
        ];
        let mut nom_cnt = 0usize;
        let mut kept_cnt = 0usize;
        for phase in 0..16usize {
            let mut er = 8893u64 * 7079 + (phase as u64) * 31 + 1;
            let mut pr = er + 1;
            let mut ucfg = UnifiedDynConfig::new(1, 2, 8893 + (phase as u64) * 100);
            ucfg.substeps = 1;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = true;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
            let mut x = [sign(&mut er)];
            ctrl.step_observe(&x, None);
            let mut nom_t: Option<usize> = None;
            for t in 0..4_500usize {
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_p(&probs, &mut pr);
                let r = match nom_t {
                    None => {
                        if (a == 1) == (x[0] > 0.0) {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    Some(t0) => PAT[(((t - t0) / 16) + phase) % 16],
                };
                x = [sign(&mut er)];
                ctrl.step_transition(a, &probs, role, Some(r), &x, t >= 1_024 && nom_t.is_none());
                if nom_t.is_none() && ctrl.stats().in_trial {
                    nom_t = Some(t + 1);
                }
            }
            if nom_t.is_some() {
                nom_cnt += 1;
            }
            if ctrl.stats().inc_id.is_some() {
                kept_cnt += 1;
            }
        }
        if nom_cnt != 16 || kept_cnt > 2 {
            println!(
                "  [FAIL] Stage 12.7 periodic256 negative control nom={nom_cnt}/16 kept={kept_cnt}/16"
            );
            return false;
        }
    }

    // 4. Phase-lock immunity (64miss->64fb) & non-increasing-authority Incomplete probation exit (seeds 8894..=8896).
    {
        let mut er = 8894u64 * 3037 + 1;
        let mut pr = er + 1;
        let mut ucfg = UnifiedDynConfig::new(2, 2, 8894);
        ucfg.substeps = 2;
        ucfg.enable_evolution = false;
        ucfg.enable_adaptive_rls = true;
        let mut ag = UnifiedDynAgent::new(ucfg);
        let cid = ag.add_unit(
            SignedSrc::new(Src::Act(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
        let mut x = [sign(&mut er), sign(&mut er)];
        let mut last_a = 0usize;
        ctrl.step_observe(&x, None);
        for t in 0..6_000usize {
            let has_fb = ((t / 64) % 2) == 1;
            let (probs, role) = ctrl.query_policy(0.10);
            let a = sample_p(&probs, &mut pr);
            let r = if a != last_a { 1.0 } else { 0.0 };
            last_a = a;
            x = [sign(&mut er), sign(&mut er)];
            ctrl.step_transition(
                a,
                &probs,
                role,
                if has_fb { Some(r) } else { None },
                &x,
                true,
            );
        }
        let st = ctrl.stats();
        if st.inc_id != Some(cid) || st.in_probation || st.misattributed_steps != 0 {
            println!("  [FAIL] Stage 12.7 anti-phase 64miss->64fb failed");
            return false;
        }

        for with_old in [false, true] {
            let seed = if with_old { 8896u64 } else { 8895u64 };
            let mut er = seed * 6067 + 1;
            let mut pr = er + 1;
            let mut ucfg = UnifiedDynConfig::new(2, 2, seed);
            ucfg.substeps = 1;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = false;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let u_old = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_new = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
            let mut x = [sign(&mut er), sign(&mut er)];
            ctrl.step_observe(&x, None);
            if with_old {
                for _ in 0..3_200 {
                    let (probs, role) = ctrl.query_policy(0.10);
                    let a = sample_p(&probs, &mut pr);
                    let r = if (a == 1) == (x[0] > 0.0) { 1.0 } else { 0.0 };
                    x = [sign(&mut er), sign(&mut er)];
                    ctrl.step_transition(a, &probs, role, Some(r), &x, true);
                }
                if ctrl.stats().inc_id != Some(u_old) || ctrl.stats().in_probation {
                    println!("  [FAIL] Stage 12.7 old incumbent setup failed");
                    return false;
                }
            }
            let mut prob_t: Option<usize> = None;
            for t in 0..6_000usize {
                let has_fb = prob_t.is_none_or(|t0| (((t - t0) / 8) % 2) == 0);
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_p(&probs, &mut pr);
                let r = if (a == 1) == (x[1] > 0.0) { 1.0 } else { 0.0 };
                x = [sign(&mut er), sign(&mut er)];
                ctrl.step_transition(
                    a,
                    &probs,
                    role,
                    if has_fb { Some(r) } else { None },
                    &x,
                    prob_t.is_none(),
                );
                if prob_t.is_none()
                    && ctrl.stats().in_probation
                    && ctrl.stats().inc_id == Some(u_new)
                {
                    prob_t = Some(t + 1);
                }
            }
            let mid = ctrl.stats();
            let expected_inc = if with_old { Some(u_old) } else { None };
            if prob_t.is_none()
                || mid.in_probation
                || mid.inc_id != expected_inc
                || ctrl.unit_refuted_count(u_new) != Some(0)
            {
                println!(
                    "  [FAIL] Stage 12.7 incomplete probation leaked authority (with_old={with_old})"
                );
                return false;
            }
            for _ in 0..3_000 {
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_p(&probs, &mut pr);
                let r = if (a == 1) == (x[1] > 0.0) { 1.0 } else { 0.0 };
                x = [sign(&mut er), sign(&mut er)];
                ctrl.step_transition(a, &probs, role, Some(r), &x, true);
            }
            let end = ctrl.stats();
            if end.inc_id != Some(u_new) || end.in_probation {
                println!(
                    "  [FAIL] Stage 12.7 incomplete probation candidate failed to recover (with_old={with_old})"
                );
                return false;
            }
        }
    }

    // 5. Dual white-noise silence (fair 50/50 2-act + 5% sparse 3-act, seeds 8898..=8899).
    for (sparse, seed, act_dim) in [(false, 8898u64, 2usize), (true, 8899u64, 3usize)] {
        let mut ucfg = UnifiedDynConfig::new(5, act_dim, seed);
        ucfg.substeps = 2;
        ucfg.max_active_units = 1;
        ucfg.max_units = 16;
        ucfg.enable_adaptive_rls = true;
        ucfg.enable_adaptive_alpha = true;
        ucfg.alpha_pool = vec![1.0, 0.25, 0.0625, 0.015625];
        let mut ctrl = TakeoverController::new(
            UnifiedDynAgent::new(ucfg),
            TakeoverConfig {
                verify_mode: VerifyMode::FullTakeover,
                ..TakeoverConfig::default()
            },
        );
        let mut er = seed * 6007 + 1;
        let mut pr = er + 1;
        let rand5 = |r: &mut u64| [sign(r), sign(r), sign(r), sign(r), sign(r)];
        let o0 = rand5(&mut er);
        ctrl.step_observe(&o0, None);
        for _ in 0..6_000 {
            let (probs, role) = ctrl.query_policy(0.20);
            let a = sample_p(&probs, &mut pr);
            let r = if sparse {
                if u01(&mut er) < 0.05 { 1.0 } else { 0.0 }
            } else {
                f64::from(next_u32(&mut er) & 1)
            };
            let no = rand5(&mut er);
            ctrl.step_transition(a, &probs, role, Some(r), &no, true);
        }
        let st = ctrl.stats();
        if st.trials_accepted != 0
            || st.inc_id.is_some()
            || st.misattributed_steps != 0
            || ctrl.conservation_error() >= 1e-12
        {
            println!("  [FAIL] Stage 12.7 WN silence violated sparse={sparse}");
            return false;
        }
    }

    println!(
        "  [PASS] Stage 12.7 takeover credit (finite retention / mid-verify triple+ckpt / drift+periodic256 / fb-clock+non-escalating Incomplete / dual WN silence)"
    );
    true
}
