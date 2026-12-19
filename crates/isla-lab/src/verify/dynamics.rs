//! Stage 12 (`dynamics`) hard architectural invariant verification (Check #19, dev seeds `8380..=8395`).

use isla_core::expr::next_u32;
use isla_core::{
    DynAgent, DynConfig, SignedSrc, Src, UnifiedDynAgent, UnifiedDynConfig, load_bytes, save_bytes,
};

pub(super) fn check_stage12_dynamics() -> bool {
    // 1. Boundedness [-1, 1] under extreme inputs + exact 2-step continuous subtraction (a - b)/2.
    let mut ag = DynAgent::new(DynConfig::new(2, 1, 8380));
    let z_id = ag.add_unit(
        SignedSrc::new(Src::ConstOne, true),
        SignedSrc::ONE,
        SignedSrc::new(Src::Obs(1), false),
        1.0,
    );
    let x_id = ag.add_unit(
        SignedSrc::new(Src::Unit(z_id), false),
        SignedSrc::ONE,
        SignedSrc::new(Src::Obs(0), false),
        1.0,
    );
    ag.step_observe(&[100.0, -100.0], None);
    let sx = ag.unit_state(x_id).unwrap();
    let sz = ag.unit_state(z_id).unwrap();
    if !(-1.0..=1.0).contains(&sx) || !(-1.0..=1.0).contains(&sz) {
        println!("  [FAIL] Stage 12 boundedness violated: x={sx} z={sz}");
        return false;
    }
    let mut max_sub_err = 0.0f64;
    for ia in -10..=10 {
        let a = (ia as f64) / 10.0;
        for ib in -10..=10 {
            let b = (ib as f64) / 10.0;
            ag.set_unit_state(x_id, -1.0);
            ag.set_unit_state(z_id, 1.0);
            ag.step_observe(&[a, b], None);
            ag.step_observe(&[0.0, 0.0], None);
            let err = (ag.unit_state(x_id).unwrap() - 0.5 * (a - b)).abs();
            if err > max_sub_err {
                max_sub_err = err;
            }
        }
    }
    if max_sub_err >= 1e-14 {
        println!("  [FAIL] Stage 12 2-step subtraction err={max_sub_err:e}");
        return false;
    }

    // 2. Exact (rho, alpha) symmetry across all 1,024 length-10 sequences + gate-pause symmetry break.
    let sim = |rho: f64, alpha: f64, seq: &[f64], pause_step: Option<usize>| -> Vec<f64> {
        let mut u = 0.0;
        let mut x = 0.0;
        let mut out = Vec::with_capacity(seq.len());
        for (t, &e) in seq.iter().enumerate() {
            u = (1.0 - rho) * u + rho * e;
            let g = if pause_step == Some(t) { 0.0 } else { 1.0 };
            x += alpha * g * (u - x);
            out.push(x);
        }
        out
    };
    let mut max_sym = 0.0f64;
    for mask in 0..1024u32 {
        let seq: Vec<f64> = (0..10)
            .map(|b| if ((mask >> b) & 1) == 0 { -1.0 } else { 1.0 })
            .collect();
        for (va, vb) in sim(0.8, 0.2, &seq, None)
            .iter()
            .zip(sim(0.2, 0.8, &seq, None).iter())
        {
            max_sym = max_sym.max((va - vb).abs());
        }
    }
    let pa = sim(0.8, 0.2, &[1.0, 0.0], Some(0))[1];
    let pb = sim(0.2, 0.8, &[1.0, 0.0], Some(0))[1];
    if max_sym >= 1e-14 || (pa - 0.032).abs() >= 1e-14 || (pb - 0.128).abs() >= 1e-14 {
        println!("  [FAIL] Stage 12 (rho,alpha) symmetry/pause check failed");
        return false;
    }

    // 3. Cycle-safe trophic energy conservation on a true directed 3-cycle (u1 -> u3 -> u2 -> u1)
    //    + read-only query + frozen model_bytes + checkpoint parity.
    let mut cfg = DynConfig::new(1, 2, 8382);
    cfg.enable_evolution = false;
    let mut cyc = DynAgent::new(cfg);
    let u1 = cyc.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::new(Src::Unit(3), false),
        1.0,
    );
    let u2 = cyc.add_unit(
        SignedSrc::new(Src::Unit(u1), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        0.5,
    );
    let u3 = cyc.add_unit(
        SignedSrc::new(Src::Unit(u2), false),
        SignedSrc::new(Src::Unit(u2), false),
        SignedSrc::ONE,
        0.5,
    );
    if (u1, u2, u3) != (1, 2, 3) {
        println!("  [FAIL] Stage 12 unexpected cyclic unit ids");
        return false;
    }
    let mut rng = 8383u64;
    let mut y = 1.0;
    cyc.step_observe(&[y], None);
    for _ in 0..600 {
        let a = (next_u32(&mut rng) % 2) as usize;
        let y_next = if (next_u32(&mut rng) % 10) < 8 { y } else { -y };
        let r = if (a == 1) == (y_next > 0.0) { 1.0 } else { 0.0 };
        cyc.step_transition(a, r, &[y_next], false, true);
        y = y_next;
    }
    let st = cyc.stats();
    let cons_err = (st.energy_gained_total + st.pass_buf_total - st.ext_injected_total).abs();
    let all_fed = cyc.units().iter().all(|u| u.trophic_in_total > 0.0);
    if st.ext_injected_total <= 1.0 || !all_fed || cons_err >= 1e-11 {
        println!(
            "  [FAIL] Stage 12 cyclic trophic conservation inj={} all_fed={} err={cons_err:e}",
            st.ext_injected_total, all_fed
        );
        return false;
    }
    let before = save_bytes(&cyc).unwrap();
    let _ = cyc.query_action();
    let _ = cyc.query_q_values();
    let _ = cyc.units();
    let _ = cyc.stats();
    if before != save_bytes(&cyc).unwrap() {
        println!("  [FAIL] Stage 12 read-only query mutated state");
        return false;
    }
    let model_before = cyc.model_bytes().unwrap();
    let mut fz = cyc.clone();
    for _ in 0..40 {
        let yn = if (next_u32(&mut rng) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        let _ = fz.step_observe_with_gate_override(&[yn], Some(0), Some(&[(u2, 0.5)]));
        fz.step_transition(0, 1.0, &[yn], false, false);
    }
    if model_before != fz.model_bytes().unwrap() {
        println!("  [FAIL] Stage 12 frozen/gate-override mutated persistent model");
        return false;
    }
    let mut cyc_copy: DynAgent = load_bytes(&before).unwrap();
    for _ in 0..80 {
        let a = (next_u32(&mut rng) % 2) as usize;
        let yn = if (next_u32(&mut rng) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        let r = if (a == 1) == (yn > 0.0) { 1.0 } else { 0.0 };
        cyc.step_transition(a, r, &[yn], false, true);
        cyc_copy.step_transition(a, r, &[yn], false, true);
    }
    if save_bytes(&cyc).unwrap() != save_bytes(&cyc_copy).unwrap() {
        println!("  [FAIL] Stage 12 checkpoint continuation diverged");
        return false;
    }

    // 4. White-noise silence on dev seed 8390.
    let mut wn = DynAgent::new(DynConfig::new(3, 3, 8390));
    let mut wrng = 8391u64;
    let rand_obs = |r: &mut u64| -> [f64; 3] {
        [
            if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 },
            if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 },
            if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 },
        ]
    };
    let o0 = rand_obs(&mut wrng);
    wn.step_observe(&o0, None);
    for _ in 0..4_000 {
        let a = (next_u32(&mut wrng) % 3) as usize;
        let r = f64::from(next_u32(&mut wrng) & 1);
        let no = rand_obs(&mut wrng);
        wn.step_transition(a, r, &no, false, true);
    }
    let wst = wn.stats();
    if wst.auth_unit_count != 0 || wst.ext_injected_total > 1e-12 {
        println!(
            "  [FAIL] Stage 12 white-noise silence violated (auth={}, inj={})",
            wst.auth_unit_count, wst.ext_injected_total
        );
        return false;
    }

    println!(
        "  [PASS] Stage 12 dynamics (boundedness / 2-step sub / (rho,alpha) sym+pause / cycle conservation / readonly+ckpt / WN silence)"
    );
    true
}

pub(super) fn check_stage12_1_integrity() -> bool {
    // 1. Long-horizon evolution under Normal / Shuffled-Recipient / Trophic-OFF:
    //    zero dangling references on every step + exact 3-term energy conservation (< 1e-11).
    for (idx, (trophic, shuffle)) in [(true, false), (true, true), (false, false)]
        .into_iter()
        .enumerate()
    {
        let seed = 8392 + (idx as u64);
        let mut cfg = DynConfig::new(2, 2, seed);
        cfg.enable_trophic_credit = trophic;
        cfg.shuffle_trophic_recipient = shuffle;
        let mut ag = DynAgent::new(cfg);
        let mut rng = seed * 131 + 7;
        let sign = |r: &mut u64| if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 };
        let mut c_prev = sign(&mut rng);
        let mut c_cur = sign(&mut rng);
        let mut y_cur = sign(&mut rng);
        ag.step_observe(&[c_cur, y_cur], None);
        for step in 0..6_000 {
            let a = if (next_u32(&mut rng) % 4) == 0 {
                (next_u32(&mut rng) % 2) as usize
            } else {
                ag.query_action()
                    .unwrap_or((next_u32(&mut rng) % 2) as usize)
            };
            let target = y_cur * c_prev;
            let r = if (a == 1) == (target > 0.0) { 1.0 } else { 0.0 };
            c_prev = c_cur;
            c_cur = sign(&mut rng);
            y_cur = sign(&mut rng);
            ag.step_transition(a, r, &[c_cur, y_cur], false, true);
            if ag.dangling_ref_count() != 0 {
                println!(
                    "  [FAIL] Stage 12.1 dangling ref detected arm={idx} step={step} count={}",
                    ag.dangling_ref_count()
                );
                return false;
            }
        }
        let st = ag.stats();
        let cons_err = (st.energy_gained_total + st.pass_buf_total + st.evicted_pass_buf_total
            - st.ext_injected_total)
            .abs();
        if st.evictions_total == 0 || cons_err >= 1e-11 {
            println!(
                "  [FAIL] Stage 12.1 arm={idx} evictions={} cons_err={cons_err:e}",
                st.evictions_total
            );
            return false;
        }
    }

    // 2. Non-authorized dead 2-cycle atomic eviction: zero deadlock + zero dangling refs + exact conservation.
    let mut cfg = DynConfig::new(2, 2, 8396);
    cfg.max_units = 2;
    cfg.grace_steps = 40;
    cfg.mutate_interval = 10;
    let mut ag = DynAgent::new(cfg);
    // Construct a manual 2-cycle via add_unit then let white noise demote & recycle it,
    // plus test natural evolutionary evolution under max_units = 2.
    let u1 = ag.add_unit(
        SignedSrc::new(Src::Unit(2), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        0.5,
    );
    let u2 = ag.add_unit(
        SignedSrc::new(Src::Unit(u1), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        0.5,
    );
    if (u1, u2) != (1, 2) || ag.dangling_ref_count() != 0 {
        println!("  [FAIL] Stage 12.1 dead-cycle setup invalid");
        return false;
    }
    let mut rng = 8397u64;
    let sign = |r: &mut u64| if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 };
    ag.step_observe(&[1.0, -1.0], None);
    for step in 0..800 {
        let a = (next_u32(&mut rng) % 2) as usize;
        let r = f64::from(next_u32(&mut rng) & 1);
        let o = [sign(&mut rng), sign(&mut rng)];
        ag.step_transition(a, r, &o, false, true);
        if ag.dangling_ref_count() != 0 {
            println!("  [FAIL] Stage 12.1 dead-cycle dangling ref at step={step}");
            return false;
        }
    }
    let st = ag.stats();
    let cons_err = (st.energy_gained_total + st.pass_buf_total + st.evicted_pass_buf_total
        - st.ext_injected_total)
        .abs();
    if st.evictions_total < 2 || cons_err >= 1e-11 {
        println!(
            "  [FAIL] Stage 12.1 dead-cycle GC failed evictions={} cons_err={cons_err:e}",
            st.evictions_total
        );
        return false;
    }

    println!(
        "  [PASS] Stage 12.1 integrity (zero dangling refs / dead-cycle atomic GC / 3-term conservation <1e-11 / shuffled-recipient control)"
    );
    true
}

pub(super) fn check_stage12_2_unified() -> bool {
    // 1. Boundedness [-1, 1] and exact 2-step continuous subtraction (a - b)/2 under substeps=1.
    let mut cfg = UnifiedDynConfig::new(2, 1, 8280);
    cfg.substeps = 1;
    cfg.enable_evolution = false;
    let mut ag = UnifiedDynAgent::new(cfg);
    let z = ag.add_unit(
        SignedSrc::new(Src::ConstOne, true),
        SignedSrc::ONE,
        SignedSrc::new(Src::Obs(1), false),
        1.0,
        true,
    );
    let x = ag.add_unit(
        SignedSrc::new(Src::Unit(z), false),
        SignedSrc::ONE,
        SignedSrc::new(Src::Obs(0), false),
        1.0,
        true,
    );
    ag.step_observe(&[100.0, -100.0], None);
    let sx = ag.unit_state(x).unwrap();
    let sz = ag.unit_state(z).unwrap();
    if !(-1.0..=1.0).contains(&sx) || !(-1.0..=1.0).contains(&sz) {
        println!("  [FAIL] Stage 12.2 boundedness violated: x={sx} z={sz}");
        return false;
    }
    let mut max_sub_err = 0.0f64;
    for ia in -10..=10 {
        let a = (ia as f64) / 10.0;
        for ib in -10..=10 {
            let b = (ib as f64) / 10.0;
            ag.set_unit_state(x, -1.0);
            ag.set_unit_state(z, 1.0);
            ag.step_observe(&[a, b], None);
            ag.step_observe(&[0.0, 0.0], None);
            max_sub_err = max_sub_err.max((ag.unit_state(x).unwrap() - 0.5 * (a - b)).abs());
        }
    }
    if max_sub_err >= 1e-14 {
        println!("  [FAIL] Stage 12.2 2-step subtraction err={max_sub_err:e}");
        return false;
    }

    // 2. Active directed 3-cycle 3-term conservation + read-only query + frozen model_bytes + ckpt parity.
    let mut ccfg = UnifiedDynConfig::new(1, 2, 8281);
    ccfg.enable_evolution = false;
    let mut cyc = UnifiedDynAgent::new(ccfg);
    let u1 = cyc.add_unit(
        SignedSrc::new(Src::Obs(0), false),
        SignedSrc::ONE,
        SignedSrc::new(Src::Unit(3), false),
        1.0,
        true,
    );
    let u2 = cyc.add_unit(
        SignedSrc::new(Src::Unit(u1), false),
        SignedSrc::ONE,
        SignedSrc::ONE,
        0.5,
        true,
    );
    let u3 = cyc.add_unit(
        SignedSrc::new(Src::Unit(u2), false),
        SignedSrc::new(Src::Unit(u2), false),
        SignedSrc::ONE,
        0.5,
        true,
    );
    if (u1, u2, u3) != (1, 2, 3) {
        println!("  [FAIL] Stage 12.2 unexpected cyclic unit ids");
        return false;
    }
    let mut rng = 8282u64;
    let mut y = 1.0;
    cyc.step_observe(&[y], None);
    for _ in 0..800 {
        let a = (next_u32(&mut rng) % 2) as usize;
        let yn = if (next_u32(&mut rng) % 10) < 8 { y } else { -y };
        let r = if (a == 1) == (yn > 0.0) { 1.0 } else { 0.0 };
        cyc.step_transition(a, r, &[yn], false, true);
        y = yn;
    }
    let st = cyc.stats();
    let all_fed = cyc.units().iter().all(|u| u.trophic_in_total > 0.0);
    if cyc.dangling_ref_count() != 0
        || st.ext_injected_total <= 1.0
        || !all_fed
        || cyc.conservation_error() >= 1e-11
    {
        println!(
            "  [FAIL] Stage 12.2 cyclic conservation inj={} all_fed={} err={:e}",
            st.ext_injected_total,
            all_fed,
            cyc.conservation_error()
        );
        return false;
    }
    let before = save_bytes(&cyc).unwrap();
    let _ = cyc.query_action();
    let _ = cyc.query_q_values();
    let _ = cyc.units();
    let _ = cyc.stats();
    if before != save_bytes(&cyc).unwrap() {
        println!("  [FAIL] Stage 12.2 read-only query mutated state");
        return false;
    }
    let mb = cyc.model_bytes().unwrap();
    let mut fz = cyc.clone();
    for _ in 0..40 {
        let yn = if (next_u32(&mut rng) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        let _ = fz.step_observe_with_gate_override(&[yn], Some(0), Some(&[(u2, 0.5)]));
        fz.step_transition(0, 1.0, &[yn], false, false);
    }
    if mb != fz.model_bytes().unwrap() {
        println!("  [FAIL] Stage 12.2 frozen/gate-override mutated persistent model");
        return false;
    }
    let mut copy: UnifiedDynAgent = load_bytes(&before).unwrap();
    for _ in 0..80 {
        let a = (next_u32(&mut rng) % 2) as usize;
        let yn = if (next_u32(&mut rng) & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        let r = if (a == 1) == (yn > 0.0) { 1.0 } else { 0.0 };
        cyc.step_transition(a, r, &[yn], false, true);
        copy.step_transition(a, r, &[yn], false, true);
    }
    if save_bytes(&cyc).unwrap() != save_bytes(&copy).unwrap() {
        println!("  [FAIL] Stage 12.2 checkpoint continuation diverged");
        return false;
    }

    // 3. 6,000-step evolution across Normal / Shuffled-Trophic / Trophic-OFF:
    //    zero dangling refs on every tick + evictions > 0 + 3-term conservation < 1e-11.
    for (idx, (trophic, shuffle)) in [(true, false), (true, true), (false, false)]
        .into_iter()
        .enumerate()
    {
        let seed = 8284 + (idx as u64);
        let mut ecfg = UnifiedDynConfig::new(2, 2, seed);
        ecfg.enable_trophic_credit = trophic;
        ecfg.shuffle_trophic_recipient = shuffle;
        let mut evo = UnifiedDynAgent::new(ecfg);
        let mut erng = seed * 131 + 7;
        let sign = |r: &mut u64| if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 };
        let mut cp = sign(&mut erng);
        let mut cc = sign(&mut erng);
        let mut yc = sign(&mut erng);
        evo.step_observe(&[cc, yc], None);
        for step in 0..6_000 {
            let a = if (next_u32(&mut erng) % 4) == 0 {
                (next_u32(&mut erng) % 2) as usize
            } else {
                evo.query_action()
                    .unwrap_or((next_u32(&mut erng) % 2) as usize)
            };
            let r = if (a == 1) == (yc * cp > 0.0) {
                1.0
            } else {
                0.0
            };
            cp = cc;
            cc = sign(&mut erng);
            yc = sign(&mut erng);
            evo.step_transition(a, r, &[cc, yc], false, true);
            if evo.dangling_ref_count() != 0 {
                println!(
                    "  [FAIL] Stage 12.2 dangling ref arm={idx} step={step} count={}",
                    evo.dangling_ref_count()
                );
                return false;
            }
        }
        let est = evo.stats();
        if est.evictions_total == 0 || evo.conservation_error() >= 1e-11 {
            println!(
                "  [FAIL] Stage 12.2 evo arm={idx} evictions={} err={:e}",
                est.evictions_total,
                evo.conservation_error()
            );
            return false;
        }
    }

    // 4. Full-trajectory white-noise silence on dev seed 8290 (6,000 steps).
    let mut wn = UnifiedDynAgent::new(UnifiedDynConfig::new(3, 3, 8290));
    let mut wrng = 8291u64;
    let rand_obs = |r: &mut u64| -> [f64; 3] {
        [
            if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 },
            if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 },
            if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 },
        ]
    };
    let o0 = rand_obs(&mut wrng);
    wn.step_observe(&o0, None);
    for step in 0..6_000 {
        let a = (next_u32(&mut wrng) % 3) as usize;
        let r = f64::from(next_u32(&mut wrng) & 1);
        let no = rand_obs(&mut wrng);
        wn.step_transition(a, r, &no, false, true);
        if wn.dangling_ref_count() != 0 {
            println!("  [FAIL] Stage 12.2 WN dangling ref at step={step}");
            return false;
        }
    }
    let wst = wn.stats();
    if wst.max_c_seen != 0.0
        || wst.active_steps_total != 0
        || wst.ext_injected_total > 1e-12
        || wn.conservation_error() >= 1e-11
    {
        println!(
            "  [FAIL] Stage 12.2 full-trajectory WN silence violated (max_c={}, act_steps={}, inj={})",
            wst.max_c_seen, wst.active_steps_total, wst.ext_injected_total
        );
        return false;
    }

    println!(
        "  [PASS] Stage 12.2 unified (boundedness / 2-step sub / cycle conservation / readonly+ckpt / zero-dangling evo / full-traj WN silence)"
    );
    true
}

pub(super) fn check_stage12_3_second_order() -> bool {
    // 1. P0 active-set consistency stress test: cap=2 while 3 independent additive signals qualify.
    let mut cfg = UnifiedDynConfig::new(3, 2, 8490);
    cfg.max_active_units = 2;
    cfg.max_units = 24;
    let mut ag = UnifiedDynAgent::new(cfg);
    for ch in 0..3 {
        let _ = ag.add_unit(
            SignedSrc::new(Src::Obs(ch), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
    }
    let mut rng = 8491u64;
    let sign = |r: &mut u64| if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 };
    let mut obs = [sign(&mut rng), sign(&mut rng), sign(&mut rng)];
    ag.step_observe(&obs, None);
    let mut hit_cap = false;
    for step in 0..4_000 {
        let a = if (next_u32(&mut rng) % 4) == 0 {
            (next_u32(&mut rng) % 2) as usize
        } else {
            ag.query_action()
                .unwrap_or((next_u32(&mut rng) % 2) as usize)
        };
        let sum = (obs[0] + obs[1] + obs[2]) / 6.0;
        let r = 0.5 + if a == 1 { sum } else { -sum };
        obs = [sign(&mut rng), sign(&mut rng), sign(&mut rng)];
        ag.step_transition(a, r, &obs, false, true);
        if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
            println!(
                "  [FAIL] Stage 12.3 P0 invariant violated at step={step} consistent={} dang={}",
                ag.active_set_consistent(),
                ag.dangling_ref_count()
            );
            return false;
        }
        if ag.stats().active_unit_count == 2 {
            hit_cap = true;
        }
    }
    if !hit_cap || ag.conservation_error() >= 1e-11 {
        println!(
            "  [FAIL] Stage 12.3 P0 cap stress failed hit_cap={hit_cap} err={:e}",
            ag.conservation_error()
        );
        return false;
    }

    // 2. Template-free S^{(2)} triple contract on 5-channel E3b (read-only / frozen / checkpoint parity).
    let mut ecfg = UnifiedDynConfig::new(5, 2, 8492);
    ecfg.enable_second_order_nomination = true;
    let mut evo = UnifiedDynAgent::new(ecfg);
    let mut erng = 8493u64;
    let mut tr = 1.0;
    let mut pr = false;
    let mut gen_e3b = |r: &mut u64| -> ([f64; 5], f64) {
        if (next_u32(r) % 100) == 0 {
            tr = -tr;
        }
        let y = if pr { tr } else { sign(r) };
        let a = sign(r);
        let nr = (next_u32(r) % 100) < 14;
        let b = if nr { a } else { -a };
        let d1 = sign(r);
        let dr = (next_u32(r) % 100) < 14;
        let d2 = if dr { d1 } else { -d1 };
        pr = nr;
        ([a, b, d1, d2, y], tr)
    };
    let (o0, mut ct) = gen_e3b(&mut erng);
    evo.step_observe(&o0, None);
    for step in 0..2_000 {
        let a = (next_u32(&mut erng) % 2) as usize;
        let r = if (a == 1) == (ct > 0.0) { 1.0 } else { 0.0 };
        let (no, nt) = gen_e3b(&mut erng);
        evo.step_transition(a, r, &no, false, true);
        ct = nt;
        if !evo.active_set_consistent() || evo.dangling_ref_count() != 0 {
            println!("  [FAIL] Stage 12.3 S2 evolution invariant failed at step={step}");
            return false;
        }
    }
    if evo.stats().nomination_ops_total == 0 || evo.conservation_error() >= 1e-11 {
        println!(
            "  [FAIL] Stage 12.3 S2 ops/conservation failed ops={} err={:e}",
            evo.stats().nomination_ops_total,
            evo.conservation_error()
        );
        return false;
    }
    let before = save_bytes(&evo).unwrap();
    let _ = evo.query_action();
    let _ = evo.query_q_values();
    let _ = evo.units();
    let _ = evo.stats();
    if before != save_bytes(&evo).unwrap() {
        println!("  [FAIL] Stage 12.3 read-only query mutated state");
        return false;
    }
    let mb = evo.model_bytes().unwrap();
    let mut fz = evo.clone();
    for _ in 0..40 {
        let (no, _) = gen_e3b(&mut erng);
        fz.step_transition(0, 1.0, &no, false, false);
    }
    if mb != fz.model_bytes().unwrap() {
        println!("  [FAIL] Stage 12.3 frozen execution mutated model_bytes");
        return false;
    }
    let mut copy: UnifiedDynAgent = load_bytes(&before).unwrap();
    for _ in 0..80 {
        let a = (next_u32(&mut erng) % 2) as usize;
        let (no, nt) = gen_e3b(&mut erng);
        let r = if (a == 1) == (nt > 0.0) { 1.0 } else { 0.0 };
        evo.step_transition(a, r, &no, false, true);
        copy.step_transition(a, r, &no, false, true);
    }
    if save_bytes(&evo).unwrap() != save_bytes(&copy).unwrap() {
        println!("  [FAIL] Stage 12.3 checkpoint continuation diverged");
        return false;
    }

    // 3. Full-trajectory 5-channel white-noise silence (6,000 steps, dev seed 8495).
    let mut wn = UnifiedDynAgent::new(UnifiedDynConfig::new(5, 3, 8495));
    let mut wrng = 8496u64;
    let rand5 = |r: &mut u64| -> [f64; 5] { [sign(r), sign(r), sign(r), sign(r), sign(r)] };
    let wo0 = rand5(&mut wrng);
    wn.step_observe(&wo0, None);
    for step in 0..6_000 {
        let a = (next_u32(&mut wrng) % 3) as usize;
        let r = f64::from(next_u32(&mut wrng) & 1);
        let no = rand5(&mut wrng);
        wn.step_transition(a, r, &no, false, true);
        if !wn.active_set_consistent() || wn.dangling_ref_count() != 0 {
            println!("  [FAIL] Stage 12.3 5ch WN invariant failed at step={step}");
            return false;
        }
    }
    let wst = wn.stats();
    if wst.max_c_seen != 0.0
        || wst.active_steps_total != 0
        || wst.ext_injected_total > 1e-12
        || wn.conservation_error() >= 1e-11
    {
        println!(
            "  [FAIL] Stage 12.3 5ch WN silence violated max_c={} act_steps={} inj={}",
            wst.max_c_seen, wst.active_steps_total, wst.ext_injected_total
        );
        return false;
    }

    println!(
        "  [PASS] Stage 12.3 second-order (P0 active-set cap / S2 triple+ckpt / zero-dangling / 5ch full-traj WN silence)"
    );
    true
}

pub(super) fn check_stage12_4_selection_pressure() -> bool {
    let sign = |r: &mut u64| if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 };
    let u01 = |r: &mut u64| (next_u32(r) as f64) / ((u32::MAX as f64) + 1.0);

    // 1. Harvest/Famine state-dependent propensity confounding: exact IPW zero action gain & 0 swaps.
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, 8590);
        cfg.max_active_units = 1;
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let _u_inc = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let u_cand = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut er = 8591u64;
        let mut pr = 8592u64;
        let mut harvest = (next_u32(&mut er) & 1) == 0;
        let mut z = sign(&mut er);
        ag.step_observe(&[if harvest { 1.0 } else { -1.0 }, z], None);
        for step in 0..8_000 {
            let p0 = if harvest { 0.9 } else { 0.1 };
            let (a, mu) = if u01(&mut pr) < p0 {
                (0usize, p0)
            } else {
                (1usize, 1.0 - p0)
            };
            let r = if harvest { 1.0 } else { 0.0 };
            harvest = (next_u32(&mut er) & 1) == 0;
            z = sign(&mut er);
            ag.step_transition_with_prob(
                a,
                Some(mu),
                r,
                &[if harvest { 1.0 } else { -1.0 }, z],
                false,
                true,
            );
            if !ag.active_set_consistent() {
                println!("  [FAIL] Stage 12.4 Harvest/Famine active_set_consistent at step={step}");
                return false;
            }
        }
        let cand_ag = ag
            .units()
            .into_iter()
            .find(|u| u.id == u_cand)
            .map_or(1.0, |u| u.act_gain_mean.abs());
        if cand_ag >= 0.05 || ag.stats().swaps_total != 0 || ag.conservation_error() >= 1e-10 {
            println!(
                "  [FAIL] Stage 12.4 Harvest/Famine IPW failed |act_gain|={cand_ag:.4} swaps={} cons={:e}",
                ag.stats().swaps_total,
                ag.conservation_error()
            );
            return false;
        }
    }

    // 2. 60%/40% deploy == validate replacement trap: cap=1 must NOT swap j (60%) for i (40%).
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, 8593);
        cfg.max_active_units = 1;
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let uj = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let ui = ag.add_unit(
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut er = 8594u64;
        let mut pr = 8595u64;
        let gen_ctx = |r: &mut u64| -> ([f64; 2], f64) {
            let sg = sign(r);
            if u01(r) < 0.60 {
                ([1.0 * sg, -0.5 * sg], sg)
            } else {
                ([-0.5 * sg, 1.0 * sg], sg)
            }
        };
        let (o0, mut cur_s) = gen_ctx(&mut er);
        ag.step_observe(&o0, None);
        for step in 0..10_000 {
            let a = (next_u32(&mut pr) % 2) as usize;
            let r = if (a == 1) == (cur_s > 0.0) { 1.0 } else { 0.0 };
            let (no, ns) = gen_ctx(&mut er);
            ag.step_transition_with_prob(a, Some(0.5), r, &no, false, true);
            cur_s = ns;
            if !ag.active_set_consistent() {
                println!("  [FAIL] Stage 12.4 60/40 active_set_consistent at step={step}");
                return false;
            }
        }
        let j_act = ag.units().into_iter().any(|u| u.id == uj && u.c > 0.0);
        let i_act = ag.units().into_iter().any(|u| u.id == ui && u.c > 0.0);
        if !j_act || i_act || ag.conservation_error() >= 1e-10 {
            println!(
                "  [FAIL] Stage 12.4 60/40 trap violated j_act={j_act} i_act={i_act} cons={:e}",
                ag.conservation_error()
            );
            return false;
        }
    }

    // 3. IPW + 7-channel obs_cursor triple contract (read-only / frozen model_bytes / ckpt parity).
    {
        let mut cfg = UnifiedDynConfig::new(7, 2, 8596);
        cfg.max_active_units = 1;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = 8597u64;
        let mut pr = 8598u64;
        let rand7 = |r: &mut u64| -> [f64; 7] {
            [
                sign(r),
                sign(r),
                sign(r),
                sign(r),
                sign(r),
                sign(r),
                sign(r),
            ]
        };
        let mut obs = rand7(&mut er);
        ag.step_observe(&obs, None);
        for step in 0..2_000 {
            let greedy = ag.query_action();
            let a = if u01(&mut pr) < 0.25 {
                (next_u32(&mut pr) % 2) as usize
            } else {
                greedy.unwrap_or_else(|| (next_u32(&mut pr) % 2) as usize)
            };
            let mu = match greedy {
                Some(g) => {
                    if a == g {
                        0.875
                    } else {
                        0.125
                    }
                }
                None => 0.5,
            };
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.30 * (obs[5] * obs[6]) + 0.15 * a_sign * (obs[0] * obs[1]);
            obs = rand7(&mut er);
            ag.step_transition_with_prob(a, Some(mu), r, &obs, false, true);
            if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                println!("  [FAIL] Stage 12.4 IPW 7ch invariant failed at step={step}");
                return false;
            }
        }
        if ag.conservation_error() >= 1e-11 {
            println!(
                "  [FAIL] Stage 12.4 IPW 7ch conservation err={:e}",
                ag.conservation_error()
            );
            return false;
        }
        let before = save_bytes(&ag).unwrap();
        let _ = ag.query_action();
        let _ = ag.query_q_values();
        let _ = ag.units();
        let _ = ag.stats();
        if before != save_bytes(&ag).unwrap() {
            println!("  [FAIL] Stage 12.4 read-only query mutated state");
            return false;
        }
        let mb = ag.model_bytes().unwrap();
        let mut fz = ag.clone();
        for _ in 0..40 {
            let no = rand7(&mut er);
            fz.step_transition_with_prob(0, Some(0.5), 0.5, &no, false, false);
        }
        if mb != fz.model_bytes().unwrap() {
            println!("  [FAIL] Stage 12.4 frozen IPW execution mutated model_bytes");
            return false;
        }
        let mut copy: UnifiedDynAgent = load_bytes(&before).unwrap();
        for _ in 0..100 {
            let a = (next_u32(&mut pr) % 2) as usize;
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.30 * (obs[5] * obs[6]) + 0.15 * a_sign * (obs[0] * obs[1]);
            obs = rand7(&mut er);
            ag.step_transition_with_prob(a, Some(0.5), r, &obs, false, true);
            copy.step_transition_with_prob(a, Some(0.5), r, &obs, false, true);
        }
        if save_bytes(&ag).unwrap() != save_bytes(&copy).unwrap() {
            println!("  [FAIL] Stage 12.4 IPW checkpoint continuation diverged");
            return false;
        }
    }

    // 4. Full-trajectory 5-channel white-noise silence with IPW active (dev seed 8599, 6,000 steps).
    {
        let mut wn = UnifiedDynAgent::new(UnifiedDynConfig::new(5, 3, 8599));
        let mut wr = 8599u64 * 131 + 7;
        let rand5 = |r: &mut u64| -> [f64; 5] { [sign(r), sign(r), sign(r), sign(r), sign(r)] };
        let o0 = rand5(&mut wr);
        wn.step_observe(&o0, None);
        for step in 0..6_000 {
            let a = (next_u32(&mut wr) % 3) as usize;
            let r = f64::from(next_u32(&mut wr) & 1);
            let no = rand5(&mut wr);
            wn.step_transition_with_prob(a, Some(1.0 / 3.0), r, &no, false, true);
            if !wn.active_set_consistent() || wn.dangling_ref_count() != 0 {
                println!("  [FAIL] Stage 12.4 IPW 5ch WN invariant failed at step={step}");
                return false;
            }
        }
        let wst = wn.stats();
        if wst.max_c_seen != 0.0
            || wst.active_steps_total != 0
            || wst.swaps_total != 0
            || wst.ext_injected_total > 1e-12
            || wn.conservation_error() >= 1e-11
        {
            println!(
                "  [FAIL] Stage 12.4 IPW 5ch WN silence violated max_c={} act_steps={} swaps={} inj={}",
                wst.max_c_seen, wst.active_steps_total, wst.swaps_total, wst.ext_injected_total
            );
            return false;
        }
    }

    println!(
        "  [PASS] Stage 12.4 selection pressure (Harvest/Famine IPW=0 / 60-40 swap trap / 7ch+IPW triple+ckpt / IPW 5ch WN silence)"
    );
    true
}

pub(super) fn check_stage12_5_coverage_and_fixes() -> bool {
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

    // 1. Non-vacuous Harvest/Famine with NON-FIXED incumbent + orthogonal candidate (seed 8690):
    //    true policy probs -> 0 swaps & min_blocks >= 8; corrupted [0.5, 0.5] -> nonzero false gain!
    {
        let mut true_swaps = 0u64;
        let mut min_blk = u64::MAX;
        let mut corrupt_gain = 0.0f64;
        for (arm, corrupt, bg_on) in [(0, false, true), (1, false, false), (2, true, false)] {
            let mut cfg = UnifiedDynConfig::new(3, 2, 8690);
            cfg.max_active_units = 1;
            cfg.enable_evolution = false;
            cfg.enable_predictive_baseline = bg_on;
            let mut ag = UnifiedDynAgent::new(cfg);
            let u_inc = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_cand = ag.add_unit(
                SignedSrc::new(Src::Obs(2), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut er = 8691u64;
            let mut pr = 8692u64;
            let mut x = [sign(&mut er), sign(&mut er), sign(&mut er)];
            ag.step_observe(&x, None);
            for _ in 0..1_500 {
                let probs = [0.5, 0.5];
                let a = sample_p(&probs, &mut pr);
                let a_sign = if a == 1 { 1.0 } else { -1.0 };
                let r = 0.5 + 0.25 * a_sign * x[1];
                x = [sign(&mut er), sign(&mut er), sign(&mut er)];
                ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            }
            if !ag.units().iter().any(|u| u.id == u_inc && u.c > 0.0) {
                println!("  [FAIL] Stage 12.5 Harvest/Famine non-fixed incumbent did not activate");
                return false;
            }
            let sw0 = ag.stats().swaps_total;
            let mut harvest = (next_u32(&mut er) & 1) == 0;
            let mut z = sign(&mut er);
            let mut w = sign(&mut er);
            ag.step_observe(&[if harvest { 1.0 } else { -1.0 }, z, w], None);
            for step in 0..5_000 {
                let cand_a = usize::from(w > 0.0);
                let p_cand = if harvest { 0.9 } else { 0.1 };
                let true_probs = if cand_a == 0 {
                    [p_cand, 1.0 - p_cand]
                } else {
                    [1.0 - p_cand, p_cand]
                };
                let a = sample_p(&true_probs, &mut pr);
                let reported = if corrupt { [0.5, 0.5] } else { true_probs };
                let r = if harvest { 0.80 } else { 0.20 } + 0.15 * z;
                harvest = (next_u32(&mut er) & 1) == 0;
                z = sign(&mut er);
                w = sign(&mut er);
                ag.step_transition_with_policy(
                    a,
                    Some(&reported),
                    r,
                    &[if harvest { 1.0 } else { -1.0 }, z, w],
                    false,
                    true,
                );
                if !ag.active_set_consistent() {
                    println!("  [FAIL] Stage 12.5 HF active_set_consistent at step={step}");
                    return false;
                }
            }
            if ag.conservation_error() >= 1e-12 {
                println!(
                    "  [FAIL] Stage 12.5 HF Kahan cons={:e}",
                    ag.conservation_error()
                );
                return false;
            }
            let sw = ag.stats().swaps_total - sw0;
            let u_info = ag.units().into_iter().find(|u| u.id == u_cand).unwrap();
            if arm < 2 {
                true_swaps += sw;
                min_blk = min_blk.min(u_info.swap_cand_blocks.min(u_info.swap_inc_blocks));
            } else {
                corrupt_gain = u_info.swap_gain_mean;
            }
        }
        if true_swaps != 0 || min_blk < 8 || corrupt_gain < 0.05 {
            println!(
                "  [FAIL] Stage 12.5 non-vacuous HF failed true_swaps={true_swaps} min_blk={min_blk} corrupt_gain={corrupt_gain:.4}"
            );
            return false;
        }
    }

    // 2. Multi-action (0.97, 0.015, 0.015) full-policy positivity: exact zero fake surplus.
    {
        let mut cfg = UnifiedDynConfig::new(2, 3, 8693);
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let _u = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let mut er = 8693u64 * 131 + 1;
        let mut pr = 8693u64 * 131 + 2;
        let probs = [0.97, 0.015, 0.015];
        ag.step_observe(&[1.0, -1.0], None);
        for _ in 0..4_000 {
            let a = sample_p(&probs, &mut pr);
            let x = [sign(&mut er), sign(&mut er)];
            ag.step_transition_with_policy(a, Some(&probs), 0.5, &x, false, true);
        }
        if ag.stats().ext_act_surplus_ema != 0.0 || ag.stats().swaps_total != 0 {
            println!(
                "  [FAIL] Stage 12.5 3-action low-tail leaked surplus={:.6} swaps={}",
                ag.stats().ext_act_surplus_ema,
                ag.stats().swaps_total
            );
            return false;
        }
    }

    // 3. Tight active-cone mastery_silence: active + ancestor preserved, unrelated dormant decays.
    {
        let mut cfg = UnifiedDynConfig::new(4, 2, 8694);
        cfg.enable_evolution = false;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u_anc = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u_act = ag.add_unit(
            SignedSrc::new(Src::Unit(u_anc), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            1.0,
            true,
        );
        let u_dorm = ag.add_unit(
            SignedSrc::new(Src::Obs(2), false),
            SignedSrc::new(Src::Obs(3), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let mut er = 8694u64 * 997 + 1;
        let mut pr = 8694u64 * 997 + 2;
        let mut x = [sign(&mut er), sign(&mut er), sign(&mut er), sign(&mut er)];
        ag.step_observe(&x, None);
        for _ in 0..2_000 {
            let probs = [0.5, 0.5];
            let a = sample_p(&probs, &mut pr);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.20 * a_sign * (x[0] * x[1]) + 0.25 * (x[2] * x[3]);
            x = [sign(&mut er), sign(&mut er), sign(&mut er), sign(&mut er)];
            ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
        }
        let mut e_act_mid = 0.0;
        let mut e_anc_mid = 0.0;
        for step in 0..6_000 {
            let (probs, _) = ag.query_action_policy(0.0);
            let a = sample_p(&probs, &mut pr);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.20 * a_sign * (x[0] * x[1]);
            x = [sign(&mut er), sign(&mut er), sign(&mut er), sign(&mut er)];
            ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            if step == 1_000 {
                let us = ag.units();
                e_act_mid = us.iter().find(|u| u.id == u_act).unwrap().energy;
                e_anc_mid = us.iter().find(|u| u.id == u_anc).unwrap().energy;
            }
        }
        let us = ag.units();
        let e_act = us.iter().find(|u| u.id == u_act).unwrap().energy;
        let e_anc = us.iter().find(|u| u.id == u_anc).unwrap().energy;
        let e_dorm = us.iter().find(|u| u.id == u_dorm).unwrap().energy;
        if (e_act - e_act_mid).abs() >= 1e-6
            || (e_anc - e_anc_mid).abs() >= 1e-6
            || e_dorm >= 0.05
            || ag.conservation_error() >= 1e-12
        {
            println!(
                "  [FAIL] Stage 12.5 active-cone mastery_silence failed act={e_act_mid:.2}->{e_act:.2} anc={e_anc_mid:.2}->{e_anc:.2} dorm={e_dorm:.4} cons={:e}",
                ag.conservation_error()
            );
            return false;
        }
    }

    // 4. 9ch + TwoArmStat + bg_ids + query_action_policy triple contract + checkpoint parity + Kahan < 1e-12.
    {
        let mut cfg = UnifiedDynConfig::new(9, 2, 8696);
        cfg.max_active_units = 1;
        cfg.enable_active_probe = true;
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = 8697u64;
        let mut pr = 8698u64;
        let rand9 = |r: &mut u64| -> [f64; 9] {
            [
                sign(r),
                sign(r),
                sign(r),
                sign(r),
                sign(r),
                sign(r),
                sign(r),
                sign(r),
                sign(r),
            ]
        };
        let mut obs = rand9(&mut er);
        ag.step_observe(&obs, None);
        for step in 0..2_500 {
            let (probs, _) = ag.query_action_policy(0.15);
            let a = sample_p(&probs, &mut pr);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.30 * (obs[3] * obs[4]) + 0.15 * a_sign * (obs[0] * obs[1]);
            obs = rand9(&mut er);
            ag.step_transition_with_policy(a, Some(&probs), r, &obs, false, true);
            if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                println!("  [FAIL] Stage 12.5 9ch invariant failed at step={step}");
                return false;
            }
        }
        if ag.conservation_error() >= 1e-12 {
            println!(
                "  [FAIL] Stage 12.5 9ch Kahan cons={:e}",
                ag.conservation_error()
            );
            return false;
        }
        let before = save_bytes(&ag).unwrap();
        let _ = ag.query_action();
        let _ = ag.query_q_values();
        let _ = ag.query_action_policy(0.05);
        let _ = ag.query_action_policy(0.0);
        let _ = ag.units();
        let _ = ag.stats();
        if before != save_bytes(&ag).unwrap() {
            println!("  [FAIL] Stage 12.5 read-only query_action_policy mutated state");
            return false;
        }
        let mb = ag.model_bytes().unwrap();
        let mut fz = ag.clone();
        for _ in 0..40 {
            let no = rand9(&mut er);
            fz.step_transition_with_policy(0, Some(&[0.5, 0.5]), 0.5, &no, false, false);
        }
        if mb != fz.model_bytes().unwrap() {
            println!("  [FAIL] Stage 12.5 frozen execution mutated model_bytes");
            return false;
        }
        let mut copy: UnifiedDynAgent = load_bytes(&before).unwrap();
        for _ in 0..100 {
            let (p1, f1) = ag.query_action_policy(0.05);
            let (p2, f2) = copy.query_action_policy(0.05);
            if p1 != p2 || f1 != f2 {
                println!("  [FAIL] Stage 12.5 checkpoint query_action_policy diverged");
                return false;
            }
            let a = sample_p(&p1, &mut pr);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = 0.5 + 0.30 * (obs[3] * obs[4]) + 0.15 * a_sign * (obs[0] * obs[1]);
            obs = rand9(&mut er);
            ag.step_transition_with_policy(a, Some(&p1), r, &obs, false, true);
            copy.step_transition_with_policy(a, Some(&p2), r, &obs, false, true);
        }
        if save_bytes(&ag).unwrap() != save_bytes(&copy).unwrap() {
            println!("  [FAIL] Stage 12.5 checkpoint continuation diverged");
            return false;
        }
    }

    // 5. Full-trajectory 5ch 3-action white-noise silence WITH active_probe=true & full-policy IPW (seed 8699).
    {
        let mut cfg = UnifiedDynConfig::new(5, 3, 8699);
        cfg.enable_active_probe = true;
        let mut wn = UnifiedDynAgent::new(cfg);
        let mut wr = 8699u64 * 131 + 7;
        let mut pr = 8699u64 * 131 + 11;
        let rand5 = |r: &mut u64| -> [f64; 5] { [sign(r), sign(r), sign(r), sign(r), sign(r)] };
        let o0 = rand5(&mut wr);
        wn.step_observe(&o0, None);
        let mut probe_cnt = 0usize;
        for step in 0..6_000 {
            let (probs, probed) = wn.query_action_policy(0.20);
            if probed {
                probe_cnt += 1;
            }
            let a = sample_p(&probs, &mut pr);
            let r = f64::from(next_u32(&mut wr) & 1);
            let no = rand5(&mut wr);
            wn.step_transition_with_policy(a, Some(&probs), r, &no, false, true);
            if !wn.active_set_consistent() || wn.dangling_ref_count() != 0 {
                println!("  [FAIL] Stage 12.5 5ch 3-act WN invariant failed at step={step}");
                return false;
            }
        }
        let wst = wn.stats();
        if wst.max_c_seen != 0.0
            || wst.active_steps_total != 0
            || wst.swaps_total != 0
            || probe_cnt != 0
            || wst.ext_injected_total > 1e-12
            || wn.conservation_error() >= 1e-12
        {
            println!(
                "  [FAIL] Stage 12.5 5ch 3-act WN silence violated max_c={} act_steps={} swaps={} probes={} inj={}",
                wst.max_c_seen,
                wst.active_steps_total,
                wst.swaps_total,
                probe_cnt,
                wst.ext_injected_total
            );
            return false;
        }
    }

    println!(
        "  [PASS] Stage 12.5 coverage & fixes (non-vacuous HF / 3-act positivity / active-cone mastery / 9ch+TwoArm+bg triple+ckpt / Kahan <1e-12 / 3-act active-probe WN silence)"
    );
    true
}

pub(super) fn check_stage12_6_plasticity_memory() -> bool {
    let sign = |r: &mut u64| if (next_u32(r) & 1) == 0 { 1.0 } else { -1.0 };
    let u01 = |r: &mut u64| (next_u32(r) as f64) / ((u32::MAX as f64) + 1.0);
    let sample_p = |probs: &[f64], r: &mut u64| -> usize {
        let u = u01(r);
        let mut acc = 0.0;
        for (i, &p) in probs.iter().enumerate() {
            acc += p;
            if u < acc {
                return i;
            }
        }
        probs.len().saturating_sub(1)
    };

    // 1. Triple contract (read-only byte-exactness, frozen model_bytes parity, mid-run checkpoint
    //    continuation parity) with BOTH enable_adaptive_rls=true & enable_adaptive_alpha=true (seed 8790).
    {
        let mut cfg = UnifiedDynConfig::new(3, 2, 8790);
        cfg.max_active_units = 2;
        cfg.enable_adaptive_rls = true;
        cfg.enable_adaptive_alpha = true;
        cfg.enable_active_probe = true;
        cfg.alpha_pool = vec![1.0, 0.25, 0.0625, 0.015625];
        let mut ag = UnifiedDynAgent::new(cfg);
        let mut er = 8791u64;
        let mut pr = 8792u64;
        let mut obs = [sign(&mut er), sign(&mut er), sign(&mut er)];
        ag.step_observe(&obs, None);
        for step in 0..1_200 {
            let (probs, _) = ag.query_action_policy(0.15);
            let a = sample_p(&probs, &mut pr);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = if a_sign * obs[0] > 0.0 { 1.0 } else { 0.0 };
            obs = [sign(&mut er), sign(&mut er), sign(&mut er)];
            ag.step_transition_with_policy(a, Some(&probs), r, &obs, false, true);
            if !ag.active_set_consistent() || ag.dangling_ref_count() != 0 {
                println!("  [FAIL] Stage 12.6 triple invariant failed at step={step}");
                return false;
            }
        }
        if ag.conservation_error() >= 1e-12 {
            println!(
                "  [FAIL] Stage 12.6 Kahan conservation={:e}",
                ag.conservation_error()
            );
            return false;
        }
        let before = save_bytes(&ag).unwrap();
        let _ = ag.query_action();
        let _ = ag.query_q_values();
        let _ = ag.query_action_policy(0.10);
        let _ = ag.readout_lambdas();
        for u in ag.units() {
            let _ = ag.unit_alpha(u.id);
            let _ = ag.unit_v_state(u.id);
        }
        if before != save_bytes(&ag).unwrap() {
            println!("  [FAIL] Stage 12.6 read-only query mutated adaptive state");
            return false;
        }
        let mb = ag.model_bytes().unwrap();
        let mut fz = ag.clone();
        for _ in 0..40 {
            let no = [sign(&mut er), sign(&mut er), sign(&mut er)];
            fz.step_transition_with_policy(0, Some(&[0.5, 0.5]), 1.0, &no, false, false);
        }
        if mb != fz.model_bytes().unwrap() {
            println!("  [FAIL] Stage 12.6 frozen execution mutated model_bytes");
            return false;
        }
        let mut copy: UnifiedDynAgent = load_bytes(&before).unwrap();
        for _ in 0..80 {
            let (p1, f1) = ag.query_action_policy(0.10);
            let (p2, f2) = copy.query_action_policy(0.10);
            if p1 != p2 || f1 != f2 || ag.readout_lambdas() != copy.readout_lambdas() {
                println!("  [FAIL] Stage 12.6 checkpoint query diverged");
                return false;
            }
            let a = sample_p(&p1, &mut pr);
            let a_sign = if a == 1 { 1.0 } else { -1.0 };
            let r = if a_sign * obs[0] > 0.0 { 1.0 } else { 0.0 };
            obs = [sign(&mut er), sign(&mut er), sign(&mut er)];
            ag.step_transition_with_policy(a, Some(&p1), r, &obs, false, true);
            copy.step_transition_with_policy(a, Some(&p2), r, &obs, false, true);
        }
        if save_bytes(&ag).unwrap() != save_bytes(&copy).unwrap() {
            println!("  [FAIL] Stage 12.6 checkpoint continuation diverged");
            return false;
        }
    }

    // 2. Bit-exact step-1 Q/action identity across all readout component swaps & unit alpha swap (seed 8793).
    {
        let mk = |seed: u64| {
            let mut cfg = UnifiedDynConfig::new(2, 2, seed);
            cfg.substeps = 1;
            cfg.enable_evolution = false;
            cfg.enable_adaptive_rls = true;
            cfg.enable_adaptive_alpha = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let uid = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                0.25,
                true,
            );
            (ag, uid)
        };
        let (mut a1, u1) = mk(8793);
        let (mut a2, u2) = mk(8793);
        let mut er1 = 8794u64;
        let mut er2 = 8794u64;
        let mut pr1 = 8795u64;
        let mut pr2 = 8795u64;
        let mut x1 = [sign(&mut er1), sign(&mut er1)];
        let mut x2 = [sign(&mut er2), sign(&mut er2)];
        a1.step_observe(&x1, None);
        a2.step_observe(&x2, None);
        for t in 0..800 {
            let p1 = [0.5, 0.5];
            let act1 = sample_p(&p1, &mut pr1);
            let law1 = if ((t / 100) % 2) == 0 { 1.0 } else { -1.0 };
            let r1 = 0.5 + 0.25 * law1 * (if act1 == 1 { 1.0 } else { -1.0 }) * x1[0];
            x1 = [sign(&mut er1), sign(&mut er1)];
            a1.step_transition_with_policy(act1, Some(&p1), r1, &x1, false, true);

            let act2 = sample_p(&p1, &mut pr2);
            let law2 = if u01(&mut er2) < 0.25 { -1.0 } else { 1.0 };
            let r2 = 0.5 + 0.25 * law2 * (if act2 == 1 { 1.0 } else { -1.0 }) * x2[0];
            x2 = [sign(&mut er2), sign(&mut er2)];
            a2.step_transition_with_policy(act2, Some(&p1), r2, &x2, false, true);
        }
        let q_base = a2.query_q_values();
        let act_base = a2.query_action();
        let mut s_beta = a2.clone();
        s_beta.swap_readout_beta_only_from(&a1);
        let mut s_p = a2.clone();
        s_p.swap_readout_p_only_from(&a1);
        let mut s_pb = a2.clone();
        s_pb.swap_readout_p_and_beta_from(&a1);
        let mut s_full = a2.clone();
        s_full.swap_readout_plasticity_from(&a1);
        let mut s_alpha = a2.clone();
        s_alpha.set_unit_alpha(u2, a1.unit_alpha(u1).unwrap());
        for (name, c) in [
            ("beta", &s_beta),
            ("P", &s_p),
            ("P+beta", &s_pb),
            ("full", &s_full),
            ("alpha", &s_alpha),
        ] {
            if c.query_q_values() != q_base || c.query_action() != act_base {
                println!("  [FAIL] Stage 12.6 swap ({name}) changed step-1 Q/action");
                return false;
            }
        }
    }

    // 3. Pre-seeded local reward-scale invariance across 1e-3 / 1.0 / 1e+3 (seed 8796).
    {
        let mut lams = [0.0; 3];
        let mut alphas = [0.0; 3];
        for (idx, scale) in [1e-3f64, 1.0, 1e3].into_iter().enumerate() {
            let mut cfg = UnifiedDynConfig::new(2, 2, 8796);
            cfg.substeps = 1;
            cfg.enable_evolution = false;
            cfg.enable_adaptive_rls = true;
            cfg.enable_adaptive_alpha = true;
            let mut ag = UnifiedDynAgent::new(cfg);
            let uid = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                0.25,
                true,
            );
            let mut er = 8797u64;
            let mut pr = 8798u64;
            let mut hist = [0.0f64; 31];
            let mut y = sign(&mut er);
            hist[0] = y;
            ag.step_observe(&[y, sign(&mut er)], None);
            for t in 1..2_000usize {
                let probs = [0.5, 0.5];
                let a = sample_p(&probs, &mut pr);
                let maj = if hist.iter().sum::<f64>() >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let r = scale * (0.5 + 0.5 * (if a == 1 { 1.0 } else { -1.0 }) * maj);
                y = sign(&mut er);
                hist[t % 31] = y;
                ag.step_transition_with_policy(
                    a,
                    Some(&probs),
                    r,
                    &[y, sign(&mut er)],
                    false,
                    true,
                );
            }
            let ls = ag.readout_lambdas();
            lams[idx] = 0.5 * (ls[0] + ls[1]);
            alphas[idx] = ag.unit_alpha(uid).unwrap();
        }
        let l_sp = (lams[0] - lams[1]).abs().max((lams[2] - lams[1]).abs());
        let a_sp = (alphas[0] - alphas[1])
            .abs()
            .max((alphas[2] - alphas[1]).abs());
        if l_sp >= 1e-12 || a_sp >= 1e-12 {
            println!(
                "  [FAIL] Stage 12.6 pre-seeded scale invariance violated l_sp={l_sp:e} a_sp={a_sp:e}"
            );
            return false;
        }
    }

    // 4. Fair 50/50 & 5% sparse skewed 5ch 3-act active-probe WN silence with adaptive flags ON (seed 8799).
    for (sparse, seed_off) in [(false, 0u64), (true, 1u64)] {
        let mut cfg = UnifiedDynConfig::new(5, 3, 8799 - seed_off);
        cfg.enable_active_probe = true;
        cfg.enable_adaptive_rls = true;
        cfg.enable_adaptive_alpha = true;
        let mut wn = UnifiedDynAgent::new(cfg);
        let mut wr = (8799 - seed_off) * 197 + 1;
        let mut pr = (8799 - seed_off) * 197 + 2;
        let rand5 = |r: &mut u64| -> [f64; 5] { [sign(r), sign(r), sign(r), sign(r), sign(r)] };
        let o0 = rand5(&mut wr);
        wn.step_observe(&o0, None);
        let mut probes = 0usize;
        for step in 0..6_000 {
            let (probs, probed) = wn.query_action_policy(0.20);
            if probed {
                probes += 1;
            }
            let a = sample_p(&probs, &mut pr);
            let r = if sparse {
                if u01(&mut wr) < 0.05 { 1.0 } else { 0.0 }
            } else {
                f64::from(next_u32(&mut wr) & 1)
            };
            let no = rand5(&mut wr);
            wn.step_transition_with_policy(a, Some(&probs), r, &no, false, true);
            if !wn.active_set_consistent() || wn.dangling_ref_count() != 0 {
                println!("  [FAIL] Stage 12.6 WN invariant failed sparse={sparse} step={step}");
                return false;
            }
        }
        let wst = wn.stats();
        if wst.max_c_seen != 0.0
            || wst.active_steps_total != 0
            || wst.swaps_total != 0
            || probes != 0
            || wst.ext_injected_total > 1e-12
            || wn.conservation_error() >= 1e-12
        {
            println!(
                "  [FAIL] Stage 12.6 WN silence violated sparse={sparse} max_c={} act={} sw={} p={}",
                wst.max_c_seen, wst.active_steps_total, wst.swaps_total, probes
            );
            return false;
        }
    }

    println!(
        "  [PASS] Stage 12.6 plasticity memory (adaptive triple+ckpt / bit-exact swap components / pre-seeded 1e-3..1e+3 scale / fair+5%-sparse 3-act WN silence)"
    );
    true
}
