//! Stage 12 (`dynamics`) hard architectural invariant verification (Check #19, dev seeds `8380..=8395`).

use isla_core::expr::next_u32;
use isla_core::{DynAgent, DynConfig, SignedSrc, Src, load_bytes, save_bytes};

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
