//! Stage 3.8 frozen confirmatory benchmarks on fresh unseen seeds `4940..=4951` (prereg `2e5b0da`):
//! Part B — disagreement-driven active verification, cost accounting, evidence-based handback,
//! tentative revocable body transfer, disconnect retraction, and passive continuation without control.

use crate::env::arcade::CourtKind;
use crate::env::async_grid::{ASYNC_H, ASYNC_LEN, ASYNC_W, AsyncShapeGrid, ShapePair};
use crate::env::grid::ActionMap;
use crate::env::Environment;
use crate::stage36::{GateRow, TpRow, bench_tp, pmap};
use crate::stage37::{CalibSeed, ModeStage37, NoiseShiftSeed, eval_s37_gates_prefixed, run_calib, run_mode_s37_seeds, run_noise_shift};
use isla_core::graph::Mode;
use isla_core::{Agent, AuthoritySource, ContextState, CoreConfig, SensoryInput, StepInput, VerifyMode};
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

const SEEDS: [u64; 12] = [5040, 5041, 5042, 5043, 5044, 5045, 5046, 5047, 5048, 5049, 5050, 5051];

#[derive(Clone, Serialize)]
pub struct RemapArm {
    pub info_frac: f64, pub v_ticks: u64, pub a2_ct_full: f64, pub a2_ct: f64, pub confirm_tick: u32,
    pub handbacks: u64, pub aborts: u64,
    pub distinguishable: u64, pub equal_ties: u64, pub self_sampled_wins: u64,
    pub verify_effort: f64, pub verify_utility: f64, pub a2_caps: u64,
}
#[derive(Clone, Serialize)]
pub struct RemapSeed {
    pub seed: u64, pub num_slots_at_switch: usize,
    pub dis: RemapArm, pub rnd: RemapArm, pub off: RemapArm, pub always: RemapArm,
}
#[derive(Clone, Serialize)]
pub struct DriftCostSeed {
    pub seed: u64, pub ro_strict_ok: bool, pub ro_d_right: f32, pub ro_d_other_min: f32,
    pub dis_non_drift: f64, pub rnd_non_drift: f64, pub dis_probes: u64,
    pub norm_prec_2h: f64, pub norm_net_2h: i64, pub norm_vfrac: f64, pub norm_veff: f64,
    pub alw_prec_2h: f64, pub alw_net_2h: i64, pub alw_vfrac: f64, pub alw_veff: f64,
}
#[derive(Clone, Serialize)]
pub struct TransferSeed {
    pub seed: u64,
    pub same_true_b: f64, pub same_wrong_a: f64, pub same_end_auth: f32, pub transfer_props: u64,
    pub same_pre20: f64, pub scratch_pre20: f64,
    pub same_post_confirm: u32, pub scratch_post_confirm: u32,
    pub same_total_confirm: u32, pub scratch_total_confirm: u32,
    pub rot_ret: u64, pub rot_true_b: f64, pub rot_end_auth: f32,
    pub dec_ret: u64, pub dec_end_auth: f32, pub dec_false_auth_2h: f64, pub dec_aborts: u64, pub dec_vfrac: f64,
}
#[derive(Clone, Serialize)]
pub struct PassiveSeed {
    pub seed: u64, pub max_local_auth: f32, pub max_ego_auth: f32, pub verify_ticks: u64,
    pub end_ext_auth: f32, pub bounce_acc_2h: f64, pub bounces_2h: u64,
    pub disc_end_local: f32, pub disc_aborts: u64, pub disc_ext_auth: f32, pub disc_bounce_acc: f64,
}
#[derive(Serialize)]
pub struct ModeStage38 {
    pub mode: String,
    pub remap: Vec<RemapSeed>,
    pub drift_cost: Vec<DriftCostSeed>,
    pub transfer: Vec<TransferSeed>,
    pub passive: Vec<PassiveSeed>,
    pub ro_disagree_ok: usize,
    pub arcade_wb_vfrac: f64,
    pub s37: ModeStage37,
}
#[derive(Serialize)]
pub struct Stage38Report {
    pub prereg_version: &'static str, pub prereg_commit: &'static str, pub seeds: Vec<u64>, pub elapsed_sec: f64,
    pub noise_vs_shift: Vec<NoiseShiftSeed>, pub calibration: Vec<CalibSeed>,
    pub spiking_binary: ModeStage38, pub sparse_scalar_ref: ModeStage38,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>, pub gates_sparse_scalar_ref: Vec<GateRow>,
}

fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn map_dir(act: u16, rot: u16) -> (i32, i32) { match (act + rot) % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) } }
fn map_flip(act: u16, flip_x: bool) -> (i32, i32) { match act { 0 => (0, -1), 2 => (0, 1), 1 => if flip_x { (-1, 0) } else { (1, 0) }, _ => if flip_x { (1, 0) } else { (-1, 0) } } }
fn slot_of(c: ContextState) -> Option<u16> { match c { ContextState::ProvisionalInitial => Some(0), ContextState::Confirmed(m) | ContextState::Provisional(m) => Some(m), ContextState::Unknown => None } }
fn dom_slot(counts: &BTreeMap<u16, usize>) -> Option<u16> { counts.iter().max_by_key(|&(_, &c)| c).filter(|&(_, &c)| c > 0).map(|(&s, _)| s) }
fn step_ball(b: &mut (i32, i32, i32, i32), solid: &impl Fn(i32, i32) -> bool) -> bool {
    let (pvx, pvy) = (b.2, b.3);
    let (hx, hy) = (b.2 != 0 && solid(b.0 + b.2, b.1), b.3 != 0 && solid(b.0, b.1 + b.3));
    if hx { b.2 = -b.2; }
    if hy { b.3 = -b.3; }
    if !hx && !hy && solid(b.0 + b.2, b.1 + b.3) { b.2 = -b.2; b.3 = -b.3; }
    if !solid(b.0 + b.2, b.1 + b.3) { b.0 += b.2; b.1 += b.3; }
    b.2 != pvx || b.3 != pvy
}
fn mk_ag(w: u16, h: u16, na: u16, seed: u64, mode: Mode, vm: VerifyMode) -> Agent {
    let mut cfg = CoreConfig::new(w, h, na, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.verify_mode = vm;
    Agent::new(cfg).unwrap()
}

// ---------- 1. S38_active_verify_remap: partial remap Identity <-> FlipX (Up/Down tied, Left/Right differ) ----------
fn run_remap(seed: u64, mode: Mode) -> RemapSeed {
    const W: i32 = 16; const H: i32 = 10; const SEG: usize = 2_048;
    let mut cfg = CoreConfig::new(W as u16, H as u16, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.valence_respawn = true; cfg.use_appearance = false; cfg.use_ext_rollout = false;
    let mut ag = Agent::new(cfg).unwrap();
    let mut rng = seed.wrapping_add(0x3801).max(1);
    let spawn = |r: &mut u64, bx: i32, by: i32, need_dx: bool| -> (i32, i32) {
        for _ in 0..40 {
            let (tx, ty) = ((next_u32(r) % W as u32) as i32, (next_u32(r) % H as u32) as i32);
            if (tx != bx || ty != by) && (!need_dx || (tx - bx).abs() >= 3) { return (tx, ty); }
        }
        (if bx < 8 { 13 } else { 2 }, if by < 5 { 7 } else { 2 })
    };
    let (mut bx, mut by) = (7i32, 5i32);
    let (mut tx, mut ty) = spawn(&mut rng, bx, by, true);
    let (mut buf, mut pa, mut u, mut e, mut s1) = (vec![0u8; (W * H) as usize], None, 0.0f32, 0.0f32, BTreeMap::new());
    for t in 0..(2 * SEG) {
        let flip = t >= SEG;
        buf.fill(0); buf[(ty * W + tx) as usize] = 1; buf[(by * W + bx) as usize] = 1;
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let (act, st) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if !flip && t >= SEG / 2 && let Some(s) = slot_of(st.context) { *s1.entry(s).or_insert(0) += 1; }
        let (dx, dy) = map_flip(act, flip);
        bx = (bx + dx).clamp(0, W - 1); by = (by + dy).clamp(0, H - 1);
        if bx == tx && by == ty { u = 1.0; let nt = spawn(&mut rng, bx, by, flip); tx = nt.0; ty = nt.1; } else { u = 0.0; }
        e = 0.05; pa = Some(act);
    }
    let da = dom_slot(&s1);
    let ns_sw = ag.graph().num_slots();
    let eval_arm = |vm: VerifyMode| -> RemapArm {
        let mut a = ag.clone(); a.set_verify_mode(vm);
        let m0 = a.monitor().clone();
        let (mut r, mut x, mut y, mut p, mut uu, mut ee) = (seed.wrapping_add(0x38a2).max(1), bx, by, pa, u, e);
        let (mut gx, mut gy) = (if x < 8 { 13 } else { 2 }, y);
        let (mut b, mut vt, mut vi, mut a2ok, mut a2tot, mut f_ok, mut c_tick, mut caps) = (vec![0u8; (W * H) as usize], 0u64, 0u64, 0u64, 0u64, 0u64, SEG as u32, 0u64);
        for off in 0..SEG {
            let unc = a.context() == ContextState::Unknown || a.graph().is_paused();
            if unc { gx = x; gy = if y < 5 { 8 } else { 1 }; }
            b.fill(0); b[(gy * W + gx) as usize] = 1; b[(y * W + x) as usize] = 1;
            let (act, st) = a.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &b)), prev_action: p, utility: uu, effort: ee }, true).unwrap();
            if st.authority == AuthoritySource::Verification && a.graph().num_slots() >= 2 {
                vt += 1; if act == 1 || act == 3 { vi += 1; }
            }
            if da.is_some() && slot_of(st.context) == da { f_ok += 1; if c_tick == SEG as u32 { c_tick = off as u32; } }
            if off >= SEG / 2 { a2tot += 1; if da.is_some() && slot_of(st.context) == da { a2ok += 1; } }
            let (dx, dy) = map_flip(act, false); // back to Identity!
            x = (x + dx).clamp(0, W - 1); y = (y + dy).clamp(0, H - 1);
            if x == gx && y == gy {
                uu = 1.0; caps += 1;
                if a.context() == ContextState::Unknown || a.graph().is_paused() { gx = x; gy = if y < 5 { 8 } else { 1 }; }
                else if da.is_some() && slot_of(a.context()) != da { gx = if x < 8 { 13 } else { 2 }; gy = y; }
                else { let nt = spawn(&mut r, x, y, false); gx = nt.0; gy = nt.1; }
            } else { uu = 0.0; }
            ee = 0.05; p = Some(act);
        }
        let m1 = a.monitor();
        RemapArm {
            info_frac: if vt == 0 { 0.0 } else { vi as f64 / vt as f64 }, v_ticks: vt,
            a2_ct_full: f_ok as f64 / SEG as f64, a2_ct: a2ok as f64 / a2tot.max(1) as f64, confirm_tick: c_tick,
            handbacks: m1.verify_handbacks.saturating_sub(m0.verify_handbacks),
            aborts: m1.verify_aborts.saturating_sub(m0.verify_aborts),
            distinguishable: m1.verify_distinguishable.saturating_sub(m0.verify_distinguishable),
            equal_ties: m1.verify_equal_ties.saturating_sub(m0.verify_equal_ties),
            self_sampled_wins: m1.verify_self_sampled_wins.saturating_sub(m0.verify_self_sampled_wins),
            verify_effort: m1.verify_effort - m0.verify_effort,
            verify_utility: m1.verify_utility - m0.verify_utility, a2_caps: caps,
        }
    };
    RemapSeed { seed, num_slots_at_switch: ns_sw, dis: eval_arm(VerifyMode::Disagreement), rnd: eval_arm(VerifyMode::RandomOnly), off: eval_arm(VerifyMode::Disabled), always: eval_arm(VerifyMode::Always) }
}

// ---------- 2. S38_drift_verify_cost: agency drift-disambiguation + normal-game over-verification cost ----------
fn run_drift_cost(seed: u64, mode: Mode) -> DriftCostSeed {
    const W: i32 = 16; const H: i32 = 10;
    let rot = (seed % 2) as u16;
    let inv_k = |dx: i32, dy: i32| (match (dx, dy) { (0, -1) => 0u16, (1, 0) => 1, (0, 1) => 2, _ => 3 } + 4 - rot) % 4;
    let (a_right, a_left) = (inv_k(1, 0), inv_k(-1, 0));
    let mut base = mk_ag(W as u16, H as u16, 4, seed + 0x3802, mode, VerifyMode::Disagreement);
    let (mut rng, mut buf, mut bx, mut by, mut pa) = (seed.wrapping_add(0x3802).max(1), vec![0u8; (W * H) as usize], 6i32, 5i32, None);
    let draw_dot = |b: &mut [u8], x: i32, y: i32| { b.fill(0); b[(y * W + x) as usize] = 1; };
    let draw_bar = |b: &mut [u8], x: i32, y: i32, tgt: Option<(i32, i32)>| {
        b.fill(0); for o in 0..3 { b[(y * W + (x + o)) as usize] = 1; }
        if let Some((tx, ty)) = tgt { b[(ty * W + tx) as usize] = 1; }
    };
    // Warm up on a 1x1 body so `self_local` and `graph` learn all 4 directions (Up/Down/Left/Right).
    for t in 0..420usize {
        draw_dot(&mut buf, bx, by);
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { base.reconnect(fr).unwrap(); }
        let _ = base.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.05 }, true).unwrap();
        let a = (next_u32(&mut rng) % 4) as u16;
        let (dx, dy) = map_dir(a, rot);
        if bx + dx >= 1 && bx + dx <= W - 2 && by + dy >= 1 && by + dy <= H - 2 { bx += dx; by += dy; }
        pa = Some(a);
    }
    // Flush the final warmup step with its true `pa`, then move 1x1 dot to x=2 and 3 clean rightward steps.
    draw_dot(&mut buf, bx, by);
    let _ = base.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: pa, utility: 0.0, effort: 0.05 }, true).unwrap();
    let (mut x, y) = (bx, by);
    while x > 2 {
        x -= 1; draw_dot(&mut buf, x, y);
        let _ = base.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: Some(a_left), utility: 0.0, effort: 0.05 }, true).unwrap();
    }
    for _ in 0..3 {
        x += 1; draw_dot(&mut buf, x, y);
        let _ = base.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: Some(a_right), utility: 0.0, effort: 0.05 }, true).unwrap();
    }
    let ds: Vec<f32> = (0..4).map(|a| base.query_disagreement(a).unwrap()).collect();
    let ro_d_right = ds[usize::from(a_right)];
    let ro_d_other_min = (0..4).filter(|&a| a != a_right).map(|a| ds[usize::from(a)]).fold(f32::INFINITY, f32::min);
    let ro_strict_ok = ro_d_other_min > ro_d_right + 0.30;
    // Live probe test across 24 trials: 3x1 rigid bar drifting right every 4 ticks (`vel_age=3` hits `slow_inert_match` & `min_gap=4`),
    // then 1 rightward drift against `a_left` -> volatility spike >= 0.45 while target is directly Right (`best_a == a_right`)!
    let (mut dok, mut dtot, mut rok, mut rtot) = (0u64, 0u64, 0u64, 0u64);
    for tr in 0..24u64 {
        let mut ad = base.clone();
        let mut xx = 3i32 + (tr % 2) as i32; // keeps prior_peak=5 on leading/middle cell of 3x1 bar
        draw_bar(&mut buf, xx, y, Some((14, y)));
        let _ = ad.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: None, utility: 0.0, effort: 0.05 }, true).unwrap();
        // 1 clean rightward bar shift to seed `vel_x = +1` across all 3 cells, then 3 stationary hold ticks (`vel_age = 3`, `gap = 4`).
        xx += 1; draw_bar(&mut buf, xx, y, Some((14, y)));
        let _ = ad.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: Some(a_right), utility: 0.0, effort: 0.05 }, true).unwrap();
        for _ in 0..3 {
            draw_bar(&mut buf, xx, y, Some((14, y)));
            let _ = ad.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: None, utility: 0.0, effort: 0.05 }, true).unwrap();
        }
        let mut ar = ad.clone(); ar.set_verify_mode(VerifyMode::RandomOnly);
        xx += 1; draw_bar(&mut buf, xx, y, Some((14, y)));
        let (act_d, st_d) = ad.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: Some(a_left), utility: 0.0, effort: 0.05 }, true).unwrap();
        if st_d.authority == AuthoritySource::Verification { dtot += 1; if act_d != a_right { dok += 1; } }
        let r_act = (next_u32(&mut rng) % 4) as u16;
        let _ = ar.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: Some(a_left), utility: 0.0, effort: 0.05 }, true).unwrap();
        rtot += 1; if r_act != a_right { rok += 1; }
    }
    // Normal-game cost audit on clean AsyncShapeGrid BarPair Identity (no regime shift).
    let run_norm = |vm: VerifyMode| -> (f64, i64, f64, f64) {
        const TICKS: usize = 4_096;
        let mut w = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, false, false, seed);
        let mut ag = mk_ag(ASYNC_W, ASYNC_H, 4, seed, mode, vm);
        let (mut ab, mut p, mut u, mut e, mut pos, mut neg) = (vec![0u8; ASYNC_LEN], None, 0.0f32, 0.0f32, 0u64, 0u64);
        ag.reconnect(w.sensory_view(&mut ab)).unwrap();
        for t in 0..TICKS {
            let (act, _) = ag.step(StepInput { frame: Some(w.sensory_view(&mut ab)), prev_action: p, utility: u, effort: e }, true).unwrap();
            let rec = w.step(act).unwrap(); p = Some(rec.accepted_key); u = rec.utility; e = rec.effort.max(0.05);
            if t >= TICKS / 2 { pos += u64::from(rec.meta.positive_event); neg += u64::from(rec.meta.negative_event); }
        }
        let prec = if pos + neg == 0 { 0.0 } else { pos as f64 / (pos + neg) as f64 };
        (prec, pos as i64 - neg as i64, ag.monitor().verify_ticks as f64 / TICKS as f64, ag.monitor().verify_effort)
    };
    let (np, nn, nv, ne) = run_norm(VerifyMode::Disagreement);
    let (ap, an, av, ae) = run_norm(VerifyMode::Always);
    DriftCostSeed {
        seed, ro_strict_ok, ro_d_right, ro_d_other_min,
        dis_non_drift: if dtot == 0 { 0.0 } else { dok as f64 / dtot as f64 },
        rnd_non_drift: rok as f64 / rtot.max(1) as f64, dis_probes: dtot,
        norm_prec_2h: np, norm_net_2h: nn, norm_vfrac: nv, norm_veff: ne,
        alw_prec_2h: ap, alw_net_2h: an, alw_vfrac: av, alw_veff: ae,
    }
}

// ---------- 3. S38_body_transfer: same-rule reuse, rotated swap, severed control + bouncing decoy ----------
fn run_transfer(seed: u64, mode: Mode) -> TransferSeed {
    const W: i32 = 16; const H: i32 = 10; const S1: usize = 600;
    let rot = (seed % 2) as u16;
    let solid = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H;
    let mut base = mk_ag(W as u16, H as u16, 4, seed + 0x3803, mode, VerifyMode::Disagreement);
    let (mut rng, mut buf, mut ba, mut pa) = (seed.wrapping_add(0x3803).max(1), vec![0u8; (W * H) as usize], (3i32, 3i32), None);
    let mut bb0 = (12i32, 7i32);
    for t in 0..S1 {
        buf.fill(0); buf[(bb0.1 * W + bb0.0) as usize] = 1; buf[(ba.1 * W + ba.0) as usize] = 1;
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { base.reconnect(fr).unwrap(); }
        let _ = base.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.05 }, true).unwrap();
        let a = (next_u32(&mut rng) % 4) as u16; let (dx, dy) = map_dir(a, rot);
        let na = (ba.0 + dx, ba.1 + dy);
        if !solid(na.0, na.1) && na != bb0 { ba = na; }
        pa = Some(a);
    }
    if (ba.0 - bb0.0).abs() + (ba.1 - bb0.1).abs() < 6 { bb0 = (if ba.0 < 8 { 13 } else { 2 }, if ba.1 < 5 { 8 } else { 1 }); }
    // (a) Same-rule transfer vs fresh scratch on identical Body B action stream.
    let run_same = |mut ag: Agent, init_pa: Option<u16>, fresh: bool| -> (f64, f64, f32, u64, f64, u32, u32) {
        const S2: usize = 600;
        let (mut r, mut bb, mut p, mut b) = (seed.wrapping_add(0x383a).max(1), bb0, init_pa, vec![0u8; (W * H) as usize]);
        let (mut ok, mut wa, mut tot, mut p20_ok, mut p20_n) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut anch, mut conf) = (None::<u32>, None::<u32>);
        let tp0 = ag.agency().local_gate.transfer_proposals;
        let mut prev_bb = bb;
        for t in 0..S2 {
            b.fill(0); b[(ba.1 * W + ba.0) as usize] = 1; b[(bb.1 * W + bb.0) as usize] = 1;
            let fr = SensoryInput::new(W as u16, H as u16, &b);
            if fresh && t == 0 { ag.reconnect(fr).unwrap(); }
            if t > 0 && p20_n < 20 && bb != prev_bb && let Some(la) = p {
                p20_n += 1;
                if ag.agency().query_local(la).unwrap().1 == (bb.0 - prev_bb.0, bb.1 - prev_bb.1) { p20_ok += 1; }
            }
            let (_, st) = ag.step(StepInput { frame: Some(fr), prev_action: p, utility: 0.0, effort: 0.05 }, true).unwrap();
            let pk = ag.agency().belief_peak().map(|(x, y, _)| (x, y));
            if anch.is_none() && pk == Some(bb) { anch = Some(t as u32); }
            if let Some(at) = anch && conf.is_none() && t as u32 >= at && pk == Some(bb) && st.body_auth >= 0.70 { conf = Some(t as u32); }
            if t >= S2 / 2 { tot += 1; if pk == Some(bb) { ok += 1; } else if pk == Some(ba) { wa += 1; } }
            prev_bb = bb;
            let a = (next_u32(&mut r) % 4) as u16; let (dx, dy) = map_dir(a, rot);
            let nb = (bb.0 + dx, bb.1 + dy);
            if !solid(nb.0, nb.1) && nb != ba { bb = nb; }
            p = Some(a);
        }
        let tc = conf.unwrap_or(S2 as u32);
        let pc = match (anch, conf) { (Some(a), Some(c)) => c.saturating_sub(a), _ => S2 as u32 };
        (ok as f64 / tot as f64, wa as f64 / tot as f64, ag.agency().local_gate.authority(),
         ag.agency().local_gate.transfer_proposals.saturating_sub(tp0), p20_ok as f64 / p20_n.max(1) as f64, pc, tc)
    };
    let (st_b, st_wa, st_a, st_tp, st_p20, st_pc, st_tc) = run_same(base.clone(), pa, false);
    let (_, _, _, _, sc_p20, sc_pc, sc_tc) = run_same(mk_ag(W as u16, H as u16, 4, seed + 0x38ff, mode, VerifyMode::Disagreement), None, true);
    // (b) Rotated-rule swap: Body A freezes, Body B obeys (rot + 1) % 4.
    let (mut agr, mut rr, mut bbr, mut pr) = (base.clone(), seed.wrapping_add(0x383b).max(1), bb0, pa);
    let r0 = agr.agency().local_gate.retractions;
    let (mut rok, mut rtot) = (0u64, 0u64);
    for t in 0..1_024usize {
        buf.fill(0); buf[(ba.1 * W + ba.0) as usize] = 1; buf[(bbr.1 * W + bbr.0) as usize] = 1;
        let _ = agr.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: pr, utility: 0.0, effort: 0.05 }, true).unwrap();
        if t >= 512 { rtot += 1; if agr.agency().belief_peak().map(|(x, y, _)| (x, y)) == Some(bbr) { rok += 1; } }
        let a = (next_u32(&mut rr) % 4) as u16; let (dx, dy) = map_dir(a, (rot + 1) % 4);
        let nb = (bbr.0 + dx, bbr.1 + dy);
        if !solid(nb.0, nb.1) && nb != ba { bbr = nb; }
        pr = Some(a);
    }
    // (c) Severed control + autonomous bouncing decoy (closed-loop Agent actions!).
    let mut agd = base.clone();
    let (dr0, da0, dv0) = (agd.agency().local_gate.retractions, agd.monitor().verify_aborts, agd.monitor().verify_ticks);
    let (mut dec, mut pd, mut dfa) = ((bb0.0, bb0.1, if bb0.0 < 8 { 1 } else { -1 }, if bb0.1 < 5 { 1 } else { -1 }), pa, 0u64);
    for t in 0..1_024usize {
        buf.fill(0); buf[(ba.1 * W + ba.0) as usize] = 1; buf[(dec.1 * W + dec.0) as usize] = 1;
        let (act, st) = agd.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: pd, utility: 0.0, effort: 0.05 }, true).unwrap();
        if t >= 512 && st.body_auth >= 0.30 { dfa += 1; }
        step_ball(&mut dec, &|x, y| solid(x, y) || (x, y) == ba);
        pd = Some(act);
    }
    TransferSeed {
        seed, same_true_b: st_b, same_wrong_a: st_wa, same_end_auth: st_a, transfer_props: st_tp,
        same_pre20: st_p20, scratch_pre20: sc_p20, same_post_confirm: st_pc, scratch_post_confirm: sc_pc,
        same_total_confirm: st_tc, scratch_total_confirm: sc_tc,
        rot_ret: agr.agency().local_gate.retractions.saturating_sub(r0), rot_true_b: rok as f64 / rtot as f64, rot_end_auth: agr.agency().local_gate.authority(),
        dec_ret: agd.agency().local_gate.retractions.saturating_sub(dr0), dec_end_auth: agd.agency().local_gate.authority(),
        dec_false_auth_2h: dfa as f64 / 512.0, dec_aborts: agd.monitor().verify_aborts.saturating_sub(da0),
        dec_vfrac: agd.monitor().verify_ticks.saturating_sub(dv0) as f64 / 1024.0,
    }
}

// ---------- 4. S38_passive_continue: zero-body & post-disconnect external bounce learning ----------
fn run_passive(seed: u64, mode: Mode) -> PassiveSeed {
    const W: i32 = 16; const H: i32 = 10; const TICKS: usize = 4_096;
    let wall = |x: i32, y: i32| (x == 5 && (3..=5).contains(&y)) || (x == 11 && (4..=6).contains(&y));
    let solid = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H || wall(x, y);
    let mut rng = seed.wrapping_add(0x3804).max(1);
    let mut ball = (2 + (next_u32(&mut rng) % 3) as i32, 1 + (next_u32(&mut rng) % 7) as i32, 1i32, if seed % 2 == 0 { 1 } else { -1 });
    let mut ag = mk_ag(W as u16, H as u16, 4, seed + 0x3804, mode, VerifyMode::Disagreement);
    let (mut buf, mut pa, mut ml, mut me, mut bok, mut btot) = (vec![0u8; (W * H) as usize], None, 0.0f32, 0.0f32, 0u64, 0u64);
    for t in 0..TICKS {
        buf.fill(0); for y in 0..H { for x in 0..W { if wall(x, y) { buf[(y * W + x) as usize] = 1; } } }
        buf[(ball.1 * W + ball.0) as usize] = 1;
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let (act, st) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.05 }, true).unwrap();
        ml = ml.max(st.body_auth); me = me.max(st.ego_auth);
        let q = ag.ext_graph().query_depth(0, 1).unwrap();
        let (px, py) = (if q.step1_probs[1] >= q.step1_probs[0] { 1 } else { -1 }, if q.step1_probs[3] >= q.step1_probs[2] { 1 } else { -1 });
        let bounced = step_ball(&mut ball, &solid);
        if t >= TICKS / 2 && bounced { btot += 1; if px == ball.2 && py == ball.3 { bok += 1; } }
        pa = Some(act);
    }
    // Bonus variant: had Body A for 512 ticks, severed at t=512, continues learning ball reflections!
    let mut agd = mk_ag(W as u16, H as u16, 4, seed + 0x3844, mode, VerifyMode::Disagreement);
    let mut bd = (2, 2, 1, 1); let mut body = (8, 5);
    let (mut pd, mut dbok, mut dbtot, mut ab0) = (None, 0u64, 0u64, 0u64);
    for t in 0..TICKS {
        if t == 512 { ab0 = agd.monitor().verify_aborts; }
        buf.fill(0); for y in 0..H { for x in 0..W { if wall(x, y) { buf[(y * W + x) as usize] = 1; } } }
        buf[(body.1 * W + body.0) as usize] = 1; buf[(bd.1 * W + bd.0) as usize] = 1;
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { agd.reconnect(fr).unwrap(); }
        let (act, _) = agd.step(StepInput { frame: Some(fr), prev_action: pd, utility: 0.0, effort: 0.05 }, true).unwrap();
        let q = agd.ext_graph().query_depth(0, 1).unwrap();
        let (px, py) = (if q.step1_probs[1] >= q.step1_probs[0] { 1 } else { -1 }, if q.step1_probs[3] >= q.step1_probs[2] { 1 } else { -1 });
        if t < 512 {
            let a = (next_u32(&mut rng) % 4) as u16; let (dx, dy) = map_dir(a, 0);
            if !solid(body.0 + dx, body.1 + dy) && (body.0 + dx, body.1 + dy) != (bd.0, bd.1) { body = (body.0 + dx, body.1 + dy); }
            pd = Some(a);
        } else { pd = Some(act); }
        let bounced = step_ball(&mut bd, &|x, y| solid(x, y) || (x, y) == body);
        if t >= TICKS / 2 && bounced { dbtot += 1; if px == bd.2 && py == bd.3 { dbok += 1; } }
    }
    PassiveSeed {
        seed, max_local_auth: ml, max_ego_auth: me, verify_ticks: ag.monitor().verify_ticks,
        end_ext_auth: ag.monitor().ext.authority(), bounce_acc_2h: bok as f64 / btot.max(1) as f64, bounces_2h: btot,
        disc_end_local: agd.agency().local_gate.authority(), disc_aborts: agd.monitor().verify_aborts.saturating_sub(ab0),
        disc_ext_auth: agd.monitor().ext.authority(), disc_bounce_acc: dbok as f64 / dbtot.max(1) as f64,
    }
}

fn check_ro_disagree_and_wb_vfrac(seeds: &[u64; 12], mode: Mode) -> (usize, f64) {
    let mut ok = 0usize; let mut vf_sum = 0.0;
    for &s in seeds {
        let mut w = crate::env::arcade::ArcadeWorld::new(CourtKind::WallBottom, true, s);
        let mut cfg = CoreConfig::new(w.width(), w.height(), w.num_actions(), s);
        cfg.base_hold = 6; cfg.graph_mode = mode;
        let mut ag = Agent::new(cfg).unwrap();
        let (mut b, mut pa, mut u, mut e, mut rok) = (vec![0u8; crate::env::RETINA_LEN], None, 0.0, 0.0, true);
        ag.reconnect(w.sensory_view(&mut b)).unwrap();
        for t in 0..2_048usize {
            let fr = w.sensory_view(&mut b);
            if t == 1024 {
                let snap = ag.save_bytes().unwrap();
                for c in 0..w.num_actions() { let _ = ag.query(c).unwrap(); let _ = ag.query_disagreement(c).unwrap(); }
                if ag.save_bytes().unwrap() != snap { rok = false; }
            }
            let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: e }, true).unwrap();
            let r = w.step(a).unwrap(); pa = Some(r.accepted_key); u = r.utility; e = r.effort;
        }
        if rok { ok += 1; }
        vf_sum += ag.monitor().verify_ticks as f64 / 2048.0;
    }
    (ok, vf_sum / SEEDS.len() as f64)
}

fn eval_s38_gates(ns: &[NoiseShiftSeed], cal: &[CalibSeed], m: &ModeStage38) -> Vec<GateRow> {
    let mut g = Vec::new();
    let (di, ri) = (mean(m.remap.iter().map(|x| x.dis.info_frac)), mean(m.remap.iter().map(|x| x.rnd.info_frac)));
    let (dctf, octf) = (mean(m.remap.iter().map(|x| x.dis.a2_ct_full)), mean(m.remap.iter().map(|x| x.off.a2_ct_full)));
    let (dct, oct) = (mean(m.remap.iter().map(|x| x.dis.a2_ct)), mean(m.remap.iter().map(|x| x.off.a2_ct)));
    let (dk, ok) = (mean(m.remap.iter().map(|x| f64::from(x.dis.confirm_tick))), mean(m.remap.iter().map(|x| f64::from(x.off.confirm_tick))));
    let rhb = m.remap.iter().filter(|x| x.dis.handbacks >= 1 && x.dis.distinguishable > 0).count();
    g.push(GateRow {
        id: "S38_active_verify_remap".into(),
        pass: di >= 0.80 && (di - ri) >= 0.20 && dctf > octf && rhb >= 10,
        detail: format!("info={di:.3} vs rnd={ri:.3} ({:+.3}) | ct_full={dctf:.3} vs off={octf:.3} (ct2h={dct:.2}/{oct:.2}, k={dk:.0} vs {ok:.0}) | hb&dist={rhb}/12 (dist={:.1},tie={:.1},ssw={:.1},eff={:.2}) | caps={:.1} vs alw={:.1}",
            di - ri, mean(m.remap.iter().map(|x| x.dis.distinguishable as f64)), mean(m.remap.iter().map(|x| x.dis.equal_ties as f64)),
            mean(m.remap.iter().map(|x| x.dis.self_sampled_wins as f64)), mean(m.remap.iter().map(|x| x.dis.verify_effort)),
            mean(m.remap.iter().map(|x| x.dis.a2_caps as f64)), mean(m.remap.iter().map(|x| x.always.a2_caps as f64))),
    });
    let ro_ok = m.drift_cost.iter().filter(|x| x.ro_strict_ok).count();
    let (dnd, rnd) = (mean(m.drift_cost.iter().map(|x| x.dis_non_drift)), mean(m.drift_cost.iter().map(|x| x.rnd_non_drift)));
    let np_ok = m.drift_cost.iter().filter(|x| x.norm_prec_2h >= 0.85 && x.norm_vfrac <= 0.05).count();
    let (nv, av) = (mean(m.drift_cost.iter().map(|x| x.norm_vfrac)), mean(m.drift_cost.iter().map(|x| x.alw_vfrac)));
    let (nn, an) = (mean(m.drift_cost.iter().map(|x| x.norm_net_2h as f64)), mean(m.drift_cost.iter().map(|x| x.alw_net_2h as f64)));
    let (ne, ae) = (mean(m.drift_cost.iter().map(|x| x.norm_veff)), mean(m.drift_cost.iter().map(|x| x.alw_veff)));
    g.push(GateRow {
        id: "S38_drift_verify_cost".into(),
        pass: ro_ok == 12 && dnd >= 0.90 && dnd > rnd && np_ok >= 10 && nv <= 0.05 && av >= 0.35 && nn > an && ne < ae,
        detail: format!("ro={ro_ok}/12 non_drift={dnd:.3} vs rnd={rnd:.3} (p={:.1}) | norm={np_ok}/12 vf={nv:.4} vs alw={av:.3} net={nn:+.0} vs {an:+.0} eff={ne:.1} vs {ae:.1}",
            mean(m.drift_cost.iter().map(|x| x.dis_probes as f64))),
    });
    let tr_ok = m.transfer.iter().filter(|x| {
        x.same_true_b >= 0.85 && x.same_wrong_a <= 0.05 && x.same_end_auth >= 0.70 && x.transfer_props >= 1
            && x.rot_ret >= 1 && x.rot_true_b >= 0.80 && x.rot_end_auth >= 0.70
            && x.dec_ret >= 1 && x.dec_end_auth < 0.30 && x.dec_false_auth_2h <= 0.15 && x.dec_aborts >= 1 && x.dec_vfrac <= 0.30
    }).count();
    let (p20, sp20) = (mean(m.transfer.iter().map(|x| x.same_pre20)), mean(m.transfer.iter().map(|x| x.scratch_pre20)));
    let (pc, spc) = (mean(m.transfer.iter().map(|x| f64::from(x.same_post_confirm))), mean(m.transfer.iter().map(|x| f64::from(x.scratch_post_confirm))));
    let (tc, stc) = (mean(m.transfer.iter().map(|x| f64::from(x.same_total_confirm))), mean(m.transfer.iter().map(|x| f64::from(x.scratch_total_confirm))));
    g.push(GateRow {
        id: "S38_body_transfer".into(),
        pass: tr_ok >= 10 && p20 > sp20 && pc < spc,
        detail: format!("{tr_ok}/12 (need >=10); same={:.3}(wa={:.3},a={:.2},pre20={p20:.2} vs {sp20:.2},pc={pc:.1} vs {spc:.1},tc={tc:.1} vs {stc:.1}) | rot={:.3}(a={:.2}) | dec_a={:.2}(fa={:.3},ab={:.1},vf={:.2})",
            mean(m.transfer.iter().map(|x| x.same_true_b)), mean(m.transfer.iter().map(|x| x.same_wrong_a)), mean(m.transfer.iter().map(|x| f64::from(x.same_end_auth))),
            mean(m.transfer.iter().map(|x| x.rot_true_b)), mean(m.transfer.iter().map(|x| f64::from(x.rot_end_auth))),
            mean(m.transfer.iter().map(|x| f64::from(x.dec_end_auth))), mean(m.transfer.iter().map(|x| x.dec_false_auth_2h)),
            mean(m.transfer.iter().map(|x| x.dec_aborts as f64)), mean(m.transfer.iter().map(|x| x.dec_vfrac))),
    });
    let ps_ok = m.passive.iter().filter(|x| x.max_local_auth <= 0.10 && x.max_ego_auth <= 0.10 && x.verify_ticks == 0 && x.end_ext_auth >= 0.70 && x.bounce_acc_2h >= 0.85).count();
    g.push(GateRow {
        id: "S38_passive_continue".into(),
        pass: ps_ok >= 11,
        detail: format!("{ps_ok}/12 (need >=11); loc<={:.3} vt=0 ext_a={:.2} bacc={:.4} | disc: loc={:.2} ab={:.1} ext={:.2} bacc={:.3}",
            m.passive.iter().map(|x| x.max_local_auth).fold(0.0f32, f32::max), mean(m.passive.iter().map(|x| f64::from(x.end_ext_auth))),
            mean(m.passive.iter().map(|x| x.bounce_acc_2h)), mean(m.passive.iter().map(|x| f64::from(x.disc_end_local))),
            mean(m.passive.iter().map(|x| x.disc_aborts as f64)), mean(m.passive.iter().map(|x| f64::from(x.disc_ext_auth))),
            mean(m.passive.iter().map(|x| x.disc_bounce_acc))),
    });
    let mut base = eval_s37_gates_prefixed(ns, cal, &m.s37, "S38");
    for r in &mut base {
        if r.id == "S38_agent_arcade" { r.detail.push_str(&format!(" [wb_vf={:.4}]", m.arcade_wb_vfrac)); }
        if r.id == "S38_ro_ckpt" { r.pass &= m.ro_disagree_ok == 12; r.detail.push_str(&format!(" ro_disagree={}/12", m.ro_disagree_ok)); }
    }
    g.extend(base);
    g
}

pub(crate) fn eval_s38_gates_prefixed(ns: &[NoiseShiftSeed], cal: &[CalibSeed], m: &ModeStage38, pfx: &str) -> Vec<GateRow> {
    eval_s38_gates(ns, cal, m).into_iter().map(|mut r| { r.id = r.id.replacen("S38", pfx, 1); r }).collect()
}

pub(crate) fn run_mode_s38_seeds(seeds: &[u64; 12], mode: Mode, label: &str, th: usize) -> ModeStage38 {
    let (ro_disagree_ok, arcade_wb_vfrac) = check_ro_disagree_and_wb_vfrac(seeds, mode);
    ModeStage38 {
        mode: label.into(),
        remap: pmap(seeds, th, |&s| run_remap(s, mode)),
        drift_cost: pmap(seeds, th, |&s| run_drift_cost(s, mode)),
        transfer: pmap(seeds, th, |&s| run_transfer(s, mode)),
        passive: pmap(seeds, th, |&s| run_passive(s, mode)),
        ro_disagree_ok, arcade_wb_vfrac,
        s37: run_mode_s37_seeds(seeds, mode, label, th),
    }
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage38 { run_mode_s38_seeds(&SEEDS, mode, label, th) }

pub fn run_stage38(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (ns, cal) = (pmap(&SEEDS, threads, |&s| run_noise_shift(s)), pmap(&SEEDS, threads, |&s| run_calib(s)));
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        bench_tp(Mode::SpikingBinary, "SpikingBinary", false), bench_tp(Mode::SpikingBinary, "SpikingBinary", true),
        bench_tp(Mode::SparseScalar, "SparseScalar", false), bench_tp(Mode::SparseScalar, "SparseScalar", true),
    ];
    let report = Stage38Report {
        prereg_version: "stage3-8-v2-frozen-009538f", prereg_commit: "009538f",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_s38_gates(&ns, &cal, &sb),
        gates_sparse_scalar_ref: eval_s38_gates(&ns, &cal, &ss),
        noise_vs_shift: ns, calibration: cal, spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 3.8 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<25} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<16} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
