//! Stage 6.2 v2 frozen confirmatory benchmarks on fresh unseen seeds `6940..=6951` (prereg `2f7f123`):
//! Fixed-budget residual-driven on-demand sparse 3-way recruitment (`ResidualRecruitZone`):
//! - Breaks `XOR3(a(t-1), a(t-3), a(t-5))` and `XOR(s1, s2, a_bit)` + `AND3(s1, s2, a==2)` with standalone 2-way Occam silence;
//! - Breaks `S60_3way_precond_wall_probe`: pure utility-driven simultaneous 2-key lock closed-loop planning;
//! - Scales to `32`-channel full sweep (`20x` < brute force) and `64`-channel co-occurrence burst (`81x` < brute force)
//!   with ZERO recruits on all solved channels and ZERO false positives on 32-channel null worlds.
//! - Next-tier honest `ExpectedWall` probes: `S62_4way_xor_wall_probe` & `S62_lag2_ssa_wall_probe`.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_arcade_cfg, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::recruit::RecruitKind;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [6940, 6941, 6942, 6943, 6944, 6945, 6946, 6947, 6948, 6949, 6950, 6951];
#[inline] fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn bern(s: &mut u64, p: f64) -> u8 { u8::from((next_u32(s) as f64) / (u32::MAX as f64 + 1.0) < p) }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn mk_rec_agent(seed: u64, mode: Mode, ch: u16, ml: u8, cross: bool, recruit: bool, plan: bool, conj: bool) -> Agent {
    let mut c = CoreConfig::new(4, 4, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.stream_channels = ch; c.stream_max_lag = ml;
    c.use_stream_conj = conj; c.use_stream_cross = cross; c.use_stream_recruit = recruit; c.use_stream_planner = plan;
    c.stream_plan_depth = 3;
    Agent::new(c).unwrap()
}

// ---------- 1. S62_3way_walls_and_2way_occam (+ 4-way & lag2-SSA ExpectedWall probes) ----------
#[derive(Clone, Serialize)]
pub struct ThreeWaySeed {
    pub seed: u64,
    pub c2_ok: bool, pub c2_auth: f32,
    pub c3_ok: bool, pub c3_auth: f32,
    pub c4_ok: bool, pub c4_auth: f32,
    pub c5_2way_occ: f32, pub solved_recruits: u64, pub solved_auth_mx: f32, pub noise_mx: f32,
    pub abl_norec_mx: f32, pub abl_c4_marginal: f32, pub ctrl_rate: f64, pub rand_rate: f64, pub cut_post: f32, pub cut_ret: u64,
    pub xor4_wall_mx: f32, pub lag2_ssa_wall_mx: f32,
}

fn run_3way(seed: u64, mode: Mode) -> ThreeWaySeed {
    let run_arm = |use_rec: bool| -> (Agent, u8, u8, [Option<u16>; 5], u64) {
        let mut ag = mk_rec_agent(seed + 0x6210, mode, 8, 5, false, use_rec, false, false);
        ag.reconnect_multimodal(None, Some(&[0; 8])).unwrap();
        let (mut r, mut ah, mut p0, mut p1) = (seed ^ 0x6210, [None::<u16>; 5], 0u8, 0u8);
        for _ in 0..2_800usize {
            let bit = |i: usize| ah[i].map_or(0u8, |a| (a & 1) as u8);
            let (e0, e1) = (bern(&mut r, 0.50), bern(&mut r, 0.50));
            let c2 = if ah[0].is_some() { p0 ^ p1 ^ bit(0) } else { 0 };
            let c3 = if ah[0].is_some() && ah[2].is_some() && ah[4].is_some() { bit(0) ^ bit(2) ^ bit(4) } else { 0 };
            let c4 = u8::from(p0 == 1 && p1 == 1 && ah[0] == Some(2));
            let c5 = if ah[0].is_some() { p0 ^ bit(0) } else { 0 }; // 2-way XOR -> MUST stay 0.0000 in 3-way!
            let o = [e0, e1, c2, c3, c4, c5, p0, u8::from(ah[0] == Some(1))];
            p0 = e0; p1 = e1;
            let _ = ag.step_multimodal(StepInput { frame: None, prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
            ah.rotate_right(1); ah[0] = Some((next_u32(&mut r) % 4) as u16);
        }
        (ag, p0, p1, ah, r)
    };
    let (mut ag, mut p0, mut p1, mut ah, mut r) = run_arm(true);
    let (abl, ..) = run_arm(false);
    let rc = ag.stream_recruit().unwrap();
    let (c2_ok, c2_auth) = rc.best_slot(2).map_or((false, 0.0), |(k, i, j, l, a)| (k == RecruitKind::SStateAct && (i, j, l) == (0, 1, 1), a));
    let (c3_ok, c3_auth) = rc.best_slot(3).map_or((false, 0.0), |(k, i, j, l, a)| (k == RecruitKind::ActActAct && (i, j, l) == (1, 3, 5), a));
    let (c4_ok, c4_auth) = rc.best_slot(4).map_or((false, 0.0), |(k, i, j, l, a)| (k == RecruitKind::SStateAct && (i, j, l) == (0, 1, 1), a));
    let c5_2way_occ = rc.max_authority(5);
    let solved_recruits = rc.channel_recruits(6) + rc.channel_recruits(7);
    let solved_auth_mx = rc.max_authority(6).max(rc.max_authority(7));
    let noise_mx = rc.max_authority(0).max(rc.max_authority(1));
    let abl_norec_mx = abl.stream().unwrap().max_authority(2).max(abl.stream().unwrap().max_authority(3));
    let abl_c4_marginal = abl.stream().unwrap().max_authority(4);

    // 300-tick closed-loop control of ch2 = XOR(ext0, ext1, a_bit) via read-only `query_ssa` + 400-tick wire-cut!
    let (mut on_ag, mut on_rn, mut rpa) = (0u64, 0u64, ah[0]);
    for t in 1..=300usize {
        let (e0, e1) = (bern(&mut r, 0.50), bern(&mut r, 0.50));
        let y_ag = ah[0].map_or(0, |a| p0 ^ p1 ^ (a & 1) as u8);
        let y_rn = rpa.map_or(0, |a| p0 ^ p1 ^ (a & 1) as u8);
        if t > 10 { on_ag += u64::from(y_ag); on_rn += u64::from(y_rn); }
        let o = [e0, e1, y_ag, 0, 0, 0, p0, u8::from(ah[0] == Some(1))];
        p0 = e0; p1 = e1;
        let _ = ag.step_multimodal(StepInput { frame: None, prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        let a_ag = if bern(&mut r, 0.10) == 1 { (next_u32(&mut r) % 4) as u16 } else {
            let rr = ag.stream_recruit().unwrap();
            (0..4u16).max_by(|&a, &b| rr.query_ssa(2, 0, 1, a).unwrap().total_cmp(&rr.query_ssa(2, 0, 1, b).unwrap())).unwrap()
        };
        ah.rotate_right(1); ah[0] = Some(a_ag); rpa = Some((next_u32(&mut r) % 4) as u16);
    }
    let pre_ret = ag.stream_recruit().unwrap().channel_retractions(2);
    for _ in 0..400usize {
        let (e0, e1) = (bern(&mut r, 0.50), bern(&mut r, 0.50));
        let o = [e0, e1, 0, 0, 0, 0, p0, 0]; p0 = e0;
        let _ = ag.step_multimodal(StepInput { frame: None, prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        let a_ag = if bern(&mut r, 0.10) == 1 { (next_u32(&mut r) % 4) as u16 } else {
            let rr = ag.stream_recruit().unwrap();
            (0..4u16).max_by(|&a, &b| rr.query_ssa(2, 0, 1, a).unwrap().total_cmp(&rr.query_ssa(2, 0, 1, b).unwrap())).unwrap()
        };
        ah.rotate_right(1); ah[0] = Some(a_ag);
    }
    let rr = ag.stream_recruit().unwrap();
    let (cut_post, cut_ret) = (rr.max_authority(2), rr.channel_retractions(2).saturating_sub(pre_ret));

    // Separate tiny probe for 4-way XOR & lag-2 3-way SSA (2,000 ticks, 5 channels).
    let mut ap = mk_rec_agent(seed + 0x6219, mode, 5, 2, false, true, false, false);
    ap.reconnect_multimodal(None, Some(&[0; 5])).unwrap();
    let (mut rp, mut q0, mut q1, mut q2, mut q0_2, mut q1_2, mut pa) = (seed ^ 0x6219, 0u8, 0u8, 0u8, 0u8, 0u8, None::<u16>);
    for _ in 0..2_000usize {
        let (e0, e1, e2) = (bern(&mut rp, 0.50), bern(&mut rp, 0.50), bern(&mut rp, 0.50));
        let x4 = pa.map_or(0, |a| q0 ^ q1 ^ q2 ^ (a & 1) as u8);
        let l2 = pa.map_or(0, |a| q0_2 ^ q1_2 ^ (a & 1) as u8);
        q0_2 = q0; q1_2 = q1; q0 = e0; q1 = e1; q2 = e2;
        let _ = ap.step_multimodal(StepInput { frame: None, prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&[e0, e1, e2, x4, l2]), true).unwrap();
        pa = Some((next_u32(&mut rp) % 4) as u16);
    }
    let (xor4_wall_mx, lag2_ssa_wall_mx) = (ap.stream_recruit().unwrap().max_authority(3), ap.stream_recruit().unwrap().max_authority(4));
    ThreeWaySeed { seed, c2_ok, c2_auth, c3_ok, c3_auth, c4_ok, c4_auth, c5_2way_occ, solved_recruits, solved_auth_mx, noise_mx, abl_norec_mx, abl_c4_marginal, ctrl_rate: on_ag as f64 / 290.0, rand_rate: on_rn as f64 / 290.0, cut_post, cut_ret, xor4_wall_mx, lag2_ssa_wall_mx }
}

// ---------- 2. S62_2key_simultaneous_lock_plan ----------
#[derive(Clone, Serialize)]
pub struct TwoKeySeed { pub seed: u64, pub rec_c2_auth: f32, pub goal_c2_auth: f32, pub dist_rec_mx: f32, pub rate_full: f64, pub rate_norec: f64, pub rate_d1: f64 }

fn step_2key(k0: &mut u8, k1: &mut u8, tog: &mut u8, pr: &mut u8, pa: Option<u16>, rng: &mut u64) -> [u8; 6] {
    let r = bern(rng, 0.50);
    if pa == Some(3) { *tog ^= 1; }
    let ch = u8::from(*k0 == 1 && *k1 == 1 && pa == Some(2));
    if ch == 1 { *k0 = 0; *k1 = 0; } else { if pa == Some(0) { *k0 = 1; } if pa == Some(1) { *k1 = 1; } }
    let o = [*k0, *k1, ch, *tog, r, *pr]; *pr = r; o
}

fn run_2key(seed: u64, mode: Mode) -> TwoKeySeed {
    let train = |use_rec: bool| -> Agent {
        let mut ag = mk_rec_agent(seed + 0x6220, mode, 6, 2, true, use_rec, true, false);
        ag.reconnect_multimodal(None, Some(&[0; 6])).unwrap();
        let (mut r, mut k0, mut k1, mut tog, mut pr, mut pa) = (seed ^ 0x6220, 0, 0, 0, 0, None);
        for _ in 0..2_200usize {
            let o = step_2key(&mut k0, &mut k1, &mut tog, &mut pr, pa, &mut r);
            let _ = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(o[2]), effort: 0.0 }, Some(&o), true).unwrap();
            pa = Some((next_u32(&mut r) % 4) as u16);
        }
        ag
    };
    let eval = |base: &Agent, depth: u8, salt: u64| -> f64 {
        let mut a = base.clone(); a.set_stream_plan_depth(depth).unwrap();
        a.reconnect_multimodal(None, Some(&[0; 6])).unwrap();
        let (mut r, mut k0, mut k1, mut tog, mut pr, mut pa, mut h) = (seed ^ salt, 0, 0, 0, 0, None, 0u32);
        for _ in 0..300usize {
            let o = step_2key(&mut k0, &mut k1, &mut tog, &mut pr, pa, &mut r); h += u32::from(o[2]);
            let (act, _) = a.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(o[2]), effort: 0.0 }, Some(&o), false).unwrap();
            pa = Some(act);
        }
        f64::from(h) / 300.0
    };
    let (af, an) = (train(true), train(false));
    let rc = af.stream_recruit().unwrap();
    let rec_c2_auth = rc.best_ssa_edge(2, 0.0).filter(|&(s1, s2, ..)| (s1, s2) == (0, 1)).map_or(0.0, |x| x.2);
    let dist_rec_mx = [3usize, 4, 5].into_iter().map(|c| rc.max_authority(c)).fold(0.0f32, f32::max);
    TwoKeySeed { seed, rec_c2_auth, goal_c2_auth: af.stream_goal().unwrap().gate(2).unwrap().authority(), dist_rec_mx, rate_full: eval(&af, 3, 0x6221), rate_norec: eval(&an, 3, 0x6221), rate_d1: eval(&af, 1, 0x6222) }
}

// ---------- 3. S62_large_stream_32_64_scaling ----------
#[derive(Clone, Serialize)]
pub struct LargeStreamSeed {
    pub seed: u64,
    pub s32_solved_rec: u64, pub s32_2way_mx: f32, pub s32_noise_mx: f32, pub s32_and3: f32, pub s32_xor_ssa: f32, pub s32_xor3_aaa: f32,
    pub s64_solved_rec: u64, pub s64_and3: f32, pub s64_2way_noise_mx: f32,
    pub null32_mx: f32,
}

fn run_large(seed: u64, mode: Mode) -> LargeStreamSeed {
    // (a) 32-channel stream (`max_slots=24` vs 465 brute-force pairs = 20x smaller, 5,400 ticks).
    let mut a32 = mk_rec_agent(seed + 0x6230, mode, 32, 5, false, true, false, false);
    a32.reconnect_multimodal(None, Some(&[0; 32])).unwrap();
    let (mut r, mut po, mut ah) = (seed ^ 0x6230, [0u8; 32], [None::<u16>; 5]);
    for t in 1..=5_400usize {
        let bit = |i: usize| ah[i].map_or(0u8, |a| (a & 1) as u8);
        let mut o = [0u8; 32];
        for (c, dst) in o.iter_mut().enumerate().take(8) { *dst = u8::from(c > 0 && t % ((c % 4) + 2) == 0); } // const + periods 2..5
        for dst in o.iter_mut().take(29).skip(25) { *dst = bern(&mut r, 0.50); }
        for (c, dst) in o.iter_mut().enumerate().take(16).skip(8) { *dst = po[25 + (c % 4)]; }
        for (c, dst) in o.iter_mut().enumerate().take(24).skip(16) { *dst = u8::from(ah[c % 2] == Some((c % 4) as u16)); }
        o[24] = if ah[0].is_some() { po[25] ^ bit(0) } else { 0 };
        o[29] = u8::from(po[25] == 1 && po[26] == 1 && ah[0] == Some(2));
        o[30] = if ah[0].is_some() { po[27] ^ po[28] ^ bit(0) } else { 0 };
        o[31] = if ah[0].is_some() && ah[2].is_some() && ah[4].is_some() { bit(0) ^ bit(2) ^ bit(4) } else { 0 };
        po = o;
        let _ = a32.step_multimodal(StepInput { frame: None, prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        ah.rotate_right(1); ah[0] = Some((next_u32(&mut r) % 4) as u16);
    }
    let r32 = a32.stream_recruit().unwrap();
    let s32_solved_rec: u64 = (0..24).map(|c| r32.channel_recruits(c)).sum();
    let s32_noise_mx = (25..29).map(|c| r32.max_authority(c)).fold(0.0f32, f32::max);

    // (b) 64-channel stream (`max_slots=24` vs 1,953 pairs = 81x smaller, 2,000 ticks, co-occurrence burst).
    let mut a64 = mk_rec_agent(seed + 0x6231, mode, 64, 2, false, true, false, false);
    a64.reconnect_multimodal(None, Some(&[0; 64])).unwrap();
    let (mut r6, mut po6, mut pa) = (seed ^ 0x6231, [0u8; 64], None::<u16>);
    for t in 1..=2_000usize {
        let mut o = [0u8; 64];
        for (c, dst) in o.iter_mut().enumerate().take(20) { *dst = u8::from(c > 0 && t % ((c % 4) + 2) == 0); }
        o[60] = bern(&mut r6, 0.50); o[61] = bern(&mut r6, 0.50);
        for (c, dst) in o.iter_mut().enumerate().take(40).skip(20) { *dst = po6[60 + (c & 1)]; }
        for (c, dst) in o.iter_mut().enumerate().take(60).skip(40) { *dst = u8::from(pa == Some((c % 4) as u16)); }
        o[62] = u8::from(po6[60] == 1 && po6[61] == 1 && pa == Some(2));
        o[63] = pa.map_or(0, |a| po6[60] ^ (a & 1) as u8);
        po6 = o;
        let _ = a64.step_multimodal(StepInput { frame: None, prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some((next_u32(&mut r6) % 4) as u16);
    }
    let r64 = a64.stream_recruit().unwrap();
    let s64_solved_rec: u64 = (0..60).map(|c| r64.channel_recruits(c)).sum();
    let s64_2way_noise_mx = [60usize, 61, 63].into_iter().map(|c| r64.max_authority(c)).fold(0.0f32, f32::max);

    // (c) 32-channel pure null world (2,400 ticks).
    let mut an = mk_rec_agent(seed + 0x6232, mode, 32, 3, false, true, false, false);
    an.reconnect_multimodal(None, Some(&[0; 32])).unwrap();
    let (mut rn, mut pon, mut pa, mut nmx) = (seed ^ 0x6232, [0u8; 32], None::<u16>, 0.0f32);
    for t in 1..=2_400usize {
        let mut o = [0u8; 32];
        for (c, dst) in o.iter_mut().enumerate().take(12) { *dst = u8::from(c > 0 && t % ((c % 4) + 2) == 0); }
        for dst in o.iter_mut().take(32).skip(24) { *dst = bern(&mut rn, 0.50); }
        for (c, dst) in o.iter_mut().enumerate().take(24).skip(12) { *dst = pon[24 + (c % 8)]; }
        pon = o;
        let _ = an.step_multimodal(StepInput { frame: None, prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        nmx = nmx.max(an.stream_max_auth());
        pa = Some((next_u32(&mut rn) % 4) as u16);
    }
    LargeStreamSeed { seed, s32_solved_rec, s32_2way_mx: r32.max_authority(24), s32_noise_mx, s32_and3: r32.max_authority(29), s32_xor_ssa: r32.max_authority(30), s32_xor3_aaa: r32.max_authority(31), s64_solved_rec, s64_and3: r64.max_authority(62), s64_2way_noise_mx, null32_mx: nmx }
}

// ---------- 4. S62_ro_ckpt_all_10_zones ----------
#[derive(Clone, Serialize)]
pub struct RoCkpt62Seed { pub seed: u64, pub ok: bool, pub detail: String }

fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkpt62Seed {
    let mut cfg = CoreConfig::new(16, 10, 4, seed + 0x6240);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = 4; cfg.stream_max_lag = 5;
    cfg.use_stream_conj = true; cfg.use_stream_cross = true; cfg.use_stream_recruit = true; cfg.use_stream_planner = true; cfg.bridge_2d_to_stream = true;
    let mut a = Agent::new(cfg).unwrap();
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0]), true).is_ok()
        || a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 1]), true).is_ok()
        || a.save_bytes().unwrap() != s0 { return RoCkpt62Seed { seed, ok: false, detail: "invalid mutated".into() }; }
    for t in 0..10u8 { b.fill(0); b[82 + usize::from(t & 1)] = 1; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.1 }, Some(&[t & 1, 0, 1, 0]), true).unwrap(); }
    if (a.agency().action_updates, a.tool().action_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates(), a.stream_recruit().unwrap().action_updates(), a.stream_goal().unwrap().action_updates()) != (0, 0, 0, 0, 0, 0, 0) {
        return RoCkpt62Seed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    for t in 0..240usize { b.fill(0); b[80 + (t % 12)] = 1; let o = [u8::from(t & 1 == 0), u8::from((t * 3) & 1 == 0), u8::from((t * 7) % 3 == 0), 0]; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: f32::from(o[2]), effort: 0.02 }, Some(&o), true).unwrap(); }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let k = a.current_episode_key(&patch);
    for c in 0..4u16 { let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap(), a.stream_recruit().unwrap().query_ssa(2, 0, 1, c).unwrap()); }
    let _ = (a.query_plan_stream(3).unwrap(), a.query_episode(&k), a.stream_recruit().unwrap().channel_active_slots(2), a.stream_max_auth());
    if a.save_bytes().unwrap() != snap { return RoCkpt62Seed { seed, ok: false, detail: "query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        b.fill(0); b[80 + ((t + 5) % 13)] = 1; let sv = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 5 == 0), 0];
        if t == 22 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); continue; }
        let (fr, so) = match t { 6..=8 => (None, Some(&sv[..])), 12..=14 => (Some(SensoryInput::new(16, 10, &b)), None), 18 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&sv[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 19 && t != 23).then_some((t % 4) as u16), utility: f32::from(sv[0]), effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { return RoCkpt62Seed { seed, ok: false, detail: format!("diverged at t={t}") }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt62Seed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkpt62Seed { seed, ok: true, detail: "ok".into() }
}

fn run_arcade_notool(seed: u64, mode: Mode) -> f64 {
    let mut w = ArcadeWorld::new(CourtKind::WallBottom, true, seed);
    let mut c = CoreConfig::new(w.width(), w.height(), w.num_actions(), seed); c.base_hold = 6; c.graph_mode = mode; c.use_tool_zone = false;
    let mut ag = Agent::new(c).unwrap();
    let (mut b, mut pa, mut u, mut e, mut p2, mut n2) = (vec![0u8; RETINA_LEN], None, 0.0f32, 0.0f32, 0u64, 0u64);
    ag.reconnect(w.sensory_view(&mut b)).unwrap();
    for t in 0..16_384usize {
        let (a, _) = ag.step(StepInput { frame: Some(w.sensory_view(&mut b)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        let r = w.step(a).unwrap(); if t >= 8_192 { if r.utility > 0.0 { p2 += 1; } else if r.utility < 0.0 { n2 += 1; } }
        pa = Some(r.accepted_key); u = r.utility; e = r.effort;
    }
    if p2 + n2 == 0 { 0.0 } else { p2 as f64 / (p2 + n2) as f64 }
}

fn bench_recruit_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 8_192;
    let mut ag = mk_rec_agent(6940, mode, 32, 5, false, true, false, false);
    ag.reconnect_multimodal(None, Some(&[0; 32])).unwrap();
    let (mut r, mut po, mut pa, t0) = (6940u64, [0u8; 32], None::<u16>, Instant::now());
    for t in 1..=TICKS {
        let mut o = [0u8; 32];
        for (c, dst) in o.iter_mut().enumerate().take(8) { *dst = u8::from(c > 0 && t % ((c % 4) + 2) == 0); }
        o[25] = bern(&mut r, 0.50); o[26] = bern(&mut r, 0.50);
        for (c, dst) in o.iter_mut().enumerate().take(24).skip(8) { *dst = po[25 + (c & 1)]; }
        o[29] = u8::from(po[25] == 1 && po[26] == 1 && pa == Some(2));
        po = o;
        let (a, _) = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some(a);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "recruit_32ch_24slot".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

#[derive(Serialize)]
struct ModeStage62 { mode: String, tw: Vec<ThreeWaySeed>, tk: Vec<TwoKeySeed>, lg: Vec<LargeStreamSeed>, ro: Vec<RoCkpt62Seed>, no_body: Vec<NoBodySeed>, cross: Vec<CrossSeed>, arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64> }
#[derive(Serialize)]
struct Stage62Report { prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64, gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>, probes_spiking: Vec<String>, probes_scalar: Vec<String>, spiking_binary: ModeStage62, sparse_scalar_ref: ModeStage62, throughput_single_core: Vec<TpRow> }

fn eval_gates(m: &ModeStage62) -> Vec<GateRow> {
    let tw_ok = m.tw.iter().filter(|x| x.c2_ok && x.c2_auth >= 0.70 && x.c3_ok && x.c3_auth >= 0.70 && x.c4_ok && x.c4_auth >= 0.70 && x.c5_2way_occ <= 0.10 && x.solved_recruits == 0 && x.solved_auth_mx <= 0.10 && x.noise_mx <= 0.10 && x.ctrl_rate >= 0.80 && x.cut_post < 0.30 && x.cut_ret >= 1).count();
    let tw_ab = m.tw.iter().filter(|x| x.abl_norec_mx <= 0.10 && x.abl_c4_marginal < 0.50).count();
    let tw_zr = m.tw.iter().filter(|x| x.solved_recruits == 0).count();
    let tk_ok = m.tk.iter().filter(|x| x.rec_c2_auth >= 0.70 && x.goal_c2_auth >= 0.70 && x.dist_rec_mx <= 0.10 && x.rate_full >= 0.25 && x.rate_full >= x.rate_norec + 0.10 && x.rate_full >= x.rate_d1 + 0.12).count();
    let l32_ok = m.lg.iter().filter(|x| x.s32_solved_rec == 0 && x.s32_2way_mx <= 0.10 && x.s32_noise_mx <= 0.10 && x.s32_and3 >= 0.70 && x.s32_xor_ssa >= 0.70 && x.s32_xor3_aaa >= 0.70).count();
    let l64_ok = m.lg.iter().filter(|x| x.s64_solved_rec == 0 && x.s64_and3 >= 0.70 && x.s64_2way_noise_mx <= 0.10).count();
    let ln_ok = m.lg.iter().filter(|x| x.null32_mx <= 0.10).count();
    let ro_ok = m.ro.iter().filter(|x| x.ok).count();
    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.85 && x.wrong_on_dist <= 0.08 && x.end_local_auth >= 0.70).count();
    let (wbt, wbf) = (mean(m.arcade_wb.iter().map(|x| x.rate_2h)), mean(m.arcade_wb_notool.iter().copied()));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    vec![
        GateRow { id: "S62_3way_walls_and_2way_occam".into(), pass: tw_ok >= 11 && tw_ab == 12 && tw_zr == 12, detail: format!("{tw_ok}/12 (abl={tw_ab}/12, zero_rec={tw_zr}/12) | x_ssa={:.2} x3_aaa={:.2} and3={:.2} | 2way_occ={:.4} noise={:.4} | ctrl={:.3} vs {:.3} cut={:.2}({}/12)", mean(m.tw.iter().map(|x| f64::from(x.c2_auth))), mean(m.tw.iter().map(|x| f64::from(x.c3_auth))), mean(m.tw.iter().map(|x| f64::from(x.c4_auth))), m.tw.iter().map(|x| x.c5_2way_occ).fold(0.0f32, f32::max), m.tw.iter().map(|x| x.noise_mx).fold(0.0f32, f32::max), mean(m.tw.iter().map(|x| x.ctrl_rate)), mean(m.tw.iter().map(|x| x.rand_rate)), mean(m.tw.iter().map(|x| f64::from(x.cut_post))), m.tw.iter().filter(|x| x.cut_post < 0.30 && x.cut_ret >= 1).count()) },
        GateRow { id: "S62_2key_simultaneous_lock_plan".into(), pass: tk_ok >= 11, detail: format!("{tk_ok}/12 | rec={:.2} goal={:.2} dist_mx={:.4} | full={:.3} vs norec={:.3} vs d1={:.3}", mean(m.tk.iter().map(|x| f64::from(x.rec_c2_auth))), mean(m.tk.iter().map(|x| f64::from(x.goal_c2_auth))), m.tk.iter().map(|x| x.dist_rec_mx).fold(0.0f32, f32::max), mean(m.tk.iter().map(|x| x.rate_full)), mean(m.tk.iter().map(|x| x.rate_norec)), mean(m.tk.iter().map(|x| x.rate_d1))) },
        GateRow { id: "S62_large_stream_32_64_scaling".into(), pass: l32_ok >= 11 && l64_ok >= 11 && ln_ok == 12, detail: format!("32ch={l32_ok}/12 (sol_rec={}, and3={:.2} x_ssa={:.2} x3={:.2} 2w={:.4} n={:.4}) | 64ch={l64_ok}/12 (sol_rec={}, and3={:.2} fp={:.4}) | null32={ln_ok}/12 (mx={:.4})", m.lg.iter().map(|x| x.s32_solved_rec).sum::<u64>(), mean(m.lg.iter().map(|x| f64::from(x.s32_and3))), mean(m.lg.iter().map(|x| f64::from(x.s32_xor_ssa))), mean(m.lg.iter().map(|x| f64::from(x.s32_xor3_aaa))), m.lg.iter().map(|x| x.s32_2way_mx).fold(0.0f32, f32::max), m.lg.iter().map(|x| x.s32_noise_mx).fold(0.0f32, f32::max), m.lg.iter().map(|x| x.s64_solved_rec).sum::<u64>(), mean(m.lg.iter().map(|x| f64::from(x.s64_and3))), m.lg.iter().map(|x| x.s64_2way_noise_mx).fold(0.0f32, f32::max), m.lg.iter().map(|x| x.null32_mx).fold(0.0f32, f32::max)) },
        GateRow { id: "S62_ro_ckpt_all_10_zones".into(), pass: ro_ok == 12, detail: format!("{ro_ok}/12 (all 10 zones + 7 action learners)") },
        GateRow { id: "S62_core_regression".into(), pass: nb_ok == 12 && cr_ok >= 10 && wbt >= 0.45 && wbt >= wbf - 0.05, detail: format!("no_body={nb_ok}/12 (mx={:.4}), cross={cr_ok}/12 ({:.4}), arcade_wb tool=true:{wbt:.4} vs tool=false:{wbf:.4} (max_abs_diff={md:.6})", m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max), mean(m.cross.iter().map(|x| x.true_self_frac))) },
    ]
}

fn fmt_probes(m: &ModeStage62) -> Vec<String> {
    vec![
        format!("S62_4way_xor_wall_probe: max_auth={:.4} (ExpectedWall: 4-way XOR(e0,e1,e2,a_bit) exceeds arity-3 recruitment)", m.tw.iter().map(|x| x.xor4_wall_mx).fold(0.0f32, f32::max)),
        format!("S62_lag2_ssa_wall_probe: max_auth={:.4} (ExpectedWall: lag-2 3-way XOR(e0(t-2),e1(t-2),a(t-1)) exceeds ls=1 SSA generator)", m.tw.iter().map(|x| x.lag2_ssa_wall_mx).fold(0.0f32, f32::max)),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage62 {
    ModeStage62 { mode: label.into(), tw: pmap(&SEEDS, th, |&s| run_3way(s, mode)), tk: pmap(&SEEDS, th, |&s| run_2key(s, mode)), lg: pmap(&SEEDS, th, |&s| run_large(s, mode)), ro: pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode)), no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)), cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)), arcade_wb: pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false)), arcade_wb_notool: pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode)) }
}

pub fn run_stage62(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![bench_recruit_tp(Mode::SpikingBinary, "SpikingBinary"), bench_recruit_tp(Mode::SparseScalar, "SparseScalar")];
    let report = Stage62Report { prereg_version: "stage6-2-v2-frozen-2f7f123", prereg_commit: "2f7f123", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(), gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss), probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss), spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 6.2 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<32} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<32} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<20} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
