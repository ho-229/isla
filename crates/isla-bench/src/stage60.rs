//! Stage 6.0 v2 frozen confirmatory benchmarks on fresh unseen seeds `6540..=6551` (prereg `ae9da71`):
//! Pure utility-driven multi-step abstract causal planning inside the single unified `Agent`:
//! - `CrossChannelConjZone` upgraded with `self_prev` (`(pv, sv, a)`) + `H_self(pv, a)` Occam alternative;
//! - `StreamGoalZone` online leave-one-out Rescorla-Wagner utility attribution (`AuthorityGate(1)`) + realized action effort;
//! - Strictly read-only `plan_stream_action` / `Agent::query_plan_stream` wired directly into `Agent::step_multimodal`.
//! Zero hardcoded goal channels, zero external bench planners, zero backprop.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_arcade_cfg, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, AuthoritySource, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [6540, 6541, 6542, 6543, 6544, 6545, 6546, 6547, 6548, 6549, 6550, 6551];
#[inline] fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn bern(s: &mut u64, p: f64) -> u8 { u8::from((next_u32(s) as f64) / (u32::MAX as f64 + 1.0) < p) }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn mk_plan_agent(seed: u64, mode: Mode, ch: u16, na: u16, max_lag: u8, depth: u8, use_cost: bool, use_conj: bool) -> Agent {
    let mut cfg = CoreConfig::new(4, 4, na, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = ch; cfg.stream_max_lag = max_lag;
    cfg.use_stream_conj = use_conj; cfg.use_stream_cross = true; cfg.use_stream_planner = true;
    cfg.stream_plan_depth = depth; cfg.use_cost_gate = use_cost;
    Agent::new(cfg).unwrap()
}

// ---------- 1. S60_multistep_latch_and_reval ----------
#[derive(Clone, Serialize)]
pub struct LatchRevalSeed {
    pub seed: u64,
    pub goal2_auth: f32, pub wrong_goal_max: f32, pub tog_cross_occ: f32, pub dist_cross_occ: f32,
    pub rate_d3: f64, pub rate_d1: f64,
    pub ch2_ret_delta: u64, pub wu2_post: f32, pub goal4_post: f32, pub wu4_post: f32,
    pub rev_net_rate: f64, pub rev_ca_hits: u32, pub rev_cb_hits: u32,
}

fn step_dual_latch(ka: &mut u8, da: &mut u8, kb: &mut u8, tog: &mut u8, pr6: &mut u8, pa: Option<u16>, rng: &mut u64) -> [u8; 8] {
    let r6 = bern(rng, 0.50);
    if pa == Some(2) { *tog ^= 1; }
    let ca = u8::from(*da == 1 && pa == Some(2));
    if ca == 1 { *ka = 0; *da = 0; } else { if pa == Some(0) { *ka = 1; } if *ka == 1 && pa == Some(1) { *da = 1; } }
    let cb = u8::from(*kb == 1 && pa == Some(1));
    if cb == 1 { *kb = 0; } else if pa == Some(3) { *kb = 1; }
    let o = [*ka, *da, ca, *kb, cb, *tog, r6, *pr6];
    *pr6 = r6;
    o
}

fn run_latch_reval(seed: u64, mode: Mode) -> LatchRevalSeed {
    let mut ag = mk_plan_agent(seed + 0x6001, mode, 8, 4, 2, 3, true, false);
    ag.reconnect_multimodal(None, Some(&[0u8; 8])).unwrap();
    let (mut rng, mut ka, mut da, mut kb, mut tog, mut pr6, mut pa) = (seed ^ 0x6001, 0, 0, 0, 0, 0, None);
    for _ in 0..2_200usize {
        let o = step_dual_latch(&mut ka, &mut da, &mut kb, &mut tog, &mut pr6, pa, &mut rng);
        let u = if o[2] == 1 { 1.0 } else { 0.0 };
        let _ = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some((next_u32(&mut rng) % 4) as u16);
    }
    let (sg, xc) = (ag.stream_goal().unwrap(), ag.stream_cross().unwrap());
    let goal2_auth = sg.gate(2).unwrap().authority();
    let wrong_goal_max = (0..8).filter(|&c| c != 2).map(|c| sg.gate(c).unwrap().authority()).fold(0.0f32, f32::max);
    let tog_cross_occ = xc.max_authority(5);
    let dist_cross_occ = xc.max_authority(6).max(xc.max_authority(7));

    let eval_closed = |base: &Agent, depth: u8, reval: bool, salt: u64| -> (f64, u32, u32) {
        let mut a = base.clone(); a.set_stream_plan_depth(depth).unwrap();
        a.reconnect_multimodal(None, Some(&[0u8; 8])).unwrap();
        let (mut r, mut ka, mut da, mut kb, mut tog, mut pr6, mut pa) = (seed ^ salt, 0, 0, 0, 0, 0, None);
        let (mut tot, mut h_a, mut h_b) = (0.0f64, 0u32, 0u32);
        for _ in 0..300usize {
            let o = step_dual_latch(&mut ka, &mut da, &mut kb, &mut tog, &mut pr6, pa, &mut r);
            let u = if reval { (if o[2] == 1 { -1.0 } else { 0.0 }) + (if o[4] == 1 { 1.0 } else { 0.0 }) } else if o[2] == 1 { 1.0 } else { 0.0 };
            h_a += u32::from(o[2]); h_b += u32::from(o[4]); tot += f64::from(u);
            let (act, _) = a.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&o), false).unwrap();
            pa = Some(act);
        }
        (tot / 300.0, h_a, h_b)
    };
    let (rate_d3, ..) = eval_closed(&ag, 3, false, 0x6011);
    let (rate_d1, ..) = eval_closed(&ag, 1, false, 0x6012);

    // Phase 2: Revaluation (`ch2: +1 -> -1`, `ch4: 0 -> +1`; 500 mixed online ticks).
    let pre_ret2 = ag.stream_goal().unwrap().gate(2).unwrap().retractions;
    for _ in 0..500usize {
        let o = step_dual_latch(&mut ka, &mut da, &mut kb, &mut tog, &mut pr6, pa, &mut rng);
        let u = (if o[2] == 1 { -1.0 } else { 0.0 }) + (if o[4] == 1 { 1.0 } else { 0.0 });
        let (ag_a, _) = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some(if bern(&mut rng, 0.35) == 1 { (next_u32(&mut rng) % 4) as u16 } else { ag_a });
    }
    let sg2 = ag.stream_goal().unwrap();
    let (ch2_ret_delta, wu2_post) = (sg2.gate(2).unwrap().retractions.saturating_sub(pre_ret2), sg2.utility_weight(2));
    let (goal4_post, wu4_post) = (sg2.gate(4).unwrap().authority(), sg2.utility_weight(4));
    let (rev_net_rate, rev_ca_hits, rev_cb_hits) = eval_closed(&ag, 3, true, 0x6013);
    LatchRevalSeed { seed, goal2_auth, wrong_goal_max, tog_cross_occ, dist_cross_occ, rate_d3, rate_d1, ch2_ret_delta, wu2_post, goal4_post, wu4_post, rev_net_rate, rev_ca_hits, rev_cb_hits }
}

// ---------- 2. S60_transient_pulse_and_relay_chain ----------
#[derive(Clone, Serialize)]
pub struct PulseRelaySeed { pub seed: u64, pub pulse_d3: f64, pub pulse_d1: f64, pub relay_d3: f64, pub relay_d1: f64 }

fn run_pulse_relay(seed: u64, mode: Mode) -> PulseRelaySeed {
    // (a) 3-step exact transient pulse: ch0=(a==0) -> ch1=ch0&(a==1) -> ch2=ch1&(a==2) [+1] (P=1/64).
    let mut ap = mk_plan_agent(seed + 0x6020, mode, 5, 4, 2, 3, true, false);
    ap.reconnect_multimodal(None, Some(&[0u8; 5])).unwrap();
    let (mut rp, mut p0, mut p1, mut pa) = (seed ^ 0x6020, 0u8, 0u8, None);
    for t in 1..=3_200usize {
        let (c0, c1, c2) = (u8::from(pa == Some(0)), u8::from(p0 == 1 && pa == Some(1)), u8::from(p1 == 1 && pa == Some(2)));
        let o = [c0, c1, c2, bern(&mut rp, 0.50), u8::from(t % 4 == 0)];
        p0 = c0; p1 = c1;
        let _ = ap.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(c2), effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some((next_u32(&mut rp) % 4) as u16);
    }
    let eval_pulse = |depth: u8, salt: u64| -> f64 {
        let mut a = ap.clone(); a.set_stream_plan_depth(depth).unwrap();
        a.reconnect_multimodal(None, Some(&[0u8; 5])).unwrap();
        let (mut r, mut p0, mut p1, mut pa, mut hits) = (seed ^ salt, 0u8, 0u8, None, 0u32);
        for t in 1..=300usize {
            let (c0, c1, c2) = (u8::from(pa == Some(0)), u8::from(p0 == 1 && pa == Some(1)), u8::from(p1 == 1 && pa == Some(2)));
            let o = [c0, c1, c2, bern(&mut r, 0.50), u8::from(t % 4 == 0)];
            p0 = c0; p1 = c1; hits += u32::from(c2);
            let (act, _) = a.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(c2), effort: 0.0 }, Some(&o), false).unwrap();
            pa = Some(act);
        }
        f64::from(hits) / 300.0
    };
    let (pulse_d3, pulse_d1) = (eval_pulse(3, 0x6021), eval_pulse(1, 0x6022));

    // (b) Passive state relay bridge: ch0=(a==3) -> ch1=ch0(t-1) [passive] -> ch2=ch1&(a==1) [+1].
    let mut ar = mk_plan_agent(seed + 0x6025, mode, 5, 4, 2, 3, true, false);
    ar.reconnect_multimodal(None, Some(&[0u8; 5])).unwrap();
    let (mut rr, mut r0, mut r1, mut pa) = (seed ^ 0x6025, 0u8, 0u8, None);
    for t in 1..=3_600usize {
        let (c0, c1, c2) = (u8::from(pa == Some(3)), r0, u8::from(r1 == 1 && pa == Some(1)));
        let o = [c0, c1, c2, bern(&mut rr, 0.50), u8::from(t % 4 == 0)];
        r0 = c0; r1 = c1;
        let _ = ar.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(c2), effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some((next_u32(&mut rr) % 4) as u16);
    }
    let eval_relay = |depth: u8, salt: u64| -> f64 {
        let mut a = ar.clone(); a.set_stream_plan_depth(depth).unwrap();
        a.reconnect_multimodal(None, Some(&[0u8; 5])).unwrap();
        let (mut r, mut r0, mut r1, mut pa, mut hits) = (seed ^ salt, 0u8, 0u8, None, 0u32);
        for t in 1..=300usize {
            let (c0, c1, c2) = (u8::from(pa == Some(3)), r0, u8::from(r1 == 1 && pa == Some(1)));
            let o = [c0, c1, c2, bern(&mut r, 0.50), u8::from(t % 4 == 0)];
            r0 = c0; r1 = c1; hits += u32::from(c2);
            let (act, _) = a.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(c2), effort: 0.0 }, Some(&o), false).unwrap();
            pa = Some(act);
        }
        f64::from(hits) / 300.0
    };
    PulseRelaySeed { seed, pulse_d3, pulse_d1, relay_d3: eval_relay(3, 0x6026), relay_d1: eval_relay(1, 0x6027) }
}

// ---------- 3. S60_cut_reroute_and_effort_cost ----------
#[derive(Clone, Serialize)]
pub struct CutEffortSeed {
    pub seed: u64,
    pub pre_c1_rate: f64, pub pre_c3_rate: f64, pub cut_g1_post: f32, pub cut_g1_ret: u64, pub post_c3_rate: f64,
    pub cheap_share: f64, pub net_cost: f64, pub net_nocost: f64,
    pub dbl_g1_post: f32, pub dbl_g3_post: f32, pub post_dbl_eff: f64,
}

fn step_two_branch(k0: &mut u8, k2: &mut u8, pa: Option<u16>, cut1: bool, cut3: bool, rng: &mut u64) -> [u8; 6] {
    let c1 = if cut1 { 0 } else { u8::from(*k0 == 1 && pa == Some(1)) };
    if c1 == 1 { *k0 = 0; } else if pa == Some(0) { *k0 = 1; }
    let c3 = if cut3 { 0 } else { u8::from(*k2 == 1 && pa == Some(3)) };
    if c3 == 1 { *k2 = 0; } else if pa == Some(2) { *k2 = 1; }
    [*k0, c1, *k2, c3, bern(rng, 0.50), 0]
}

fn run_cut_effort(seed: u64, mode: Mode) -> CutEffortSeed {
    // (a) Primary ch1 (+1.0) vs Backup ch3 (+0.6) -> cut ch1 -> live autonomous retraction & reroute.
    let mut ag = mk_plan_agent(seed + 0x6030, mode, 6, 4, 2, 3, true, false);
    ag.reconnect_multimodal(None, Some(&[0u8; 6])).unwrap();
    let (mut rng, mut k0, mut k2, mut pa) = (seed ^ 0x6030, 0, 0, None);
    for _ in 0..2_000usize {
        let o = step_two_branch(&mut k0, &mut k2, pa, false, false, &mut rng);
        let u = (if o[1] == 1 { 1.0 } else { 0.0 }) + (if o[3] == 1 { 0.6 } else { 0.0 });
        let _ = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some((next_u32(&mut rng) % 4) as u16);
    }
    let eval_br = |base: &Agent, cut1: bool, salt: u64| -> (f64, f64) {
        let mut a = base.clone(); a.reconnect_multimodal(None, Some(&[0u8; 6])).unwrap();
        let (mut r, mut k0, mut k2, mut pa, mut h1, mut h3) = (seed ^ salt, 0, 0, None, 0u32, 0u32);
        for _ in 0..200usize {
            let o = step_two_branch(&mut k0, &mut k2, pa, cut1, false, &mut r);
            let u = (if o[1] == 1 { 1.0 } else { 0.0 }) + (if o[3] == 1 { 0.6 } else { 0.0 });
            h1 += u32::from(o[1]); h3 += u32::from(o[3]);
            let (act, _) = a.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&o), false).unwrap();
            pa = Some(act);
        }
        (f64::from(h1) / 200.0, f64::from(h3) / 200.0)
    };
    let (pre_c1_rate, pre_c3_rate) = eval_br(&ag, false, 0x6031);
    let pre_ret = ag.stream_cross().unwrap().cross_gate(1, 0, 1, 1).unwrap().retractions;
    for _ in 0..350usize {
        let o = step_two_branch(&mut k0, &mut k2, pa, true, false, &mut rng);
        let u = if o[3] == 1 { 0.6 } else { 0.0 };
        let (act, _) = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some(act);
    }
    let g1 = ag.stream_cross().unwrap().cross_gate(1, 0, 1, 1).unwrap();
    let (cut_g1_post, cut_g1_ret) = (g1.authority(), g1.retractions.saturating_sub(pre_ret));
    let (_, post_c3_rate) = eval_br(&ag, true, 0x6032);

    // (b) Counterbalanced equal-reward (+1.0) cheap vs expensive 2-step paths + free idle a4 (0.00) + double-cut stop-loss.
    let cheap_is_b = seed.is_multiple_of(2);
    let eff_of = |a: Option<u16>| -> f32 {
        match a {
            Some(0) => if cheap_is_b { 0.35 } else { 0.02 },
            Some(1) => if cheap_is_b { 0.05 } else { 0.02 },
            Some(2) => if cheap_is_b { 0.02 } else { 0.35 },
            Some(3) => if cheap_is_b { 0.02 } else { 0.05 },
            _ => 0.0,
        }
    };
    let train_eff = |use_cost: bool| -> (Agent, u8, u8, Option<u16>, u64) {
        let mut a = mk_plan_agent(seed + 0x6035, mode, 6, 5, 2, 3, use_cost, false);
        a.reconnect_multimodal(None, Some(&[0u8; 6])).unwrap();
        let (mut r, mut k0, mut k2, mut pa) = (seed ^ 0x6035, 0, 0, None);
        for _ in 0..2_200usize {
            let o = step_two_branch(&mut k0, &mut k2, pa, false, false, &mut r);
            let u = f32::from(u8::from(o[1] == 1 || o[3] == 1));
            let _ = a.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: eff_of(pa) }, Some(&o), true).unwrap();
            pa = Some((next_u32(&mut r) % 5) as u16);
        }
        (a, k0, k2, pa, r)
    };
    let (mut ac, mut ck0, mut ck2, mut cpa, mut cr) = train_eff(true);
    let (anc, ..) = train_eff(false);
    let eval_eff = |base: &Agent, cut_both: bool, salt: u64| -> (f64, f64, f64) {
        let mut a = base.clone(); a.reconnect_multimodal(None, Some(&[0u8; 6])).unwrap();
        let (mut r, mut k0, mut k2, mut pa) = (seed ^ salt, 0, 0, None);
        let (mut h1, mut h3, mut tu, mut te) = (0u32, 0u32, 0.0f64, 0.0f64);
        for _ in 0..200usize {
            let o = step_two_branch(&mut k0, &mut k2, pa, cut_both, cut_both, &mut r);
            let (u, e) = (f32::from(u8::from(o[1] == 1 || o[3] == 1)), eff_of(pa));
            h1 += u32::from(o[1]); h3 += u32::from(o[3]); tu += f64::from(u); te += f64::from(e);
            let (act, _) = a.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: e }, Some(&o), false).unwrap();
            pa = Some(act);
        }
        let cheap_h = if cheap_is_b { h3 } else { h1 };
        let tot_h = (h1 + h3).max(1);
        (f64::from(cheap_h) / f64::from(tot_h), (tu - te) / 200.0, te / 200.0)
    };
    let (cheap_share, net_cost, _) = eval_eff(&ac, false, 0x6036);
    let (_, net_nocost, _) = eval_eff(&anc, false, 0x6036);
    for _ in 0..400usize {
        let o = step_two_branch(&mut ck0, &mut ck2, cpa, true, true, &mut cr);
        let (act, _) = ac.step_multimodal(StepInput { frame: None, prev_action: cpa, utility: 0.0, effort: eff_of(cpa) }, Some(&o), true).unwrap();
        cpa = Some(act);
    }
    let xcc = ac.stream_cross().unwrap();
    let (dbl_g1_post, dbl_g3_post) = (xcc.cross_gate(1, 0, 1, 1).unwrap().authority(), xcc.cross_gate(3, 2, 1, 1).unwrap().authority());
    let (_, _, post_dbl_eff) = eval_eff(&ac, true, 0x6037);
    CutEffortSeed { seed, pre_c1_rate, pre_c3_rate, cut_g1_post, cut_g1_ret, post_c3_rate, cheap_share, net_cost, net_nocost, dbl_g1_post, dbl_g3_post, post_dbl_eff }
}

// ---------- 4. S60_null_and_random_utility ----------
#[derive(Clone, Serialize)]
pub struct NullUtilSeed { pub seed: u64, pub zero_goal_mx: f32, pub zero_stream_mx: f32, pub zero_plan_prop: u64, pub rand_pos_goal_mx: f32, pub rand_pm_goal_mx: f32 }

fn run_null_util(seed: u64, mode: Mode) -> NullUtilSeed {
    let run_one = |ticks: usize, kind: u8, salt: u64| -> (f32, f32, u64) {
        let mut ag = mk_plan_agent(seed + salt, mode, 8, 4, 2, 3, true, true);
        ag.reconnect_multimodal(None, Some(&[0u8; 8])).unwrap();
        let (mut r, mut pr, mut pa, mut gm, mut sm, mut prop) = (seed ^ salt, 0u8, None, 0.0f32, 0.0f32, 0u64);
        for t in 1..=ticks {
            let r5 = bern(&mut r, 0.50);
            let o = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 4 == 0), bern(&mut r, 0.15), bern(&mut r, 0.30), r5, pr, 1 - pr];
            pr = r5;
            let u = match kind { 1 => if bern(&mut r, 0.15) == 1 { 1.0 } else { 0.0 }, 2 => if bern(&mut r, 0.20) == 1 { if bern(&mut r, 0.50) == 1 { 1.0 } else { -1.0 } } else { 0.0 }, _ => 0.0 };
            let (act, st) = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.0 }, Some(&o), true).unwrap();
            if st.authority == AuthoritySource::UpperProposal { prop += 1; }
            gm = gm.max(ag.stream_goal().unwrap().max_authority());
            sm = sm.max(ag.stream_max_auth());
            pa = Some(act);
        }
        (gm, sm, prop)
    };
    let (zero_goal_mx, zero_stream_mx, zero_plan_prop) = run_one(1_600, 0, 0x6040);
    let (rand_pos_goal_mx, ..) = run_one(2_000, 1, 0x6041);
    let (rand_pm_goal_mx, ..) = run_one(2_000, 2, 0x6042);
    NullUtilSeed { seed, zero_goal_mx, zero_stream_mx, zero_plan_prop, rand_pos_goal_mx, rand_pm_goal_mx }
}

// ---------- 5. S60_ro_ckpt_and_s53_compat ----------
#[derive(Clone, Serialize)]
pub struct RoCompatSeed {
    pub seed: u64, pub ro_ok: bool, pub detail: String,
    pub c1_xor: f32, pub c2_eq: f32, pub c4_n10_2h: f64, pub c5_der_occ: f32, pub c6_tog_occ: f32, pub wrong_mx: f32,
}

fn run_ro_compat(seed: u64, mode: Mode) -> RoCompatSeed {
    let mut cfg = CoreConfig::new(16, 10, 4, seed + 0x6050);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = 6; cfg.stream_max_lag = 4;
    cfg.use_stream_conj = true; cfg.use_stream_cross = true; cfg.use_stream_planner = true; cfg.stream_plan_depth = 3;
    let mut a = Agent::new(cfg).unwrap();
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1; b[84] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    let mut ro_ok = true; let mut detail = "ok".to_string();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 1]), true).is_ok()
        || a.step_multimodal(StepInput { frame: None, prev_action: None, utility: f32::NAN, effort: 0.0 }, Some(&[0; 6]), true).is_ok()
        || a.query_plan_stream(0).is_ok() || a.query_plan_stream(6).is_ok()
        || a.save_bytes().unwrap() != s0 { ro_ok = false; detail = "invalid input mutated".into(); }
    for t in 0..10u8 {
        b.fill(0); b[82 + usize::from(t & 1)] = 1; b[86] = 1;
        let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.1 }, Some(&[t & 1, 0, 1, 0, t & 1, 1]), true).unwrap();
    }
    if (a.agency().action_updates, a.tool().action_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates(), a.stream_goal().unwrap().action_updates()) != (0, 0, 0, 0, 0, 0) {
        ro_ok = false; detail = "updated on prev_action=None".into();
    }
    for t in 0..48usize {
        b.fill(0); b[80 + (t % 12)] = 1; b[94] = 1;
        let y = u8::from(t % 4 == 0);
        let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: f32::from(y), effort: 0.05 }, Some(&[y, u8::from(t & 1 == 0), 0, 1, 0, 1]), true).unwrap();
    }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let k = a.current_episode_key(&patch);
    for c in 0..4u16 {
        let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap(), a.tool().query_push(c).unwrap());
        let _ = (a.stream().unwrap().query_channel(0, 1, c).unwrap(), a.stream().unwrap().query_channel_from(0, 1, 1, c).unwrap());
        let _ = (a.stream_conj().unwrap().query_conj(0, 1, 4, c).unwrap(), a.stream_cross().unwrap().query_cross(1, 0, 1, c).unwrap(), a.stream_cross().unwrap().query_cross_from(1, 0, 2, 1, 0, c).unwrap());
    }
    for d in 1..=4u8 { let _ = (a.query_plan_stream(d).unwrap(), a.query_plan_stream_scores(d).unwrap()); }
    let _ = (a.stream_goal().unwrap().query_utility(&[1, 0, 0, 1, 0, 0]).unwrap(), a.query_episode(&k), a.wm_zone().spikes(), a.stream_max_auth());
    if a.save_bytes().unwrap() != snap { ro_ok = false; detail = "query mutated".into(); }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        b.fill(0); b[80 + ((t + 3) % 13)] = 1; b[94] = 1;
        let sv = [u8::from(t % 4 == 0), u8::from(t % 3 == 0), 1, 0, 1, 0];
        if t == 22 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); continue; }
        let (fr, so) = match t { 6..=8 => (None, Some(&sv[..])), 12..=14 => (Some(SensoryInput::new(16, 10, &b)), None), 18 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&sv[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 19 && t != 23).then_some((t % 4) as u16), utility: f32::from(sv[0]), effort: 0.03 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { ro_ok = false; detail = format!("diverged at t={t}"); break; }
    }
    if ro_ok && a.save_bytes().unwrap() != a2.save_bytes().unwrap() { ro_ok = false; detail = "final bytes differ".into(); }

    // Stage 5.3 backward-compat check after `self_prev` upgrade (XOR, EQ, noisy10 XOR, derived relay, pure toggle).
    let mut sc = mk_plan_agent(seed + 0x6055, mode, 8, 4, 4, 3, true, false);
    sc.reconnect_multimodal(None, Some(&[0u8; 8])).unwrap();
    let (mut r, mut ah, mut r0_1, mut r0_2, mut pc1, mut tog, mut c4s) = (seed ^ 0x6055, [None::<u16>; 4], 0u8, 0u8, 0u8, 0u8, 0.0f64);
    for t in 1..=2_400usize {
        let bit = |i: usize| ah[i].map_or(0u8, |x| (x & 1) as u8);
        let r0 = bern(&mut r, 0.50);
        if ah[0] == Some(1) { tog ^= 1; }
        let c1 = if ah[1].is_some() { r0_1 ^ bit(1) } else { 0 };
        let c2 = if t >= 2 && ah[0].is_some() { u8::from(r0_2 == bit(0)) } else { 0 };
        let c3 = if ah[0].is_some() { r0_1 ^ bit(0) } else { 0 };
        let c4 = if ah[1].is_some() { r0_1 ^ bit(1) ^ bern(&mut r, 0.10) } else { 0 };
        let obs = [r0, c1, c2, c3, c4, 1 - pc1, tog, bern(&mut r, 0.50)];
        r0_2 = r0_1; r0_1 = r0; pc1 = c1;
        let _ = sc.step_multimodal(StepInput { frame: None, prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&obs), true).unwrap();
        if t > 1_200 { c4s += f64::from(sc.stream_cross().unwrap().cross_gate(4, 0, 1, 2).unwrap().authority()); }
        ah.rotate_right(1); ah[0] = Some((next_u32(&mut r) % 4) as u16);
    }
    let xc = sc.stream_cross().unwrap();
    let mut wrong_mx = 0.0f32;
    for (ch, tr) in [(1usize, (0usize, 1usize, 2usize)), (2, (0, 2, 1)), (3, (0, 1, 1)), (4, (0, 1, 2))] {
        for s in 0..8 { if s == ch { continue; } for ls in 1..=2 { for la in 1..=4 { if (s, ls, la) != tr { wrong_mx = wrong_mx.max(xc.cross_gate(ch, s, ls, la).unwrap().authority()); } } } }
    }
    RoCompatSeed { seed, ro_ok, detail, c1_xor: xc.cross_gate(1, 0, 1, 2).unwrap().authority(), c2_eq: xc.cross_gate(2, 0, 2, 1).unwrap().authority(), c4_n10_2h: c4s / 1_200.0, c5_der_occ: xc.max_authority(5), c6_tog_occ: xc.max_authority(6), wrong_mx }
}

// ---------- 6. Next-tier ExpectedWall probes ----------
#[derive(Clone, Serialize)]
pub struct Wall60Seed { pub seed: u64, pub h5_d3_rate: f64, pub h5_d5_rate: f64, pub h5_d3_zero_none: bool, pub and3_brier_min: f32, pub xor3_max_auth: f32 }

fn run_walls(seed: u64, mode: Mode) -> Wall60Seed {
    // 5-step persistent latch: k0(a0) -> k1(k0&a1) -> k2(k1&a2) -> k3(k2&a3) -> chest(k3&a0 -> +1 & reset 0..3).
    let mut a5 = mk_plan_agent(seed + 0x6060, mode, 5, 4, 2, 3, true, false);
    a5.reconnect_multimodal(None, Some(&[0u8; 5])).unwrap();
    let (mut r, mut k, mut pa) = (seed ^ 0x6060, [0u8; 4], None);
    let step5 = |k: &mut [u8; 4], pa: Option<u16>| -> [u8; 5] {
        let ch = u8::from(k[3] == 1 && pa == Some(0));
        if ch == 1 { *k = [0; 4]; } else {
            if k[2] == 1 && pa == Some(3) { k[3] = 1; }
            if k[1] == 1 && pa == Some(2) { k[2] = 1; }
            if k[0] == 1 && pa == Some(1) { k[1] = 1; }
            if pa == Some(0) { k[0] = 1; }
        }
        [k[0], k[1], k[2], k[3], ch]
    };
    for _ in 0..3_200usize {
        let o = step5(&mut k, pa);
        let _ = a5.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(o[4]), effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some((next_u32(&mut r) % 4) as u16);
    }
    let mut zc = a5.clone(); zc.reconnect_multimodal(None, Some(&[0u8; 5])).unwrap();
    let h5_d3_zero_none = zc.query_plan_stream(3).unwrap().is_none();
    let eval5 = |d: u8, salt: u64| -> f64 {
        let mut a = a5.clone(); a.set_stream_plan_depth(d).unwrap();
        a.reconnect_multimodal(None, Some(&[0u8; 5])).unwrap();
        let (mut k, mut pa, mut h) = ([0u8; 4], None, 0u32);
        let _ = salt;
        for _ in 0..200usize {
            let o = step5(&mut k, pa); h += u32::from(o[4]);
            let (act, _) = a.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(o[4]), effort: 0.0 }, Some(&o), false).unwrap();
            pa = Some(act);
        }
        f64::from(h) / 200.0
    };
    let (h5_d3_rate, h5_d5_rate) = (eval5(3, 1), eval5(5, 2));

    // Simultaneous 2-key 3-way lock: ch2 = ext0 & ext1 & (a==2), ch3 = ext0 ^ ext1 ^ (a&1).
    let mut a3 = mk_plan_agent(seed + 0x6065, mode, 4, 4, 2, 3, true, false);
    a3.reconnect_multimodal(None, Some(&[0u8; 4])).unwrap();
    let (mut r3, mut p0, mut p1, mut pa) = (seed ^ 0x6065, 0u8, 0u8, None);
    for _ in 0..2_000usize {
        let (e0, e1) = (bern(&mut r3, 0.50), bern(&mut r3, 0.50));
        let c2 = u8::from(p0 == 1 && p1 == 1 && pa == Some(2));
        let c3 = pa.map_or(0, |a| p0 ^ p1 ^ (a & 1) as u8);
        p0 = e0; p1 = e1;
        let _ = a3.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(c2), effort: 0.0 }, Some(&[e0, e1, c2, c3]), true).unwrap();
        pa = Some((next_u32(&mut r3) % 4) as u16);
    }
    let x3 = a3.stream_cross().unwrap();
    let and3_brier_min = [0usize, 1].into_iter().map(|s| x3.cross_gate(2, s, 1, 1).unwrap().brier_ema()).fold(1.0f32, f32::min);
    let xor3_max_auth = x3.max_authority(3).max(a3.stream().unwrap().max_authority(3));
    Wall60Seed { seed, h5_d3_rate, h5_d5_rate, h5_d3_zero_none, and3_brier_min, xor3_max_auth }
}

fn run_arcade_notool(seed: u64, mode: Mode) -> f64 {
    let mut w = ArcadeWorld::new(CourtKind::WallBottom, true, seed);
    let mut c = CoreConfig::new(w.width(), w.height(), w.num_actions(), seed);
    c.base_hold = 6; c.graph_mode = mode; c.use_tool_zone = false;
    let mut ag = Agent::new(c).unwrap();
    let (mut b, mut pa, mut u, mut e, mut p2, mut n2) = (vec![0u8; RETINA_LEN], None, 0.0f32, 0.0f32, 0u64, 0u64);
    ag.reconnect(w.sensory_view(&mut b)).unwrap();
    for t in 0..16_384usize {
        let (a, _) = ag.step(StepInput { frame: Some(w.sensory_view(&mut b)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        let r = w.step(a).unwrap();
        if t >= 8_192 { if r.utility > 0.0 { p2 += 1; } else if r.utility < 0.0 { n2 += 1; } }
        pa = Some(r.accepted_key); u = r.utility; e = r.effort;
    }
    if p2 + n2 == 0 { 0.0 } else { p2 as f64 / (p2 + n2) as f64 }
}

fn bench_plan_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 16_384;
    let mut ag = mk_plan_agent(6540, mode, 8, 4, 2, 3, true, false);
    ag.reconnect_multimodal(None, Some(&[0u8; 8])).unwrap();
    let (mut rng, mut ka, mut da, mut kb, mut tog, mut pr6, mut pa, t0) = (6540u64, 0, 0, 0, 0, 0, None, Instant::now());
    for _ in 0..TICKS {
        let o = step_dual_latch(&mut ka, &mut da, &mut kb, &mut tog, &mut pr6, pa, &mut rng);
        let (a, _) = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: f32::from(o[2]), effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some(a);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "stream_plan_8ch_d3".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

#[derive(Serialize)]
struct ModeStage60 {
    mode: String, latch: Vec<LatchRevalSeed>, pulse: Vec<PulseRelaySeed>, cut_eff: Vec<CutEffortSeed>,
    null_u: Vec<NullUtilSeed>, ro_compat: Vec<RoCompatSeed>, walls: Vec<Wall60Seed>,
    no_body: Vec<NoBodySeed>, cross: Vec<CrossSeed>, arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64>,
}

#[derive(Serialize)]
struct Stage60Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage60, sparse_scalar_ref: ModeStage60, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage60) -> Vec<GateRow> {
    let lr_ok = m.latch.iter().filter(|x| x.goal2_auth >= 0.70 && x.wrong_goal_max <= 0.10 && x.tog_cross_occ <= 0.10 && x.dist_cross_occ <= 0.10 && x.rate_d3 >= 0.25 && x.rate_d3 >= x.rate_d1 + 0.12 && x.ch2_ret_delta >= 1 && x.wu2_post <= -0.45 && x.goal4_post >= 0.70 && x.wu4_post >= 0.55 && x.rev_net_rate >= 0.36 && x.rev_ca_hits <= 18 && x.rev_cb_hits >= 115).count();
    let pr_ok = m.pulse.iter().filter(|x| x.pulse_d3 >= 0.22 && x.pulse_d3 >= x.pulse_d1 + 0.15 && x.relay_d3 >= 0.22 && x.relay_d3 >= x.relay_d1 + 0.14).count();
    let ca_ok = m.cut_eff.iter().filter(|x| x.pre_c1_rate >= 0.35 && x.pre_c1_rate > x.pre_c3_rate && x.cut_g1_post < 0.30 && x.cut_g1_ret >= 1 && x.post_c3_rate >= 0.35).count();
    let cb_ok = m.cut_eff.iter().filter(|x| x.cheap_share >= 0.80 && x.dbl_g1_post < 0.30 && x.dbl_g3_post < 0.30 && x.post_dbl_eff <= 0.06).count();
    let (m_nc, m_nnc) = (mean(m.cut_eff.iter().map(|x| x.net_cost)), mean(m.cut_eff.iter().map(|x| x.net_nocost)));
    let nu_z = m.null_u.iter().filter(|x| x.zero_goal_mx == 0.0 && x.zero_stream_mx <= 0.10 && x.zero_plan_prop == 0).count();
    let nu_p = m.null_u.iter().filter(|x| x.rand_pos_goal_mx <= 0.10).count();
    let nu_pm = m.null_u.iter().filter(|x| x.rand_pm_goal_mx <= 0.10).count();
    let ro_ok = m.ro_compat.iter().filter(|x| x.ro_ok).count();
    let s53_ok = m.ro_compat.iter().filter(|x| x.c1_xor >= 0.70 && x.c2_eq >= 0.70 && x.c4_n10_2h >= 0.55 && x.c5_der_occ <= 0.10 && x.c6_tog_occ <= 0.10 && x.wrong_mx <= 0.10).count();
    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.85 && x.wrong_on_dist <= 0.08 && x.end_local_auth >= 0.70).count();
    let (wbt, wbf) = (mean(m.arcade_wb.iter().map(|x| x.rate_2h)), mean(m.arcade_wb_notool.iter().copied()));
    let max_diff = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);

    vec![
        GateRow { id: "S60_multistep_latch_and_reval".into(), pass: lr_ok >= 11, detail: format!("{lr_ok}/12 | d3={:.3} vs d1={:.3} | rev_net={:.3} (cA={:.1}, cB={:.1}) | g2_ret={}/12 tog_occ={:.4} wg_mx={:.4}", mean(m.latch.iter().map(|x| x.rate_d3)), mean(m.latch.iter().map(|x| x.rate_d1)), mean(m.latch.iter().map(|x| x.rev_net_rate)), mean(m.latch.iter().map(|x| f64::from(x.rev_ca_hits))), mean(m.latch.iter().map(|x| f64::from(x.rev_cb_hits))), m.latch.iter().filter(|x| x.ch2_ret_delta >= 1).count(), m.latch.iter().map(|x| x.tog_cross_occ).fold(0.0f32, f32::max), m.latch.iter().map(|x| x.wrong_goal_max).fold(0.0f32, f32::max)) },
        GateRow { id: "S60_transient_pulse_and_relay".into(), pass: pr_ok >= 11, detail: format!("{pr_ok}/12 | pulse: d3={:.3} vs d1={:.3} | passive_relay: d3={:.3} vs d1={:.3}", mean(m.pulse.iter().map(|x| x.pulse_d3)), mean(m.pulse.iter().map(|x| x.pulse_d1)), mean(m.pulse.iter().map(|x| x.relay_d3)), mean(m.pulse.iter().map(|x| x.relay_d1))) },
        GateRow { id: "S60_cut_reroute_and_effort".into(), pass: ca_ok >= 11 && cb_ok >= 11 && m_nc >= m_nnc + 0.05, detail: format!("cut={ca_ok}/12 (pre_c1={:.3}->post_c3={:.3}, g1={:.3}) | eff={cb_ok}/12 (cheap={:.3}, net={m_nc:.3} vs {m_nnc:.3} [{:+.3}], dbl_eff={:.4})", mean(m.cut_eff.iter().map(|x| x.pre_c1_rate)), mean(m.cut_eff.iter().map(|x| x.post_c3_rate)), mean(m.cut_eff.iter().map(|x| f64::from(x.cut_g1_post))), mean(m.cut_eff.iter().map(|x| x.cheap_share)), m_nc - m_nnc, mean(m.cut_eff.iter().map(|x| x.post_dbl_eff))) },
        GateRow { id: "S60_null_and_random_utility".into(), pass: nu_z == 12 && nu_p == 12 && nu_pm == 12, detail: format!("zero={nu_z}/12 (g_mx={:.4}, s_mx={:.4}, prop={}) | rand+={nu_p}/12 (mx={:.4}) | rand+-={nu_pm}/12 (mx={:.4})", m.null_u.iter().map(|x| x.zero_goal_mx).fold(0.0f32, f32::max), m.null_u.iter().map(|x| x.zero_stream_mx).fold(0.0f32, f32::max), m.null_u.iter().map(|x| x.zero_plan_prop).sum::<u64>(), m.null_u.iter().map(|x| x.rand_pos_goal_mx).fold(0.0f32, f32::max), m.null_u.iter().map(|x| x.rand_pm_goal_mx).fold(0.0f32, f32::max)) },
        GateRow { id: "S60_ro_ckpt_and_s53_compat".into(), pass: ro_ok == 12 && s53_ok >= 11, detail: format!("ro_ckpt={ro_ok}/12 (9 zones + 6 learners) | s53_compat={s53_ok}/12 (c1={:.2} c2={:.2} c4_2h={:.2} der={:.4} tog={:.4} wrong={:.4})", mean(m.ro_compat.iter().map(|x| f64::from(x.c1_xor))), mean(m.ro_compat.iter().map(|x| f64::from(x.c2_eq))), mean(m.ro_compat.iter().map(|x| x.c4_n10_2h)), m.ro_compat.iter().map(|x| x.c5_der_occ).fold(0.0f32, f32::max), m.ro_compat.iter().map(|x| x.c6_tog_occ).fold(0.0f32, f32::max), m.ro_compat.iter().map(|x| x.wrong_mx).fold(0.0f32, f32::max)) },
        GateRow { id: "S60_core_regression".into(), pass: nb_ok == 12 && cr_ok >= 10 && wbt >= 0.45 && wbt >= wbf - 0.05, detail: format!("no_body={nb_ok}/12 (mx={:.4}), cross={cr_ok}/12 ({:.4}), arcade_wb tool=true:{wbt:.4} vs tool=false:{wbf:.4} (max_abs_diff={max_diff:.6})", m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max), mean(m.cross.iter().map(|x| x.true_self_frac))) },
    ]
}

fn fmt_probes(m: &ModeStage60) -> Vec<String> {
    vec![
        format!("S60_horizon_5step_wall_probe: d3_rate={:.3} (zero_state_none={}/12) vs d5_rate={:.3} (ExpectedWall: depth=3 cannot bridge 5-step gap from origin)", mean(m.walls.iter().map(|x| x.h5_d3_rate)), m.walls.iter().filter(|x| x.h5_d3_zero_none).count(), mean(m.walls.iter().map(|x| x.h5_d5_rate))),
        format!("S60_3way_precond_wall_probe: and3_brier_min={:.4}, xor3_max_auth={:.4} (ExpectedWall: simultaneous 2-key state x state x action needs Stage 6.2 sparse recruitment)", mean(m.walls.iter().map(|x| f64::from(x.and3_brier_min))), m.walls.iter().map(|x| x.xor3_max_auth).fold(0.0f32, f32::max)),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage60 {
    ModeStage60 {
        mode: label.into(),
        latch: pmap(&SEEDS, th, |&s| run_latch_reval(s, mode)),
        pulse: pmap(&SEEDS, th, |&s| run_pulse_relay(s, mode)),
        cut_eff: pmap(&SEEDS, th, |&s| run_cut_effort(s, mode)),
        null_u: pmap(&SEEDS, th, |&s| run_null_util(s, mode)),
        ro_compat: pmap(&SEEDS, th, |&s| run_ro_compat(s, mode)),
        walls: pmap(&SEEDS, th, |&s| run_walls(s, mode)),
        no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)),
        cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)),
        arcade_wb: pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false)),
        arcade_wb_notool: pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode)),
    }
}

pub fn run_stage60(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![bench_plan_tp(Mode::SpikingBinary, "SpikingBinary"), bench_plan_tp(Mode::SparseScalar, "SparseScalar")];
    let report = Stage60Report {
        prereg_version: "stage6-0-v2-frozen-ae9da71", prereg_commit: "ae9da71",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 6.0 v2 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<31} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<31} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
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
