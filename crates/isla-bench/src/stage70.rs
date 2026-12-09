//! Stage 7 v2 frozen confirmatory benchmarks on fresh unseen seeds `7940..=7951` (prereg `04dc36a`):
//! 1. `S70_deep_6step_causal_chain_vs_flat_wall`: 6-step latch chain (`SUBGOAL` vs `FLAT_D3` vs `NO_PLANNER`).
//! 2. `S70_conjunctive_and_diamond_strategy_composition`: 6-step 2-branch AND-diamond via 3-way `RecruitSSA` (`SUBGOAL` vs `FLAT_D3` vs `NO_RECRUIT`).
//! 3. `S70_zeroshot_goal_transfer_reroute_and_cost`: utility-flip transfer, mid-chain CUSUM break re-routing (2->5 steps), and cost-sensitive route choice.
//! 4. `S70_multimodal_2d_stream_subgoal_composition`: embodied 4x4 2D body + 4-step abstract chain via `bridge_2d_to_stream` (`use_2d_planner = false`).
//! 5. `S70_ro_ckpt_ed_parity_and_core_regression`: ED parity, RO/ckpt, `no_body` (`444/444`), Pong parity, and 2 ExpectedWall probes.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, GateRow, TpRow, pmap, run_arcade_cfg};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [7940, 7941, 7942, 7943, 7944, 7945, 7946, 7947, 7948, 7949, 7950, 7951];
const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
#[inline] fn nu(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn mdir(k: u16, rot: u16) -> (i32, i32) { match (k + rot) % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) } }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn mk_stream_agent(ch: u16, seed: u64, mode: Mode, recruit: bool, subgoal: bool, flat: bool, cost: bool, ed: bool) -> Agent {
    let mut c = CoreConfig::new(4, 4, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.stream_channels = ch; c.stream_max_lag = 2;
    c.use_stream_conj = false; c.use_stream_cross = true; c.use_stream_recruit = recruit;
    c.use_stream_planner = flat; c.use_subgoal_planner = subgoal; c.use_cost_gate = cost; c.use_event_driven = ed;
    Agent::new(c).unwrap()
}

// ---------- 1. Deep 6-step causal chain vs flat depth-3 wall ----------
#[derive(Clone, Serialize)]
pub struct Chain6Seed {
    pub seed: u64, pub rewards_sub: u64, pub rewards_flat: u64, pub rewards_rand: u64,
    pub planned_steps_init: f32, pub subgoal_chain_len: usize, pub noise_auth: f32, pub plan_us: f64,
    pub wall_zero_u_plans: u64,
}

fn step_chain6(s: &mut [u8; 8], a: u16, sh: u16, rng: &mut u64) -> f32 {
    let (k0, k1, k2, k3) = (sh, (sh + 1) % 4, (sh + 2) % 4, (sh + 3) % 4);
    let fire = s[4] == 1 && a == k1;
    let mut ns = *s;
    if fire { ns[0] = 0; ns[1] = 0; ns[2] = 0; ns[3] = 0; ns[4] = 0; ns[5] = 1; }
    else {
        ns[5] = 0;
        if a == k0 { ns[0] = 1; }
        if s[0] == 1 && a == k1 { ns[1] = 1; }
        if s[1] == 1 && a == k2 { ns[2] = 1; }
        if s[2] == 1 && a == k3 { ns[3] = 1; }
        if s[3] == 1 && a == k0 { ns[4] = 1; }
    }
    ns[6] = (nu(rng) & 1) as u8; ns[7] = (nu(rng) & 1) as u8;
    *s = ns;
    if fire { 1.0 } else { 0.0 }
}

fn run_chain6(seed: u64, mode: Mode) -> Chain6Seed {
    let sh = (seed % 4) as u16;
    let (mut ag_sub, mut ag_flat, mut ag_zero) = (
        mk_stream_agent(8, seed + 0x7001, mode, false, true, true, true, true),
        mk_stream_agent(8, seed + 0x7001, mode, false, false, true, true, true),
        mk_stream_agent(8, seed + 0x7001, mode, false, true, true, true, true),
    );
    let (mut s, mut r) = ([0u8; 8], seed ^ 0x7001);
    ag_sub.reconnect_multimodal(None, Some(&s)).unwrap();
    ag_flat.reconnect_multimodal(None, Some(&s)).unwrap();
    ag_zero.reconnect_multimodal(None, Some(&s)).unwrap();
    let (mut pa, mut u) = (None, 0.0f32);
    for _ in 0..2_400usize {
        let inp = StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 };
        let _ = ag_sub.step_multimodal(inp, Some(&s), true).unwrap();
        let _ = ag_flat.step_multimodal(inp, Some(&s), true).unwrap();
        let _ = ag_zero.step_multimodal(StepInput { frame: None, prev_action: pa, utility: 0.0, effort: 0.01 }, Some(&s), true).unwrap();
        let a = (nu(&mut r) % 4) as u16;
        u = step_chain6(&mut s, a, sh, &mut r); pa = Some(a);
    }
    let wall_zero_u_plans = u64::from(ag_zero.query_subgoal_plan().is_some());
    let (st, xc) = (ag_sub.stream().unwrap(), ag_sub.stream_cross().unwrap());
    let noise_auth = [6usize, 7].into_iter().map(|c| st.max_authority(c).max(xc.max_authority(c))).fold(0.0f32, f32::max);
    let z = [0u8; 8];
    ag_sub.reconnect_multimodal(None, Some(&z)).unwrap();
    ag_flat.reconnect_multimodal(None, Some(&z)).unwrap();
    let t0 = Instant::now();
    let mut plan = None;
    for _ in 0..100 { plan = ag_sub.query_subgoal_plan(); }
    let plan_us = 1e6 * t0.elapsed().as_secs_f64() / 100.0;
    let (planned_steps_init, subgoal_chain_len) = plan.map_or((0.0, 0), |p| (p.planned_steps, p.subgoal_chain.len()));
    let eval = |ag: Option<&mut Agent>, salt: u64| -> u64 {
        let (mut s, mut r, mut pa, mut u, mut rew) = ([0u8; 8], seed ^ salt, None, 0.0f32, 0u64);
        let mut ag = ag;
        if let Some(a) = ag.as_mut() { a.reconnect_multimodal(None, Some(&s)).unwrap(); }
        for _ in 0..180usize {
            let act = if let Some(a) = ag.as_mut() { a.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0 } else { (nu(&mut r) % 4) as u16 };
            u = step_chain6(&mut s, act, sh, &mut r); if u > 0.0 { rew += 1; } pa = Some(act);
        }
        rew
    };
    let rewards_sub = eval(Some(&mut ag_sub), 0x7011);
    let rewards_flat = eval(Some(&mut ag_flat), 0x7011);
    let rewards_rand = eval(None, 0x7011);
    Chain6Seed { seed, rewards_sub, rewards_flat, rewards_rand, planned_steps_init, subgoal_chain_len, noise_auth, plan_us, wall_zero_u_plans }
}

// ---------- 2. 6-step conjunctive AND-diamond strategy composition ----------
#[derive(Clone, Serialize)]
pub struct Diamond6Seed {
    pub seed: u64, pub rewards_sub: u64, pub rewards_flat: u64, pub rewards_norec: u64,
    pub subgoal_chain_len: usize, pub c4_ssa_auth: f32,
}

fn step_diamond6(s: &mut [u8; 8], a: u16, sh: u16, rng: &mut u64) -> f32 {
    let (k0, k1, k2, k3) = (sh, (sh + 1) % 4, (sh + 2) % 4, (sh + 3) % 4);
    let fire = s[4] == 1 && a == k1;
    let mut ns = *s;
    if fire { ns[0] = 0; ns[1] = 0; ns[2] = 0; ns[3] = 0; ns[4] = 0; ns[5] = 1; }
    else {
        ns[5] = 0;
        ns[4] = u8::from(s[1] == 1 && s[3] == 1 && a == k0);
        if a == k0 { ns[0] = 1; }
        if s[0] == 1 && a == k1 { ns[1] = 1; }
        if a == k2 { ns[2] = 1; }
        if s[2] == 1 && a == k3 { ns[3] = 1; }
    }
    ns[6] = (nu(rng) & 1) as u8; ns[7] = (nu(rng) & 1) as u8;
    *s = ns;
    if fire { 1.0 } else { 0.0 }
}

fn run_diamond6(seed: u64, mode: Mode) -> Diamond6Seed {
    let sh = (seed % 4) as u16;
    let (mut ag_sub, mut ag_flat, mut ag_norec) = (
        mk_stream_agent(8, seed + 0x7002, mode, true, true, true, true, true),
        mk_stream_agent(8, seed + 0x7002, mode, true, false, true, true, true),
        mk_stream_agent(8, seed + 0x7002, mode, false, true, true, true, true),
    );
    let (mut s, mut r, mut pa, mut u) = ([0u8; 8], seed ^ 0x7002, None, 0.0f32);
    ag_sub.reconnect_multimodal(None, Some(&s)).unwrap();
    ag_flat.reconnect_multimodal(None, Some(&s)).unwrap();
    ag_norec.reconnect_multimodal(None, Some(&s)).unwrap();
    for _ in 0..3_200usize {
        let inp = StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 };
        let _ = ag_sub.step_multimodal(inp, Some(&s), true).unwrap();
        let _ = ag_flat.step_multimodal(inp, Some(&s), true).unwrap();
        let _ = ag_norec.step_multimodal(inp, Some(&s), true).unwrap();
        let a = (nu(&mut r) % 4) as u16;
        u = step_diamond6(&mut s, a, sh, &mut r); pa = Some(a);
    }
    let c4_ssa_auth = ag_sub.stream_recruit().unwrap().max_authority(4);
    let z = [0u8; 8]; ag_sub.reconnect_multimodal(None, Some(&z)).unwrap();
    let subgoal_chain_len = ag_sub.query_subgoal_plan().map_or(0, |p| p.subgoal_chain.len());
    let eval = |ag: &mut Agent| -> u64 {
        let (mut s, mut r, mut pa, mut u, mut rew) = ([0u8; 8], seed ^ 0x7022, None, 0.0f32, 0u64);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..180usize {
            let act = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_diamond6(&mut s, act, sh, &mut r); if u > 0.0 { rew += 1; } pa = Some(act);
        }
        rew
    };
    Diamond6Seed { seed, rewards_sub: eval(&mut ag_sub), rewards_flat: eval(&mut ag_flat), rewards_norec: eval(&mut ag_norec), subgoal_chain_len, c4_ssa_auth }
}

// ---------- 3. Zero-shot goal transfer + mid-chain break re-route + cost-sensitive route ----------
#[derive(Clone, Serialize)]
pub struct Adapt3Seed {
    pub seed: u64, pub tx_sub: u64, pub tx_haz: u64, pub pre_route_b_auth: f32,
    pub p1_main_frac: f64, pub p2_backup_sub: u64, pub p2_backup_flat: u64,
    pub net_cost_on: f64, pub net_cost_off: f64,
}

fn run_adapt3(seed: u64, mode: Mode) -> Adapt3Seed {
    let sh = (seed % 4) as u16;
    let (k0, k1, k2, k3) = (sh, (sh + 1) % 4, (sh + 2) % 4, (sh + 3) % 4);
    // Part A: Zero-shot goal transfer (disjoint action keys: Route A k0->k1->k0, latent Route B k2->k3->k2; then flip c2->-1, c5->+1).
    let step_ab = |s: &mut [u8; 6], a: u16, flipped: bool| -> f32 {
        let (fa, fb) = (s[1] == 1 && a == k0, s[4] == 1 && a == k2);
        let mut ns = *s;
        if fa { ns[0] = 0; ns[1] = 0; ns[2] = 1; } else { ns[2] = 0; if a == k0 { ns[0] = 1; } if s[0] == 1 && a == k1 { ns[1] = 1; } }
        if fb { ns[3] = 0; ns[4] = 0; ns[5] = 1; } else { ns[5] = 0; if a == k2 { ns[3] = 1; } if s[3] == 1 && a == k3 { ns[4] = 1; } }
        *s = ns;
        if !flipped { if fa { 1.0 } else { 0.0 } } else { (if fb { 1.0 } else { 0.0 }) + (if fa { -1.0 } else { 0.0 }) }
    };
    let mut ag_tx = mk_stream_agent(6, seed + 0x7031, mode, false, true, true, true, true);
    let (mut s6, mut r, mut pa, mut u) = ([0u8; 6], seed ^ 0x7031, None, 0.0f32);
    ag_tx.reconnect_multimodal(None, Some(&s6)).unwrap();
    for _ in 0..1_800usize { let _ = ag_tx.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s6), true).unwrap(); let a = (nu(&mut r) % 4) as u16; u = step_ab(&mut s6, a, false); pa = Some(a); }
    let pre_route_b_auth = ag_tx.stream_cross().unwrap().max_authority(5);
    for t in 0..420usize {
        let ag_a = ag_tx.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s6), true).unwrap().0;
        let a = if t % 2 == 0 { (nu(&mut r) % 4) as u16 } else { ag_a };
        u = step_ab(&mut s6, a, true); pa = Some(a);
    }
    let (mut tx_sub, mut tx_haz) = (0u64, 0u64);
    s6 = [0; 6]; ag_tx.reconnect_multimodal(None, Some(&s6)).unwrap(); pa = None; u = 0.0;
    for _ in 0..120usize {
        let a = ag_tx.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s6), false).unwrap().0;
        u = step_ab(&mut s6, a, true); if s6[5] == 1 { tx_sub += 1; } if s6[2] == 1 { tx_haz += 1; } pa = Some(a);
    }

    // Part B: Live mid-chain break re-route (2-step main c0->c1 vs 6-step backup c2..c7).
    let step_rr = |s: &mut [u8; 8], a: u16, broken: bool| -> f32 {
        let (fa, fb) = (!broken && s[0] == 1 && a == k1, s[6] == 1 && a == k2);
        let mut ns = *s;
        if fa { ns[0] = 0; ns[1] = 1; } else { ns[1] = 0; if a == k0 { ns[0] = 1; } }
        if fb { ns[2] = 0; ns[3] = 0; ns[4] = 0; ns[5] = 0; ns[6] = 0; ns[7] = 1; }
        else { ns[7] = 0; if a == k2 { ns[2] = 1; } if s[2] == 1 && a == k3 { ns[3] = 1; } if s[3] == 1 && a == k0 { ns[4] = 1; } if s[4] == 1 && a == k2 { ns[5] = 1; } if s[5] == 1 && a == k3 { ns[6] = 1; } }
        *s = ns;
        if fa || fb { 1.0 } else { 0.0 }
    };
    let (mut ag_rs, mut ag_rf) = (mk_stream_agent(8, seed + 0x7032, mode, false, true, true, true, true), mk_stream_agent(8, seed + 0x7032, mode, false, false, true, true, true));
    let (mut s8, mut pa, mut u) = ([0u8; 8], None, 0.0f32);
    ag_rs.reconnect_multimodal(None, Some(&s8)).unwrap(); ag_rf.reconnect_multimodal(None, Some(&s8)).unwrap();
    for _ in 0..2_400usize {
        let inp = StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 };
        let _ = ag_rs.step_multimodal(inp, Some(&s8), true).unwrap(); let _ = ag_rf.step_multimodal(inp, Some(&s8), true).unwrap();
        let a = (nu(&mut r) % 4) as u16; u = step_rr(&mut s8, a, false); pa = Some(a);
    }
    let (mut m1, mut b1) = (0u64, 0u64); s8 = [0; 8]; ag_rs.reconnect_multimodal(None, Some(&s8)).unwrap(); pa = None; u = 0.0;
    for _ in 0..80usize { let a = ag_rs.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s8), false).unwrap().0; u = step_rr(&mut s8, a, false); if s8[1] == 1 { m1 += 1; } if s8[7] == 1 { b1 += 1; } pa = Some(a); }
    let p1_main_frac = if m1 + b1 == 0 { 0.0 } else { m1 as f64 / (m1 + b1) as f64 };
    // Break main Route A online and let both agents experience live failure (CUSUM retraction).
    let run_break = |ag: &mut Agent| -> u64 {
        let (mut s, mut pa, mut u) = ([0u8; 8], None, 0.0f32); ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..240usize { let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0; u = step_rr(&mut s, a, true); pa = Some(a); }
        let mut rew = 0u64; s = [0; 8]; ag.reconnect_multimodal(None, Some(&s)).unwrap(); pa = None; u = 0.0;
        for _ in 0..180usize { let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0; u = step_rr(&mut s, a, true); if s[7] == 1 { rew += 1; } pa = Some(a); }
        rew
    };
    let (p2_backup_sub, p2_backup_flat) = (run_break(&mut ag_rs), run_break(&mut ag_rf));

    // Part C: Cost-sensitive route choice (2-step high effort 0.40 vs 3-step low effort 0.01).
    let step_cost = |s: &mut [u8; 5], a: u16| -> (f32, f32) {
        let (fa, fb) = (s[0] == 1 && a == k1, s[3] == 1 && a == k2);
        let mut ns = *s;
        if fa { ns[0] = 0; ns[1] = 1; } else { ns[1] = 0; if a == k0 { ns[0] = 1; } }
        if fb { ns[2] = 0; ns[3] = 0; ns[4] = 1; } else { ns[4] = 0; if a == k2 { ns[2] = 1; } if s[2] == 1 && a == k3 { ns[3] = 1; } }
        *s = ns;
        (if fa || fb { 1.0 } else { 0.0 }, if a == k0 || a == k1 { 0.40 } else { 0.01 })
    };
    let (mut ag_con, mut ag_coff) = (mk_stream_agent(5, seed + 0x7033, mode, false, true, true, true, true), mk_stream_agent(5, seed + 0x7033, mode, false, true, true, false, true));
    let (mut s5, mut pa, mut u, mut e) = ([0u8; 5], None, 0.0f32, 0.0f32);
    ag_con.reconnect_multimodal(None, Some(&s5)).unwrap(); ag_coff.reconnect_multimodal(None, Some(&s5)).unwrap();
    for _ in 0..1_600usize {
        let inp = StepInput { frame: None, prev_action: pa, utility: u, effort: e };
        let _ = ag_con.step_multimodal(inp, Some(&s5), true).unwrap(); let _ = ag_coff.step_multimodal(inp, Some(&s5), true).unwrap();
        let a = (nu(&mut r) % 4) as u16; let (nu_v, ne_v) = step_cost(&mut s5, a); u = nu_v; e = ne_v; pa = Some(a);
    }
    let eval_net = |ag: &mut Agent| -> f64 {
        let (mut s, mut pa, mut u, mut e, mut net) = ([0u8; 5], None, 0.0f32, 0.0f32, 0.0f64); ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..120usize { let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: e }, Some(&s), false).unwrap().0; let (nv, ne) = step_cost(&mut s, a); net += f64::from(nv - ne); u = nv; e = ne; pa = Some(a); }
        net
    };
    Adapt3Seed { seed, tx_sub, tx_haz, pre_route_b_auth, p1_main_frac, p2_backup_sub, p2_backup_flat, net_cost_on: eval_net(&mut ag_con), net_cost_off: eval_net(&mut ag_coff) }
}

// ---------- 4. Cross-modal 2D embodied body + 4-step abstract chain (Planner2D OFF!) ----------
#[derive(Clone, Serialize)]
pub struct MultiModal2dSeed {
    pub seed: u64, pub rewards_full: u64, pub rewards_nobridge: u64, pub rewards_nosub: u64, pub body_auth: f32,
}

fn run_multimodal_2d(seed: u64, mode: Mode) -> MultiModal2dSeed {
    let rot = (seed % 2) as u16;
    let (a_up, a_right, a_down) = ((4 - rot) % 4, (5 - rot) % 4, (6 - rot) % 4);
    let mk = |bridge: bool, sub: bool| -> Agent {
        let mut c = CoreConfig::new(4, 4, 4, seed + 0x7004);
        c.base_hold = 1; c.graph_mode = mode; c.use_2d_planner = false; c.use_event_driven = true;
        c.stream_channels = 4; c.stream_max_lag = 2; c.use_stream_conj = false; c.use_stream_cross = true;
        c.use_stream_planner = true; c.use_subgoal_planner = sub; c.bridge_2d_to_stream = bridge;
        Agent::new(c).unwrap()
    };
    let step_env = |bx: &mut i32, by: &mut i32, s: &mut [u8; 4], a: u16| -> f32 {
        let in_r = *bx >= 2;
        let fire = s[2] == 1 && a == a_up;
        let mut ns = *s;
        if fire { ns = [0, 0, 0, 1]; *bx = 0; *by = 1; }
        else {
            ns[3] = 0;
            if in_r && a == a_up { ns[0] = 1; }
            if s[0] == 1 && a == a_down { ns[1] = 1; }
            if s[1] == 1 && a == a_right { ns[2] = 1; }
            let (dx, dy) = mdir(a, rot); *bx = (*bx + dx).clamp(0, 3); *by = (*by + dy).clamp(0, 3);
        }
        *s = ns;
        if fire { 1.0 } else { 0.0 }
    };
    let (mut af, mut anb, mut ans) = (mk(true, true), mk(false, true), mk(true, false));
    let (mut bx, mut by, mut s, mut buf, mut r, mut pa, mut u) = (0i32, 1i32, [0u8; 4], vec![0u8; 16], seed ^ 0x7004, None, 0.0f32);
    buf[(by * 4 + bx) as usize] = 1;
    let fr0 = SensoryInput::new(4, 4, &buf);
    af.reconnect_multimodal(Some(fr0), Some(&s)).unwrap(); anb.reconnect_multimodal(Some(fr0), Some(&s)).unwrap(); ans.reconnect_multimodal(Some(fr0), Some(&s)).unwrap();
    for _ in 0..2_400usize {
        buf.fill(0); buf[(by * 4 + bx) as usize] = 1;
        let inp = StepInput { frame: Some(SensoryInput::new(4, 4, &buf)), prev_action: pa, utility: u, effort: 0.01 };
        let _ = af.step_multimodal(inp, Some(&s), true).unwrap();
        let _ = anb.step_multimodal(inp, Some(&s), true).unwrap();
        let _ = ans.step_multimodal(inp, Some(&s), true).unwrap();
        let a = (nu(&mut r) % 4) as u16; u = step_env(&mut bx, &mut by, &mut s, a); pa = Some(a);
    }
    let body_auth = af.agency().local_gate.authority();
    let eval = |ag: &mut Agent| -> u64 {
        let (mut bx, mut by, mut s, mut buf, mut pa, mut u, mut rew) = (0i32, 1i32, [0u8; 4], vec![0u8; 16], None, 0.0f32, 0u64);
        buf[(by * 4 + bx) as usize] = 1; ag.reconnect_multimodal(Some(SensoryInput::new(4, 4, &buf)), Some(&s)).unwrap();
        for _ in 0..200usize {
            buf.fill(0); buf[(by * 4 + bx) as usize] = 1;
            let a = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(4, 4, &buf)), prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_env(&mut bx, &mut by, &mut s, a); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        rew
    };
    MultiModal2dSeed { seed, rewards_full: eval(&mut af), rewards_nobridge: eval(&mut anb), rewards_nosub: eval(&mut ans), body_auth }
}

// ---------- 5. ED Parity, RO/Ckpt, NoBody, Pong, Noise ExpectedWall ----------
#[derive(Clone, Serialize)] pub struct EdParity70Seed { pub seed: u64, pub action_diffs: usize }
#[derive(Clone, Serialize)] pub struct RoCkpt70Seed { pub seed: u64, pub ok: bool, pub detail: String }
#[derive(Clone, Serialize)] pub struct NoBody70Seed { pub seed: u64, pub max_auth: f32, pub false_plans: u64 }
#[derive(Clone, Serialize)] pub struct NoiseWall70Seed { pub seed: u64, pub false_plans: u64 }

fn run_ed_parity70(seed: u64, mode: Mode) -> EdParity70Seed {
    let sh = (seed % 4) as u16;
    let sim = |ed: bool| -> Vec<u16> {
        let mut ag = mk_stream_agent(8, seed + 0x7050, mode, false, true, true, true, ed);
        let (mut s, mut r, mut pa, mut u, mut acts) = ([0u8; 8], seed ^ 0x7050, None, 0.0f32, Vec::with_capacity(2_000));
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for t in 0..2_000usize {
            let a_ag = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0;
            acts.push(a_ag);
            let a = if t < 1_400 { (nu(&mut r) % 4) as u16 } else { a_ag };
            u = step_chain6(&mut s, a, sh, &mut r); pa = Some(a);
        }
        acts
    };
    let (a0, a1) = (sim(false), sim(true));
    EdParity70Seed { seed, action_diffs: a0.iter().zip(&a1).filter(|(x, y)| x != y).count() }
}

fn run_ro_ckpt70(seed: u64, mode: Mode) -> RoCkpt70Seed {
    let mut cfg = CoreConfig::full_player(16, 10, 4, seed + 0x7051);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = 4; cfg.stream_max_lag = 5;
    cfg.use_stream_conj = true; cfg.use_stream_cross = true; cfg.use_stream_recruit = true; cfg.use_stream_planner = true; cfg.use_subgoal_planner = true; cfg.bridge_2d_to_stream = true;
    let mut a = Agent::new(cfg).unwrap();
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0]), true).is_ok()
        || a.query_plan_2d(SensoryInput::new(15, 10, &b[..150])).is_ok()
        || a.save_bytes().unwrap() != s0 { return RoCkpt70Seed { seed, ok: false, detail: "invalid mutated".into() }; }
    for t in 0..10u8 { b.fill(0); b[82 + usize::from(t & 1)] = 1; b[88] = 1; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: f32::from(t == 5), effort: 0.1 }, Some(&[t & 1, 0, 1, 0]), true).unwrap(); }
    let pl = a.planner2d().unwrap();
    if (a.agency().action_updates, a.agency().body_slots_len() as u64, a.tool().action_updates(), pl.tool_updates(), pl.unlock_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates(), a.stream_recruit().unwrap().action_updates(), a.stream_goal().unwrap().action_updates()) != (0, 0, 0, 0, 0, 0, 0, 0, 0, 0) {
        return RoCkpt70Seed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    for t in 0..120usize { b.fill(0); b[80 + (t % 12)] = 1; b[34] = 1; b[35] = 1; let o = [u8::from(t & 1 == 0), u8::from((t * 3) & 1 == 0), u8::from((t * 7) % 3 == 0), 0]; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: f32::from(o[2]), effort: 0.02 }, Some(&o), true).unwrap(); }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let _ = (a.query_plan_2d(SensoryInput::new(16, 10, &b)).unwrap(), a.query_plan_stream(3).unwrap(), a.query_subgoal_plan(), a.query_episode(&a.current_episode_key(&patch)), a.query_cortical_val(&patch));
    for c in 0..4u16 { let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap()); }
    if a.save_bytes().unwrap() != snap { return RoCkpt70Seed { seed, ok: false, detail: "query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        b.fill(0); b[80 + ((t + 5) % 13)] = 1; b[34] = 1; let sv = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 5 == 0), 0];
        if t == 22 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); continue; }
        let (fr, so) = match t { 6..=8 => (None, Some(&sv[..])), 12..=14 => (Some(SensoryInput::new(16, 10, &b)), None), 18 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&sv[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 19 && t != 23).then_some((t % 4) as u16), utility: f32::from(sv[0]), effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { return RoCkpt70Seed { seed, ok: false, detail: format!("diverged at t={t}") }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt70Seed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkpt70Seed { seed, ok: true, detail: "ok".into() }
}

fn run_nobody70(seed: u64, mode: Mode) -> NoBody70Seed {
    let mut c = CoreConfig::full_player(16, 9, 4, seed + 0x7052); c.base_hold = 1; c.graph_mode = mode; c.use_subgoal_planner = true;
    let mut ag = Agent::new(c).unwrap();
    let (mut r, mut bx, mut by, mut b, mut pa, mut mx) = (seed ^ 0x7052, 3i32, 4i32, vec![0u8; 144], None, 0.0f32);
    for t in 0..600usize {
        b.fill(0); b[(by * 16 + bx) as usize] = 1;
        let fr = SensoryInput::new(16, 9, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        mx = mx.max(ag.agency().local_gate.authority());
        let (dx, dy) = CARD4[(nu(&mut r) % 4) as usize]; bx = (bx + dx).clamp(0, 15); by = (by + dy).clamp(0, 8); pa = Some(a);
    }
    NoBody70Seed { seed, max_auth: mx, false_plans: u64::from(ag.query_subgoal_plan().is_some()) }
}

fn run_noise_wall70(seed: u64, mode: Mode) -> NoiseWall70Seed {
    let mut ag = mk_stream_agent(8, seed + 0x709e, mode, true, true, true, true, true);
    let (mut r, mut o, mut pa, mut false_plans) = (seed ^ 0x709e, [0u8; 8], None, 0u64);
    ag.reconnect_multimodal(None, Some(&o)).unwrap();
    for t in 0..800usize {
        for b in &mut o { *b = (nu(&mut r) & 1) as u8; }
        let u = if nu(&mut r) % 8 == 0 { 1.0 } else { 0.0 };
        let _ = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&o), true).unwrap();
        if t >= 200 && ag.query_subgoal_plan().is_some() { false_plans += 1; }
        pa = Some((nu(&mut r) % 4) as u16);
    }
    NoiseWall70Seed { seed, false_plans }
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

#[derive(Serialize)]
struct ModeStage70 {
    mode: String, chain6: Vec<Chain6Seed>, diamond6: Vec<Diamond6Seed>, adapt3: Vec<Adapt3Seed>,
    multimodal_2d: Vec<MultiModal2dSeed>, ed_parity: Vec<EdParity70Seed>, ro: Vec<RoCkpt70Seed>,
    no_body: Vec<NoBody70Seed>, noise_wall: Vec<NoiseWall70Seed>, arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64>,
    plan_single_core_us: f64,
}
#[derive(Serialize)]
struct Stage70Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage70, sparse_scalar_ref: ModeStage70, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage70) -> Vec<GateRow> {
    let c6_ok = m.chain6.iter().filter(|x| x.rewards_sub >= 18 && x.rewards_sub >= x.rewards_flat * 2 && x.rewards_sub >= x.rewards_rand * 2 && x.planned_steps_init >= 5.0 && x.subgoal_chain_len >= 5 && x.noise_auth <= 0.10).count();
    let (ms, mf, mr, mpu) = (mean(m.chain6.iter().map(|x| x.rewards_sub as f64)), mean(m.chain6.iter().map(|x| x.rewards_flat as f64)), mean(m.chain6.iter().map(|x| x.rewards_rand as f64)), mean(m.chain6.iter().map(|x| x.plan_us)));
    let g1 = c6_ok >= 10 && ms >= 22.0 && ms >= mf * 2.5 && mpu <= 40.0;

    let d6_ok = m.diamond6.iter().filter(|x| x.rewards_sub >= 15 && x.rewards_sub >= x.rewards_flat * 2 && x.rewards_sub > x.rewards_norec * 2 && x.subgoal_chain_len >= 5).count();
    let (ds, df, dnr, da) = (mean(m.diamond6.iter().map(|x| x.rewards_sub as f64)), mean(m.diamond6.iter().map(|x| x.rewards_flat as f64)), mean(m.diamond6.iter().map(|x| x.rewards_norec as f64)), mean(m.diamond6.iter().map(|x| f64::from(x.c4_ssa_auth))));
    let g2 = d6_ok >= 10 && ds >= 20.0 && ds >= df * 2.5 && ds >= dnr * 3.0;

    let a3_ok = m.adapt3.iter().filter(|x| x.tx_sub >= 24 && x.tx_haz <= 2 && x.p1_main_frac >= 0.80 && x.p2_backup_sub >= 14 && x.p2_backup_sub >= x.p2_backup_flat * 2 && x.net_cost_on > x.net_cost_off + 2.0).count();
    let (mtx, mhz, mp1, mb2, mb2f, mcon, mcoff) = (mean(m.adapt3.iter().map(|x| x.tx_sub as f64)), mean(m.adapt3.iter().map(|x| x.tx_haz as f64)), mean(m.adapt3.iter().map(|x| x.p1_main_frac)), mean(m.adapt3.iter().map(|x| x.p2_backup_sub as f64)), mean(m.adapt3.iter().map(|x| x.p2_backup_flat as f64)), mean(m.adapt3.iter().map(|x| x.net_cost_on)), mean(m.adapt3.iter().map(|x| x.net_cost_off)));
    let g3 = a3_ok >= 10 && mtx >= 28.0 && mb2 >= 18.0 && mcon >= mcoff + 4.0;

    let mm_ok = m.multimodal_2d.iter().filter(|x| x.rewards_full >= 15 && x.rewards_full >= x.rewards_nobridge * 2 && x.rewards_full >= x.rewards_nosub * 2 && x.body_auth >= 0.70).count();
    let (mmf, mmnb, mmns, mba) = (mean(m.multimodal_2d.iter().map(|x| x.rewards_full as f64)), mean(m.multimodal_2d.iter().map(|x| x.rewards_nobridge as f64)), mean(m.multimodal_2d.iter().map(|x| x.rewards_nosub as f64)), mean(m.multimodal_2d.iter().map(|x| f64::from(x.body_auth))));
    let g4 = mm_ok >= 10 && mmf >= 20.0 && mmf >= mmnb * 2.5 && mmf >= mmns * 2.5;

    let ed_ok = m.ed_parity.iter().filter(|x| x.action_diffs == 0).count();
    let ro_ok = m.ro.iter().filter(|x| x.ok).count();
    let nb_ok = m.no_body.iter().filter(|x| x.max_auth == 0.0 && x.false_plans == 0).count();
    let (wbt, wbf) = (mean(m.arcade_wb.iter().map(|x| x.rate_2h)), mean(m.arcade_wb_notool.iter().copied()));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    let g5 = ed_ok == 12 && ro_ok == 12 && nb_ok == 12 && wbt >= 0.45 && md == 0.0;

    vec![
        GateRow { id: "S70_deep_6step_causal_chain_vs_flat_wall".into(), pass: g1, detail: format!("ok={c6_ok}/12 | sub={ms:.1} vs flat_d3={mf:.1} vs rand={mr:.1} | plan={mpu:.1} us/q | chain_len={:.1}", mean(m.chain6.iter().map(|x| x.subgoal_chain_len as f64))) },
        GateRow { id: "S70_conjunctive_and_diamond_strategy_composition".into(), pass: g2, detail: format!("ok={d6_ok}/12 | sub={ds:.1} vs flat_d3={df:.1} vs norec={dnr:.1} | c4_ssa={da:.2} | chain_len={:.1}", mean(m.diamond6.iter().map(|x| x.subgoal_chain_len as f64))) },
        GateRow { id: "S70_zeroshot_goal_transfer_reroute_and_cost".into(), pass: g3, detail: format!("ok={a3_ok}/12 | tx={mtx:.1}(haz={mhz:.1}) | p1_main={mp1:.2} -> p2_bak={mb2:.1} vs flat={mb2f:.1} | cost_net={mcon:.1} vs {mcoff:.1}") },
        GateRow { id: "S70_multimodal_2d_stream_subgoal_composition".into(), pass: g4, detail: format!("ok={mm_ok}/12 | full={mmf:.1} vs nobridge={mmnb:.1} vs nosub={mmns:.1} | body_auth={mba:.2} (Planner2D=OFF)") },
        GateRow { id: "S70_ro_ckpt_ed_parity_and_core_regression".into(), pass: g5, detail: format!("ed={ed_ok}/12 | ro={ro_ok}/12 | no_body={nb_ok}/12 (mx={:.4}) | arcade_wb={wbt:.4} vs {wbf:.4} (diff={md:.6})", m.no_body.iter().map(|x| x.max_auth).fold(0.0f32, f32::max)) },
    ]
}

fn fmt_probes(m: &ModeStage70) -> Vec<String> {
    let zu: u64 = m.chain6.iter().map(|x| x.wall_zero_u_plans).sum();
    let nw: u64 = m.noise_wall.iter().map(|x| x.false_plans).sum();
    vec![
        format!("S70_zero_utility_no_subgoal_wall: false_plans={zu}/12 (ExpectedWall: mature causal graph without utility never hallucinates goals)"),
        format!("S70_noise_stream_no_hallucinated_chain_wall: false_plans={nw} across 7200 noise queries (ExpectedWall: random noise never fabricates subgoals)"),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage70 {
    let chain6 = pmap(&SEEDS, th, |&s| run_chain6(s, mode));
    let diamond6 = pmap(&SEEDS, th, |&s| run_diamond6(s, mode));
    let adapt3 = pmap(&SEEDS, th, |&s| run_adapt3(s, mode));
    let multimodal_2d = pmap(&SEEDS, th, |&s| run_multimodal_2d(s, mode));
    let ed_parity = pmap(&SEEDS, th, |&s| run_ed_parity70(s, mode));
    let ro = pmap(&SEEDS, th, |&s| run_ro_ckpt70(s, mode));
    let no_body = pmap(&SEEDS, th, |&s| run_nobody70(s, mode));
    let noise_wall = pmap(&SEEDS, th, |&s| run_noise_wall70(s, mode));
    let arcade_wb = pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false));
    let arcade_wb_notool = pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode));
    // Measure single-core sequential 6-step subgoal planning latency after parallel work finishes.
    let plan_single_core_us = run_chain6(SEEDS[0], mode).plan_us;
    ModeStage70 { mode: label.into(), chain6, diamond6, adapt3, multimodal_2d, ed_parity, ro, no_body, noise_wall, arcade_wb, arcade_wb_notool, plan_single_core_us }
}

pub fn run_stage70(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        TpRow { mode: "SpikingBinary".into(), task: "subgoal_plan_6step_query".into(), ticks: 100, ticks_per_sec: 1e6 / sb.plan_single_core_us.max(1e-9), us_per_tick: sb.plan_single_core_us },
        TpRow { mode: "SparseScalar".into(), task: "subgoal_plan_6step_query".into(), ticks: 100, ticks_per_sec: 1e6 / ss.plan_single_core_us.max(1e-9), us_per_tick: ss.plan_single_core_us },
    ];
    let report = Stage70Report { prereg_version: "stage7-0-v2-frozen-04dc36a", prereg_commit: "04dc36a", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(), gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss), probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss), spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 7 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<48} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<48} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<26} {:>9.0} queries/s ({:.2} us/query)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
