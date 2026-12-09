//! Stage 7.1 frozen confirmatory benchmarks on fresh unseen seeds `8040..=8051` (prereg `93f6a16`):
//! 1. `S71_autonomous_6step_pulse_chain_exponential_wall`: live autonomous 6-step 1-tick pulse chain (1/4096 random wall).
//! 2. `S71_hard_and_passive_noisy_tv_immunity`: passive + hard controllable Noisy TV immunity alongside a 4-step pulse chain.
//! 3. `S71_multimodal_2d_stream_active_curiosity`: live autonomous embodied 4x4 2D + 4-step abstract chain (`Planner2D = OFF`).
//! 4. `S71_live_and_diamond_and_break_reroute`: live 6-step AND-diamond (`RecruitSSA`) + mid-chain break curiosity re-route (2 -> 6 steps).
//! 5. `S71_ed_parity_ro_ckpt_no_body_and_walls`: exact ED parity, RO/ckpt, `no_body` (`468/468`), Pong parity, and 3 ExpectedWall probes.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, GateRow, TpRow, pmap, run_arcade_cfg};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [8040, 8041, 8042, 8043, 8044, 8045, 8046, 8047, 8048, 8049, 8050, 8051];
const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
#[inline] fn nu(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn mdir(k: u16, rot: u16) -> (i32, i32) { match (k + rot) % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) } }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn mk_stream_agent(ch: u16, seed: u64, mode: Mode, recruit: bool, subgoal: bool, curiosity: bool, flat: bool, ed: bool) -> Agent {
    let mut c = CoreConfig::new(4, 4, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.stream_channels = ch; c.stream_max_lag = 2;
    c.use_stream_conj = false; c.use_stream_cross = true; c.use_stream_recruit = recruit;
    c.use_stream_planner = flat; c.use_subgoal_planner = subgoal; c.use_curiosity_planner = curiosity;
    c.use_cost_gate = true; c.use_event_driven = ed;
    Agent::new(c).unwrap()
}

// ---------- 1. Autonomous 6-step 1-tick pulse chain (1/4096 exponential wall) ----------
#[derive(Clone, Serialize)]
pub struct Pulse6Seed {
    pub seed: u64, pub rewards_cur: u64, pub rewards_rand: u64, pub rewards_flat: u64,
    pub chain_len_cur: usize, pub noise_auth: f32, pub plan_us: f64,
    pub wall_zero_u_plans: u64, pub wall_frozen_cur_delta: u64,
}

fn step_pulse6(s: &mut [u8; 8], a: u16, sh: u16, rng: &mut u64) -> f32 {
    let (k0, k1, k2, k3) = (sh, (sh + 1) % 4, (sh + 2) % 4, (sh + 3) % 4);
    let fire = s[4] == 1 && a == k1;
    let ns = [
        u8::from(a == k0), u8::from(s[0] == 1 && a == k1), u8::from(s[1] == 1 && a == k2),
        u8::from(s[2] == 1 && a == k3), u8::from(s[3] == 1 && a == k0), u8::from(fire),
        (nu(rng) & 1) as u8, (nu(rng) & 1) as u8,
    ];
    *s = ns;
    if fire { 1.0 } else { 0.0 }
}

fn run_pulse6(seed: u64, mode: Mode) -> Pulse6Seed {
    let sh = (seed % 4) as u16;
    let train = |ag: &mut Agent, zero_u: bool, salt: u64| {
        let (mut s, mut r, mut pa, mut u) = ([0u8; 8], seed ^ salt, None, 0.0f32);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..2_400usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: if zero_u { 0.0 } else { u }, effort: 0.01 }, Some(&s), true).unwrap().0;
            u = step_pulse6(&mut s, a, sh, &mut r); pa = Some(a);
        }
    };
    let (mut ac, mut ar, mut af, mut az) = (
        mk_stream_agent(8, seed + 0x7101, mode, false, true, true, true, true),
        mk_stream_agent(8, seed + 0x7101, mode, false, true, false, true, true),
        mk_stream_agent(8, seed + 0x7101, mode, false, false, false, true, true),
        mk_stream_agent(8, seed + 0x7101, mode, false, true, true, true, true),
    );
    train(&mut ac, false, 0x7101); train(&mut ar, false, 0x7101); train(&mut af, false, 0x7101); train(&mut az, true, 0x7101);
    let wall_zero_u_plans = u64::from(az.query_subgoal_plan().is_some());
    let (st, xc) = (ac.stream().unwrap(), ac.stream_cross().unwrap());
    let noise_auth = [6usize, 7].into_iter().map(|c| st.max_authority(c).max(xc.max_authority(c))).fold(0.0f32, f32::max);
    let z = [0u8; 8]; ac.reconnect_multimodal(None, Some(&z)).unwrap();
    let t0 = Instant::now();
    let mut plan = None;
    for _ in 0..100 { plan = ac.query_subgoal_plan(); }
    let plan_us = 1e6 * t0.elapsed().as_secs_f64() / 100.0;
    let chain_len_cur = plan.map_or(0, |p| p.subgoal_chain.len());
    let pre_u = ac.curiosity_updates();
    let eval = |ag: &mut Agent| -> u64 {
        let (mut s, mut r, mut pa, mut u, mut rew) = ([0u8; 8], seed ^ 0x7111, None, 0.0f32, 0u64);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..180usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_pulse6(&mut s, a, sh, &mut r); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        rew
    };
    let (rewards_cur, rewards_rand, rewards_flat) = (eval(&mut ac), eval(&mut ar), eval(&mut af));
    let wall_frozen_cur_delta = ac.curiosity_updates().saturating_sub(pre_u);
    Pulse6Seed { seed, rewards_cur, rewards_rand, rewards_flat, chain_len_cur, noise_auth, plan_us, wall_zero_u_plans, wall_frozen_cur_delta }
}

// ---------- 2. Hard controllable + Passive Noisy TV immunity ----------
#[derive(Clone, Serialize)]
pub struct NoisyTvSeed { pub seed: u64, pub rewards_cur: u64, pub rewards_rand: u64, pub tv_late_frac: f64, pub tv_static_auth: f32 }

fn step_noisy_tv(s: &mut [u8; 9], a: u16, sh: u16, rng: &mut u64) -> f32 {
    let (k0, k1, k2, k3) = (sh, (sh + 1) % 4, (sh + 2) % 4, (sh + 3) % 4);
    let fire = s[2] == 1 && a == k0;
    let tv_on = s[4] == 1;
    let ns = [
        u8::from(a == k0), u8::from(s[0] == 1 && a == k1), u8::from(s[1] == 1 && a == k2), u8::from(fire),
        u8::from(a == k3), if tv_on { (nu(rng) & 1) as u8 } else { 0 }, if tv_on { (nu(rng) & 1) as u8 } else { 0 },
        (nu(rng) & 1) as u8, (nu(rng) & 1) as u8,
    ];
    *s = ns;
    if fire { 1.0 } else { 0.0 }
}

fn run_noisy_tv(seed: u64, mode: Mode) -> NoisyTvSeed {
    let sh = (seed % 4) as u16;
    let (mut ac, mut ar) = (
        mk_stream_agent(9, seed + 0x7102, mode, false, true, true, true, true),
        mk_stream_agent(9, seed + 0x7102, mode, false, true, false, true, true),
    );
    let mut tv_late = 0u64;
    for (idx, ag) in [&mut ac, &mut ar].into_iter().enumerate() {
        let (mut s, mut r, mut pa, mut u) = ([0u8; 9], seed ^ 0x7102, None, 0.0f32);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for t in 0..2_200usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0;
            if idx == 0 && t >= 1_100 && ag.query_subgoal_plan().is_none() && ag.query_curiosity_plan().is_some_and(|p| p.source_channel == 4 || p.target_channel == 4) { tv_late += 1; }
            u = step_noisy_tv(&mut s, a, sh, &mut r); pa = Some(a);
        }
    }
    let (st, xc) = (ac.stream().unwrap(), ac.stream_cross().unwrap());
    let tv_static_auth = [5usize, 6, 7, 8].into_iter().map(|c| st.max_authority(c).max(xc.max_authority(c))).fold(0.0f32, f32::max);
    let eval = |ag: &mut Agent| -> u64 {
        let (mut s, mut r, mut pa, mut u, mut rew) = ([0u8; 9], seed ^ 0x7122, None, 0.0f32, 0u64);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..180usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_noisy_tv(&mut s, a, sh, &mut r); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        rew
    };
    NoisyTvSeed { seed, rewards_cur: eval(&mut ac), rewards_rand: eval(&mut ar), tv_late_frac: tv_late as f64 / 1_100.0, tv_static_auth }
}

// ---------- 3. Multimodal 2D embodied + 4-step abstract chain with live active curiosity (Planner2D = OFF!) ----------
#[derive(Clone, Serialize)]
pub struct MultiModal71Seed { pub seed: u64, pub rewards_full: u64, pub rewards_rand: u64, pub rewards_nobridge: u64, pub body_auth: f32, pub b0_c0_auth: f32 }

fn run_multimodal71(seed: u64, mode: Mode) -> MultiModal71Seed {
    let rot = (seed % 2) as u16;
    let (a_up, a_right, a_down) = ((4 - rot) % 4, (5 - rot) % 4, (6 - rot) % 4);
    let mk = |bridge: bool, cur: bool| -> Agent {
        let mut c = CoreConfig::new(4, 4, 4, seed + 0x7103);
        c.base_hold = 1; c.graph_mode = mode; c.use_2d_planner = false; c.use_event_driven = true;
        c.stream_channels = 4; c.stream_max_lag = 2; c.use_stream_conj = false; c.use_stream_cross = true;
        c.use_stream_planner = true; c.use_subgoal_planner = true; c.use_curiosity_planner = cur; c.bridge_2d_to_stream = bridge;
        Agent::new(c).unwrap()
    };
    let step_env = |bx: &mut i32, by: &mut i32, s: &mut [u8; 4], a: u16| -> f32 {
        let in_r = *bx >= 2; let fire = s[2] == 1 && a == a_up; let mut ns = *s;
        if fire { ns = [0, 0, 0, 1]; *bx = 0; *by = 1; } else {
            ns[3] = 0; if in_r && a == a_up { ns[0] = 1; } if s[0] == 1 && a == a_down { ns[1] = 1; } if s[1] == 1 && a == a_right { ns[2] = 1; }
            let (dx, dy) = mdir(a, rot); *bx = (*bx + dx).clamp(0, 3); *by = (*by + dy).clamp(0, 3);
        }
        *s = ns; if fire { 1.0 } else { 0.0 }
    };
    let train_and_eval = |ag: &mut Agent| -> u64 {
        let (mut bx, mut by, mut s, mut buf, mut pa, mut u) = (0i32, 1i32, [0u8; 4], vec![0u8; 16], None, 0.0f32);
        buf[(by * 4 + bx) as usize] = 1; ag.reconnect_multimodal(Some(SensoryInput::new(4, 4, &buf)), Some(&s)).unwrap();
        for _ in 0..2_400usize {
            buf.fill(0); buf[(by * 4 + bx) as usize] = 1;
            let a = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(4, 4, &buf)), prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0;
            u = step_env(&mut bx, &mut by, &mut s, a); pa = Some(a);
        }
        let (mut bx, mut by, mut s, mut pa, mut u, mut rew) = (0i32, 1i32, [0u8; 4], None, 0.0f32, 0u64);
        buf.fill(0); buf[(by * 4 + bx) as usize] = 1; ag.reconnect_multimodal(Some(SensoryInput::new(4, 4, &buf)), Some(&s)).unwrap();
        for _ in 0..200usize {
            buf.fill(0); buf[(by * 4 + bx) as usize] = 1;
            let a = ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(4, 4, &buf)), prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_env(&mut bx, &mut by, &mut s, a); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        rew
    };
    let (mut af, mut ar, mut anb) = (mk(true, true), mk(true, false), mk(false, true));
    let (rewards_full, rewards_rand, rewards_nobridge) = (train_and_eval(&mut af), train_and_eval(&mut ar), train_and_eval(&mut anb));
    let body_auth = af.agency().local_gate.authority();
    let b0_c0_auth = af.stream_cross().unwrap().cross_gate(0, 4, 1, 1).map_or(0.0, |g| g.authority());
    MultiModal71Seed { seed, rewards_full, rewards_rand, rewards_nobridge, body_auth, b0_c0_auth }
}

// ---------- 4. Live AND-Diamond (RecruitSSA) + Mid-Chain Break Curiosity Re-Route ----------
#[derive(Clone, Serialize)]
pub struct DiamondReroute71Seed {
    pub seed: u64, pub dia_cur: u64, pub dia_flat: u64, pub dia_norec: u64, pub c4_ssa_auth: f32,
    pub p1_main_frac: f64, pub p2_bak_cur: u64, pub p2_bak_flat: u64,
}

fn step_diamond6(s: &mut [u8; 8], a: u16, sh: u16, rng: &mut u64) -> f32 {
    let (k0, k1, k2, k3) = (sh, (sh + 1) % 4, (sh + 2) % 4, (sh + 3) % 4);
    let fire = s[4] == 1 && a == k1; let mut ns = *s;
    if fire { ns[0..5].fill(0); ns[5] = 1; } else {
        ns[5] = 0; ns[4] = u8::from(s[1] == 1 && s[3] == 1 && a == k0);
        if a == k0 { ns[0] = 1; } if s[0] == 1 && a == k1 { ns[1] = 1; }
        if a == k2 { ns[2] = 1; } if s[2] == 1 && a == k3 { ns[3] = 1; }
    }
    ns[6] = (nu(rng) & 1) as u8; ns[7] = (nu(rng) & 1) as u8; *s = ns;
    if fire { 1.0 } else { 0.0 }
}

fn run_diamond_reroute71(seed: u64, mode: Mode) -> DiamondReroute71Seed {
    let sh = (seed % 4) as u16;
    let (k0, k1, k2, k3) = (sh, (sh + 1) % 4, (sh + 2) % 4, (sh + 3) % 4);
    // Part A: Live autonomous 6-step AND-diamond.
    let run_dia = |ag: &mut Agent| -> u64 {
        let (mut s, mut r, mut pa, mut u) = ([0u8; 8], seed ^ 0x7104, None, 0.0f32);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..3_200usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0;
            u = step_diamond6(&mut s, a, sh, &mut r); pa = Some(a);
        }
        let (mut s, mut r, mut pa, mut u, mut rew) = ([0u8; 8], seed ^ 0x7144, None, 0.0f32, 0u64);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..180usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_diamond6(&mut s, a, sh, &mut r); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        rew
    };
    let (mut adc, mut adf, mut adn) = (
        mk_stream_agent(8, seed + 0x7104, mode, true, true, true, true, true),
        mk_stream_agent(8, seed + 0x7104, mode, true, false, false, true, true),
        mk_stream_agent(8, seed + 0x7104, mode, false, true, true, true, true),
    );
    let (dia_cur, dia_flat, dia_norec) = (run_dia(&mut adc), run_dia(&mut adf), run_dia(&mut adn));
    let c4_ssa_auth = adc.stream_recruit().unwrap().max_authority(4);

    // Part B: 2-step main (c0->c1) + 6-step pulse backup (c2..c7); break main -> curiosity climbs backup live!
    let step_rr = |s: &mut [u8; 8], a: u16, broken: bool| -> f32 {
        let (fa, fb) = (!broken && s[0] == 1 && a == k1, s[6] == 1 && a == k2);
        let mut ns = [0u8; 8];
        if fa { ns[1] = 1; } else { ns[0] = u8::from(s[0] == 1 || a == k0); }
        ns[2] = u8::from(a == k2); ns[3] = u8::from(s[2] == 1 && a == k3); ns[4] = u8::from(s[3] == 1 && a == k0);
        ns[5] = u8::from(s[4] == 1 && a == k2); ns[6] = u8::from(s[5] == 1 && a == k3); ns[7] = u8::from(fb);
        *s = ns; if fa || fb { 1.0 } else { 0.0 }
    };
    let (mut arc, mut arf) = (
        mk_stream_agent(8, seed + 0x714b, mode, false, true, true, true, true),
        mk_stream_agent(8, seed + 0x714b, mode, false, false, false, true, true),
    );
    for ag in [&mut arc, &mut arf] {
        let (mut s, mut pa, mut u) = ([0u8; 8], None, 0.0f32); ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..800usize { let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0; u = step_rr(&mut s, a, false); pa = Some(a); }
    }
    let (mut m1, mut b1, mut s, mut pa, mut u) = (0u64, 0u64, [0u8; 8], None, 0.0f32);
    arc.reconnect_multimodal(None, Some(&s)).unwrap();
    for _ in 0..80usize { let a = arc.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0; u = step_rr(&mut s, a, false); if s[1] == 1 { m1 += 1; } if s[7] == 1 { b1 += 1; } pa = Some(a); }
    let p1_main_frac = if m1 + b1 == 0 { 0.0 } else { m1 as f64 / (m1 + b1) as f64 };
    let recover = |ag: &mut Agent| -> u64 {
        let (mut s, mut pa, mut u) = ([0u8; 8], None, 0.0f32); ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..1_400usize { let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0; u = step_rr(&mut s, a, true); pa = Some(a); }
        let (mut s, mut pa, mut u, mut rew) = ([0u8; 8], None, 0.0f32, 0u64); ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..180usize { let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0; u = step_rr(&mut s, a, true); if s[7] == 1 { rew += 1; } pa = Some(a); }
        rew
    };
    let (p2_bak_cur, p2_bak_flat) = (recover(&mut arc), recover(&mut arf));
    DiamondReroute71Seed { seed, dia_cur, dia_flat, dia_norec, c4_ssa_auth, p1_main_frac, p2_bak_cur, p2_bak_flat }
}

// ---------- 5. ED Parity, RO/Ckpt, NoBody (468/468), Pong, Pure-Noise Curiosity Wall ----------
#[derive(Clone, Serialize)] pub struct EdParity71Seed { pub seed: u64, pub action_diffs: usize }
#[derive(Clone, Serialize)] pub struct RoCkpt71Seed { pub seed: u64, pub ok: bool, pub detail: String }
#[derive(Clone, Serialize)] pub struct NoBody71Seed { pub seed: u64, pub max_auth: f32, pub false_cur: u64 }
#[derive(Clone, Serialize)] pub struct NoiseCurWallSeed { pub seed: u64, pub false_cur_plans: u64 }

fn run_ed_parity71(seed: u64, mode: Mode) -> EdParity71Seed {
    let sh = (seed % 4) as u16;
    let sim = |ed: bool| -> Vec<u16> {
        let mut ag = mk_stream_agent(8, seed + 0x7150, mode, false, true, true, true, ed);
        let (mut s, mut r, mut pa, mut u, mut acts) = ([0u8; 8], seed ^ 0x7150, None, 0.0f32, Vec::with_capacity(2_000));
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..2_000usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0;
            acts.push(a); u = step_pulse6(&mut s, a, sh, &mut r); pa = Some(a);
        }
        acts
    };
    let (a0, a1) = (sim(false), sim(true));
    EdParity71Seed { seed, action_diffs: a0.iter().zip(&a1).filter(|(x, y)| x != y).count() }
}

fn run_ro_ckpt71(seed: u64, mode: Mode) -> RoCkpt71Seed {
    let mut cfg = CoreConfig::full_player(16, 10, 4, seed + 0x7151);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = 4; cfg.stream_max_lag = 5;
    cfg.use_stream_conj = true; cfg.use_stream_cross = true; cfg.use_stream_recruit = true; cfg.use_stream_planner = true;
    cfg.use_subgoal_planner = true; cfg.use_curiosity_planner = true; cfg.bridge_2d_to_stream = true;
    let mut a = Agent::new(cfg).unwrap();
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0]), true).is_ok()
        || a.query_plan_2d(SensoryInput::new(15, 10, &b[..150])).is_ok()
        || a.save_bytes().unwrap() != s0 { return RoCkpt71Seed { seed, ok: false, detail: "invalid mutated".into() }; }
    for t in 0..10u8 { b.fill(0); b[82 + usize::from(t & 1)] = 1; b[88] = 1; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: f32::from(t == 5), effort: 0.1 }, Some(&[t & 1, 0, 1, 0]), true).unwrap(); }
    let pl = a.planner2d().unwrap();
    if (a.agency().action_updates, a.agency().body_slots_len() as u64, a.tool().action_updates(), pl.tool_updates(), pl.unlock_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates(), a.stream_recruit().unwrap().action_updates(), a.stream_goal().unwrap().action_updates(), a.curiosity_updates()) != (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) {
        return RoCkpt71Seed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    for t in 0..120usize { b.fill(0); b[80 + (t % 12)] = 1; b[34] = 1; b[35] = 1; let o = [u8::from(t & 1 == 0), u8::from((t * 3) & 1 == 0), u8::from((t * 7) % 3 == 0), 0]; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: f32::from(o[2]), effort: 0.02 }, Some(&o), true).unwrap(); }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let _ = (a.query_plan_2d(SensoryInput::new(16, 10, &b)).unwrap(), a.query_plan_stream(3).unwrap(), a.query_subgoal_plan(), a.query_curiosity_plan(), a.query_episode(&a.current_episode_key(&patch)), a.query_cortical_val(&patch));
    for c in 0..4u16 { let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap()); }
    if a.save_bytes().unwrap() != snap { return RoCkpt71Seed { seed, ok: false, detail: "query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        b.fill(0); b[80 + ((t + 5) % 13)] = 1; b[34] = 1; let sv = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 5 == 0), 0];
        if t == 22 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); continue; }
        let (fr, so) = match t { 6..=8 => (None, Some(&sv[..])), 12..=14 => (Some(SensoryInput::new(16, 10, &b)), None), 18 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&sv[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 19 && t != 23).then_some((t % 4) as u16), utility: f32::from(sv[0]), effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { return RoCkpt71Seed { seed, ok: false, detail: format!("diverged at t={t}") }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt71Seed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkpt71Seed { seed, ok: true, detail: "ok".into() }
}

fn run_nobody71(seed: u64, mode: Mode) -> NoBody71Seed {
    let mut c = CoreConfig::full_player(16, 9, 4, seed + 0x7152);
    c.base_hold = 1; c.graph_mode = mode; c.use_subgoal_planner = true; c.use_curiosity_planner = true;
    let mut ag = Agent::new(c).unwrap();
    let (mut r, mut bx, mut by, mut b, mut pa, mut mx) = (seed ^ 0x7152, 3i32, 4i32, vec![0u8; 144], None, 0.0f32);
    for t in 0..600usize {
        b.fill(0); b[(by * 16 + bx) as usize] = 1;
        let fr = SensoryInput::new(16, 9, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        mx = mx.max(ag.agency().local_gate.authority());
        let (dx, dy) = CARD4[(nu(&mut r) % 4) as usize]; bx = (bx + dx).clamp(0, 15); by = (by + dy).clamp(0, 8); pa = Some(a);
    }
    NoBody71Seed { seed, max_auth: mx, false_cur: u64::from(ag.query_curiosity_plan().is_some()) }
}

fn run_noise_cur_wall(seed: u64, mode: Mode) -> NoiseCurWallSeed {
    let mut ag = mk_stream_agent(8, seed + 0x719e, mode, true, true, true, true, true);
    let (mut r, mut o, mut pa, mut false_cur_plans) = (seed ^ 0x719e, [0u8; 8], None, 0u64);
    ag.reconnect_multimodal(None, Some(&o)).unwrap();
    for t in 0..800usize {
        for b in &mut o { *b = (nu(&mut r) & 1) as u8; }
        let u = if nu(&mut r) % 8 == 0 { 1.0 } else { 0.0 };
        let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&o), true).unwrap().0;
        if t >= 200 && ag.query_curiosity_plan().is_some() { false_cur_plans += 1; }
        pa = Some(a);
    }
    NoiseCurWallSeed { seed, false_cur_plans }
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
struct ModeStage71 {
    mode: String, pulse6: Vec<Pulse6Seed>, noisy_tv: Vec<NoisyTvSeed>, multimodal_2d: Vec<MultiModal71Seed>,
    diamond_reroute: Vec<DiamondReroute71Seed>, ed_parity: Vec<EdParity71Seed>, ro: Vec<RoCkpt71Seed>,
    no_body: Vec<NoBody71Seed>, noise_wall: Vec<NoiseCurWallSeed>, arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64>,
    plan_single_core_us: f64,
}
#[derive(Serialize)]
struct Stage71Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage71, sparse_scalar_ref: ModeStage71, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage71) -> Vec<GateRow> {
    let p6_ok = m.pulse6.iter().filter(|x| x.rewards_cur >= 18 && x.rewards_cur >= x.rewards_rand * 4 && x.rewards_cur >= x.rewards_flat * 4 && x.chain_len_cur >= 6 && x.noise_auth <= 0.10).count();
    let (mc, mr, mf, mpu) = (mean(m.pulse6.iter().map(|x| x.rewards_cur as f64)), mean(m.pulse6.iter().map(|x| x.rewards_rand as f64)), mean(m.pulse6.iter().map(|x| x.rewards_flat as f64)), mean(m.pulse6.iter().map(|x| x.plan_us)));
    let g1 = p6_ok >= 10 && mc >= 22.0 && mr <= 3.0 && mpu <= 45.0;

    let tv_ok = m.noisy_tv.iter().filter(|x| x.rewards_cur >= 25 && x.rewards_cur > x.rewards_rand * 2 && x.tv_late_frac <= 0.05 && x.tv_static_auth <= 0.10).count();
    let (mtc, mtr, mtl, mta) = (mean(m.noisy_tv.iter().map(|x| x.rewards_cur as f64)), mean(m.noisy_tv.iter().map(|x| x.rewards_rand as f64)), mean(m.noisy_tv.iter().map(|x| x.tv_late_frac)), mean(m.noisy_tv.iter().map(|x| f64::from(x.tv_static_auth))));
    let g2 = tv_ok >= 10 && mtc >= 32.0 && mtl <= 0.02 && mta <= 0.05;

    let mm_ok = m.multimodal_2d.iter().filter(|x| x.rewards_full >= 18 && x.rewards_full >= x.rewards_nobridge * 2 && x.body_auth >= 0.70 && x.b0_c0_auth >= 0.50).count();
    let (mmf, mmr, mmnb, mb0) = (mean(m.multimodal_2d.iter().map(|x| x.rewards_full as f64)), mean(m.multimodal_2d.iter().map(|x| x.rewards_rand as f64)), mean(m.multimodal_2d.iter().map(|x| x.rewards_nobridge as f64)), mean(m.multimodal_2d.iter().map(|x| f64::from(x.b0_c0_auth))));
    let g3 = mm_ok >= 10 && mmf >= 22.0 && mmf >= mmr + 5.0 && mmf >= mmnb * 2.5;

    let dr_ok = m.diamond_reroute.iter().filter(|x| x.dia_cur >= 16 && x.dia_cur >= x.dia_flat * 2 && x.dia_cur > x.dia_norec * 2 && x.c4_ssa_auth >= 0.50 && x.p1_main_frac >= 0.80 && x.p2_bak_cur >= 16 && x.p2_bak_cur >= x.p2_bak_flat * 2).count();
    let (mdc, mdf, mdn, mda, mp1, mbc, mbf) = (mean(m.diamond_reroute.iter().map(|x| x.dia_cur as f64)), mean(m.diamond_reroute.iter().map(|x| x.dia_flat as f64)), mean(m.diamond_reroute.iter().map(|x| x.dia_norec as f64)), mean(m.diamond_reroute.iter().map(|x| f64::from(x.c4_ssa_auth))), mean(m.diamond_reroute.iter().map(|x| x.p1_main_frac)), mean(m.diamond_reroute.iter().map(|x| x.p2_bak_cur as f64)), mean(m.diamond_reroute.iter().map(|x| x.p2_bak_flat as f64)));
    let g4 = dr_ok >= 10 && mdc >= 21.0 && mda >= 0.85 && mbc >= 20.0 && mbc >= mbf * 2.0;

    let ed_ok = m.ed_parity.iter().filter(|x| x.action_diffs == 0).count();
    let ro_ok = m.ro.iter().filter(|x| x.ok).count();
    let nb_ok = m.no_body.iter().filter(|x| x.max_auth == 0.0 && x.false_cur == 0).count();
    let wbt = mean(m.arcade_wb.iter().map(|x| x.rate_2h));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    let g5 = ed_ok == 12 && ro_ok == 12 && nb_ok == 12 && wbt >= 0.45 && md == 0.0;

    vec![
        GateRow { id: "S71_autonomous_6step_pulse_chain_exponential_wall".into(), pass: g1, detail: format!("ok={p6_ok}/12 | cur={mc:.1} vs rand={mr:.1} vs flat={mf:.1} | plan={mpu:.1} us/q | chain={:.1}", mean(m.pulse6.iter().map(|x| x.chain_len_cur as f64))) },
        GateRow { id: "S71_hard_and_passive_noisy_tv_immunity".into(), pass: g2, detail: format!("ok={tv_ok}/12 | cur={mtc:.1} vs rand={mtr:.1} | tv_late={mtl:.4} | static_auth={mta:.4}") },
        GateRow { id: "S71_multimodal_2d_stream_active_curiosity".into(), pass: g3, detail: format!("ok={mm_ok}/12 | full={mmf:.1} vs rand={mmr:.1} vs nobridge={mmnb:.1} | b0->c0={mb0:.2} (Planner2D=OFF)") },
        GateRow { id: "S71_live_and_diamond_and_break_reroute".into(), pass: g4, detail: format!("ok={dr_ok}/12 | dia={mdc:.1} vs flat={mdf:.1} vs norec={mdn:.1} (c4={mda:.2}) | p1={mp1:.2} -> bak={mbc:.1} vs {mbf:.1}") },
        GateRow { id: "S71_ed_parity_ro_ckpt_no_body_and_walls".into(), pass: g5, detail: format!("ed={ed_ok}/12 | ro={ro_ok}/12 | no_body={nb_ok}/12 (mx={:.4}) | arcade_wb={wbt:.4} (diff={md:.6})", m.no_body.iter().map(|x| x.max_auth).fold(0.0f32, f32::max)) },
    ]
}

fn fmt_probes(m: &ModeStage71) -> Vec<String> {
    let zu: u64 = m.pulse6.iter().map(|x| x.wall_zero_u_plans).sum();
    let fd: u64 = m.pulse6.iter().map(|x| x.wall_frozen_cur_delta).sum();
    let nw: u64 = m.noise_wall.iter().map(|x| x.false_cur_plans).sum();
    vec![
        format!("S71_zero_utility_no_utility_goal_wall: false_plans={zu}/12 (ExpectedWall: curiosity never fabricates utility goals)"),
        format!("S71_pure_noise_zero_curiosity_plan_wall: false_plans={nw}/7200 (ExpectedWall: uncontrollable noise never attracts curiosity)"),
        format!("S71_frozen_learn_false_zero_curiosity_wall: visit_deltas={fd}/12 (ExpectedWall: learn=false never mutates CuriosityMemory)"),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage71 {
    let pulse6 = pmap(&SEEDS, th, |&s| run_pulse6(s, mode));
    let noisy_tv = pmap(&SEEDS, th, |&s| run_noisy_tv(s, mode));
    let multimodal_2d = pmap(&SEEDS, th, |&s| run_multimodal71(s, mode));
    let diamond_reroute = pmap(&SEEDS, th, |&s| run_diamond_reroute71(s, mode));
    let ed_parity = pmap(&SEEDS, th, |&s| run_ed_parity71(s, mode));
    let ro = pmap(&SEEDS, th, |&s| run_ro_ckpt71(s, mode));
    let no_body = pmap(&SEEDS, th, |&s| run_nobody71(s, mode));
    let noise_wall = pmap(&SEEDS, th, |&s| run_noise_cur_wall(s, mode));
    let arcade_wb = pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false));
    let arcade_wb_notool = pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode));
    let plan_single_core_us = run_pulse6(SEEDS[0], mode).plan_us;
    ModeStage71 { mode: label.into(), pulse6, noisy_tv, multimodal_2d, diamond_reroute, ed_parity, ro, no_body, noise_wall, arcade_wb, arcade_wb_notool, plan_single_core_us }
}

pub fn run_stage71(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        TpRow { mode: "SpikingBinary".into(), task: "subgoal_plan_6step_pulse".into(), ticks: 100, ticks_per_sec: 1e6 / sb.plan_single_core_us.max(1e-9), us_per_tick: sb.plan_single_core_us },
        TpRow { mode: "SparseScalar".into(), task: "subgoal_plan_6step_pulse".into(), ticks: 100, ticks_per_sec: 1e6 / ss.plan_single_core_us.max(1e-9), us_per_tick: ss.plan_single_core_us },
    ];
    let report = Stage71Report { prereg_version: "stage7-1-v1-frozen-93f6a16", prereg_commit: "93f6a16", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(), gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss), probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss), spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 7.1 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<49} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<49} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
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
