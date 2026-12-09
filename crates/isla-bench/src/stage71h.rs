//! Stage 7.1 Hard Audit (`stage7-1-hard-v1`) on fresh unseen seeds `8240..=8251` (prereg `3e3efce`, `0 bytes diff` on `isla-core`):
//! 1. `S71H_nonperiodic_6step_pulse_chain_and_perm`: per-seed non-periodic 6-step action code (all period 1..=4 blind cycles score 0) + full channel permutation.
//! 2. `S71H_nonperiodic_noisy_tv_perm_and_exec_audit`: non-periodic 4-step chain + permuted hard/passive Noisy TV + executed curiosity action audit (`tv_exec_late`).
//! 3. `S71H_nonperiodic_break_reroute_and_diamond_perm`: permuted randomized live AND-diamond + non-periodic 2->6 step break re-route (all period 1..=4 blind cycles score 0).
//! 4. `S71H_full_ed_state_parity_active_nobodystream_ro_and_walls`: full ED state parity (actions + ChannelAgency gates + RecruitZone), active-curiosity `no_body`+noise stream, RO/ckpt, Pong, and 3 ExpectedWall probes.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, GateRow, TpRow, pmap, run_arcade_cfg};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, AuthoritySource, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [8240, 8241, 8242, 8243, 8244, 8245, 8246, 8247, 8248, 8249, 8250, 8251];
const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
#[inline] fn nu(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn mk_stream_agent(ch: u16, seed: u64, mode: Mode, recruit: bool, subgoal: bool, curiosity: bool, flat: bool, ed: bool) -> Agent {
    let mut c = CoreConfig::new(4, 4, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.stream_channels = ch; c.stream_max_lag = 2;
    c.use_stream_conj = false; c.use_stream_cross = true; c.use_stream_recruit = recruit;
    c.use_stream_planner = flat; c.use_subgoal_planner = subgoal; c.use_curiosity_planner = curiosity;
    c.use_cost_gate = true; c.use_event_driven = ed;
    Agent::new(c).unwrap()
}

fn permute<const N: usize>(seed: u64, salt: u64) -> [usize; N] {
    let (mut p, mut r) = ([0usize; N], seed ^ salt);
    for (i, slot) in p.iter_mut().enumerate() { *slot = i; }
    for i in (1..N).rev() { let j = (nu(&mut r) as usize) % (i + 1); p.swap(i, j); }
    p
}

fn is_periodic_up_to(code: &[u16], max_p: usize) -> bool {
    (1..=max_p.min(code.len().saturating_sub(1))).any(|p| (0..(code.len() - p)).all(|i| code[i] == code[i + p]))
}

/// Independently samples a non-periodic 6-step action code (guarantees EVERY period 1..=4 blind cycle scores 0).
fn sample_nonperiodic_6(seed: u64, salt: u64, forbid_first: Option<u16>) -> [u16; 6] {
    let mut r = seed ^ salt;
    loop {
        let mut code = [0u16; 6];
        for slot in &mut code { *slot = (nu(&mut r) % 4) as u16; }
        if forbid_first.is_some_and(|f| code[0] == f) { continue; }
        if !is_periodic_up_to(&code, 4) { return code; }
    }
}

/// Independently samples a non-periodic 4-step action code that rejects period 1..=3 and forward/reverse 0,1,2,3 cycles.
fn sample_nonperiodic_4(seed: u64, salt: u64) -> [u16; 4] {
    let mut r = seed ^ salt;
    loop {
        let mut code = [0u16; 4];
        for slot in &mut code { *slot = (nu(&mut r) % 4) as u16; }
        let fwd4 = (0..3).all(|i| code[i + 1] == (code[i] + 1) % 4);
        let rev4 = (0..3).all(|i| code[i + 1] == (code[i] + 3) % 4);
        if !fwd4 && !rev4 && !is_periodic_up_to(&code, 3) { return code; }
    }
}

/// Evaluates `BLIND_CYCLE_4` (`0,1,2,3,...`) and the maximum reward over ALL 340 periodic scripts (`p in 1..=4`).
fn eval_blind_cycles_6(code: &[u16; 6], ticks: usize) -> (u64, u64) {
    let sim_pat = |pat: &[u16]| -> u64 {
        let (mut st, mut rew) = ([0u8; 6], 0u64);
        for t in 0..ticks {
            let a = pat[t % pat.len()];
            let fire = st[4] == 1 && a == code[5];
            st = [
                u8::from(a == code[0]), u8::from(st[0] == 1 && a == code[1]), u8::from(st[1] == 1 && a == code[2]),
                u8::from(st[2] == 1 && a == code[3]), u8::from(st[3] == 1 && a == code[4]), u8::from(fire),
            ];
            if fire { rew += 1; }
        }
        rew
    };
    let cyc4 = sim_pat(&[0, 1, 2, 3]);
    let mut mx = cyc4;
    for p in 1..=4usize {
        let total = 1usize << (2 * p);
        let mut pat = [0u16; 4];
        for mask in 0..total {
            for k in 0..p { pat[k] = ((mask >> (2 * k)) & 3) as u16; }
            mx = mx.max(sim_pat(&pat[..p]));
        }
    }
    (cyc4, mx)
}

fn eval_blind_cycle4_4(code: &[u16; 4], ticks: usize) -> u64 {
    let (mut st, mut rew) = ([0u8; 4], 0u64);
    for t in 0..ticks {
        let a = (t % 4) as u16;
        let fire = st[2] == 1 && a == code[3];
        st = [u8::from(a == code[0]), u8::from(st[0] == 1 && a == code[1]), u8::from(st[1] == 1 && a == code[2]), u8::from(fire)];
        if fire { rew += 1; }
    }
    rew
}

// ---------- 1. Non-Periodic Permuted 6-Step Pulse Chain ----------
#[derive(Clone, Serialize)]
pub struct Pulse6HardSeed {
    pub seed: u64, pub code: [u16; 6], pub has_repeat: bool,
    pub rewards_cur: u64, pub rewards_rand: u64, pub rewards_flat: u64,
    pub rewards_cycle4: u64, pub blind_p1_4_max: u64,
    pub chain_len_cur: usize, pub noise_auth: f32, pub plan_us: f64,
    pub wall_zero_u_plans: u64, pub wall_frozen_cur_delta: u64,
}

fn step_pulse6_perm(s: &mut [u8; 8], a: u16, code: &[u16; 6], perm: &[usize; 8], rng: &mut u64) -> f32 {
    let fire = s[perm[4]] == 1 && a == code[5];
    let mut ns = [0u8; 8];
    ns[perm[0]] = u8::from(a == code[0]);
    ns[perm[1]] = u8::from(s[perm[0]] == 1 && a == code[1]);
    ns[perm[2]] = u8::from(s[perm[1]] == 1 && a == code[2]);
    ns[perm[3]] = u8::from(s[perm[2]] == 1 && a == code[3]);
    ns[perm[4]] = u8::from(s[perm[3]] == 1 && a == code[4]);
    ns[perm[5]] = u8::from(fire);
    ns[perm[6]] = (nu(rng) & 1) as u8;
    ns[perm[7]] = (nu(rng) & 1) as u8;
    *s = ns;
    if fire { 1.0 } else { 0.0 }
}

fn run_pulse6_hard(seed: u64, mode: Mode) -> Pulse6HardSeed {
    let code = sample_nonperiodic_6(seed, 0x7201_a111, None);
    let perm = permute::<8>(seed, 0x7201_b222);
    let has_repeat = (0..5).any(|i| code[i] == code[i + 1]);
    let (rewards_cycle4, blind_p1_4_max) = eval_blind_cycles_6(&code, 180);
    let train = |ag: &mut Agent, zero_u: bool, salt: u64| {
        let (mut s, mut r, mut pa, mut u) = ([0u8; 8], seed ^ salt, None, 0.0f32);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..2_400usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: if zero_u { 0.0 } else { u }, effort: 0.01 }, Some(&s), true).unwrap().0;
            u = step_pulse6_perm(&mut s, a, &code, &perm, &mut r); pa = Some(a);
        }
    };
    let (mut ac, mut ar, mut af, mut az) = (
        mk_stream_agent(8, seed + 0x7201, mode, false, true, true, true, true),
        mk_stream_agent(8, seed + 0x7201, mode, false, true, false, true, true),
        mk_stream_agent(8, seed + 0x7201, mode, false, false, false, true, true),
        mk_stream_agent(8, seed + 0x7201, mode, false, true, true, true, true),
    );
    train(&mut ac, false, 0x7201); train(&mut ar, false, 0x7201); train(&mut af, false, 0x7201); train(&mut az, true, 0x7201);
    let wall_zero_u_plans = u64::from(az.query_subgoal_plan().is_some());
    let (st, xc) = (ac.stream().unwrap(), ac.stream_cross().unwrap());
    let noise_auth = [perm[6], perm[7]].into_iter().map(|c| st.max_authority(c).max(xc.max_authority(c))).fold(0.0f32, f32::max);
    let z = [0u8; 8]; ac.reconnect_multimodal(None, Some(&z)).unwrap();
    let t0 = Instant::now();
    let mut plan = None;
    for _ in 0..100 { plan = ac.query_subgoal_plan(); }
    let plan_us = 1e6 * t0.elapsed().as_secs_f64() / 100.0;
    let chain_len_cur = plan.map_or(0, |p| p.subgoal_chain.len());
    let pre_u = ac.curiosity_updates();
    let eval = |ag: &mut Agent| -> u64 {
        let (mut s, mut r, mut pa, mut u, mut rew) = ([0u8; 8], seed ^ 0x7211, None, 0.0f32, 0u64);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..180usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_pulse6_perm(&mut s, a, &code, &perm, &mut r); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        rew
    };
    let (rewards_cur, rewards_rand, rewards_flat) = (eval(&mut ac), eval(&mut ar), eval(&mut af));
    let wall_frozen_cur_delta = ac.curiosity_updates().saturating_sub(pre_u);
    Pulse6HardSeed { seed, code, has_repeat, rewards_cur, rewards_rand, rewards_flat, rewards_cycle4, blind_p1_4_max, chain_len_cur, noise_auth, plan_us, wall_zero_u_plans, wall_frozen_cur_delta }
}

// ---------- 2. Non-Periodic Permuted Hard + Passive Noisy TV + Executed Curiosity Audit ----------
#[derive(Clone, Serialize)]
pub struct NoisyTvHardSeed {
    pub seed: u64, pub code: [u16; 4], pub tv_key: u16,
    pub rewards_cur: u64, pub rewards_rand: u64, pub rewards_cycle4: u64,
    pub tv_exec_late: f64, pub tv_plan_late: f64, pub tv_static_auth: f32,
}

fn step_noisy_tv_perm(s: &mut [u8; 9], a: u16, code: &[u16; 4], tv_key: u16, perm: &[usize; 9], rng: &mut u64) -> f32 {
    let fire = s[perm[2]] == 1 && a == code[3];
    let tv_on = s[perm[4]] == 1;
    let mut ns = [0u8; 9];
    ns[perm[0]] = u8::from(a == code[0]);
    ns[perm[1]] = u8::from(s[perm[0]] == 1 && a == code[1]);
    ns[perm[2]] = u8::from(s[perm[1]] == 1 && a == code[2]);
    ns[perm[3]] = u8::from(fire);
    ns[perm[4]] = u8::from(a == tv_key);
    ns[perm[5]] = if tv_on { (nu(rng) & 1) as u8 } else { 0 };
    ns[perm[6]] = if tv_on { (nu(rng) & 1) as u8 } else { 0 };
    ns[perm[7]] = (nu(rng) & 1) as u8;
    ns[perm[8]] = (nu(rng) & 1) as u8;
    *s = ns;
    if fire { 1.0 } else { 0.0 }
}

fn run_noisy_tv_hard(seed: u64, mode: Mode) -> NoisyTvHardSeed {
    let code = sample_nonperiodic_4(seed, 0x7202_a111);
    let tv_key = (code[0] + 1 + ((seed as u16) % 3)) % 4;
    let perm = permute::<9>(seed, 0x7202_b222);
    let rewards_cycle4 = eval_blind_cycle4_4(&code, 180);
    let (mut ac, mut ar) = (
        mk_stream_agent(9, seed + 0x7202, mode, false, true, true, true, true),
        mk_stream_agent(9, seed + 0x7202, mode, false, true, false, true, true),
    );
    let (mut tv_exec, mut tv_plan) = (0u64, 0u64);
    for (idx, ag) in [&mut ac, &mut ar].into_iter().enumerate() {
        let (mut s, mut r, mut pa, mut u) = ([0u8; 9], seed ^ 0x7202, None, 0.0f32);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for t in 0..2_200usize {
            let (a, stats) = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap();
            if idx == 0 && t >= 1_100 {
                let cp = ag.query_curiosity_plan();
                let sp = ag.query_subgoal_plan();
                let hits_tv = cp.as_ref().is_some_and(|p| p.source_channel == perm[4] || p.target_channel == perm[4]);
                if sp.is_none() && hits_tv { tv_plan += 1; }
                if stats.authority == AuthoritySource::Exploration && hits_tv && cp.as_ref().is_some_and(|p| p.first_action == a) { tv_exec += 1; }
            }
            u = step_noisy_tv_perm(&mut s, a, &code, tv_key, &perm, &mut r); pa = Some(a);
        }
    }
    let (st, xc) = (ac.stream().unwrap(), ac.stream_cross().unwrap());
    let tv_static_auth = [perm[5], perm[6], perm[7], perm[8]].into_iter().map(|c| st.max_authority(c).max(xc.max_authority(c))).fold(0.0f32, f32::max);
    let eval = |ag: &mut Agent| -> u64 {
        let (mut s, mut r, mut pa, mut u, mut rew) = ([0u8; 9], seed ^ 0x7222, None, 0.0f32, 0u64);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..180usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_noisy_tv_perm(&mut s, a, &code, tv_key, &perm, &mut r); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        rew
    };
    NoisyTvHardSeed { seed, code, tv_key, rewards_cur: eval(&mut ac), rewards_rand: eval(&mut ar), rewards_cycle4, tv_exec_late: tv_exec as f64 / 1_100.0, tv_plan_late: tv_plan as f64 / 1_100.0, tv_static_auth }
}

// ---------- 3. Permuted Randomized AND-Diamond + Non-Periodic 2->6 Break Re-Route ----------
#[derive(Clone, Serialize)]
pub struct DiamondRerouteHardSeed {
    pub seed: u64, pub bak_code: [u16; 6],
    pub dia_cur: u64, pub dia_flat: u64, pub dia_norec: u64, pub ssa_auth: f32,
    pub p1_main_frac: f64, pub bak_cur: u64, pub bak_rand: u64, pub bak_cycle4: u64, pub bak_p1_4_max: u64,
}

fn run_diamond_reroute_hard(seed: u64, mode: Mode) -> DiamondRerouteHardSeed {
    // Part A: Permuted live 6-step AND-diamond with randomized branch/merge/goal actions.
    let mut rd = seed ^ 0x7204_d1a0;
    let p_dia = permute::<8>(seed, 0x7204_d2b0);
    let kl0 = (nu(&mut rd) % 4) as u16;
    let kl1 = (nu(&mut rd) % 4) as u16;
    let kr0 = (kl0 + 1 + (nu(&mut rd) % 3) as u16) % 4;
    let kr1 = (nu(&mut rd) % 4) as u16;
    let k_merge = (nu(&mut rd) % 4) as u16;
    let k_goal = (k_merge + 1 + (nu(&mut rd) % 3) as u16) % 4;
    let step_dia = |s: &mut [u8; 8], a: u16, rng: &mut u64| -> f32 {
        let fire = s[p_dia[4]] == 1 && a == k_goal;
        let mut ns = *s;
        if fire { for i in 0..5 { ns[p_dia[i]] = 0; } ns[p_dia[5]] = 1; } else {
            ns[p_dia[5]] = 0;
            ns[p_dia[4]] = u8::from(s[p_dia[1]] == 1 && s[p_dia[3]] == 1 && a == k_merge);
            ns[p_dia[0]] = u8::from(a == kl0);
            if s[p_dia[0]] == 1 && a == kl1 { ns[p_dia[1]] = 1; }
            ns[p_dia[2]] = u8::from(a == kr0);
            if s[p_dia[2]] == 1 && a == kr1 { ns[p_dia[3]] = 1; }
        }
        ns[p_dia[6]] = (nu(rng) & 1) as u8;
        ns[p_dia[7]] = (nu(rng) & 1) as u8;
        *s = ns;
        if fire { 1.0 } else { 0.0 }
    };
    let run_dia = |ag: &mut Agent| -> u64 {
        let (mut s, mut r, mut pa, mut u) = ([0u8; 8], seed ^ 0x7204, None, 0.0f32);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..3_200usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0;
            u = step_dia(&mut s, a, &mut r); pa = Some(a);
        }
        let (mut s, mut r, mut pa, mut u, mut rew) = ([0u8; 8], seed ^ 0x7244, None, 0.0f32, 0u64);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..180usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_dia(&mut s, a, &mut r); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        rew
    };
    let (mut adc, mut adf, mut adn) = (
        mk_stream_agent(8, seed + 0x7204, mode, true, true, true, true, true),
        mk_stream_agent(8, seed + 0x7204, mode, true, false, false, true, true),
        mk_stream_agent(8, seed + 0x7204, mode, false, true, true, true, true),
    );
    let (dia_cur, dia_flat, dia_norec) = (run_dia(&mut adc), run_dia(&mut adf), run_dia(&mut adn));
    let ssa_auth = adc.stream_recruit().unwrap().max_authority(p_dia[4]);

    // Part B: Permuted 2-step main + non-periodic 6-step pulse backup; break main -> curiosity re-routes live!
    let mut rb = seed ^ 0x724b_1111;
    let p_rr = permute::<8>(seed, 0x724b_2222);
    let km0 = (nu(&mut rb) % 4) as u16;
    let km1 = (km0 + 1 + (nu(&mut rb) % 3) as u16) % 4;
    let bak_code = sample_nonperiodic_6(seed, 0x724b_3333, Some(km0));
    let (bak_cycle4, bak_p1_4_max) = eval_blind_cycles_6(&bak_code, 180);
    let step_rr = |s: &mut [u8; 8], a: u16, broken: bool| -> f32 {
        let fa = !broken && s[p_rr[0]] == 1 && a == km1;
        let fb = s[p_rr[6]] == 1 && a == bak_code[5];
        let mut ns = [0u8; 8];
        if fa { ns[p_rr[1]] = 1; } else { ns[p_rr[0]] = u8::from(s[p_rr[0]] == 1 || a == km0); }
        ns[p_rr[2]] = u8::from(a == bak_code[0]);
        ns[p_rr[3]] = u8::from(s[p_rr[2]] == 1 && a == bak_code[1]);
        ns[p_rr[4]] = u8::from(s[p_rr[3]] == 1 && a == bak_code[2]);
        ns[p_rr[5]] = u8::from(s[p_rr[4]] == 1 && a == bak_code[3]);
        ns[p_rr[6]] = u8::from(s[p_rr[5]] == 1 && a == bak_code[4]);
        ns[p_rr[7]] = u8::from(fb);
        *s = ns;
        if fa || fb { 1.0 } else { 0.0 }
    };
    let (mut arc, mut arr) = (
        mk_stream_agent(8, seed + 0x724b, mode, false, true, true, true, true),
        mk_stream_agent(8, seed + 0x724b, mode, false, true, false, true, true),
    );
    for ag in [&mut arc, &mut arr] {
        let (mut s, mut pa, mut u) = ([0u8; 8], None, 0.0f32);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..1_200usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0;
            u = step_rr(&mut s, a, false); pa = Some(a);
        }
    }
    let (mut m1, mut b1, mut s, mut pa, mut u) = (0u64, 0u64, [0u8; 8], None, 0.0f32);
    arc.reconnect_multimodal(None, Some(&s)).unwrap();
    for _ in 0..80usize {
        let a = arc.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
        u = step_rr(&mut s, a, false); if s[p_rr[1]] == 1 { m1 += 1; } if s[p_rr[7]] == 1 { b1 += 1; } pa = Some(a);
    }
    let p1_main_frac = if m1 + b1 == 0 { 0.0 } else { m1 as f64 / (m1 + b1) as f64 };
    let recover = |ag: &mut Agent| -> u64 {
        let (mut s, mut pa, mut u) = ([0u8; 8], None, 0.0f32);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..2_600usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), true).unwrap().0;
            u = step_rr(&mut s, a, true); pa = Some(a);
        }
        let (mut s, mut pa, mut u, mut rew) = ([0u8; 8], None, 0.0f32, 0u64);
        ag.reconnect_multimodal(None, Some(&s)).unwrap();
        for _ in 0..180usize {
            let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&s), false).unwrap().0;
            u = step_rr(&mut s, a, true); if s[p_rr[7]] == 1 { rew += 1; } pa = Some(a);
        }
        rew
    };
    DiamondRerouteHardSeed { seed, bak_code, dia_cur, dia_flat, dia_norec, ssa_auth, p1_main_frac, bak_cur: recover(&mut arc), bak_rand: recover(&mut arr), bak_cycle4, bak_p1_4_max }
}

// ---------- 4. Full ED State Parity (incl. Recruit + Gates), Active-Curiosity NoBody+NoiseStream, RO/Ckpt, Pong, Walls ----------
#[derive(Clone, Serialize)] pub struct EdStateParitySeed { pub seed: u64, pub action_diffs: usize, pub state_diffs: usize }
#[derive(Clone, Serialize)] pub struct RoCkptHardSeed { pub seed: u64, pub ok: bool, pub detail: String }
#[derive(Clone, Serialize)] pub struct ActiveNoBodySeed { pub seed: u64, pub body_auth: f32, pub stream_max_auth: f32, pub false_cur: u64 }
#[derive(Clone, Serialize)] pub struct NoiseCurWallHardSeed { pub seed: u64, pub false_cur_plans: u64 }

fn run_ed_full_parity(seed: u64, mode: Mode) -> EdStateParitySeed {
    let code = sample_nonperiodic_6(seed, 0x7250_a111, None);
    let perm = permute::<8>(seed, 0x7250_b222);
    let mut a0 = mk_stream_agent(8, seed + 0x7250, mode, true, true, true, true, false);
    let mut a1 = mk_stream_agent(8, seed + 0x7250, mode, true, true, true, true, true);
    let (mut s0, mut s1, mut r0, mut r1, mut pa0, mut pa1, mut u0, mut u1) = ([0u8; 8], [0u8; 8], seed ^ 0x7250, seed ^ 0x7250, None, None, 0.0f32, 0.0f32);
    a0.reconnect_multimodal(None, Some(&s0)).unwrap(); a1.reconnect_multimodal(None, Some(&s1)).unwrap();
    let (mut action_diffs, mut state_diffs) = (0usize, 0usize);
    for t in 0..1_600usize {
        let act0 = a0.step_multimodal(StepInput { frame: None, prev_action: pa0, utility: u0, effort: 0.01 }, Some(&s0), true).unwrap().0;
        let act1 = a1.step_multimodal(StepInput { frame: None, prev_action: pa1, utility: u1, effort: 0.01 }, Some(&s1), true).unwrap().0;
        if act0 != act1 { action_diffs += 1; }
        if t == 40 || t == 200 || t == 800 || t == 1_599 {
            let (st0, st1) = (a0.stream().unwrap(), a1.stream().unwrap());
            let (rc0, rc1) = (a0.stream_recruit().unwrap(), a1.stream_recruit().unwrap());
            for ch in 0..8usize {
                if st0.gate(ch, 1).unwrap().as_ref() != st1.gate(ch, 1).unwrap().as_ref() { state_diffs += 1; }
                if st0.query_world(ch).unwrap().to_bits() != st1.query_world(ch).unwrap().to_bits() { state_diffs += 1; }
                if rc0.max_authority(ch).to_bits() != rc1.max_authority(ch).to_bits() { state_diffs += 1; }
                if rc0.channel_recruits(ch) != rc1.channel_recruits(ch) || rc0.channel_active_slots(ch) != rc1.channel_active_slots(ch) { state_diffs += 1; }
            }
        }
        u0 = step_pulse6_perm(&mut s0, act0, &code, &perm, &mut r0); pa0 = Some(act0);
        u1 = step_pulse6_perm(&mut s1, act1, &code, &perm, &mut r1); pa1 = Some(act1);
    }
    EdStateParitySeed { seed, action_diffs, state_diffs }
}

fn run_active_nobody(seed: u64, mode: Mode) -> ActiveNoBodySeed {
    let mut c = CoreConfig::full_player(16, 9, 4, seed + 0x7252);
    c.base_hold = 1; c.graph_mode = mode; c.stream_channels = 6; c.stream_max_lag = 2;
    c.use_stream_conj = false; c.use_stream_cross = true; c.use_stream_recruit = true;
    c.use_subgoal_planner = true; c.use_curiosity_planner = true; c.bridge_2d_to_stream = true;
    let mut ag = Agent::new(c).unwrap();
    let (mut r, mut bx, mut by, mut b, mut so, mut pa) = (seed ^ 0x7252, 3i32, 4i32, vec![0u8; 144], [0u8; 6], None);
    let (mut body_auth, mut stream_max_auth, mut false_cur) = (0.0f32, 0.0f32, 0u64);
    for t in 0..600usize {
        b.fill(0); b[(by * 16 + bx) as usize] = 1;
        for bit in &mut so { *bit = (nu(&mut r) & 1) as u8; }
        let fr = SensoryInput::new(16, 9, &b);
        if t == 0 { ag.reconnect_multimodal(Some(fr), Some(&so)).unwrap(); }
        let (a, _) = ag.step_multimodal(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.01 }, Some(&so), true).unwrap();
        body_auth = body_auth.max(ag.agency().local_gate.authority());
        stream_max_auth = stream_max_auth.max(ag.stream_max_auth());
        if t >= 100 && ag.query_curiosity_plan().is_some() { false_cur += 1; }
        let (dx, dy) = CARD4[(nu(&mut r) % 4) as usize];
        bx = (bx + dx).clamp(0, 15); by = (by + dy).clamp(0, 8); pa = Some(a);
    }
    ActiveNoBodySeed { seed, body_auth, stream_max_auth, false_cur }
}

fn run_ro_ckpt_hard(seed: u64, mode: Mode) -> RoCkptHardSeed {
    let mut cfg = CoreConfig::full_player(16, 10, 4, seed + 0x7251);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = 4; cfg.stream_max_lag = 5;
    cfg.use_stream_conj = true; cfg.use_stream_cross = true; cfg.use_stream_recruit = true; cfg.use_stream_planner = true;
    cfg.use_subgoal_planner = true; cfg.use_curiosity_planner = true; cfg.bridge_2d_to_stream = true;
    let mut a = Agent::new(cfg).unwrap();
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0]), true).is_ok()
        || a.query_plan_2d(SensoryInput::new(15, 10, &b[..150])).is_ok()
        || a.save_bytes().unwrap() != s0 { return RoCkptHardSeed { seed, ok: false, detail: "invalid mutated".into() }; }
    for t in 0..10u8 { b.fill(0); b[82 + usize::from(t & 1)] = 1; b[88] = 1; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: f32::from(t == 5), effort: 0.1 }, Some(&[t & 1, 0, 1, 0]), true).unwrap(); }
    let pl = a.planner2d().unwrap();
    if (a.agency().action_updates, a.agency().body_slots_len() as u64, a.tool().action_updates(), pl.tool_updates(), pl.unlock_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates(), a.stream_recruit().unwrap().action_updates(), a.stream_goal().unwrap().action_updates(), a.curiosity_updates()) != (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) {
        return RoCkptHardSeed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    for t in 0..120usize { b.fill(0); b[80 + (t % 12)] = 1; b[34] = 1; b[35] = 1; let o = [u8::from(t & 1 == 0), u8::from((t * 3) & 1 == 0), u8::from((t * 7) % 3 == 0), 0]; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: f32::from(o[2]), effort: 0.02 }, Some(&o), true).unwrap(); }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let _ = (a.query_plan_2d(SensoryInput::new(16, 10, &b)).unwrap(), a.query_plan_stream(3).unwrap(), a.query_subgoal_plan(), a.query_curiosity_plan(), a.query_episode(&a.current_episode_key(&patch)), a.query_cortical_val(&patch));
    for c in 0..4u16 { let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap()); }
    if a.save_bytes().unwrap() != snap { return RoCkptHardSeed { seed, ok: false, detail: "query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        b.fill(0); b[80 + ((t + 5) % 13)] = 1; b[34] = 1; let sv = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 5 == 0), 0];
        if t == 22 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); continue; }
        let (fr, so) = match t { 6..=8 => (None, Some(&sv[..])), 12..=14 => (Some(SensoryInput::new(16, 10, &b)), None), 18 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&sv[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 19 && t != 23).then_some((t % 4) as u16), utility: f32::from(sv[0]), effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { return RoCkptHardSeed { seed, ok: false, detail: format!("diverged at t={t}") }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkptHardSeed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkptHardSeed { seed, ok: true, detail: "ok".into() }
}

fn run_noise_cur_wall_hard(seed: u64, mode: Mode) -> NoiseCurWallHardSeed {
    let mut ag = mk_stream_agent(8, seed + 0x729e, mode, true, true, true, true, true);
    let (mut r, mut o, mut pa, mut false_cur_plans) = (seed ^ 0x729e, [0u8; 8], None, 0u64);
    ag.reconnect_multimodal(None, Some(&o)).unwrap();
    for t in 0..800usize {
        for b in &mut o { *b = (nu(&mut r) & 1) as u8; }
        let u = if nu(&mut r) % 8 == 0 { 1.0 } else { 0.0 };
        let a = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&o), true).unwrap().0;
        if t >= 200 && ag.query_curiosity_plan().is_some() { false_cur_plans += 1; }
        pa = Some(a);
    }
    NoiseCurWallHardSeed { seed, false_cur_plans }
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
struct ModeStage71Hard {
    mode: String, pulse6: Vec<Pulse6HardSeed>, noisy_tv: Vec<NoisyTvHardSeed>,
    diamond_reroute: Vec<DiamondRerouteHardSeed>, ed_parity: Vec<EdStateParitySeed>,
    ro: Vec<RoCkptHardSeed>, active_nobody: Vec<ActiveNoBodySeed>, noise_wall: Vec<NoiseCurWallHardSeed>,
    arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64>, plan_single_core_us: f64,
}
#[derive(Serialize)]
struct Stage71HardReport {
    prereg_version: &'static str, prereg_commit: &'static str, core_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage71Hard, sparse_scalar_ref: ModeStage71Hard, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage71Hard) -> Vec<GateRow> {
    let p6_ok = m.pulse6.iter().filter(|x| x.rewards_cur >= 10 && x.rewards_cur >= x.rewards_rand + 8 && x.rewards_cur >= x.rewards_flat + 8 && x.rewards_cycle4 == 0 && x.blind_p1_4_max == 0 && x.noise_auth <= 0.05).count();
    let (mc, mr, mf, mc4, mbm, mna, mpu) = (
        mean(m.pulse6.iter().map(|x| x.rewards_cur as f64)), mean(m.pulse6.iter().map(|x| x.rewards_rand as f64)), mean(m.pulse6.iter().map(|x| x.rewards_flat as f64)),
        m.pulse6.iter().map(|x| x.rewards_cycle4).max().unwrap_or(0), m.pulse6.iter().map(|x| x.blind_p1_4_max).max().unwrap_or(0),
        m.pulse6.iter().map(|x| x.noise_auth).fold(0.0f32, f32::max), mean(m.pulse6.iter().map(|x| x.plan_us)),
    );
    let g1 = p6_ok >= 9 && mc >= 15.0 && mr <= 1.0 && mf <= 1.0 && mc4 == 0 && mbm == 0 && mna <= 0.05;

    let tv_ok = m.noisy_tv.iter().filter(|x| x.rewards_cur >= 20 && x.rewards_cur >= x.rewards_rand + 12 && x.rewards_cycle4 == 0 && x.tv_exec_late <= 0.02 && x.tv_plan_late <= 0.03 && x.tv_static_auth <= 0.05).count();
    let (mtc, mtr, mte, mtp, mtc4, mta) = (
        mean(m.noisy_tv.iter().map(|x| x.rewards_cur as f64)), mean(m.noisy_tv.iter().map(|x| x.rewards_rand as f64)),
        mean(m.noisy_tv.iter().map(|x| x.tv_exec_late)), mean(m.noisy_tv.iter().map(|x| x.tv_plan_late)),
        m.noisy_tv.iter().map(|x| x.rewards_cycle4).max().unwrap_or(0), m.noisy_tv.iter().map(|x| x.tv_static_auth).fold(0.0f32, f32::max),
    );
    let g2 = tv_ok >= 9 && mtc >= 28.0 && mte <= 0.015 && mtc4 == 0 && mta <= 0.05;

    let dr_ok = m.diamond_reroute.iter().filter(|x| x.dia_cur >= 14 && x.dia_cur >= x.dia_flat + 6 && x.dia_cur >= x.dia_norec + 6 && x.ssa_auth >= 0.55 && x.p1_main_frac >= 0.70 && x.bak_cur >= 10 && x.bak_cur >= x.bak_rand + 8 && x.bak_cycle4 == 0 && x.bak_p1_4_max == 0).count();
    let (mdc, mdf, mdn, mda, mp1, mbc, mbr, mbc4, mbm2) = (
        mean(m.diamond_reroute.iter().map(|x| x.dia_cur as f64)), mean(m.diamond_reroute.iter().map(|x| x.dia_flat as f64)), mean(m.diamond_reroute.iter().map(|x| x.dia_norec as f64)),
        mean(m.diamond_reroute.iter().map(|x| f64::from(x.ssa_auth))), mean(m.diamond_reroute.iter().map(|x| x.p1_main_frac)),
        mean(m.diamond_reroute.iter().map(|x| x.bak_cur as f64)), mean(m.diamond_reroute.iter().map(|x| x.bak_rand as f64)),
        m.diamond_reroute.iter().map(|x| x.bak_cycle4).max().unwrap_or(0), m.diamond_reroute.iter().map(|x| x.bak_p1_4_max).max().unwrap_or(0),
    );
    let g3 = dr_ok >= 8 && mdc >= 18.0 && mbc >= 12.0 && mbc4 == 0 && mbm2 == 0;

    let ed_ok = m.ed_parity.iter().filter(|x| x.action_diffs == 0 && x.state_diffs == 0).count();
    let ro_ok = m.ro.iter().filter(|x| x.ok).count();
    let nb_ok = m.active_nobody.iter().filter(|x| x.body_auth == 0.0 && x.stream_max_auth == 0.0 && x.false_cur == 0).count();
    let wbt = mean(m.arcade_wb.iter().map(|x| x.rate_2h));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    let g4 = ed_ok == 12 && ro_ok == 12 && nb_ok == 12 && wbt >= 0.45 && md == 0.0;

    vec![
        GateRow { id: "S71H_nonperiodic_6step_pulse_chain_and_perm".into(), pass: g1, detail: format!("ok={p6_ok}/12 | cur={mc:.1} vs rand={mr:.1} vs flat={mf:.1} vs cyc4={mc4} (all_p1..4_max={mbm}) | chain={:.1} | n_mx={mna:.4} | {mpu:.1} us/q", mean(m.pulse6.iter().map(|x| x.chain_len_cur as f64))) },
        GateRow { id: "S71H_nonperiodic_noisy_tv_perm_and_exec_audit".into(), pass: g2, detail: format!("ok={tv_ok}/12 | cur={mtc:.1} vs rand={mtr:.1} vs cyc4={mtc4} | tv_exec={mte:.4} tv_plan={mtp:.4} | static_mx={mta:.4}") },
        GateRow { id: "S71H_nonperiodic_break_reroute_and_diamond_perm".into(), pass: g3, detail: format!("ok={dr_ok}/12 | dia={mdc:.1} vs flat={mdf:.1} vs norec={mdn:.1} (ssa={mda:.2}) | p1={mp1:.2} -> bak={mbc:.1} vs rand={mbr:.1} vs cyc4={mbc4} (p1..4_max={mbm2})") },
        GateRow { id: "S71H_full_ed_state_parity_active_nobodystream_ro_and_walls".into(), pass: g4, detail: format!("ed_full={ed_ok}/12 | ro={ro_ok}/12 | active_no_body={nb_ok}/12 (b={:.4},s={:.4},fc={}) | arcade_wb={wbt:.4} (diff={md:.6})", m.active_nobody.iter().map(|x| x.body_auth).fold(0.0f32, f32::max), m.active_nobody.iter().map(|x| x.stream_max_auth).fold(0.0f32, f32::max), m.active_nobody.iter().map(|x| x.false_cur).sum::<u64>()) },
    ]
}

fn fmt_probes(m: &ModeStage71Hard) -> Vec<String> {
    let zu: u64 = m.pulse6.iter().map(|x| x.wall_zero_u_plans).sum();
    let fd: u64 = m.pulse6.iter().map(|x| x.wall_frozen_cur_delta).sum();
    let nw: u64 = m.noise_wall.iter().map(|x| x.false_cur_plans).sum();
    vec![
        format!("S71H_zero_utility_no_utility_goal_wall: false_plans={zu}/12 (ExpectedWall: curiosity never fabricates utility goals)"),
        format!("S71H_pure_noise_zero_curiosity_plan_wall: false_plans={nw}/7200 (ExpectedWall: uncontrollable noise never attracts curiosity)"),
        format!("S71H_frozen_learn_false_zero_curiosity_wall: visit_deltas={fd}/12 (ExpectedWall: learn=false never mutates CuriosityMemory)"),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage71Hard {
    let pulse6 = pmap(&SEEDS, th, |&s| run_pulse6_hard(s, mode));
    let noisy_tv = pmap(&SEEDS, th, |&s| run_noisy_tv_hard(s, mode));
    let diamond_reroute = pmap(&SEEDS, th, |&s| run_diamond_reroute_hard(s, mode));
    let ed_parity = pmap(&SEEDS, th, |&s| run_ed_full_parity(s, mode));
    let ro = pmap(&SEEDS, th, |&s| run_ro_ckpt_hard(s, mode));
    let active_nobody = pmap(&SEEDS, th, |&s| run_active_nobody(s, mode));
    let noise_wall = pmap(&SEEDS, th, |&s| run_noise_cur_wall_hard(s, mode));
    let arcade_wb = pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false));
    let arcade_wb_notool = pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode));
    let plan_single_core_us = run_pulse6_hard(SEEDS[0], mode).plan_us;
    ModeStage71Hard { mode: label.into(), pulse6, noisy_tv, diamond_reroute, ed_parity, ro, active_nobody, noise_wall, arcade_wb, arcade_wb_notool, plan_single_core_us }
}

pub fn run_stage71h(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        TpRow { mode: "SpikingBinary".into(), task: "subgoal_plan_nonperiodic_6step".into(), ticks: 100, ticks_per_sec: 1e6 / sb.plan_single_core_us.max(1e-9), us_per_tick: sb.plan_single_core_us },
        TpRow { mode: "SparseScalar".into(), task: "subgoal_plan_nonperiodic_6step".into(), ticks: 100, ticks_per_sec: 1e6 / ss.plan_single_core_us.max(1e-9), us_per_tick: ss.plan_single_core_us },
    ];
    let report = Stage71HardReport {
        prereg_version: "stage7-1-hard-v1-frozen-3e3efce", prereg_commit: "3e3efce", core_commit: "16eae7f",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 7.1 Hard Audit Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<58} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<58} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<30} {:>9.0} queries/s ({:.2} us/query)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn all_seeds_reject_all_period_1_to_4_blind_cycles() {
        for &s in &SEEDS {
            let c6 = sample_nonperiodic_6(s, 0x7201_a111, None);
            assert_eq!(eval_blind_cycles_6(&c6, 180), (0, 0), "pulse6 seed={s} code={c6:?}");
            let c4 = sample_nonperiodic_4(s, 0x7202_a111);
            assert_eq!(eval_blind_cycle4_4(&c4, 180), 0, "noisy_tv seed={s} code={c4:?}");
            let mut rb = s ^ 0x724b_1111;
            let km0 = (nu(&mut rb) % 4) as u16;
            let cb = sample_nonperiodic_6(s, 0x724b_3333, Some(km0));
            assert_eq!(eval_blind_cycles_6(&cb, 180), (0, 0), "reroute seed={s} code={cb:?}");
        }
    }
}
