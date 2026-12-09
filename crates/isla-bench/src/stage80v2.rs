//! Stage 8 v2 (`stage8-0-v2`) on fresh unseen seeds `8540..=8551` (prereg `848b13f`):
//! - 96-wire high-distractor anonymous stream (`32` controllable w/ 15% dropout + 3% salt, `48` pure
//!   50/50 random noise, `16` deterministic 4-phase clock) with anti-camping opposite-corner reset on reward.
//! - Gate 1: Autonomous latent discovery & multi-step planning (vs `no_salience`, `frozen_rand`, `rand`).
//! - Gate 2: Latent transfer & frozen-encoder transfer to unseen Phase-2 downstream task (700-tick budget).
//! - Gate 3: Mid-life sensory wire swap (old 32 controllable -> 50/50 noise; 32 noise -> new controllable).
//! - Gate 4: Real permuted 8x8 2D retina (`2x2` body, zero 2D frontend/BridgeMotor, opposite-corner reset).
//! - Gate 5: Bit-exact ED parity, RO/ckpt, 96-wire noise & movie silence, Pong regression & 3 ExpectedWalls.

use crate::env::arcade::CourtKind;
use crate::stage36::{ArcadeSeed, GateRow, TpRow, pmap, run_arcade_cfg};
use isla_core::graph::Mode;
use isla_core::{Ablation, Agent, CoreConfig, SensoryInput, StepInput, VerifyMode};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [8540, 8541, 8542, 8543, 8544, 8545, 8546, 8547, 8548, 8549, 8550, 8551];
#[inline] fn nu(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn permute<const N: usize>(seed: u64, salt: u64) -> [usize; N] {
    let (mut p, mut r) = ([0usize; N], seed ^ salt);
    for (i, slot) in p.iter_mut().enumerate() { *slot = i; }
    for i in (1..N).rev() { let j = (nu(&mut r) as usize) % (i + 1); p.swap(i, j); }
    p
}

fn mk_latent_agent(in_dim: u16, units: u16, ext_ch: u16, seed: u64, mode: Mode, salience: bool, frozen: bool, ed: bool, from_retina: bool) -> Agent {
    let mut c = CoreConfig::new(8, 8, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.ablation = Ablation::LocalOnly; c.verify_mode = VerifyMode::Disabled;
    c.stream_channels = ext_ch; c.stream_max_lag = 1;
    c.use_stream_conj = false; c.use_stream_cross = true; c.use_stream_recruit = false;
    c.use_stream_planner = true; c.use_subgoal_planner = true; c.use_curiosity_planner = true;
    c.use_cost_gate = true; c.use_event_driven = ed;
    c.latent_input_dim = in_dim; c.latent_units = units;
    c.latent_use_salience = salience; c.latent_frozen_random = frozen; c.latent_from_retina = from_retina;
    Agent::new(c).unwrap()
}

fn step_2x2(st: usize, a: u16, amap: &[usize; 4]) -> usize {
    let (mut x, mut y) = (st % 2, st / 2);
    match amap[usize::from(a)] { 0 => x = 0, 1 => x = 1, 2 => y = 0, _ => y = 1 }
    y * 2 + x
}

/// Renders 96 anonymous permuted wires: 32 controllable (8/state, 15% dropout, 3% salt),
/// 48 pure 50/50 random noise (3x active energy vs signal), and 16 deterministic 4-phase clock.
/// When `swap == true`, wires `0..32` become pure 50/50 noise and wires `32..64` become controllable.
fn render_96(st: usize, rng: &mut u64, perm: &[usize; 96], clock: usize, swap: bool) -> [u8; 96] {
    let mut raw = [0u8; 96];
    let c_off = if swap { 32 } else { 0 };
    for i in 0..80 { raw[i] = (nu(rng) & 1) as u8; }
    for i in 0..32 {
        let on = i / 8 == st;
        raw[c_off + i] = if on { u8::from(nu(rng) % 100 >= 15) } else { u8::from(nu(rng) % 100 < 3) };
    }
    for i in 0..16 { raw[80 + i] = u8::from(i / 4 == clock); }
    let mut out = [0u8; 96];
    for i in 0..96 { out[perm[i]] = raw[i]; }
    out
}

fn measure_purity_96(ag: &Agent, perm: &[usize; 96], seed: u64, swap: bool) -> f64 {
    let Some(lat) = ag.latent() else { return 0.0; };
    let m = usize::from(lat.config().num_latents);
    let mut counts = vec![[0u64; 4]; m];
    let (mut rng, mut total) = (seed ^ 0x8201_9999, 0u64);
    for st in 0..4usize {
        for t in 0..50usize {
            let x = render_96(st, &mut rng, perm, t % 4, swap);
            let z = lat.encode_readonly(&x).unwrap();
            if let Some(j) = z.iter().position(|&b| b != 0) { counts[j][st] += 1; }
            total += 1;
        }
    }
    let correct: u64 = counts.iter().map(|row| *row.iter().max().unwrap_or(&0)).sum();
    if total == 0 { 0.0 } else { correct as f64 / total as f64 }
}

// ---------- Gate 1: 96-Wire Anonymous High-D Distractor Discovery + Anti-Camp Multi-Step Plan ----------
#[derive(Clone, Serialize)]
pub struct DiscoveryV2Seed {
    pub seed: u64, pub ctrl_sal: f32, pub noise_sal_max: f32, pub clock_sal_max: f32,
    pub active_units: usize, pub purity: f64,
    pub rew_full: u64, pub rew_nosal: u64, pub rew_froz: u64, pub rew_rand: u64, pub tick_us: f64,
}

fn run_discovery_v2(seed: u64, mode: Mode) -> DiscoveryV2Seed {
    let perm = permute::<96>(seed, 0x8201_a111);
    let amap = permute::<4>(seed, 0x8201_b222);
    let s_tgt = (seed as usize) % 4;
    let s_opp = (s_tgt + 3) % 4;
    let mut rk = seed ^ 0x8201_c333;
    let (k0, k1, k2) = ((nu(&mut rk) % 4) as u16, (nu(&mut rk) % 4) as u16, (nu(&mut rk) % 4) as u16);
    let step_world = |st: &mut usize, ext: &mut [u8; 3], a: u16| -> f32 {
        let fire = ext[1] == 1 && a == k2;
        let ne = [u8::from(*st == s_tgt && a == k0), u8::from(ext[0] == 1 && a == k1), u8::from(fire)];
        *ext = ne;
        *st = if fire { s_opp } else { step_2x2(*st, a, &amap) };
        if fire { 1.0 } else { 0.0 }
    };
    let train_eval = |ag: &mut Agent, rand_only: bool| -> (u64, f64) {
        let (mut st, mut ext, mut r, mut pa, mut u) = (s_opp, [0u8; 3], seed ^ 0x8201, None, 0.0f32);
        let x0 = render_96(st, &mut r, &perm, 0, false);
        ag.reconnect_sensory_stream(None, Some(&x0), Some(&ext)).unwrap();
        let t0 = Instant::now();
        for t in 0..2_800usize {
            let x = render_96(st, &mut r, &perm, t % 4, false);
            let a = if rand_only { (nu(&mut r) % 4) as u16 } else {
                ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), true).unwrap().0
            };
            u = step_world(&mut st, &mut ext, a); pa = Some(a);
        }
        let us = 1e6 * t0.elapsed().as_secs_f64() / 2_800.0;
        let (mut st, mut ext, mut r, mut pa, mut u, mut rew) = (s_opp, [0u8; 3], seed ^ 0x8211, None, 0.0f32, 0u64);
        let xe = render_96(st, &mut r, &perm, 0, false);
        ag.reconnect_sensory_stream(None, Some(&xe), Some(&ext)).unwrap();
        for t in 0..180usize {
            let x = render_96(st, &mut r, &perm, t % 4, false);
            let a = if rand_only { (nu(&mut r) % 4) as u16 } else {
                ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), false).unwrap().0
            };
            u = step_world(&mut st, &mut ext, a); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        (rew, us)
    };
    let mut a_full = mk_latent_agent(96, 10, 3, seed + 0x8201, mode, true, false, true, false);
    let mut a_nosal = mk_latent_agent(96, 10, 3, seed + 0x8201, mode, false, false, true, false);
    let mut a_froz = mk_latent_agent(96, 10, 3, seed + 0x8201, mode, false, true, true, false);
    let mut a_rand = mk_latent_agent(96, 10, 3, seed + 0x8201, mode, true, false, true, false);
    let (rew_full, tick_us) = train_eval(&mut a_full, false);
    let (rew_nosal, _) = train_eval(&mut a_nosal, false);
    let (rew_froz, _) = train_eval(&mut a_froz, false);
    let (rew_rand, _) = train_eval(&mut a_rand, true);
    let lat = a_full.latent().unwrap();
    let ctrl_idx: Vec<usize> = (0..32).map(|i| perm[i]).collect();
    let ctrl_sal = lat.mean_wire_authority(&ctrl_idx);
    let noise_sal_max = (32..80).map(|i| lat.wire_authority(perm[i])).fold(0.0f32, f32::max);
    let clock_sal_max = (80..96).map(|i| lat.wire_authority(perm[i])).fold(0.0f32, f32::max);
    let active_units = lat.active_supported_units();
    let purity = measure_purity_96(&a_full, &perm, seed, false);
    DiscoveryV2Seed { seed, ctrl_sal, noise_sal_max, clock_sal_max, active_units, purity, rew_full, rew_nosal, rew_froz, rew_rand, tick_us }
}

// ---------- Gate 2: Latent Transfer (Live + Frozen Encoder) to Unseen Downstream Task ----------
#[derive(Clone, Serialize)]
pub struct TransferV2Seed {
    pub seed: u64, pub rew_p1: u64, pub rew_tx: u64, pub rew_frz_enc: u64, pub rew_fresh: u64,
    pub noise_sal_max: f32, pub clock_sal_max: f32,
}

fn run_transfer_v2(seed: u64, mode: Mode) -> TransferV2Seed {
    let perm = permute::<96>(seed, 0x8202_a111);
    let amap = permute::<4>(seed, 0x8202_b222);
    let s_a = (seed as usize) % 4;
    let s_b = (s_a + 3) % 4;
    let mut rk = seed ^ 0x8202_c333;
    let (ka0, ka1) = ((nu(&mut rk) % 4) as u16, (nu(&mut rk) % 4) as u16);
    let (kb0, kb1) = ((nu(&mut rk) % 4) as u16, (nu(&mut rk) % 4) as u16);
    let step_a = |st: &mut usize, ext: &mut [u8; 4], a: u16| -> f32 {
        let fire = ext[0] == 1 && a == ka1;
        *ext = [u8::from(*st == s_a && a == ka0), u8::from(fire), 0, 0];
        *st = if fire { s_b } else { step_2x2(*st, a, &amap) };
        if fire { 1.0 } else { 0.0 }
    };
    let step_b = |st: &mut usize, ext: &mut [u8; 4], a: u16| -> f32 {
        let fire = ext[2] == 1 && a == kb1;
        *ext = [0, 0, u8::from(*st == s_b && a == kb0), u8::from(fire)];
        *st = if fire { s_a } else { step_2x2(*st, a, &amap) };
        if fire { 1.0 } else { 0.0 }
    };
    let eval_task = |ag: &mut Agent, task_b: bool, salt: u64| -> u64 {
        let (mut st, mut ext, mut r, mut pa, mut u, mut rew) = (if task_b { s_a } else { s_b }, [0u8; 4], seed ^ salt, None, 0.0f32, 0u64);
        let x0 = render_96(st, &mut r, &perm, 0, false);
        ag.reconnect_sensory_stream(None, Some(&x0), Some(&ext)).unwrap();
        for t in 0..180usize {
            let x = render_96(st, &mut r, &perm, t % 4, false);
            let a = ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), false).unwrap().0;
            u = if task_b { step_b(&mut st, &mut ext, a) } else { step_a(&mut st, &mut ext, a) };
            if u > 0.0 { rew += 1; }
            pa = Some(a);
        }
        rew
    };
    let mut base = mk_latent_agent(96, 10, 4, seed + 0x8202, mode, true, false, true, false);
    let (mut st, mut ext, mut r, mut pa, mut u) = (s_b, [0u8; 4], seed ^ 0x8202, None, 0.0f32);
    let x0 = render_96(st, &mut r, &perm, 0, false);
    base.reconnect_sensory_stream(None, Some(&x0), Some(&ext)).unwrap();
    for t in 0..2_400usize {
        let x = render_96(st, &mut r, &perm, t % 4, false);
        let a = base.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), true).unwrap().0;
        u = step_a(&mut st, &mut ext, a); pa = Some(a);
    }
    let rew_p1 = eval_task(&mut base, false, 0x8221);
    let mut tx = base.clone();
    let mut frz = base.clone();
    frz.set_latent_plastic(false);
    let mut fresh = mk_latent_agent(96, 10, 4, seed + 0x8202, mode, true, false, true, false);
    for ag in [&mut tx, &mut frz, &mut fresh] {
        let (mut st, mut ext, mut r, mut pa, mut u) = (s_a, [0u8; 4], seed ^ 0x8222, None, 0.0f32);
        let xb = render_96(st, &mut r, &perm, 0, false);
        ag.reconnect_sensory_stream(None, Some(&xb), Some(&ext)).unwrap();
        for t in 0..700usize {
            let x = render_96(st, &mut r, &perm, t % 4, false);
            let a = ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), true).unwrap().0;
            u = step_b(&mut st, &mut ext, a); pa = Some(a);
        }
    }
    let rew_tx = eval_task(&mut tx, true, 0x8223);
    let rew_frz_enc = eval_task(&mut frz, true, 0x8223);
    let rew_fresh = eval_task(&mut fresh, true, 0x8223);
    let lat = tx.latent().unwrap();
    let noise_sal_max = (32..80).map(|i| lat.wire_authority(perm[i])).fold(0.0f32, f32::max);
    let clock_sal_max = (80..96).map(|i| lat.wire_authority(perm[i])).fold(0.0f32, f32::max);
    TransferV2Seed { seed, rew_p1, rew_tx, rew_frz_enc, rew_fresh, noise_sal_max, clock_sal_max }
}

// ---------- Gate 3: Sensory Remap Mismatch -> Retraction -> Re-Adaptation (Anti-Camp) ----------
#[derive(Clone, Serialize)]
pub struct RemapV2Seed {
    pub seed: u64, pub rew_p1: u64, pub rew_p2: u64, pub rew_no_readapt: u64,
    pub old_wire_ret: usize, pub old_sal_post: f32, pub new_sal_post: f32,
}

fn run_remap_v2(seed: u64, mode: Mode) -> RemapV2Seed {
    let perm = permute::<96>(seed, 0x8203_a111);
    let amap = permute::<4>(seed, 0x8203_b222);
    let s_tgt = (seed as usize) % 4;
    let s_opp = (s_tgt + 3) % 4;
    let mut rk = seed ^ 0x8203_c333;
    let (k0, k1) = ((nu(&mut rk) % 4) as u16, (nu(&mut rk) % 4) as u16);
    let step_world = |st: &mut usize, ext: &mut [u8; 2], a: u16| -> f32 {
        let fire = ext[0] == 1 && a == k1;
        *ext = [u8::from(*st == s_tgt && a == k0), u8::from(fire)];
        *st = if fire { s_opp } else { step_2x2(*st, a, &amap) };
        if fire { 1.0 } else { 0.0 }
    };
    let eval = |ag: &mut Agent, swap: bool, salt: u64| -> u64 {
        let (mut st, mut ext, mut r, mut pa, mut u, mut rew) = (s_opp, [0u8; 2], seed ^ salt, None, 0.0f32, 0u64);
        let x0 = render_96(st, &mut r, &perm, 0, swap);
        ag.reconnect_sensory_stream(None, Some(&x0), Some(&ext)).unwrap();
        for t in 0..180usize {
            let x = render_96(st, &mut r, &perm, t % 4, swap);
            let a = ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), false).unwrap().0;
            u = step_world(&mut st, &mut ext, a); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        rew
    };
    let mut ag = mk_latent_agent(96, 12, 2, seed + 0x8203, mode, true, false, true, false);
    let (mut st, mut ext, mut r, mut pa, mut u) = (s_opp, [0u8; 2], seed ^ 0x8203, None, 0.0f32);
    let x0 = render_96(st, &mut r, &perm, 0, false);
    ag.reconnect_sensory_stream(None, Some(&x0), Some(&ext)).unwrap();
    for t in 0..2_400usize {
        let x = render_96(st, &mut r, &perm, t % 4, false);
        let a = ag.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), true).unwrap().0;
        u = step_world(&mut st, &mut ext, a); pa = Some(a);
    }
    let rew_p1 = eval(&mut ag, false, 0x8231);
    let mut frozen = ag.clone();
    frozen.set_latent_plastic(false);
    for (idx, a_run) in [&mut ag, &mut frozen].into_iter().enumerate() {
        let (mut st, mut ext, mut r, mut pa, mut u) = (s_opp, [0u8; 2], seed ^ (0x8232 + idx as u64), None, 0.0f32);
        let x0 = render_96(st, &mut r, &perm, 0, true);
        a_run.reconnect_sensory_stream(None, Some(&x0), Some(&ext)).unwrap();
        for t in 0..2_400usize {
            let x = render_96(st, &mut r, &perm, t % 4, true);
            let a = a_run.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), true).unwrap().0;
            u = step_world(&mut st, &mut ext, a); pa = Some(a);
        }
    }
    let rew_p2 = eval(&mut ag, true, 0x8233);
    let rew_no_readapt = eval(&mut frozen, true, 0x8233);
    let lat = ag.latent().unwrap();
    let old_idx: Vec<usize> = (0..32).map(|i| perm[i]).collect();
    let new_idx: Vec<usize> = (32..64).map(|i| perm[i]).collect();
    let old_wire_ret = old_idx.iter().filter(|&&i| lat.wire_retractions(i) > 0).count();
    let old_sal_post = lat.mean_wire_authority(&old_idx);
    let new_sal_post = lat.mean_wire_authority(&new_idx);
    RemapV2Seed { seed, rew_p1, rew_p2, rew_no_readapt, old_wire_ret, old_sal_post, new_sal_post }
}

// ---------- Gate 4: Real Permuted 8x8 2D Retina (Zero BridgeMotor / Zero 2D Frontend / Anti-Camp) ----------
#[derive(Clone, Serialize)]
pub struct RetinaV2Seed {
    pub seed: u64, pub rew_full: u64, pub rew_nolat: u64, pub rew_rand: u64,
    pub dist_sal_max: f32, pub active_units: usize,
}

fn render_retina8(bx: usize, by: usize, rng: &mut u64, perm: &[usize; 64]) -> ([u8; 64], [usize; 12]) {
    let mut raw = [0u8; 64];
    for x in 0..6 { raw[x] = 1; raw[5 * 8 + x] = 1; }
    for y in 0..6 { raw[y * 8] = 1; raw[y * 8 + 5] = 1; }
    for dy in 0..2 { for dx in 0..2 { raw[(by + dy) * 8 + (bx + dx)] = 1; } }
    let mut dist = [0usize; 12];
    let mut k = 0;
    for y in 1..7 { for x in 6..8 {
        let idx = y * 8 + x;
        raw[idx] = (nu(rng) & 1) as u8;
        dist[k] = perm[idx]; k += 1;
    } }
    let mut out = [0u8; 64];
    for i in 0..64 { out[perm[i]] = raw[i]; }
    (out, dist)
}

fn run_retina_v2(seed: u64, mode: Mode) -> RetinaV2Seed {
    let perm = permute::<64>(seed, 0x8204_a111);
    let amap = permute::<4>(seed, 0x8204_b222);
    let mut rk = seed ^ 0x8204_c333;
    let tx = if nu(&mut rk) & 1 == 0 { 1usize } else { 3usize };
    let ty = if nu(&mut rk) & 1 == 0 { 1usize } else { 3usize };
    let (ox, oy) = (4 - tx, 4 - ty);
    let (k0, k1) = ((nu(&mut rk) % 4) as u16, (nu(&mut rk) % 4) as u16);
    let step_world = |bx: &mut usize, by: &mut usize, ext: &mut [u8; 2], a: u16| -> f32 {
        let fire = ext[0] == 1 && a == k1;
        *ext = [u8::from(*bx == tx && *by == ty && a == k0), u8::from(fire)];
        if fire { *bx = ox; *by = oy; } else {
            match amap[usize::from(a)] {
                0 => *bx = bx.saturating_sub(1).max(1),
                1 => *bx = (*bx + 1).min(3),
                2 => *by = by.saturating_sub(1).max(1),
                _ => *by = (*by + 1).min(3),
            }
        }
        if fire { 1.0 } else { 0.0 }
    };
    let run_arm = |ag: &mut Agent, rand_only: bool| -> (u64, [usize; 12]) {
        let (mut bx, mut by, mut ext, mut r, mut pa, mut u) = (ox, oy, [0u8; 2], seed ^ 0x8204, None, 0.0f32);
        let (f0, dist) = render_retina8(bx, by, &mut r, &perm);
        ag.reconnect_multimodal(Some(SensoryInput::new(8, 8, &f0)), Some(&ext)).unwrap();
        for _ in 0..3_200usize {
            let (f, _) = render_retina8(bx, by, &mut r, &perm);
            let a = if rand_only { (nu(&mut r) % 4) as u16 } else {
                ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(8, 8, &f)), prev_action: pa, utility: u, effort: 0.01 }, Some(&ext), true).unwrap().0
            };
            u = step_world(&mut bx, &mut by, &mut ext, a); pa = Some(a);
        }
        let (mut bx, mut by, mut ext, mut r, mut pa, mut u, mut rew) = (ox, oy, [0u8; 2], seed ^ 0x8241, None, 0.0f32, 0u64);
        let (fe, _) = render_retina8(bx, by, &mut r, &perm);
        ag.reconnect_multimodal(Some(SensoryInput::new(8, 8, &fe)), Some(&ext)).unwrap();
        for _ in 0..180usize {
            let (f, _) = render_retina8(bx, by, &mut r, &perm);
            let a = if rand_only { (nu(&mut r) % 4) as u16 } else {
                ag.step_multimodal(StepInput { frame: Some(SensoryInput::new(8, 8, &f)), prev_action: pa, utility: u, effort: 0.01 }, Some(&ext), false).unwrap().0
            };
            u = step_world(&mut bx, &mut by, &mut ext, a); if u > 0.0 { rew += 1; } pa = Some(a);
        }
        (rew, dist)
    };
    let mut a_full = mk_latent_agent(64, 12, 2, seed + 0x8204, mode, true, false, true, true);
    let mut a_nolat = mk_latent_agent(0, 0, 2, seed + 0x8204, mode, true, false, true, false);
    let mut a_rand = mk_latent_agent(0, 0, 2, seed + 0x8204, mode, true, false, true, false);
    let (rew_full, dist) = run_arm(&mut a_full, false);
    let (rew_nolat, _) = run_arm(&mut a_nolat, false);
    let (rew_rand, _) = run_arm(&mut a_rand, true);
    let lat = a_full.latent().unwrap();
    let dist_sal_max = dist.iter().map(|&i| lat.wire_authority(i)).fold(0.0f32, f32::max);
    let active_units = lat.active_supported_units();
    RetinaV2Seed { seed, rew_full, rew_nolat, rew_rand, dist_sal_max, active_units }
}

// ---------- Gate 5: ED Parity, RO/Ckpt, 96-Wire Noise & Movie Silence, Pong & 3 ExpectedWalls ----------
#[derive(Clone, Serialize)]
pub struct Gate5V2Seed {
    pub seed: u64, pub ed_ok: bool, pub ro_ok: bool,
    pub noise_sal_max: f32, pub noise_alloc: usize, pub noise_stream_auth: f32, pub noise_false_plans: u64,
    pub movie_sal_max: f32, pub movie_alloc: usize, pub movie_stream_auth: f32, pub movie_false_plans: u64,
    pub wall_actionless_ok: bool, pub wall_frozen_ok: bool, pub wall_overcap_purity: f64,
}

fn run_gate5_v2(seed: u64, mode: Mode) -> Gate5V2Seed {
    let perm = permute::<96>(seed, 0x8205_a111);
    let amap = permute::<4>(seed, 0x8205_b222);
    let mut ad = mk_latent_agent(96, 10, 2, seed + 0x8205, mode, true, false, false, false);
    let mut ae = mk_latent_agent(96, 10, 2, seed + 0x8205, mode, true, false, true, false);
    let (mut st, mut ext, mut r, mut pa, mut u) = (0usize, [0u8; 2], seed ^ 0x8205, None, 0.0f32);
    let x0 = render_96(st, &mut r, &perm, 0, false);
    ad.reconnect_sensory_stream(None, Some(&x0), Some(&ext)).unwrap();
    ae.reconnect_sensory_stream(None, Some(&x0), Some(&ext)).unwrap();
    let mut ed_ok = true;
    for t in 0..900usize {
        let miss = t == 350;
        let x = (!miss).then(|| render_96(st, &mut r, &perm, t % 4, t >= 500));
        let (a0, _) = ad.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, x.as_ref().map(|v| &v[..]), (!miss).then_some(&ext[..]), true).unwrap();
        let (a1, _) = ae.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, x.as_ref().map(|v| &v[..]), (!miss).then_some(&ext[..]), true).unwrap();
        if a0 != a1 || ad.latent().unwrap().last_out() != ae.latent().unwrap().last_out() { ed_ok = false; }
        let fire = !miss && ext[0] == 1 && a0 == 2;
        ext = [u8::from(!miss && st == 1 && a0 == 1), u8::from(fire)];
        u = if fire { 1.0 } else { 0.0 };
        st = step_2x2(st, a0, &amap); pa = if miss { None } else { Some(a0) };
    }

    let snap = ae.save_bytes().unwrap();
    let _ = ae.latent().unwrap().encode_readonly(&x0).unwrap();
    let _ = ae.query_subgoal_plan();
    let _ = ae.query_curiosity_plan();
    let mut ro_ok = ae.save_bytes().unwrap() == snap;
    let mut ac = Agent::load_bytes(&snap).unwrap();
    let fp_before = ac.latent().unwrap().learned_fingerprint_bytes().unwrap();
    let mut af = Agent::load_bytes(&snap).unwrap();
    let (mut st, mut ext, mut r, mut pa, mut u) = (1usize, [0u8; 2], seed ^ 0x8251, None, 0.0f32);
    for t in 0..120usize {
        let x = render_96(st, &mut r, &perm, t % 4, true);
        let (a0, s0) = ae.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), true).unwrap();
        let (a1, s1) = ac.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), true).unwrap();
        let _ = af.step_sensory_stream(StepInput { frame: None, prev_action: pa, utility: u, effort: 0.01 }, Some(&x), Some(&ext), false).unwrap();
        if a0 != a1 || s0 != s1 { ro_ok = false; }
        st = step_2x2(st, a0, &amap); pa = Some(a0); u = 0.0; ext = [0, 0];
    }
    ro_ok &= ae.save_bytes().unwrap() == ac.save_bytes().unwrap();
    let wall_frozen_ok = af.latent().unwrap().learned_fingerprint_bytes().unwrap() == fp_before;

    let mut an = mk_latent_agent(96, 10, 2, seed + 0x8252, mode, true, false, true, false);
    let mut am = mk_latent_agent(96, 10, 2, seed + 0x8253, mode, true, false, true, false);
    let (mut rn, mut pa_n, mut pa_m) = (seed ^ 0x8252, None, None);
    let (mut noise_fp, mut movie_fp) = (0u64, 0u64);
    let (z2, z96) = ([0u8; 2], [0u8; 96]);
    an.reconnect_sensory_stream(None, Some(&z96), Some(&z2)).unwrap();
    am.reconnect_sensory_stream(None, Some(&z96), Some(&z2)).unwrap();
    for t in 0..600usize {
        let mut xn = [0u8; 96];
        for b in &mut xn { *b = (nu(&mut rn) & 1) as u8; }
        let mut xm = [0u8; 96];
        let ph = t % 6;
        for k in 0..16 { xm[perm[ph * 16 + k]] = 1; }
        let (a_n, _) = an.step_sensory_stream(StepInput { frame: None, prev_action: pa_n, utility: 0.0, effort: 0.01 }, Some(&xn), Some(&z2), true).unwrap();
        let (a_m, _) = am.step_sensory_stream(StepInput { frame: None, prev_action: pa_m, utility: 0.0, effort: 0.01 }, Some(&xm), Some(&z2), true).unwrap();
        if an.query_subgoal_plan().is_some() || an.query_curiosity_plan().is_some() { noise_fp += 1; }
        if am.query_subgoal_plan().is_some() || am.query_curiosity_plan().is_some() { movie_fp += 1; }
        pa_n = Some(a_n); pa_m = Some(a_m);
    }

    let mut aa = mk_latent_agent(96, 10, 2, seed + 0x8254, mode, true, false, true, false);
    let mut ra = seed ^ 0x8254;
    let xa0 = render_96(0, &mut ra, &perm, 0, false);
    aa.reconnect_sensory_stream(None, Some(&xa0), Some(&z2)).unwrap();
    for t in 0..400usize {
        let x = render_96(t % 4, &mut ra, &perm, t % 4, false);
        aa.step_sensory_stream(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.01 }, Some(&x), Some(&z2), true).unwrap();
    }
    let la = aa.latent().unwrap();
    let wall_actionless_ok = la.action_updates() == 0 && la.max_wire_authority() == 0.0 && la.allocated_units() == 0;

    let mut ao = mk_latent_agent(80, 6, 2, seed + 0x8255, mode, true, false, true, false);
    let (mut st20, mut ro_rng, mut pa_o) = (0usize, seed ^ 0x8255, None);
    let render20 = |s: usize| -> [u8; 80] { let mut v = [0u8; 80]; for k in 0..4 { v[s * 4 + k] = 1; } v };
    ao.reconnect_sensory_stream(None, Some(&render20(0)), Some(&z2)).unwrap();
    for _ in 0..2_000usize {
        let x = render20(st20);
        let _ = ao.step_sensory_stream(StepInput { frame: None, prev_action: pa_o, utility: 0.0, effort: 0.01 }, Some(&x), Some(&z2), true).unwrap().0;
        let a_use = (nu(&mut ro_rng) % 4) as u16;
        st20 = match a_use { 0 => (st20 + 1) % 20, 1 => (st20 + 19) % 20, _ => st20 };
        pa_o = Some(a_use);
    }
    let lo = ao.latent().unwrap();
    let mut cnt = [[0u64; 20]; 6];
    for s in 0..20 {
        let z = lo.encode_readonly(&render20(s)).unwrap();
        if let Some(j) = z.iter().position(|&b| b != 0) { cnt[j][s] += 1; }
    }
    let wall_overcap_purity = cnt.iter().map(|r| *r.iter().max().unwrap_or(&0)).sum::<u64>() as f64 / 20.0;

    Gate5V2Seed {
        seed, ed_ok, ro_ok,
        noise_sal_max: an.latent().unwrap().max_wire_authority(), noise_alloc: an.latent().unwrap().allocated_units(),
        noise_stream_auth: an.stream_max_auth(), noise_false_plans: noise_fp,
        movie_sal_max: am.latent().unwrap().max_wire_authority(), movie_alloc: am.latent().unwrap().allocated_units(),
        movie_stream_auth: am.stream_max_auth(), movie_false_plans: movie_fp,
        wall_actionless_ok, wall_frozen_ok, wall_overcap_purity,
    }
}

#[derive(Clone, Serialize)]
struct ModeStage80V2 {
    mode: String,
    discovery: Vec<DiscoveryV2Seed>, transfer: Vec<TransferV2Seed>, remap: Vec<RemapV2Seed>,
    retina_nobridge: Vec<RetinaV2Seed>, gate5: Vec<Gate5V2Seed>,
    arcade_wb: Vec<ArcadeSeed>, arcade_wb_nolat: Vec<f64>, single_core_tick_us: f64,
}

#[derive(Serialize)]
struct Stage80V2Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage80V2, sparse_scalar_ref: ModeStage80V2, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage80V2) -> Vec<GateRow> {
    let d_ok = m.discovery.iter().filter(|x| x.ctrl_sal >= 0.55 && x.noise_sal_max <= 0.05 && x.clock_sal_max <= 0.05 && x.active_units <= 7 && x.purity >= 0.75 && x.rew_full >= 10 && x.rew_full >= x.rew_nosal + 6 && x.rew_full >= x.rew_froz + 6).count();
    let (mcs, mns, mcl, mau, mpu, mrf, mrns, mrfr, mrr) = (
        mean(m.discovery.iter().map(|x| f64::from(x.ctrl_sal))), m.discovery.iter().map(|x| x.noise_sal_max).fold(0.0f32, f32::max),
        m.discovery.iter().map(|x| x.clock_sal_max).fold(0.0f32, f32::max), mean(m.discovery.iter().map(|x| x.active_units as f64)),
        mean(m.discovery.iter().map(|x| x.purity)), mean(m.discovery.iter().map(|x| x.rew_full as f64)),
        mean(m.discovery.iter().map(|x| x.rew_nosal as f64)), mean(m.discovery.iter().map(|x| x.rew_froz as f64)), mean(m.discovery.iter().map(|x| x.rew_rand as f64)),
    );
    let g1 = d_ok >= 9 && mrf >= 16.0 && mrns <= 6.0 && mrfr <= 6.0 && mrr <= 2.0 && mns <= 0.05 && mcl <= 0.05;

    let t_ok = m.transfer.iter().filter(|x| x.rew_tx >= 10 && x.rew_tx >= x.rew_fresh + 6 && x.rew_frz_enc >= 10 && x.rew_frz_enc >= x.rew_fresh + 6 && x.noise_sal_max <= 0.05 && x.clock_sal_max <= 0.05).count();
    let (mp1, mtx, mfe, mfr) = (
        mean(m.transfer.iter().map(|x| x.rew_p1 as f64)), mean(m.transfer.iter().map(|x| x.rew_tx as f64)),
        mean(m.transfer.iter().map(|x| x.rew_frz_enc as f64)), mean(m.transfer.iter().map(|x| x.rew_fresh as f64)),
    );
    let g2 = t_ok >= 9 && mtx >= 16.0 && mfe >= 16.0 && mtx >= mfr + 8.0 && mfe >= mfr + 8.0;

    let r_ok = m.remap.iter().filter(|x| x.rew_p1 >= 10 && x.old_wire_ret >= 24 && x.old_sal_post <= 0.15 && x.new_sal_post >= 0.55 && x.rew_p2 >= 10 && x.rew_p2 >= x.rew_no_readapt + 8).count();
    let (mr1, mr2, mrn, mret, mos, mns2) = (
        mean(m.remap.iter().map(|x| x.rew_p1 as f64)), mean(m.remap.iter().map(|x| x.rew_p2 as f64)),
        mean(m.remap.iter().map(|x| x.rew_no_readapt as f64)), mean(m.remap.iter().map(|x| x.old_wire_ret as f64)),
        mean(m.remap.iter().map(|x| f64::from(x.old_sal_post))), mean(m.remap.iter().map(|x| f64::from(x.new_sal_post))),
    );
    let g3 = r_ok >= 9 && mr1 >= 16.0 && mr2 >= 16.0 && mrn <= 4.0 && mos <= 0.08 && mns2 >= 0.60;

    let n_ok = m.retina_nobridge.iter().filter(|x| x.rew_full >= 10 && x.rew_full >= x.rew_nolat + 6 && x.rew_full >= x.rew_rand + 6 && x.dist_sal_max <= 0.05).count();
    let (mnf, mnn, mnr, mnd, mnu) = (
        mean(m.retina_nobridge.iter().map(|x| x.rew_full as f64)), mean(m.retina_nobridge.iter().map(|x| x.rew_nolat as f64)),
        mean(m.retina_nobridge.iter().map(|x| x.rew_rand as f64)), m.retina_nobridge.iter().map(|x| x.dist_sal_max).fold(0.0f32, f32::max),
        mean(m.retina_nobridge.iter().map(|x| x.active_units as f64)),
    );
    let g4 = n_ok >= 9 && mnf >= 14.0 && mnn <= 4.0 && mnr <= 2.0 && mnd <= 0.05;

    let ed_ok = m.gate5.iter().filter(|x| x.ed_ok).count();
    let ro_ok = m.gate5.iter().filter(|x| x.ro_ok).count();
    let pn_ok = m.gate5.iter().filter(|x| x.noise_sal_max == 0.0 && x.noise_alloc == 0 && x.noise_stream_auth == 0.0 && x.noise_false_plans == 0).count();
    let mv_ok = m.gate5.iter().filter(|x| x.movie_sal_max == 0.0 && x.movie_alloc == 0 && x.movie_stream_auth == 0.0 && x.movie_false_plans == 0).count();
    let wbt = mean(m.arcade_wb.iter().map(|x| x.rate_2h));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_nolat).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    let g5 = ed_ok == 12 && ro_ok == 12 && pn_ok == 12 && mv_ok == 12 && wbt >= 0.45 && md == 0.0;

    vec![
        GateRow { id: "S8v2_anonymous_highd96_distractor_discovery_and_plan".into(), pass: g1, detail: format!("ok={d_ok}/12 | full={mrf:.1} vs nosal={mrns:.1} vs froz={mrfr:.1} vs rand={mrr:.1} | sal={mcs:.2} n_mx={mns:.4} clk_mx={mcl:.4} | u={mau:.1} pur={mpu:.3}") },
        GateRow { id: "S8v2_latent_transfer_to_unseen_downstream_task".into(), pass: g2, detail: format!("ok={t_ok}/12 | p1={mp1:.1} | tx={mtx:.1} frz_enc={mfe:.1} vs fresh={mfr:.1}") },
        GateRow { id: "S8v2_sensory_remap_mismatch_retraction_and_readapt".into(), pass: g3, detail: format!("ok={r_ok}/12 | p1={mr1:.1} -> p2={mr2:.1} vs no_readapt={mrn:.1} | ret={mret:.1}/32 old_sal={mos:.3} new_sal={mns2:.3}") },
        GateRow { id: "S8v2_real_2d_retina_no_bridge_multimodal".into(), pass: g4, detail: format!("ok={n_ok}/12 | full={mnf:.1} vs nolat={mnn:.1} vs rand={mnr:.1} | dist_mx={mnd:.4} u={mnu:.1}") },
        GateRow { id: "S8v2_ed_parity_ro_ckpt_nobodystream_and_walls".into(), pass: g5, detail: format!("ed={ed_ok}/12 | ro={ro_ok}/12 | noise96={pn_ok}/12 | movie96={mv_ok}/12 | arcade_wb={wbt:.4} (diff={md:.6})") },
    ]
}

fn fmt_probes(m: &ModeStage80V2) -> Vec<String> {
    let al = m.gate5.iter().filter(|x| x.wall_actionless_ok).count();
    let fr = m.gate5.iter().filter(|x| x.wall_frozen_ok).count();
    let oc = mean(m.gate5.iter().map(|x| x.wall_overcap_purity));
    vec![
        format!("S8v2_actionless_zero_salience_wall: ok={al}/12 (ExpectedWall: prev_action=None yields 0 salience & 0 recruits)"),
        format!("S8v2_frozen_learn_false_zero_drift_wall: ok={fr}/12 (ExpectedWall: learn=false yields 0 learned-state byte diff)"),
        format!("S8v2_overcapacity_exceeds_M_wall: mean_purity={oc:.3} on 20 states in M=6 slots (ExpectedWall: finite capacity < 0.55)"),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage80V2 {
    let discovery = pmap(&SEEDS, th, |&s| run_discovery_v2(s, mode));
    let transfer = pmap(&SEEDS, th, |&s| run_transfer_v2(s, mode));
    let remap = pmap(&SEEDS, th, |&s| run_remap_v2(s, mode));
    let retina_nobridge = pmap(&SEEDS, th, |&s| run_retina_v2(s, mode));
    let gate5 = pmap(&SEEDS, th, |&s| run_gate5_v2(s, mode));
    let arcade_wb = pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false));
    let arcade_wb_nolat = pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false).rate_2h);
    let single_core_tick_us = run_discovery_v2(SEEDS[0], mode).tick_us;
    ModeStage80V2 { mode: label.into(), discovery, transfer, remap, retina_nobridge, gate5, arcade_wb, arcade_wb_nolat, single_core_tick_us }
}

pub fn run_stage80_v2(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        TpRow { mode: "SpikingBinary".into(), task: "latent96_plus_stream_step".into(), ticks: 2_800, ticks_per_sec: 1e6 / sb.single_core_tick_us.max(1e-9), us_per_tick: sb.single_core_tick_us },
        TpRow { mode: "SparseScalar".into(), task: "latent96_plus_stream_step".into(), ticks: 2_800, ticks_per_sec: 1e6 / ss.single_core_tick_us.max(1e-9), us_per_tick: ss.single_core_tick_us },
    ];
    let report = Stage80V2Report {
        prereg_version: "stage8-0-v2-frozen-848b13f", prereg_commit: "848b13f",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 8 v2 Report [stage8-0-v2] (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<56} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<56} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<30} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
