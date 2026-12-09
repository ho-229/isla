//! Stage 6.4 v2 frozen confirmatory benchmarks on fresh unseen seeds `7540..=7551` (prereg `f85eaa3`, 0 bytes diff in `isla-core`):
//! 1. `S64_event_driven_2d_exact_speedup`: bit-for-bit action parity + real single-core CPU speedup on `planner2d_16x10_tool` (3 seeds x 4096) & `quiet_2d_90pct`.
//! 2. `S64_event_driven_sparse_64ch_stream`: 64-channel sparse causal stream accuracy + single-core speedup (`ed=true` vs `ed=false`).
//! 3. `S64_graph_native_cls_neural_replay`: 12-shape Block-A -> Block-B CLS interference rescue, all-9-pair live 2D choice (18 trials), and zero-fabrication audits.
//! 4. `S64_cls_1px_occluded_generalization`: 8-shape all-44 1-pixel occluded generalization (`ON` vs `SHAM` vs `DG_only`).
//! 5. `S64_ro_ckpt_and_core_regression`: all 11 components + Stage 6.4 flags RO/actionless/ckpt, `no_body`, canonical `cross` (`ed=true`), Pong parity, and ExpectedWall probe.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, GateRow, TpRow, pmap, run_arcade_cfg};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [7540, 7541, 7542, 7543, 7544, 7545, 7546, 7547, 7548, 7549, 7550, 7551];
const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
#[inline] fn nu(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn mdir(k: u16, sh: u16) -> (i32, i32) { match (k + sh) % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) } }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn to_patch(idx: &[usize], len: usize) -> [u8; PATCH_DIM] { let mut p = [0u8; PATCH_DIM]; for &k in &idx[..len] { p[k] = 1; } p }
fn draw_patch(b: &mut [u8], p: &[u8; PATCH_DIM], ox: usize, oy: usize) { for y in 0..4 { for x in 0..4 { if p[y * 4 + x] != 0 { b[(oy + y) * 16 + (ox + x)] = 1; } } } }

fn warmup_room_post(ag: &mut Agent, seed: u64) {
    let (mut b, mut r, mut wax, mut way, mut wpa) = (vec![0u8; 160], seed ^ 0x6401, 4i32, 4i32, None);
    for t in 0..220usize {
        b.fill(0); b[9 * 16 + 15] = 1; b[(way * 16 + wax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: wpa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let a = (nu(&mut r) % 4) as u16; let (dx, dy) = mdir(a, 0);
        let (nx, ny) = ((wax + dx).clamp(0, 15), (way + dy).clamp(0, 9));
        if (nx, ny) != (15, 9) { wax = nx; way = ny; } wpa = Some(a);
    }
}

fn contact_shape(ag: &mut Agent, p: &[u8; PATCH_DIM], u: f32, wiggle_idx: usize) {
    let (mut b, mut ax, mut ay, mut pa) = (vec![0u8; 160], 6i32, 4i32, None);
    let (a0, a1) = match wiggle_idx % 3 { 0 => (0u16, 2u16), 1 => (2, 0), _ => (3, 1) };
    b[9 * 16 + 15] = 1; draw_patch(&mut b, p, 9, 4); b[(ay * 16 + ax) as usize] = 1;
    ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    for &act in &[a0, a1, 1, 1, 1] {
        b.fill(0); b[9 * 16 + 15] = 1; draw_patch(&mut b, p, 9, 4); b[(ay * 16 + ax) as usize] = 1;
        let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let (dx, dy) = mdir(act, 0); ax += dx; ay += dy; pa = Some(act);
    }
    b.fill(0); b[9 * 16 + 15] = 1; b[(ay * 16 + ax) as usize] = 1;
    let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
}

// ---------- 1. Event-driven 2D parity & single-core wall-clock benchmarks ----------
#[derive(Clone, Serialize)] pub struct Parity2dSeed { pub seed: u64, pub action_diffs: usize, pub ticks: usize }
#[derive(Clone, Serialize)] pub struct SpeedupSummary {
    pub tool_us_off: f64, pub tool_us_on: f64, pub tool_speedup: f64, pub tool_tp_diffs: usize,
    pub quiet_us_off: f64, pub quiet_us_on: f64, pub quiet_speedup: f64,
    pub stream64_us_off: f64, pub stream64_us_on: f64, pub stream64_speedup: f64,
}

fn sim_p2d_tool(seed: u64, mode: Mode, ed: bool, ticks: usize) -> (f64, Vec<u16>) {
    let mut c = CoreConfig::new(16, 10, 4, seed); c.base_hold = 1; c.graph_mode = mode; c.use_2d_planner = true; c.use_event_driven = ed;
    let mut ag = Agent::new(c).unwrap();
    let (mut buf, mut ax, mut ay, mut bx, mut by, mut pa, mut cu, mut acts, t0) = (vec![0u8; 160], 4i32, 2i32, 6i32, 4i32, None, 0.0f32, Vec::with_capacity(ticks), Instant::now());
    for t in 0..ticks {
        buf.fill(0); for y in 3..=6 { buf[(y * 16 + 8) as usize] = 1; }
        for dy in 0..2 { for dx in 0..2 { buf[((4 + dy) * 16 + 13 + dx) as usize] = 1; } }
        buf[(by * 16 + bx) as usize] = 1; buf[(ay * 16 + ax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &buf); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (act, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: cu, effort: 0.0 }, true).unwrap();
        acts.push(act); cu = 0.0; let (dx, dy) = mdir(act, 0); let (nx, ny) = (ax + dx, ay + dy);
        let sol = |x: i32, y: i32| x < 0 || y < 0 || x >= 16 || y >= 10 || (x == 8 && (3..=6).contains(&y)) || ((13..=14).contains(&x) && (4..=5).contains(&y));
        if !sol(nx, ny) { if (nx, ny) == (bx, by) { if !sol(bx + dx, by + dy) { bx += dx; by += dy; ax = nx; ay = ny; } } else { ax = nx; ay = ny; } }
        if CARD4.iter().any(|&(ox, oy)| (13..=14).contains(&(bx + ox)) && (4..=5).contains(&(by + oy))) { cu = 1.0; bx = 6; by = 4; ax = 4; ay = 2; }
        pa = Some(act);
    }
    (1e6 * t0.elapsed().as_secs_f64() / ticks as f64, acts)
}

fn run_parity2d(seed: u64, mode: Mode) -> Parity2dSeed {
    let (_, a0) = sim_p2d_tool(seed, mode, false, 2_000);
    let (_, a1) = sim_p2d_tool(seed, mode, true, 2_000);
    Parity2dSeed { seed, action_diffs: a0.iter().zip(&a1).filter(|(x, y)| x != y).count(), ticks: 2_000 }
}

fn bench_quiet2d(seed: u64, mode: Mode, ed: bool, ticks: usize) -> f64 {
    let mut c = CoreConfig::new(16, 10, 4, seed); c.base_hold = 1; c.graph_mode = mode; c.use_2d_planner = true; c.use_event_driven = ed;
    let mut ag = Agent::new(c).unwrap();
    let (mut buf, mut ax, mut ay, mut pa, t0) = (vec![0u8; 160], 4i32, 4i32, None, Instant::now());
    for t in 0..ticks {
        buf.fill(0); for y in 2..=7 { buf[(y * 16 + 8) as usize] = 1; }
        buf[2 * 16 + 12] = 1; buf[2 * 16 + 13] = 1; buf[3 * 16 + 12] = 1; buf[3 * 16 + 13] = 1; buf[(ay * 16 + ax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &buf); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (act, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        if t % 10 == 0 { let (dx, dy) = mdir(act, 0); ax = (ax + dx).clamp(1, 6); ay = (ay + dy).clamp(1, 8); pa = Some(act); } else { pa = None; }
    }
    1e6 * t0.elapsed().as_secs_f64() / ticks as f64
}

// ---------- 2. Sparse 64-channel stream ----------
#[derive(Clone, Serialize)] pub struct Sparse64Seed { pub seed: u64, pub target_auth: f32, pub noise_auth: f32, pub dark_max_auth: f32 }

fn run_sparse64(seed: u64, mode: Mode, ed: bool) -> (f64, Sparse64Seed) {
    const TICKS: usize = 3_000;
    let mut c = CoreConfig::new(4, 4, 4, seed + 0x6464); c.base_hold = 1; c.graph_mode = mode;
    c.stream_channels = 64; c.stream_max_lag = 4; c.use_stream_conj = false; c.use_stream_recruit = true; c.use_event_driven = ed;
    let mut ag = Agent::new(c).unwrap(); ag.reconnect_multimodal(None, Some(&[0; 64])).unwrap();
    let (mut r, mut o, mut p0, mut p1, mut pa, t0) = (seed ^ 0x6464, vec![0u8; 64], 0u8, 0u8, None, Instant::now());
    for _ in 0..TICKS {
        o.fill(0);
        let (e0, e1) = ((nu(&mut r) & 1) as u8, (nu(&mut r) & 1) as u8);
        let y = if let Some(a) = pa { p0 ^ p1 ^ ((a & 1) as u8) } else { 0 };
        o[3] = e0; o[17] = e1; o[41] = y; o[55] = (nu(&mut r) & 1) as u8; p0 = e0; p1 = e1;
        let _ = ag.step_multimodal(StepInput { frame: None, prev_action: pa, utility: 0.0, effort: 0.0 }, Some(&o), true).unwrap();
        pa = Some((nu(&mut r) % 4) as u16);
    }
    let dt = 1e6 * t0.elapsed().as_secs_f64() / TICKS as f64;
    let (rc, st) = (ag.stream_recruit().unwrap(), ag.stream().unwrap());
    let dark_max_auth = (0..64usize).filter(|&i| ![3, 17, 41, 55].contains(&i)).map(|i| rc.max_authority(i).max(st.max_authority(i))).fold(0.0f32, f32::max);
    (dt, Sparse64Seed { seed, target_auth: rc.max_authority(41), noise_auth: rc.max_authority(55), dark_max_auth })
}

// ---------- 3. Graph-native CLS neural replay (12-shape Block-A rescue + live 2D choice + safety audits) ----------
#[derive(Clone, Serialize)]
pub struct ClsReplaySeed {
    pub seed: u64, pub block_a_on: f64, pub block_a_off: f64, pub block_a_sham: f64,
    pub all12_on: f64, pub all12_off: f64, pub all12_sham: f64,
    pub live_2d_on: f64, pub live_2d_off: f64, pub live_2d_sham: f64,
    pub blank_accepted: u64, pub retracted_accepted: u64, pub replay_action_updates_delta: u64, pub frozen_learn_false_replay: u64,
    pub wall_probe_agency_auth: f32, pub wall_probe_graph_events: u64,
}

fn run_cls_replay(seed: u64, mode: Mode) -> ClsReplaySeed {
    const SHAPES: [([usize; 6], usize, f32); 12] = [
        ([0, 1, 2, 4, 0, 0], 4,  1.0), ([0, 1, 2, 5, 0, 0], 4, -1.0), ([0, 4, 8, 9, 0, 0], 4,  1.0), ([0, 4, 8, 1, 0, 0], 4, -1.0),
        ([0, 1, 5, 6, 0, 0], 4,  1.0), ([0, 4, 5, 9, 0, 0], 4, -1.0), ([0, 1, 2, 3, 6, 0], 5, -1.0), ([0, 1, 2, 3, 4, 0], 5,  1.0),
        ([0, 4, 8, 12, 9, 0], 5, -1.0), ([0, 4, 8, 12, 5, 0], 5,  1.0), ([0, 1, 4, 5, 6, 0], 5, -1.0), ([0, 1, 4, 5, 9, 0], 5,  1.0),
    ];
    let run_arm = |arm: u8| -> (f64, f64, f64, u64, u64, u64) {
        let mut c = CoreConfig::new(16, 10, 4, seed + 0x6401); c.base_hold = 1; c.graph_mode = mode; c.use_neural_replay = arm == 1; c.use_wm_zone = false;
        let mut ag = Agent::new(c).unwrap(); warmup_room_post(&mut ag, seed + 0x6401);
        let blk = if arm == 1 { ag.replay_consolidate(20) } else { 0 };
        for pass in 0..2usize {
            let rng_s = if pass == 0 { 0..12 } else { 6..12 };
            for si in rng_s { let (ref cells, len, u) = SHAPES[si]; contact_shape(&mut ag, &to_patch(cells, len), u, si + pass); }
        }
        let (au0, mut b) = (ag.agency().action_updates, vec![0u8; 160]);
        b[9 * 16 + 15] = 1; b[4 * 16 + 6] = 1; ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
        let rp0 = ag.episodic().replay_pulses;
        for _ in 0..10 { let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, false).unwrap(); }
        let frz = ag.episodic().replay_pulses.saturating_sub(rp0);
        for _ in 0..240 { let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap(); }
        if arm == 2 { let _ = ag.replay_consolidate_sham(240); }
        let au_delta = ag.agency().action_updates.saturating_sub(au0);
        let (mut a_ok, mut tot_ok) = (0u32, 0u32);
        for (si, &(ref cells, len, u)) in SHAPES.iter().enumerate() {
            if ag.query_cortical_val(&to_patch(cells, len)).0 * u > 0.15 { tot_ok += 1; if si < 6 { a_ok += 1; } }
        }
        ag.set_use_episodic(false);
        let mut live_net = 0.0f64;
        for pos_i in [0usize, 2, 4] {
            for neg_i in [1usize, 3, 5] {
                let (pp, np) = (to_patch(&SHAPES[pos_i].0, SHAPES[pos_i].1), to_patch(&SHAPES[neg_i].0, SHAPES[neg_i].1));
                for swap in [false, true] {
                    let (pos_p, neg_p) = if swap { ((11usize, 1usize), (11usize, 6usize)) } else { ((11, 6), (11, 1)) };
                    let (mut ax, mut ay, mut pa) = (6i32, 4i32, None);
                    for t in 0..45usize {
                        b.fill(0); b[9 * 16 + 15] = 1; draw_patch(&mut b, &pp, pos_p.0, pos_p.1); draw_patch(&mut b, &np, neg_p.0, neg_p.1); b[(ay * 16 + ax) as usize] = 1;
                        let fr = SensoryInput::new(16, 10, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
                        let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, false).unwrap();
                        let (dx, dy) = mdir(a, 0); ax = (ax + dx).clamp(0, 15); ay = (ay + dy).clamp(0, 9); pa = Some(a);
                        let in_p = |ox: usize, oy: usize, pat: &[u8; PATCH_DIM]| ax >= ox as i32 && ax < ox as i32 + 4 && ay >= oy as i32 && ay < oy as i32 + 4 && pat[(ay as usize - oy) * 4 + (ax as usize - ox)] != 0;
                        if in_p(pos_p.0, pos_p.1, &pp) { live_net += 1.0; break; }
                        if in_p(neg_p.0, neg_p.1, &np) { live_net -= 1.0; break; }
                    }
                }
            }
        }
        (f64::from(a_ok) / 6.0, f64::from(tot_ok) / 12.0, live_net / 3.0, blk, au_delta, frz)
    };
    let (block_a_on, all12_on, live_2d_on, blank_accepted, replay_action_updates_delta, frozen_learn_false_replay) = run_arm(1);
    let (block_a_off, all12_off, live_2d_off, ..) = run_arm(0);
    let (block_a_sham, all12_sham, live_2d_sham, ..) = run_arm(2);
    // Retracted trace suppression audit + ExpectedWall probe (zero-contact agent cannot fabricate body/motor knowledge!).
    let mut c2 = CoreConfig::new(16, 10, 4, seed + 0x6499); c2.base_hold = 1; c2.graph_mode = mode; c2.use_neural_replay = true; c2.use_wm_zone = false;
    let mut ag2 = Agent::new(c2).unwrap(); warmup_room_post(&mut ag2, seed + 0x6499);
    let p0 = to_patch(&SHAPES[0].0, SHAPES[0].1);
    contact_shape(&mut ag2, &p0, 1.0, 0); contact_shape(&mut ag2, &p0, -1.0, 1);
    let retracted_accepted = ag2.replay_consolidate(40);
    let mut cw = CoreConfig::new(16, 10, 4, seed + 0x649e); cw.base_hold = 1; cw.graph_mode = mode; cw.use_neural_replay = true;
    let mut aw = Agent::new(cw).unwrap(); let _ = aw.replay_consolidate(40);
    ClsReplaySeed { seed, block_a_on, block_a_off, block_a_sham, all12_on, all12_off, all12_sham, live_2d_on, live_2d_off, live_2d_sham, blank_accepted, retracted_accepted, replay_action_updates_delta, frozen_learn_false_replay, wall_probe_agency_auth: aw.agency().local_gate.authority(), wall_probe_graph_events: aw.graph_events() }
}

// ---------- 4. 1-pixel occluded generalization (CLS complementary division of labor) ----------
#[derive(Clone, Serialize)] pub struct OccGenSeed { pub seed: u64, pub occ_on: f64, pub occ_sham: f64, pub dg_occ: f64 }

fn run_occ_gen(seed: u64, mode: Mode) -> OccGenSeed {
    const SHAPES: [([usize; 6], usize, f32); 8] = [
        ([0, 1, 2, 3, 4, 0], 5,  1.0), ([0, 4, 8, 12, 13, 0], 5, -1.0), ([0, 1, 5, 9, 10, 0], 5,  1.0), ([0, 4, 5, 6, 10, 0], 5, -1.0),
        ([0, 1, 2, 6, 10, 14], 6,  1.0), ([0, 1, 4, 8, 9, 10], 6, -1.0), ([0, 1, 5, 6, 7, 11], 6,  1.0), ([0, 4, 5, 9, 13, 12], 6, -1.0),
    ];
    let run_arm = |sham: bool| -> (f64, f64) {
        let mut c = CoreConfig::new(16, 10, 4, seed + 0x6404); c.base_hold = 1; c.graph_mode = mode; c.use_neural_replay = !sham; c.use_wm_zone = false;
        let mut ag = Agent::new(c).unwrap(); warmup_room_post(&mut ag, seed + 0x6404);
        for (si, &(ref cells, len, u)) in SHAPES.iter().enumerate() { contact_shape(&mut ag, &to_patch(cells, len), u, si); }
        let mut b = vec![0u8; 160]; b[9 * 16 + 15] = 1; b[4 * 16 + 6] = 1; ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
        for _ in 0..120 { let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap(); }
        if sham { let _ = ag.replay_consolidate_sham(120); }
        let (mut ok, mut dg, mut tot) = (0u32, 0u32, 0u32);
        for &(ref cells, len, u) in &SHAPES {
            for k in 0..len {
                let mut po = to_patch(cells, len); po[cells[k]] = 0; tot += 1;
                if ag.query_cortical_val(&po).0 * u > 0.15 { ok += 1; }
                let (ev, ec) = ag.query_episode(&ag.current_episode_key(&po));
                if ec >= 0.25 && ev * u > 0.15 { dg += 1; }
            }
        }
        (f64::from(ok) / f64::from(tot), f64::from(dg) / f64::from(tot))
    };
    let ((occ_on, dg_occ), (occ_sham, _)) = (run_arm(false), run_arm(true));
    OccGenSeed { seed, occ_on, occ_sham, dg_occ }
}

// ---------- 5. RO/Ckpt/NoBody/Cross/Pong regression ----------
#[derive(Clone, Serialize)] pub struct RoCkpt64Seed { pub seed: u64, pub ok: bool, pub detail: String }
#[derive(Clone, Serialize)] pub struct NoBody64Seed { pub seed: u64, pub max_auth: f32, pub replay_acc: u64 }
#[derive(Clone, Serialize)] pub struct Cross64Seed { pub seed: u64, pub true_self_frac: f64, pub wrong_on_dist: f64, pub end_local_auth: f32, pub ed_action_diffs: usize }

fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkpt64Seed {
    let mut cfg = CoreConfig::new(16, 10, 4, seed + 0x6450);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = 4; cfg.stream_max_lag = 5;
    cfg.use_stream_conj = true; cfg.use_stream_cross = true; cfg.use_stream_recruit = true; cfg.use_stream_planner = true;
    cfg.bridge_2d_to_stream = true; cfg.use_2d_planner = true; cfg.use_body_slots = true; cfg.use_event_driven = true; cfg.use_neural_replay = true;
    let mut a = Agent::new(cfg).unwrap();
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0]), true).is_ok()
        || a.query_plan_2d(SensoryInput::new(15, 10, &b[..150])).is_ok()
        || a.save_bytes().unwrap() != s0 { return RoCkpt64Seed { seed, ok: false, detail: "invalid mutated".into() }; }
    for t in 0..10u8 { b.fill(0); b[82 + usize::from(t & 1)] = 1; b[88] = 1; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: f32::from(t == 5), effort: 0.1 }, Some(&[t & 1, 0, 1, 0]), true).unwrap(); }
    let pl = a.planner2d().unwrap();
    if (a.agency().action_updates, a.agency().body_slots_len() as u64, a.tool().action_updates(), pl.tool_updates(), pl.unlock_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates(), a.stream_recruit().unwrap().action_updates(), a.stream_goal().unwrap().action_updates()) != (0, 0, 0, 0, 0, 0, 0, 0, 0, 0) {
        return RoCkpt64Seed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    for t in 0..120usize { b.fill(0); b[80 + (t % 12)] = 1; b[34] = 1; b[35] = 1; let o = [u8::from(t & 1 == 0), u8::from((t * 3) & 1 == 0), u8::from((t * 7) % 3 == 0), 0]; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: f32::from(o[2]), effort: 0.02 }, Some(&o), true).unwrap(); }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let _ = (a.query_plan_2d(SensoryInput::new(16, 10, &b)).unwrap(), a.query_plan_stream(3).unwrap(), a.query_episode(&a.current_episode_key(&patch)), a.query_cortical_val(&patch));
    for c in 0..4u16 { let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap()); }
    if a.save_bytes().unwrap() != snap { return RoCkpt64Seed { seed, ok: false, detail: "query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        b.fill(0); b[80 + ((t + 5) % 13)] = 1; b[34] = 1; let sv = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 5 == 0), 0];
        if t == 22 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); continue; }
        let (fr, so) = match t { 6..=8 => (None, Some(&sv[..])), 12..=14 => (Some(SensoryInput::new(16, 10, &b)), None), 18 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&sv[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 19 && t != 23).then_some((t % 4) as u16), utility: f32::from(sv[0]), effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { return RoCkpt64Seed { seed, ok: false, detail: format!("diverged at t={t}") }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt64Seed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkpt64Seed { seed, ok: true, detail: "ok".into() }
}

fn run_nobody64(seed: u64, mode: Mode) -> NoBody64Seed {
    let mut c = CoreConfig::new(16, 9, 4, seed + 0x6451); c.base_hold = 1; c.graph_mode = mode; c.use_event_driven = true; c.use_neural_replay = true; c.use_body_slots = true;
    let mut ag = Agent::new(c).unwrap();
    let (mut r, mut bx, mut by, mut b, mut pa, mut mx) = (seed ^ 0x6451, 3i32, 4i32, vec![0u8; 144], None, 0.0f32);
    for t in 0..600usize {
        b.fill(0); b[(by * 16 + bx) as usize] = 1;
        let fr = SensoryInput::new(16, 9, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        mx = mx.max(ag.agency().local_gate.authority());
        let (dx, dy) = mdir((nu(&mut r) % 4) as u16, 0); bx = (bx + dx).clamp(0, 15); by = (by + dy).clamp(0, 8); pa = Some(a);
    }
    NoBody64Seed { seed, max_auth: mx, replay_acc: ag.episodic().replay_accepted }
}

fn step_ball(b: &mut (i32, i32, i32, i32), solid: &impl Fn(i32, i32) -> bool) {
    let (hx, hy) = (b.2 != 0 && solid(b.0 + b.2, b.1), b.3 != 0 && solid(b.0, b.1 + b.3));
    if hx { b.2 = -b.2; }
    if hy { b.3 = -b.3; }
    if !hx && !hy && solid(b.0 + b.2, b.1 + b.3) { b.2 = -b.2; b.3 = -b.3; }
    if !solid(b.0 + b.2, b.1 + b.3) { b.0 += b.2; b.1 += b.3; }
}

fn sim_cross64(seed: u64, mode: Mode, ed: bool) -> (f64, f64, f32, Vec<u16>) {
    let (w, h, rot) = (16i32, 10i32, (seed % 2) as u16);
    let wall = |x: i32, y: i32| (x == 5 && (3..=5).contains(&y)) || (x == 11 && (4..=6).contains(&y));
    let solid = |x: i32, y: i32| x < 0 || y < 0 || x >= w || y >= h || wall(x, y);
    let mut rng = seed.wrapping_add(0x3602).max(1);
    let (mut bd, mut bc, mut body) = ((2, 2, 1, 1), (12, 7, -1, 0), (8, 5));
    let mut c = CoreConfig::new(w as u16, h as u16, 4, seed); c.base_hold = 1; c.graph_mode = mode; c.use_event_driven = ed;
    let mut ag = Agent::new(c).unwrap();
    let (mut buf, mut pa, mut ok, mut tot, mut wd, mut acts) = (vec![0u8; (w * h) as usize], None, 0u64, 0u64, 0u64, Vec::with_capacity(2_048));
    for t in 0..2_048usize {
        buf.fill(0); for y in 0..h { for x in 0..w { if wall(x, y) { buf[(y * w + x) as usize] = 1; } } }
        buf[(bd.1 * w + bd.0) as usize] = 1; buf[(bc.1 * w + bc.0) as usize] = 1; buf[(body.1 * w + body.0) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let (ag_act, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        acts.push(ag_act);
        if t >= 128 {
            tot += 1;
            let sc = ag.self_center_2x();
            if sc == Some(((body.0 * 2) as i16, (body.1 * 2) as i16)) { ok += 1; }
            else if sc == Some(((bd.0 * 2) as i16, (bd.1 * 2) as i16)) || sc == Some(((bc.0 * 2) as i16, (bc.1 * 2) as i16)) { wd += 1; }
        }
        let act = if nu(&mut rng) % 100 < 20 { (nu(&mut rng) % 4) as u16 } else { ag_act };
        let (dx, dy) = mdir(act, rot);
        if !solid(body.0 + dx, body.1 + dy) { body = (body.0 + dx, body.1 + dy); }
        step_ball(&mut bd, &solid); step_ball(&mut bc, &solid); pa = Some(act);
    }
    (ok as f64 / tot.max(1) as f64, wd as f64 / tot.max(1) as f64, ag.agency().local_gate.authority(), acts)
}

fn run_cross64(seed: u64, mode: Mode) -> Cross64Seed {
    let (true_self_frac, wrong_on_dist, end_local_auth, a_on) = sim_cross64(seed, mode, true);
    let (_, _, _, a_off) = sim_cross64(seed, mode, false);
    let ed_action_diffs = a_on.iter().zip(&a_off).filter(|(x, y)| x != y).count();
    Cross64Seed { seed, true_self_frac, wrong_on_dist, end_local_auth, ed_action_diffs }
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

fn measure_single_core_speedups(mode: Mode) -> SpeedupSummary {
    let (mut tool_us_off, mut tool_us_on, mut tool_tp_diffs) = (0.0f64, 0.0f64, 0usize);
    for &s in &SEEDS[0..3] {
        let (u0, a0) = sim_p2d_tool(s, mode, false, 4_096);
        let (u1, a1) = sim_p2d_tool(s, mode, true, 4_096);
        tool_us_off += u0 / 3.0; tool_us_on += u1 / 3.0;
        tool_tp_diffs += a0.iter().zip(&a1).filter(|(x, y)| x != y).count();
    }
    let quiet_us_off = bench_quiet2d(SEEDS[1], mode, false, 8_192);
    let quiet_us_on = bench_quiet2d(SEEDS[1], mode, true, 8_192);
    let (stream64_us_off, _) = run_sparse64(SEEDS[2], mode, false);
    let (stream64_us_on, _) = run_sparse64(SEEDS[2], mode, true);
    SpeedupSummary { tool_us_off, tool_us_on, tool_speedup: tool_us_off / tool_us_on.max(1e-9), tool_tp_diffs, quiet_us_off, quiet_us_on, quiet_speedup: quiet_us_off / quiet_us_on.max(1e-9), stream64_us_off, stream64_us_on, stream64_speedup: stream64_us_off / stream64_us_on.max(1e-9) }
}

#[derive(Serialize)]
struct ModeStage64 { mode: String, parity2d: Vec<Parity2dSeed>, sparse64: Vec<Sparse64Seed>, cls: Vec<ClsReplaySeed>, occ: Vec<OccGenSeed>, ro: Vec<RoCkpt64Seed>, no_body: Vec<NoBody64Seed>, cross: Vec<Cross64Seed>, arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64>, speedups: SpeedupSummary }
#[derive(Serialize)]
struct Stage64Report { prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64, gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>, probes_spiking: Vec<String>, probes_scalar: Vec<String>, spiking_binary: ModeStage64, sparse_scalar_ref: ModeStage64, throughput_single_core: Vec<TpRow> }

fn eval_gates(m: &ModeStage64) -> Vec<GateRow> {
    let sp = &m.speedups;
    let p_ok = m.parity2d.iter().filter(|x| x.action_diffs == 0).count();
    let g1 = p_ok == 12 && sp.tool_tp_diffs == 0 && sp.tool_speedup >= 3.0 && sp.tool_us_on <= 180.0 && sp.quiet_speedup >= 2.5 && sp.quiet_us_on <= 0.65 * sp.tool_us_on;

    let s64_ok = m.sparse64.iter().filter(|x| x.target_auth >= 0.85 && x.noise_auth <= 0.10 && x.dark_max_auth == 0.0).count();
    let g2 = s64_ok == 12 && sp.stream64_speedup >= 6.0;

    let cls_ok = m.cls.iter().filter(|x| x.block_a_on >= 0.80 && x.block_a_on >= x.block_a_off + 0.25 && x.block_a_on >= x.block_a_sham + 0.25 && x.all12_on >= 0.80 && x.live_2d_on >= 4.0 && x.live_2d_on >= x.live_2d_off + 2.0 && x.live_2d_on > x.live_2d_sham).count();
    let (ma_on, ma_off, ma_sh) = (mean(m.cls.iter().map(|x| x.block_a_on)), mean(m.cls.iter().map(|x| x.block_a_off)), mean(m.cls.iter().map(|x| x.block_a_sham)));
    let (ml_on, ml_off, ml_sh) = (mean(m.cls.iter().map(|x| x.live_2d_on)), mean(m.cls.iter().map(|x| x.live_2d_off)), mean(m.cls.iter().map(|x| x.live_2d_sham)));
    let aud_ok = m.cls.iter().filter(|x| x.blank_accepted == 0 && x.retracted_accepted == 0 && x.replay_action_updates_delta == 0 && x.frozen_learn_false_replay == 0).count();
    let g3 = cls_ok >= 10 && ma_on >= 0.85 && ma_on >= ma_off + 0.35 && ml_on >= 4.5 && ml_on >= ml_off + 2.5 && aud_ok == 12;

    let occ_ok = m.occ.iter().filter(|x| x.occ_on >= 0.75 && x.occ_on >= x.occ_sham + 0.20 && x.occ_on >= x.dg_occ + 0.50).count();
    let (mo_on, mo_sh, mo_dg) = (mean(m.occ.iter().map(|x| x.occ_on)), mean(m.occ.iter().map(|x| x.occ_sham)), mean(m.occ.iter().map(|x| x.dg_occ)));
    let g4 = occ_ok >= 10 && mo_on >= 0.80 && mo_dg <= 0.15;

    let ro_ok = m.ro.iter().filter(|x| x.ok).count();
    let nb_ok = m.no_body.iter().filter(|x| x.max_auth == 0.0 && x.replay_acc == 0).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.85 && x.wrong_on_dist <= 0.08 && x.end_local_auth >= 0.70).count();
    let (wbt, wbf) = (mean(m.arcade_wb.iter().map(|x| x.rate_2h)), mean(m.arcade_wb_notool.iter().copied()));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    let g5 = ro_ok == 12 && nb_ok == 12 && cr_ok >= 10 && wbt >= 0.45 && md == 0.0;

    vec![
        GateRow { id: "S64_event_driven_2d_exact_speedup".into(), pass: g1, detail: format!("parity={p_ok}/12 (tp_diffs={}) | tool={:.1}->{:.1} us/t ({:.2}x) | quiet={:.1}->{:.1} us/t ({:.2}x)", sp.tool_tp_diffs, sp.tool_us_off, sp.tool_us_on, sp.tool_speedup, sp.quiet_us_off, sp.quiet_us_on, sp.quiet_speedup) },
        GateRow { id: "S64_event_driven_sparse_64ch_stream".into(), pass: g2, detail: format!("64ch={s64_ok}/12 (auth={:.2} noise={:.4} dark={:.4}) | {:.1}->{:.1} us/t ({:.2}x)", mean(m.sparse64.iter().map(|x| f64::from(x.target_auth))), mean(m.sparse64.iter().map(|x| f64::from(x.noise_auth))), m.sparse64.iter().map(|x| x.dark_max_auth).fold(0.0f32, f32::max), sp.stream64_us_off, sp.stream64_us_on, sp.stream64_speedup) },
        GateRow { id: "S64_graph_native_cls_neural_replay".into(), pass: g3, detail: format!("cls={cls_ok}/12 (blkA={ma_on:.3} vs off={ma_off:.3} vs sham={ma_sh:.3} | all12={:.3} | live2D={ml_on:+.2} vs off={ml_off:+.2} vs sham={ml_sh:+.2}) | audit={aud_ok}/12", mean(m.cls.iter().map(|x| x.all12_on))) },
        GateRow { id: "S64_cls_1px_occluded_generalization".into(), pass: g4, detail: format!("occ={occ_ok}/12 (on={mo_on:.3} vs sham={mo_sh:.3} vs dg_only={mo_dg:.3})") },
        GateRow { id: "S64_ro_ckpt_and_core_regression".into(), pass: g5, detail: format!("ro={ro_ok}/12 | no_body_s64={nb_ok}/12 (mx={:.4}) | cross_ed={cr_ok}/12 ({:.4}, ed_diffs={}) | arcade_wb={wbt:.4} vs {wbf:.4} (diff={md:.6})", m.no_body.iter().map(|x| x.max_auth).fold(0.0f32, f32::max), mean(m.cross.iter().map(|x| x.true_self_frac)), m.cross.iter().map(|x| x.ed_action_diffs).sum::<usize>()) },
    ]
}

fn fmt_probes(m: &ModeStage64) -> Vec<String> {
    vec![format!("S64_replay_zero_motor_fabrication_probe: max_agency_auth={:.4}, max_graph_events={} (ExpectedWall: replay never fabricates unexperienced body/motor transitions)", m.cls.iter().map(|x| x.wall_probe_agency_auth).fold(0.0f32, f32::max), m.cls.iter().map(|x| x.wall_probe_graph_events).max().unwrap_or(0))]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage64 {
    let parity2d = pmap(&SEEDS, th, |&s| run_parity2d(s, mode));
    let sparse64 = pmap(&SEEDS, th, |&s| run_sparse64(s, mode, true).1);
    let cls = pmap(&SEEDS, th, |&s| run_cls_replay(s, mode));
    let occ = pmap(&SEEDS, th, |&s| run_occ_gen(s, mode));
    let ro = pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode));
    let no_body = pmap(&SEEDS, th, |&s| run_nobody64(s, mode));
    let cross = pmap(&SEEDS, th, |&s| run_cross64(s, mode));
    let arcade_wb = pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false));
    let arcade_wb_notool = pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode));
    // Measure single-core wall-clock speedups strictly sequentially AFTER parallel tasks finish (zero CPU contention!).
    let speedups = measure_single_core_speedups(mode);
    ModeStage64 { mode: label.into(), parity2d, sparse64, cls, occ, ro, no_body, cross, arcade_wb, arcade_wb_notool, speedups }
}

pub fn run_stage64(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        TpRow { mode: "SpikingBinary".into(), task: "planner2d_16x10_tool_ed".into(), ticks: 12_288, ticks_per_sec: 1e6 / sb.speedups.tool_us_on.max(1e-9), us_per_tick: sb.speedups.tool_us_on },
        TpRow { mode: "SpikingBinary".into(), task: "quiet_2d_90pct_ed".into(), ticks: 8_192, ticks_per_sec: 1e6 / sb.speedups.quiet_us_on.max(1e-9), us_per_tick: sb.speedups.quiet_us_on },
        TpRow { mode: "SpikingBinary".into(), task: "sparse_64ch_ed".into(), ticks: 3_000, ticks_per_sec: 1e6 / sb.speedups.stream64_us_on.max(1e-9), us_per_tick: sb.speedups.stream64_us_on },
        TpRow { mode: "SparseScalar".into(), task: "planner2d_16x10_tool_ed".into(), ticks: 12_288, ticks_per_sec: 1e6 / ss.speedups.tool_us_on.max(1e-9), us_per_tick: ss.speedups.tool_us_on },
    ];
    let report = Stage64Report { prereg_version: "stage6-4-v2-frozen-f85eaa3", prereg_commit: "f85eaa3", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(), gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss), probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss), spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 6.4 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<38} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<38} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<24} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
