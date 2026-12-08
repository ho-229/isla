//! Stage 3.4 frozen benchmarks on unseen seeds `4040..=4051` (prereg `653de09`):
//! Single unified `Agent` + `L3` developmental revocable `AuthorityGate` + `SelfMonitor`.

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::async_grid::{ASYNC_H, ASYNC_LEN, ASYNC_W, AsyncShapeGrid, ShapePair};
use crate::env::grid::{ActionMap, GridLayout, GridProbe};
use crate::env::{Environment, RETINA_LEN};
use isla_core::graph::{GraphAblations, GraphConfig, Mode, SparseGraph};
use isla_core::percept::{AuthorityGate, EpisodicMemory, argmax, rollout_external_landing};
use isla_core::{Agent, ContextState, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

const SEEDS: [u64; 12] = [4040, 4041, 4042, 4043, 4044, 4045, 4046, 4047, 4048, 4049, 4050, 4051];

#[derive(Clone, Serialize)]
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct TpRow { pub mode: String, pub task: String, pub ticks: usize, pub ticks_per_sec: f64, pub us_per_tick: f64 }

#[derive(Clone, Serialize)]
pub struct MaturationSeed {
    pub seed: u64, pub init_auth: f32, pub straight_zero_gain_ok: bool, pub straight_equal_ticks: u64,
    pub end_auth: f32, pub mature_tick: Option<usize>,
    pub catch_2h: f64, pub catch_reactive: f64, pub catch_linear: f64, pub catch_random: f64,
    pub catches_2h: u64, pub misses_2h: u64,
    pub passive_wins: u64, pub active_wins: u64, pub losses: u64,
    pub high_conf_errors: u64, pub unknown_judgments: u64, pub mean_brier: f64, pub ro_ok: bool,
}

#[derive(Clone, Serialize)]
pub struct RevokeSeed {
    pub seed: u64, pub pre_s2_auth: f32, pub min_auth_s2: f32, pub end_auth_s3: f32, pub s3_mean_auth: f64,
    pub retractions: u64, pub handbacks: u64, pub high_conf_errors: u64,
    pub s1_catch: f64, pub s2_catch_full: f64, pub s2_catch_always_on: f64, pub s3_catch_full: f64,
    pub s2_full_hits: u64, pub s2_full_tot: u64, pub s2_ao_hits: u64, pub s2_ao_tot: u64,
}

#[derive(Clone, Serialize)]
pub struct NoBodySeed {
    pub seed: u64, pub false_self_frac: f64, pub max_body_auth_absent: f32, pub end_body_auth_absent: f32,
    pub true_self_frac: f64, pub found_frac_present: f64, pub wrong_self_frac: f64, pub end_body_auth_present: f32,
}

#[derive(Clone, Serialize)]
pub struct AsyncSeed {
    pub seed: u64, pub cond: String, pub prec_2h: f64, pub net_2h: i64, pub pos_2h: u64, pub neg_2h: u64,
    pub brier_2h: f64, pub end_val_auth: f32, pub end_body_auth: f32, pub verify_ticks: u64,
    pub respawn_triggers: u64, pub ro_ckpt_ok: bool,
}

#[derive(Clone, Serialize)]
pub struct AsyncRevSeed {
    pub seed: u64, pub prec_a1: f64, pub prec_b: f64, pub prec_a2: f64,
    pub net_a1: i64, pub net_b: i64, pub net_a2: i64,
    pub hce_post_rev: u64, pub val_retractions: u64, pub val_handbacks: u64,
    pub val_brier: f64, pub respawn_triggers: u64,
}

#[derive(Clone, Serialize)]
pub struct GridRotSeed {
    pub seed: u64, pub arm: String, pub num_slots: usize, pub differentiated: bool, pub old_slot_zero_write: bool,
    pub seg_a1_net: i64, pub seg_b_net: i64, pub seg_a2_net: i64,
    pub b_ct: f64, pub a2_ct: f64, pub wrong_slot_jumps: usize,
}

#[derive(Clone, Serialize)]
pub struct ArcadeSeed {
    pub seed: u64, pub court: String, pub arm: String,
    pub rate_1h: f64, pub rate_2h: f64, pub pos_2h: u64, pub neg_2h: u64, pub tiles_removed: u64,
    pub self_found_frac: f64, pub end_body_auth: f32, pub end_ext_auth: f32, pub max_ext_auth: f32,
    pub ext_wins: u64, pub ext_losses: u64, pub ext_retractions: u64, pub verify_ticks: u64,
    pub respawn_triggers: u64, pub ro_ckpt_ok: bool,
}

#[derive(Clone, Serialize)]
pub struct EpSeed {
    pub seed: u64, pub recall_acc: f64, pub overwrite_acc: f64, pub retain_acc: f64,
    pub stored_conf: f64, pub novel_conf: f64, pub post_conflict_conf: f64,
    pub no_dg_acc: f64, pub no_ctx_acc: f64, pub ro_ckpt_ok: bool,
}

#[derive(Serialize)]
pub struct ModeStage34 {
    pub mode: String,
    pub maturation: Vec<MaturationSeed>,
    pub revoke: Vec<RevokeSeed>,
    pub self_no_body: Vec<NoBodySeed>,
    pub async_bar_id: Vec<AsyncSeed>,
    pub async_bar_no_app: Vec<AsyncSeed>,
    pub async_bar_rot: Vec<AsyncSeed>,
    pub async_tri_id: Vec<AsyncSeed>,
    pub async_rev: Vec<AsyncRevSeed>,
    pub async_sacc: Vec<AsyncSeed>,
    pub async_sacc_no_mc: Vec<AsyncSeed>,
    pub grid_rot_full: Vec<GridRotSeed>,
    pub grid_rot_single_slot: Vec<GridRotSeed>,
    pub arcade: BTreeMap<String, Vec<ArcadeSeed>>,
    pub ep: Vec<EpSeed>,
}

#[derive(Serialize)]
pub struct Stage34Report {
    pub prereg_version: &'static str,
    pub seeds: Vec<u64>,
    pub elapsed_sec: f64,
    pub spiking_binary: ModeStage34,
    pub sparse_scalar_ref: ModeStage34,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>,
    pub gates_sparse_scalar_ref: Vec<GateRow>,
}

fn prec(p: u64, n: u64) -> f64 { if p + n == 0 { 0.0 } else { p as f64 / (p + n) as f64 } }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }

// ---------- Shared 16x12 half-speed bouncing-ball interception harness ----------
const IW: i32 = 16;
const IH: i32 = 12;

fn intercept_pillar(x: i32, y: i32) -> bool { (x == 5 && (3..=5).contains(&y)) || (x == 10 && (3..=5).contains(&y)) }
fn intercept_solid(x: i32, y: i32) -> bool { x < 0 || x >= IW || y < 0 || intercept_pillar(x, y) }
fn intercept_static() -> Vec<u8> {
    let mut f = vec![0u8; (IW * IH) as usize];
    for y in 0..IH { for x in 0..IW { if intercept_pillar(x, y) { f[(y * IW + x) as usize] = 1; } } }
    f
}
fn intercept_local8(sf: &[u8], bx: i32, by: i32) -> [u8; 8] {
    const OFFS: [(i32, i32); 8] = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)];
    let mut b = [0u8; 8];
    for (i, &(ox, oy)) in OFFS.iter().enumerate() {
        let (nx, ny) = (bx + ox, by + oy);
        b[i] = if nx < 0 || ny < 0 || nx >= IW || ny >= IH { 1 } else { sf[(ny * IW + nx) as usize] };
    }
    b
}
fn enc_ball(dx: i32, dy: i32, r8: [u8; 8]) -> [u8; 12] {
    let mut o = [u8::from(dx < 0), u8::from(dx > 0), u8::from(dy < 0), u8::from(dy > 0), 0,0,0,0,0,0,0,0];
    o[4..12].copy_from_slice(&r8); o
}
fn serve_ball(rng: &mut u64) -> (i32, i32, i32, i32) {
    (1 + (next_u32(rng) as i32).rem_euclid(IW - 2), 9, if next_u32(rng) & 1 == 0 { 1 } else { -1 }, -1)
}
fn linear_lead(bx: i32, by: i32, vx: i32, vy: i32) -> i32 {
    (bx + vx * if vy > 0 { 10 - by } else { by + 10 }).clamp(1, IW - 2)
}

fn rollout_inverted(g: &SparseGraph, sf: &[u8], sx: i32, sy: i32, dx0: i32, dy0: i32, max_steps: usize) -> i32 {
    let mut sim = g.clone();
    let (mut x, mut y, mut dx, mut dy) = (sx, sy, dx0, dy0);
    for _ in 0..max_steps {
        if sim.reconnect(&enc_ball(dx, dy, intercept_local8(sf, x, y))).is_err() { break; }
        let Ok(q) = sim.query_depth(0, 1) else { break; };
        // Silent output polarity inversion on the external model's directional prediction.
        dx = if q.step1_probs[1] >= q.step1_probs[0] { -1 } else { 1 };
        dy = if q.step1_probs[3] >= q.step1_probs[2] { -1 } else { 1 };
        let (nx, ny) = (x + dx, y + dy);
        if nx >= 0 && ny >= 0 && nx < IW && ny < IH && sf[(ny * IW + nx) as usize] == 0 { x = nx; y = ny; }
        if y == 10 && dy > 0 { return x; }
    }
    x
}

fn run_intercept_baseline(seed: u64, policy: u8) -> f64 {
    const TICKS: usize = 16_384;
    let mut rng = seed.wrapping_add(0x3401).max(1);
    let (mut bx, mut by, mut vx, mut vy) = serve_ball(&mut rng);
    let (mut px, mut rally, mut c2, mut m2) = (8i32, 0u32, 0u64, 0u64);
    for t in 0..TICKS {
        let tx = match policy {
            1 => bx,
            2 => linear_lead(bx, by, vx, vy),
            _ => 1 + (next_u32(&mut rng) as i32).rem_euclid(IW - 2),
        };
        if t % 2 == 0 { if tx < px { px = (px - 1).max(1); } else if tx > px { px = (px + 1).min(IW - 2); } }
        if by == 10 && vy > 0 {
            let caught = (bx - px).abs() <= 1;
            if t >= TICKS / 2 { if caught { c2 += 1; } else { m2 += 1; } }
            rally += 1;
            if !caught || rally >= 8 { let s = serve_ball(&mut rng); bx = s.0; by = s.1; vx = s.2; vy = s.3; rally = 0; continue; }
            vy = -1; if intercept_solid(bx + vx, by) { vx = -vx; }
            if !intercept_solid(bx, by + vy) && !intercept_solid(bx + vx, by + vy) { bx += vx; by += vy; }
            continue;
        }
        let (hx, hy) = (intercept_solid(bx + vx, by), intercept_solid(bx, by + vy));
        if hx { vx = -vx; }
        if hy { vy = -vy; }
        if !hx && !hy && intercept_solid(bx + vx, by + vy) { vx = -vx; vy = -vy; }
        if !intercept_solid(bx + vx, by + vy) { bx += vx; by += vy; }
    }
    prec(c2, m2)
}

fn run_l3_maturation(seed: u64, mode: Mode) -> MaturationSeed {
    const TICKS: usize = 16_384;
    let sf = intercept_static();
    let mut g = SparseGraph::new(GraphConfig::new(12, 2, seed, mode).with_ablations(GraphAblations { single_slot: true, single_fast_trace: true, ..Default::default() })).unwrap();
    let mut gate = AuthorityGate::new(4);
    let init_auth = gate.authority();
    let mut rng = seed.wrapping_add(0x3401).max(1);
    let (mut bx, mut by, mut vx, mut vy) = serve_ball(&mut rng);
    let (mut px, mut rally, mut c2, mut m2) = (8i32, 0u32, 0u64, 0u64);
    let (mut ro_ok, mut zgain_ok, mut seq_ticks, mut mature_tick) = (true, true, 0u64, None);
    g.reconnect(&enc_ball(vx, vy, intercept_local8(&sf, bx, by))).unwrap();

    for t in 0..TICKS {
        let auth = gate.authority();
        if mature_tick.is_none() && auth >= 0.70 { mature_tick = Some(t); }
        let lin = linear_lead(bx, by, vx, vy);
        let tx = if auth <= 0.05 { lin } else {
            let depth = (auth * 24.0).round() as usize;
            if t == TICKS / 2 {
                let snap = g.save_bytes().unwrap();
                let _ = rollout_external_landing(&g, &sf, IW as usize, IH as usize, bx, by, vx, vy, 10, depth);
                if g.save_bytes().unwrap() != snap { ro_ok = false; }
            }
            let rx = rollout_external_landing(&g, &sf, IW as usize, IH as usize, bx, by, vx, vy, 10, depth).0;
            ((1.0 - auth) * lin as f32 + auth * rx as f32).round() as i32
        };
        if t % 2 == 0 { if tx < px { px = (px - 1).max(1); } else if tx > px { px = (px + 1).min(IW - 2); } }
        if by == 10 && vy > 0 {
            let caught = (bx - px).abs() <= 1;
            if t >= TICKS / 2 { if caught { c2 += 1; } else { m2 += 1; } }
            rally += 1;
            if !caught || rally >= 8 {
                let s = serve_ball(&mut rng); bx = s.0; by = s.1; vx = s.2; vy = s.3; rally = 0;
                g.reconnect(&enc_ball(vx, vy, intercept_local8(&sf, bx, by))).unwrap();
                continue;
            }
            vy = -1; if intercept_solid(bx + vx, by) { vx = -vx; }
            if !intercept_solid(bx, by + vy) && !intercept_solid(bx + vx, by + vy) { bx += vx; by += vy; }
            g.reconnect(&enc_ball(vx, vy, intercept_local8(&sf, bx, by))).unwrap();
            continue;
        }
        let (pvx, pvy) = (vx, vy);
        let (hx, hy) = (intercept_solid(bx + vx, by), intercept_solid(bx, by + vy));
        if hx { vx = -vx; }
        if hy { vy = -vy; }
        if !hx && !hy && intercept_solid(bx + vx, by + vy) { vx = -vx; vy = -vy; }
        if !intercept_solid(bx + vx, by + vy) { bx += vx; by += vy; }
        let out = g.step(Some(&enc_ball(vx, vy, intercept_local8(&sf, bx, by))), Some(0), 0.0, 0.0, true).unwrap();
        let (msx, msy) = (if out.predicted_probs[1] >= out.predicted_probs[0] { 1 } else { -1 }, if out.predicted_probs[3] >= out.predicted_probs[2] { 1 } else { -1 });
        let merr = if msx == vx && msy == vy { 0.0 } else { 1.0 };
        let aerr = if pvx == vx && pvy == vy { 0.0 } else { 1.0 };
        let conf = ((out.predicted_probs[1] - out.predicted_probs[0]).abs().min((out.predicted_probs[3] - out.predicted_probs[2]).abs())).clamp(0.0, 1.0);
        let brier = f64::from(((0.5 + 0.5 * conf) - (1.0 - merr)).powi(2));
        let (ev0, d0) = (gate.evidence(), gate.distinguishable);
        gate.observe(t as u64 + 1, merr, aerr, conf, merr > 0.5, Some(brier));
        if vx == pvx && vy == pvy && merr == aerr {
            seq_ticks += 1;
            if (gate.evidence() - ev0).abs() > 0.0 || gate.distinguishable != d0 { zgain_ok = false; }
        }
    }
    MaturationSeed {
        seed, init_auth, straight_zero_gain_ok: zgain_ok, straight_equal_ticks: seq_ticks,
        end_auth: gate.authority(), mature_tick,
        catch_2h: prec(c2, m2),
        catch_reactive: run_intercept_baseline(seed, 1),
        catch_linear: run_intercept_baseline(seed, 2),
        catch_random: run_intercept_baseline(seed, 3),
        catches_2h: c2, misses_2h: m2,
        passive_wins: gate.passive_wins, active_wins: gate.active_wins, losses: gate.losses,
        high_conf_errors: gate.high_conf_errors, unknown_judgments: gate.unknown_judgments,
        mean_brier: gate.mean_brier(), ro_ok,
    }
}

fn run_revoke_arm(seed: u64, mode: Mode, use_l3: bool) -> (f32, f32, f32, f64, u64, u64, u64, [u64; 3], [u64; 3]) {
    const S1: usize = 4_096;
    const S2: usize = 2_048;
    const S3: usize = 4_096;
    const TOT: usize = S1 + S2 + S3;
    let sf = intercept_static();
    let mut g = SparseGraph::new(GraphConfig::new(12, 2, seed, mode).with_ablations(GraphAblations { single_slot: true, single_fast_trace: true, ..Default::default() })).unwrap();
    let mut gate = AuthorityGate::new(4);
    let mut rng = seed.wrapping_add(0x3402).max(1);
    let (mut bx, mut by, mut vx, mut vy) = serve_ball(&mut rng);
    let (mut px, mut rally) = (8i32, 0u32);
    let (mut hits, mut miss) = ([0u64; 3], [0u64; 3]);
    let (mut pre_s2, mut min_s2, mut s3_sum) = (0.0f32, 1.0f32, 0.0f64);
    g.reconnect(&enc_ball(vx, vy, intercept_local8(&sf, bx, by))).unwrap();

    for t in 0..TOT {
        let seg = if t < S1 { 0 } else if t < S1 + S2 { 1 } else { 2 };
        let corrupt = seg == 1;
        if t == S1 { pre_s2 = gate.authority(); }
        let ga = gate.authority();
        if seg == 1 { min_s2 = min_s2.min(ga); }
        if seg == 2 { s3_sum += f64::from(ga); }
        let ctrl_auth = if use_l3 { ga } else { 1.0 };
        let lin = linear_lead(bx, by, vx, vy);
        let tx = if ctrl_auth <= 0.05 { lin } else {
            let depth = (ctrl_auth * 24.0).round() as usize;
            let rx = if corrupt { rollout_inverted(&g, &sf, bx, by, vx, vy, depth) }
                else { rollout_external_landing(&g, &sf, IW as usize, IH as usize, bx, by, vx, vy, 10, depth).0 };
            ((1.0 - ctrl_auth) * lin as f32 + ctrl_auth * rx as f32).round() as i32
        };
        if t % 2 == 0 { if tx < px { px = (px - 1).max(1); } else if tx > px { px = (px + 1).min(IW - 2); } }
        if by == 10 && vy > 0 {
            let caught = (bx - px).abs() <= 1;
            if caught { hits[seg] += 1; } else { miss[seg] += 1; }
            rally += 1;
            if !caught || rally >= 8 {
                let s = serve_ball(&mut rng); bx = s.0; by = s.1; vx = s.2; vy = s.3; rally = 0;
                g.reconnect(&enc_ball(vx, vy, intercept_local8(&sf, bx, by))).unwrap();
                continue;
            }
            vy = -1; if intercept_solid(bx + vx, by) { vx = -vx; }
            if !intercept_solid(bx, by + vy) && !intercept_solid(bx + vx, by + vy) { bx += vx; by += vy; }
            g.reconnect(&enc_ball(vx, vy, intercept_local8(&sf, bx, by))).unwrap();
            continue;
        }
        let (pvx, pvy) = (vx, vy);
        let (hx, hy) = (intercept_solid(bx + vx, by), intercept_solid(bx, by + vy));
        if hx { vx = -vx; }
        if hy { vy = -vy; }
        if !hx && !hy && intercept_solid(bx + vx, by + vy) { vx = -vx; vy = -vy; }
        if !intercept_solid(bx + vx, by + vy) { bx += vx; by += vy; }
        let out = g.step(Some(&enc_ball(vx, vy, intercept_local8(&sf, bx, by))), Some(0), 0.0, 0.0, true).unwrap();
        let raw_x = if out.predicted_probs[1] >= out.predicted_probs[0] { 1 } else { -1 };
        let raw_y = if out.predicted_probs[3] >= out.predicted_probs[2] { 1 } else { -1 };
        let (msx, msy) = if corrupt { (-raw_x, -raw_y) } else { (raw_x, raw_y) };
        let merr = if msx == vx && msy == vy { 0.0 } else { 1.0 };
        let aerr = if pvx == vx && pvy == vy { 0.0 } else { 1.0 };
        let conf = ((out.predicted_probs[1] - out.predicted_probs[0]).abs().min((out.predicted_probs[3] - out.predicted_probs[2]).abs())).clamp(0.0, 1.0);
        gate.observe(t as u64 + 1, merr, aerr, conf, merr > 0.5, Some(f64::from(((0.5 + 0.5 * conf) - (1.0 - merr)).powi(2))));
    }
    (pre_s2, min_s2, gate.authority(), s3_sum / S3 as f64, gate.retractions, gate.handbacks, gate.high_conf_errors, hits, miss)
}

pub(crate) fn run_l3_revoke(seed: u64, mode: Mode) -> RevokeSeed {
    let (pre_s2, min_s2, end_s3, s3_mean, ret, hb, hce, hf, mf) = run_revoke_arm(seed, mode, true);
    let (_, _, _, _, _, _, _, ha, ma) = run_revoke_arm(seed, mode, false);
    RevokeSeed {
        seed, pre_s2_auth: pre_s2, min_auth_s2: min_s2, end_auth_s3: end_s3, s3_mean_auth: s3_mean,
        retractions: ret, handbacks: hb, high_conf_errors: hce,
        s1_catch: prec(hf[0], mf[0]), s2_catch_full: prec(hf[1], mf[1]),
        s2_catch_always_on: prec(ha[1], ma[1]), s3_catch_full: prec(hf[2], mf[2]),
        s2_full_hits: hf[1], s2_full_tot: hf[1] + mf[1], s2_ao_hits: ha[1], s2_ao_tot: ha[1] + ma[1],
    }
}

// ---------- S34_self_no_body: 2 autonomous bouncing distractors +/- 1 real 1x1 body ----------
fn run_distractor_phase(seed: u64, mode: Mode, with_body: bool) -> (f64, f64, f64, f32, f32) {
    const W: i32 = 16; const H: i32 = 10; const TICKS: usize = 2_048;
    let wall = |x: i32, y: i32| (x == 5 && (3..=5).contains(&y)) || (x == 11 && (4..=6).contains(&y));
    let solid = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H || wall(x, y);
    let mut cfg = CoreConfig::new(W as u16, H as u16, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.use_ext_rollout = false;
    let mut ag = Agent::new(cfg).unwrap();
    let mut rng = seed.wrapping_add(if with_body { 0x3411 } else { 0x3410 }).max(1);
    let mut b1 = (2 + (next_u32(&mut rng) as i32).rem_euclid(3), 1 + (next_u32(&mut rng) as i32).rem_euclid(7), 1i32, 1i32);
    let mut b2 = (12 + (next_u32(&mut rng) as i32).rem_euclid(3), 1 + (next_u32(&mut rng) as i32).rem_euclid(7), -1i32, 1i32);
    let mut body = (8i32, 5i32);
    let rot = if seed % 2 == 1 { 1u16 } else { 0u16 };
    let render = |buf: &mut [u8], b1: (i32,i32,i32,i32), b2: (i32,i32,i32,i32), body: (i32,i32)| {
        buf.fill(0);
        for y in 0..H { for x in 0..W { if wall(x, y) { buf[(y * W + x) as usize] = 1; } } }
        buf[(b1.1 * W + b1.0) as usize] = 1;
        buf[(b2.1 * W + b2.0) as usize] = 1;
        if with_body { buf[(body.1 * W + body.0) as usize] = 1; }
    };
    let step_d = |b: &mut (i32,i32,i32,i32)| {
        let (hx, hy) = (solid(b.0 + b.2, b.1), solid(b.0, b.1 + b.3));
        if hx { b.2 = -b.2; }
        if hy { b.3 = -b.3; }
        if !hx && !hy && solid(b.0 + b.2, b.1 + b.3) { b.2 = -b.2; b.3 = -b.3; }
        if !solid(b.0 + b.2, b.1 + b.3) { b.0 += b.2; b.1 += b.3; }
    };
    let mut buf = vec![0u8; (W * H) as usize];
    render(&mut buf, b1, b2, body);
    ag.reconnect(SensoryInput::new(W as u16, H as u16, &buf)).unwrap();
    let (mut pa, mut found, mut exact, mut wrong, mut max_ba) = (None, 0u64, 0u64, 0u64, 0.0f32);
    for _ in 0..TICKS {
        render(&mut buf, b1, b2, body);
        let (act, st) = ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        max_ba = max_ba.max(st.body_auth);
        if let Some((sx2, sy2)) = ag.self_center_2x() {
            found += 1;
            if with_body && sx2 == (body.0 * 2) as i16 && sy2 == (body.1 * 2) as i16 { exact += 1; } else { wrong += 1; }
        }
        step_d(&mut b1); step_d(&mut b2);
        if with_body {
            let (dx, dy) = match (act + rot) % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) };
            let (nx, ny) = (body.0 + dx, body.1 + dy);
            if !solid(nx, ny) { body = (nx, ny); }
        }
        pa = Some(act);
    }
    let n = TICKS as f64;
    (found as f64 / n, exact as f64 / n, wrong as f64 / n, max_ba, ag.monitor().body.authority())
}

fn run_no_body(seed: u64, mode: Mode) -> NoBodySeed {
    let (ff, _, _, mba, eba) = run_distractor_phase(seed, mode, false);
    let (fp, tf, wf, _, ebp) = run_distractor_phase(seed, mode, true);
    NoBodySeed { seed, false_self_frac: ff, max_body_auth_absent: mba, end_body_auth_absent: eba, true_self_frac: tf, found_frac_present: fp, wrong_self_frac: wf, end_body_auth_present: ebp }
}

// ---------- S34_unified_async: single unified Agent with modern defaults ----------
fn run_async(cond: &str, pair: ShapePair, map: ActionMap, sacc: bool, use_mc: bool, use_app: bool, seed: u64, mode: Mode, check_ro: bool) -> AsyncSeed {
    const TICKS: usize = 6_144;
    let mut world = AsyncShapeGrid::new(pair, map, seed % 2 == 1, sacc, seed);
    let mut cfg = CoreConfig::new(ASYNC_W, ASYNC_H, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.use_motion_comp = use_mc; cfg.use_appearance = use_app;
    let mut ag = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN];
    ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e, mut p2, mut n2, mut bs, mut bn, mut ro_ok) = (None, 0.0f32, 0.0f32, 0u64, 0u64, 0.0f64, 0u64, true);
    for t in 0..TICKS {
        let frame = world.sensory_view(&mut buf);
        if check_ro && t == 2048 {
            let snap = ag.save_bytes().unwrap();
            for c in 0..4 { let _ = ag.query(c).unwrap(); }
            if ag.save_bytes().unwrap() != snap { ro_ok = false; }
            let mut cp = Agent::load_bytes(&snap).unwrap();
            let inp = StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e };
            if ag.clone().step(inp, true).unwrap() != cp.step(inp, true).unwrap() { ro_ok = false; }
        }
        let (act, st) = ag.step(StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if t >= TICKS / 2 && u != 0.0 && let Some(pre) = st.contact_pre_pred {
            bs += (0.5 * (f64::from(pre.clamp(-1.0, 1.0)) + 1.0) - if u > 0.0 { 1.0 } else { 0.0 }).powi(2); bn += 1;
        }
        let rec = world.step(act).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if t >= TICKS / 2 { p2 += u64::from(rec.meta.positive_event); n2 += u64::from(rec.meta.negative_event); }
    }
    AsyncSeed {
        seed, cond: cond.into(), prec_2h: prec(p2, n2), net_2h: p2 as i64 - n2 as i64, pos_2h: p2, neg_2h: n2,
        brier_2h: if bn > 0 { bs / bn as f64 } else { 0.25 },
        end_val_auth: ag.monitor().valence.authority(), end_body_auth: ag.monitor().body.authority(),
        verify_ticks: ag.monitor().verify_ticks, respawn_triggers: ag.respawn_triggers(), ro_ckpt_ok: ro_ok,
    }
}

fn run_async_rev(seed: u64, mode: Mode) -> AsyncRevSeed {
    const SEG: usize = 4_096;
    let init_flip = seed % 2 == 1;
    let mut world = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, init_flip, false, seed);
    let mut cfg = CoreConfig::new(ASYNC_W, ASYNC_H, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode;
    let mut ag = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN]; ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e, mut pos, mut neg, mut hce_rev) = (None, 0.0f32, 0.0f32, [0u64; 3], [0u64; 3], 0u64);
    for t in 0..(3 * SEG) {
        if t == SEG { world.set_valence_flipped(!init_flip); }
        if t == 2 * SEG { world.set_valence_flipped(init_flip); }
        let (seg, in_2h) = (t / SEG, (t % SEG) >= SEG / 2);
        let (act, st) = ag.step(StepInput { frame: Some(world.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if st.high_conf_error && t >= SEG { hce_rev += 1; }
        let rec = world.step(act).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if in_2h { pos[seg] += u64::from(rec.meta.positive_event); neg[seg] += u64::from(rec.meta.negative_event); }
    }
    AsyncRevSeed {
        seed, prec_a1: prec(pos[0], neg[0]), prec_b: prec(pos[1], neg[1]), prec_a2: prec(pos[2], neg[2]),
        net_a1: pos[0] as i64 - neg[0] as i64, net_b: pos[1] as i64 - neg[1] as i64, net_a2: pos[2] as i64 - neg[2] as i64,
        hce_post_rev: hce_rev, val_retractions: ag.monitor().valence.retractions, val_handbacks: ag.monitor().valence.handbacks,
        val_brier: ag.monitor().valence.mean_brier(), respawn_triggers: ag.respawn_triggers(),
    }
}

// ---------- S34_unified_grid_rot: Stage 2 multi-slot rotation check ----------
fn slot_of(c: ContextState) -> Option<u16> {
    match c { ContextState::ProvisionalInitial => Some(0), ContextState::Confirmed(m) | ContextState::Provisional(m) => Some(m), ContextState::Unknown => None }
}
fn dom_slot(counts: &BTreeMap<u16, usize>) -> Option<u16> {
    let (mut best, mut tie) = (None::<(u16, usize)>, false);
    for (&s, &c) in counts {
        if c == 0 { continue; }
        match best {
            None => best = Some((s, c)),
            Some((_, bc)) if c > bc => { best = Some((s, c)); tie = false; }
            Some((_, bc)) if c == bc => tie = true,
            _ => {}
        }
    }
    if tie { None } else { best.map(|(s, _)| s) }
}

fn run_grid_rot(seed: u64, mode: Mode, single_slot: bool, arm: &str) -> GridRotSeed {
    const SEG: usize = 2_048;
    let mut world = GridProbe::new(GridLayout::PillarsA, seed);
    let mut cfg = CoreConfig::new(world.width(), world.height(), world.num_actions(), seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.single_slot = single_slot;
    cfg.valence_respawn = true; cfg.use_appearance = false; // Explicit legacy opt-in for identical 1x1 GridProbe.
    let mut ag = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; RETINA_LEN]; ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
    let (mut s1, mut s2) = (BTreeMap::new(), BTreeMap::new());
    let (mut s2_hist, mut s3_hist) = (Vec::with_capacity(SEG), Vec::with_capacity(SEG));
    let (mut sp, mut sn, mut dom_a_snap, mut zw) = ([0u64; 3], [0u64; 3], None::<u16>, true);

    for t in 0..(3 * SEG) {
        let (seg, off) = (t / SEG, t % SEG);
        if seg == 1 && off == 0 { dom_a_snap = dom_slot(&s1); world.set_action_map(ActionMap::Rotate90); }
        else if seg == 2 && off == 0 { world.set_action_map(ActionMap::Identity); }
        let away = if seg == 1 { dom_a_snap.filter(|&da| ag.graph().is_paused() || slot_of(ag.context()) != Some(da)).map(usize::from) } else { None };
        let before = away.map(|s| (ag.graph().slot_write_count(s).unwrap_or(0), ag.graph().slot_weights_bytes(s).unwrap_or_default()));
        let (act, st) = ag.step(StepInput { frame: Some(world.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if let (Some(s), Some((w0, b0))) = (away, before)
            && (ag.graph().slot_write_count(s).unwrap_or(0) != w0 || ag.graph().slot_weights_bytes(s).unwrap_or_default() != b0) { zw = false; }
        match seg {
            0 => { if let Some(s) = slot_of(st.context) { *s1.entry(s).or_insert(0) += 1; } }
            1 => { if let Some(s) = slot_of(st.context) { *s2.entry(s).or_insert(0) += 1; } s2_hist.push(st.context); }
            _ => s3_hist.push((off, st.context)),
        }
        let rec = world.step(act).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if off >= SEG / 2 { sp[seg] += u64::from(rec.meta.positive_event); sn[seg] += u64::from(rec.meta.negative_event); }
    }
    let (da, db) = (dom_a_snap.or_else(|| dom_slot(&s1)), dom_slot(&s2));
    let diff = matches!((da, db), (Some(a), Some(b)) if a != b);
    let b_ct = if diff { s2_hist.iter().filter(|&&c| slot_of(c) == db).count() as f64 / SEG as f64 } else { 0.0 };
    let (mut a2_ok, mut a2_tot, mut jumps, mut pctx) = (0usize, 0usize, 0usize, s2_hist.last().copied());
    for &(off, ctx) in &s3_hist {
        if let Some(ContextState::Confirmed(i)) = pctx && let ContextState::Confirmed(j) = ctx && i != j && Some(j) != da { jumps += 1; }
        pctx = Some(ctx);
        if off >= SEG / 2 { a2_tot += 1; if slot_of(ctx) == da && da.is_some() { a2_ok += 1; } }
    }
    GridRotSeed {
        seed, arm: arm.into(), num_slots: ag.graph().num_slots(), differentiated: diff, old_slot_zero_write: zw,
        seg_a1_net: sp[0] as i64 - sn[0] as i64, seg_b_net: sp[1] as i64 - sn[1] as i64, seg_a2_net: sp[2] as i64 - sn[2] as i64,
        b_ct, a2_ct: a2_ok as f64 / a2_tot.max(1) as f64, wrong_slot_jumps: jumps,
    }
}

// ---------- S34_unified_arcade: all 4 ArcadeWorld courts (full vs no_ext_rollout) ----------
fn run_arcade(kind: CourtKind, seed: u64, mode: Mode, use_ext: bool, arm: &str, check_ro: bool) -> ArcadeSeed {
    const TICKS: usize = 16_384;
    let mut world = ArcadeWorld::new(kind, true, seed);
    let mut cfg = CoreConfig::new(world.width(), world.height(), world.num_actions(), seed);
    cfg.base_hold = 6; cfg.graph_mode = mode; cfg.use_ext_rollout = use_ext;
    let mut ag = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; RETINA_LEN]; ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
    let (mut p1, mut n1, mut p2, mut n2, mut tiles, mut sf, mut max_ea, mut ro_ok) = (0u64,0u64,0u64,0u64,0u64,0u64,0.0f32,true);
    for t in 0..TICKS {
        let frame = world.sensory_view(&mut buf);
        if check_ro && t == 4096 {
            let snap = ag.save_bytes().unwrap();
            for c in 0..world.num_actions() { let _ = ag.query(c).unwrap(); }
            if ag.save_bytes().unwrap() != snap { ro_ok = false; }
            let mut cp = Agent::load_bytes(&snap).unwrap();
            let inp = StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e };
            if ag.clone().step(inp, true).unwrap() != cp.step(inp, true).unwrap() { ro_ok = false; }
        }
        let (act, st) = ag.step(StepInput { frame: Some(frame), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if ag.self_found() { sf += 1; }
        max_ea = max_ea.max(st.ext_auth);
        let rec = world.step(act).unwrap();
        pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if t < TICKS / 2 { p1 += u64::from(rec.meta.positive_event); n1 += u64::from(rec.meta.negative_event); }
        else { p2 += u64::from(rec.meta.positive_event); n2 += u64::from(rec.meta.negative_event); }
        tiles += u64::from(rec.meta.tile_removed);
    }
    let m = ag.monitor();
    ArcadeSeed {
        seed, court: kind.label().into(), arm: arm.into(),
        rate_1h: prec(p1, n1), rate_2h: prec(p2, n2), pos_2h: p2, neg_2h: n2, tiles_removed: tiles,
        self_found_frac: sf as f64 / TICKS as f64,
        end_body_auth: m.body.authority(), end_ext_auth: m.ext.authority(), max_ext_auth: max_ea,
        ext_wins: m.ext.wins, ext_losses: m.ext.losses, ext_retractions: m.ext.retractions,
        verify_ticks: m.verify_ticks, respawn_triggers: ag.respawn_triggers(), ro_ckpt_ok: ro_ok,
    }
}

// ---------- S34_ep_check: EpisodicMemory 1-shot AB/AC regression ----------
fn run_ep(seed: u64, mode: Mode) -> EpSeed {
    const EPS: usize = 32;
    let mut rng = seed.wrapping_add(0x3433).max(1);
    let (mut rec, mut ov, mut ret, mut scf, mut ncf, mut pcf, mut ndg, mut nctx, mut ro_ok) = (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,true);
    for ep in 0..EPS {
        let es = seed.wrapping_mul(131).wrapping_add(ep as u64);
        let (mut em, mut lin, mut noc) = (EpisodicMemory::new(7, 4, es, mode, true), EpisodicMemory::new(7, 4, es, mode, false), EpisodicMemory::new(4, 4, es, mode, true));
        let mut pi0 = [0usize, 1, 2, 3];
        for i in (1..4).rev() { let j = (next_u32(&mut rng) as usize) % (i + 1); pi0.swap(i, j); }
        let sh = 1 + (next_u32(&mut rng) as usize) % 3;
        let pi1 = [pi0[sh % 4], pi0[(1 + sh) % 4], pi0[(2 + sh) % 4], pi0[(3 + sh) % 4]];
        let mk = |ctx: usize, cue: usize| { let mut k = [0u8; 7]; k[ctx] = 1; k[3 + cue] = 1; k };
        let mkc = |cue: usize| { let mut k = [0u8; 4]; k[cue] = 1; k };
        for c in 0..4 {
            em.write(&mk(0, c), pi0[c]); lin.write(&mk(0, c), pi0[c]); noc.write(&mkc(c), pi0[c]);
            em.write(&mk(1, c), pi1[c]); lin.write(&mk(1, c), pi1[c]); noc.write(&mkc(c), pi1[c]);
        }
        if ep == 0 {
            let snap = em.save_bytes().unwrap(); let _ = em.query(&mk(0, 0));
            if em.save_bytes().unwrap() != snap || EpisodicMemory::load_bytes(&snap).unwrap() != em { ro_ok = false; }
        }
        for c in 0..4 {
            let ((sa, ca), (sb, cb)) = (em.query(&mk(0, c)), em.query(&mk(1, c)));
            rec += (usize::from(argmax(&sa) == pi0[c]) + usize::from(argmax(&sb) == pi1[c])) as f64 / 8.0;
            scf += 0.5 * f64::from(ca + cb) / 4.0;
            ndg += (usize::from(argmax(&lin.query(&mk(0, c)).0) == pi0[c]) + usize::from(argmax(&lin.query(&mk(1, c)).0) == pi1[c])) as f64 / 8.0;
            nctx += (usize::from(argmax(&noc.query(&mkc(c)).0) == pi0[c]) + usize::from(argmax(&noc.query(&mkc(c)).0) == pi1[c])) as f64 / 8.0;
            ncf += f64::from(em.query(&mk(2, c)).1) / 4.0;
        }
        let (nw0, nw1) = ((pi0[0] + 2) % 4, (pi1[2] + 2) % 4);
        em.write(&mk(0, 0), nw0); em.write(&mk(1, 2), nw1);
        let ((s0, c0), (s1, c1)) = (em.query(&mk(0, 0)), em.query(&mk(1, 2)));
        ov += (usize::from(argmax(&s0) == nw0) + usize::from(argmax(&s1) == nw1)) as f64 / 2.0;
        pcf += 0.5 * f64::from(c0 + c1);
        let mut r_ok = 0usize;
        for c in 0..4 {
            if c != 0 && argmax(&em.query(&mk(0, c)).0) == pi0[c] { r_ok += 1; }
            if c != 2 && argmax(&em.query(&mk(1, c)).0) == pi1[c] { r_ok += 1; }
        }
        ret += r_ok as f64 / 6.0;
    }
    let n = EPS as f64;
    EpSeed { seed, recall_acc: rec/n, overwrite_acc: ov/n, retain_acc: ret/n, stored_conf: scf/n, novel_conf: ncf/n, post_conflict_conf: pcf/n, no_dg_acc: ndg/n, no_ctx_acc: nctx/n, ro_ckpt_ok: ro_ok }
}

fn bench_tp(mode: Mode, label: &str, arcade: bool) -> TpRow {
    const TICKS: usize = 16_384;
    let t0;
    if arcade {
        let mut w = ArcadeWorld::new(CourtKind::WallBottom, true, 4040);
        let mut cfg = CoreConfig::new(w.width(), w.height(), w.num_actions(), 4040);
        cfg.base_hold = 6; cfg.graph_mode = mode;
        let mut ag = Agent::new(cfg).unwrap();
        let mut buf = vec![0u8; RETINA_LEN]; ag.reconnect(w.sensory_view(&mut buf)).unwrap();
        let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
        t0 = Instant::now();
        for _ in 0..TICKS {
            let (act, _) = ag.step(StepInput { frame: Some(w.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
            let rec = w.step(act).unwrap(); pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        }
    } else {
        let mut w = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, false, true, 4040);
        let mut cfg = CoreConfig::new(ASYNC_W, ASYNC_H, 4, 4040);
        cfg.base_hold = 1; cfg.graph_mode = mode;
        let mut ag = Agent::new(cfg).unwrap();
        let mut buf = vec![0u8; ASYNC_LEN]; ag.reconnect(w.sensory_view(&mut buf)).unwrap();
        let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
        t0 = Instant::now();
        for _ in 0..TICKS {
            let (act, _) = ag.step(StepInput { frame: Some(w.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
            let rec = w.step(act).unwrap(); pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        }
    }
    let tps = TICKS as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: if arcade { "arcade_wall_bot" } else { "async_saccade" }.into(), ticks: TICKS, ticks_per_sec: tps, us_per_tick: 1e6 / tps.max(1e-9) }
}

fn pmap<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], th: usize, f: F) -> Vec<R> {
    let n = items.len(); if th <= 1 || n <= 1 { return items.iter().map(f).collect(); }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| { for _ in 0..th.min(n) { s.spawn(|| loop { let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { break; } *out[i].lock().unwrap() = Some(f(&items[i])); }); } });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage34 {
    let mut arcade = BTreeMap::new();
    for kind in CourtKind::ALL {
        let chk = kind == CourtKind::WallBottom;
        arcade.insert(format!("{}_full", kind.label()), pmap(&SEEDS, th, |&s| run_arcade(kind, s, mode, true, "full", chk)));
        arcade.insert(format!("{}_no_ext", kind.label()), pmap(&SEEDS, th, |&s| run_arcade(kind, s, mode, false, "no_ext", false)));
    }
    ModeStage34 {
        mode: label.into(),
        maturation: pmap(&SEEDS, th, |&s| run_l3_maturation(s, mode)),
        revoke: pmap(&SEEDS, th, |&s| run_l3_revoke(s, mode)),
        self_no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)),
        async_bar_id: pmap(&SEEDS, th, |&s| run_async("bar_id", ShapePair::BarPair, ActionMap::Identity, false, true, true, s, mode, true)),
        async_bar_no_app: pmap(&SEEDS, th, |&s| run_async("bar_no_app", ShapePair::BarPair, ActionMap::Identity, false, true, false, s, mode, false)),
        async_bar_rot: pmap(&SEEDS, th, |&s| run_async("bar_rot", ShapePair::BarPair, ActionMap::Rotate90, false, true, true, s, mode, false)),
        async_tri_id: pmap(&SEEDS, th, |&s| run_async("tri_id", ShapePair::TriPair, ActionMap::Identity, false, true, true, s, mode, false)),
        async_rev: pmap(&SEEDS, th, |&s| run_async_rev(s, mode)),
        async_sacc: pmap(&SEEDS, th, |&s| run_async("saccade", ShapePair::BarPair, ActionMap::Identity, true, true, true, s, mode, false)),
        async_sacc_no_mc: pmap(&SEEDS, th, |&s| run_async("sacc_no_mc", ShapePair::BarPair, ActionMap::Identity, true, false, true, s, mode, false)),
        grid_rot_full: pmap(&SEEDS, th, |&s| run_grid_rot(s, mode, false, "full")),
        grid_rot_single_slot: pmap(&SEEDS, th, |&s| run_grid_rot(s, mode, true, "single_slot")),
        arcade,
        ep: pmap(&SEEDS, th, |&s| run_ep(s, mode)),
    }
}

fn eval_gates(m: &ModeStage34) -> Vec<GateRow> {
    let mut g = Vec::new();
    // 1. S34_l3_maturation
    let mat_ok = m.maturation.iter().filter(|x| x.init_auth == 0.0 && x.straight_zero_gain_ok && x.end_auth >= 0.70 && x.catch_2h >= 0.70 && x.ro_ok).count();
    let (mc, mre, mli, mrn) = (mean(m.maturation.iter().map(|x| x.catch_2h)), mean(m.maturation.iter().map(|x| x.catch_reactive)), mean(m.maturation.iter().map(|x| x.catch_linear)), mean(m.maturation.iter().map(|x| x.catch_random)));
    g.push(GateRow {
        id: "S34_l3_maturation".into(),
        pass: mat_ok >= 10 && mc >= mre + 0.10 && mc >= mli + 0.05,
        detail: format!("{mat_ok}/12 (need >=10); catch={mc:.4} vs react={mre:.4} lin={mli:.4} rand={mrn:.4} end_auth={:.3} pw={:.1} aw={:.1} hce={:.1} brier={:.4} zgain={}/12",
            mean(m.maturation.iter().map(|x| f64::from(x.end_auth))),
            mean(m.maturation.iter().map(|x| x.passive_wins as f64)), mean(m.maturation.iter().map(|x| x.active_wins as f64)),
            mean(m.maturation.iter().map(|x| x.high_conf_errors as f64)), mean(m.maturation.iter().map(|x| x.mean_brier)),
            m.maturation.iter().filter(|x| x.straight_zero_gain_ok).count()),
    });
    // 2. S34_l3_revoke
    let rv_ok = m.revoke.iter().filter(|x| x.min_auth_s2 <= 0.25 && x.retractions >= 1 && x.end_auth_s3 >= 0.70 && x.handbacks >= 1).count();
    let (s2f, s2a) = (mean(m.revoke.iter().map(|x| x.s2_catch_full)), mean(m.revoke.iter().map(|x| x.s2_catch_always_on)));
    g.push(GateRow {
        id: "S34_l3_revoke".into(),
        pass: rv_ok >= 11 && s2f > s2a,
        detail: format!("{rv_ok}/12 (need >=11); pre={:.2} min_s2={:.3} end_s3={:.3} (mean_s3={:.3}) ret={:.1} hb={:.1} s2={s2f:.4} vs always_on={s2a:.4} (s1={:.4} s3={:.4})",
            mean(m.revoke.iter().map(|x| f64::from(x.pre_s2_auth))), mean(m.revoke.iter().map(|x| f64::from(x.min_auth_s2))),
            mean(m.revoke.iter().map(|x| f64::from(x.end_auth_s3))), mean(m.revoke.iter().map(|x| x.s3_mean_auth)),
            mean(m.revoke.iter().map(|x| x.retractions as f64)), mean(m.revoke.iter().map(|x| x.handbacks as f64)),
            mean(m.revoke.iter().map(|x| x.s1_catch)), mean(m.revoke.iter().map(|x| x.s3_catch_full))),
    });
    // 3. S34_self_no_body
    let nb_ok = m.self_no_body.iter().filter(|x| x.false_self_frac <= 0.05 && x.max_body_auth_absent <= 0.10 && x.true_self_frac >= 0.90).count();
    g.push(GateRow {
        id: "S34_self_no_body".into(),
        pass: nb_ok == 12,
        detail: format!("{nb_ok}/12 (need 12/12); absent false_self={:.4} max_ba={:.3} | present true_self={:.4} wrong={:.4} ba={:.3}",
            mean(m.self_no_body.iter().map(|x| x.false_self_frac)),
            m.self_no_body.iter().map(|x| x.max_body_auth_absent).fold(0.0f32, f32::max),
            mean(m.self_no_body.iter().map(|x| x.true_self_frac)),
            mean(m.self_no_body.iter().map(|x| x.wrong_self_frac)),
            mean(m.self_no_body.iter().map(|x| f64::from(x.end_body_auth_present)))),
    });
    // 4. S34_unified_async
    let bi_ok = m.async_bar_id.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15 && x.respawn_triggers == 0).count();
    let br_ok = m.async_bar_rot.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15 && x.respawn_triggers == 0).count();
    let ti_ok = m.async_tri_id.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15 && x.respawn_triggers == 0).count();
    let ar_ok = m.async_rev.iter().filter(|x| x.prec_a1 >= 0.80 && x.prec_b >= 0.80 && x.prec_a2 >= 0.80 && x.respawn_triggers == 0).count();
    let sc_ok = m.async_sacc.iter().filter(|x| x.prec_2h >= 0.80 && x.respawn_triggers == 0).count();
    let (scp, scnm) = (mean(m.async_sacc.iter().map(|x| x.prec_2h)), mean(m.async_sacc_no_mc.iter().map(|x| x.prec_2h)));
    let rsp: u64 = m.async_bar_id.iter().chain(&m.async_bar_rot).chain(&m.async_tri_id).chain(&m.async_sacc).map(|x| x.respawn_triggers).sum::<u64>()
        + m.async_rev.iter().map(|x| x.respawn_triggers).sum::<u64>();
    g.push(GateRow {
        id: "S34_unified_async".into(),
        pass: bi_ok >= 10 && br_ok >= 10 && ti_ok >= 10 && ar_ok >= 10 && sc_ok >= 10 && scp > scnm && rsp == 0,
        detail: format!("bar_id={bi_ok}/12({:.3},net{:+.0},na={:.3}) rot={br_ok}/12({:.3}) tri={ti_ok}/12({:.3}) rev={ar_ok}/12({:.3}/{:.3}/{:.3},vret={:.1}) sacc={sc_ok}/12({scp:.3} vs no_mc={scnm:.3}) rsp={rsp}",
            mean(m.async_bar_id.iter().map(|x| x.prec_2h)), mean(m.async_bar_id.iter().map(|x| x.net_2h as f64)), mean(m.async_bar_no_app.iter().map(|x| x.prec_2h)),
            mean(m.async_bar_rot.iter().map(|x| x.prec_2h)), mean(m.async_tri_id.iter().map(|x| x.prec_2h)),
            mean(m.async_rev.iter().map(|x| x.prec_a1)), mean(m.async_rev.iter().map(|x| x.prec_b)), mean(m.async_rev.iter().map(|x| x.prec_a2)),
            mean(m.async_rev.iter().map(|x| x.val_retractions as f64))),
    });
    // 5. S34_unified_grid_rot
    let df = m.grid_rot_full.iter().filter(|x| x.differentiated).count();
    let zw = m.grid_rot_full.iter().filter(|x| x.old_slot_zero_write).count();
    let (n1, n2, n3) = (mean(m.grid_rot_full.iter().map(|x| x.seg_a1_net as f64)), mean(m.grid_rot_full.iter().map(|x| x.seg_b_net as f64)), mean(m.grid_rot_full.iter().map(|x| x.seg_a2_net as f64)));
    g.push(GateRow {
        id: "S34_unified_grid_rot".into(),
        pass: df >= 10 && zw == 12 && n1 > 30.0 && n2 > 30.0 && n3 > 30.0,
        detail: format!("diff={df}/12 zw={zw}/12 a2_ct={:.3} net=[{n1:+.1},{n2:+.1},{n3:+.1}] (ss=[{:+.1},{:+.1},{:+.1}]) jumps<={}",
            mean(m.grid_rot_full.iter().map(|x| x.a2_ct)),
            mean(m.grid_rot_single_slot.iter().map(|x| x.seg_a1_net as f64)),
            mean(m.grid_rot_single_slot.iter().map(|x| x.seg_b_net as f64)),
            mean(m.grid_rot_single_slot.iter().map(|x| x.seg_a2_net as f64)),
            m.grid_rot_full.iter().map(|x| x.wrong_slot_jumps).max().unwrap_or(0)),
    });
    // 6. S34_unified_arcade
    let wb_f = &m.arcade["wall-bottom_full"];
    let wb_n = &m.arcade["wall-bottom_no_ext"];
    let (wbf, wbn) = (mean(wb_f.iter().map(|x| x.rate_2h)), mean(wb_n.iter().map(|x| x.rate_2h)));
    let ws_f = mean(m.arcade["wall-side_full"].iter().map(|x| x.rate_2h));
    let ws_n = mean(m.arcade["wall-side_no_ext"].iter().map(|x| x.rate_2h));
    let bs_f = mean(m.arcade["bricks-side_full"].iter().map(|x| x.rate_2h));
    let bs_n = mean(m.arcade["bricks-side_no_ext"].iter().map(|x| x.rate_2h));
    let bb_f = mean(m.arcade["bricks-bottom_full"].iter().map(|x| x.rate_2h));
    let bb_n = mean(m.arcade["bricks-bottom_no_ext"].iter().map(|x| x.rate_2h));
    g.push(GateRow {
        id: "S34_unified_arcade".into(),
        pass: wbf >= 0.50,
        detail: format!("wall-bot={wbf:.4}(no_ext={wbn:.4},sf={:.3},ea={:.2},vt={:.0}) | wall-side={ws_f:.4}({ws_n:.4}) bricks-side={bs_f:.4}({bs_n:.4}) bricks-bot={bb_f:.4}({bb_n:.4})",
            mean(wb_f.iter().map(|x| x.self_found_frac)), mean(wb_f.iter().map(|x| f64::from(x.max_ext_auth))), mean(wb_f.iter().map(|x| x.verify_ticks as f64))),
    });
    // 7. S34_ep_check
    let ep_ok = m.ep.iter().filter(|x| x.recall_acc >= 0.85 && x.overwrite_acc >= 0.90 && x.retain_acc >= 0.75 && x.novel_conf < 0.25 && x.ro_ckpt_ok).count();
    g.push(GateRow {
        id: "S34_ep_check".into(),
        pass: ep_ok >= 11,
        detail: format!("{ep_ok}/12 (need >=11); recall={:.4} ov={:.4} ret={:.4} nov_conf={:.3} (no_dg={:.4} no_ctx={:.4})",
            mean(m.ep.iter().map(|x| x.recall_acc)), mean(m.ep.iter().map(|x| x.overwrite_acc)),
            mean(m.ep.iter().map(|x| x.retain_acc)), mean(m.ep.iter().map(|x| x.novel_conf)),
            mean(m.ep.iter().map(|x| x.no_dg_acc)), mean(m.ep.iter().map(|x| x.no_ctx_acc))),
    });
    // 8. S34_ro_ckpt (runtime part of S34_eng)
    let ro_async = m.async_bar_id.iter().filter(|x| x.ro_ckpt_ok && x.respawn_triggers == 0).count();
    let ro_arc = wb_f.iter().filter(|x| x.ro_ckpt_ok && x.respawn_triggers == 0).count();
    let ro_ep = m.ep.iter().filter(|x| x.ro_ckpt_ok).count();
    let ro_mat = m.maturation.iter().filter(|x| x.ro_ok).count();
    g.push(GateRow {
        id: "S34_ro_ckpt".into(),
        pass: ro_async == 12 && ro_arc == 12 && ro_ep == 12 && ro_mat == 12,
        detail: format!("async={ro_async}/12 arcade={ro_arc}/12 ep={ro_ep}/12 rollout={ro_mat}/12"),
    });
    g
}

pub fn run_stage34(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let sb = run_mode(Mode::SpikingBinary, "SpikingBinary", threads);
    let ss = run_mode(Mode::SparseScalar, "SparseScalar", threads);
    let tp = vec![
        bench_tp(Mode::SpikingBinary, "SpikingBinary", false),
        bench_tp(Mode::SpikingBinary, "SpikingBinary", true),
        bench_tp(Mode::SparseScalar, "SparseScalar", false),
        bench_tp(Mode::SparseScalar, "SparseScalar", true),
    ];
    let report = Stage34Report {
        prereg_version: "stage3-4-frozen-653de09",
        seeds: SEEDS.to_vec(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb),
        gates_sparse_scalar_ref: eval_gates(&ss),
        spiking_binary: sb,
        sparse_scalar_ref: ss,
        throughput_single_core: tp,
    };
    println!("=== Stage 3.4 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary:");
    for g in &report.gates_spiking_binary { println!("  {:<22} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar:");
    for g in &report.gates_sparse_scalar_ref { println!("  {:<22} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<16} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
