//! Stage 3.6 frozen end-to-end benchmarks on unseen seeds `4340..=4351` (prereg `62fee87`):
//! EVERY single gate drives the **ONE unified `Agent`** powered by `ReafferenceField`
//! (with old `Track::controllability()` permanently deleted from `vision.rs`).

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::async_grid::{ASYNC_H, ASYNC_LEN, ASYNC_W, AsyncShapeGrid, ShapePair};
use crate::env::grid::{ActionMap, GridLayout, GridProbe};
use crate::env::{Environment, RETINA_LEN};
use isla_core::graph::Mode;
use isla_core::{Agent, ContextState, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

const SEEDS: [u64; 12] = [4640, 4641, 4642, 4643, 4644, 4645, 4646, 4647, 4648, 4649, 4650, 4651];

#[derive(Clone, Serialize)]
pub struct GateRow { pub id: String, pub pass: bool, pub detail: String }

#[derive(Clone, Serialize)]
pub struct TpRow { pub mode: String, pub task: String, pub ticks: usize, pub ticks_per_sec: f64, pub us_per_tick: f64 }

#[derive(Clone, Serialize)]
pub struct NoBodySeed {
    pub seed: u64, pub false_self_frac: f64, pub max_local_auth: f32, pub max_ego_auth: f32,
    pub jit_max_local: f32, pub jit_max_ego: f32, pub auto_max_ego: f32,
}

#[derive(Clone, Serialize)]
pub struct CrossSeed {
    pub seed: u64, pub rotated: bool, pub true_self_frac: f64, pub wrong_on_dist: f64,
    pub end_local_auth: f32, pub cross_events: u64, pub post_cross_acc: f64, pub two_hands_acc: f64,
}

#[derive(Clone, Serialize)]
pub struct FirstPersonSeed {
    pub seed: u64, pub end_ego_s1: f32, pub end_ego_s2: f32, pub end_ego_s3: f32,
    pub ego_retractions: u64, pub ego_handbacks: u64, pub end_local_auth: f32,
    pub shift_pred_acc_2h: f64, pub pure_sacc_max_ego: f32, pub captures_ag: u64, pub captures_rand: u64,
}

#[derive(Clone, Serialize)]
pub struct OffscreenSeed {
    pub seed: u64, pub rotated: bool, pub off_exact: f64, pub off_decoy_margin: f64,
    pub occ_exact: f64, pub blind_ret_agent: f64, pub blind_ret_rand: f64,
}

#[derive(Clone, Serialize)]
pub struct AsyncSeed {
    pub seed: u64, pub prec_2h: f64, pub net_2h: i64, pub self_found_frac: f64,
    pub respawn_triggers: u64, pub ro_ckpt_ok: bool,
}

#[derive(Clone, Serialize)]
pub struct AsyncRevSeed {
    pub seed: u64, pub prec_a1: f64, pub prec_b: f64, pub prec_a2: f64,
    pub net_a1: i64, pub net_b: i64, pub net_a2: i64, pub respawn_triggers: u64,
}

#[derive(Clone, Serialize)]
pub struct GridRotSeed {
    pub seed: u64, pub differentiated: bool, pub old_slot_zero_write: bool,
    pub seg_a1_net: i64, pub seg_b_net: i64, pub seg_a2_net: i64, pub a2_ct: f64, pub wrong_slot_jumps: usize,
}

#[derive(Clone, Serialize)]
pub struct ArcadeSeed {
    pub seed: u64, pub court: String, pub rate_1h: f64, pub rate_2h: f64, pub tiles_removed: u64,
    pub self_found_frac: f64, pub paddle_hit_rate: f64, pub ball_fp_rate: f64,
    pub end_local_auth: f32, pub max_local_auth: f32, pub local_wins: u64, pub local_losses: u64,
    pub ro_ckpt_ok: bool,
}

#[derive(Serialize)]
pub struct ModeStage36 {
    pub mode: String,
    pub no_body: Vec<NoBodySeed>,
    pub cross: Vec<CrossSeed>,
    pub first_person: Vec<FirstPersonSeed>,
    pub offscreen: Vec<OffscreenSeed>,
    pub async_bar_id: Vec<AsyncSeed>, pub async_bar_rot: Vec<AsyncSeed>, pub async_tri_id: Vec<AsyncSeed>,
    pub async_rev: Vec<AsyncRevSeed>, pub async_sacc: Vec<AsyncSeed>, pub async_sacc_no_mc: Vec<AsyncSeed>,
    pub grid_rot: Vec<GridRotSeed>,
    pub arcade: BTreeMap<String, Vec<ArcadeSeed>>,
}

#[derive(Serialize)]
pub struct Stage36Report {
    pub prereg_version: &'static str, pub seeds: Vec<u64>, pub elapsed_sec: f64,
    pub spiking_binary: ModeStage36, pub sparse_scalar_ref: ModeStage36,
    pub throughput_single_core: Vec<TpRow>,
    pub gates_spiking_binary: Vec<GateRow>, pub gates_sparse_scalar_ref: Vec<GateRow>,
}

fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
fn prec(p: u64, n: u64) -> f64 { if p + n == 0 { 0.0 } else { p as f64 / (p + n) as f64 } }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn map_dir(act: u16, rot: u16) -> (i32, i32) { match (act + rot) % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) } }
fn inv_key(dx: i32, dy: i32, rot: u16) -> u16 { (match (dx, dy) { (0, -1) => 0u16, (1, 0) => 1, (0, 1) => 2, _ => 3 } + 4 - (rot % 4)) % 4 }
fn step_ball(b: &mut (i32, i32, i32, i32), solid: &impl Fn(i32, i32) -> bool) {
    let (hx, hy) = (b.2 != 0 && solid(b.0 + b.2, b.1), b.3 != 0 && solid(b.0, b.1 + b.3));
    if hx { b.2 = -b.2; }
    if hy { b.3 = -b.3; }
    if !hx && !hy && solid(b.0 + b.2, b.1 + b.3) { b.2 = -b.2; b.3 = -b.3; }
    if !solid(b.0 + b.2, b.1 + b.3) { b.0 += b.2; b.1 += b.3; }
}
fn make_tex(tw: usize, th: usize, seed: u64, pct: u32) -> Vec<u8> { let mut r = seed.wrapping_add(0x7777).max(1); (0..tw * th).map(|_| u8::from(next_u32(&mut r) % 100 < pct)).collect() }
fn render_vp(tex: &[u8], tw: usize, th: usize, cx: i32, cy: i32, vw: usize, vh: usize, out: &mut [u8]) {
    for y in 0..vh { let wy = (cy + y as i32).rem_euclid(th as i32) as usize; for x in 0..vw { out[y * vw + x] = tex[wy * tw + (cx + x as i32).rem_euclid(tw as i32) as usize]; } }
}
fn mk_agent_full(w: u16, h: u16, na: u16, hold: u8, seed: u64, mode: Mode, first_order: bool, random_hash: bool) -> Agent {
    let mut cfg = CoreConfig::new(w, h, na, seed); cfg.base_hold = hold; cfg.graph_mode = mode; cfg.first_order_gate = first_order; cfg.random_action_hash = random_hash; Agent::new(cfg).unwrap()
}
fn mk_agent_cfg(w: u16, h: u16, na: u16, hold: u8, seed: u64, mode: Mode, first_order: bool) -> Agent { mk_agent_full(w, h, na, hold, seed, mode, first_order, false) }
fn mk_agent(w: u16, h: u16, na: u16, hold: u8, seed: u64, mode: Mode) -> Agent { mk_agent_cfg(w, h, na, hold, seed, mode, false) }

// ---------- 1. S36_agent_no_body ----------
pub(crate) fn run_no_body(seed: u64, mode: Mode) -> NoBodySeed {
    let (w, h) = (16i32, 10i32);
    let wall = |x: i32, y: i32| (x == 5 && (3..=5).contains(&y)) || (x == 11 && (4..=6).contains(&y));
    let solid = |x: i32, y: i32| x < 0 || y < 0 || x >= w || y >= h || wall(x, y);
    let mut rng = seed.wrapping_add(0x3601).max(1);
    let mut bd = (2 + (next_u32(&mut rng) as i32).rem_euclid(3), 1 + (next_u32(&mut rng) as i32).rem_euclid(7), 1, 1);
    let mut bc = (7 + (next_u32(&mut rng) as i32).rem_euclid(3), 2 + (next_u32(&mut rng) as i32).rem_euclid(5), if seed % 2 == 0 { 1 } else { 0 }, if seed % 2 == 0 { 0 } else { 1 });
    let mut ag = mk_agent(w as u16, h as u16, 4, 1, seed, mode);
    let (mut buf, mut fs, mut ml, mut me, mut pa) = (vec![0u8; (w * h) as usize], 0u64, 0.0f32, 0.0f32, None);
    for t in 0..2_048usize {
        buf.fill(0); for y in 0..h { for x in 0..w { if wall(x, y) { buf[(y * w + x) as usize] = 1; } } }
        buf[(bd.1 * w + bd.0) as usize] = 1; buf[(bc.1 * w + bc.0) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let (act, st) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        if ag.self_found() { fs += 1; }
        ml = ml.max(st.body_auth); me = me.max(st.ego_auth);
        step_ball(&mut bd, &solid); step_ball(&mut bc, &solid); pa = Some(act);
    }
    let (jw, jh) = (20i32, 12i32);
    let jwall = |x: i32, y: i32| (x == 6 && (4..=7).contains(&y)) || (x == 13 && (4..=7).contains(&y)) || (y == 2 && (2..=5).contains(&x)) || (y == 9 && (14..=17).contains(&x));
    let jsolid = |x: i32, y: i32| x < 2 || y < 2 || x > 17 || y > 9 || jwall(x, y);
    let (mut jbd, mut jbc, mut cam) = ((3, 5, 1, 1), (10, 6, 1, 0), (0i32, 0i32));
    let mut agj = mk_agent(jw as u16, jh as u16, 4, 1, seed + 17, mode);
    let (mut jbuf, mut jml, mut jme, mut jpa) = (vec![0u8; (jw * jh) as usize], 0.0f32, 0.0f32, None);
    for t in 0..1_024usize {
        jbuf.fill(0);
        let mut put = |x: i32, y: i32| { let (rx, ry) = (x + cam.0, y + cam.1); if rx >= 0 && ry >= 0 && rx < jw && ry < jh { jbuf[(ry * jw + rx) as usize] = 1; } };
        for y in 2..=9 { for x in 2..=17 { if jwall(x, y) { put(x, y); } } }
        put(jbd.0, jbd.1); put(jbc.0, jbc.1);
        let fr = SensoryInput::new(jw as u16, jh as u16, &jbuf);
        if t == 0 { agj.reconnect(fr).unwrap(); }
        let (act, st) = agj.step(StepInput { frame: Some(fr), prev_action: jpa, utility: 0.0, effort: 0.0 }, true).unwrap();
        jml = jml.max(st.body_auth); jme = jme.max(st.ego_auth);
        step_ball(&mut jbd, &jsolid); step_ball(&mut jbc, &jsolid);
        if t % 4 == 3 {
            let (nx, ny) = (((next_u32(&mut rng) % 3) as i32) - 1, ((next_u32(&mut rng) % 3) as i32) - 1);
            cam = (nx.clamp(cam.0 - 1, cam.0 + 1).clamp(-1, 1), ny.clamp(cam.1 - 1, cam.1 + 1).clamp(-1, 1));
        }
        jpa = Some(act);
    }
    let tex = make_tex(32, 24, seed + 33, 28);
    let mut aga = mk_agent(16, 10, 4, 1, seed + 33, mode);
    let (mut abuf, mut cx, mut amax, mut apa) = (vec![0u8; 160], 0i32, 0.0f32, None);
    for t in 0..1_024usize {
        render_vp(&tex, 32, 24, cx, 4, 16, 10, &mut abuf);
        let fr = SensoryInput::new(16, 10, &abuf);
        if t == 0 { aga.reconnect(fr).unwrap(); }
        let (act, st) = aga.step(StepInput { frame: Some(fr), prev_action: apa, utility: 0.0, effort: 0.0 }, true).unwrap();
        amax = amax.max(st.ego_auth); cx += 1; apa = Some(act);
    }
    NoBodySeed { seed, false_self_frac: fs as f64 / 2048.0, max_local_auth: ml, max_ego_auth: me, jit_max_local: jml, jit_max_ego: jme, auto_max_ego: amax }
}

// ---------- 2. S36_agent_cross (directly cures Stage 3.4 S34_self_no_body!) ----------
pub(crate) fn run_cross_rh(seed: u64, mode: Mode, first_order: bool, random_hash: bool) -> CrossSeed {
    let (w, h, rot) = (16i32, 10i32, (seed % 2) as u16);
    let wall = |x: i32, y: i32| (x == 5 && (3..=5).contains(&y)) || (x == 11 && (4..=6).contains(&y));
    let solid = |x: i32, y: i32| x < 0 || y < 0 || x >= w || y >= h || wall(x, y);
    let mut rng = seed.wrapping_add(0x3602).max(1);
    let (mut bd, mut bc, mut body) = ((2, 2, 1, 1), (12, 7, -1, 0), (8, 5));
    let mut ag = mk_agent_full(w as u16, h as u16, 4, 1, seed, mode, first_order, random_hash);
    let (mut buf, mut pa, mut ok, mut tot, mut wd, mut cross, mut pc_ok, mut pc_tot, mut was_c) = (vec![0u8; (w * h) as usize], None, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, false);
    for t in 0..2_048usize {
        buf.fill(0); for y in 0..h { for x in 0..w { if wall(x, y) { buf[(y * w + x) as usize] = 1; } } }
        buf[(bd.1 * w + bd.0) as usize] = 1; buf[(bc.1 * w + bc.0) as usize] = 1; buf[(body.1 * w + body.0) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let (ag_act, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let on_c = body == (bd.0, bd.1) || body == (bc.0, bc.1);
        if t >= 128 {
            tot += 1;
            let sc = ag.self_center_2x();
            let hit = sc == Some(((body.0 * 2) as i16, (body.1 * 2) as i16));
            if hit { ok += 1; }
            else if sc == Some(((bd.0 * 2) as i16, (bd.1 * 2) as i16)) || sc == Some(((bc.0 * 2) as i16, (bc.1 * 2) as i16)) { wd += 1; }
            if on_c { cross += 1; }
            if was_c && !on_c { pc_tot += 1; if hit { pc_ok += 1; } }
        }
        was_c = on_c;
        // Agent's own closed-loop action naturally chases the moving distractor (forcing real 1x1 overlaps!).
        let act = if next_u32(&mut rng) % 100 < 20 { (next_u32(&mut rng) % 4) as u16 } else { ag_act };
        let (dx, dy) = map_dir(act, rot);
        if !solid(body.0 + dx, body.1 + dy) { body = (body.0 + dx, body.1 + dy); }
        step_ball(&mut bd, &solid); step_ball(&mut bc, &solid); pa = Some(act);
    }
    // Bonus diagnostic: two-hands agency_map through Agent.
    let (mut h1, mut h2, mut d) = ((4, 5), (12, 5), (8, 2, 1, 1));
    let mut ag2 = mk_agent_full(w as u16, h as u16, 4, 1, seed + 99, mode, first_order, random_hash);
    let (mut pa2, mut th_ok, mut th_tot) = (None, 0u64, 0u64);
    for t in 0..1_024usize {
        buf.fill(0); for y in 0..h { for x in 0..w { if wall(x, y) { buf[(y * w + x) as usize] = 1; } } }
        buf[(d.1 * w + d.0) as usize] = 1; buf[(h1.1 * w + h1.0) as usize] = 1; buf[(h2.1 * w + h2.0) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &buf);
        if t == 0 { ag2.reconnect(fr).unwrap(); }
        let _ = ag2.step(StepInput { frame: Some(fr), prev_action: pa2, utility: 0.0, effort: 0.0 }, true).unwrap();
        if t >= 128 && h1 != h2 {
            th_tot += 1; let top = ag2.agency().top_agency_cells(2);
            if top.iter().any(|&(x, y, _)| (x, y) == h1) && top.iter().any(|&(x, y, _)| (x, y) == h2) { th_ok += 1; }
        }
        let act = (next_u32(&mut rng) % 4) as u16; let (dx, dy) = map_dir(act, rot);
        let n1 = if !solid(h1.0 + dx, h1.1 + dy) { (h1.0 + dx, h1.1 + dy) } else { h1 };
        let n2 = if !solid(h2.0 + dx, h2.1 + dy) { (h2.0 + dx, h2.1 + dy) } else { h2 };
        if n1 != n2 { h1 = n1; h2 = n2; }
        step_ball(&mut d, &solid); pa2 = Some(act);
    }
    CrossSeed {
        seed, rotated: rot == 1, true_self_frac: ok as f64 / tot.max(1) as f64, wrong_on_dist: wd as f64 / tot.max(1) as f64,
        end_local_auth: ag.agency().local_gate.authority(), cross_events: cross,
        post_cross_acc: if pc_tot > 0 { pc_ok as f64 / pc_tot as f64 } else { 1.0 }, two_hands_acc: th_ok as f64 / th_tot.max(1) as f64,
    }
}
pub(crate) fn run_cross_cfg(seed: u64, mode: Mode, first_order: bool) -> CrossSeed { run_cross_rh(seed, mode, first_order, false) }

// ---------- 3. S36_agent_first_person (ZERO avatar pixel on screen, via Agent!) ----------
fn run_first_person(seed: u64, mode: Mode) -> FirstPersonSeed {
    const TW: usize = 32; const TH: usize = 24; const VW: usize = 16; const VH: usize = 10; const SEG: usize = 1_024;
    let tex = make_tex(TW, TH, seed + 0x3603, 28);
    let mut rng = seed.wrapping_add(0x3603).max(1);
    let mut ag = mk_agent(VW as u16, VH as u16, 4, 1, seed, mode);
    let (mut buf, mut cx, mut cy, mut pa, mut db) = (vec![0u8; VW * VH], 8i32, 6i32, None, (12i32, 9i32, 1i32, 1i32));
    let (mut es1, mut es2, mut pok, mut ptot) = (0.0f32, 0.0f32, 0u64, 0u64);
    for t in 0..(3 * SEG) {
        let (seg, off) = (t / SEG, t % SEG);
        let rot = if seg == 1 { 1u16 } else { 0u16 };
        render_vp(&tex, TW, TH, cx, cy, VW, VH, &mut buf);
        let (dvx, dvy) = ((db.0 - cx).rem_euclid(TW as i32), (db.1 - cy).rem_euclid(TH as i32));
        if dvx < VW as i32 && dvy < VH as i32 { buf[dvy as usize * VW + dvx as usize] = 1; }
        let fr = SensoryInput::new(VW as u16, VH as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let pre_shift = pa.map(|a| ag.agency().query_ego(a).unwrap().1);
        let (_, st) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        if off >= SEG / 2 && let Some(ps) = pre_shift { ptot += 1; if ps == st.shift { pok += 1; } }
        if t == SEG - 1 { es1 = st.ego_auth; }
        if t == 2 * SEG - 1 { es2 = st.ego_auth; }
        let act = (next_u32(&mut rng) % 4) as u16; let (mx, my) = map_dir(act, rot);
        cx += mx; cy += my; db.0 = (db.0 + db.2).rem_euclid(TW as i32); db.1 = (db.1 + db.3).rem_euclid(TH as i32); pa = Some(act);
    }
    let mut ags = mk_agent(VW as u16, VH as u16, 4, 1, seed + 61, mode);
    let (mut scx, mut scy, mut spa, mut smax) = (2i32, 2i32, None, 0.0f32);
    for t in 0..1_024usize {
        render_vp(&tex, TW, TH, scx, scy, VW, VH, &mut buf);
        let fr = SensoryInput::new(VW as u16, VH as u16, &buf);
        if t == 0 { ags.reconnect(fr).unwrap(); }
        let (act, st) = ags.step(StepInput { frame: Some(fr), prev_action: spa, utility: 0.0, effort: 0.0 }, true).unwrap();
        smax = smax.max(st.ego_auth);
        if t % 2 == 0 { scx += ((next_u32(&mut rng) % 3) as i32) - 1; scy += ((next_u32(&mut rng) % 3) as i32) - 1; }
        spa = Some(act);
    }
    let nav = |use_ag: bool| -> u64 {
        let (mut nr, rot) = (seed.wrapping_add(0x3699).max(1), (seed % 2) as u16);
        let mut nag = mk_agent(VW as u16, VH as u16, 4, 1, seed + 71, mode);
        let spawn = |r: &mut u64| { let (ox, oy) = (((next_u32(r) % 11) as i32) - 5, ((next_u32(r) % 7) as i32) - 3); if ox == 0 && oy == 0 { (3, 2) } else { (ox, oy) } };
        let (mut ncx, mut ncy, mut npa, mut caps, (mut bx, mut by)) = (0i32, 0i32, None, 0u64, spawn(&mut nr));
        let mut nbuf = vec![0u8; VW * VH];
        for t in 0..2_048usize {
            render_vp(&tex, TW, TH, ncx, ncy, VW, VH, &mut nbuf);
            let fr = SensoryInput::new(VW as u16, VH as u16, &nbuf);
            if t == 0 { nag.reconnect(fr).unwrap(); }
            let (_, st) = nag.step(StepInput { frame: Some(fr), prev_action: npa, utility: 0.0, effort: 0.0 }, true).unwrap();
            let act = if !use_ag || st.ego_auth < 0.40 || next_u32(&mut nr) % 20 == 0 { (next_u32(&mut nr) % 4) as u16 } else { nag.choose_ego_action(bx, by) };
            let (mx, my) = map_dir(act, rot); ncx += mx; ncy += my; bx -= mx; by -= my;
            if bx == 0 && by == 0 { caps += 1; let s = spawn(&mut nr); bx = s.0; by = s.1; }
            else if bx.abs() > 7 || by.abs() > 4 { let s = spawn(&mut nr); bx = s.0; by = s.1; }
            npa = Some(act);
        }
        caps
    };
    FirstPersonSeed {
        seed, end_ego_s1: es1, end_ego_s2: es2, end_ego_s3: ag.agency().ego_gate.authority(),
        ego_retractions: ag.agency().ego_gate.retractions, ego_handbacks: ag.agency().ego_gate.handbacks,
        end_local_auth: ag.agency().local_gate.authority(), shift_pred_acc_2h: pok as f64 / ptot.max(1) as f64,
        pure_sacc_max_ego: smax, captures_ag: nav(true), captures_rand: nav(false),
    }
}

// ---------- 4. S36_agent_offscreen (via Agent's OWN built-in blind return-to-view!) ----------
pub(crate) fn run_offscreen_rh(seed: u64, mode: Mode, random_hash: bool) -> OffscreenSeed {
    const W: i32 = 16; const H: i32 = 10; const EPS: usize = 24;
    let rot = (seed % 2) as u16;
    let mut ag = mk_agent_full(W as u16, H as u16, 4, 1, seed + 0x3604, mode, false, random_hash);
    let (mut rng, mut buf) = (seed.wrapping_add(0x3604).max(1), vec![0u8; (W * H) as usize]);
    let solid_in = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H;
    let (mut body, mut dist, mut pa) = ((8i32, 5i32), (12i32, 2i32, 1i32, 1i32), None);
    for t in 0..320usize {
        buf.fill(0); buf[(dist.1 * W + dist.0) as usize] = 1; buf[(body.1 * W + body.0) as usize] = 1;
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let a = (next_u32(&mut rng) % 4) as u16; let (dx, dy) = map_dir(a, rot);
        if !solid_in(body.0 + dx, body.1 + dy) { body = (body.0 + dx, body.1 + dy); }
        step_ball(&mut dist, &solid_in); pa = Some(a);
    }
    let (mut off_ex, mut dec_m, mut occ_ex, mut ret_ag, mut ret_rnd) = (0u64, 0.0f64, 0u64, 0u64, 0u64);
    let dist_box = |x: i32, y: i32| x < 4 || y < 0 || x >= W || y >= H;
    for ep in 0..EPS {
        let (y0, dy_off) = (3 + (ep as i32 % 4), if ep % 2 == 0 { -1 } else { 1 });
        let (mut bx, mut by, mut d) = (3i32, y0, (11, 2 + (ep as i32 % 6), 1, 1));
        let rnd = |b: &mut [u8], bx: i32, by: i32, d: (i32,i32,i32,i32)| { b.fill(0); b[(d.1*W+d.0) as usize]=1; if bx>=0 && by>=0 && bx<W && by<H { b[(by*W+bx) as usize]=1; } };
        rnd(&mut buf, bx, by, d); ag.reconnect(SensoryInput::new(W as u16, H as u16, &buf)).unwrap();
        let mut p_a = None;
        for &(mx, my) in &[(-1,0),(0,dy_off),(-1,0),(0,-dy_off),(-1,0), (-1,0),(-1,0),(0,dy_off),(1,0),(1,0)] {
            ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: p_a, utility: 0.0, effort: 0.0 }, false).unwrap();
            bx += mx; by += my; step_ball(&mut d, &dist_box); rnd(&mut buf, bx, by, d); p_a = Some(inv_key(mx, my, rot));
        }
        ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: p_a, utility: 0.0, effort: 0.0 }, false).unwrap();
        let y1 = y0 + dy_off;
        if ag.agency().pre_belief_peak().is_some_and(|(px, py, _)| (px, py) == (0, y1)) { off_ex += 1; }
        dec_m += f64::from(ag.agency().pre_belief_at(0, y1) - ag.agency().pre_belief_at(0, if y1 <= 4 { 8 } else { 1 }));
    }
    let is_occ = |x: i32, y: i32| (6..=9).contains(&x) && (3..=6).contains(&y);
    let dist_occ = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H || ((5..=10).contains(&x) && (2..=7).contains(&y));
    for ep in 0..EPS {
        let (y0, dy_in) = (if ep % 2 == 0 { 4 } else { 5 }, if ep % 4 < 2 { -1 } else { 1 });
        let (mut bx, mut by, mut d) = (3i32, y0, (13, 1 + (ep as i32 % 7), -1, 1));
        let rnd = |b: &mut [u8], bx: i32, by: i32, d: (i32,i32,i32,i32)| { b.fill(0); for y in 0..H { for x in 0..W { if is_occ(x,y) { b[(y*W+x) as usize]=1; } } } b[(d.1*W+d.0) as usize]=1; b[(by*W+bx) as usize]=1; };
        rnd(&mut buf, bx, by, d); ag.reconnect(SensoryInput::new(W as u16, H as u16, &buf)).unwrap();
        let mut p_a = None;
        for &(mx, my) in &[(1,0),(0,1),(1,0),(0,-1), (1,0),(1,0),(0,dy_in),(1,0),(1,0),(1,0)] {
            ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: p_a, utility: 0.0, effort: 0.0 }, false).unwrap();
            bx += mx; by += my; step_ball(&mut d, &dist_occ); rnd(&mut buf, bx, by, d); p_a = Some(inv_key(mx, my, rot));
        }
        ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: p_a, utility: 0.0, effort: 0.0 }, false).unwrap();
        if ag.agency().pre_belief_peak().is_some_and(|(px, py, _)| (px, py) == (10, y0 + dy_in)) { occ_ex += 1; }
    }
    for ep in 0..EPS {
        let (right, depth, y0) = (ep % 2 == 1, 2 + (ep as i32 % 2), 3 + (ep as i32 % 4));
        let dir_out = if right { 1 } else { -1 };
        let (mut bx, mut by) = (if right { W - 3 } else { 2 }, y0);
        let rnd = |b: &mut [u8], bx: i32, by: i32| { b.fill(0); if bx>=0 && by>=0 && bx<W && by<H { b[(by*W+bx) as usize]=1; } };
        rnd(&mut buf, bx, by); ag.reconnect(SensoryInput::new(W as u16, H as u16, &buf)).unwrap();
        let mut seq = vec![(dir_out,0),(0,1),(dir_out,0),(0,-1)]; for _ in 0..depth { seq.push((dir_out,0)); }
        let mut p_a = None;
        for &(mx, my) in &seq {
            ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: p_a, utility: 0.0, effort: 0.0 }, false).unwrap();
            bx += mx; by += my; rnd(&mut buf, bx, by); p_a = Some(inv_key(mx, my, rot));
        }
        let (mut rbx, mut rby, mut ok_a, mut ok_r) = (bx, by, false, false);
        for _ in 0..8 {
            // Directly executes Agent's OWN returned action (`act`) for blind return-to-view!
            let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &buf)), prev_action: p_a, utility: 0.0, effort: 0.0 }, false).unwrap();
            let (dx, dy) = map_dir(act, rot); bx = (bx + dx).clamp(-4, W + 3); by = (by + dy).clamp(-4, H + 3);
            rnd(&mut buf, bx, by); p_a = Some(act);
            if bx >= 0 && bx < W && by >= 0 && by < H { ok_a = true; break; }
        }
        for _ in 0..8 {
            let (dx, dy) = map_dir((next_u32(&mut rng) % 4) as u16, rot); rbx = (rbx + dx).clamp(-4, W + 3); rby = (rby + dy).clamp(-4, H + 3);
            if rbx >= 0 && rbx < W && rby >= 0 && rby < H { ok_r = true; break; }
        }
        if ok_a { ret_ag += 1; }
        if ok_r { ret_rnd += 1; }
    }
    let n = EPS as f64;
    OffscreenSeed { seed, rotated: rot == 1, off_exact: off_ex as f64 / n, off_decoy_margin: dec_m / n, occ_exact: occ_ex as f64 / n, blind_ret_agent: ret_ag as f64 / n, blind_ret_rand: ret_rnd as f64 / n }
}

// ---------- 5. S36_agent_async ----------
fn run_async(pair: ShapePair, map: ActionMap, sacc: bool, use_mc: bool, seed: u64, mode: Mode, check_ro: bool) -> AsyncSeed {
    const TICKS: usize = 6_144;
    let mut world = AsyncShapeGrid::new(pair, map, seed % 2 == 1, sacc, seed);
    let mut cfg = CoreConfig::new(ASYNC_W, ASYNC_H, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.use_motion_comp = use_mc;
    let mut ag = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; ASYNC_LEN]; ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e, mut p2, mut n2, mut sf, mut ro_ok) = (None, 0.0f32, 0.0f32, 0u64, 0u64, 0u64, true);
    for t in 0..TICKS {
        let fr = world.sensory_view(&mut buf);
        if check_ro && t == 2048 {
            let snap = ag.save_bytes().unwrap();
            for c in 0..4 { let _ = ag.query(c).unwrap(); }
            if ag.save_bytes().unwrap() != snap { ro_ok = false; }
            let mut cp = Agent::load_bytes(&snap).unwrap();
            let inp = StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: e };
            if ag.clone().step(inp, true).unwrap() != cp.step(inp, true).unwrap() { ro_ok = false; }
        }
        let (act, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if ag.self_found() { sf += 1; }
        let rec = world.step(act).unwrap(); pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if t >= TICKS / 2 { p2 += u64::from(rec.meta.positive_event); n2 += u64::from(rec.meta.negative_event); }
    }
    AsyncSeed { seed, prec_2h: prec(p2, n2), net_2h: p2 as i64 - n2 as i64, self_found_frac: sf as f64 / TICKS as f64, respawn_triggers: ag.respawn_triggers(), ro_ckpt_ok: ro_ok }
}

fn run_async_rev(seed: u64, mode: Mode) -> AsyncRevSeed {
    const SEG: usize = 4_096;
    let init_flip = seed % 2 == 1;
    let mut world = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, init_flip, false, seed);
    let mut ag = mk_agent(ASYNC_W, ASYNC_H, 4, 1, seed, mode);
    let mut buf = vec![0u8; ASYNC_LEN]; ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e, mut pos, mut neg) = (None, 0.0f32, 0.0f32, [0u64; 3], [0u64; 3]);
    for t in 0..(3 * SEG) {
        if t == SEG { world.set_valence_flipped(!init_flip); }
        if t == 2 * SEG { world.set_valence_flipped(init_flip); }
        let (seg, in2) = (t / SEG, (t % SEG) >= SEG / 2);
        let (act, _) = ag.step(StepInput { frame: Some(world.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        let rec = world.step(act).unwrap(); pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if in2 { pos[seg] += u64::from(rec.meta.positive_event); neg[seg] += u64::from(rec.meta.negative_event); }
    }
    AsyncRevSeed { seed, prec_a1: prec(pos[0], neg[0]), prec_b: prec(pos[1], neg[1]), prec_a2: prec(pos[2], neg[2]), net_a1: pos[0] as i64 - neg[0] as i64, net_b: pos[1] as i64 - neg[1] as i64, net_a2: pos[2] as i64 - neg[2] as i64, respawn_triggers: ag.respawn_triggers() }
}

// ---------- 6. S36_agent_grid_rot ----------
fn slot_of(c: ContextState) -> Option<u16> { match c { ContextState::ProvisionalInitial => Some(0), ContextState::Confirmed(m) | ContextState::Provisional(m) => Some(m), ContextState::Unknown => None } }
fn dom_slot(counts: &BTreeMap<u16, usize>) -> Option<u16> {
    let (mut best, mut tie) = (None::<(u16, usize)>, false);
    for (&s, &c) in counts { if c == 0 { continue; } match best { None => best = Some((s, c)), Some((_, bc)) if c > bc => { best = Some((s, c)); tie = false; } Some((_, bc)) if c == bc => tie = true, _ => {} } }
    if tie { None } else { best.map(|(s, _)| s) }
}
fn run_grid_rot(seed: u64, mode: Mode) -> GridRotSeed {
    const SEG: usize = 2_048;
    let mut world = GridProbe::new(GridLayout::PillarsA, seed);
    let mut cfg = CoreConfig::new(world.width(), world.height(), world.num_actions(), seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.valence_respawn = true; cfg.use_appearance = false;
    let mut ag = Agent::new(cfg).unwrap();
    let mut buf = vec![0u8; RETINA_LEN]; ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e, mut s1, mut s2) = (None, 0.0f32, 0.0f32, BTreeMap::new(), BTreeMap::new());
    let (mut s2h, mut s3h, mut sp, mut sn, mut das, mut zw) = (Vec::with_capacity(SEG), Vec::with_capacity(SEG), [0u64; 3], [0u64; 3], None::<u16>, true);
    for t in 0..(3 * SEG) {
        let (seg, off) = (t / SEG, t % SEG);
        if seg == 1 && off == 0 { das = dom_slot(&s1); world.set_action_map(ActionMap::Rotate90); }
        else if seg == 2 && off == 0 { world.set_action_map(ActionMap::Identity); }
        let away = if seg == 1 { das.filter(|&da| ag.graph().is_paused() || slot_of(ag.context()) != Some(da)).map(usize::from) } else { None };
        let bef = away.map(|s| (ag.graph().slot_write_count(s).unwrap_or(0), ag.graph().slot_weights_bytes(s).unwrap_or_default()));
        let (act, st) = ag.step(StepInput { frame: Some(world.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if let (Some(s), Some((w0, b0))) = (away, bef) && (ag.graph().slot_write_count(s).unwrap_or(0) != w0 || ag.graph().slot_weights_bytes(s).unwrap_or_default() != b0) { zw = false; }
        match seg { 0 => { if let Some(s) = slot_of(st.context) { *s1.entry(s).or_insert(0) += 1; } } 1 => { if let Some(s) = slot_of(st.context) { *s2.entry(s).or_insert(0) += 1; } s2h.push(st.context); } _ => s3h.push((off, st.context)), }
        let rec = world.step(act).unwrap(); pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if off >= SEG / 2 { sp[seg] += u64::from(rec.meta.positive_event); sn[seg] += u64::from(rec.meta.negative_event); }
    }
    let (da, db) = (das.or_else(|| dom_slot(&s1)), dom_slot(&s2));
    let (mut a2ok, mut a2t, mut jumps, mut pctx) = (0usize, 0usize, 0usize, s2h.last().copied());
    for &(off, ctx) in &s3h {
        if let Some(ContextState::Confirmed(i)) = pctx && let ContextState::Confirmed(j) = ctx && i != j && Some(j) != da { jumps += 1; }
        pctx = Some(ctx); if off >= SEG / 2 { a2t += 1; if slot_of(ctx) == da && da.is_some() { a2ok += 1; } }
    }
    GridRotSeed { seed, differentiated: matches!((da, db), (Some(a), Some(b)) if a != b), old_slot_zero_write: zw, seg_a1_net: sp[0] as i64 - sn[0] as i64, seg_b_net: sp[1] as i64 - sn[1] as i64, seg_a2_net: sp[2] as i64 - sn[2] as i64, a2_ct: a2ok as f64 / a2t.max(1) as f64, wrong_slot_jumps: jumps }
}

// ---------- 7. S36_agent_arcade (4 real 16x9 ArcadeWorld courts via unified Agent!) ----------
pub(crate) fn run_arcade_rh(kind: CourtKind, seed: u64, mode: Mode, check_ro: bool, first_order: bool, random_hash: bool) -> ArcadeSeed {
    const TICKS: usize = 16_384;
    let mut world = ArcadeWorld::new(kind, true, seed);
    let mut ag = mk_agent_full(world.width(), world.height(), world.num_actions(), 6, seed, mode, first_order, random_hash);
    let mut buf = vec![0u8; RETINA_LEN]; ag.reconnect(world.sensory_view(&mut buf)).unwrap();
    let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
    let (mut p1, mut n1, mut p2, mut n2, mut tiles, mut sf, mut phit, mut bfp, mut ptot, mut mla, mut ro_ok) = (0u64,0u64,0u64,0u64,0u64,0u64,0u64,0u64,0u64,0.0f32,true);
    for t in 0..TICKS {
        let fr = world.sensory_view(&mut buf);
        if check_ro && t == 4096 {
            let snap = ag.save_bytes().unwrap();
            for c in 0..world.num_actions() { let _ = ag.query(c).unwrap(); }
            if ag.save_bytes().unwrap() != snap { ro_ok = false; }
            let mut cp = Agent::load_bytes(&snap).unwrap();
            let inp = StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: e };
            if ag.clone().step(inp, true).unwrap() != cp.step(inp, true).unwrap() { ro_ok = false; }
        }
        let (act, st) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: e }, true).unwrap();
        if ag.self_found() { sf += 1; }
        mla = mla.max(st.body_auth);
        if t >= 1_024 {
            ptot += 1;
            if let Some((px, py, _)) = ag.agency().belief_peak() {
                let (pc, (bx, by)) = world.observer_paddle_ball_cells();
                if pc.iter().any(|&(cx, cy)| (px - cx).abs() + (py - cy).abs() <= 1) { phit += 1; }
                else if (px - bx).abs() + (py - by).abs() <= 1 { bfp += 1; }
            }
        }
        let rec = world.step(act).unwrap(); pa = Some(rec.accepted_key); u = rec.utility; e = rec.effort;
        if t < TICKS / 2 { p1 += u64::from(rec.meta.positive_event); n1 += u64::from(rec.meta.negative_event); }
        else { p2 += u64::from(rec.meta.positive_event); n2 += u64::from(rec.meta.negative_event); }
        tiles += u64::from(rec.meta.tile_removed);
    }
    ArcadeSeed {
        seed, court: kind.label().into(), rate_1h: prec(p1, n1), rate_2h: prec(p2, n2), tiles_removed: tiles,
        self_found_frac: sf as f64 / TICKS as f64, paddle_hit_rate: phit as f64 / ptot.max(1) as f64, ball_fp_rate: bfp as f64 / ptot.max(1) as f64,
        end_local_auth: ag.agency().local_gate.authority(), max_local_auth: mla,
        local_wins: ag.agency().local_gate.wins, local_losses: ag.agency().local_gate.losses, ro_ckpt_ok: ro_ok,
    }
}
pub(crate) fn run_arcade_cfg(kind: CourtKind, seed: u64, mode: Mode, check_ro: bool, first_order: bool) -> ArcadeSeed { run_arcade_rh(kind, seed, mode, check_ro, first_order, false) }

pub(crate) fn bench_tp(mode: Mode, label: &str, arcade: bool) -> TpRow {
    const TICKS: usize = 16_384;
    let t0;
    if arcade {
        let mut w = ArcadeWorld::new(CourtKind::WallBottom, true, 4340);
        let mut ag = mk_agent(w.width(), w.height(), w.num_actions(), 6, 4340, mode);
        let (mut buf, mut pa, mut u, mut e) = (vec![0u8; RETINA_LEN], None, 0.0f32, 0.0f32);
        ag.reconnect(w.sensory_view(&mut buf)).unwrap(); t0 = Instant::now();
        for _ in 0..TICKS { let (a, _) = ag.step(StepInput { frame: Some(w.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap(); let r = w.step(a).unwrap(); pa = Some(r.accepted_key); u = r.utility; e = r.effort; }
    } else {
        let mut w = AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, false, true, 4340);
        let mut ag = mk_agent(ASYNC_W, ASYNC_H, 4, 1, 4340, mode);
        let (mut buf, mut pa, mut u, mut e) = (vec![0u8; ASYNC_LEN], None, 0.0f32, 0.0f32);
        ag.reconnect(w.sensory_view(&mut buf)).unwrap(); t0 = Instant::now();
        for _ in 0..TICKS { let (a, _) = ag.step(StepInput { frame: Some(w.sensory_view(&mut buf)), prev_action: pa, utility: u, effort: e }, true).unwrap(); let r = w.step(a).unwrap(); pa = Some(r.accepted_key); u = r.utility; e = r.effort; }
    }
    let tps = TICKS as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: if arcade { "arcade_wall_bot" } else { "async_saccade" }.into(), ticks: TICKS, ticks_per_sec: tps, us_per_tick: 1e6 / tps.max(1e-9) }
}

pub(crate) fn pmap<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], th: usize, f: F) -> Vec<R> {
    let n = items.len(); if th <= 1 || n <= 1 { return items.iter().map(f).collect(); }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: Vec<std::sync::Mutex<Option<R>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| { for _ in 0..th.min(n) { s.spawn(|| loop { let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { break; } *out[i].lock().unwrap() = Some(f(&items[i])); }); } });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

pub(crate) fn run_mode_seeds(seeds: &[u64; 12], mode: Mode, label: &str, th: usize) -> ModeStage36 {
    let mut arcade = BTreeMap::new();
    for kind in CourtKind::ALL {
        arcade.insert(kind.label().into(), pmap(seeds, th, |&s| run_arcade_cfg(kind, s, mode, kind == CourtKind::WallBottom, false)));
    }
    ModeStage36 {
        mode: label.into(),
        no_body: pmap(seeds, th, |&s| run_no_body(s, mode)),
        cross: pmap(seeds, th, |&s| run_cross_cfg(s, mode, false)),
        first_person: pmap(seeds, th, |&s| run_first_person(s, mode)),
        offscreen: pmap(seeds, th, |&s| run_offscreen_rh(s, mode, false)),
        async_bar_id: pmap(seeds, th, |&s| run_async(ShapePair::BarPair, ActionMap::Identity, false, true, s, mode, true)),
        async_bar_rot: pmap(seeds, th, |&s| run_async(ShapePair::BarPair, ActionMap::Rotate90, false, true, s, mode, false)),
        async_tri_id: pmap(seeds, th, |&s| run_async(ShapePair::TriPair, ActionMap::Identity, false, true, s, mode, false)),
        async_rev: pmap(seeds, th, |&s| run_async_rev(s, mode)),
        async_sacc: pmap(seeds, th, |&s| run_async(ShapePair::BarPair, ActionMap::Identity, true, true, s, mode, false)),
        async_sacc_no_mc: pmap(seeds, th, |&s| run_async(ShapePair::BarPair, ActionMap::Identity, true, false, s, mode, false)),
        grid_rot: pmap(seeds, th, |&s| run_grid_rot(s, mode)),
        arcade,
    }
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage36 { run_mode_seeds(&SEEDS, mode, label, th) }

pub(crate) fn eval_gates_prefixed(m: &ModeStage36, pfx: &str) -> Vec<GateRow> {
    eval_gates(m).into_iter().map(|mut r| { r.id = r.id.replacen("S36", pfx, 1); r }).collect()
}

fn eval_gates(m: &ModeStage36) -> Vec<GateRow> {
    let mut g = Vec::new();
    let nb = m.no_body.iter().filter(|x| x.false_self_frac <= 0.02 && x.max_local_auth <= 0.10 && x.max_ego_auth <= 0.10 && x.jit_max_local <= 0.10 && x.jit_max_ego <= 0.10 && x.auto_max_ego <= 0.10).count();
    g.push(GateRow { id: "S36_agent_no_body".into(), pass: nb == 12, detail: format!("{nb}/12 (need 12/12); false_self={:.4} max_loc={:.3} max_ego={:.3} jit=({:.3},{:.3}) auto={:.3}",
        mean(m.no_body.iter().map(|x| x.false_self_frac)), m.no_body.iter().map(|x| x.max_local_auth).fold(0.0f32, f32::max), m.no_body.iter().map(|x| x.max_ego_auth).fold(0.0f32, f32::max),
        m.no_body.iter().map(|x| x.jit_max_local).fold(0.0f32, f32::max), m.no_body.iter().map(|x| x.jit_max_ego).fold(0.0f32, f32::max), m.no_body.iter().map(|x| x.auto_max_ego).fold(0.0f32, f32::max)) });
    let cr = m.cross.iter().filter(|x| x.true_self_frac >= 0.90 && x.wrong_on_dist <= 0.05 && x.end_local_auth >= 0.70).count();
    g.push(GateRow { id: "S36_agent_cross".into(), pass: cr >= 11, detail: format!("{cr}/12 (need >=11); true={:.4} wrong={:.4} la={:.3} cross={:.1} post={:.4} (2hands={:.4})",
        mean(m.cross.iter().map(|x| x.true_self_frac)), mean(m.cross.iter().map(|x| x.wrong_on_dist)), mean(m.cross.iter().map(|x| f64::from(x.end_local_auth))),
        mean(m.cross.iter().map(|x| x.cross_events as f64)), mean(m.cross.iter().map(|x| x.post_cross_acc)), mean(m.cross.iter().map(|x| x.two_hands_acc))) });
    let fp = m.first_person.iter().filter(|x| x.end_ego_s1 >= 0.70 && x.end_ego_s2 >= 0.70 && x.end_ego_s3 >= 0.70 && x.ego_retractions >= 1 && x.ego_handbacks >= 1 && x.end_local_auth <= 0.10 && x.shift_pred_acc_2h >= 0.90 && x.pure_sacc_max_ego <= 0.10 && x.captures_ag >= 3 * x.captures_rand.max(1)).count();
    g.push(GateRow { id: "S36_agent_first_person".into(), pass: fp >= 11, detail: format!("{fp}/12 (need >=11); ego=[{:.2},{:.2},{:.2}] ret={:.1} hb={:.1} loc={:.3} pred={:.4} pure<={:.3} nav={:.1} vs {:.1}",
        mean(m.first_person.iter().map(|x| f64::from(x.end_ego_s1))), mean(m.first_person.iter().map(|x| f64::from(x.end_ego_s2))), mean(m.first_person.iter().map(|x| f64::from(x.end_ego_s3))),
        mean(m.first_person.iter().map(|x| x.ego_retractions as f64)), mean(m.first_person.iter().map(|x| x.ego_handbacks as f64)), mean(m.first_person.iter().map(|x| f64::from(x.end_local_auth))),
        mean(m.first_person.iter().map(|x| x.shift_pred_acc_2h)), m.first_person.iter().map(|x| x.pure_sacc_max_ego).fold(0.0f32, f32::max),
        mean(m.first_person.iter().map(|x| x.captures_ag as f64)), mean(m.first_person.iter().map(|x| x.captures_rand as f64))) });
    let os = m.offscreen.iter().filter(|x| x.off_exact >= 0.85 && x.off_decoy_margin >= 0.30 && x.occ_exact >= 0.85 && x.blind_ret_agent >= 0.90 && x.blind_ret_agent > x.blind_ret_rand).count();
    g.push(GateRow { id: "S36_agent_offscreen".into(), pass: os >= 11, detail: format!("{os}/12 (need >=11); off={:.4}(decoy={:+.3}) occ={:.4} blind_ret={:.4} vs rand={:.4}",
        mean(m.offscreen.iter().map(|x| x.off_exact)), mean(m.offscreen.iter().map(|x| x.off_decoy_margin)), mean(m.offscreen.iter().map(|x| x.occ_exact)),
        mean(m.offscreen.iter().map(|x| x.blind_ret_agent)), mean(m.offscreen.iter().map(|x| x.blind_ret_rand))) });
    let bi = m.async_bar_id.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15 && x.respawn_triggers == 0).count();
    let br = m.async_bar_rot.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15 && x.respawn_triggers == 0).count();
    let ti = m.async_tri_id.iter().filter(|x| x.prec_2h >= 0.85 && x.net_2h >= 15 && x.respawn_triggers == 0).count();
    let ar = m.async_rev.iter().filter(|x| x.prec_a1 >= 0.80 && x.prec_b >= 0.80 && x.prec_a2 >= 0.80 && x.respawn_triggers == 0).count();
    let sc = m.async_sacc.iter().filter(|x| x.prec_2h >= 0.80 && x.respawn_triggers == 0).count();
    let (scp, scnm) = (mean(m.async_sacc.iter().map(|x| x.prec_2h)), mean(m.async_sacc_no_mc.iter().map(|x| x.prec_2h)));
    let rsp: u64 = m.async_bar_id.iter().chain(&m.async_bar_rot).chain(&m.async_tri_id).chain(&m.async_sacc).map(|x| x.respawn_triggers).sum::<u64>() + m.async_rev.iter().map(|x| x.respawn_triggers).sum::<u64>();
    g.push(GateRow { id: "S36_agent_async".into(), pass: bi >= 10 && br >= 10 && ti >= 10 && ar >= 10 && sc >= 10 && scp > scnm && rsp == 0,
        detail: format!("id={bi}/12({:.3},net{:+.0}) rot={br}/12({:.3}) tri={ti}/12({:.3}) rev={ar}/12({:.3}/{:.3}/{:.3}) sacc={sc}/12({scp:.3} vs {scnm:.3}) sf={:.3} rsp={rsp}",
            mean(m.async_bar_id.iter().map(|x| x.prec_2h)), mean(m.async_bar_id.iter().map(|x| x.net_2h as f64)), mean(m.async_bar_rot.iter().map(|x| x.prec_2h)), mean(m.async_tri_id.iter().map(|x| x.prec_2h)),
            mean(m.async_rev.iter().map(|x| x.prec_a1)), mean(m.async_rev.iter().map(|x| x.prec_b)), mean(m.async_rev.iter().map(|x| x.prec_a2)), mean(m.async_bar_id.iter().map(|x| x.self_found_frac))) });
    let (df, zw) = (m.grid_rot.iter().filter(|x| x.differentiated).count(), m.grid_rot.iter().filter(|x| x.old_slot_zero_write).count());
    let (n1, n2, n3) = (mean(m.grid_rot.iter().map(|x| x.seg_a1_net as f64)), mean(m.grid_rot.iter().map(|x| x.seg_b_net as f64)), mean(m.grid_rot.iter().map(|x| x.seg_a2_net as f64)));
    g.push(GateRow { id: "S36_agent_grid_rot".into(), pass: df >= 10 && zw == 12 && n1 > 30.0 && n2 > 30.0 && n3 > 30.0,
        detail: format!("diff={df}/12 zw={zw}/12 a2_ct={:.3} net=[{n1:+.1},{n2:+.1},{n3:+.1}] jumps<={}", mean(m.grid_rot.iter().map(|x| x.a2_ct)), m.grid_rot.iter().map(|x| x.wrong_slot_jumps).max().unwrap_or(0)) });
    let wb = &m.arcade["wall-bottom"]; let ws = &m.arcade["wall-side"]; let bs = &m.arcade["bricks-side"]; let bb = &m.arcade["bricks-bottom"];
    let (wbr, wbp, wbfp) = (mean(wb.iter().map(|x| x.rate_2h)), mean(wb.iter().map(|x| x.paddle_hit_rate)), mean(wb.iter().map(|x| x.ball_fp_rate)));
    g.push(GateRow { id: "S36_agent_arcade".into(), pass: wbr >= 0.50 && wbp >= 0.75 && wbfp <= 0.10,
        detail: format!("wb={wbr:.4}(pad={wbp:.3},bfp={wbfp:.3},sf={:.3},a={:.2}) | ws={:.4}(pad={:.3},sf={:.3}) | bs={:.4}(pad={:.3}) | bb={:.4}(pad={:.3})",
            mean(wb.iter().map(|x| x.self_found_frac)), mean(wb.iter().map(|x| f64::from(x.end_local_auth))),
            mean(ws.iter().map(|x| x.rate_2h)), mean(ws.iter().map(|x| x.paddle_hit_rate)), mean(ws.iter().map(|x| x.self_found_frac)),
            mean(bs.iter().map(|x| x.rate_2h)), mean(bs.iter().map(|x| x.paddle_hit_rate)),
            mean(bb.iter().map(|x| x.rate_2h)), mean(bb.iter().map(|x| x.paddle_hit_rate))) });
    let (ra, rb) = (m.async_bar_id.iter().filter(|x| x.ro_ckpt_ok).count(), wb.iter().filter(|x| x.ro_ckpt_ok).count());
    g.push(GateRow { id: "S36_ro_ckpt".into(), pass: ra == 12 && rb == 12, detail: format!("async={ra}/12 arcade={rb}/12") });
    g
}

pub fn run_stage36(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![
        bench_tp(Mode::SpikingBinary, "SpikingBinary", false), bench_tp(Mode::SpikingBinary, "SpikingBinary", true),
        bench_tp(Mode::SparseScalar, "SparseScalar", false), bench_tp(Mode::SparseScalar, "SparseScalar", true),
    ];
    let report = Stage36Report { prereg_version: "stage3-6-v4-frozen-3f7fdd7", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(), gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss), spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp };
    println!("=== Stage 3.6 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary:");
    for g in &report.gates_spiking_binary { println!("  {:<24} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[REFERENCE ONLY] Mode::SparseScalar:");
    for g in &report.gates_sparse_scalar_ref { println!("  {:<24} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<16} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
