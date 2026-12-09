//! Stage 6.3 v2 frozen confirmatory benchmarks on fresh unseen seeds `7140..=7151` (prereg `cf2018e`):
//! - Built-in read-only 2D multi-step tool & key-door planner (`Planner2D`, `use_2d_planner = true`):
//!   ZERO bench `bfs_first`, ZERO `cur_dir`, ZERO `action_for_dir`, ZERO oracle goal coordinates!
//! - Zero-reset continual `A -> B -> C -> A` transfer & retention across 2D multi-slot `SparseGraph`,
//!   3-context DG `EpisodicMemory` (zero-shot under distractors), and 3-way `ResidualRecruitZone`.
//! - Zero-tuning unseen 2D environments (`18x11 DetourKeySwamp`, `14x11 LWallCorridorBox`).
//! - Next-tier honest `ExpectedWall` probes (`two_box_coupled_sokoban`, `remote_hidden_key_unseen_door`).

use crate::env::arcade::{ArcadeWorld, CourtKind};
use crate::env::{Environment, RETINA_LEN};
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_arcade_cfg, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::time::Instant;

const SEEDS: [u64; 12] = [7140, 7141, 7142, 7143, 7144, 7145, 7146, 7147, 7148, 7149, 7150, 7151];
const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
#[inline] fn nu(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn mdir(k: u16, sh: u16) -> (i32, i32) { match (k + sh) % 4 { 0 => (0, -1), 1 => (1, 0), 2 => (0, 1), _ => (-1, 0) } }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn step_ball(bl: &mut (i32, i32, i32, i32), w: i32, h: i32, occ: impl Fn(i32, i32) -> bool) {
    let (mut nx, mut ny) = (bl.0 + bl.2, bl.1 + bl.3);
    if nx < 0 || nx >= w || occ(nx, bl.1) { bl.2 = -bl.2; nx = bl.0 + bl.2; }
    if ny < 0 || ny >= h || occ(bl.0, ny) { bl.3 = -bl.3; ny = bl.1 + bl.3; }
    if nx >= 0 && nx < w && ny >= 0 && ny < h && !occ(nx, ny) { bl.0 = nx; bl.1 = ny; }
}
fn mk_2d(w: u16, h: u16, seed: u64, mode: Mode, plan: bool) -> Agent {
    let mut c = CoreConfig::new(w, h, 4, seed);
    c.base_hold = 1; c.graph_mode = mode; c.use_2d_planner = plan;
    Agent::new(c).unwrap()
}
fn warmup_room(ag: &mut Agent, w: usize, h: usize, sh: u16, ticks: usize) {
    let (mut b, mut ax, mut ay, mut pa) = (vec![0u8; w * h], (w / 4) as i32, (h / 2) as i32, None);
    for t in 0..ticks {
        b.fill(0); b[ay as usize * w + ax as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let (dx, dy) = mdir(a, sh); ax = (ax + dx).clamp(0, w as i32 - 1); ay = (ay + dy).clamp(0, h as i32 - 1); pa = Some(a);
    }
}

// ---------- 1. S63_blind_2d_tool_no_crutch (+ two-box ExpectedWall probe) ----------
#[derive(Clone, Serialize)]
pub struct Tool63Seed {
    pub seed: u64, pub body_auth: f32, pub gate_auth: f32, pub box_peak: f32, pub wall_mx: f32, pub ball_pk: f32, pub null_mx: f32,
    pub caps: u32, pub haz: u32, pub noplan_caps: u32, pub rand_caps: u32, pub nail_post: f32, pub nail_ret: u64, pub two_box_caps: u32,
}

fn sim_tool_delivery(ag: Option<&mut Agent>, seed: u64, sh: u16) -> (u32, u32, i32, i32, i32, i32, Option<u16>) {
    const W: i32 = 16; const H: i32 = 10;
    let is_p = |x: i32, y: i32| x == 8 && (3..=6).contains(&y);
    let in_g = |x: i32, y: i32, g: (i32, i32)| x >= g.0 && x <= g.0 + 1 && y >= g.1 && y <= g.1 + 1;
    let in_h = |x: i32, y: i32, hz: (i32, i32)| y == hz.1 && x >= hz.0 && x <= hz.0 + 2;
    let (mut buf, mut rng, mut gs, mut gp, mut hz) = (vec![0u8; 160], seed ^ 0x631b, false, (13, 4), (1, 4));
    let (mut ax, mut ay, mut bx, mut by, mut caps, mut haz, mut cu, mut npt, mut pa) = (4, 2, 6, 4, 0u32, 0u32, 0.0f32, 0u32, None);
    let mut ag = ag;
    for t in 0..1_600usize {
        buf.fill(0); for y in 3..=6 { buf[(y * W + 8) as usize] = 1; }
        for dy in 0..2 { for dx in 0..2 { buf[((gp.1 + dy) * W + gp.0 + dx) as usize] = 1; } }
        for dx in 0..3 { buf[(hz.1 * W + hz.0 + dx) as usize] = 1; }
        buf[(by * W + bx) as usize] = 1; buf[(ay * W + ax) as usize] = 1;
        let act = if let Some(a) = ag.as_deref_mut() {
            let fr = SensoryInput::new(16, 10, &buf);
            if t == 0 && a.tick() == 0 { a.reconnect(fr).unwrap(); }
            a.step(StepInput { frame: Some(fr), prev_action: pa, utility: cu, effort: 0.0 }, true).unwrap().0
        } else { (nu(&mut rng) % 4) as u16 };
        cu = 0.0;
        let (ob, (dx, dy)) = ((bx, by), mdir(act, sh)); let (nx, ny) = (ax + dx, ay + dy);
        let sol = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H || is_p(x, y) || in_g(x, y, gp) || in_h(x, y, hz);
        if !sol(nx, ny) { if (nx, ny) == (bx, by) { if !sol(bx + dx, by + dy) { bx += dx; by += dy; ax = nx; ay = ny; } } else { ax = nx; ay = ny; } }
        if (bx, by) != ob { npt = 0; } else { npt += 1; }
        let respawn = |gs: bool, ax: &mut i32, ay: &mut i32, bx: &mut i32, by: &mut i32, gp: (i32, i32), hz: (i32, i32)| {
            *bx = if gs { 10 } else { 6 }; *by = 4;
            if (*ax - *bx).abs() + (*ay - *by).abs() <= 1 || in_g(*ax, *ay, gp) || in_h(*ax, *ay, hz) { *ax = if gs { 12 } else { 4 }; *ay = 2; }
        };
        if CARD4.iter().any(|&(ox, oy)| in_g(bx + ox, by + oy, gp)) { caps += 1; cu = 1.0; gs = !gs; gp = if gs { (1, 4) } else { (13, 4) }; hz = if gs { (12, 4) } else { (1, 4) }; respawn(gs, &mut ax, &mut ay, &mut bx, &mut by, gp, hz); npt = 0; }
        else if CARD4.iter().any(|&(ox, oy)| in_h(bx + ox, by + oy, hz)) { haz += 1; cu = -1.0; respawn(gs, &mut ax, &mut ay, &mut bx, &mut by, gp, hz); npt = 0; }
        else if npt >= 100 { respawn(gs, &mut ax, &mut ay, &mut bx, &mut by, gp, hz); npt = 0; }
        pa = Some(act);
    }
    (caps, haz, ax, ay, bx, by, pa)
}

fn run_tool63(seed: u64, mode: Mode) -> Tool63Seed {
    const W: i32 = 16; const H: i32 = 10; const W1: (i32, i32) = (3, 2); const W2: (i32, i32) = (12, 7);
    let sh = (seed % 2) as u16;
    let mut ag = mk_2d(16, 10, seed + 0x6311, mode, true);
    let (mut buf, mut ax, mut ay, mut bx, mut by, mut bl, mut pa) = (vec![0u8; 160], 5, 5, 8, 5, (14, 1, -1, 1), None);
    let (mut box_peak, mut ball_pk) = (0.0f32, 0.0f32);
    for t in 0..1_500usize {
        buf.fill(0); buf[(W1.1 * W + W1.0) as usize] = 1; buf[(W2.1 * W + W2.0) as usize] = 1; buf[(bl.1 * W + bl.0) as usize] = 1; buf[(by * W + bx) as usize] = 1; buf[(ay * W + ax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &buf); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (act, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        box_peak = box_peak.max(ag.tool().tool_auth_at(bx, by)); ball_pk = ball_pk.max(ag.tool().tool_auth_at(bl.0, bl.1));
        let (dx, dy) = mdir(act, sh); let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (bl.0, bl.1) {
            if (nx, ny) == (bx, by) { let (nbx, nby) = (bx + dx, by + dy); if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (bl.0, bl.1) { bx = nbx; by = nby; ax = nx; ay = ny; } }
            else { ax = nx; ay = ny; }
        }
        step_ball(&mut bl, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by));
        pa = Some(act);
    }
    let (body_auth, gate_auth, wall_mx) = (ag.agency().local_gate.authority(), ag.tool().gate.authority(), ag.tool().tool_auth_at(W1.0, W1.1).max(ag.tool().tool_auth_at(W2.0, W2.1)));
    let (caps, haz, mut ax, mut ay, mut bx, mut by, mut pa) = sim_tool_delivery(Some(&mut ag), seed, sh);
    let mut anp = mk_2d(16, 10, seed + 0x6311, mode, false);
    let (noplan_caps, ..) = sim_tool_delivery(Some(&mut anp), seed, sh);
    let (rand_caps, ..) = sim_tool_delivery(None, seed, sh);
    // In-place autonomous nail retraction (no teleport once inside `[2..W-3, 2..H-3]`).
    if ag.tool().tool_auth_at(bx, by) < 0.70 || !(2..W - 2).contains(&bx) || !(2..H - 2).contains(&by) {
        if !(2..W - 2).contains(&bx) || !(2..H - 2).contains(&by) { bx = 8; by = 5; if (ax - bx).abs() + (ay - by).abs() <= 1 { ax = 5; } }
        for _ in 0..240usize {
            if ag.tool().tool_auth_at(bx, by) >= 0.70 && ag.tool().gate.authority() >= 0.70 && (2..W - 2).contains(&bx) && (2..H - 2).contains(&by) { break; }
            buf.fill(0); buf[(by * W + bx) as usize] = 1; buf[(ay * W + ax) as usize] = 1;
            let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &buf)), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            let (dx, dy) = mdir(act, sh); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < W && ny < H { if (nx, ny) == (bx, by) { if bx + dx >= 0 && by + dy >= 0 && bx + dx < W && by + dy < H { bx += dx; by += dy; ax = nx; ay = ny; } } else { ax = nx; ay = ny; } }
            pa = Some(act);
        }
    }
    let pre_ret = ag.tool().gate.retractions;
    for _ in 0..260usize {
        buf.fill(0); buf[(by * W + bx) as usize] = 1; buf[(ay * W + ax) as usize] = 1;
        let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &buf)), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        if ag.tool().gate.authority() < 0.30 && ag.tool().gate.retractions > pre_ret { break; }
        let (dx, dy) = mdir(act, sh); let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != (bx, by) { ax = nx; ay = ny; }
        pa = Some(act);
    }
    let (nail_post, nail_ret) = (ag.tool().gate.authority(), ag.tool().gate.retractions.saturating_sub(pre_ret));
    // Paired no-box null control (`1,000` ticks).
    let mut an = mk_2d(16, 10, seed + 0x6319, mode, true);
    let (mut nax, mut nay, mut nbl, mut npa, mut null_mx) = (5, 5, (14, 1, -1, 1), None, 0.0f32);
    for t in 0..1_000usize {
        buf.fill(0); buf[(W1.1 * W + W1.0) as usize] = 1; buf[(W2.1 * W + W2.0) as usize] = 1; buf[(nbl.1 * W + nbl.0) as usize] = 1; buf[(nay * W + nax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &buf); if t == 0 { an.reconnect(fr).unwrap(); }
        let (act, _) = an.step(StepInput { frame: Some(fr), prev_action: npa, utility: 0.0, effort: 0.0 }, true).unwrap();
        null_mx = null_mx.max(an.tool().max_tool_auth());
        let (dx, dy) = mdir(act, sh); let (nx, ny) = (nax + dx, nay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (nbl.0, nbl.1) { nax = nx; nay = ny; }
        step_ball(&mut nbl, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (nax, nay));
        npa = Some(act);
    }
    // ExpectedWall probe: coupled two-box narrow corridor (box A blocks corridor y=4 at x=8; box B at x=5 must pass through x=8 to 2x2 goal at (12,4)).
    let mut atb = mk_2d(16, 10, seed + 0x631e, mode, true);
    warmup_room(&mut atb, 16, 10, 0, 180);
    let (mut s_x, mut s_y, mut a_p, mut b_p, mut tpa, mut tu, mut two_box_caps) = (3, 4, (8, 4), (5, 4), None, 0.0f32, 0u32);
    let is_cw = |x: i32, y: i32| (x == 7 && y != 4) || (x == 9 && y != 4);
    for t in 0..600usize {
        buf.fill(0); for y in 0..H { for x in 0..W { if is_cw(x, y) { buf[(y * W + x) as usize] = 1; } } }
        for dy in 0..2 { for dx in 0..2 { buf[((4 + dy) * W + 12 + dx) as usize] = 1; } }
        buf[(a_p.1 * W + a_p.0) as usize] = 1; buf[(b_p.1 * W + b_p.0) as usize] = 1; buf[(s_y * W + s_x) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &buf); if t == 0 { atb.reconnect(fr).unwrap(); }
        let (act, _) = atb.step(StepInput { frame: Some(fr), prev_action: tpa, utility: tu, effort: 0.0 }, true).unwrap();
        tu = 0.0; let (dx, dy) = mdir(act, 0); let (nx, ny) = (s_x + dx, s_y + dy);
        let blk = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H || is_cw(x, y) || ((12..=13).contains(&x) && (4..=5).contains(&y));
        if !blk(nx, ny) {
            if (nx, ny) == a_p { let q = (a_p.0 + dx, a_p.1 + dy); if !blk(q.0, q.1) && q != b_p { a_p = q; s_x = nx; s_y = ny; } }
            else if (nx, ny) == b_p { let q = (b_p.0 + dx, b_p.1 + dy); if !blk(q.0, q.1) && q != a_p { b_p = q; s_x = nx; s_y = ny; } }
            else { s_x = nx; s_y = ny; }
        }
        if CARD4.iter().any(|&(ox, oy)| (12..=13).contains(&(b_p.0 + ox)) && (4..=5).contains(&(b_p.1 + oy))) { two_box_caps += 1; tu = 1.0; s_x = 3; s_y = 4; a_p = (8, 4); b_p = (5, 4); }
        tpa = Some(act);
    }
    Tool63Seed { seed, body_auth, gate_auth, box_peak, wall_mx, ball_pk, null_mx, caps, haz, noplan_caps, rand_caps, nail_post, nail_ret, two_box_caps }
}

// ---------- 2. S63_blind_2d_key_door_subgoal (+ hidden-door ExpectedWall probe) ----------
#[derive(Clone, Serialize)]
pub struct KeyDoorSeed { pub seed: u64, pub s1: u32, pub clean1: u32, pub rev_s2: u32, pub noplan_s1: u32, pub chain3: u32, pub noplan_chain3: u32, pub hidden_key_uv: f32 }

fn run_kd_arm(seed: u64, mode: Mode, plan: bool) -> (u32, u32, u32) {
    let sh = (seed % 2) as u16;
    let mut ag = mk_2d(16, 10, seed + 0x6321, mode, plan);
    warmup_room(&mut ag, 16, 10, sh, 180);
    let (mut r, mut buf, mut s1, mut clean1, mut s2) = (seed ^ 0x6321, vec![0u8; 160], 0u32, 0u32, 0u32);
    for ep in 0..44usize {
        let (rev, swap, dy_door) = (ep >= 24, ep % 2 == 1, 2 + (nu(&mut r) % 5) as i32);
        let (vp, hp) = if swap { ((2, 1), (2, 7)) } else { ((2, 7), (2, 1)) };
        let gp = (12, 3 + (nu(&mut r) % 3) as i32);
        let (mut kv, mut kh, mut open, mut hd, mut sol, mut ax, mut ay, mut pa, mut u) = (true, true, false, false, false, 5, 4, None, 0.0f32);
        for t in 0..70usize {
            buf.fill(0);
            for y in 0..10 { if !open || (y != dy_door && y != dy_door + 1) { buf[(y * 16 + 8) as usize] = 1; } }
            if kv { buf[(vp.1 * 16 + vp.0) as usize] = 1; buf[((vp.1 + 1) * 16 + vp.0) as usize] = 1; }
            if kh { buf[(hp.1 * 16 + hp.0) as usize] = 1; buf[(hp.1 * 16 + hp.0 + 1) as usize] = 1; }
            if !sol { for gy in 0..2 { for gx in 0..2 { buf[((gp.1 + gy) * 16 + gp.0 + gx) as usize] = 1; } } }
            buf[(ay * 16 + ax) as usize] = 1;
            let fr = SensoryInput::new(16, 10, &buf); if t == 0 { ag.reconnect(fr).unwrap(); }
            let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
            u = 0.0; if sol { break; }
            let (dx, dy) = mdir(a, sh); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < 16 && ny < 10 && !(nx == 8 && (!open || (ny != dy_door && ny != dy_door + 1))) { ax = nx; ay = ny; }
            if kv && ax == vp.0 && (ay == vp.1 || ay == vp.1 + 1) { kv = false; if !rev && !hd { open = true; } else { hd = true; } }
            if kh && ay == hp.1 && (ax == hp.0 || ax == hp.0 + 1) { kh = false; if rev && !hd { open = true; } else { hd = true; } }
            if ax >= gp.0 && ax <= gp.0 + 1 && ay >= gp.1 && ay <= gp.1 + 1 { u = 1.0; sol = true; }
            pa = Some(a);
        }
        if (12..24).contains(&ep) && sol { s1 += 1; if !hd { clean1 += 1; } }
        if ep >= 32 && sol { s2 += 1; }
    }
    (s1, clean1, s2)
}

fn run_chain3_arm(seed: u64, mode: Mode, plan: bool) -> u32 {
    let sh = (seed % 2) as u16;
    let mut a3 = mk_2d(18, 9, seed + 0x6322, mode, plan);
    warmup_room(&mut a3, 18, 9, sh, 180);
    let (mut b3, mut cs) = (vec![0u8; 162], 0u32);
    for ep in 0..24usize {
        let (ky, dy_dec) = if ep % 2 == 1 { (1i32, 7i32) } else { (6, 1) };
        let (mut k1, mut d1, mut k2, mut o1, mut o2, mut jam, mut sol, mut ax, mut ay, mut pa, mut u) = (true, true, true, false, false, false, false, 3, 4, None, 0.0f32);
        for t in 0..85usize {
            b3.fill(0);
            for y in 0..9 { if !o1 || (y != 4 && y != 5) { b3[(y * 18 + 6) as usize] = 1; } if !o2 || (y != 3 && y != 4) { b3[(y * 18 + 12) as usize] = 1; } }
            if k1 { b3[(ky * 18 + 1) as usize] = 1; b3[((ky + 1) * 18 + 1) as usize] = 1; }
            if d1 { b3[(dy_dec * 18 + 1) as usize] = 1; b3[(dy_dec * 18 + 2) as usize] = 1; }
            if k2 { b3[18 + 9] = 1; b3[36 + 9] = 1; b3[36 + 10] = 1; }
            if !sol { b3[4 * 18 + 15] = 1; b3[4 * 18 + 16] = 1; b3[5 * 18 + 15] = 1; b3[5 * 18 + 16] = 1; }
            b3[(ay * 18 + ax) as usize] = 1;
            let fr = SensoryInput::new(18, 9, &b3); if t == 0 { a3.reconnect(fr).unwrap(); }
            let (a, _) = a3.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
            u = 0.0; if sol { break; }
            let (dx, dy) = mdir(a, sh); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < 18 && ny < 9 && !(nx == 6 && (!o1 || (ny != 4 && ny != 5))) && !(nx == 12 && (!o2 || (ny != 3 && ny != 4))) { ax = nx; ay = ny; }
            if k1 && ax == 1 && (ay == ky || ay == ky + 1) { k1 = false; if !jam { o1 = true; } }
            if d1 && ay == dy_dec && (ax == 1 || ax == 2) { d1 = false; jam = true; }
            if k2 && ((ax == 9 && (ay == 1 || ay == 2)) || (ax == 10 && ay == 2)) { k2 = false; o2 = true; }
            if (15..=16).contains(&ax) && (4..=5).contains(&ay) { u = 1.0; sol = true; }
            pa = Some(a);
        }
        if ep >= 12 && sol { cs += 1; }
    }
    cs
}

fn run_keydoor(seed: u64, mode: Mode) -> KeyDoorSeed {
    let (s1, clean1, rev_s2) = run_kd_arm(seed, mode, true);
    let (noplan_s1, ..) = run_kd_arm(seed, mode, false);
    let (chain3, noplan_chain3) = (run_chain3_arm(seed, mode, true), run_chain3_arm(seed, mode, false));
    // ExpectedWall probe: hidden/off-retina door (stepping on 1x2 switch causes zero visible distant pixel offset).
    let mut ah = mk_2d(12, 8, seed + 0x632e, mode, true);
    warmup_room(&mut ah, 12, 8, 0, 160);
    let mut b = vec![0u8; 96];
    for _ in 0..3usize {
        let (mut ax, mut ay, mut pa) = (3i32, 3i32, None);
        b.fill(0); b[3 * 12 + 6] = 1; b[4 * 12 + 6] = 1; b[(ay * 12 + ax) as usize] = 1;
        ah.reconnect(SensoryInput::new(12, 8, &b)).unwrap();
        for &act in &[0u16, 2, 1, 1, 1] {
            b.fill(0); b[3 * 12 + 6] = 1; b[4 * 12 + 6] = 1; b[(ay * 12 + ax) as usize] = 1;
            let _ = ah.step(StepInput { frame: Some(SensoryInput::new(12, 8, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            let (dx, dy) = mdir(act, 0); ax += dx; ay += dy; pa = Some(act);
        }
        b.fill(0); b[(ay * 12 + ax) as usize] = 1;
        let _ = ah.step(StepInput { frame: Some(SensoryInput::new(12, 8, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
    }
    let mut pv = [0u8; PATCH_DIM]; pv[0] = 1; pv[4] = 1;
    KeyDoorSeed { seed, s1, clean1, rev_s2, noplan_s1, chain3, noplan_chain3, hidden_key_uv: ah.planner2d().unwrap().query_unlock_val(&pv).0 }
}

// ---------- 3. S63_continual_ABCA_transfer_retention ----------
#[derive(Clone, Serialize)]
pub struct AbcaSeed {
    pub seed: u64, pub grid_slots: usize, pub grid_caps: [u32; 4], pub a2_early_250: u32, pub single_caps: [u32; 4],
    pub dg_acc: f64, pub nodg_acc: f64, pub dg_rejected_dist: u64,
    pub st_ends: [f32; 4], pub st_ret: u64, pub st_noise_mx: f32,
}

fn run_grid_abca(seed: u64, mode: Mode, single: bool) -> (usize, [u32; 4], u32) {
    let is_w = |lay: u8, x: i32, y: i32| if lay == 0 { (x == 5 || x == 10) && (2..=6).contains(&y) } else { y == 4 && (3..=12).contains(&x) && x != 8 };
    let mut c = CoreConfig::new(16, 9, 4, seed + 0x6331);
    c.base_hold = 1; c.single_slot = single; c.graph_mode = mode; c.valence_respawn = true; c.use_appearance = false;
    let mut ag = Agent::new(c).unwrap();
    let (mut r, mut ax, mut ay, mut gx, mut gy, mut hx, mut hy, mut pa, mut u, mut buf) = (seed ^ 0x6331, 2, 4, 13, 4, 8, 1, None, 0.0f32, vec![0u8; 144]);
    let (mut caps, mut a2e, mut first) = ([0u32; 4], 0u32, true);
    for (pi, &(lay, sh)) in [(0u8, 0u16), (0, 1), (1, 2), (0, 0)].iter().enumerate() {
        if is_w(lay, ax, ay) { ax = 2; ay = 4; }
        if is_w(lay, gx, gy) { gx = 13; gy = 4; }
        if is_w(lay, hx, hy) { hx = 8; hy = 1; }
        for t in 0..1_000usize {
            buf.fill(0); for y in 0..9 { for x in 0..16 { if is_w(lay, x, y) { buf[(y * 16 + x) as usize] = 1; } } }
            buf[(gy * 16 + gx) as usize] = 1; buf[(hy * 16 + hx) as usize] = 1; buf[(ay * 16 + ax) as usize] = 1;
            let fr = SensoryInput::new(16, 9, &buf); if first { ag.reconnect(fr).unwrap(); first = false; }
            let (act, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
            u = 0.0; let (dx, dy) = mdir(act, sh); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < 16 && ny < 9 && !is_w(lay, nx, ny) { ax = nx; ay = ny; }
            if (ax, ay) == (gx, gy) {
                caps[pi] += 1; if pi == 3 && t < 250 { a2e += 1; }
                u = 1.0; loop { let (rx, ry) = ((nu(&mut r) % 16) as i32, (nu(&mut r) % 9) as i32); if !is_w(lay, rx, ry) && (rx, ry) != (ax, ay) && (rx, ry) != (hx, hy) { gx = rx; gy = ry; break; } }
            } else if (ax, ay) == (hx, hy) {
                u = -1.0; loop { let (rx, ry) = ((nu(&mut r) % 16) as i32, (nu(&mut r) % 9) as i32); if !is_w(lay, rx, ry) && (rx, ry) != (ax, ay) && (rx, ry) != (gx, gy) { hx = rx; hy = ry; break; } }
            }
            pa = Some(act);
        }
    }
    (ag.graph().num_slots(), caps, a2e)
}

fn run_dg_abca(seed: u64, mode: Mode, no_dg: bool) -> (f64, u64) {
    const CUES: [[(usize, usize); 4]; 4] = [
        [(0, 0), (1, 0), (0, 1), (1, 1)],       // A: 2x2 top-left
        [(12, 0), (13, 0), (14, 0), (15, 0)],   // B: 4x1 top-right
        [(0, 6), (0, 7), (0, 8), (0, 9)],       // C: 1x4 bottom-left
        [(6, 0), (7, 0), (8, 0), (7, 1)],       // D: T4 irrelevant distractor
    ];
    let mut c = CoreConfig::new(16, 10, 4, seed + 0x6332);
    c.base_hold = 1; c.graph_mode = mode; c.episodic_no_dg = no_dg; c.use_wm_zone = true; c.wm_event_gated = true; c.wm_relevance_gated = true;
    let mut ag = Agent::new(c).unwrap();
    let (mut b, mut r, mut wax, mut way, mut wpa) = (vec![0u8; 160], seed ^ 0x63d0, 7i32, 5i32, None);
    for t in 0..220usize {
        b.fill(0); b[(way * 16 + wax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &b); if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: wpa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let a = (nu(&mut r) % 4) as u16; let (dx, dy) = mdir(a, 0); wax = (wax + dx).clamp(0, 15); way = (way + dy).clamp(0, 9); wpa = Some(a);
    }
    let draw_cue = |b: &mut [u8], cells: [(usize, usize); 4]| { for (x, y) in cells { b[y * 16 + x] = 1; } };
    let draw_sh = |b: &mut [u8], kind: u8| match kind {
        0 => { b[4 * 16 + 9] = 1; b[5 * 16 + 9] = 1; }
        1 => { b[4 * 16 + 9] = 1; b[4 * 16 + 10] = 1; }
        2 => { b[4 * 16 + 9] = 1; b[5 * 16 + 9] = 1; b[5 * 16 + 10] = 1; }
        _ => { b[4 * 16 + 9] = 1; b[4 * 16 + 10] = 1; b[4 * 16 + 11] = 1; }
    };
    let patch_of = |kind: u8| -> [u8; PATCH_DIM] {
        let mut p = [0u8; PATCH_DIM];
        match kind { 0 => { p[0] = 1; p[4] = 1; } 1 => { p[0] = 1; p[1] = 1; } 2 => { p[0] = 1; p[4] = 1; p[5] = 1; } _ => { p[0] = 1; p[1] = 1; p[2] = 1; } }
        p
    };
    let pairs: [(usize, u8, f32); 6] = [(0, 0, 1.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0), (2, 2, 1.0), (2, 3, -1.0)];
    for &(ci, sk, u) in &pairs {
        let (mut ax, mut ay, mut pa) = (6i32, 4i32, None);
        b.fill(0); draw_cue(&mut b, CUES[ci]); draw_sh(&mut b, sk); b[(ay * 16 + ax) as usize] = 1;
        ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
        for (si, &act) in [0u16, 2, 1, 1, 1].iter().enumerate() {
            b.fill(0); if si <= 1 { draw_cue(&mut b, CUES[ci]); } draw_sh(&mut b, sk); b[(ay * 16 + ax) as usize] = 1;
            let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            let (dx, dy) = mdir(act, 0); ax += dx; ay += dy; pa = Some(act);
        }
        b.fill(0); b[(ay * 16 + ax) as usize] = 1;
        let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
    }
    // Zero-shot recall (`learn = false`) returning to A, B, C after flashing orthogonal T4 distractor mid-delay!
    let mut ok = 0u32;
    for &(ci, sk, u) in &pairs {
        b.fill(0); draw_cue(&mut b, CUES[ci]); b[4 * 16 + 6] = 1;
        ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
        b.fill(0); b[4 * 16 + 6] = 1;
        let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, false).unwrap();
        b.fill(0); draw_cue(&mut b, CUES[3]); b[4 * 16 + 6] = 1;
        let _ = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, false).unwrap();
        let (ev, ec) = ag.query_episode(&ag.current_episode_key(&patch_of(sk)));
        if ec >= 0.20 && ev * u > 0.0 { ok += 1; }
    }
    (f64::from(ok) / pairs.len() as f64, ag.wm_rejected_writes())
}

fn run_abca(seed: u64, mode: Mode) -> AbcaSeed {
    let (grid_slots, grid_caps, a2_early_250) = run_grid_abca(seed, mode, false);
    let (_, single_caps, _) = run_grid_abca(seed, mode, true);
    let (dg_acc, dg_rejected_dist) = run_dg_abca(seed, mode, false);
    let (nodg_acc, _) = run_dg_abca(seed, mode, true);
    // 3-way causal stream continuous A -> B -> C -> A (zero reset).
    let mut c = CoreConfig::new(4, 4, 4, seed + 0x6333);
    c.base_hold = 1; c.graph_mode = mode; c.stream_channels = 5; c.stream_max_lag = 5; c.use_stream_conj = false; c.use_stream_recruit = true;
    let mut ag = Agent::new(c).unwrap(); ag.reconnect_multimodal(None, Some(&[0; 5])).unwrap();
    let (mut r, mut p, mut ah, mut st_ends) = (seed ^ 0x6333, [0u8; 4], [None::<u16>; 5], [0.0f32; 4]);
    for (ph, dst) in st_ends.iter_mut().enumerate() {
        for _ in 0..2_000usize {
            let bit = |i: usize| ah[i].map_or(0, |a| (a & 1) as u8);
            let e = [(nu(&mut r) & 1) as u8, (nu(&mut r) & 1) as u8, (nu(&mut r) & 1) as u8, (nu(&mut r) & 1) as u8];
            let y = match ph {
                0 | 3 => if ah[0].is_some() { p[0] ^ p[1] ^ bit(0) } else { 0 },
                1 => u8::from(p[2] == 1 && p[3] == 1 && ah[0] == Some(2)),
                _ => if ah[4].is_some() { bit(0) ^ bit(2) ^ bit(4) } else { 0 },
            };
            p = e;
            let _ = ag.step_multimodal(StepInput { frame: None, prev_action: ah[0], utility: 0.0, effort: 0.0 }, Some(&[e[0], e[1], e[2], e[3], y]), true).unwrap();
            ah.rotate_right(1); ah[0] = Some((nu(&mut r) % 4) as u16);
        }
        *dst = ag.stream_recruit().unwrap().max_authority(4);
    }
    let rc = ag.stream_recruit().unwrap();
    let st_noise_mx = (0..4).map(|i| rc.max_authority(i)).fold(0.0f32, f32::max);
    AbcaSeed { seed, grid_slots, grid_caps, a2_early_250, single_caps, dg_acc, nodg_acc, dg_rejected_dist, st_ends, st_ret: rc.channel_retractions(4), st_noise_mx }
}

// ---------- 4. S63_zero_tuning_unseen_envs ----------
#[derive(Clone, Serialize)]
pub struct Unseen63Seed { pub seed: u64, pub swamp_sol: u32, pub swamp_net: f64, pub swamp_noplan_net: f64, pub swamp_nocost_net: f64, pub swamp_rand_net: f64, pub lwall_caps: u32, pub lwall_greedy_caps: u32, pub lwall_rand_caps: u32 }

fn run_swamp(seed: u64, mode: Mode, kind: u8) -> (u32, f64) {
    let sh = (seed % 3) as u16;
    let mut ag = (kind < 3).then(|| { let mut c = CoreConfig::new(18, 11, 4, seed + 0x6341); c.base_hold = 1; c.graph_mode = mode; c.use_2d_planner = kind != 1; c.use_cost_gate = kind != 2; Agent::new(c).unwrap() });
    if let Some(a) = ag.as_mut() { warmup_room(a, 18, 11, sh, 180); }
    let (mut sb, mut r, mut s_sol, mut net) = (vec![0u8; 198], seed ^ 0x6341, 0u32, 0.0f64);
    for ep in 0..20usize {
        let (mut k, mut open, mut sol, mut ax, mut ay, mut pa, mut u, mut ef) = (true, false, false, 4, 5, None, 0.0f32, 0.0f32);
        for t in 0..110usize {
            sb.fill(0); for y in 0..11 { if !open || (y != 5 && y != 2) { sb[(y * 18 + 9) as usize] = 1; } }
            if k { sb[8 * 18 + 2] = 1; sb[9 * 18 + 2] = 1; }
            if !sol { for gy in 0..2 { for gx in 0..2 { sb[((5 + gy) * 18 + 14 + gx) as usize] = 1; } } }
            sb[(ay * 18 + ax) as usize] = 1;
            let a = if let Some(agm) = ag.as_mut() {
                let fr = SensoryInput::new(18, 11, &sb); if t == 0 { agm.reconnect(fr).unwrap(); }
                agm.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: ef }, true).unwrap().0
            } else { (nu(&mut r) % 4) as u16 };
            if ep >= 8 { net += f64::from(u - ef); }
            u = 0.0; ef = 0.0; if sol { break; }
            let (dx, dy) = mdir(a, sh); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < 18 && ny < 11 && !(nx == 9 && (!open || (ny != 5 && ny != 2))) { ax = nx; ay = ny; }
            if (8..=10).contains(&ax) && ay == 5 { ef = 0.35; }
            if k && ax == 2 && (ay == 8 || ay == 9) { k = false; open = true; }
            if (14..=15).contains(&ax) && (5..=6).contains(&ay) { u = 1.0; sol = true; }
            pa = Some(a);
        }
        if ep >= 8 && sol { s_sol += 1; }
    }
    (s_sol, net)
}

fn run_lwall(seed: u64, mode: Mode, kind: u8) -> u32 {
    const W: i32 = 14; const H: i32 = 11;
    let is_lw = |x: i32, y: i32| (x == 7 && (2..=7).contains(&y)) || (y == 7 && (4..=7).contains(&x));
    let mut ag = (kind == 0).then(|| mk_2d(14, 11, seed + 0x6342, mode, true));
    let (mut lb, mut r, mut ax, mut ay, mut bx, mut by, mut gs, mut gp, mut caps, mut cu, mut npt, mut pa) = (vec![0u8; 154], seed ^ 0x6342, 2, 5, 4, 5, false, (11, 4), 0u32, 0.0f32, 0u32, None);
    for t in 0..2_400usize {
        lb.fill(0); for y in 0..H { for x in 0..W { if is_lw(x, y) { lb[(y * W + x) as usize] = 1; } } }
        for dy in 0..2 { for dx in 0..2 { lb[((gp.1 + dy) * W + gp.0 + dx) as usize] = 1; } }
        lb[(by * W + bx) as usize] = 1; lb[(ay * W + ax) as usize] = 1;
        let act = if let Some(a) = ag.as_mut() {
            let fr = SensoryInput::new(14, 11, &lb); if t == 0 { a.reconnect(fr).unwrap(); }
            a.step(StepInput { frame: Some(fr), prev_action: pa, utility: cu, effort: 0.0 }, true).unwrap().0
        } else if kind == 1 {
            // Simple 1-step greedy L1 push baseline (no multi-step planning: walks behind box toward gp directly!).
            let pd = if (gp.0 - bx).abs() >= (gp.1 - by).abs() { ((gp.0 - bx).signum(), 0) } else { (0, (gp.1 - by).signum()) };
            let want = if (ax, ay) == (bx - pd.0, by - pd.1) { pd } else { let (tx, ty) = (bx - pd.0 - ax, by - pd.1 - ay); if tx.abs() >= ty.abs() { (tx.signum(), 0) } else { (0, ty.signum()) } };
            if nu(&mut r) % 20 == 0 { (nu(&mut r) % 4) as u16 } else { (0..4u16).find(|&k| mdir(k, 2) == want).unwrap_or(0) }
        } else { (nu(&mut r) % 4) as u16 };
        cu = 0.0; let (ob, (dx, dy)) = ((bx, by), mdir(act, 2)); let (nx, ny) = (ax + dx, ay + dy);
        let sol = |x: i32, y: i32| x < 0 || y < 0 || x >= W || y >= H || is_lw(x, y) || (x >= gp.0 && x <= gp.0 + 1 && y >= gp.1 && y <= gp.1 + 1);
        if !sol(nx, ny) { if (nx, ny) == (bx, by) { if !sol(bx + dx, by + dy) { bx += dx; by += dy; ax = nx; ay = ny; } } else { ax = nx; ay = ny; } }
        if (bx, by) != ob { npt = 0; } else { npt += 1; }
        if CARD4.iter().any(|&(ox, oy)| bx + ox >= gp.0 && bx + ox <= gp.0 + 1 && by + oy >= gp.1 && by + oy <= gp.1 + 1) { caps += 1; cu = 1.0; gs = !gs; gp = if gs { (1, 4) } else { (11, 4) }; bx = if gs { 9 } else { 4 }; by = 4; ax = if gs { 11 } else { 2 }; ay = 2; npt = 0; }
        else if npt >= 120 { bx = if gs { 9 } else { 4 }; by = 4; ax = if gs { 11 } else { 2 }; ay = 2; npt = 0; }
        pa = Some(act);
    }
    caps
}

fn run_unseen(seed: u64, mode: Mode) -> Unseen63Seed {
    let ((swamp_sol, swamp_net), (_, swamp_noplan_net), (_, swamp_nocost_net), (_, swamp_rand_net)) = (run_swamp(seed, mode, 0), run_swamp(seed, mode, 1), run_swamp(seed, mode, 2), run_swamp(seed, mode, 3));
    Unseen63Seed { seed, swamp_sol, swamp_net, swamp_noplan_net, swamp_nocost_net, swamp_rand_net, lwall_caps: run_lwall(seed, mode, 0), lwall_greedy_caps: run_lwall(seed, mode, 1), lwall_rand_caps: run_lwall(seed, mode, 2) }
}

// ---------- 5. S63_ro_ckpt_and_core_regression ----------
#[derive(Clone, Serialize)]
pub struct RoCkpt63Seed { pub seed: u64, pub ok: bool, pub detail: String }

fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkpt63Seed {
    let mut cfg = CoreConfig::new(16, 10, 4, seed + 0x6350);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.stream_channels = 4; cfg.stream_max_lag = 5;
    cfg.use_stream_conj = true; cfg.use_stream_cross = true; cfg.use_stream_recruit = true; cfg.use_stream_planner = true; cfg.bridge_2d_to_stream = true; cfg.use_2d_planner = true;
    let mut a = Agent::new(cfg).unwrap();
    let mut b = vec![0u8; 160]; b[0] = 1; b[1] = 1; b[16] = 1; b[17] = 1; b[82] = 1;
    a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&[0, 1, 0, 1])).unwrap();
    let s0 = a.save_bytes().unwrap();
    if a.step_multimodal(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, Some(&[0, 2, 0, 0]), true).is_ok()
        || a.query_plan_2d(SensoryInput::new(15, 10, &b[..150])).is_ok()
        || a.save_bytes().unwrap() != s0 { return RoCkpt63Seed { seed, ok: false, detail: "invalid mutated".into() }; }
    for t in 0..10u8 { b.fill(0); b[82 + usize::from(t & 1)] = 1; b[88] = 1; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: f32::from(t == 5), effort: 0.1 }, Some(&[t & 1, 0, 1, 0]), true).unwrap(); }
    let pl = a.planner2d().unwrap();
    if (a.agency().action_updates, a.tool().action_updates(), pl.tool_updates(), pl.unlock_updates(), a.stream().unwrap().action_updates(), a.stream_conj().unwrap().action_updates(), a.stream_cross().unwrap().action_updates(), a.stream_recruit().unwrap().action_updates(), a.stream_goal().unwrap().action_updates()) != (0, 0, 0, 0, 0, 0, 0, 0, 0) {
        return RoCkpt63Seed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    for t in 0..120usize { b.fill(0); b[80 + (t % 12)] = 1; b[34] = 1; b[35] = 1; let o = [u8::from(t & 1 == 0), u8::from((t * 3) & 1 == 0), u8::from((t * 7) % 3 == 0), 0]; let _ = a.step_multimodal(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: Some((t % 4) as u16), utility: f32::from(o[2]), effort: 0.02 }, Some(&o), true).unwrap(); }
    let snap = a.save_bytes().unwrap();
    let mut patch = [0u8; PATCH_DIM]; patch[0] = 1; patch[1] = 1;
    let _ = (a.query_plan_2d(SensoryInput::new(16, 10, &b)).unwrap(), a.query_plan_stream(3).unwrap(), a.query_episode(&a.current_episode_key(&patch)), a.planner2d().unwrap().query_tool_val(&patch), a.planner2d().unwrap().query_unlock_val(&patch));
    for c in 0..4u16 { let _ = (a.query(c).unwrap(), a.query_disagreement(c).unwrap(), a.query_stream_disagreement(c).unwrap()); }
    if a.save_bytes().unwrap() != snap { return RoCkpt63Seed { seed, ok: false, detail: "query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        b.fill(0); b[80 + ((t + 5) % 13)] = 1; b[34] = 1; let sv = [u8::from(t % 2 == 0), u8::from(t % 3 == 0), u8::from(t % 5 == 0), 0];
        if t == 22 { a.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); a2.reconnect_multimodal(Some(SensoryInput::new(16, 10, &b)), Some(&sv)).unwrap(); continue; }
        let (fr, so) = match t { 6..=8 => (None, Some(&sv[..])), 12..=14 => (Some(SensoryInput::new(16, 10, &b)), None), 18 => (None, None), _ => (Some(SensoryInput::new(16, 10, &b)), Some(&sv[..])) };
        let inp = StepInput { frame: fr, prev_action: (t != 19 && t != 23).then_some((t % 4) as u16), utility: f32::from(sv[0]), effort: 0.02 };
        if a.step_multimodal(inp, so, true).unwrap() != a2.step_multimodal(inp, so, true).unwrap() { return RoCkpt63Seed { seed, ok: false, detail: format!("diverged at t={t}") }; }
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt63Seed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkpt63Seed { seed, ok: true, detail: "ok".into() }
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

fn bench_p2d_tp(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 8_192;
    let mut ag = mk_2d(16, 10, 7140, mode, true);
    let (mut buf, mut ax, mut ay, mut bx, mut by, mut pa, mut cu, t0) = (vec![0u8; 160], 4i32, 2i32, 6i32, 4i32, None, 0.0f32, Instant::now());
    for t in 0..TICKS {
        buf.fill(0); for y in 3..=6 { buf[(y * 16 + 8) as usize] = 1; }
        for dy in 0..2 { for dx in 0..2 { buf[((4 + dy) * 16 + 13 + dx) as usize] = 1; } }
        buf[(by * 16 + bx) as usize] = 1; buf[(ay * 16 + ax) as usize] = 1;
        let fr = SensoryInput::new(16, 10, &buf); if t == 0 { ag.reconnect(fr).unwrap(); }
        let (act, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: cu, effort: 0.0 }, true).unwrap();
        cu = 0.0; let (dx, dy) = mdir(act, 0); let (nx, ny) = (ax + dx, ay + dy);
        let sol = |x: i32, y: i32| x < 0 || y < 0 || x >= 16 || y >= 10 || (x == 8 && (3..=6).contains(&y)) || ((13..=14).contains(&x) && (4..=5).contains(&y));
        if !sol(nx, ny) { if (nx, ny) == (bx, by) { if !sol(bx + dx, by + dy) { bx += dx; by += dy; ax = nx; ay = ny; } } else { ax = nx; ay = ny; } }
        if CARD4.iter().any(|&(ox, oy)| (13..=14).contains(&(bx + ox)) && (4..=5).contains(&(by + oy))) { cu = 1.0; bx = 6; by = 4; ax = 4; ay = 2; }
        pa = Some(act);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "planner2d_16x10_tool".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

#[derive(Serialize)]
struct ModeStage63 { mode: String, tool: Vec<Tool63Seed>, kd: Vec<KeyDoorSeed>, abca: Vec<AbcaSeed>, unseen: Vec<Unseen63Seed>, ro: Vec<RoCkpt63Seed>, no_body: Vec<NoBodySeed>, cross: Vec<CrossSeed>, arcade_wb: Vec<ArcadeSeed>, arcade_wb_notool: Vec<f64> }
#[derive(Serialize)]
struct Stage63Report { prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64, gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>, probes_spiking: Vec<String>, probes_scalar: Vec<String>, spiking_binary: ModeStage63, sparse_scalar_ref: ModeStage63, throughput_single_core: Vec<TpRow> }

fn eval_gates(m: &ModeStage63) -> Vec<GateRow> {
    let t_ok = m.tool.iter().filter(|x| x.body_auth >= 0.70 && x.gate_auth >= 0.70 && x.box_peak >= 0.70 && x.wall_mx <= 0.10 && x.ball_pk <= 0.15 && x.caps >= 4 && (f64::from(x.caps) / f64::from((x.caps + x.haz).max(1))) >= 0.70 && x.caps > x.rand_caps && x.caps > x.noplan_caps && x.nail_post < 0.30 && x.nail_ret >= 1).count();
    let t_null = m.tool.iter().filter(|x| x.null_mx <= 0.10).count();
    let kd_ok = m.kd.iter().filter(|x| x.s1 >= 9 && x.clean1 >= 7 && x.s1 >= x.noplan_s1 + 4 && x.rev_s2 >= 9).count();
    let ch_ok = m.kd.iter().filter(|x| x.chain3 >= 8 && x.chain3 > x.noplan_chain3).count();
    let ag_ok = m.abca.iter().filter(|x| x.grid_slots == 3 && x.grid_caps.iter().all(|&c| c >= 15)).count();
    let dg_ok = m.abca.iter().filter(|x| x.dg_acc >= 0.90 && x.dg_rejected_dist >= 3).count();
    let st_ok = m.abca.iter().filter(|x| x.st_ends.iter().all(|&a| a >= 0.70) && x.st_ret >= 3 && x.st_noise_mx <= 0.10).count();
    let sw_ok = m.unseen.iter().filter(|x| x.swamp_sol >= 9 && x.swamp_net >= 6.0 && x.swamp_net > x.swamp_rand_net && x.swamp_net >= x.swamp_noplan_net - 0.05 && x.swamp_net > x.swamp_nocost_net).count();
    let lw_ok = m.unseen.iter().filter(|x| x.lwall_caps >= 3 && x.lwall_caps > x.lwall_greedy_caps && x.lwall_caps > x.lwall_rand_caps).count();
    let ro_ok = m.ro.iter().filter(|x| x.ok).count();
    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.85 && x.wrong_on_dist <= 0.08 && x.end_local_auth >= 0.70).count();
    let (wbt, wbf) = (mean(m.arcade_wb.iter().map(|x| x.rate_2h)), mean(m.arcade_wb_notool.iter().copied()));
    let md = m.arcade_wb.iter().zip(&m.arcade_wb_notool).map(|(a, &b)| (a.rate_2h - b).abs()).fold(0.0f64, f64::max);
    vec![
        GateRow { id: "S63_blind_2d_tool_no_crutch".into(), pass: t_ok >= 10 && t_null == 12, detail: format!("{t_ok}/12 (null={t_null}/12 mx={:.4}) | caps={:.1} haz={:.1} vs noplan={:.1} rand={:.1} | nail_ok={}/12 wall={:.4} ball={:.4}", m.tool.iter().map(|x| x.null_mx).fold(0.0f32, f32::max), mean(m.tool.iter().map(|x| f64::from(x.caps))), mean(m.tool.iter().map(|x| f64::from(x.haz))), mean(m.tool.iter().map(|x| f64::from(x.noplan_caps))), mean(m.tool.iter().map(|x| f64::from(x.rand_caps))), m.tool.iter().filter(|x| x.nail_post < 0.30 && x.nail_ret >= 1).count(), m.tool.iter().map(|x| x.wall_mx).fold(0.0f32, f32::max), m.tool.iter().map(|x| x.ball_pk).fold(0.0f32, f32::max)) },
        GateRow { id: "S63_blind_2d_key_door_subgoal".into(), pass: kd_ok >= 10 && ch_ok >= 10, detail: format!("2room={kd_ok}/12 (s1={:.1}/12 clean={:.1}/12 rev={:.1}/12 vs noplan={:.1}/12) | chain3={ch_ok}/12 ({:.1}/12 vs noplan={:.1}/12)", mean(m.kd.iter().map(|x| f64::from(x.s1))), mean(m.kd.iter().map(|x| f64::from(x.clean1))), mean(m.kd.iter().map(|x| f64::from(x.rev_s2))), mean(m.kd.iter().map(|x| f64::from(x.noplan_s1))), mean(m.kd.iter().map(|x| f64::from(x.chain3))), mean(m.kd.iter().map(|x| f64::from(x.noplan_chain3)))) },
        GateRow { id: "S63_continual_ABCA_transfer".into(), pass: ag_ok >= 10 && dg_ok == 12 && st_ok >= 11, detail: format!("grid={ag_ok}/12 (slots={:.2} A2={:.1} early={:.1} vs 1slot_A2={:.1}) | dg3={dg_ok}/12 ({:.3} rej={:.1} vs nodg={:.3}) | stream3={st_ok}/12 (ret={:.1} nmx={:.4})", mean(m.abca.iter().map(|x| x.grid_slots as f64)), mean(m.abca.iter().map(|x| f64::from(x.grid_caps[3]))), mean(m.abca.iter().map(|x| f64::from(x.a2_early_250))), mean(m.abca.iter().map(|x| f64::from(x.single_caps[3]))), mean(m.abca.iter().map(|x| x.dg_acc)), mean(m.abca.iter().map(|x| x.dg_rejected_dist as f64)), mean(m.abca.iter().map(|x| x.nodg_acc)), mean(m.abca.iter().map(|x| x.st_ret as f64)), m.abca.iter().map(|x| x.st_noise_mx).fold(0.0f32, f32::max)) },
        GateRow { id: "S63_zero_tuning_unseen_envs".into(), pass: sw_ok >= 10 && lw_ok >= 10, detail: format!("swamp18x11={sw_ok}/12 (sol={:.1}/12 net={:.2} vs nocost={:.2} np={:.2} rn={:.2}) | lwall14x11={lw_ok}/12 (caps={:.1} vs greedy={:.1} rn={:.1})", mean(m.unseen.iter().map(|x| f64::from(x.swamp_sol))), mean(m.unseen.iter().map(|x| x.swamp_net)), mean(m.unseen.iter().map(|x| x.swamp_nocost_net)), mean(m.unseen.iter().map(|x| x.swamp_noplan_net)), mean(m.unseen.iter().map(|x| x.swamp_rand_net)), mean(m.unseen.iter().map(|x| f64::from(x.lwall_caps))), mean(m.unseen.iter().map(|x| f64::from(x.lwall_greedy_caps))), mean(m.unseen.iter().map(|x| f64::from(x.lwall_rand_caps)))) },
        GateRow { id: "S63_ro_ckpt_and_core_regression".into(), pass: ro_ok == 12 && nb_ok == 12 && cr_ok >= 10 && wbt >= 0.45 && wbt >= wbf - 0.05, detail: format!("ro={ro_ok}/12 (11 zones + 9 act counters) | no_body={nb_ok}/12 (mx={:.4}) | cross={cr_ok}/12 ({:.4}) | arcade_wb={wbt:.4} vs {wbf:.4} (diff={md:.6})", m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max), mean(m.cross.iter().map(|x| x.true_self_frac))) },
    ]
}

fn fmt_probes(m: &ModeStage63) -> Vec<String> {
    vec![
        format!("S63_two_box_coupled_sokoban_wall_probe: mean_caps={:.2} (ExpectedWall: single-box Planner2D cannot clear coupled blocking box A before B)", mean(m.tool.iter().map(|x| f64::from(x.two_box_caps)))),
        format!("S63_remote_hidden_key_unseen_door_wall_probe: mean_uv={:.3} (ExpectedWall: off-retina door leaves zero visible distant pixel offset)", mean(m.kd.iter().map(|x| f64::from(x.hidden_key_uv)))),
    ]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage63 {
    ModeStage63 { mode: label.into(), tool: pmap(&SEEDS, th, |&s| run_tool63(s, mode)), kd: pmap(&SEEDS, th, |&s| run_keydoor(s, mode)), abca: pmap(&SEEDS, th, |&s| run_abca(s, mode)), unseen: pmap(&SEEDS, th, |&s| run_unseen(s, mode)), ro: pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode)), no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)), cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)), arcade_wb: pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false)), arcade_wb_notool: pmap(&SEEDS, th, |&s| run_arcade_notool(s, mode)) }
}

pub fn run_stage63(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![bench_p2d_tp(Mode::SpikingBinary, "SpikingBinary"), bench_p2d_tp(Mode::SparseScalar, "SparseScalar")];
    let report = Stage63Report { prereg_version: "stage6-3-v2-frozen-cf2018e", prereg_commit: "cf2018e", seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(), gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss), probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss), spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 6.3 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<32} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<32} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<22} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
