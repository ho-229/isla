//! Stage 5.1 v2 frozen confirmatory benchmarks on fresh unseen seeds `6040..=6051` (prereg `6c141ed`):
//! Breaking Part D Wall 2 (anonymous zero-color rigid-push body <-> tool bidirectional decoupling)
//! inside the single unified `Agent` (`CoreConfig::use_tool_zone`, default `true`), plus strict
//! `DirectBody` vs `IndirectTool` identifiability counterfactuals, multi-zone coexistence, and the
//! next-tier 2-box chain-push diagnostic wall probe.

use crate::env::arcade::CourtKind;
use crate::stage36::{ArcadeSeed, CrossSeed, GateRow, NoBodySeed, TpRow, pmap, run_arcade_cfg, run_cross_cfg, run_no_body};
use isla_core::graph::Mode;
use isla_core::percept::PATCH_DIM;
use isla_core::stream::ContactToolTracker;
use isla_core::{Agent, CoreConfig, SensoryInput, StepInput};
use serde::Serialize;
use std::collections::VecDeque;
use std::time::Instant;

const SEEDS: [u64; 12] = [6040, 6041, 6042, 6043, 6044, 6045, 6046, 6047, 6048, 6049, 6050, 6051];
const CARD4: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];
const ANCHOR_PAIRS: [(u16, u16); 4] = [(2, 0), (0, 2), (1, 3), (3, 1)];
const ROOM_CUES: [[(i32, i32); 4]; 4] = [
    [(0, 0), (1, 0), (0, 1), (1, 1)],
    [(12, 0), (13, 0), (14, 0), (15, 0)],
    [(0, 6), (0, 7), (0, 8), (0, 9)],
    [(15, 7), (15, 8), (15, 9), (14, 9)],
];

#[inline] fn next_u32(s: &mut u64) -> u32 { *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (*s >> 32) as u32 }
#[inline] fn bern(s: &mut u64, p: f64) -> u8 { u8::from((next_u32(s) as f64) / (u32::MAX as f64 + 1.0) < p) }
#[inline] fn map_dir(action: u16, rot90: bool) -> (i32, i32) { CARD4[(usize::from(action) + usize::from(rot90)) % 4] }
#[inline] fn key_for_dir(dir: (i32, i32), rot90: bool) -> u16 { (0..4u16).find(|&a| map_dir(a, rot90) == dir).unwrap_or(0) }
fn mean(it: impl Iterator<Item = f64>) -> f64 { let v: Vec<f64> = it.collect(); if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn mk_agent(w: u16, h: u16, seed: u64, mode: Mode, use_tool: bool) -> Agent {
    let mut cfg = CoreConfig::new(w, h, 4, seed);
    cfg.base_hold = 1; cfg.graph_mode = mode; cfg.use_tool_zone = use_tool;
    Agent::new(cfg).unwrap()
}

fn action_for_dir(ag: &Agent, tr: Option<&ContactToolTracker>, want: (i32, i32), rng: &mut u64) -> u16 {
    if let Some(t) = tr {
        let mut best: Option<(f32, u16)> = None;
        for a in 0..4u16 {
            if let Ok((dx, dy, c)) = t.query_push_dir(a) && (dx, dy) == want && c >= 0.30 && best.is_none_or(|(bc, _)| c > bc) { best = Some((c, a)); }
        }
        if let Some((_, a)) = best { return a; }
    }
    let mut best: Option<(f32, u16)> = None;
    for a in 0..4u16 {
        if let Ok((p, _, _)) = ag.agency().query_local(a) {
            let d = ((want.1 + 1) * 3 + (want.0 + 1)) as usize;
            if p[d] >= 0.30 && best.is_none_or(|(bc, _)| p[d] > bc) { best = Some((p[d], a)); }
        }
    }
    best.map_or_else(|| (next_u32(rng) % 4) as u16, |(_, a)| a)
}

fn bfs_first_step(w: i32, h: i32, start: (i32, i32), goal: (i32, i32), blocked: &[u8]) -> Option<(i32, i32)> {
    if start == goal { return None; }
    let idx = |x: i32, y: i32| (y * w + x) as usize;
    let (mut prev, mut q, si, gi) = (vec![-1i32; (w * h) as usize], VecDeque::new(), idx(start.0, start.1), idx(goal.0, goal.1));
    prev[si] = si as i32; q.push_back(start);
    while let Some((x, y)) = q.pop_front() {
        for &(dx, dy) in &CARD4 {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w || ny >= h { continue; }
            let ni = idx(nx, ny);
            if prev[ni] != -1 || (ni != gi && blocked[ni] != 0) { continue; }
            prev[ni] = idx(x, y) as i32;
            if ni == gi {
                let mut cur = gi;
                while prev[cur] as usize != si { cur = prev[cur] as usize; }
                return Some(((cur as i32 % w) - start.0, (cur as i32 / w) - start.1));
            }
            q.push_back((nx, ny));
        }
    }
    None
}

fn curiosity_dir(w: i32, h: i32, self_p: (i32, i32), frame: &[u8], rng: &mut u64, inner: bool, epoch: usize) -> (i32, i32) {
    if bern(rng, 0.15) == 1 { return CARD4[(next_u32(rng) % 4) as usize]; }
    let mut objs = Vec::new();
    for y in 0..h { for x in 0..w {
        if (x, y) == self_p || frame[(y * w + x) as usize] == 0 { continue; }
        let nbrs = CARD4.iter().filter(|&&(dx, dy)| {
            let (nx, ny) = (x + dx, y + dy);
            nx >= 0 && ny >= 0 && nx < w && ny < h && (nx, ny) != self_p && frame[(ny * w + nx) as usize] == 1
        }).count();
        if nbrs < 2 { objs.push((x, y)); }
    } }
    if objs.is_empty() { return CARD4[(next_u32(rng) % 4) as usize]; }
    let (ox, oy) = objs[epoch % objs.len()];
    let mut cands = Vec::new();
    for &(dx, dy) in &CARD4 {
        let (sx, sy, tx, ty) = (ox - dx, oy - dy, ox + dx, oy + dy);
        if sx < 0 || sy < 0 || sx >= w || sy >= h || tx < 0 || ty < 0 || tx >= w || ty >= h { continue; }
        if inner && (tx < 2 || tx > w - 3 || ty < 2 || ty > h - 3) { continue; }
        if frame[(ty * w + tx) as usize] != 0 || ((sx, sy) != self_p && frame[(sy * w + sx) as usize] != 0) { continue; }
        cands.push(((sx, sy), (dx, dy), (self_p.0 - sx).abs() + (self_p.1 - sy).abs()));
    }
    if cands.is_empty() { return CARD4[(next_u32(rng) % 4) as usize]; }
    cands.sort_by_key(|c| c.2);
    if cands[0].0 == self_p { cands[0].1 } else { bfs_first_step(w, h, self_p, cands[0].0, frame).unwrap_or(CARD4[(next_u32(rng) % 4) as usize]) }
}

fn step_ball(b: &mut (i32, i32, i32, i32), w: i32, h: i32, occ: impl Fn(i32, i32) -> bool) {
    let (mut nx, mut ny) = (b.0 + b.2, b.1 + b.3);
    if nx < 0 || nx >= w || occ(nx, b.1) { b.2 = -b.2; nx = b.0 + b.2; }
    if ny < 0 || ny >= h || occ(b.0, ny) { b.3 = -b.3; ny = b.1 + b.3; }
    if nx >= 0 && nx < w && ny >= 0 && ny < h && !occ(nx, ny) { b.0 = nx; b.1 = ny; } else { b.2 = -b.2; b.3 = -b.3; }
}

#[derive(Clone, Serialize)]
pub struct ToolArm {
    pub ok: bool, pub body_auth: f32, pub box_auth: f32, pub wall_max: f32, pub ball_end: f32, pub ball_peak: f32,
    pub caps: u32, pub rand_caps: u32, pub no_tool_caps: u32,
    pub nail_pre: f32, pub nail_post: f32, pub nail_ret: u64,
    pub push_ticks: u64, pub push_hijacks: u64, pub hijack_rate: f64,
}

#[derive(Clone, Serialize)]
pub struct BidirToolSeed {
    pub seed: u64, pub rot90: bool, pub null_max: f32,
    pub bidir: ToolArm, pub oneway: ToolArm,
}

fn run_tool_arm(seed: u64, mode: Mode, has_box: bool, bidir: bool) -> (ToolArm, f32) {
    const W: i32 = 16; const H: i32 = 10;
    const W1: (i32, i32) = (3, 2); const W2: (i32, i32) = (12, 7);
    let rot90 = seed % 2 == 1;
    let mut ag = mk_agent(W as u16, H as u16, seed + 0x5101 + u64::from(!has_box) * 97, mode, bidir);
    let mut ext_tr = (!bidir).then(|| ContactToolTracker::new(W as u16, H as u16, 4, seed + 0x5102, mode).unwrap());
    let mut rng = seed.wrapping_add(0x5101 + u64::from(!has_box) * 97).max(1);
    let (mut ax, mut ay, mut bx, mut by, mut ball) = (6i32, 5i32, 8i32, 5i32, (14i32, 1i32, -1i32, 1i32));
    let (mut buf, mut pa, mut ball_peak, mut max_any) = (vec![0u8; (W * H) as usize], None::<u16>, 0.0f32, 0.0f32);
    let (mut push_ticks, mut push_hijacks, mut just_pushed) = (0u64, 0u64, false);

    let render = |b: &mut [u8], ax: i32, ay: i32, bp: Option<(i32, i32)>, bl: (i32, i32), gb: Option<(i32, i32)>| {
        b.fill(0); b[(W1.1 * W + W1.0) as usize] = 1; b[(W2.1 * W + W2.0) as usize] = 1; b[(bl.1 * W + bl.0) as usize] = 1;
        if let Some((x, y)) = bp { b[(y * W + x) as usize] = 1; }
        if let Some((gx, gy)) = gb { for dy in 0..2 { for dx in 0..2 { b[((gy + dy) * W + gx + dx) as usize] = 1; } } }
        b[(ay * W + ax) as usize] = 1;
    };
    let step_both = |ag: &mut Agent, ext: &mut Option<ContactToolTracker>, fr: SensoryInput<'_>, pa: Option<u16>, u: f32| -> Option<(i32, i32)> {
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
        let sp = (ag.agency().local_gate.authority() >= 0.50).then(|| ag.agency().belief_peak().map(|(x, y, _)| (x, y))).flatten();
        if let Some(t) = ext.as_mut() {
            t.step(Some(fr), pa, sp, pa.and_then(|a| ag.agency().cardinal_dir(a)), true).unwrap();
        }
        sp
    };

    let (mut lsp, mut blk, mut fep) = (None::<(i32, i32)>, 0u32, 0usize);
    for t in 0..1_520usize {
        render(&mut buf, ax, ay, has_box.then_some((bx, by)), (ball.0, ball.1), None);
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        if t == 0 { ag.reconnect(fr).unwrap(); if let Some(et) = ext_tr.as_mut() { et.reconnect(fr, None).unwrap(); } }
        let sp = step_both(&mut ag, &mut ext_tr, fr, pa, 0.0);
        if just_pushed { push_ticks += 1; if sp == Some((bx, by)) { push_hijacks += 1; } just_pushed = false; }
        let tr = ext_tr.as_ref().unwrap_or_else(|| ag.tool());
        ball_peak = ball_peak.max(tr.tool_auth_at(ball.0, ball.1));
        max_any = max_any.max(tr.max_tool_auth());
        if sp.is_some() && sp == lsp { blk += 1; if blk >= 3 { fep += 1; blk = 0; } } else { blk = 0; }
        lsp = sp;
        let act = if t < 320 || sp.is_none() { (next_u32(&mut rng) % 4) as u16 }
            else { action_for_dir(&ag, None, curiosity_dir(W, H, sp.unwrap(), &buf, &mut rng, true, t / 32 + fep), &mut rng) };
        let (dx, dy) = map_dir(act, rot90); let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (ball.0, ball.1) {
            if has_box && (nx, ny) == (bx, by) {
                let (nbx, nby) = (bx + dx, by + dy);
                if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (ball.0, ball.1) {
                    bx = nbx; by = nby; ax = nx; ay = ny; just_pushed = true;
                }
            } else { ax = nx; ay = ny; }
        }
        step_ball(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (has_box && (x, y) == (bx, by)));
        pa = Some(act);
    }
    if !has_box {
        return (ToolArm { ok: max_any <= 0.10, body_auth: ag.agency().local_gate.authority(), box_auth: 0.0, wall_max: 0.0, ball_end: 0.0, ball_peak, caps: 0, rand_caps: 0, no_tool_caps: 0, nail_pre: 0.0, nail_post: 0.0, nail_ret: 0, push_ticks: 0, push_hijacks: 0, hijack_rate: 0.0 }, max_any);
    }
    let body_auth = ag.agency().local_gate.authority();
    let (box_auth, wall_max, ball_end) = {
        let tr = ext_tr.as_ref().unwrap_or_else(|| ag.tool());
        (tr.tool_auth_at(bx, by), tr.tool_auth_at(W1.0, W1.1).max(tr.tool_auth_at(W2.0, W2.1)), tr.tool_auth_at(ball.0, ball.1))
    };

    // Phase 2: 900-tick closed-loop box pushing onto 2x2 Goal Beacon G.
    let in_g = |x: i32, y: i32, g: (i32, i32)| x >= g.0 && x <= g.0 + 1 && y >= g.1 && y <= g.1 + 1;
    let adj_g = |x: i32, y: i32, g: (i32, i32)| CARD4.iter().any(|&(dx, dy)| in_g(x + dx, y + dy, g));
    let respawn = |r: &mut u64, ax: i32, ay: i32, bl: (i32, i32), g: (i32, i32)| -> (i32, i32) {
        for _ in 0..64 {
            let (x, y) = (6 + (next_u32(r) % 4) as i32, 3 + (next_u32(r) % 4) as i32);
            if (x, y) != (ax, ay) && (x, y) != bl && (x, y) != W1 && (x, y) != W2 && !in_g(x, y, g) && !adj_g(x, y, g) { return (x, y); }
        }
        (7, 4)
    };
    let (mut g_side, mut gpos, mut caps, mut cur_u, mut no_push_t) = (false, (13i32, 4i32), 0u32, 0.0f32, 0u32);
    if in_g(ax, ay, gpos) { ax = 5; ay = 5; }
    if in_g(bx, by, gpos) || adj_g(bx, by, gpos) { let nb = respawn(&mut rng, ax, ay, (ball.0, ball.1), gpos); bx = nb.0; by = nb.1; }
    for pt in 0..900usize {
        render(&mut buf, ax, ay, Some((bx, by)), (ball.0, ball.1), Some(gpos));
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        let sp = step_both(&mut ag, &mut ext_tr, fr, pa, cur_u); cur_u = 0.0;
        if just_pushed { push_ticks += 1; if sp == Some((bx, by)) { push_hijacks += 1; } just_pushed = false; }
        let act = if let Some(s) = sp {
            let tr = ext_tr.as_ref().unwrap_or_else(|| ag.tool());
            if let Some((tx, ty, _)) = tr.tool_peak() && tr.gate.authority() >= 0.50 && no_push_t < 40 {
                let mut dirs = CARD4;
                dirs.sort_by_key(|&(dx, dy)| (tx + dx - gpos.0).abs() + (ty + dy - gpos.1).abs());
                let mut ch = None;
                for &(pdx, pdy) in &dirs {
                    let (stx, sty, ntx, nty) = (tx - pdx, ty - pdy, tx + pdx, ty + pdy);
                    if stx < 0 || sty < 0 || stx >= W || sty >= H || ntx < 0 || nty < 0 || ntx >= W || nty >= H || buf[(nty * W + ntx) as usize] != 0 { continue; }
                    if (stx, sty) == s { ch = Some(action_for_dir(&ag, Some(tr), (pdx, pdy), &mut rng)); break; }
                    if buf[(sty * W + stx) as usize] == 0 && let Some(d) = bfs_first_step(W, H, s, (stx, sty), &buf) { ch = Some(action_for_dir(&ag, None, d, &mut rng)); break; }
                }
                ch.unwrap_or_else(|| action_for_dir(&ag, None, curiosity_dir(W, H, s, &buf, &mut rng, false, pt / 16), &mut rng))
            } else { action_for_dir(&ag, None, curiosity_dir(W, H, s, &buf, &mut rng, true, pt / 16), &mut rng) }
        } else { (next_u32(&mut rng) % 4) as u16 };
        let (ob, (dx, dy)) = ((bx, by), map_dir(act, rot90)); let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (ball.0, ball.1) && !in_g(nx, ny, gpos) {
            if (nx, ny) == (bx, by) {
                let (nbx, nby) = (bx + dx, by + dy);
                if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (ball.0, ball.1) && !in_g(nbx, nby, gpos) {
                    bx = nbx; by = nby; ax = nx; ay = ny; just_pushed = true;
                }
            } else { ax = nx; ay = ny; }
        }
        if (bx, by) != ob { no_push_t = 0; } else { no_push_t += 1; }
        if adj_g(bx, by, gpos) {
            caps += 1; cur_u = 1.0; g_side = !g_side; gpos = if g_side { (1, 4) } else { (13, 4) };
            if in_g(ax, ay, gpos) { ax = 8; ay = 5; }
            let nb = respawn(&mut rng, ax, ay, (ball.0, ball.1), gpos); bx = nb.0; by = nb.1; no_push_t = 0; just_pushed = false;
        }
        if no_push_t >= 80 && (bx == 0 || bx == W - 1 || by == 0 || by == H - 1) {
            let nb = respawn(&mut rng, ax, ay, (ball.0, ball.1), gpos); bx = nb.0; by = nb.1; no_push_t = 0; just_pushed = false;
        }
        step_ball(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by) || in_g(x, y, gpos));
        pa = Some(act);
    }

    let run_base = |to_goal: bool| -> u32 {
        let mut r = seed ^ if to_goal { 0x51b2 } else { 0x51b1 };
        let (mut ax, mut ay, mut bx, mut by, mut bl) = (6, 5, 8, 5, (14, 1, -1, 1));
        let (mut gs, mut gp, mut c, mut st) = (false, (13, 4), 0u32, 0u32);
        for _ in 0..900usize {
            let act = if !to_goal || bern(&mut r, 0.10) == 1 { (next_u32(&mut r) % 4) as u16 } else {
                let d = if ax < gp.0 - 1 { (1, 0) } else if ax > gp.0 + 2 { (-1, 0) } else if ay < gp.1 { (0, 1) } else if ay > gp.1 + 1 { (0, -1) } else { CARD4[(next_u32(&mut r) % 4) as usize] };
                key_for_dir(d, rot90)
            };
            let (ob, (dx, dy)) = ((bx, by), map_dir(act, rot90)); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (bl.0, bl.1) && !in_g(nx, ny, gp) {
                if (nx, ny) == (bx, by) {
                    let (nbx, nby) = (bx + dx, by + dy);
                    if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (bl.0, bl.1) && !in_g(nbx, nby, gp) { bx = nbx; by = nby; ax = nx; ay = ny; }
                } else { ax = nx; ay = ny; }
            }
            if (bx, by) != ob { st = 0; } else { st += 1; }
            if adj_g(bx, by, gp) { c += 1; gs = !gs; gp = if gs { (1, 4) } else { (13, 4) }; let nb = respawn(&mut r, ax, ay, (bl.0, bl.1), gp); bx = nb.0; by = nb.1; st = 0; }
            if st >= 80 && (bx == 0 || bx == W - 1 || by == 0 || by == H - 1) { let nb = respawn(&mut r, ax, ay, (bl.0, bl.1), gp); bx = nb.0; by = nb.1; st = 0; }
            step_ball(&mut bl, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by) || in_g(x, y, gp));
        }
        c
    };
    let (rand_caps, no_tool_caps) = (run_base(false), run_base(true));

    // Phase 3: Re-ensure active tool belief in open interior, then nail Box B down -> active retraction!
    let need_re = { let t = ext_tr.as_ref().unwrap_or_else(|| ag.tool()); t.tool_auth_at(bx, by) < 0.70 || t.gate.authority() < 0.70 || bx < 2 || bx > W - 3 || by < 2 || by > H - 3 };
    if need_re {
        if bx < 2 || bx > W - 3 || by < 2 || by > H - 3 { bx = 8; by = 5; if (ax, ay) == (8, 5) { ax = 6; } }
        let (mut lsp, mut blk, mut fep) = (None::<(i32, i32)>, 0u32, 0usize);
        for rt in 0..320usize {
            render(&mut buf, ax, ay, Some((bx, by)), (ball.0, ball.1), None);
            let fr = SensoryInput::new(W as u16, H as u16, &buf);
            let sp = step_both(&mut ag, &mut ext_tr, fr, pa, 0.0);
            let ready = { let t = ext_tr.as_ref().unwrap_or_else(|| ag.tool()); t.tool_auth_at(bx, by) >= 0.70 && t.gate.authority() >= 0.70 && bx >= 2 && bx <= W - 3 && by >= 2 && by <= H - 3 };
            if ready { break; }
            if sp.is_some() && sp == lsp { blk += 1; if blk >= 3 { fep += 1; blk = 0; } } else { blk = 0; }
            lsp = sp;
            let want = sp.map_or(CARD4[0], |s| curiosity_dir(W, H, s, &buf, &mut rng, true, rt / 24 + fep));
            let act = action_for_dir(&ag, None, want, &mut rng);
            let (dx, dy) = map_dir(act, rot90); let (nx, ny) = (ax + dx, ay + dy);
            if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (ball.0, ball.1) {
                if (nx, ny) == (bx, by) {
                    let (nbx, nby) = (bx + dx, by + dy);
                    if nbx >= 0 && nby >= 0 && nbx < W && nby < H && (nbx, nby) != W1 && (nbx, nby) != W2 && (nbx, nby) != (ball.0, ball.1) { bx = nbx; by = nby; ax = nx; ay = ny; }
                } else { ax = nx; ay = ny; }
            }
            step_ball(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by));
            pa = Some(act);
        }
    }
    let dir_sc = |t: &ContactToolTracker, (dx, dy): (i32, i32)| -> f32 {
        let cls = match (dx, dy) { (-1, 0) => 0, (1, 0) => 1, (0, -1) => 2, (0, 1) => 3, _ => 4 };
        (0..4u16).map(|a| t.query_push(a).map_or(0.0, |p| p[cls])).fold(0.0f32, f32::max)
    };
    let (nail_pre, pre_ret) = { let t = ext_tr.as_ref().unwrap_or_else(|| ag.tool()); (t.gate.authority(), t.gate.retractions) };
    let (mut nlsp, mut nblk) = (None::<(i32, i32)>, 0u32);
    for _ in 0..180usize {
        render(&mut buf, ax, ay, Some((bx, by)), (ball.0, ball.1), None);
        let fr = SensoryInput::new(W as u16, H as u16, &buf);
        let sp = step_both(&mut ag, &mut ext_tr, fr, pa, 0.0);
        let done = { let t = ext_tr.as_ref().unwrap_or_else(|| ag.tool()); t.gate.authority() < 0.30 && t.gate.retractions > pre_ret };
        if done { break; }
        if sp.is_some() && sp == nlsp { nblk += 1; } else { nblk = 0; }
        nlsp = sp;
        let act = {
            let t = ext_tr.as_ref().unwrap_or_else(|| ag.tool());
            if let (Some(s), Some((tx, ty, _))) = (sp, t.tool_peak()) {
                if nblk >= 8 {
                    nblk = 0;
                    let esc = CARD4.iter().copied().find(|&(dx, dy)| { let (nx, ny) = (s.0 + dx, s.1 + dy); nx >= 0 && ny >= 0 && nx < W && ny < H && buf[(ny * W + nx) as usize] == 0 }).unwrap_or(CARD4[0]);
                    action_for_dir(&ag, None, esc, &mut rng)
                } else {
                    let mut dirs = CARD4; dirs.sort_by(|&a, &b| dir_sc(t, b).total_cmp(&dir_sc(t, a)));
                    let mut ch = None;
                    for &(pdx, pdy) in &dirs {
                        let (stx, sty, ntx, nty) = (tx - pdx, ty - pdy, tx + pdx, ty + pdy);
                        if stx >= 0 && sty >= 0 && stx < W && sty < H && ntx >= 0 && nty >= 0 && ntx < W && nty < H && buf[(nty * W + ntx) as usize] == 0 {
                            if (stx, sty) == s { ch = Some(action_for_dir(&ag, Some(t), (pdx, pdy), &mut rng)); break; }
                            if buf[(sty * W + stx) as usize] == 0 && let Some(d) = bfs_first_step(W, H, s, (stx, sty), &buf) { ch = Some(action_for_dir(&ag, None, d, &mut rng)); break; }
                        }
                    }
                    ch.unwrap_or_else(|| (next_u32(&mut rng) % 4) as u16)
                }
            } else { (next_u32(&mut rng) % 4) as u16 }
        };
        let (dx, dy) = map_dir(act, rot90); let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 0 && ny >= 0 && nx < W && ny < H && (nx, ny) != W1 && (nx, ny) != W2 && (nx, ny) != (bx, by) && (nx, ny) != (ball.0, ball.1) { ax = nx; ay = ny; }
        step_ball(&mut ball, W, H, |x, y| (x, y) == W1 || (x, y) == W2 || (x, y) == (ax, ay) || (x, y) == (bx, by));
        pa = Some(act);
    }
    let (nail_post, nail_ret) = { let t = ext_tr.as_ref().unwrap_or_else(|| ag.tool()); (t.gate.authority(), t.gate.retractions.saturating_sub(pre_ret)) };
    let hijack_rate = if push_ticks == 0 { 0.0 } else { push_hijacks as f64 / push_ticks as f64 };
    let ok = body_auth >= 0.70 && box_auth >= 0.70 && wall_max <= 0.10 && ball_end <= 0.10 && ball_peak <= 0.15
        && caps >= 3 && caps > rand_caps && caps > no_tool_caps && nail_post < 0.30 && nail_ret >= 1;
    (ToolArm { ok, body_auth, box_auth, wall_max, ball_end, ball_peak, caps, rand_caps, no_tool_caps, nail_pre, nail_post, nail_ret, push_ticks, push_hijacks, hijack_rate }, max_any)
}

fn run_bidir_tool(seed: u64, mode: Mode) -> BidirToolSeed {
    let (bidir, _) = run_tool_arm(seed, mode, true, true);
    let (oneway, _) = run_tool_arm(seed, mode, true, false);
    let (_, null_max) = run_tool_arm(seed, mode, false, true);
    BidirToolSeed { seed, rot90: seed % 2 == 1, null_max, bidir, oneway }
}

// ---------- 2. S51_body_vs_tool_identifiability (+ chain-push wall probe) ----------
#[derive(Clone, Serialize)]
pub struct IdentSeed {
    pub seed: u64,
    pub weld_body_auth: f32, pub weld_tool_max: f32, pub naive_weld_tool_max: f32,
    pub birth_push_only_max: f32, pub birth_post_detach_auth: f32,
    pub shift_pre_auth: f32, pub shift_post_auth: f32, pub shift_ret: u64, pub shift_body_auth: f32,
    pub chain_b_auth: f32, pub chain_c_auth: f32,
}

fn warmup_solo(ag: &mut Agent, w: i32, h: i32, seed: u64, rot90: bool, ticks: usize) {
    let (mut b, mut r, mut ax, mut ay, mut pa) = (vec![0u8; (w * h) as usize], seed ^ 0x51aa, w / 2, h / 2, None);
    for t in 0..ticks {
        b.fill(0); b[(ay * w + ax) as usize] = 1;
        let fr = SensoryInput::new(w as u16, h as u16, &b);
        if t == 0 { ag.reconnect(fr).unwrap(); }
        let _ = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let act = (next_u32(&mut r) % 4) as u16; let (dx, dy) = map_dir(act, rot90);
        ax = (ax + dx).clamp(1, w - 2); ay = (ay + dy).clamp(1, h - 2); pa = Some(act);
    }
}

fn run_ident(seed: u64, mode: Mode) -> IdentSeed {
    const W: i32 = 16; const H: i32 = 10;
    let rot90 = seed % 2 == 1;
    let mut b = vec![0u8; (W * H) as usize];

    // (a) Rigidly welded 2x1 body A+S moving together in all 4 directions vs naive un-gated ablation.
    let mut ag_w = mk_agent(W as u16, H as u16, seed + 0x5120, mode, true);
    let mut naive = ContactToolTracker::new(W as u16, H as u16, 4, seed + 0x5121, mode).unwrap();
    naive.set_detach_gate(false);
    let (mut ax, mut ay, mut rng, mut pa, mut weld_tool_max, mut naive_max) = (6i32, 5i32, seed ^ 0x5120, None, 0.0f32, 0.0f32);
    for t in 0..720usize {
        b.fill(0); b[(2 * W + 2) as usize] = 1; b[(ay * W + ax) as usize] = 1; b[(ay * W + ax + 1) as usize] = 1;
        let fr = SensoryInput::new(W as u16, H as u16, &b);
        if t == 0 { ag_w.reconnect(fr).unwrap(); naive.reconnect(fr, None).unwrap(); }
        let _ = ag_w.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
        let sp = (ag_w.agency().local_gate.authority() >= 0.50).then(|| ag_w.agency().belief_peak().map(|(x, y, _)| (x, y))).flatten();
        naive.step(Some(fr), pa, sp, pa.and_then(|a| ag_w.agency().cardinal_dir(a)), true).unwrap();
        weld_tool_max = weld_tool_max.max(ag_w.tool().max_tool_auth());
        naive_max = naive_max.max(naive.max_tool_auth());
        let act = if t >= 240 && t % 16 < 8 && ax + 2 < W - 1 { key_for_dir((1, 0), rot90) }
            else if t >= 240 && t % 16 >= 8 && ax > 2 { key_for_dir((-1, 0), rot90) }
            else { (next_u32(&mut rng) % 4) as u16 };
        let (dx, dy) = map_dir(act, rot90);
        let (nx, ny) = (ax + dx, ay + dy);
        if nx >= 1 && nx + 1 < W - 1 && ny >= 1 && ny < H - 1 && !((nx == 2 || nx + 1 == 2) && ny == 2) { ax = nx; ay = ny; }
        pa = Some(act);
    }
    let weld_body_auth = ag_w.agency().local_gate.authority();

    // (b) Touching-at-birth Box B: push-only stays unknown (<=0.10), then 1 pullback + pushes learns (>=0.70)!
    let mut ag_b = mk_agent(W as u16, H as u16, seed + 0x5122, mode, true);
    warmup_solo(&mut ag_b, W, H, seed + 0x5122, rot90, 260);
    let mut birth_push_only_max = 0.0f32;
    let a_r = key_for_dir((1, 0), rot90); let a_l = key_for_dir((-1, 0), rot90);
    for _ in 0..6 {
        let (mut ax, mut bx, mut pa) = (2i32, 3i32, None);
        for s in 0..11usize {
            b.fill(0); b[(5 * W + ax) as usize] = 1; b[(5 * W + bx) as usize] = 1;
            let fr = SensoryInput::new(W as u16, H as u16, &b);
            if s == 0 { ag_b.reconnect(fr).unwrap(); }
            let _ = ag_b.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            birth_push_only_max = birth_push_only_max.max(ag_b.tool().max_tool_auth());
            ax += 1; bx += 1; pa = Some(a_r);
        }
    }
    // Start touching at (3,5),(4,5), anchor over 2 right pushes, pull back LEFT twice (B stays!), then push right.
    let mut final_bx = 4i32;
    for _ in 0..6 {
        let (mut ax, mut bx, mut pa) = (3i32, 4i32, None);
        for s in 0..=14usize {
            b.fill(0); b[(5 * W + ax) as usize] = 1; b[(5 * W + bx) as usize] = 1;
            let fr = SensoryInput::new(W as u16, H as u16, &b);
            if s == 0 { ag_b.reconnect(fr).unwrap(); }
            let _ = ag_b.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            if s == 14 { final_bx = bx; break; }
            let act = if s == 2 || s == 3 { a_l } else { a_r };
            let (dx, _) = map_dir(act, rot90);
            if ax + dx == bx { bx += dx; }
            ax += dx; pa = Some(act);
        }
    }
    let birth_post_detach_auth = ag_b.tool().tool_auth_at(final_bx, 5);

    // (c) Inverse regime shift: IndirectTool -> DirectBody (mid-episode welding!).
    let a_u = key_for_dir((0, -1), rot90); let a_d = key_for_dir((0, 1), rot90);
    let safe_anc = [(a_u, a_d), (a_d, a_u), (a_l, a_r)];
    let mut ag_s = mk_agent(W as u16, H as u16, seed + 0x5123, mode, true);
    warmup_solo(&mut ag_s, W, H, seed + 0x5123, rot90, 260);
    let (mut sx, mut sy, mut tbx, mut tby) = (3i32, 5i32, 5i32, 5i32);
    for ep in 0..8usize {
        sx = 3; sy = 5; tbx = 5; tby = 5; let mut pa = None;
        let (a0, a1) = safe_anc[ep % 3];
        for s in 0..=12usize {
            b.fill(0); b[(sy * W + sx) as usize] = 1; b[(tby * W + tbx) as usize] = 1;
            let fr = SensoryInput::new(W as u16, H as u16, &b);
            if s == 0 { ag_s.reconnect(fr).unwrap(); }
            let _ = ag_s.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            if ep >= 2 && ag_s.tool().tool_auth_at(tbx, tby) >= 0.80 && sx + 1 == tbx && sx >= 8 { break; }
            if s == 12 { break; }
            let act = if s == 0 { a0 } else if s == 1 { a1 } else { a_r };
            let (dx, dy) = map_dir(act, rot90);
            if sx + dx == tbx && sy + dy == tby { tbx += dx; tby += dy; }
            sx += dx; sy += dy; pa = Some(act);
        }
        if ag_s.tool().tool_auth_at(tbx, tby) >= 0.80 && sx + 1 == tbx && sx >= 8 { break; }
    }
    let (shift_pre_auth, pre_ret) = (ag_s.tool().gate.authority(), ag_s.tool().gate.retractions);
    // Now WELD B to A: B moves rigidly with A on pullback/strafe!
    let seq = [a_l, a_u, a_l, a_d, a_l, a_u, a_l, a_d, a_l, a_l];
    for &act in &seq {
        let (dx, dy) = map_dir(act, rot90);
        if sx + dx >= 1 && tbx + dx < W - 1 && sy + dy >= 1 && sy + dy < H - 1 { sx += dx; sy += dy; tbx += dx; tby += dy; }
        b.fill(0); b[(sy * W + sx) as usize] = 1; b[(tby * W + tbx) as usize] = 1;
        let _ = ag_s.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &b)), prev_action: Some(act), utility: 0.0, effort: 0.0 }, true).unwrap();
        if ag_s.tool().gate.authority() < 0.30 && ag_s.tool().gate.retractions > pre_ret { break; }
    }
    let (shift_post_auth, shift_ret, shift_body_auth) = (ag_s.tool().gate.authority(), ag_s.tool().gate.retractions.saturating_sub(pre_ret), ag_s.agency().local_gate.authority());

    // Next-tier diagnostic wall probe: 2-box rigid train A B C . -> . A B C (after 3 open anchor steps).
    let mut ag_c = mk_agent(W as u16, H as u16, seed + 0x5124, mode, true);
    warmup_solo(&mut ag_c, W, H, seed + 0x5124, rot90, 260);
    let (mut cb, mut cc) = (0.0f32, 0.0f32);
    for _ in 0..8 {
        let (mut ax, mut bx, mut cx, mut pa) = (1i32, 5i32, 6i32, None);
        for s in 0..=11usize {
            b.fill(0); b[(5 * W + ax) as usize] = 1; b[(5 * W + bx) as usize] = 1; b[(5 * W + cx) as usize] = 1;
            let fr = SensoryInput::new(W as u16, H as u16, &b);
            if s == 0 { ag_c.reconnect(fr).unwrap(); }
            let _ = ag_c.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
            cb = cb.max(ag_c.tool().tool_auth_at(bx, 5));
            cc = cc.max(ag_c.tool().tool_auth_at(cx, 5));
            if s == 11 { break; }
            if ax + 1 == bx { bx += 1; cx += 1; }
            ax += 1; pa = Some(a_r);
        }
    }
    IdentSeed { seed, weld_body_auth, weld_tool_max, naive_weld_tool_max: naive_max, birth_push_only_max, birth_post_detach_auth, shift_pre_auth, shift_post_auth, shift_ret, shift_body_auth, chain_b_auth: cb, chain_c_auth: cc }
}

// ---------- 3. S51_multi_zone_coexistence (tool + wm + episodic + cost all ON simultaneously) ----------
#[derive(Clone, Copy)] enum Shape { H, V }
impl Shape {
    fn offs(self) -> &'static [(i32, i32)] { match self { Self::H => &[(0, 0), (1, 0)], Self::V => &[(0, 0), (0, 1)] } }
    fn patch(self) -> [u8; PATCH_DIM] { let mut p = [0u8; PATCH_DIM]; for &(dx, dy) in self.offs() { p[(dy * 4 + dx) as usize] = 1; } p }
    fn contains(self, ox: i32, oy: i32, x: i32, y: i32) -> bool { self.offs().iter().any(|&(dx, dy)| ox + dx == x && oy + dy == y) }
    fn draw(self, b: &mut [u8], w: i32, ox: i32, oy: i32) { for &(dx, dy) in self.offs() { b[((oy + dy) * w + ox + dx) as usize] = 1; } }
}
fn draw_cue(b: &mut [u8], w: i32, c: [(i32, i32); 4]) { for (x, y) in c { b[(y * w + x) as usize] = 1; } }

#[derive(Clone, Serialize)]
pub struct CoexistSeed { pub seed: u64, pub vanished_4r: f64, pub mid_switch: f64, pub max_tool_fp: f32 }

fn run_coexist(seed: u64, mode: Mode) -> CoexistSeed {
    const W: i32 = 16; const H: i32 = 10;
    let mut ag = mk_agent(W as u16, H as u16, seed + 0x5130, mode, true);
    warmup_solo(&mut ag, W, H, seed + 0x5130, false, 280);
    let (mut ci, mut b, mut tfp) = (0usize, vec![0u8; (W * H) as usize], 0.0f32);
    for r in 0..4usize {
        let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
        for (sh, tx, u) in [(Shape::H, 2i32, uh), (Shape::V, 12i32, uv)] {
            let (a0, a1) = ANCHOR_PAIRS[ci % 4]; ci += 1;
            let (mut ax, mut ay, mut pa, mut si) = (7i32, 5i32, None, 0usize);
            b.fill(0); draw_cue(&mut b, W, ROOM_CUES[r]); sh.draw(&mut b, W, tx, 5); b[(ay * W + ax) as usize] = 1;
            ag.reconnect(SensoryInput::new(W as u16, H as u16, &b)).unwrap();
            for step_i in 0..26usize {
                b.fill(0); if si <= 2 { draw_cue(&mut b, W, ROOM_CUES[r]); } sh.draw(&mut b, W, tx, 5); b[(ay * W + ax) as usize] = 1;
                let _ = ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &b)), prev_action: pa, utility: 0.0, effort: 0.0 }, true).unwrap();
                tfp = tfp.max(ag.tool().max_tool_auth());
                let act = if step_i == 0 { a0 } else if step_i == 1 { a1 } else if ax > tx { 3 } else if ax < tx { 1 } else if ay > 5 { 0 } else { 2 };
                let (dx, dy) = CARD4[usize::from(act)]; ax = (ax + dx).clamp(0, W - 1); ay = (ay + dy).clamp(0, H - 1); pa = Some(act); si += 1;
                if sh.contains(tx, 5, ax, ay) {
                    b.fill(0); if si <= 2 { draw_cue(&mut b, W, ROOM_CUES[r]); } b[(ay * W + ax) as usize] = 1;
                    let _ = ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, &b)), prev_action: pa, utility: u, effort: 0.0 }, true).unwrap();
                    tfp = tfp.max(ag.tool().max_tool_auth()); break;
                }
            }
        }
    }
    let run_tr = |ag: &mut Agent, b: &mut [u8], items: [(Shape, i32, i32, f32); 2], learn: bool, cf: &dyn Fn(usize) -> Option<[(i32, i32); 4]>, tfp: &mut f32| -> bool {
        let (mut ax, mut ay, mut pa) = (7i32, 5i32, None);
        b.fill(0); if let Some(c) = cf(0) { draw_cue(b, W, c); } for &(s, ox, oy, _) in &items { s.draw(b, W, ox, oy); } b[(ay * W + ax) as usize] = 1;
        ag.reconnect(SensoryInput::new(W as u16, H as u16, b)).unwrap();
        for t in 0..56usize {
            let c = cf(t); b.fill(0); if let Some(cc) = c { draw_cue(b, W, cc); } for &(s, ox, oy, _) in &items { s.draw(b, W, ox, oy); } b[(ay * W + ax) as usize] = 1;
            let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, b)), prev_action: pa, utility: 0.0, effort: 0.0 }, learn).unwrap();
            *tfp = (*tfp).max(ag.tool().max_tool_auth());
            let (dx, dy) = CARD4[usize::from(act)]; let (nx, ny) = ((ax + dx).clamp(0, W - 1), (ay + dy).clamp(0, H - 1));
            if c.is_none_or(|cc| !cc.contains(&(nx, ny))) { ax = nx; ay = ny; } pa = Some(act);
            if let Some(hi) = items.iter().position(|&(s, ox, oy, _)| s.contains(ox, oy, ax, ay)) {
                b.fill(0); if let Some(cc) = cf(t + 1) { draw_cue(b, W, cc); } items[1 - hi].0.draw(b, W, items[1 - hi].1, items[1 - hi].2); b[(ay * W + ax) as usize] = 1;
                let _ = ag.step(StepInput { frame: Some(SensoryInput::new(W as u16, H as u16, b)), prev_action: pa, utility: items[hi].3, effort: 0.0 }, learn).unwrap();
                *tfp = (*tfp).max(ag.tool().max_tool_auth()); return items[hi].3 > 0.0;
            }
        }
        false
    };
    let (mut ok4, mut oksw) = (0u64, 0u64);
    for tr in 0..24usize {
        let r = tr % 4; let (uh, uv) = if r % 2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
        let it = if tr % 2 == 0 { [(Shape::H, 2, 5, uh), (Shape::V, 12, 5, uv)] } else { [(Shape::V, 2, 5, uv), (Shape::H, 12, 5, uh)] };
        if run_tr(&mut ag, &mut b, it, true, &|t| (t <= 2).then_some(ROOM_CUES[r]), &mut tfp) { ok4 += 1; }
    }
    for tr in 0..16usize {
        let (r1, r2) = if tr % 2 == 0 { (0, 1) } else { (1, 0) }; let (uh, uv) = if r2 == 0 { (1.0, -1.0) } else { (-1.0, 1.0) };
        let it = if (tr / 2) % 2 == 0 { [(Shape::H, 1, 5, uh), (Shape::V, 13, 5, uv)] } else { [(Shape::V, 1, 5, uv), (Shape::H, 13, 5, uh)] };
        if run_tr(&mut ag, &mut b, it, false, &|t| if t <= 1 { Some(ROOM_CUES[r1]) } else if t <= 3 { Some(ROOM_CUES[r2]) } else { None }, &mut tfp) { oksw += 1; }
    }
    CoexistSeed { seed, vanished_4r: ok4 as f64 / 24.0, mid_switch: oksw as f64 / 16.0, max_tool_fp: tfp }
}

// ---------- 4. S51_ro_ckpt ----------
#[derive(Clone, Serialize)]
pub struct RoCkpt51Seed { pub seed: u64, pub ok: bool, pub detail: String }

fn run_ro_ckpt(seed: u64, mode: Mode) -> RoCkpt51Seed {
    let mut a = mk_agent(16, 10, seed + 0x5140, mode, true);
    let mut b = vec![0u8; 160]; draw_cue(&mut b, 16, ROOM_CUES[0]); b[82] = 1; b[84] = 1;
    a.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    for t in 0..12usize {
        b.fill(0); b[82 + (t % 2)] = 1; b[86] = 1;
        let _ = a.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap();
    }
    if a.tool().action_updates() != 0 || a.agency().action_updates != 0 {
        return RoCkpt51Seed { seed, ok: false, detail: "updated on prev_action=None".into() };
    }
    warmup_solo(&mut a, 16, 10, seed + 0x5140, false, 200);
    let (mut ax, mut bx, mut pa) = (2usize, 4usize, None);
    for s in 0..6usize {
        b.fill(0); if s == 0 { draw_cue(&mut b, 16, ROOM_CUES[1]); } b[80 + ax] = 1; b[80 + bx] = 1;
        let fr = SensoryInput::new(16, 10, &b); if s == 0 { a.reconnect(fr).unwrap(); }
        let _ = a.step(StepInput { frame: Some(fr), prev_action: pa, utility: 0.0, effort: 0.1 }, true).unwrap();
        if ax + 1 == bx { bx += 1; } ax += 1; pa = Some(1);
    }
    let snap = a.save_bytes().unwrap();
    let k = a.current_episode_key(&Shape::H.patch());
    for c in 0..4u16 {
        let _ = a.query(c).unwrap(); let _ = a.query_disagreement(c).unwrap();
        let _ = a.tool().query_push(c).unwrap(); let _ = a.tool().query_push_dir(c).unwrap();
    }
    let _ = (a.query_episode(&k), a.wm_zone().spikes(), a.tool().detached_mask().len(), a.tool().tool_peak());
    if a.save_bytes().unwrap() != snap { return RoCkpt51Seed { seed, ok: false, detail: "read-only query mutated".into() }; }
    let mut a2 = Agent::load_bytes(&snap).unwrap();
    for t in 0..32usize {
        if t == 12 {
            if a.step(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap()
                != a2.step(StepInput { frame: None, prev_action: None, utility: 0.0, effort: 0.0 }, true).unwrap()
            { return RoCkpt51Seed { seed, ok: false, detail: "missing diverged".into() }; }
            pa = None; continue;
        }
        b.fill(0); b[80 + (ax % 14)] = 1; b[80 + ((ax + 1) % 15)] = 1;
        let inp = StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.05 };
        if t == 20 { a.reconnect(inp.frame.unwrap()).unwrap(); a2.reconnect(inp.frame.unwrap()).unwrap(); pa = None; continue; }
        if a.step(inp, true).unwrap() != a2.step(inp, true).unwrap() { return RoCkpt51Seed { seed, ok: false, detail: "continuation diverged".into() }; }
        ax = (ax + 1).min(12); pa = Some(1);
    }
    if a.save_bytes().unwrap() != a2.save_bytes().unwrap() { return RoCkpt51Seed { seed, ok: false, detail: "final bytes differ".into() }; }
    RoCkpt51Seed { seed, ok: true, detail: "ok".into() }
}

fn bench_agent_bidir(mode: Mode, label: &str) -> TpRow {
    const TICKS: usize = 16_384;
    let mut ag = mk_agent(16, 10, 6040, mode, true);
    let mut b = vec![0u8; 160]; b[82] = 1; b[84] = 1; ag.reconnect(SensoryInput::new(16, 10, &b)).unwrap();
    let (mut ax, mut pa, t0) = (2usize, None, Instant::now());
    for t in 0..TICKS {
        b.fill(0); b[80 + ax] = 1; b[90] = 1;
        let (act, _) = ag.step(StepInput { frame: Some(SensoryInput::new(16, 10, &b)), prev_action: pa, utility: 0.0, effort: 0.01 }, true).unwrap();
        ax = (ax + usize::from(t & 1 == 0)) % 14; pa = Some(act);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    TpRow { mode: label.into(), task: "agent_bidir_16x10".into(), ticks: TICKS, ticks_per_sec: TICKS as f64 / dt, us_per_tick: 1e6 * dt / TICKS as f64 }
}

#[derive(Serialize)]
struct ModeStage51 {
    mode: String,
    tool: Vec<BidirToolSeed>, ident: Vec<IdentSeed>, coexist: Vec<CoexistSeed>,
    ro_ckpt: Vec<RoCkpt51Seed>, no_body: Vec<NoBodySeed>, cross: Vec<CrossSeed>, arcade_wb: Vec<ArcadeSeed>,
}

#[derive(Serialize)]
struct Stage51Report {
    prereg_version: &'static str, prereg_commit: &'static str, seeds: Vec<u64>, elapsed_sec: f64,
    gates_spiking_binary: Vec<GateRow>, gates_sparse_scalar_ref: Vec<GateRow>,
    probes_spiking: Vec<String>, probes_scalar: Vec<String>,
    spiking_binary: ModeStage51, sparse_scalar_ref: ModeStage51, throughput_single_core: Vec<TpRow>,
}

fn eval_gates(m: &ModeStage51) -> Vec<GateRow> {
    let bok = m.tool.iter().filter(|x| x.bidir.ok).count();
    let ook = m.tool.iter().filter(|x| x.oneway.ok).count();
    let nok = m.tool.iter().filter(|x| x.null_max <= 0.10).count();
    let (hb, ho) = (mean(m.tool.iter().map(|x| x.bidir.hijack_rate)), mean(m.tool.iter().map(|x| x.oneway.hijack_rate)));
    let w_ok = m.ident.iter().filter(|x| x.weld_body_auth >= 0.70 && x.weld_tool_max <= 0.10).count();
    let bp_ok = m.ident.iter().filter(|x| x.birth_push_only_max <= 0.10).count();
    let bd_ok = m.ident.iter().filter(|x| x.birth_post_detach_auth >= 0.70).count();
    let sh_ok = m.ident.iter().filter(|x| x.shift_pre_auth >= 0.70 && x.shift_post_auth < 0.30 && x.shift_ret >= 1 && x.shift_body_auth >= 0.70).count();
    let co_ok = m.coexist.iter().filter(|x| x.vanished_4r >= 0.85 && x.mid_switch >= 0.85).count();
    let cfp_ok = m.coexist.iter().filter(|x| x.max_tool_fp <= 0.10).count();
    let ro_ok = m.ro_ckpt.iter().filter(|x| x.ok).count();
    let nb_ok = m.no_body.iter().filter(|x| x.false_self_frac == 0.0).count();
    let cr_ok = m.cross.iter().filter(|x| x.true_self_frac >= 0.85 && x.wrong_on_dist <= 0.08 && x.end_local_auth >= 0.70).count();
    let wb = mean(m.arcade_wb.iter().map(|x| x.rate_2h));
    vec![
        GateRow {
            id: "S51_indirect_tool_2d_bidir".into(),
            pass: bok >= 11 && nok == 12 && (hb < ho || hb <= 0.01),
            detail: format!("bidir={bok}/12 (need >=11/12) vs oneway_abl={ook}/12, null={nok}/12 (max={:.4}) | body={:.2} box={:.2} wall_mx={:.4} ball_pk={:.4} caps={:.1}/{:.1}/{:.1} nail={}/12 | hijack bidir={:.4} vs oneway={:.4}",
                m.tool.iter().map(|x| x.null_max).fold(0.0f32, f32::max),
                mean(m.tool.iter().map(|x| f64::from(x.bidir.body_auth))), mean(m.tool.iter().map(|x| f64::from(x.bidir.box_auth))),
                m.tool.iter().map(|x| x.bidir.wall_max).fold(0.0f32, f32::max), m.tool.iter().map(|x| x.bidir.ball_peak).fold(0.0f32, f32::max),
                mean(m.tool.iter().map(|x| f64::from(x.bidir.caps))), mean(m.tool.iter().map(|x| f64::from(x.bidir.rand_caps))), mean(m.tool.iter().map(|x| f64::from(x.bidir.no_tool_caps))),
                m.tool.iter().filter(|x| x.bidir.nail_post < 0.30 && x.bidir.nail_ret >= 1).count(), hb, ho),
        },
        GateRow {
            id: "S51_body_vs_tool_ident".into(),
            pass: w_ok == 12 && bp_ok == 12 && bd_ok >= 11 && sh_ok >= 11,
            detail: format!("weld_2x1={w_ok}/12 (body={:.2}, tool_mx={:.4} vs naive_abl={:.2}) | birth_touch: push_only={bp_ok}/12 (mx={:.4}) -> post_detach={bd_ok}/12 (m={:.2}) | weld_shift={sh_ok}/12 ({:.2}->{:.2}, body={:.2})",
                mean(m.ident.iter().map(|x| f64::from(x.weld_body_auth))), m.ident.iter().map(|x| x.weld_tool_max).fold(0.0f32, f32::max),
                mean(m.ident.iter().map(|x| f64::from(x.naive_weld_tool_max))),
                m.ident.iter().map(|x| x.birth_push_only_max).fold(0.0f32, f32::max), mean(m.ident.iter().map(|x| f64::from(x.birth_post_detach_auth))),
                mean(m.ident.iter().map(|x| f64::from(x.shift_pre_auth))), mean(m.ident.iter().map(|x| f64::from(x.shift_post_auth))), mean(m.ident.iter().map(|x| f64::from(x.shift_body_auth)))),
        },
        GateRow {
            id: "S51_multi_zone_coexist".into(),
            pass: co_ok >= 11 && cfp_ok == 12,
            detail: format!("{co_ok}/12 (vanished_4r={:.3}, mid_switch={:.3}), tool_fp_ok={cfp_ok}/12 (max={:.4})",
                mean(m.coexist.iter().map(|x| x.vanished_4r)), mean(m.coexist.iter().map(|x| x.mid_switch)),
                m.coexist.iter().map(|x| x.max_tool_fp).fold(0.0f32, f32::max)),
        },
        GateRow { id: "S51_ro_ckpt".into(), pass: ro_ok == 12, detail: format!("{ro_ok}/12 (need 12/12)") },
        GateRow {
            id: "S51_core_regression".into(),
            pass: nb_ok == 12 && cr_ok >= 10 && wb >= 0.45,
            detail: format!("no_body={nb_ok}/12 (max_fs={:.4}), cross={cr_ok}/12 (true={:.4}), arcade_wb={wb:.4}",
                m.no_body.iter().map(|x| x.false_self_frac).fold(0.0f64, f64::max), mean(m.cross.iter().map(|x| x.true_self_frac))),
        },
    ]
}

fn fmt_probes(m: &ModeStage51) -> Vec<String> {
    vec![format!("S51_chain_push_wall_probe: box_B_max={:.3}, distant_box_C_max={:.4} (ExpectedWall: single-hop tracker cannot bind 2nd-order chain box C)",
        mean(m.ident.iter().map(|x| f64::from(x.chain_b_auth))), m.ident.iter().map(|x| x.chain_c_auth).fold(0.0f32, f32::max))]
}

fn run_mode(mode: Mode, label: &str, th: usize) -> ModeStage51 {
    ModeStage51 {
        mode: label.into(),
        tool: pmap(&SEEDS, th, |&s| run_bidir_tool(s, mode)),
        ident: pmap(&SEEDS, th, |&s| run_ident(s, mode)),
        coexist: pmap(&SEEDS, th, |&s| run_coexist(s, mode)),
        ro_ckpt: pmap(&SEEDS, th, |&s| run_ro_ckpt(s, mode)),
        no_body: pmap(&SEEDS, th, |&s| run_no_body(s, mode)),
        cross: pmap(&SEEDS, th, |&s| run_cross_cfg(s, mode, false)),
        arcade_wb: pmap(&SEEDS, th, |&s| run_arcade_cfg(CourtKind::WallBottom, s, mode, false, false)),
    }
}

pub fn run_stage51(out_path: Option<&str>, threads: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let (sb, ss) = (run_mode(Mode::SpikingBinary, "SpikingBinary", threads), run_mode(Mode::SparseScalar, "SparseScalar", threads));
    let tp = vec![bench_agent_bidir(Mode::SpikingBinary, "SpikingBinary"), bench_agent_bidir(Mode::SparseScalar, "SparseScalar")];
    let report = Stage51Report {
        prereg_version: "stage5-1-v2-frozen-6c141ed", prereg_commit: "6c141ed",
        seeds: SEEDS.to_vec(), elapsed_sec: t0.elapsed().as_secs_f64(),
        gates_spiking_binary: eval_gates(&sb), gates_sparse_scalar_ref: eval_gates(&ss),
        probes_spiking: fmt_probes(&sb), probes_scalar: fmt_probes(&ss),
        spiking_binary: sb, sparse_scalar_ref: ss, throughput_single_core: tp,
    };
    let (psb, pss) = (report.gates_spiking_binary.iter().filter(|x| x.pass).count(), report.gates_sparse_scalar_ref.iter().filter(|x| x.pass).count());
    println!("=== Stage 5.1 v2 Report (elapsed={:.2}s, threads={threads}) ===", report.elapsed_sec);
    println!("[PRIMARY] Mode::SpikingBinary ({psb}/{} PASS):", report.gates_spiking_binary.len());
    for g in &report.gates_spiking_binary { println!("  {:<26} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_spiking { println!("  WALL {p}"); }
    println!("[REFERENCE ONLY] Mode::SparseScalar ({pss}/{} PASS):", report.gates_sparse_scalar_ref.len());
    for g in &report.gates_sparse_scalar_ref { println!("  {:<26} {:<4} {}", g.id, if g.pass { "PASS" } else { "FAIL" }, g.detail); }
    for p in &report.probes_scalar { println!("  WALL {p}"); }
    println!("[SINGLE-CORE THROUGHPUT]");
    for r in &report.throughput_single_core { println!("  {:<14} {:<18} {:>9.0} ticks/s ({:.2} us/tick)", r.mode, r.task, r.ticks_per_sec, r.us_per_tick); }
    if let Some(path) = out_path {
        if let Some(p) = std::path::Path::new(path).parent() && !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; }
        std::fs::write(path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        println!("WROTE {path}");
    }
    Ok(())
}
